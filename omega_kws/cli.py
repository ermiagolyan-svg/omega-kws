"""
Omega-KWS v2.6 CLI: device enumeration, speaker enrollment, live WASAPI+AEC listener, and WAV eval.

Modes:
  --list-devices : List Windows WASAPI microphones and loopback speaker devices.
  --enroll       : Guided microphone enrollment -> profiles/<user>_v26.json.
  --live         : Live streaming listener with PBFDAF AEC (default) or --no-aec fallback.
  --eval-wav     : Offline streaming evaluation of any WAV file through OmegaKWSEngine.
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
from collections import Counter
from datetime import datetime
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from omega_kws.aec import LinearPBFDAFAEC
from omega_kws.audio_wasapi import (
    HOP_SAMPLES,
    TARGET_SR,
    WASAPIAudioPipeline,
    enumerate_wasapi_devices,
    record_mic_clip_16k,
)
from omega_kws.engine import (
    DEFAULT_PROFILES_DIR,
    DEFAULT_RUNTIME_CONFIG_PATH,
    PROJECT_ROOT,
    OmegaKWSEngine,
    TriggerEvent,
)

DEFAULT_LIVE_LOGS_DIR = PROJECT_ROOT / "logs"

ENROLL_PROMPTS: list[str] = [
    "Prompt 1 (isolated): Say 'Omega' clearly at normal volume.",
    "Prompt 2 (isolated): Say 'Omega' clearly from your normal sitting distance.",
    "Prompt 3 (isolated): Say 'Omega' slightly faster with a natural tone.",
    "Prompt 4 (command): Say a short single-breath command, e.g. 'Omega, what time is it?'",
    "Prompt 5 (command): Say another short single-breath command, e.g. 'Omega, turn on the light.'",
]


def _load_wav_16k(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if int(sr) != TARGET_SR and len(wav) > 0:
        g = math.gcd(TARGET_SR, int(sr))
        wav = resample_poly(wav, TARGET_SR // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(np.clip(wav, -1.0, 1.0), dtype=np.float32)


def _ascii_bar(prob: float, width: int = 20) -> str:
    n = int(round(max(0.0, min(1.0, prob)) * width))
    return "#" * n + "." * (width - n)


def _fmt_opt_score(val: float | None) -> str:
    return f"{val:+.2f}" if val is not None else "n/a"


def _format_trigger_line(
    ev: TriggerEvent,
    prefix: str,
    reject_cd_s: float,
    saved_note: str = "",
) -> str:
    verdict = "ACCEPT" if ev.accepted else "REJECT"
    user_tag = ev.user_id or (ev.best_candidate_user or "none")
    zc_s = _fmt_opt_score(ev.z_camp)
    zr_s = _fmt_opt_score(ev.z_res34)
    zf_s = _fmt_opt_score(ev.z_fused)
    extra = ""
    if not ev.accepted:
        extra = f" reason={ev.reject_reason or 'unknown'} cd={reject_cd_s:.2f}s"
    return (
        f"{prefix} [{verdict}] user={user_tag} s1={ev.s1_prob:.3f} "
        f"z_camp={zc_s} z_res34={zr_s} z_fused={zf_s} path={ev.path} "
        f"stage2_ms={ev.stage2_ms:.2f}ms (s1_ms={ev.stage1_ms:.2f}ms){extra}{saved_note}"
    )


def _save_trigger_wav(ev: TriggerEvent, trig_idx: int, out_dir: Path) -> str:
    if ev.audio_w1015 is None:
        return ""
    dt_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    status_tag = f"accept_{ev.user_id}" if ev.accepted else f"reject_{ev.reject_reason or 'rejected'}"
    fname = (
        f"trig_{trig_idx:03d}_{dt_tag}_{status_tag}"
        f"_s1_{ev.s1_prob:.3f}_s2_{ev.best_score:+.2f}.wav"
    )
    sf.write(str(out_dir / fname), ev.audio_w1015, TARGET_SR, subtype="PCM_16")
    return f" saved={fname}"


def _print_session_summary(
    title: str,
    runtime_s: float,
    n_hops: int,
    peak_s1: float,
    total_triggers: int,
    total_accepted: int,
    total_rejected: int,
    accepted_by_user: Counter[str],
    rejected_by_reason: Counter[str],
    path_counts: Counter[str],
    s1_lat_list: list[float],
    s2_lat_list: list[float],
    aec_lat_list: list[float] | None = None,
) -> None:
    s1_mean = float(np.mean(s1_lat_list)) if s1_lat_list else 0.0
    s1_p95 = float(np.percentile(s1_lat_list, 95)) if s1_lat_list else 0.0
    s2_mean = float(np.mean(s2_lat_list)) if s2_lat_list else 0.0
    s2_p95 = float(np.percentile(s2_lat_list, 95)) if s2_lat_list else 0.0

    print("\n" + "=" * 96)
    print(title)
    print("=" * 96)
    print(f"Duration / Hops   : {runtime_s:.2f}s ({n_hops} hops)")
    print(f"Stage 1 Triggers  : {total_triggers} (peak_s1={peak_s1:.3f})")
    print(f"Accepted Total    : {total_accepted}")
    for uid, cnt in sorted(accepted_by_user.items()):
        print(f"  - {uid}: {cnt}")
    print(f"Rejected Total    : {total_rejected}")
    for r_name, cnt in sorted(rejected_by_reason.items()):
        print(f"  - {r_name}: {cnt}")
    print(
        "Cascade Paths     : "
        + ", ".join(f"{k}={path_counts.get(k, 0)}" for k in ("fast_reject", "fast_accept", "full_fusion"))
    )
    print(f"Stage 1 Latency   : mean={s1_mean:.3f} ms | p95={s1_p95:.3f} ms")
    if s2_lat_list:
        print(f"Stage 2 Latency   : mean={s2_mean:.2f} ms | p95={s2_p95:.2f} ms")
    else:
        print("Stage 2 Latency   : n/a (0 Stage 2 evaluations)")
    if aec_lat_list:
        aec_mean = float(np.mean(aec_lat_list))
        aec_p95 = float(np.percentile(aec_lat_list, 95))
        print(f"AEC Latency/Hop   : mean={aec_mean:.3f} ms | p95={aec_p95:.3f} ms")


def run_list_devices() -> None:
    info = enumerate_wasapi_devices()
    print("=" * 96)
    print(f"OMEGA-KWS AUDIO DEVICES ({info['host_api']})")
    print("=" * 96)
    print("Microphones (WASAPI Input):")
    for dev in info["inputs"]:
        mark = " [DEFAULT]" if dev.is_default_input else ""
        print(f"  [{dev.index:2d}] {dev.name} | ch={dev.channels} | sr={dev.sample_rate}Hz{mark}")
    print("\nSpeaker Loopbacks (WASAPI Loopback for AEC):")
    for dev in info["loopbacks"]:
        mark = " [DEFAULT]" if dev.is_default_loopback else ""
        print(f"  [{dev.index:2d}] {dev.name} | ch={dev.channels} | sr={dev.sample_rate}Hz{mark}")


def run_enroll(args: argparse.Namespace) -> None:
    user_id = str(args.user).strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", user_id):
        raise ValueError(f"Invalid --user '{user_id}'. Use 1-32 ASCII chars [A-Za-z0-9_-] only.")
    n_clips = int(args.clips)
    if n_clips < 1:
        raise ValueError(f"--clips must be >= 1, got {n_clips}")

    engine = OmegaKWSEngine.from_config(
        args.config,
        profile=args.profile,
        intra_op_num_threads=args.intra_threads,
    )

    profiles_dir = Path(args.profiles_dir)
    profile_path = profiles_dir / f"{user_id}_v26.json"
    wavs_dir = profiles_dir / f"{user_id}_wavs"

    print("=" * 96)
    print(f"OMEGA-KWS v2.6 VOICEPRINT ENROLLMENT | user={user_id} | clips={n_clips}")
    print("=" * 96)
    print(f"Profile Out  : {profile_path}")
    print(f"Save WAVs    : {'ON -> ' + str(wavs_dir) if args.save_wavs else 'OFF'}")
    print("Keep normal mic distance and quiet room. Press Ctrl+C anytime to cancel.\n")

    raw_clips: list[np.ndarray] = []
    w1522_clips: list[np.ndarray] = []
    w1015_clips: list[np.ndarray] = []
    clip_s1_peaks: list[float] = []
    dev_name = "unknown"

    for i in range(n_clips):
        prompt_text = ENROLL_PROMPTS[i % len(ENROLL_PROMPTS)]
        while True:
            print("-" * 80)
            print(f"[{i + 1}/{n_clips}] {prompt_text}")
            resp = input("Press ENTER to start 3.0s recording (or type 'q' + ENTER to abort): ").strip().lower()
            if resp == "q":
                print("Enrollment aborted by user.")
                return
            print("RECORDING NOW (3.0s)...", flush=True)
            wav_16k, dev_name = record_mic_clip_16k(3.0, device_index=args.device)

            w1522, peak_s1, fired_p2 = engine.align_clip_to_w1522(wav_16k, s1_thr=0.65)
            raw_rms = float(np.sqrt(np.mean(np.square(wav_16k, dtype=np.float64)) + 1e-16))
            raw_rms_db = 20.0 * math.log10(max(raw_rms, 1e-9))
            raw_clip_ratio = float(np.mean(np.abs(wav_16k) >= 0.999))

            if not fired_p2 or w1522 is None:
                print(
                    f"  [RETRY NEEDED] Stage 1 did not trigger P=2 at thr>=0.65 "
                    f"(peak_s1={peak_s1:.3f}, rms={raw_rms_db:+.1f} dBFS)."
                )
                retry_ans = input("  Retry this prompt? [Y/n]: ").strip().lower()
                if retry_ans == "n":
                    print("Enrollment aborted by user.")
                    return
                continue

            w1015 = np.ascontiguousarray(w1522[-16240:], dtype=np.float32)
            w_rms = float(np.sqrt(np.mean(np.square(w1015, dtype=np.float64)) + 1e-16))
            w_rms_db = 20.0 * math.log10(max(w_rms, 1e-9))
            w_clip_ratio = float(np.mean(np.abs(w1015) >= 0.999))

            issues: list[str] = []
            if peak_s1 < 0.65:
                issues.append(f"s1_peak={peak_s1:.3f} < 0.65")
            if w_clip_ratio > 0.005 or raw_clip_ratio > 0.005:
                issues.append(f"clipping={max(w_clip_ratio, raw_clip_ratio):.4f} > 0.005")
            if w_rms_db < -45.0:
                issues.append(f"too_quiet rms={w_rms_db:+.1f} dBFS < -45.0")

            if issues:
                print(
                    f"  [WARN] Quality check flagged: {', '.join(issues)} "
                    f"(s1_peak={peak_s1:.3f}, w1015_rms={w_rms_db:+.1f} dBFS)"
                )
                retry_ans = input("  Retry this prompt? [Y/n]: ").strip().lower()
                if retry_ans != "n":
                    continue

            print(
                f"  [OK] mic={dev_name} | s1_peak={peak_s1:.3f} | "
                f"w1015_rms={w_rms_db:+.1f} dBFS | clip_ratio={w_clip_ratio:.5f}"
            )
            raw_clips.append(wav_16k)
            w1522_clips.append(w1522)
            w1015_clips.append(w1015)
            clip_s1_peaks.append(peak_s1)
            break

    vp, report = engine.enroll_from_buffers(user_id, w1522_clips, mic_device_name=dev_name)

    print("\n" + "=" * 96)
    print(f"ENROLLMENT QUALITY REPORT (v2.6) | user={user_id} | mic={vp.mic_device_name} | clips={report['n_clips']}")
    print("=" * 96)
    for idx in range(len(w1015_clips)):
        print(
            f"  Clip {idx + 1}: s1_peak={clip_s1_peaks[idx]:.3f} | "
            f"rms={report['clip_rms_dbfs'][idx]:+6.2f} dBFS | "
            f"clip_ratio={report['clip_ratios'][idx]:.5f}"
        )
    c_rep = report["camp_w0800"]
    r_rep = report["res34_w1015"]
    print(f"  CAM++ w0800  intra_cos: min={c_rep['intra_cos_min']:.4f} | mean={c_rep['intra_cos_mean']:.4f}")
    print(f"  Res34 w1015  intra_cos: min={r_rep['intra_cos_min']:.4f} | mean={r_rep['intra_cos_mean']:.4f}")
    print(f"  LOO Fused Scores      : {report['loo_fused_scores']} (min={report['loo_fused_min']})")

    if report["warnings"]:
        print("\n  [QUALITY WARNINGS]:")
        for w_msg in report["warnings"]:
            print(f"    - {w_msg}")
        save_ans = input("  Save v2.6 voiceprint profile despite warnings? [y/N]: ").strip().lower()
        if save_ans != "y":
            print("Profile not saved.")
            return

    vp.save_json(profile_path)
    print(f"\n[SAVED] Voiceprint v2.6 profile -> {profile_path}")

    if args.save_wavs:
        wavs_dir.mkdir(parents=True, exist_ok=True)
        for idx, (r_wav, w_wav) in enumerate(zip(raw_clips, w1015_clips), 1):
            sf.write(str(wavs_dir / f"{user_id}_clip{idx:02d}_raw.wav"), r_wav, TARGET_SR, subtype="PCM_16")
            sf.write(str(wavs_dir / f"{user_id}_clip{idx:02d}_w1015.wav"), w_wav, TARGET_SR, subtype="PCM_16")
        print(f"[SAVED] Enrollment WAVs         -> {wavs_dir}")


def run_live(args: argparse.Namespace) -> None:
    engine = OmegaKWSEngine.from_config(
        config_path=args.config,
        profile=args.profile,
        profiles_dir=args.profiles_dir,
        s1_thr=args.s1_thr,
        s2_thr=args.s2_thr,
        cascade_enabled=not bool(args.no_cascade),
        intra_op_num_threads=args.intra_threads,
        allow_unauthenticated_fallback=bool(args.allow_unauthenticated_fallback),
    )

    aec_enabled = not bool(args.no_aec)
    aec = LinearPBFDAFAEC() if aec_enabled else None
    pipeline = WASAPIAudioPipeline(
        engine=engine,
        aec_enabled=aec_enabled,
        aec=aec,
        mic_device_index=args.device,
        loopback_device_index=args.loopback_device,
        capture_audio=bool(args.save_triggers),
    )

    if args.save_triggers:
        args.live_logs_dir.mkdir(parents=True, exist_ok=True)

    dev_summary = enumerate_wasapi_devices()
    mic_label = "default"
    for d in dev_summary["inputs"]:
        if (args.device is not None and d.index == args.device) or (args.device is None and d.is_default_input):
            mic_label = d.name
            break

    users = engine.list_users()
    print("=" * 96)
    print("OMEGA-KWS v2.6 LIVE WASAPI MICROPHONE + AEC LISTENER (CPU ONLY, 0 MB VRAM)")
    print("=" * 96)
    print(
        f"Profile={engine.profile_name} | S1_thr={engine.s1_thr:.2f} (P={engine.s1_persistence}) | "
        f"S2_thr={engine.s2_thr:.2f} | Cascade={'ON' if engine.cascade_enabled else 'OFF'} "
        f"[{engine.cascade_t_lo:+.2f}, {engine.cascade_t_hi:+.2f}] | "
        f"CD=({engine.accept_cooldown_hops}/{engine.reject_cooldown_hops})"
    )
    print(
        f"Providers    : S1={engine.s1_providers}(t={engine.s1_threads}) | "
        f"S2={engine.s2_providers}(t={engine.s2_threads}, inter={engine.inter_op_num_threads})"
    )
    print(f"AEC Mode     : {'ON (Linear PBFDAF + WASAPI Loopback; cancels Windows system audio only)' if aec_enabled else 'OFF (--no-aec)'}")
    print(f"Input Mic    : {mic_label}")
    print(f"Enrolled ({len(users)}): {', '.join(users) if users else 'NONE (Stage 2 disabled)'}")

    mic_check = engine.check_mic_match(mic_label)
    if mic_check["has_warning"]:
        for warn_msg in mic_check["warnings"]:
            print(f"[MIC WARN] {warn_msg}")

    if not users and not engine.allow_unauthenticated_fallback:
        print("[WARN] No enrolled *_v26.json profiles found; triggers will reject with reason=no_enrolled_users.")
    print("Say 'Omega' (or 'Omega, <command>') to test. Press Ctrl+C to stop.\n")

    t_start = time.perf_counter()
    s1_lat_list: list[float] = []
    s2_lat_list: list[float] = []
    aec_lat_list: list[float] = []
    accepted_by_user: Counter[str] = Counter()
    rejected_by_reason: Counter[str] = Counter()
    path_counts: Counter[str] = Counter()
    total_triggers = 0
    total_accepted = 0
    total_rejected = 0
    n_hops = 0
    peak_s1 = 0.0
    reject_cd_s = engine.reject_cooldown_hops * engine.hop_samples / float(engine.sr)

    def _on_hop(info: dict[str, Any]) -> None:
        nonlocal total_triggers, total_accepted, total_rejected, n_hops, peak_s1
        n_hops += 1
        s1_prob = float(info["s1_prob"])
        if s1_prob > peak_s1:
            peak_s1 = s1_prob
        s1_lat_list.append(float(info["s1_ms"]))
        if aec_enabled:
            aec_lat_list.append(float(info["aec_ms"]))

        ev: TriggerEvent | None = info["event"]
        if ev is not None:
            total_triggers += 1
            path_counts[ev.path] += 1
            if ev.stage2_enabled:
                s2_lat_list.append(ev.stage2_ms)
            ts_clock = datetime.now().strftime("%H:%M:%S")
            saved_note = _save_trigger_wav(ev, total_triggers, args.live_logs_dir) if args.save_triggers else ""
            if ev.accepted:
                total_accepted += 1
                accepted_by_user[ev.user_id or "s1_only"] += 1
            else:
                total_rejected += 1
                rejected_by_reason[ev.reject_reason or "unknown"] += 1
            print("\r" + _format_trigger_line(ev, f"[{ts_clock}]", reject_cd_s, saved_note) + " " * 8)

        rms_db = 20.0 * math.log10(max(float(info["clean_rms"]), 1e-7))
        aec_tag = f" | aec={info['aec_ms']:.2f}ms erle={info['erle_db']:+4.1f}dB" if aec_enabled else ""
        meter = (
            f"\rs1={s1_prob:.3f} [{_ascii_bar(s1_prob)}] | rms={rms_db:+5.1f}dB | "
            f"peak={peak_s1:.3f} | acc={total_accepted}/trig={total_triggers}{aec_tag} | "
            f"{info['s1_ms']:4.2f}ms   "
        )
        print(meter, end="", flush=True)

    try:
        pipeline.run(on_hop=_on_hop)
    except KeyboardInterrupt:
        pass
    finally:
        runtime_s = time.perf_counter() - t_start
        _print_session_summary(
            title="LIVE SESSION SUMMARY (v2.6)",
            runtime_s=runtime_s,
            n_hops=n_hops,
            peak_s1=peak_s1,
            total_triggers=total_triggers,
            total_accepted=total_accepted,
            total_rejected=total_rejected,
            accepted_by_user=accepted_by_user,
            rejected_by_reason=rejected_by_reason,
            path_counts=path_counts,
            s1_lat_list=s1_lat_list,
            s2_lat_list=s2_lat_list,
            aec_lat_list=aec_lat_list if aec_enabled else None,
        )


def run_eval_wav(args: argparse.Namespace) -> None:
    wav_path = Path(args.eval_wav)
    wav_16k = _load_wav_16k(wav_path)
    duration_s = len(wav_16k) / float(TARGET_SR)

    engine = OmegaKWSEngine.from_config(
        config_path=args.config,
        profile=args.profile,
        profiles_dir=args.profiles_dir,
        s1_thr=args.s1_thr,
        s2_thr=args.s2_thr,
        cascade_enabled=not bool(args.no_cascade),
        intra_op_num_threads=args.intra_threads,
        allow_unauthenticated_fallback=bool(args.allow_unauthenticated_fallback),
    )

    if args.save_triggers:
        args.live_logs_dir.mkdir(parents=True, exist_ok=True)

    users = engine.list_users()
    print("=" * 96)
    print("OMEGA-KWS v2.6 OFFLINE WAV EVALUATION (CPU ONLY, 0 MB VRAM)")
    print("=" * 96)
    print(f"Input WAV    : {wav_path} ({duration_s:.2f}s, {len(wav_16k)} samples @ 16kHz)")
    print(
        f"Profile={engine.profile_name} | S1_thr={engine.s1_thr:.2f} (P={engine.s1_persistence}) | "
        f"S2_thr={engine.s2_thr:.2f} | Cascade={'ON' if engine.cascade_enabled else 'OFF'} "
        f"[{engine.cascade_t_lo:+.2f}, {engine.cascade_t_hi:+.2f}]"
    )
    print(f"Enrolled ({len(users)}): {', '.join(users) if users else 'NONE'}")
    print("-" * 96)

    n_hops = len(wav_16k) // HOP_SAMPLES
    s1_lat_list: list[float] = []
    s2_lat_list: list[float] = []
    accepted_by_user: Counter[str] = Counter()
    rejected_by_reason: Counter[str] = Counter()
    path_counts: Counter[str] = Counter()
    total_triggers = 0
    total_accepted = 0
    total_rejected = 0
    peak_s1 = 0.0
    reject_cd_s = engine.reject_cooldown_hops * engine.hop_samples / float(engine.sr)

    for h in range(n_hops):
        hop_pcm = wav_16k[h * HOP_SAMPLES : (h + 1) * HOP_SAMPLES]
        ev = engine.process_hop(hop_pcm, capture_audio=args.save_triggers)
        s1_lat_list.append(engine.last_s1_infer_ms)
        if engine.last_s1_prob > peak_s1:
            peak_s1 = engine.last_s1_prob
        if ev is not None:
            total_triggers += 1
            path_counts[ev.path] += 1
            if ev.stage2_enabled:
                s2_lat_list.append(ev.stage2_ms)
            saved_note = _save_trigger_wav(ev, total_triggers, args.live_logs_dir) if args.save_triggers else ""
            if ev.accepted:
                total_accepted += 1
                accepted_by_user[ev.user_id or "s1_only"] += 1
            else:
                total_rejected += 1
                rejected_by_reason[ev.reject_reason or "unknown"] += 1
            print(_format_trigger_line(ev, f"[t={ev.timestamp_s:6.2f}s]", reject_cd_s, saved_note))

    if total_triggers == 0:
        print(f"(No Stage 1 triggers fired; peak_s1={peak_s1:.4f} < {engine.s1_thr:.2f})")

    _print_session_summary(
        title=f"OFFLINE WAV EVAL SUMMARY: {wav_path.name}",
        runtime_s=duration_s,
        n_hops=n_hops,
        peak_s1=peak_s1,
        total_triggers=total_triggers,
        total_accepted=total_accepted,
        total_rejected=total_rejected,
        accepted_by_user=accepted_by_user,
        rejected_by_reason=rejected_by_reason,
        path_counts=path_counts,
        s1_lat_list=s1_lat_list,
        s2_lat_list=s2_lat_list,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omega-kws",
        description="Omega-KWS v2.6: Zero-PyTorch CPU Wake-Word + Dual-Model Speaker Verification CLI",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list-devices", action="store_true", help="List available WASAPI input & loopback devices")
    mode.add_argument("--enroll", action="store_true", help="Guided microphone enrollment -> profiles/<user>_v26.json")
    mode.add_argument("--live", action="store_true", help="Run live WASAPI microphone listener (AEC enabled by default)")
    mode.add_argument("--eval-wav", type=Path, default=None, help="Evaluate any WAV file offline through OmegaKWSEngine")

    parser.add_argument("--config", type=Path, default=DEFAULT_RUNTIME_CONFIG_PATH, help="Path to models/runtime_config.json")
    parser.add_argument("--profiles-dir", type=Path, default=DEFAULT_PROFILES_DIR, help="Directory for *_v26.json profiles")
    parser.add_argument("--device", type=int, default=None, help="WASAPI microphone device index (default: system default)")
    parser.add_argument("--loopback-device", type=int, default=None, help="WASAPI loopback device index (default: system default)")
    parser.add_argument("--intra-threads", type=str, default="auto", help="Stage 2 ORT intra_op threads ('auto' or int)")

    parser.add_argument("--user", type=str, default=None, help="User ID for --enroll (ASCII [A-Za-z0-9_-])")
    parser.add_argument("--clips", type=int, default=5, help="Number of enrollment clips (default: 5)")
    parser.add_argument(
        "--save-wavs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save enrollment WAVs under profiles/<user>_wavs (default: ON)",
    )

    parser.add_argument(
        "--profile",
        "--preset",
        dest="profile",
        choices=("balanced", "strict"),
        default="balanced",
        help="Operating profile (default: balanced)",
    )
    parser.add_argument("--no-aec", action="store_true", help="Disable WASAPI loopback PBFDAF AEC during --live")
    parser.add_argument("--s1-thr", type=float, default=None, help="Override Stage 1 probability threshold")
    parser.add_argument("--s2-thr", type=float, default=None, help="Override Stage 2 fused AS-Norm threshold")
    parser.add_argument("--no-cascade", action="store_true", help="Disable cascade fast-path (always run full fusion)")
    parser.add_argument("--save-triggers", action="store_true", help="Save w1015 WAVs for every Stage 1 trigger")
    parser.add_argument("--live-logs-dir", type=Path, default=DEFAULT_LIVE_LOGS_DIR, help="Directory for --save-triggers")
    parser.add_argument(
        "--allow-unauthenticated-fallback",
        action="store_true",
        help="Allow Stage 1 pass if 0 users are enrolled (default: False)",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.list_devices:
        run_list_devices()
    elif args.enroll:
        if not args.user:
            parser.error("--enroll requires --user <name>")
        run_enroll(args)
    elif args.live:
        run_live(args)
    elif args.eval_wav is not None:
        run_eval_wav(args)


if __name__ == "__main__":
    main()
