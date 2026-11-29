"""
Omega-KWS v2.6 Release Gate Verification Suite (< 15 s, 100% offline, synthetic audio only).

Gates:
  1. Public-repo hygiene audit (no audio/profiles, no hardcoded drive paths, no private keys/tokens).
  2. AST audit = 0 forbidden imports + 100% ASCII across all .py files.
  3. SHA-256 manifest match + CPUExecutionProvider only.
  4. pyaudiowpatch WASAPI mic + loopback enumeration check.
  5. Synthetic echo AEC test (ERLE >= 15 dB, double-talk preserved, < 2.0 ms/hop).
  6. End-to-end OmegaKWSEngine streaming, enrollment, check_mic_match, cascade & latency test.
"""
from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import ast
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from omega_kws import LinearPBFDAFAEC, OmegaKWSEngine, TriggerEvent, WASAPIAudioPipeline  # noqa: E402
from omega_kws.audio_wasapi import HOP_SAMPLES, TARGET_SR, enumerate_wasapi_devices  # noqa: E402
from omega_kws.engine import UserVoiceprint  # noqa: E402
from omega_kws.frontends import Stage1MelState, extract_campplus_fbank, extract_wespeaker_fbank  # noqa: E402

_TEXT_EXTS = {".py", ".json", ".md", ".txt", ".toml", ".yaml", ".yml"}
_TEXT_NAMES = {"LICENSE", ".gitignore"}
_SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    ".pytest_cache",
    "dist",
    "build",
    "profiles",
    "logs",
    "cache",
}
_FORBIDDEN_IMPORTS = {"torch", "torchaudio", "librosa", "datasets"}
_AUDIO_EXTS = {".wav", ".flac", ".mp3"}
_WIN_DRIVE_RE = re.compile(r"[A-Za-z]:\\|[A-Za-z]:/(?:Users|AI|SHARE)", flags=re.IGNORECASE)
_SECRET_TOKEN_RE = re.compile(
    "(?:" + "BEGIN PRIVATE" + " KEY|" + "ghp" + "_|" + "hf" + "_)"
)


def _iter_repo_files() -> list[Path]:
    out: list[Path] = []
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in sorted(dirs) if d not in _SKIP_DIRS]
        for fname in sorted(files):
            out.append(Path(root) / fname)
    return out


def gate_1_leak_audit() -> None:
    files = _iter_repo_files()
    audio_or_profile_hits: list[str] = []
    drive_path_hits: list[str] = []
    secret_hits: list[str] = []
    scanned_text = 0

    for fp in files:
        rel = fp.relative_to(REPO_ROOT).as_posix()
        rel_parts = fp.relative_to(REPO_ROOT).parts

        if fp.suffix.lower() in _AUDIO_EXTS:
            audio_or_profile_hits.append(f"audio:{rel}")
        if "profiles" in rel_parts or fp.name.endswith("_v26.json"):
            audio_or_profile_hits.append(f"profile:{rel}")

        if fp.suffix.lower() in _TEXT_EXTS or fp.name in _TEXT_NAMES:
            scanned_text += 1
            text = fp.read_text(encoding="utf-8")
            for m in _WIN_DRIVE_RE.finditer(text):
                drive_path_hits.append(f"{rel}->{m.group(0)}")
            for m in _SECRET_TOKEN_RE.finditer(text):
                secret_hits.append(f"{rel}->{m.group(0)}")

    assert not audio_or_profile_hits, f"Audio/profile artifacts found in repo: {audio_or_profile_hits}"
    assert not drive_path_hits, f"Hardcoded Windows drive paths found: {drive_path_hits}"
    assert not secret_hits, f"Private key/token patterns found: {secret_hits}"

    git_bin = shutil.which("git")
    git_tracked_checked = False
    if git_bin and (REPO_ROOT / ".git").exists():
        proc = subprocess.run(
            [git_bin, "-C", str(REPO_ROOT), "ls-files"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode == 0:
            git_tracked_checked = True
            tracked_hits: list[str] = []
            for raw_line in proc.stdout.splitlines():
                rel_git = raw_line.strip().replace("\\", "/")
                if not rel_git:
                    continue
                parts = rel_git.split("/")
                if Path(rel_git).suffix.lower() in _AUDIO_EXTS or "profiles" in parts:
                    tracked_hits.append(rel_git)
            assert not tracked_hits, f"Tracked audio/profile files in Git: {tracked_hits}"

    git_note = ", git ls-files clean" if git_tracked_checked else ""
    print(f"[Gate 1 PASS] Public-repo hygiene audit: 0 issues across {len(files)} files ({scanned_text} text files{git_note})")


def gate_2_ast_and_ascii_audit() -> None:
    py_files = [fp for fp in _iter_repo_files() if fp.suffix.lower() == ".py"]
    assert py_files, "No .py files found"

    for fp in py_files:
        src = fp.read_text(encoding="utf-8")
        try:
            src.encode("ascii")
        except UnicodeEncodeError as exc:
            raise AssertionError(f"Non-ASCII character in {fp.relative_to(REPO_ROOT)}: {exc}") from exc

        tree = ast.parse(src, filename=str(fp))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "__import__" and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        imported.add(arg0.value.split(".")[0])
        hits = sorted(imported & _FORBIDDEN_IMPORTS)
        assert not hits, f"Forbidden imports {hits} in {fp.relative_to(REPO_ROOT)}"

    loaded_forbidden = sorted(m for m in _FORBIDDEN_IMPORTS if m in sys.modules)
    assert not loaded_forbidden, f"Forbidden modules loaded in sys.modules: {loaded_forbidden}"
    print(f"[Gate 2 PASS] AST & ASCII audit: 0 forbidden imports, 100% ASCII across {len(py_files)} .py files")


def gate_3_manifest_and_cpu_only() -> tuple[OmegaKWSEngine, OmegaKWSEngine]:
    manifest_path = REPO_ROOT / "RELEASE_MANIFEST.json"
    assert manifest_path.is_file(), "Missing RELEASE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_map = manifest["files"]
    assert len(files_map) >= 6, f"Expected >= 6 manifest entries, got {len(files_map)}"

    for rel_path, meta in files_map.items():
        fp = REPO_ROOT / rel_path
        assert fp.is_file(), f"Manifest file missing: {rel_path}"
        data = fp.read_bytes()
        assert len(data) == int(meta["size_bytes"]), f"Size mismatch for {rel_path}"
        digest = hashlib.sha256(data).hexdigest()
        assert digest == str(meta["sha256"]), f"SHA-256 mismatch for {rel_path}"

    cfg_path = REPO_ROOT / "models" / "runtime_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["schema_version"] == "2.6"
    assert cfg["architecture"] == "Fin1_MC_TopK200"
    for p_val in cfg["paths"].values():
        assert not Path(p_val).is_absolute(), f"Non-relative path in runtime_config.json: {p_val}"

    assert cfg["profiles"]["balanced"]["s1_thr"] == 0.75
    assert cfg["profiles"]["balanced"]["s1_persistence"] == 2
    assert cfg["profiles"]["balanced"]["s2_thr"] == 3.40
    assert cfg["profiles"]["balanced"]["cascade_t_lo"] == 1.70
    assert cfg["profiles"]["balanced"]["cascade_t_hi"] == 7.65
    assert cfg["profiles"]["balanced"]["accept_cooldown_hops"] == 19
    assert cfg["profiles"]["balanced"]["reject_cooldown_hops"] == 10

    assert cfg["profiles"]["strict"]["s2_thr"] == 3.90
    assert cfg["profiles"]["strict"]["cascade_t_lo"] == 1.70
    assert cfg["profiles"]["strict"]["cascade_t_hi"] == 8.35

    eng_bal = OmegaKWSEngine.from_config(cfg_path, profile="balanced")
    eng_str = OmegaKWSEngine.from_config(cfg_path, profile="strict")
    for eng in (eng_bal, eng_str):
        assert eng.s1_providers == ["CPUExecutionProvider"]
        assert eng.camp_providers == ["CPUExecutionProvider"]
        assert eng.res34_providers == ["CPUExecutionProvider"]
        assert eng.inter_op_num_threads == 1
        assert eng.asnorm_top_k == 200
        assert abs(eng.alpha_camp - 0.60) < 1e-6
        assert abs(eng.alpha_res34 - 0.40) < 1e-6

    print(
        f"[Gate 3 PASS] SHA-256 manifest ({len(files_map)} files) & CPUExecutionProvider only "
        f"(s1_t={eng_bal.s1_threads}, s2_t={eng_bal.s2_threads}, inter=1)"
    )
    return eng_bal, eng_str


def gate_4_wasapi_enumeration() -> None:
    info = enumerate_wasapi_devices()
    assert "WASAPI" in info["host_api"].upper(), f"Expected WASAPI host API, got {info['host_api']}"
    n_in = len(info["inputs"])
    n_lb = len(info["loopbacks"])
    assert n_in >= 1 or info["default_input_index"] >= 0, "No WASAPI input microphones found"
    assert n_lb >= 1 or info["default_loopback_index"] >= 0, "No WASAPI loopback devices found"
    assert WASAPIAudioPipeline is not None
    print(f"[Gate 4 PASS] WASAPI enumeration OK: inputs={n_in}, loopbacks={n_lb}")


def _synth_voice_proxy(n_samples: int, f0_hz: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / float(TARGET_SR)
    sig = np.zeros(n_samples, dtype=np.float64)
    for k, amp in ((1, 0.55), (2, 0.35), (3, 0.25), (4, 0.18), (5, 0.12), (6, 0.08)):
        vib = 1.0 + 0.015 * np.sin(2.0 * np.pi * 4.5 * t)
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        sig += amp * np.sin(2.0 * np.pi * (k * f0_hz) * vib * t + phase)
    env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 2.5 * t + 0.3)
    sig = sig * env + 0.005 * rng.standard_normal(n_samples)
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.35
    return np.ascontiguousarray(sig, dtype=np.float32)


def gate_5_synthetic_aec() -> None:
    rng = np.random.default_rng(12345)
    aec = LinearPBFDAFAEC()

    # Room impulse response: 18 ms propagation delay + multi-tap reflection decay
    rir_len = 640
    rir = np.zeros(rir_len, dtype=np.float64)
    delay = 288  # 18 ms
    rir[delay] = 0.55
    rir[delay + 45] = -0.22
    rir[delay + 120] = 0.14
    rir[delay + 230] = -0.08

    # Phase A (2.0 s): far-end music/speech echo only
    n_a = int(2.0 * TARGET_SR)
    t_a = np.arange(n_a, dtype=np.float64) / float(TARGET_SR)
    far_a = (
        0.22 * rng.standard_normal(n_a)
        + 0.18 * np.sin(2.0 * np.pi * 260.0 * t_a)
        + 0.14 * np.sin(2.0 * np.pi * 610.0 * t_a)
    ).astype(np.float32)
    echo_a = np.convolve(far_a.astype(np.float64), rir)[:n_a].astype(np.float32)

    out_a: list[np.ndarray] = []
    hop_times_ms: list[float] = []
    for s in range(0, n_a, HOP_SAMPLES):
        t0 = time.perf_counter()
        cleaned = aec.process_hop(echo_a[s : s + HOP_SAMPLES], far_a[s : s + HOP_SAMPLES])
        hop_times_ms.append((time.perf_counter() - t0) * 1000.0)
        out_a.append(cleaned)
    cleaned_a = np.concatenate(out_a)

    # Steady-state ERLE over final 0.8 s of Phase A
    tail_n = int(0.8 * TARGET_SR)
    p_near = float(np.mean(np.square(echo_a[-tail_n:], dtype=np.float64)))
    p_err = float(np.mean(np.square(cleaned_a[-tail_n:], dtype=np.float64)))
    erle_db = 10.0 * math.log10(max(p_near, 1e-12) / max(p_err, 1e-12))
    assert erle_db >= 15.0, f"Synthetic AEC ERLE {erle_db:.2f} dB < 15.0 dB"

    # Phase B (0.96 s = 12 hops): double-talk (echo + uncorrelated near-end speech)
    n_b = 12 * HOP_SAMPLES
    far_b = (0.20 * rng.standard_normal(n_b)).astype(np.float32)
    echo_b = np.convolve(np.concatenate([far_a[-rir_len:], far_b]).astype(np.float64), rir)[
        rir_len : rir_len + n_b
    ].astype(np.float32)
    near_speech = _synth_voice_proxy(n_b, f0_hz=155.0, seed=77)
    mic_b = (echo_b + near_speech).astype(np.float32)

    out_b: list[np.ndarray] = []
    for s in range(0, n_b, HOP_SAMPLES):
        t0 = time.perf_counter()
        cleaned = aec.process_hop(mic_b[s : s + HOP_SAMPLES], far_b[s : s + HOP_SAMPLES])
        hop_times_ms.append((time.perf_counter() - t0) * 1000.0)
        out_b.append(cleaned)
    cleaned_b = np.concatenate(out_b)

    corr_dt = float(np.dot(cleaned_b, near_speech)) / (
        math.sqrt(float(np.dot(cleaned_b, cleaned_b)) * float(np.dot(near_speech, near_speech))) + 1e-12
    )
    assert corr_dt >= 0.80, f"Double-talk speech correlation {corr_dt:.3f} < 0.80"

    # Phase C (0.64 s = 8 hops): silent reference pass-through (< -55 dBFS)
    n_c = 8 * HOP_SAMPLES
    far_silent = (1e-4 * rng.standard_normal(n_c)).astype(np.float32)  # ~ -80 dBFS
    near_clean = _synth_voice_proxy(n_c, f0_hz=190.0, seed=88)
    # Drain 192 ms tail first, then verify exact pass-through
    out_c: list[np.ndarray] = []
    for s in range(0, n_c, HOP_SAMPLES):
        out_c.append(aec.process_hop(near_clean[s : s + HOP_SAMPLES], far_silent[s : s + HOP_SAMPLES]))
    cleaned_c = np.concatenate(out_c)
    assert np.allclose(cleaned_c[-HOP_SAMPLES * 3 :], near_clean[-HOP_SAMPLES * 3 :], atol=1e-6)

    mean_hop_ms = float(np.mean(hop_times_ms))
    assert mean_hop_ms < 2.0, f"AEC hop latency {mean_hop_ms:.3f} ms >= 2.0 ms"
    print(
        f"[Gate 5 PASS] Synthetic AEC: ERLE={erle_db:.2f} dB (>=15 dB), "
        f"double_talk_corr={corr_dt:.3f}, silent_bypass=exact, mean_hop={mean_hop_ms:.3f} ms (<2.0 ms)"
    )


def gate_6_e2e_engine_synthetic(eng_bal: OmegaKWSEngine) -> None:
    # Frontend determinism & consistency check (< 1e-6)
    synth_wav = _synth_voice_proxy(24352, f0_hz=135.0, seed=99)
    fb_c1 = extract_campplus_fbank(synth_wav[-12800:])
    fb_c2 = extract_campplus_fbank(synth_wav[-12800:])
    assert float(np.max(np.abs(fb_c1 - fb_c2))) < 1e-6
    fb_r1 = extract_wespeaker_fbank(synth_wav[-16240:])
    fb_r2 = extract_wespeaker_fbank(synth_wav[-16240:])
    assert float(np.max(np.abs(fb_r1 - fb_r2))) < 1e-6

    mel_a = Stage1MelState.from_npz(REPO_ROOT / "models" / "stage1_mel_config.npz")
    mel_b = Stage1MelState.from_npz(REPO_ROOT / "models" / "stage1_mel_config.npz")
    m_out_a = mel_a.push_hop(synth_wav[:HOP_SAMPLES])
    m_out_b = mel_b.push_hop(synth_wav[:HOP_SAMPLES])
    assert m_out_a.shape == (1, 1, 40, 150)
    assert float(np.max(np.abs(m_out_a - m_out_b))) < 1e-6

    # Synthetic multi-user enrollment, persistence, mic check, and cohort recovery
    user_a_clips = [_synth_voice_proxy(24352, f0_hz=120.0 + i * 1.5, seed=10 + i) for i in range(5)]
    user_b_clips = [_synth_voice_proxy(24352, f0_hz=235.0 + i * 1.5, seed=30 + i) for i in range(5)]

    with tempfile.TemporaryDirectory(prefix="omega_gate_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        eng_cas = OmegaKWSEngine.from_config(
            REPO_ROOT / "models" / "runtime_config.json",
            profile="balanced",
            cascade_enabled=True,
        )
        eng_full = OmegaKWSEngine.from_config(
            REPO_ROOT / "models" / "runtime_config.json",
            profile="balanced",
            cascade_enabled=False,
        )

        vp_a, rep_a = eng_cas.enroll_from_wavs(
            user_id="user_a",
            aligned_1522ms_wavs=user_a_clips,
            mic_device_name="Studio USB Mic",
            profiles_dir=tmp_p,
            save_json=True,
        )
        vp_b, rep_b = eng_cas.enroll_from_wavs(
            user_id="user_b",
            aligned_1522ms_wavs=user_b_clips,
            mic_device_name="Studio USB Mic",
            profiles_dir=tmp_p,
            save_json=True,
        )
        assert rep_a["n_clips"] == 5 and rep_b["n_clips"] == 5
        assert (tmp_p / "user_a_v26.json").is_file()
        assert (tmp_p / "user_b_v26.json").is_file()
        assert abs(float(np.linalg.norm(vp_a.camp_w0800.embedding)) - 1.0) < 1e-5
        assert abs(float(np.linalg.norm(vp_a.res34_w1015.embedding)) - 1.0) < 1e-5

        loaded = eng_full.load_profiles_dir(tmp_p)
        assert loaded == ["user_a", "user_b"]
        assert eng_cas.list_users() == ["user_a", "user_b"]

        # Mic match checks
        assert eng_cas.check_mic_match("Studio USB Mic")["matched"] is True
        assert eng_cas.check_mic_match("Laptop Array Mic")["has_warning"] is True

        # Cohort sha256 mismatch automatic recovery
        bad_dict = vp_a.to_dict()
        bad_dict["camp_w0800"]["cohort_sha256"] = "0" * 64
        bad_dict["camp_w0800"]["enroll_mu"] = 999.0
        bad_vp = UserVoiceprint.from_dict(bad_dict)
        assert eng_cas.add_profile(bad_vp) is False
        recovered = eng_cas.get_profile("user_a")
        assert recovered is not None
        assert abs(recovered.camp_w0800.enroll_mu - vp_a.camp_w0800.enroll_mu) < 1e-5

        # Cascade vs full-fusion decision parity on synthetic probes
        probes = user_a_clips[:2] + user_b_clips[:2] + [_synth_voice_proxy(24352, f0_hz=310.0, seed=90)]
        s2_lat_ms: list[float] = []
        for clip in probes:
            r_cas = eng_cas.score_trigger_audio(clip)
            r_full = eng_full.score_trigger_audio(clip)
            assert r_cas["accepted"] == r_full["accepted"]
            assert r_cas["user_id"] == r_full["user_id"]
            assert r_cas["path"] in ("fast_reject", "fast_accept", "full_fusion")
            assert r_full["path"] == "full_fusion"
            s2_lat_ms.append(float(r_cas["stage2_ms"]))

    # Streaming process_hop + process_pcm consistency & Stage 1 latency
    eng_bal.reset()
    hop_lat_ms: list[float] = []
    stream_2s = _synth_voice_proxy(TARGET_SR * 2, f0_hz=145.0, seed=55)
    for s in range(0, len(stream_2s), HOP_SAMPLES):
        t0 = time.perf_counter()
        ev = eng_bal.process_hop(stream_2s[s : s + HOP_SAMPLES])
        hop_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        assert ev is None or isinstance(ev, TriggerEvent)

    eng_bal.reset()
    evs_pcm = eng_bal.process_pcm(stream_2s[: HOP_SAMPLES * 5])
    assert isinstance(evs_pcm, list)

    s1_mean_ms = float(np.mean(hop_lat_ms))
    s2_mean_ms = float(np.mean(s2_lat_ms))
    assert s1_mean_ms < 2.0, f"Stage 1 mean hop latency {s1_mean_ms:.3f} ms >= 2.0 ms"
    print(
        f"[Gate 6 PASS] E2E synthetic engine OK: S1_mean={s1_mean_ms:.3f} ms/hop (<2.0 ms), "
        f"S2_mean={s2_mean_ms:.2f} ms, cascade_parity=0 mismatches"
    )


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 96)
    print("OMEGA-KWS v2.6 RELEASE GATE SUITE (OFFLINE, ZERO-PYTORCH, CPU ONLY)")
    print("=" * 96)
    gate_1_leak_audit()
    gate_2_ast_and_ascii_audit()
    eng_bal, _ = gate_3_manifest_and_cpu_only()
    gate_4_wasapi_enumeration()
    gate_5_synthetic_aec()
    gate_6_e2e_engine_synthetic(eng_bal)
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"Release gate exceeded 15s budget: {elapsed:.2f}s"
    print("=" * 96)
    print(f"[ALL 6 GATES PASSED] Completed in {elapsed:.2f}s.")
    print("=" * 96)


if __name__ == "__main__":
    main()
