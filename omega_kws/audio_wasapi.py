"""
Windows WASAPI microphone + WASAPI loopback capture pipeline via pyaudiowpatch.

Features:
  - Captures default Windows WASAPI microphone and default WASAPI loopback speaker audio
  - Resamples both streams to 16 kHz mono float32 via polyphase filtering
  - Handles silent / idle WASAPI loopback without stalling (zero-fills silent ref hops)
  - Routes 1,280-sample (80 ms) hops through LinearPBFDAFAEC -> OmegaKWSEngine
  - Supports aec_enabled=False (--no-aec) fallback (mic-only capture)
  - Note: WASAPI AEC cancels Windows system audio only (external room speakers are not in loopback).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import queue
import sys
import threading
import time
from typing import Any, Callable

import numpy as np
import pyaudiowpatch as pyaudio
from scipy.signal import resample_poly

from omega_kws.aec import LinearPBFDAFAEC
from omega_kws.engine import OmegaKWSEngine, TriggerEvent

TARGET_SR = 16000
HOP_SAMPLES = 1280
CAPTURE_BLOCK_SEC = 0.040  # 40 ms hardware callbacks


def _to_ascii(text: object) -> str:
    clean = str(text).replace("\r", " ").replace("\n", " ")
    return " ".join(clean.split()).encode("ascii", errors="replace").decode("ascii")


def _decode_pcm_to_16k_mono(
    raw_bytes: bytes,
    channels: int,
    src_sr: int,
    sample_format: int,
) -> np.ndarray:
    """Convert raw pyaudiowpatch PCM bytes to contiguous 16 kHz mono float32."""
    if not raw_bytes:
        return np.empty(0, dtype=np.float32)
    if sample_format == pyaudio.paInt16:
        arr = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) * np.float32(1.0 / 32768.0)
    else:
        arr = np.frombuffer(raw_bytes, dtype=np.float32)
    if channels > 1:
        n_frames = len(arr) // channels
        arr = arr[: n_frames * channels].reshape(n_frames, channels).mean(axis=1)
    if int(src_sr) != TARGET_SR and len(arr) > 0:
        g = math.gcd(TARGET_SR, int(src_sr))
        arr = resample_poly(arr, TARGET_SR // g, int(src_sr) // g).astype(np.float32)
    return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32)


@dataclass(frozen=True)
class AudioDeviceInfo:
    """ASCII-safe audio device descriptor."""

    index: int
    name: str
    sample_rate: int
    channels: int
    is_loopback: bool
    is_default_input: bool
    is_default_loopback: bool


def enumerate_wasapi_devices() -> dict[str, Any]:
    """Enumerate Windows WASAPI input microphones and loopback devices via pyaudiowpatch."""
    pa = pyaudio.PyAudio()
    try:
        wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        wasapi_idx = int(wasapi_info["index"])
        def_in_idx = int(wasapi_info.get("defaultInputDevice", -1))

        def_loop_idx = -1
        try:
            def_loop = pa.get_default_wasapi_loopback()
            def_loop_idx = int(def_loop["index"])
        except Exception:
            def_loop_idx = -1

        inputs: list[AudioDeviceInfo] = []
        loopbacks: list[AudioDeviceInfo] = []

        for dev in pa.get_device_info_generator_by_host_api(host_api_index=wasapi_idx):
            idx = int(dev["index"])
            ch = int(dev.get("maxInputChannels", 0))
            if ch <= 0:
                continue
            is_lb = bool(dev.get("isLoopbackDevice", False))
            info = AudioDeviceInfo(
                index=idx,
                name=_to_ascii(dev.get("name", "unknown")),
                sample_rate=int(round(float(dev.get("defaultSampleRate", 48000)))),
                channels=ch,
                is_loopback=is_lb,
                is_default_input=(idx == def_in_idx),
                is_default_loopback=(idx == def_loop_idx),
            )
            if is_lb:
                loopbacks.append(info)
            else:
                inputs.append(info)

        return {
            "host_api": _to_ascii(wasapi_info.get("name", "Windows WASAPI")),
            "default_input_index": def_in_idx,
            "default_loopback_index": def_loop_idx,
            "inputs": inputs,
            "loopbacks": loopbacks,
        }
    finally:
        pa.terminate()


def resolve_mic_device(pa: pyaudio.PyAudio, device_index: int | None = None) -> dict[str, Any]:
    """Resolve explicit or default Windows WASAPI microphone device info."""
    if device_index is not None:
        info = dict(pa.get_device_info_by_index(int(device_index)))
        if int(info.get("maxInputChannels", 0)) <= 0:
            raise ValueError(
                f"Device index {device_index} has no input channels: {_to_ascii(info.get('name'))}"
            )
        return info
    wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
    def_in = int(wasapi_info["defaultInputDevice"])
    if def_in < 0:
        raise RuntimeError("No default Windows WASAPI microphone input device found")
    return dict(pa.get_device_info_by_index(def_in))


def record_mic_clip_16k(
    duration_s: float,
    device_index: int | None = None,
) -> tuple[np.ndarray, str]:
    """Record a mono 16 kHz float32 clip from a Windows WASAPI microphone."""
    pa = pyaudio.PyAudio()
    try:
        mic_info = resolve_mic_device(pa, device_index=device_index)
        mic_name = _to_ascii(mic_info.get("name", "unknown"))
        mic_sr = max(8000, int(round(float(mic_info.get("defaultSampleRate", 48000)))))
        mic_ch = max(1, min(2, int(mic_info.get("maxInputChannels", 1))))
        frames_per_buf = max(256, int(round(mic_sr * CAPTURE_BLOCK_SEC)))

        fmt = pyaudio.paFloat32
        try:
            if not pa.is_format_supported(
                mic_sr,
                input_device=int(mic_info["index"]),
                input_channels=mic_ch,
                input_format=pyaudio.paFloat32,
            ):
                fmt = pyaudio.paInt16
        except Exception:
            fmt = pyaudio.paInt16

        q_mic: queue.Queue[bytes] = queue.Queue(maxsize=64)

        def _cb(in_data: bytes, frame_count: int, time_info: Any, status: int) -> tuple[None, int]:
            try:
                q_mic.put_nowait(in_data)
            except queue.Full:
                pass
            return (None, pyaudio.paContinue)

        stream = pa.open(
            format=fmt,
            channels=mic_ch,
            rate=mic_sr,
            input=True,
            input_device_index=int(mic_info["index"]),
            frames_per_buffer=frames_per_buf,
            stream_callback=_cb,
        )

        want_samples = int(round(float(duration_s) * TARGET_SR))
        chunks: list[np.ndarray] = []
        collected = 0
        try:
            stream.start_stream()
            while collected < want_samples:
                raw = q_mic.get(timeout=2.0)
                pcm = _decode_pcm_to_16k_mono(raw, mic_ch, mic_sr, fmt)
                chunks.append(pcm)
                collected += len(pcm)
        finally:
            stream.stop_stream()
            stream.close()

        wav = np.concatenate(chunks, axis=0)[:want_samples]
        return np.ascontiguousarray(np.clip(wav, -1.0, 1.0), dtype=np.float32), mic_name
    finally:
        pa.terminate()


class WASAPIAudioPipeline:
    """
    Real-time Windows WASAPI audio capture + optional PBFDAF AEC + OmegaKWSEngine pipeline.

    Default behavior (`aec_enabled=True`):
      - Opens default (or specified) WASAPI mic + default WASAPI loopback speaker output.
      - Resamples both to 16 kHz mono float32 and aligns into 1,280-sample (80 ms) hops.
      - When loopback is idle/silent, zero-fills the far-end hop so capture never stalls
        and LinearPBFDAFAEC passes microphone audio through untouched.
      - Feeds cleaned 1,280-sample hops to `engine.process_hop(...)`.
    """

    def __init__(
        self,
        engine: OmegaKWSEngine,
        aec_enabled: bool = True,
        aec: LinearPBFDAFAEC | None = None,
        mic_device_index: int | None = None,
        loopback_device_index: int | None = None,
        capture_audio: bool = False,
    ) -> None:
        self.engine = engine
        self.aec_enabled = bool(aec_enabled)
        self.aec = aec if aec is not None else (LinearPBFDAFAEC() if self.aec_enabled else None)
        self.mic_device_index = mic_device_index
        self.loopback_device_index = loopback_device_index
        self.capture_audio = bool(capture_audio)

        self.mic_name: str = "unknown"
        self.mic_sr: int = TARGET_SR
        self.mic_channels: int = 1
        self.loopback_name: str | None = None
        self.loopback_sr: int | None = None
        self.loopback_channels: int | None = None

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _open_input_stream(
        self,
        pa: pyaudio.PyAudio,
        dev_info: dict[str, Any],
        callback: Callable[..., tuple[None, int]],
    ) -> tuple[Any, int, int, int]:
        dev_idx = int(dev_info["index"])
        sr = max(8000, int(round(float(dev_info.get("defaultSampleRate", 48000)))))
        ch = max(1, min(2, int(dev_info.get("maxInputChannels", 1))))
        blk = max(256, int(round(sr * CAPTURE_BLOCK_SEC)))

        fmt = pyaudio.paFloat32
        try:
            if not pa.is_format_supported(
                sr,
                input_device=dev_idx,
                input_channels=ch,
                input_format=pyaudio.paFloat32,
            ):
                fmt = pyaudio.paInt16
        except Exception:
            fmt = pyaudio.paInt16

        stream = pa.open(
            format=fmt,
            channels=ch,
            rate=sr,
            input=True,
            input_device_index=dev_idx,
            frames_per_buffer=blk,
            stream_callback=callback,
        )
        return stream, sr, ch, fmt

    def run(
        self,
        on_trigger: Callable[[TriggerEvent], None] | None = None,
        on_hop: Callable[[dict[str, Any]], None] | None = None,
        stop_event: threading.Event | None = None,
        max_duration_s: float | None = None,
    ) -> None:
        """
        Run the blocking WASAPI capture -> AEC -> OmegaKWSEngine loop until stopped or Ctrl+C.
        """
        stop_ev = stop_event or self._stop_event
        stop_ev.clear()

        pa = pyaudio.PyAudio()
        mic_stream = None
        spk_stream = None
        try:
            mic_info = resolve_mic_device(pa, self.mic_device_index)
            self.mic_name = _to_ascii(mic_info.get("name", "unknown"))

            mic_q: queue.Queue[bytes] = queue.Queue(maxsize=64)
            far_lock = threading.Lock()
            far_buf = np.empty(0, dtype=np.float32)

            def _mic_cb(in_data: bytes, frame_count: int, time_info: Any, status: int) -> tuple[None, int]:
                try:
                    mic_q.put_nowait(in_data)
                except queue.Full:
                    pass
                return (None, pyaudio.paContinue)

            mic_stream, self.mic_sr, self.mic_channels, mic_fmt = self._open_input_stream(
                pa, mic_info, _mic_cb
            )

            if self.aec_enabled:
                if self.loopback_device_index is not None:
                    spk_info = dict(pa.get_device_info_by_index(int(self.loopback_device_index)))
                else:
                    spk_info = dict(pa.get_default_wasapi_loopback())
                self.loopback_name = _to_ascii(spk_info.get("name", "unknown"))

                spk_sr_ref = max(8000, int(round(float(spk_info.get("defaultSampleRate", 48000)))))
                spk_ch_ref = max(1, min(2, int(spk_info.get("maxInputChannels", 2))))
                spk_fmt_holder = [pyaudio.paFloat32]

                def _spk_cb(in_data: bytes, frame_count: int, time_info: Any, status: int) -> tuple[None, int]:
                    nonlocal far_buf
                    chunk_16k = _decode_pcm_to_16k_mono(in_data, spk_ch_ref, spk_sr_ref, spk_fmt_holder[0])
                    if len(chunk_16k) > 0:
                        with far_lock:
                            far_buf = np.concatenate([far_buf, chunk_16k]) if len(far_buf) > 0 else chunk_16k
                            # Cap buffered loopback audio to prevent drift buildup across mismatched clocks
                            max_far = HOP_SAMPLES * 6
                            if len(far_buf) > max_far:
                                far_buf = far_buf[-HOP_SAMPLES * 2 :].copy()
                    return (None, pyaudio.paContinue)

                spk_stream, self.loopback_sr, self.loopback_channels, spk_fmt = self._open_input_stream(
                    pa, spk_info, _spk_cb
                )
                spk_sr_ref = self.loopback_sr
                spk_ch_ref = self.loopback_channels
                spk_fmt_holder[0] = spk_fmt
                spk_stream.start_stream()

            mic_stream.start_stream()
            near_buf = np.empty(0, dtype=np.float32)
            t_start = time.perf_counter()

            while not stop_ev.is_set():
                if max_duration_s is not None and (time.perf_counter() - t_start) >= float(max_duration_s):
                    break
                try:
                    raw_mic = mic_q.get(timeout=0.2)
                except queue.Empty:
                    continue

                pcm_mic = _decode_pcm_to_16k_mono(raw_mic, self.mic_channels, self.mic_sr, mic_fmt)
                if len(pcm_mic) == 0:
                    continue
                near_buf = np.concatenate([near_buf, pcm_mic]) if len(near_buf) > 0 else pcm_mic

                while len(near_buf) >= HOP_SAMPLES:
                    near_hop = np.ascontiguousarray(near_buf[:HOP_SAMPLES], dtype=np.float32)
                    near_buf = near_buf[HOP_SAMPLES:]

                    aec_ms = 0.0
                    far_rms = 0.0
                    raw_rms = float(np.sqrt(np.mean(near_hop * near_hop) + 1e-12))

                    if self.aec_enabled and self.aec is not None:
                        with far_lock:
                            if len(far_buf) >= HOP_SAMPLES:
                                far_hop = np.ascontiguousarray(far_buf[:HOP_SAMPLES], dtype=np.float32)
                                far_buf = far_buf[HOP_SAMPLES:]
                            elif len(far_buf) > 0:
                                far_hop = np.zeros(HOP_SAMPLES, dtype=np.float32)
                                far_hop[: len(far_buf)] = far_buf
                                far_buf = np.empty(0, dtype=np.float32)
                            else:
                                far_hop = np.zeros(HOP_SAMPLES, dtype=np.float32)

                        far_rms = float(np.sqrt(np.mean(far_hop * far_hop) + 1e-12))
                        t0 = time.perf_counter()
                        clean_hop = self.aec.process_hop(near_hop, far_hop)
                        aec_ms = (time.perf_counter() - t0) * 1000.0
                    else:
                        clean_hop = near_hop

                    ev = self.engine.process_hop(clean_hop, capture_audio=self.capture_audio)
                    if ev is not None and on_trigger is not None:
                        on_trigger(ev)

                    if on_hop is not None:
                        clean_rms = float(np.sqrt(np.mean(clean_hop * clean_hop) + 1e-12))
                        on_hop(
                            {
                                "s1_prob": float(self.engine.last_s1_prob),
                                "s1_ms": float(self.engine.last_s1_infer_ms),
                                "aec_ms": float(aec_ms),
                                "raw_rms": raw_rms,
                                "clean_rms": clean_rms,
                                "far_rms": far_rms,
                                "erle_db": float(self.aec.last_erle_db) if self.aec is not None else 0.0,
                                "double_talk": bool(self.aec.last_double_talk) if self.aec is not None else False,
                                "event": ev,
                            }
                        )
        finally:
            for st in (mic_stream, spk_stream):
                if st is not None:
                    try:
                        st.stop_stream()
                    except Exception:
                        pass
                    try:
                        st.close()
                    except Exception:
                        pass
            pa.terminate()

    def start(
        self,
        on_trigger: Callable[[TriggerEvent], None] | None = None,
        on_hop: Callable[[dict[str, Any]], None] | None = None,
    ) -> threading.Thread:
        """Start capture loop on a background daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("WASAPIAudioPipeline is already running")
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self.run,
            kwargs={"on_trigger": on_trigger, "on_hop": on_hop, "stop_event": self._stop_event},
            daemon=True,
            name="omega-wasapi-pipeline",
        )
        self._thread.start()
        return self._thread

    def stop(self, timeout_s: float = 3.0) -> None:
        """Signal the background capture thread to stop and join it."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None
