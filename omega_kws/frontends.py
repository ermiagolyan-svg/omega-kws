"""
Pure-NumPy/SciPy acoustic frontends for Omega-KWS (Stage 1 log-mel + Stage 2 CAM++ & WeSpeaker).

Zero PyTorch / torchaudio / librosa dependencies.
All ONNX Runtime sessions run strictly on CPUExecutionProvider (0 MB VRAM).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Union

import numpy as np
import onnxruntime as ort
from scipy.fft import rfft
from scipy.signal.windows import hamming, hann

SAMPLE_RATE = 16000
FBANK_FRAME_LEN = 400
FBANK_FRAME_SHIFT = 160
FBANK_N_FFT = 512
FBANK_NUM_MELS = 80
FBANK_LOW_FREQ = 20.0
FBANK_HIGH_FREQ = 8000.0
FBANK_PREEMPH = np.float32(0.97)
CAMP_MEL_EPS = np.float32(np.finfo(np.float32).eps)
WESPEAKER_MEL_FLOOR = np.float32(1e-10)


def to_mono_float32(wav_16k: np.ndarray) -> np.ndarray:
    """Coerce an audio waveform array to contiguous 1D float32 mono."""
    wav = np.asarray(wav_16k)
    if wav.ndim == 2:
        if wav.shape[0] == 1:
            wav = wav[0]
        elif wav.shape[1] == 1:
            wav = wav[:, 0]
        elif wav.shape[1] <= 8 and wav.shape[0] >= wav.shape[1]:
            wav = wav.mean(axis=1)
        else:
            wav = wav.mean(axis=0)
    elif wav.ndim > 2:
        wav = wav.reshape(-1)
    if wav.dtype == np.int16:
        return np.ascontiguousarray(wav, dtype=np.float32) * np.float32(1.0 / 32768.0)
    return np.ascontiguousarray(wav, dtype=np.float32)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D float32 array along the trailing axis."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.ascontiguousarray(arr / np.maximum(norm, np.float32(1e-12)), dtype=np.float32)


def normalize_rms_db(
    wav_16k: np.ndarray,
    target_dbfs: float = -20.0,
    max_gain_db: float = 30.0,
) -> np.ndarray:
    """Normalize mono 16 kHz waveform RMS to target_dbfs with a max_gain_db cap."""
    x = to_mono_float32(wav_16k)
    if x.size == 0:
        return x
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    if rms < 1e-8:
        return np.clip(x, -1.0, 1.0).astype(np.float32, copy=False)
    gain_db = min(float(target_dbfs) - 20.0 * math.log10(rms), float(max_gain_db))
    gain_lin = np.float32(10.0 ** (gain_db / 20.0))
    return np.clip(x * gain_lin, -1.0, 1.0).astype(np.float32, copy=False)


def _build_kaldi_mel_bank_t(
    num_bins: int = FBANK_NUM_MELS,
    fft_size: int = FBANK_N_FFT,
    sample_freq: float = float(SAMPLE_RATE),
    low_freq: float = FBANK_LOW_FREQ,
    high_freq: float = FBANK_HIGH_FREQ,
) -> np.ndarray:
    """Build transposed Kaldi triangular mel filterbank matrix of shape [257, 80]."""
    nyquist = 0.5 * sample_freq
    hi = nyquist if high_freq <= 0.0 else high_freq
    num_fft_bins = fft_size // 2
    fft_bin_width = sample_freq / float(fft_size)

    mel_low = 1127.0 * math.log(1.0 + low_freq / 700.0)
    mel_high = 1127.0 * math.log(1.0 + hi / 700.0)
    mel_delta = (mel_high - mel_low) / float(num_bins + 1)

    bins_idx = np.arange(num_bins, dtype=np.float64)[:, None]
    left_mel = mel_low + bins_idx * mel_delta
    center_mel = mel_low + (bins_idx + 1.0) * mel_delta
    right_mel = mel_low + (bins_idx + 2.0) * mel_delta

    fft_freqs = fft_bin_width * np.arange(num_fft_bins, dtype=np.float64)
    mel = (1127.0 * np.log(1.0 + fft_freqs / 700.0))[None, :]

    up_slope = (mel - left_mel) / (center_mel - left_mel)
    down_slope = (right_mel - mel) / (right_mel - center_mel)
    bins = np.maximum(0.0, np.minimum(up_slope, down_slope))

    padded = np.zeros((num_bins, num_fft_bins + 1), dtype=np.float32)
    padded[:, :num_fft_bins] = bins.astype(np.float32)
    return np.ascontiguousarray(padded.T)


def _build_window_table(window_size: int = FBANK_FRAME_LEN) -> dict[str, np.ndarray]:
    """Precompute symmetric (non-periodic) Kaldi-compatible analysis windows."""
    w_hann = hann(window_size, sym=True).astype(np.float32)
    w_hamm = hamming(window_size, sym=True).astype(np.float32)
    w_povey = np.power(w_hann, np.float32(0.85)).astype(np.float32, copy=False)
    return {
        "hamming": w_hamm,
        "povey": w_povey,
        "hanning": w_hann,
        "hann": w_hann,
    }


_WINDOW_TABLE = _build_window_table()
_MEL_BANK_T = _build_kaldi_mel_bank_t()


def _extract_kaldi_fbank_core(
    wav_16k: np.ndarray,
    window: np.ndarray,
    mel_floor: np.float32,
    rms_norm: bool = True,
    scale: float = 1.0,
    target_dbfs: float = -20.0,
    max_gain_db: float = 30.0,
) -> np.ndarray:
    """Shared Kaldi 80-bin CMN log-mel Fbank extractor for CAM++ and WeSpeaker."""
    wav = (
        normalize_rms_db(wav_16k, target_dbfs=target_dbfs, max_gain_db=max_gain_db)
        if rms_norm
        else to_mono_float32(wav_16k)
    )
    if float(scale) != 1.0:
        wav = (wav * np.float32(scale)).astype(np.float32, copy=False)

    n_samples = wav.shape[0]
    if n_samples < FBANK_FRAME_LEN:
        return np.empty((0, FBANK_NUM_MELS), dtype=np.float32)

    n_frames = 1 + (n_samples - FBANK_FRAME_LEN) // FBANK_FRAME_SHIFT
    frames = np.lib.stride_tricks.sliding_window_view(wav, FBANK_FRAME_LEN)[::FBANK_FRAME_SHIFT][:n_frames]
    frames = frames.astype(np.float32, copy=True)

    # Kaldi removes DC offset per frame before preemphasis and windowing.
    frames -= frames.mean(axis=1, keepdims=True)

    prev = np.empty_like(frames)
    prev[:, 0] = frames[:, 0]
    prev[:, 1:] = frames[:, :-1]
    frames = frames - FBANK_PREEMPH * prev

    padded = np.zeros((n_frames, FBANK_N_FFT), dtype=np.float32)
    padded[:, :FBANK_FRAME_LEN] = frames * window[None, :]

    spec = rfft(padded, n=FBANK_N_FFT, axis=1)
    power_spec = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32, copy=False)

    mel_energies = power_spec @ _MEL_BANK_T
    log_mel = np.log(np.maximum(mel_energies, mel_floor)).astype(np.float32, copy=False)
    cmn_feat = (log_mel - np.mean(log_mel, axis=0, keepdims=True)).astype(np.float32, copy=False)
    return np.ascontiguousarray(cmn_feat, dtype=np.float32)


def extract_campplus_fbank(
    wav_16k: np.ndarray,
    rms_norm: bool = True,
    target_dbfs: float = -20.0,
    max_gain_db: float = 30.0,
) -> np.ndarray:
    """Extract Kaldi 80-bin CMN log-mel Fbank [T, 80] matching CAM++."""
    return _extract_kaldi_fbank_core(
        wav_16k=wav_16k,
        window=_WINDOW_TABLE["povey"],
        mel_floor=CAMP_MEL_EPS,
        rms_norm=rms_norm,
        scale=1.0,
        target_dbfs=target_dbfs,
        max_gain_db=max_gain_db,
    )


def extract_wespeaker_fbank(
    wav_16k: np.ndarray,
    rms_norm: bool = True,
    window_type: str = "hamming",
    scale: float = 32768.0,
    target_dbfs: float = -20.0,
    max_gain_db: float = 30.0,
) -> np.ndarray:
    """Extract Kaldi 80-bin CMN log-mel Fbank [T, 80] matching WeSpeaker ResNet34-LM."""
    wtype = str(window_type).lower()
    if wtype not in _WINDOW_TABLE:
        raise ValueError(f"Unsupported window_type '{window_type}'. Choices: {sorted(_WINDOW_TABLE)}")
    return _extract_kaldi_fbank_core(
        wav_16k=wav_16k,
        window=_WINDOW_TABLE[wtype],
        mel_floor=WESPEAKER_MEL_FLOOR,
        rms_norm=rms_norm,
        scale=scale,
        target_dbfs=target_dbfs,
        max_gain_db=max_gain_db,
    )


def create_cpu_session(onnx_path: Union[str, Path], intra_threads: int = 2) -> ort.InferenceSession:
    """Create a strict CPU-only ONNX Runtime session (inter_op=1, 0 MB VRAM)."""
    p = Path(onnx_path)
    if not p.is_file():
        raise FileNotFoundError(f"ONNX model not found: {p}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(intra_threads))
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(p),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


class Stage1MelState:
    """Isolated streaming log-mel state matching Stage 1 stage1_mel_config.npz exact framing."""

    def __init__(
        self,
        mel_fb: np.ndarray,
        padded_window: np.ndarray,
        n_fft: int,
        hop_length: int,
        n_mels: int,
        n_frames: int,
        eps: float,
        norm_offset: float,
        norm_scale: float,
    ) -> None:
        self.mel_fb_t = np.ascontiguousarray(mel_fb.T, dtype=np.float32)
        self.padded_window = np.ascontiguousarray(padded_window, dtype=np.float32)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.n_frames = int(n_frames)
        self.eps = float(eps)
        self.norm_offset = float(norm_offset)
        self.norm_scale = float(norm_scale)
        self._tail_len = self.n_fft - self.hop_length
        self._silence_val = float((math.log(self.eps) + self.norm_offset) / self.norm_scale)
        self.audio_tail = np.zeros(self._tail_len, dtype=np.float32)
        self.mel_buf = np.full((self.n_mels, self.n_frames), self._silence_val, dtype=np.float32)

    @classmethod
    def from_npz(cls, npz_path: Union[str, Path]) -> Stage1MelState:
        """Load Stage 1 mel parameters from stage1_mel_config.npz."""
        p = Path(npz_path)
        if not p.is_file():
            raise FileNotFoundError(f"Stage 1 mel config not found: {p}")
        mel_cfg = np.load(str(p), allow_pickle=False)
        return cls(
            mel_fb=mel_cfg["mel_fb"].astype(np.float32),
            padded_window=mel_cfg["padded_window"].astype(np.float32),
            n_fft=int(mel_cfg["n_fft"]),
            hop_length=int(mel_cfg["hop_length"]),
            n_mels=int(mel_cfg["n_mels"]),
            n_frames=int(mel_cfg["n_frames"]),
            eps=float(mel_cfg["eps"]),
            norm_offset=float(mel_cfg["norm_offset"]),
            norm_scale=float(mel_cfg["norm_scale"]),
        )

    def reset(self) -> None:
        self.audio_tail.fill(0.0)
        self.mel_buf.fill(self._silence_val)

    def push_hop(self, chunk: np.ndarray) -> np.ndarray:
        """Advance streaming log-mel spectrogram by one or more 10ms STFT hops."""
        n_new = len(chunk) // self.hop_length
        if n_new == 0:
            return self.mel_buf[None, None, :, :].copy()
        combined = np.concatenate([self.audio_tail, chunk[: n_new * self.hop_length]])
        self.audio_tail = combined[-self._tail_len :].copy()

        stride = combined.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            combined,
            shape=(n_new, self.n_fft),
            strides=(self.hop_length * stride, stride),
        )
        windowed = frames * self.padded_window
        spec = np.fft.rfft(windowed, n=self.n_fft, axis=-1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        mel = power @ self.mel_fb_t
        log_mel = (np.log(np.maximum(mel, self.eps)) + self.norm_offset) / self.norm_scale
        new_cols = log_mel.T

        if n_new >= self.n_frames:
            self.mel_buf[:, :] = new_cols[:, -self.n_frames :]
        else:
            self.mel_buf[:, :-n_new] = self.mel_buf[:, n_new:]
            self.mel_buf[:, -n_new:] = new_cols
        return self.mel_buf[None, None, :, :].copy()


class _BaseSpeakerONNX:
    """Shared CPU-only ONNX Runtime speaker embedding wrapper."""

    def __init__(
        self,
        onnx_path: Union[str, Path],
        intra_threads: int = 2,
        rms_norm: bool = True,
        target_dbfs: float = -20.0,
        max_gain_db: float = 30.0,
    ) -> None:
        self.session = create_cpu_session(onnx_path, intra_threads=intra_threads)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.rms_norm = bool(rms_norm)
        self.target_dbfs = float(target_dbfs)
        self.max_gain_db = float(max_gain_db)

    def embed_fbank(self, feats: np.ndarray) -> np.ndarray:
        """Run speaker ONNX on [T, 80] or [B, T, 80] Fbank and return L2-normalized embedding."""
        arr = np.asarray(feats, dtype=np.float32)
        squeeze_out = False
        if arr.ndim == 2:
            arr = arr[None, :, :]
            squeeze_out = True
        elif arr.ndim != 3:
            raise ValueError(f"Expected 2D [T, 80] or 3D [B, T, 80] feats, got shape {arr.shape}")
        if arr.shape[1] == 0:
            raise ValueError("Cannot embed empty Fbank sequence (T=0)")

        emb = self.session.run([self.output_name], {self.input_name: np.ascontiguousarray(arr)})[0]
        emb_norm = l2_normalize(emb.astype(np.float32, copy=False))
        return emb_norm[0] if squeeze_out else emb_norm


class CampPlusONNX(_BaseSpeakerONNX):
    """CPU-only ONNX Runtime wrapper for 3D-Speaker CAM++ (192-D)."""

    def extract_fbank(self, wav_16k: np.ndarray, rms_norm: Optional[bool] = None) -> np.ndarray:
        """Compute [T, 80] CMN Fbank matching CAM++."""
        use_norm = self.rms_norm if rms_norm is None else bool(rms_norm)
        return extract_campplus_fbank(
            wav_16k,
            rms_norm=use_norm,
            target_dbfs=self.target_dbfs,
            max_gain_db=self.max_gain_db,
        )

    def embed_waveform(self, wav_16k: np.ndarray, rms_norm: Optional[bool] = None) -> np.ndarray:
        """Extract Fbank from 16 kHz mono audio and return L2-normalized 192-D embedding."""
        return self.embed_fbank(self.extract_fbank(wav_16k, rms_norm=rms_norm))

    def __call__(self, wav_16k: np.ndarray, rms_norm: Optional[bool] = None) -> np.ndarray:
        return self.embed_waveform(wav_16k, rms_norm=rms_norm)


class WeSpeakerONNX(_BaseSpeakerONNX):
    """CPU-only ONNX Runtime wrapper for WeSpeaker VoxCeleb ResNet34-LM (256-D)."""

    def __init__(
        self,
        onnx_path: Union[str, Path],
        intra_threads: int = 2,
        rms_norm: bool = True,
        window_type: str = "hamming",
        scale: float = 32768.0,
        target_dbfs: float = -20.0,
        max_gain_db: float = 30.0,
    ) -> None:
        super().__init__(
            onnx_path=onnx_path,
            intra_threads=intra_threads,
            rms_norm=rms_norm,
            target_dbfs=target_dbfs,
            max_gain_db=max_gain_db,
        )
        self.window_type = str(window_type)
        self.scale = float(scale)

    def extract_fbank(
        self,
        wav_16k: np.ndarray,
        rms_norm: Optional[bool] = None,
        window_type: Optional[str] = None,
        scale: Optional[float] = None,
    ) -> np.ndarray:
        """Compute [T, 80] CMN Fbank matching WeSpeaker ResNet34-LM."""
        return extract_wespeaker_fbank(
            wav_16k,
            rms_norm=self.rms_norm if rms_norm is None else bool(rms_norm),
            window_type=self.window_type if window_type is None else str(window_type),
            scale=self.scale if scale is None else float(scale),
            target_dbfs=self.target_dbfs,
            max_gain_db=self.max_gain_db,
        )

    def embed_waveform(
        self,
        wav_16k: np.ndarray,
        rms_norm: Optional[bool] = None,
        window_type: Optional[str] = None,
        scale: Optional[float] = None,
    ) -> np.ndarray:
        """Extract WeSpeaker Fbank and return L2-normalized float32 (256,) embedding."""
        return self.embed_fbank(
            self.extract_fbank(
                wav_16k,
                rms_norm=rms_norm,
                window_type=window_type,
                scale=scale,
            )
        )

    def __call__(
        self,
        wav_16k: np.ndarray,
        rms_norm: Optional[bool] = None,
        window_type: Optional[str] = None,
        scale: Optional[float] = None,
    ) -> np.ndarray:
        return self.embed_waveform(
            wav_16k,
            rms_norm=rms_norm,
            window_type=window_type,
            scale=scale,
        )
