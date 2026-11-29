"""
Omega-KWS v2.6 Production End-to-End Streaming Wake-Word + Dual-Model Speaker Verification Engine.

Zero-PyTorch, 100% CPU, 0 MB VRAM streaming wake-word + speaker verification runtime:
  - Stage 1: omega_kws_stage1.onnx (150 frames / 24,352 samples, 80ms hops, P=2, CD-10R)
  - Stage 2 Architecture (Fin1_MC_TopK200, zero-padding disabled):
      Model A: campplus_cn_common_fp32.onnx on final 0.800s (12,800 samples)
      Model B: voxceleb_resnet34_LM.onnx on final 1.015s (16,240 samples)
      MC-Cohort: 580x4 = 2,320 vectors (float16) from mc_cohort_2320_fp16.npz
      Symmetric AS-Norm (top_k=200), fusion: z_fused = 0.60 * z_camp + 0.40 * z_res34
  - Zero-Loss Cascade Fast-Path (cascade_enabled=True by default):
      Compute z_camp first (~5 ms); fast-reject (< T_lo) or fast-accept (>= T_hi);
      run ResNet34-LM only inside [T_lo, T_hi) for exact zero-mismatch OR-Gate fusion.
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Sequence

import numpy as np
import soundfile as sf

from omega_kws.frontends import (
    CampPlusONNX,
    Stage1MelState,
    WeSpeakerONNX,
    create_cpu_session,
    l2_normalize,
    to_mono_float32,
)

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_RUNTIME_CONFIG_PATH = MODELS_DIR / "runtime_config.json"
DEFAULT_MC_COHORT_PATH = MODELS_DIR / "mc_cohort_2320_fp16.npz"
DEFAULT_STAGE1_ONNX_PATH = MODELS_DIR / "omega_kws_stage1.onnx"
DEFAULT_STAGE1_MEL_CFG_PATH = MODELS_DIR / "stage1_mel_config.npz"
DEFAULT_CAMP_ONNX_PATH = MODELS_DIR / "campplus_cn_common_fp32.onnx"
DEFAULT_RES34_ONNX_PATH = MODELS_DIR / "voxceleb_resnet34_LM.onnx"
DEFAULT_PROFILES_DIR = PROJECT_ROOT / "profiles"

SCHEMA_VERSION = "2.6"
CAMP_EMB_DIM = 192
RES34_EMB_DIM = 256
MC_COHORT_COUNT = 2320

DEFAULT_PROFILES: dict[str, dict[str, float | int]] = {
    "balanced": {
        "s1_thr": 0.75,
        "s1_persistence": 2,
        "s2_thr": 3.40,
        "accept_cooldown_hops": 19,
        "reject_cooldown_hops": 10,
        "cascade_t_lo": 1.70,
        "cascade_t_hi": 7.65,
    },
    "strict": {
        "s1_thr": 0.75,
        "s1_persistence": 2,
        "s2_thr": 3.90,
        "accept_cooldown_hops": 19,
        "reject_cooldown_hops": 10,
        "cascade_t_lo": 1.70,
        "cascade_t_hi": 8.35,
    },
}

DEFAULT_AUDIO_SV: dict[str, Any] = {
    "sr": 16000,
    "hop_samples": 1280,
    "s1_window_samples": 24352,
    "camp_window_samples": 12800,
    "res34_window_samples": 16240,
    "s2_warmup_samples": 16240,
    "rms_norm": True,
    "target_dbfs": -20.0,
    "max_gain_db": 30.0,
    "res34_window_type": "hamming",
    "res34_scale": 32768.0,
    "asnorm_top_k": 200,
    "alpha_camp": 0.60,
    "alpha_res34": 0.40,
    "cascade_enabled": True,
    "s1_threads": 1,
    "intra_op_num_threads": "auto",
    "inter_op_num_threads": 1,
}

AMBIENT_CAP_RMS = 10.0 ** (-45.0 / 20.0)
AMBIENT_FLOOR_RMS = 10.0 ** (-80.0 / 20.0)
USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


def resolve_intra_op_threads(value: int | str | None = "auto") -> int:
    """Resolve ORT intra_op_num_threads; 'auto' maps to 1 if cpu_count<=2 else 2."""
    if value is None or (isinstance(value, str) and value.strip().lower() == "auto"):
        cpus = os.cpu_count() or 1
        return 1 if cpus <= 2 else 2
    return max(1, int(value))


def compute_matrix_sha256(mat: np.ndarray) -> str:
    """Compute deterministic SHA-256 hex digest of a contiguous float32 matrix."""
    arr = np.ascontiguousarray(mat, dtype=np.float32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def compute_cohort_stats(
    emb_or_mat: np.ndarray,
    cohort: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray] | tuple[float, float]:
    """Compute top-k cohort mean and ddof=0 std (floor 1e-6) for symmetric AS-Norm."""
    arr = np.asarray(emb_or_mat, dtype=np.float32)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[None, :]
    if arr.shape[0] == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    sims = arr @ cohort.T
    k = min(int(top_k), sims.shape[1])
    top_vals = np.partition(sims, -k, axis=1)[:, -k:]
    mu = np.mean(top_vals, axis=1, dtype=np.float64).astype(np.float32)
    sigma = np.maximum(np.std(top_vals, axis=1, ddof=0, dtype=np.float64), 1e-6).astype(np.float32)
    if squeeze:
        return float(mu[0]), float(sigma[0])
    return mu, sigma


def score_asnorm_matrix(
    enroll_templates: np.ndarray,
    test_embs: np.ndarray,
    cohort: np.ndarray,
    top_k: int = 200,
    enroll_stats_cache: tuple[np.ndarray, np.ndarray] | None = None,
    test_stats_cache: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Compute symmetric AS-Norm scores for [E, D] (or [D]) enroll against [N, D] test."""
    squeeze = enroll_templates.ndim == 1
    e_mat = enroll_templates[None, :] if squeeze else np.asarray(enroll_templates, dtype=np.float32)
    t_mat = np.asarray(test_embs, dtype=np.float32)
    if t_mat.ndim == 1:
        t_mat = t_mat[None, :]
    if t_mat.shape[0] == 0:
        empty = np.empty((e_mat.shape[0], 0), dtype=np.float32)
        return empty[0] if squeeze else empty
    raw = (e_mat @ t_mat.T).astype(np.float32)
    mu_e, sig_e = (
        enroll_stats_cache
        if enroll_stats_cache is not None
        else compute_cohort_stats(e_mat, cohort, top_k)
    )
    mu_t, sig_t = (
        test_stats_cache
        if test_stats_cache is not None
        else compute_cohort_stats(t_mat, cohort, top_k)
    )
    z_e = (raw - mu_e[:, None]) / sig_e[:, None]
    z_t = (raw - mu_t[None, :]) / sig_t[None, :]
    scores = (0.5 * (z_e + z_t)).astype(np.float32)
    return scores[0] if squeeze else scores


def load_mc_cohort_fp16(npz_path: str | Path) -> dict[str, Any]:
    """Load float16 MC-Cohort NPZ, cast to normalized float32, and validate shapes/hashes."""
    p = Path(npz_path)
    if not p.is_file():
        raise FileNotFoundError(f"MC-Cohort NPZ not found: {p}")
    z = np.load(str(p), allow_pickle=False)
    for req in ("camp_w0800_f16", "res34_w1015_f16"):
        if req not in z.files:
            raise KeyError(f"Missing '{req}' in MC-Cohort NPZ: {p}")
    camp_f16 = z["camp_w0800_f16"]
    res34_f16 = z["res34_w1015_f16"]
    if camp_f16.ndim != 2 or camp_f16.shape[1] != CAMP_EMB_DIM:
        raise ValueError(f"Invalid camp_w0800_f16 shape: {camp_f16.shape}")
    if res34_f16.ndim != 2 or res34_f16.shape[1] != RES34_EMB_DIM:
        raise ValueError(f"Invalid res34_w1015_f16 shape: {res34_f16.shape}")
    if camp_f16.shape[0] != res34_f16.shape[0]:
        raise ValueError(f"Cohort row mismatch: {camp_f16.shape[0]} vs {res34_f16.shape[0]}")

    camp_f32 = l2_normalize(camp_f16.astype(np.float32))
    res34_f32 = l2_normalize(res34_f16.astype(np.float32))
    if not (bool(np.all(np.isfinite(camp_f32))) and bool(np.all(np.isfinite(res34_f32)))):
        raise ValueError(f"Non-finite values in MC-Cohort NPZ: {p}")

    camp_sha = compute_matrix_sha256(camp_f32)
    res34_sha = compute_matrix_sha256(res34_f32)
    if "camp_w0800_sha256" in z.files and str(z["camp_w0800_sha256"]) != camp_sha:
        raise ValueError("camp_w0800_sha256 mismatch in MC-Cohort NPZ")
    if "res34_w1015_sha256" in z.files and str(z["res34_w1015_sha256"]) != res34_sha:
        raise ValueError("res34_w1015_sha256 mismatch in MC-Cohort NPZ")

    return {
        "camp_w0800": camp_f32,
        "res34_w1015": res34_f32,
        "camp_sha256": camp_sha,
        "res34_sha256": res34_sha,
        "top_k": int(z["top_k"]) if "top_k" in z.files else 200,
        "alpha_camp": float(z["alpha_camp"]) if "alpha_camp" in z.files else 0.60,
        "alpha_res34": float(z["alpha_res34"]) if "alpha_res34" in z.files else 0.40,
    }


def _rms_linear(wav: np.ndarray) -> float:
    if wav.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(wav, dtype=np.float64)) + 1e-16))


def _normalize_mic_name(name: str | None) -> str:
    clean = str(name or "").strip()
    clean = " ".join(clean.split()).encode("ascii", errors="replace").decode("ascii")
    return clean


def _estimate_clip_ambient_floor(wav: np.ndarray, length: int) -> np.ndarray:
    """Build deterministic non-zero ambient floor buffer of `length` samples from `wav`."""
    if length <= 0:
        return np.empty(0, dtype=np.float32)
    x = np.asarray(wav, dtype=np.float32)
    if len(x) >= 400:
        frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
        frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1) + 1e-16)
        p10 = float(np.percentile(frame_rms, 10))
        q_start = int(np.argmin(frame_rms)) * 160
        quiet_seg = x[q_start : q_start + 400]
    else:
        p10 = _rms_linear(x)
        quiet_seg = x

    target_rms = float(min(max(p10, AMBIENT_FLOOR_RMS), AMBIENT_CAP_RMS))
    seg_rms = _rms_linear(quiet_seg)
    if seg_rms > 1e-8 and len(quiet_seg) >= 32:
        scaled = (quiet_seg * np.float32(target_rms / seg_rms)).astype(np.float32)
        reps = int(math.ceil(length / float(len(scaled))))
        out = np.tile(scaled, reps)[:length]
    else:
        rng = np.random.default_rng(42)
        out = rng.normal(0.0, target_rms, size=length).astype(np.float32)
    return np.ascontiguousarray(np.clip(out, -1.0, 1.0), dtype=np.float32)


def _resolve_config_path(raw_path: str | Path, base_root: Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    cand = (base_root / p).resolve()
    if cand.exists():
        return cand
    return (PROJECT_ROOT / p).resolve()


def _infer_project_root_from_config(config_path: Path) -> Path:
    resolved = config_path.resolve()
    for parent in resolved.parents:
        if (parent / "models").is_dir() and (parent / "omega_kws").is_dir():
            return parent
        if parent.name == "models":
            return parent.parent
    return PROJECT_ROOT


@dataclass(frozen=True)
class TriggerEvent:
    """Structured event emitted whenever Stage 1 fires after warmup and cooldown."""

    accepted: bool
    user_id: str | None
    z_fused: float | None
    z_camp: float | None
    z_res34: float | None
    path: str
    s1_prob: float
    stage1_ms: float
    stage2_ms: float
    profile_name: str
    timestamp_s: float
    hop_index: int
    stage2_enabled: bool = True
    best_candidate_user: str | None = None
    best_score: float = 0.0
    user_scores: dict[str, float] = field(default_factory=dict)
    user_z_camp: dict[str, float] = field(default_factory=dict)
    user_z_res34: dict[str, float] | None = None
    reject_reason: str | None = None
    audio_w1015: np.ndarray | None = None

    @property
    def matched_user(self) -> str | None:
        return self.user_id

    @property
    def stage1_prob(self) -> float:
        return self.s1_prob

    @property
    def s1_infer_ms(self) -> float:
        return self.stage1_ms

    @property
    def s2_infer_ms(self) -> float:
        return self.stage2_ms

    def to_dict(self, include_audio: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "accepted": bool(self.accepted),
            "user_id": self.user_id,
            "z_fused": self.z_fused,
            "z_camp": self.z_camp,
            "z_res34": self.z_res34,
            "path": self.path,
            "s1_prob": float(self.s1_prob),
            "stage1_ms": float(self.stage1_ms),
            "stage2_ms": float(self.stage2_ms),
            "profile_name": self.profile_name,
            "timestamp_s": float(self.timestamp_s),
            "hop_index": int(self.hop_index),
            "stage2_enabled": bool(self.stage2_enabled),
            "best_candidate_user": self.best_candidate_user,
            "best_score": float(self.best_score),
            "user_scores": dict(self.user_scores),
            "user_z_camp": dict(self.user_z_camp),
            "user_z_res34": dict(self.user_z_res34) if self.user_z_res34 is not None else None,
            "reject_reason": self.reject_reason,
        }
        if include_audio and self.audio_w1015 is not None:
            payload["audio_w1015"] = self.audio_w1015.tolist()
        return payload


@dataclass
class ModelVoiceprint:
    """Single-model voiceprint block stored inside UserVoiceprint."""

    embedding: np.ndarray
    enroll_mu: float
    enroll_sigma: float
    cohort_sha256: str
    clip_embeddings: np.ndarray
    intra_cos_min: float
    intra_cos_mean: float
    expected_dim: int = CAMP_EMB_DIM

    def __post_init__(self) -> None:
        vec = np.asarray(self.embedding, dtype=np.float32).reshape(-1)
        if vec.shape != (self.expected_dim,):
            raise ValueError(f"Expected ({self.expected_dim},) embedding, got {vec.shape}")
        if not bool(np.all(np.isfinite(vec))):
            raise ValueError("Non-finite values in voiceprint centroid")
        self.embedding = l2_normalize(vec)

        clips = np.asarray(self.clip_embeddings, dtype=np.float32)
        if clips.ndim == 1:
            clips = clips[None, :]
        if clips.ndim != 2 or clips.shape[1] != self.expected_dim or clips.shape[0] < 1:
            raise ValueError(
                f"Expected [N, {self.expected_dim}] clip_embeddings (N>=1), got {clips.shape}"
            )
        if not bool(np.all(np.isfinite(clips))):
            raise ValueError("Non-finite values in per-clip embeddings")
        self.clip_embeddings = l2_normalize(clips)

        self.enroll_mu = float(self.enroll_mu)
        self.enroll_sigma = max(float(self.enroll_sigma), 1e-6)
        self.cohort_sha256 = str(self.cohort_sha256)
        self.intra_cos_min = float(self.intra_cos_min)
        self.intra_cos_mean = float(self.intra_cos_mean)

    def to_dict(self) -> dict[str, Any]:
        return {
            "embedding": [float(v) for v in self.embedding.tolist()],
            "enroll_mu": float(self.enroll_mu),
            "enroll_sigma": float(self.enroll_sigma),
            "cohort_sha256": self.cohort_sha256,
            "clip_embeddings": [[float(v) for v in row] for row in self.clip_embeddings.tolist()],
            "intra_cos_min": float(self.intra_cos_min),
            "intra_cos_mean": float(self.intra_cos_mean),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], expected_dim: int) -> ModelVoiceprint:
        return cls(
            embedding=np.asarray(data["embedding"], dtype=np.float32),
            enroll_mu=float(data["enroll_mu"]),
            enroll_sigma=float(data["enroll_sigma"]),
            cohort_sha256=str(data["cohort_sha256"]),
            clip_embeddings=np.asarray(data["clip_embeddings"], dtype=np.float32),
            intra_cos_min=float(data["intra_cos_min"]),
            intra_cos_mean=float(data["intra_cos_mean"]),
            expected_dim=expected_dim,
        )


@dataclass
class UserVoiceprint:
    """Dual-model enrolled speaker profile (v2.6 schema) with MC-Cohort AS-Norm stats."""

    user_id: str
    camp_w0800: ModelVoiceprint
    res34_w1015: ModelVoiceprint
    asnorm_top_k: int
    n_clips: int
    created_utc: str
    mic_rms_dbfs_median: float
    mic_device_name: str = "unknown"
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.user_id = str(self.user_id).strip()
        if not self.user_id:
            raise ValueError("user_id must be non-empty")
        self.asnorm_top_k = int(self.asnorm_top_k)
        self.n_clips = int(self.n_clips)
        self.created_utc = str(self.created_utc)
        self.mic_rms_dbfs_median = float(self.mic_rms_dbfs_median)
        self.mic_device_name = _normalize_mic_name(self.mic_device_name) or "unknown"
        self.schema_version = str(self.schema_version)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "user_id": self.user_id,
            "mic_device_name": self.mic_device_name,
            "asnorm_top_k": int(self.asnorm_top_k),
            "n_clips": int(self.n_clips),
            "created_utc": self.created_utc,
            "mic_rms_dbfs_median": float(self.mic_rms_dbfs_median),
            "camp_w0800": self.camp_w0800.to_dict(),
            "res34_w1015": self.res34_w1015.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UserVoiceprint:
        if "camp_w0800" not in data or "res34_w1015" not in data:
            raise KeyError("Profile JSON is missing v2.6 'camp_w0800' / 'res34_w1015' blocks")
        return cls(
            user_id=str(data["user_id"]),
            camp_w0800=ModelVoiceprint.from_dict(data["camp_w0800"], CAMP_EMB_DIM),
            res34_w1015=ModelVoiceprint.from_dict(data["res34_w1015"], RES34_EMB_DIM),
            asnorm_top_k=int(data["asnorm_top_k"]),
            n_clips=int(data["n_clips"]),
            created_utc=str(data["created_utc"]),
            mic_rms_dbfs_median=float(data["mic_rms_dbfs_median"]),
            mic_device_name=str(data.get("mic_device_name", "unknown")),
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
        )

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def load_json(cls, path: str | Path) -> UserVoiceprint:
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Profile JSON not found: {in_path}")
        raw = json.loads(in_path.read_text(encoding="utf-8"))
        return cls.from_dict(raw)


class OmegaKWSEngine:
    """
    Thread-safe, zero-PyTorch, 100% CPU streaming wake-word + speaker verification engine (v2.6):
      - Stage 1: omega_kws_stage1.onnx (80ms hops, P=2, CD-10R)
      - Stage 2: Dual-model asymmetric fusion (CAM++ w0800 + ResNet34-LM w1015)
                 with MC-Cohort 2,320 top_k=200 AS-Norm and zero-loss cascade OR-Gate.
    """

    def __init__(
        self,
        config_path: str | Path | None = DEFAULT_RUNTIME_CONFIG_PATH,
        profile: str | None = None,
        preset: str | None = None,
        profiles_dir: str | Path | None = None,
        s1_onnx: str | Path | None = None,
        s1_mel_config: str | Path | None = None,
        camp_onnx: str | Path | None = None,
        res34_onnx: str | Path | None = None,
        mc_cohort_npz: str | Path | None = None,
        s1_thr: float | None = None,
        s1_persistence: int | None = None,
        s2_thr: float | None = None,
        accept_cooldown_hops: int | None = None,
        reject_cooldown_hops: int | None = None,
        asnorm_top_k: int | None = None,
        alpha_camp: float | None = None,
        alpha_res34: float | None = None,
        cascade_enabled: bool | None = None,
        cascade_t_lo: float | None = None,
        cascade_t_hi: float | None = None,
        intra_op_num_threads: int | str | None = None,
        s1_threads: int | str | None = None,
        s2_threads: int | str | None = None,
        rms_norm: bool | None = None,
        target_dbfs: float | None = None,
        max_gain_db: float | None = None,
        allow_unauthenticated_fallback: bool = False,
    ) -> None:
        self._lock = threading.RLock()

        cfg_data: dict[str, Any] = {}
        base_root = PROJECT_ROOT
        if config_path is not None:
            cfg_p = Path(config_path)
            if cfg_p.is_file():
                cfg_data = json.loads(cfg_p.read_text(encoding="utf-8"))
                base_root = _infer_project_root_from_config(cfg_p)
            elif cfg_p != DEFAULT_RUNTIME_CONFIG_PATH:
                raise FileNotFoundError(f"Runtime config not found: {cfg_p}")

        cfg_paths = cfg_data.get("paths", {})
        cfg_profiles = cfg_data.get("profiles", DEFAULT_PROFILES)
        cfg_audio = cfg_data.get("audio_sv", DEFAULT_AUDIO_SV)
        chosen_profile = profile or preset or str(cfg_data.get("default_profile", "balanced"))
        if chosen_profile not in cfg_profiles:
            raise ValueError(f"Unknown profile '{chosen_profile}'. Available: {sorted(cfg_profiles)}")
        p_cfg = cfg_profiles[chosen_profile]

        self.profile_name = str(chosen_profile)
        self.s1_onnx_path = (
            Path(s1_onnx)
            if s1_onnx is not None
            else _resolve_config_path(cfg_paths.get("s1_onnx", DEFAULT_STAGE1_ONNX_PATH), base_root)
        )
        self.s1_mel_config_path = (
            Path(s1_mel_config)
            if s1_mel_config is not None
            else _resolve_config_path(cfg_paths.get("s1_mel_config", DEFAULT_STAGE1_MEL_CFG_PATH), base_root)
        )
        self.camp_onnx_path = (
            Path(camp_onnx)
            if camp_onnx is not None
            else _resolve_config_path(cfg_paths.get("camp_onnx", DEFAULT_CAMP_ONNX_PATH), base_root)
        )
        self.res34_onnx_path = (
            Path(res34_onnx)
            if res34_onnx is not None
            else _resolve_config_path(cfg_paths.get("res34_onnx", DEFAULT_RES34_ONNX_PATH), base_root)
        )
        self.mc_cohort_npz_path = (
            Path(mc_cohort_npz)
            if mc_cohort_npz is not None
            else _resolve_config_path(cfg_paths.get("mc_cohort_npz", DEFAULT_MC_COHORT_PATH), base_root)
        )

        self.sr = int(cfg_audio.get("sr", 16000))
        self.hop_samples = int(cfg_audio.get("hop_samples", 1280))
        self.s1_window_samples = int(cfg_audio.get("s1_window_samples", 24352))
        self.camp_window_samples = int(cfg_audio.get("camp_window_samples", 12800))
        self.res34_window_samples = int(cfg_audio.get("res34_window_samples", 16240))
        self.s2_warmup_samples = int(
            cfg_audio.get("s2_warmup_samples", max(self.camp_window_samples, self.res34_window_samples))
        )
        self.s2_window_samples = self.res34_window_samples

        self.rms_norm = bool(cfg_audio.get("rms_norm", True) if rms_norm is None else rms_norm)
        self.target_dbfs = float(cfg_audio.get("target_dbfs", -20.0) if target_dbfs is None else target_dbfs)
        self.max_gain_db = float(cfg_audio.get("max_gain_db", 30.0) if max_gain_db is None else max_gain_db)
        self.res34_window_type = str(cfg_audio.get("res34_window_type", "hamming"))
        self.res34_scale = float(cfg_audio.get("res34_scale", 32768.0))
        self.asnorm_top_k = int(cfg_audio.get("asnorm_top_k", 200) if asnorm_top_k is None else asnorm_top_k)

        self.alpha_camp = float(cfg_audio.get("alpha_camp", 0.60) if alpha_camp is None else alpha_camp)
        self.alpha_res34 = float(cfg_audio.get("alpha_res34", 0.40) if alpha_res34 is None else alpha_res34)
        if abs((self.alpha_camp + self.alpha_res34) - 1.0) > 1e-4:
            raise ValueError(f"Fusion weights must sum to 1.0, got {self.alpha_camp} + {self.alpha_res34}")

        self.inter_op_num_threads = int(cfg_audio.get("inter_op_num_threads", 1))
        if self.inter_op_num_threads != 1:
            raise ValueError(f"inter_op_num_threads must be 1 for CPU lock, got {self.inter_op_num_threads}")

        raw_s1_threads = cfg_audio.get("s1_threads", 1) if s1_threads is None else s1_threads
        raw_s2_threads = (
            s2_threads
            if s2_threads is not None
            else (
                intra_op_num_threads
                if intra_op_num_threads is not None
                else cfg_audio.get("intra_op_num_threads", "auto")
            )
        )
        self.s1_threads = resolve_intra_op_threads(raw_s1_threads)
        self.s2_threads = resolve_intra_op_threads(raw_s2_threads)
        self.intra_op_num_threads = self.s2_threads

        self.s1_thr = float(p_cfg["s1_thr"] if s1_thr is None else s1_thr)
        self.s1_persistence = int(p_cfg["s1_persistence"] if s1_persistence is None else s1_persistence)
        self.s2_thr = float(p_cfg["s2_thr"] if s2_thr is None else s2_thr)
        self.accept_cooldown_hops = int(
            p_cfg["accept_cooldown_hops"] if accept_cooldown_hops is None else accept_cooldown_hops
        )
        self.reject_cooldown_hops = int(
            p_cfg["reject_cooldown_hops"] if reject_cooldown_hops is None else reject_cooldown_hops
        )

        self.cascade_enabled = bool(
            cfg_audio.get("cascade_enabled", True) if cascade_enabled is None else cascade_enabled
        )
        self.cascade_t_lo = float(p_cfg["cascade_t_lo"] if cascade_t_lo is None else cascade_t_lo)
        self.cascade_t_hi = float(p_cfg["cascade_t_hi"] if cascade_t_hi is None else cascade_t_hi)
        if self.cascade_t_lo >= self.cascade_t_hi:
            raise ValueError(f"Invalid cascade bounds: T_lo={self.cascade_t_lo} >= T_hi={self.cascade_t_hi}")

        self.allow_unauthenticated_fallback = bool(allow_unauthenticated_fallback)
        if self.s1_persistence < 1:
            raise ValueError(f"s1_persistence must be >= 1, got {self.s1_persistence}")
        if self.accept_cooldown_hops < 0 or self.reject_cooldown_hops < 0:
            raise ValueError("Cooldown hops must be >= 0")

        for req_file, label in (
            (self.s1_onnx_path, "Stage 1 ONNX"),
            (self.s1_mel_config_path, "Stage 1 mel config NPZ"),
            (self.camp_onnx_path, "Stage 2 CAM++ ONNX"),
            (self.res34_onnx_path, "Stage 2 ResNet34-LM ONNX"),
            (self.mc_cohort_npz_path, "MC-Cohort FP16 NPZ"),
        ):
            if not req_file.is_file():
                raise FileNotFoundError(f"{label} not found: {req_file}")

        self._mel_state = Stage1MelState.from_npz(self.s1_mel_config_path)
        self._mel_params = {
            "mel_fb": self._mel_state.mel_fb_t.T.copy(),
            "padded_window": self._mel_state.padded_window.copy(),
            "n_fft": self._mel_state.n_fft,
            "hop_length": self._mel_state.hop_length,
            "n_mels": self._mel_state.n_mels,
            "n_frames": self._mel_state.n_frames,
            "eps": self._mel_state.eps,
            "norm_offset": self._mel_state.norm_offset,
            "norm_scale": self._mel_state.norm_scale,
        }

        self._s1_sess = create_cpu_session(self.s1_onnx_path, intra_threads=self.s1_threads)
        self._s1_in_name = self._s1_sess.get_inputs()[0].name
        self._s1_out_name = self._s1_sess.get_outputs()[0].name

        self._camp = CampPlusONNX(
            onnx_path=self.camp_onnx_path,
            intra_threads=self.s2_threads,
            rms_norm=self.rms_norm,
            target_dbfs=self.target_dbfs,
            max_gain_db=self.max_gain_db,
        )
        self._res34 = WeSpeakerONNX(
            onnx_path=self.res34_onnx_path,
            intra_threads=self.s2_threads,
            rms_norm=self.rms_norm,
            window_type=self.res34_window_type,
            scale=self.res34_scale,
            target_dbfs=self.target_dbfs,
            max_gain_db=self.max_gain_db,
        )

        coh_bundle = load_mc_cohort_fp16(self.mc_cohort_npz_path)
        self.camp_cohort_embs = coh_bundle["camp_w0800"]
        self.res34_cohort_embs = coh_bundle["res34_w1015"]
        self.camp_cohort_sha256 = coh_bundle["camp_sha256"]
        self.res34_cohort_sha256 = coh_bundle["res34_sha256"]
        self.asnorm_top_k = min(self.asnorm_top_k, self.camp_cohort_embs.shape[0])

        self._profiles: dict[str, UserVoiceprint] = {}
        self._user_ids: list[str] = []
        self._camp_matrix = np.empty((0, CAMP_EMB_DIM), dtype=np.float32)
        self._camp_mu = np.empty(0, dtype=np.float32)
        self._camp_sigma = np.empty(0, dtype=np.float32)
        self._res34_matrix = np.empty((0, RES34_EMB_DIM), dtype=np.float32)
        self._res34_mu = np.empty(0, dtype=np.float32)
        self._res34_sigma = np.empty(0, dtype=np.float32)

        self._ring_capacity = max(
            self.s1_window_samples,
            self.camp_window_samples,
            self.res34_window_samples,
            4 * self.sr,
        )
        self._ring_buf = np.zeros(self._ring_capacity, dtype=np.float32)
        self._ring_write_idx = 0
        self._ring_filled = 0
        self._pcm_buf = np.empty(0, dtype=np.float32)
        self._consec = 0
        self._cooldown = 0
        self._hop_index = 0
        self.last_s1_prob = 0.0
        self.last_s1_infer_ms = 0.0
        self.last_s2_infer_ms = 0.0
        self.last_rms = 0.0

        if profiles_dir is not None:
            self.load_profiles_dir(profiles_dir)

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = DEFAULT_RUNTIME_CONFIG_PATH,
        profile: str | None = None,
        preset: str | None = None,
        profiles_dir: str | Path | None = None,
        s1_thr: float | None = None,
        s2_thr: float | None = None,
        cascade_enabled: bool | None = None,
        intra_op_num_threads: int | str | None = None,
        allow_unauthenticated_fallback: bool = False,
    ) -> OmegaKWSEngine:
        return cls(
            config_path=config_path,
            profile=profile,
            preset=preset,
            profiles_dir=profiles_dir,
            s1_thr=s1_thr,
            s2_thr=s2_thr,
            cascade_enabled=cascade_enabled,
            intra_op_num_threads=intra_op_num_threads,
            allow_unauthenticated_fallback=allow_unauthenticated_fallback,
        )

    @property
    def preset_name(self) -> str:
        return self.profile_name

    @property
    def s1_providers(self) -> list[str]:
        return list(self._s1_sess.get_providers())

    @property
    def camp_providers(self) -> list[str]:
        return list(self._camp.session.get_providers())

    @property
    def res34_providers(self) -> list[str]:
        return list(self._res34.session.get_providers())

    @property
    def s2_providers(self) -> list[str]:
        return sorted(set(self.camp_providers) | set(self.res34_providers))

    @property
    def cooldown_remaining(self) -> int:
        with self._lock:
            return int(self._cooldown)

    @property
    def buffer_warmed(self) -> bool:
        with self._lock:
            return self._ring_filled >= self.s2_warmup_samples

    def _rebuild_profile_cache(self) -> None:
        self._user_ids = sorted(self._profiles.keys())
        if not self._user_ids:
            self._camp_matrix = np.empty((0, CAMP_EMB_DIM), dtype=np.float32)
            self._camp_mu = np.empty(0, dtype=np.float32)
            self._camp_sigma = np.empty(0, dtype=np.float32)
            self._res34_matrix = np.empty((0, RES34_EMB_DIM), dtype=np.float32)
            self._res34_mu = np.empty(0, dtype=np.float32)
            self._res34_sigma = np.empty(0, dtype=np.float32)
            return

        self._camp_matrix = np.ascontiguousarray(
            np.stack([self._profiles[u].camp_w0800.embedding for u in self._user_ids], axis=0),
            dtype=np.float32,
        )
        self._camp_mu = np.asarray(
            [self._profiles[u].camp_w0800.enroll_mu for u in self._user_ids], dtype=np.float32
        )
        self._camp_sigma = np.asarray(
            [self._profiles[u].camp_w0800.enroll_sigma for u in self._user_ids], dtype=np.float32
        )
        self._res34_matrix = np.ascontiguousarray(
            np.stack([self._profiles[u].res34_w1015.embedding for u in self._user_ids], axis=0),
            dtype=np.float32,
        )
        self._res34_mu = np.asarray(
            [self._profiles[u].res34_w1015.enroll_mu for u in self._user_ids], dtype=np.float32
        )
        self._res34_sigma = np.asarray(
            [self._profiles[u].res34_w1015.enroll_sigma for u in self._user_ids], dtype=np.float32
        )

    def add_profile(self, profile: UserVoiceprint) -> bool:
        """
        Register or update an enrolled v2.6 voiceprint.
        Recomputes cohort stats automatically if either cohort SHA-256 or top_k differs.
        Returns True if stored cohort stats matched without recomputation, False otherwise.
        """
        with self._lock:
            matched_hash = (
                profile.camp_w0800.cohort_sha256 == self.camp_cohort_sha256
                and profile.res34_w1015.cohort_sha256 == self.res34_cohort_sha256
                and int(profile.asnorm_top_k) == int(self.asnorm_top_k)
            )
            if not matched_hash:
                mu_c, sig_c = compute_cohort_stats(
                    profile.camp_w0800.embedding, self.camp_cohort_embs, self.asnorm_top_k
                )
                mu_r, sig_r = compute_cohort_stats(
                    profile.res34_w1015.embedding, self.res34_cohort_embs, self.asnorm_top_k
                )
                profile = UserVoiceprint(
                    user_id=profile.user_id,
                    camp_w0800=ModelVoiceprint(
                        embedding=profile.camp_w0800.embedding,
                        enroll_mu=float(mu_c),
                        enroll_sigma=float(sig_c),
                        cohort_sha256=self.camp_cohort_sha256,
                        clip_embeddings=profile.camp_w0800.clip_embeddings,
                        intra_cos_min=profile.camp_w0800.intra_cos_min,
                        intra_cos_mean=profile.camp_w0800.intra_cos_mean,
                        expected_dim=CAMP_EMB_DIM,
                    ),
                    res34_w1015=ModelVoiceprint(
                        embedding=profile.res34_w1015.embedding,
                        enroll_mu=float(mu_r),
                        enroll_sigma=float(sig_r),
                        cohort_sha256=self.res34_cohort_sha256,
                        clip_embeddings=profile.res34_w1015.clip_embeddings,
                        intra_cos_min=profile.res34_w1015.intra_cos_min,
                        intra_cos_mean=profile.res34_w1015.intra_cos_mean,
                        expected_dim=RES34_EMB_DIM,
                    ),
                    asnorm_top_k=self.asnorm_top_k,
                    n_clips=profile.n_clips,
                    created_utc=profile.created_utc,
                    mic_rms_dbfs_median=profile.mic_rms_dbfs_median,
                    mic_device_name=profile.mic_device_name,
                    schema_version=profile.schema_version,
                )
            self._profiles[profile.user_id] = profile
            self._rebuild_profile_cache()
            return matched_hash

    def remove_profile(self, user_id: str) -> bool:
        with self._lock:
            existed = user_id in self._profiles
            if existed:
                del self._profiles[user_id]
                self._rebuild_profile_cache()
            return existed

    def list_users(self) -> list[str]:
        with self._lock:
            return list(self._user_ids)

    def get_profile(self, user_id: str) -> UserVoiceprint | None:
        with self._lock:
            return self._profiles.get(user_id)

    def load_profiles_dir(self, profiles_dir: str | Path) -> list[str]:
        """Load all *_v26.json voiceprints from a directory into the engine."""
        p_dir = Path(profiles_dir)
        with self._lock:
            if not p_dir.is_dir():
                return []
            loaded: list[str] = []
            for json_path in sorted(p_dir.glob("*_v26.json")):
                vp = UserVoiceprint.load_json(json_path)
                self.add_profile(vp)
                loaded.append(vp.user_id)
            return loaded

    def check_mic_match(self, active_mic_name: str) -> dict[str, Any]:
        """Compare active microphone device name against each enrolled profile's mic_device_name."""
        active_clean = _normalize_mic_name(active_mic_name)
        active_key = active_clean.lower()
        with self._lock:
            users_status: dict[str, dict[str, str]] = {}
            warnings: list[str] = []
            for uid in self._user_ids:
                enrolled_raw = _normalize_mic_name(self._profiles[uid].mic_device_name)
                enrolled_key = enrolled_raw.lower()
                if not enrolled_raw or enrolled_key in ("unknown", "unknown_migrated"):
                    status = "unknown_enrolled_mic"
                    warnings.append(
                        f"User '{uid}' mic_device_name is '{enrolled_raw or 'unknown'}' "
                        f"(active mic: '{active_clean}'); re-enroll on active mic if recall drops."
                    )
                elif enrolled_key != active_key:
                    status = "mismatch"
                    warnings.append(
                        f"Mic mismatch for '{uid}': enrolled='{enrolled_raw}' vs active='{active_clean}'."
                    )
                else:
                    status = "match"
                users_status[uid] = {"enrolled_mic": enrolled_raw, "status": status}

            return {
                "matched": len(warnings) == 0,
                "has_warning": len(warnings) > 0,
                "active_mic_name": active_clean,
                "users": users_status,
                "warnings": warnings,
            }

    def reset(self) -> None:
        """Reset streaming audio ring buffer, mel state, persistence, and cooldown."""
        with self._lock:
            self._mel_state.reset()
            self._ring_buf.fill(0.0)
            self._ring_write_idx = 0
            self._ring_filled = 0
            self._pcm_buf = np.empty(0, dtype=np.float32)
            self._consec = 0
            self._cooldown = 0
            self._hop_index = 0
            self.last_s1_prob = 0.0
            self.last_s1_infer_ms = 0.0
            self.last_s2_infer_ms = 0.0
            self.last_rms = 0.0

    def _push_ring(self, samples: np.ndarray) -> None:
        n = len(samples)
        if n == 0:
            return
        cap = self._ring_capacity
        if n >= cap:
            self._ring_buf[:] = samples[-cap:]
            self._ring_write_idx = 0
            self._ring_filled = cap
            return

        end = self._ring_write_idx + n
        if end <= cap:
            self._ring_buf[self._ring_write_idx : end] = samples
        else:
            first = cap - self._ring_write_idx
            self._ring_buf[self._ring_write_idx :] = samples[:first]
            self._ring_buf[: n - first] = samples[first:]
        self._ring_write_idx = end % cap
        self._ring_filled = min(cap, self._ring_filled + n)

    def _slice_ring_last(self, n_samples: int) -> np.ndarray:
        if self._ring_filled < n_samples:
            raise RuntimeError(
                f"Ring buffer not warm: filled={self._ring_filled} < required={n_samples}"
            )
        w = self._ring_write_idx
        start = (w - n_samples) % self._ring_capacity
        if start < w:
            return np.ascontiguousarray(self._ring_buf[start:w].copy(), dtype=np.float32)
        return np.ascontiguousarray(
            np.concatenate([self._ring_buf[start:], self._ring_buf[:w]]),
            dtype=np.float32,
        )

    def _score_model_users(
        self,
        test_emb: np.ndarray,
        enroll_mat: np.ndarray,
        enroll_mu: np.ndarray,
        enroll_sigma: np.ndarray,
        cohort: np.ndarray,
    ) -> dict[str, float]:
        if not self._user_ids:
            return {}
        scores = score_asnorm_matrix(
            enroll_templates=enroll_mat,
            test_embs=test_emb,
            cohort=cohort,
            top_k=self.asnorm_top_k,
            enroll_stats_cache=(enroll_mu, enroll_sigma),
        )
        return {uid: float(scores[i]) for i, uid in enumerate(self._user_ids)}

    def _evaluate_stage2_windows(self, w0800: np.ndarray, w1015: np.ndarray) -> dict[str, Any]:
        """Run Stage 2 OR-Gate cascade or full fusion on aligned w0800 (12,800) and w1015 (16,240)."""
        emb_camp = self._camp.embed_waveform(w0800)
        z_camp_map = self._score_model_users(
            emb_camp, self._camp_matrix, self._camp_mu, self._camp_sigma, self.camp_cohort_embs
        )
        best_camp_uid = max(z_camp_map, key=z_camp_map.__getitem__)
        best_camp_val = float(z_camp_map[best_camp_uid])

        if self.cascade_enabled:
            if best_camp_val < self.cascade_t_lo:
                return {
                    "accepted": False,
                    "user_id": None,
                    "best_candidate_user": best_camp_uid,
                    "z_fused": None,
                    "z_camp": best_camp_val,
                    "z_res34": None,
                    "best_score": best_camp_val,
                    "path": "fast_reject",
                    "user_scores": z_camp_map,
                    "user_z_camp": z_camp_map,
                    "user_z_res34": None,
                    "reject_reason": "below_threshold",
                }
            if best_camp_val >= self.cascade_t_hi:
                return {
                    "accepted": True,
                    "user_id": best_camp_uid,
                    "best_candidate_user": best_camp_uid,
                    "z_fused": None,
                    "z_camp": best_camp_val,
                    "z_res34": None,
                    "best_score": best_camp_val,
                    "path": "fast_accept",
                    "user_scores": z_camp_map,
                    "user_z_camp": z_camp_map,
                    "user_z_res34": None,
                    "reject_reason": None,
                }

        emb_res34 = self._res34.embed_waveform(w1015)
        z_res34_map = self._score_model_users(
            emb_res34, self._res34_matrix, self._res34_mu, self._res34_sigma, self.res34_cohort_embs
        )
        z_fused_map = {
            uid: float(self.alpha_camp * z_camp_map[uid] + self.alpha_res34 * z_res34_map[uid])
            for uid in self._user_ids
        }
        best_uid = max(z_fused_map, key=z_fused_map.__getitem__)
        best_fused = float(z_fused_map[best_uid])
        accepted = best_fused >= self.s2_thr
        return {
            "accepted": accepted,
            "user_id": best_uid if accepted else None,
            "best_candidate_user": best_uid,
            "z_fused": best_fused,
            "z_camp": float(z_camp_map[best_uid]),
            "z_res34": float(z_res34_map[best_uid]),
            "best_score": best_fused,
            "path": "full_fusion",
            "user_scores": z_fused_map,
            "user_z_camp": z_camp_map,
            "user_z_res34": z_res34_map,
            "reject_reason": None if accepted else "below_threshold",
        }

    def score_trigger_audio(self, wav_1015_or_1522: np.ndarray) -> dict[str, Any]:
        """Score an aligned >= 16,240-sample trigger buffer without modifying streaming state."""
        wav = to_mono_float32(wav_1015_or_1522)
        if len(wav) < self.res34_window_samples:
            raise ValueError(
                f"Expected >= {self.res34_window_samples} samples, got {len(wav)}"
            )
        w0800 = np.ascontiguousarray(wav[-self.camp_window_samples :], dtype=np.float32)
        w1015 = np.ascontiguousarray(wav[-self.res34_window_samples :], dtype=np.float32)
        with self._lock:
            if not self._user_ids:
                raise RuntimeError("No enrolled profiles loaded")
            t0 = time.perf_counter()
            res = self._evaluate_stage2_windows(w0800, w1015)
            res["stage2_ms"] = (time.perf_counter() - t0) * 1000.0
            return res

    def _step_hop(self, hop_chunk: np.ndarray, capture_audio: bool) -> TriggerEvent | None:
        self._push_ring(hop_chunk)
        self.last_rms = float(np.sqrt(np.mean(np.square(hop_chunk, dtype=np.float64)) + 1e-12))

        t0 = time.perf_counter()
        mel = self._mel_state.push_hop(hop_chunk)
        prob = float(self._s1_sess.run([self._s1_out_name], {self._s1_in_name: mel})[0][0, 0])
        s1_ms = (time.perf_counter() - t0) * 1000.0
        self.last_s1_prob = prob
        self.last_s1_infer_ms = s1_ms

        cur_hop = self._hop_index
        self._hop_index += 1

        if self._cooldown > 0:
            self._cooldown -= 1
            self._consec = 0
            return None

        if self._ring_filled < self.s2_warmup_samples:
            self._consec = 0
            return None

        if prob >= self.s1_thr:
            self._consec += 1
        else:
            self._consec = 0
            return None

        if self._consec < self.s1_persistence:
            return None

        self._consec = 0
        timestamp_s = ((cur_hop + 1) * self.hop_samples) / float(self.sr)
        w1015 = self._slice_ring_last(self.res34_window_samples)

        if not self._user_ids:
            self.last_s2_infer_ms = 0.0
            if self.allow_unauthenticated_fallback:
                self._cooldown = self.accept_cooldown_hops
                return TriggerEvent(
                    accepted=True,
                    user_id=None,
                    z_fused=None,
                    z_camp=None,
                    z_res34=None,
                    path="fast_accept",
                    s1_prob=prob,
                    stage1_ms=s1_ms,
                    stage2_ms=0.0,
                    profile_name=self.profile_name,
                    timestamp_s=timestamp_s,
                    hop_index=cur_hop,
                    stage2_enabled=False,
                    best_candidate_user=None,
                    best_score=0.0,
                    reject_reason=None,
                    audio_w1015=w1015.copy() if capture_audio else None,
                )
            self._cooldown = self.reject_cooldown_hops
            return TriggerEvent(
                accepted=False,
                user_id=None,
                z_fused=None,
                z_camp=None,
                z_res34=None,
                path="fast_reject",
                s1_prob=prob,
                stage1_ms=s1_ms,
                stage2_ms=0.0,
                profile_name=self.profile_name,
                timestamp_s=timestamp_s,
                hop_index=cur_hop,
                stage2_enabled=False,
                best_candidate_user=None,
                best_score=0.0,
                reject_reason="no_enrolled_users",
                audio_w1015=w1015.copy() if capture_audio else None,
            )

        w0800 = np.ascontiguousarray(w1015[-self.camp_window_samples :], dtype=np.float32)
        t1 = time.perf_counter()
        s2_res = self._evaluate_stage2_windows(w0800, w1015)
        s2_ms = (time.perf_counter() - t1) * 1000.0
        self.last_s2_infer_ms = s2_ms

        self._cooldown = self.accept_cooldown_hops if s2_res["accepted"] else self.reject_cooldown_hops

        return TriggerEvent(
            accepted=bool(s2_res["accepted"]),
            user_id=s2_res["user_id"],
            z_fused=s2_res["z_fused"],
            z_camp=s2_res["z_camp"],
            z_res34=s2_res["z_res34"],
            path=str(s2_res["path"]),
            s1_prob=prob,
            stage1_ms=s1_ms,
            stage2_ms=s2_ms,
            profile_name=self.profile_name,
            timestamp_s=timestamp_s,
            hop_index=cur_hop,
            stage2_enabled=True,
            best_candidate_user=s2_res["best_candidate_user"],
            best_score=float(s2_res["best_score"]),
            user_scores=s2_res["user_scores"],
            user_z_camp=s2_res["user_z_camp"],
            user_z_res34=s2_res["user_z_res34"],
            reject_reason=s2_res["reject_reason"],
            audio_w1015=w1015.copy() if capture_audio else None,
        )

    def process_hop(self, pcm_1280: np.ndarray, capture_audio: bool = False) -> TriggerEvent | None:
        """Process exactly one 1,280-sample (80ms) mono 16 kHz PCM hop."""
        f32 = to_mono_float32(pcm_1280)
        if len(f32) != self.hop_samples:
            raise ValueError(f"process_hop expects {self.hop_samples} samples, got {len(f32)}")
        with self._lock:
            return self._step_hop(f32, capture_audio=capture_audio)

    def process_pcm(self, chunk_16k_f32: np.ndarray, capture_audio: bool = False) -> list[TriggerEvent]:
        """Feed arbitrary-sized mono 16 kHz PCM chunks and emit TriggerEvent objects on Stage 1 fires."""
        f32 = to_mono_float32(chunk_16k_f32)
        if len(f32) == 0:
            return []

        with self._lock:
            self._pcm_buf = np.concatenate([self._pcm_buf, f32]) if len(self._pcm_buf) > 0 else f32
            events: list[TriggerEvent] = []
            n_full = len(self._pcm_buf) // self.hop_samples
            if n_full > 0:
                buf = self._pcm_buf
                for h in range(n_full):
                    s = h * self.hop_samples
                    ev = self._step_hop(buf[s : s + self.hop_samples], capture_audio=capture_audio)
                    if ev is not None:
                        events.append(ev)
                rem_start = n_full * self.hop_samples
                self._pcm_buf = buf[rem_start:].copy() if rem_start < len(buf) else np.empty(0, dtype=np.float32)
            return events

    def align_clip_to_w1522(
        self,
        wav_16k: np.ndarray,
        s1_thr: float = 0.65,
    ) -> tuple[np.ndarray | None, float, bool]:
        """Run Stage 1 over a short utterance to extract the trigger-aligned 24,352-sample w1522 buffer."""
        wav = to_mono_float32(wav_16k)
        if len(wav) < self.hop_samples:
            return None, 0.0, False

        rem = len(wav) % self.hop_samples
        if rem != 0:
            tail_pad = _estimate_clip_ambient_floor(wav, self.hop_samples - rem)
            wav_aligned = np.concatenate([wav, tail_pad])
        else:
            wav_aligned = wav

        n_hops = len(wav_aligned) // self.hop_samples
        mel_state = Stage1MelState(**self._mel_params)
        consec = 0
        peak_prob = 0.0
        trig_hop: int | None = None

        with self._lock:
            sess_run = self._s1_sess.run
            in_name = self._s1_in_name
            out_name = self._s1_out_name
            for h in range(n_hops):
                s = h * self.hop_samples
                mel = mel_state.push_hop(wav_aligned[s : s + self.hop_samples])
                prob = float(sess_run([out_name], {in_name: mel})[0][0, 0])
                if prob > peak_prob:
                    peak_prob = prob
                if trig_hop is None:
                    if prob >= s1_thr:
                        consec += 1
                        if consec >= self.s1_persistence:
                            trig_hop = h
                    else:
                        consec = 0

        if trig_hop is None:
            return None, float(peak_prob), False

        end_sample = (trig_hop + 1) * self.hop_samples
        if end_sample >= self.s1_window_samples:
            w1522 = np.ascontiguousarray(
                wav_aligned[end_sample - self.s1_window_samples : end_sample],
                dtype=np.float32,
            )
        else:
            need_left = self.s1_window_samples - end_sample
            left_pad = _estimate_clip_ambient_floor(wav, need_left)
            w1522 = np.ascontiguousarray(
                np.concatenate([left_pad, wav_aligned[:end_sample]]),
                dtype=np.float32,
            )
        return w1522, float(peak_prob), True

    def align_clip_to_w1015(
        self,
        wav_16k: np.ndarray,
        s1_thr: float = 0.65,
    ) -> tuple[np.ndarray | None, float, bool]:
        """Run Stage 1 over a short utterance to extract the trigger-aligned 16,240-sample w1015 buffer."""
        w1522, peak_prob, ok = self.align_clip_to_w1522(wav_16k, s1_thr=s1_thr)
        if not ok or w1522 is None:
            return None, peak_prob, False
        return np.ascontiguousarray(w1522[-self.res34_window_samples :], dtype=np.float32), peak_prob, True

    def _build_model_voiceprint(
        self,
        embs: np.ndarray,
        cohort: np.ndarray,
        cohort_sha256: str,
        expected_dim: int,
    ) -> tuple[ModelVoiceprint, np.ndarray]:
        n = embs.shape[0]
        sim_mat = (embs @ embs.T).astype(np.float32)
        if n > 1:
            triu = sim_mat[np.triu_indices(n, k=1)]
            intra_min = float(np.min(triu))
            intra_mean = float(np.mean(triu))
        else:
            intra_min = 1.0
            intra_mean = 1.0
        centroid = l2_normalize(np.mean(embs, axis=0))
        mu_e, sig_e = compute_cohort_stats(centroid, cohort, self.asnorm_top_k)
        mv = ModelVoiceprint(
            embedding=centroid,
            enroll_mu=float(mu_e),
            enroll_sigma=float(sig_e),
            cohort_sha256=cohort_sha256,
            clip_embeddings=embs,
            intra_cos_min=intra_min,
            intra_cos_mean=intra_mean,
            expected_dim=expected_dim,
        )
        return mv, sim_mat

    def enroll_from_buffers(
        self,
        user_id: str,
        aligned_wavs: Sequence[np.ndarray],
        mic_device_name: str = "unknown",
    ) -> tuple[UserVoiceprint, dict[str, Any]]:
        """
        Enroll a user from trigger-aligned >= 16,240-sample buffers (1.015s or 1.522s).
        Computes dual-model embeddings, quality stats, and leave-one-out AS-Norm scores.
        """
        uid = str(user_id).strip()
        if not uid:
            raise ValueError("user_id must be non-empty")
        if not aligned_wavs:
            raise ValueError("aligned_wavs must contain at least 1 clip")

        w0800_list: list[np.ndarray] = []
        w1015_list: list[np.ndarray] = []
        rms_dbfs_list: list[float] = []
        clip_ratios: list[float] = []

        for idx, raw_clip in enumerate(aligned_wavs):
            clip = to_mono_float32(raw_clip)
            if len(clip) < self.res34_window_samples:
                raise ValueError(
                    f"Enrollment clip {idx} length {len(clip)} < required {self.res34_window_samples}"
                )
            w1015 = np.ascontiguousarray(clip[-self.res34_window_samples :], dtype=np.float32)
            w0800 = np.ascontiguousarray(clip[-self.camp_window_samples :], dtype=np.float32)
            rms_val = _rms_linear(w1015)
            rms_dbfs = 20.0 * math.log10(max(rms_val, 1e-9))
            c_ratio = float(np.mean(np.abs(w1015) >= 0.999))
            w0800_list.append(w0800)
            w1015_list.append(w1015)
            rms_dbfs_list.append(float(rms_dbfs))
            clip_ratios.append(c_ratio)

        with self._lock:
            fb_camp = np.stack([self._camp.extract_fbank(w) for w in w0800_list], axis=0)
            embs_camp = l2_normalize(self._camp.embed_fbank(fb_camp))
            fb_res34 = np.stack([self._res34.extract_fbank(w) for w in w1015_list], axis=0)
            embs_res34 = l2_normalize(self._res34.embed_fbank(fb_res34))

        mv_camp, sim_camp = self._build_model_voiceprint(
            embs_camp, self.camp_cohort_embs, self.camp_cohort_sha256, CAMP_EMB_DIM
        )
        mv_res34, sim_res34 = self._build_model_voiceprint(
            embs_res34, self.res34_cohort_embs, self.res34_cohort_sha256, RES34_EMB_DIM
        )

        n = len(w1015_list)
        loo_camp: list[float] = []
        loo_res34: list[float] = []
        loo_fused: list[float] = []
        if n > 1:
            for i in range(n):
                keep = [j for j in range(n) if j != i]
                tc = l2_normalize(np.mean(embs_camp[keep], axis=0))
                tr = l2_normalize(np.mean(embs_res34[keep], axis=0))
                zc = float(score_asnorm_matrix(tc, embs_camp[i : i + 1], self.camp_cohort_embs, self.asnorm_top_k)[0])
                zr = float(score_asnorm_matrix(tr, embs_res34[i : i + 1], self.res34_cohort_embs, self.asnorm_top_k)[0])
                zf = float(self.alpha_camp * zc + self.alpha_res34 * zr)
                loo_camp.append(zc)
                loo_res34.append(zr)
                loo_fused.append(zf)

        mic_rms_med = float(np.median(rms_dbfs_list))
        warnings: list[str] = []
        if n > 1 and mv_camp.intra_cos_min < 0.35:
            warnings.append(
                f"low_camp_intra_consistency (min_cos={mv_camp.intra_cos_min:.3f} < 0.35)"
            )
        if n > 1 and mv_res34.intra_cos_min < 0.25:
            warnings.append(
                f"low_res34_intra_consistency (min_cos={mv_res34.intra_cos_min:.3f} < 0.25)"
            )
        if n > 1 and min(loo_fused) < self.s2_thr:
            warnings.append(
                f"low_loo_fused_score (min={min(loo_fused):.2f} < s2_thr={self.s2_thr:.2f})"
            )
        for idx, cr in enumerate(clip_ratios):
            if cr > 0.005:
                warnings.append(f"clip_{idx + 1}_clipping (clip_ratio={cr:.4f} > 0.005)")
        for idx, rdb in enumerate(rms_dbfs_list):
            if rdb < -45.0:
                warnings.append(f"clip_{idx + 1}_low_level (rms={rdb:.1f} dBFS < -45.0)")

        created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        voiceprint = UserVoiceprint(
            user_id=uid,
            camp_w0800=mv_camp,
            res34_w1015=mv_res34,
            asnorm_top_k=self.asnorm_top_k,
            n_clips=n,
            created_utc=created_utc,
            mic_rms_dbfs_median=mic_rms_med,
            mic_device_name=mic_device_name,
            schema_version=SCHEMA_VERSION,
        )

        report: dict[str, Any] = {
            "user_id": uid,
            "mic_device_name": voiceprint.mic_device_name,
            "n_clips": n,
            "passed": len(warnings) == 0,
            "warnings": warnings,
            "clip_rms_dbfs": [round(r, 2) for r in rms_dbfs_list],
            "mic_rms_dbfs_median": round(mic_rms_med, 2),
            "clip_ratios": [round(cr, 6) for cr in clip_ratios],
            "camp_w0800": {
                "intra_cos_min": round(mv_camp.intra_cos_min, 5),
                "intra_cos_mean": round(mv_camp.intra_cos_mean, 5),
                "pairwise_cos_matrix": [[round(float(v), 4) for v in row] for row in sim_camp.tolist()],
                "enroll_mu": round(mv_camp.enroll_mu, 6),
                "enroll_sigma": round(mv_camp.enroll_sigma, 6),
                "loo_scores": [round(v, 4) for v in loo_camp],
            },
            "res34_w1015": {
                "intra_cos_min": round(mv_res34.intra_cos_min, 5),
                "intra_cos_mean": round(mv_res34.intra_cos_mean, 5),
                "pairwise_cos_matrix": [[round(float(v), 4) for v in row] for row in sim_res34.tolist()],
                "enroll_mu": round(mv_res34.enroll_mu, 6),
                "enroll_sigma": round(mv_res34.enroll_sigma, 6),
                "loo_scores": [round(v, 4) for v in loo_res34],
            },
            "loo_fused_scores": [round(v, 4) for v in loo_fused],
            "loo_fused_min": round(min(loo_fused), 4) if loo_fused else None,
        }
        return voiceprint, report

    def enroll_from_wavs(
        self,
        user_id: str,
        aligned_1522ms_wavs: Sequence[np.ndarray | str | Path],
        mic_device_name: str = "unknown",
        profiles_dir: str | Path | None = DEFAULT_PROFILES_DIR,
        save_json: bool = True,
        register_in_engine: bool = True,
    ) -> tuple[UserVoiceprint, dict[str, Any]]:
        """
        Enroll a user from aligned 1.522s (or 1.015s) arrays or WAV file paths and
        optionally save <profiles_dir>/<user_id>_v26.json.
        """
        uid = str(user_id).strip()
        if not USER_ID_PATTERN.fullmatch(uid):
            raise ValueError(f"Invalid user_id '{uid}'. Use 1-32 ASCII chars [A-Za-z0-9_-].")

        buffers: list[np.ndarray] = []
        for item in aligned_1522ms_wavs:
            if isinstance(item, (str, Path)):
                wav_p = Path(item)
                if not wav_p.is_file():
                    raise FileNotFoundError(f"Enrollment WAV not found: {wav_p}")
                wav, sr = sf.read(str(wav_p), dtype="float32", always_2d=False)
                if int(sr) != self.sr:
                    raise ValueError(f"Expected {self.sr} Hz WAV, got {sr} Hz for {wav_p}")
                buffers.append(to_mono_float32(wav))
            else:
                buffers.append(to_mono_float32(item))

        vp, report = self.enroll_from_buffers(uid, buffers, mic_device_name=mic_device_name)
        if save_json and profiles_dir is not None:
            out_path = Path(profiles_dir) / f"{uid}_v26.json"
            vp.save_json(out_path)
            report["profile_path"] = str(out_path)
        else:
            report["profile_path"] = None

        if register_in_engine:
            self.add_profile(vp)
        return vp, report
