"""
Omega-KWS v2.6: Zero-PyTorch, 100% CPU streaming wake-word + dual-model speaker verification.
"""
from __future__ import annotations

from omega_kws.aec import LinearPBFDAFAEC
from omega_kws.audio_wasapi import WASAPIAudioPipeline
from omega_kws.engine import OmegaKWSEngine, TriggerEvent

__all__ = [
    "OmegaKWSEngine",
    "TriggerEvent",
    "LinearPBFDAFAEC",
    "WASAPIAudioPipeline",
]

__version__ = "2.6.0"
