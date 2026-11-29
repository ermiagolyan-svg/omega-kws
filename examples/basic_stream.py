"""
Minimal streaming example using OmegaKWSEngine + LinearPBFDAFAEC + WASAPIAudioPipeline.
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from pathlib import Path

from omega_kws import LinearPBFDAFAEC, OmegaKWSEngine, TriggerEvent, WASAPIAudioPipeline


def on_trigger(ev: TriggerEvent) -> None:
    if ev.accepted:
        print(
            f"[WAKE ACCEPTED] user={ev.user_id} s1={ev.s1_prob:.3f} "
            f"path={ev.path} z_camp={ev.z_camp} z_fused={ev.z_fused}"
        )
    else:
        print(
            f"[WAKE REJECTED] candidate={ev.best_candidate_user} "
            f"reason={ev.reject_reason} s1={ev.s1_prob:.3f}"
        )


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    engine = OmegaKWSEngine.from_config(
        config_path=root / "models" / "runtime_config.json",
        profile="balanced",
        profiles_dir=root / "profiles",
    )
    aec = LinearPBFDAFAEC()
    pipeline = WASAPIAudioPipeline(
        engine=engine,
        aec_enabled=True,
        aec=aec,
    )
    print(f"Listening with users={engine.list_users()} (Ctrl+C to stop)...")
    try:
        pipeline.run(on_trigger=on_trigger)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
