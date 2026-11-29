**English** | [فارسی](README.fa.md)

# Omega-KWS (v2.6)

Zero-PyTorch, 100% CPU (`0 MB VRAM`) streaming wake-word detection (`"Omega"`) and dual-model speaker verification runtime with a pure-NumPy Partitioned Block Frequency-Domain Adaptive Filter (PBFDAF) Acoustic Echo Canceller for Windows WASAPI.

## Architecture

Omega-KWS v2.6 executes a two-stage cascade over 16 kHz mono PCM in 80 ms hops (`1,280` samples):

```text
WASAPI Mic (16 kHz) ──┐
                      ├──> Linear PBFDAF AEC (B=256, N_fft=512, 12 partitions, DTD)
WASAPI Loopback ──────┘          │
(silent < -55 dBFS bypass)       ▼
                        Stage 1: Wake-Word Detector (omega_kws_stage1.onnx)
                          - 40-bin log-mel (150 frames / 24,352 samples)
                          - Patience P=2 @ s1_thr=0.75, CD-10R cooldown (19 accept / 10 reject)
                                 │  (on trigger)
                                 ▼
                        Stage 2: Fin1_MC_TopK200 Zero-Loss Cascade
                          1. Model A: 3D-Speaker CAM++ (0.800 s / 12,800 samples, 192-D)
                             - Fast-Reject if z_camp < T_lo (1.70)
                             - Fast-Accept if z_camp >= T_hi (7.65 balanced / 8.35 strict)
                          2. Model B: WeSpeaker ResNet34-LM (1.015 s / 16,240 samples, 256-D)
                             - Evaluated only in gray zone [T_lo, T_hi)
                          3. Symmetric AS-Norm (MC-Cohort 580x4 = 2,320 fp16 vectors, top_k=200)
                             - Fusion: z_fused = 0.60 * z_camp + 0.40 * z_res34
                             - Multi-user OR-Gate across enrolled *_v26.json voiceprints
```

### Profiles (`models/runtime_config.json`)

| Profile    | `s1_thr` | Patience (`P`) | `s2_thr` | Cascade `[T_lo, T_hi]` | Cooldown (Accept / Reject) |
| ---------- | -------: | -------------: | -------: | ---------------------: | -------------------------: |
| `balanced` |     0.75 |              2 |     3.40 |         `[1.70, 7.65]` |             19 / 10 hops   |
| `strict`   |     0.75 |              2 |     3.90 |         `[1.70, 8.35]` |             19 / 10 hops   |

## Hardware & Runtime Footprint

- **Target Hardware**: Intel Core i5-12th Gen+ (or equivalent x86_64 / ARM64 CPU)
- **GPU / VRAM Usage**: `0 MB VRAM` (strictly `CPUExecutionProvider`, `inter_op_num_threads=1`)
- **Runtime Dependencies**: Pure NumPy + SciPy + ONNX Runtime + SoundFile + PyAudioWPatch (zero PyTorch / torchaudio / librosa)
- **Stage 1 Model**: `338 KB` ONNX (`70,043` parameters), ~`0.52 ms` mean E2E per 80 ms hop (`1` thread)
- **Linear PBFDAF AEC**: `< 2.0 ms` per 80 ms hop, `ERLE >= 15 dB`

## Anonymized Evaluation Summary

- **Stage 1 Held-Out Studio Validation (32 unseen speakers @ `thr=0.80, P=2`)**:
  - Isolated wake-word recall: `99.80%` (`511/512`)
  - Continuous speech embedded recall: `100.00%` (`512/512`)
  - Far-field RIR recall: `99.22%` (`127/128`)
  - Wake-over-music (`+5 dB` SNR) recall: `98.44%` (`126/128`)
- **End-to-End Stage 1 + Stage 2 (`Fin1_MC_TopK200`, `s1_thr=0.75, P=2`)**:
  - Unseen human evaluation speakers (`balanced` / `strict`): `100.0%` isolated & continuous recall, `96.7%` RIR recall (`balanced`), `90.0%` wake-over-music recall (`balanced`)
  - Continuous podcast streaming false accepts (`10.725 h`): `0.00 FA/h` (`balanced` & `strict`)
  - Unseen external speaker cohort (`1,000` Common Voice speakers): `0.00%` false accept (`balanced` & `strict`)
  - Zero-loss cascade parity: `0` decision mismatches vs full-fusion across all evaluated splits

## Quickstart

### 1. Install dependencies (Windows)

```powershell
python -m pip install -r requirements.txt
```

### 2. List WASAPI microphones & loopback devices

```powershell
python -m omega_kws --list-devices
```

### 3. Enroll a speaker profile

Records 5 guided prompts from the default WASAPI microphone and writes `profiles/<user>_v26.json`:

```powershell
python -m omega_kws --enroll --user alice
```

### 4. Run live listening (with WASAPI Loopback AEC)

```powershell
python -m omega_kws --live --profile balanced
```

To disable loopback echo cancellation (microphone-only fallback):

```powershell
python -m omega_kws --live --profile balanced --no-aec
```

> **Note on Windows WASAPI AEC**: The built-in `LinearPBFDAFAEC` + `WASAPIAudioPipeline` cancels **Windows system audio output only** (audio routed through the Windows playback endpoint captured by WASAPI loopback). External room speakers, TVs, or other devices not playing through Windows audio are not present in the loopback reference and will not be canceled by AEC.

### 5. Evaluate an offline WAV file

```powershell
python -m omega_kws --eval-wav path\to\audio.wav --profile balanced
```

## Python Integration Guide

### Streaming via WASAPI + AEC

```python
from omega_kws import LinearPBFDAFAEC, OmegaKWSEngine, TriggerEvent, WASAPIAudioPipeline

engine = OmegaKWSEngine.from_config("models/runtime_config.json", profile="balanced", profiles_dir="profiles")
pipeline = WASAPIAudioPipeline(engine=engine, aec_enabled=True, aec=LinearPBFDAFAEC())

def handle_trigger(ev: TriggerEvent) -> None:
    if ev.accepted:
        print(f"Accepted user={ev.user_id} s1={ev.s1_prob:.3f} path={ev.path}")

pipeline.run(on_trigger=handle_trigger)
```

### Direct Hop-by-Hop Processing (`1,280` samples @ 16 kHz)

```python
import numpy as np
from omega_kws import LinearPBFDAFAEC, OmegaKWSEngine

engine = OmegaKWSEngine.from_config("models/runtime_config.json", profile="balanced", profiles_dir="profiles")
aec = LinearPBFDAFAEC()

near_hop = np.zeros(1280, dtype=np.float32)  # 80 ms mic PCM
far_hop = np.zeros(1280, dtype=np.float32)   # 80 ms speaker ref PCM
clean_hop = aec.process_hop(near_hop, far_hop)
event = engine.process_hop(clean_hop)
```

## Verification

Run the offline release-gate verification suite (`< 15 s`):

```powershell
python -m py_compile omega_kws\__init__.py omega_kws\__main__.py omega_kws\frontends.py omega_kws\engine.py omega_kws\aec.py omega_kws\audio_wasapi.py omega_kws\cli.py examples\basic_stream.py examples\websocket_service.py tests\test_release_gate.py
python tests\test_release_gate.py
```

## Licenses

- Code in this repository is licensed under the [MIT License](LICENSE).
- Pre-exported model weights and cohort embeddings are subject to third-party licenses documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
