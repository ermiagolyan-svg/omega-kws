<div dir="rtl">

[English](README.md) | **فارسی**

# Omega-KWS (نسخه v2.6)

موتور استریم تشخیص کلمه بیداری (**«اُمِگا / Omega»**) و احراز هویت دو‌مدله گوینده، بدون وابستگی به PyTorch و با اجرای **۱۰۰٪ روی CPU (`0 MB VRAM`)**، مجهز به حذف‌کننده اکو آکوستیک تطبیقی بلوکی در حوزه فرکانس (**PBFDAF AEC**) با پیاده‌سازی خالص NumPy برای Windows WASAPI.

## معماری سیستم

موتور Omega-KWS نسخه v2.6 یک ساختار آبشاری دو‌مرحله‌ای را روی جریان صوتی مونو `16 kHz PCM` در گام‌های `80 ms` (`1,280` نمونه) اجرا می‌کند:

</div>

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

<div dir="rtl">

### پروفایل‌های عملیاتی (`models/runtime_config.json`)

| پروفایل | `s1_thr` | صبر (`P`) | `s2_thr` | بازه آبشاری `[T_lo, T_hi]` | زمان سردشدن (پذیرش / رد) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `balanced` | `0.75` | `2` | `3.40` | `[1.70, 7.65]` | `19 / 10` گام |
| `strict` | `0.75` | `2` | `3.90` | `[1.70, 8.35]` | `19 / 10` گام |

## سخت‌افزار و مصرف منابع زمان اجرا

- **سخت‌افزار هدف**: پردازنده Intel Core i5 نسل ۱۲ به بالا (یا پردازنده معادل `x86_64` / `ARM64`)
- **مصرف GPU / VRAM**: دقیقاً **`0 MB VRAM`** (صرفاً `CPUExecutionProvider` با `inter_op_num_threads=1`)
- **وابستگی‌های زمان اجرا**: صرفاً `NumPy` + `SciPy` + `ONNX Runtime` + `SoundFile` + `PyAudioWPatch` (بدون نیاز به `PyTorch`، `torchaudio` یا `librosa`)
- **مدل مرحله ۱ (Stage 1)**: فایل ONNX به حجم `338 KB` (`70,043` پارامتر)، میانگین تاخیر سرتاسری حدود `0.52 ms` در هر گام `80 ms` (روی `1` ترد)
- **حذف‌کننده اکو خطی PBFDAF AEC**: کمتر از `2.0 ms` در هر گام `80 ms` با `ERLE >= 15 dB`

## خلاصه نتایج ارزیابی (ناشناس‌سازی‌شده)

- **اعتبارسنجی استودیویی Held-Out مرحله ۱ (۳۲ گوینده دیده‌نشده در `thr=0.80, P=2`)**:
  - نرخ تشخیص کلمه بیداری تکی (Isolated): `99.80%` (`511/512`)
  - نرخ تشخیص در گفتار پیوسته (یک‌نفسه): `100.00%` (`512/512`)
  - نرخ تشخیص در محیط دور و دارای بازتاب (Far-field RIR): `99.22%` (`127/128`)
  - نرخ تشخیص روی موزیک پس‌زمینه (`+5 dB` SNR): `98.44%` (`126/128`)
- **ارزیابی سرتاسری مرحله ۱ + مرحله ۲ (`Fin1_MC_TopK200` در `s1_thr=0.75, P=2`)**:
  - گویندگان انسانی دیده‌نشده (`balanced` / `strict`): نرخ تشخیص `100.0%` روی تکی و گفتار پیوسته، `96.7%` روی RIR (`balanced`) و `90.0%` روی موزیک پس‌زمینه (`balanced`)
  - خطای کاذب در استریم پیوسته پادکست (`10.725` ساعت): **`0.00 FA/h`** (در هر دو پروفایل `balanced` و `strict`)
  - مجموعه ایمپاستر گویندگان خارجی دیده‌نشده (`1,000` گوینده Common Voice): **`0.00%`** پذیرش کاذب (در هر دو پروفایل `balanced` و `strict`)
  - برابری آبشار بدون افت (Zero-Loss Cascade Parity): `0` مورد اختلاف تصمیم در مقایسه با اجرای کامل تلفیق (Full-Fusion) روی تمامی مجموعه‌های ارزیابی

## شروع سریع (Quickstart)

### ۱. نصب پیش‌نیازها (ویندوز)

</div>

```powershell
python -m pip install -r requirements.txt
```

<div dir="rtl">

### ۲. مشاهده فهرست میکروفون‌ها و دستگاه‌های WASAPI Loopback

</div>

```powershell
python -m omega_kws --list-devices
```

<div dir="rtl">

### ۳. ثبت‌نام پروفایل صوتی کاربر

با اجرای دستور زیر ۵ نمونه راهنمایی‌شده از میکروفون پیش‌فرض WASAPI ضبط شده و امضای صوتی کاربر در مسیر `profiles/<user>_v26.json` ذخیره می‌شود:

</div>

```powershell
python -m omega_kws --enroll --user alice
```

<div dir="rtl">

### ۴. اجرای شنود زنده (همراه با حذف اکو WASAPI Loopback)

</div>

```powershell
python -m omega_kws --live --profile balanced
```

<div dir="rtl">

برای غیرفعال کردن حذف اکو (حالت صرفاً میکروفون):

</div>

```powershell
python -m omega_kws --live --profile balanced --no-aec
```

<div dir="rtl">

> **نکته درباره WASAPI AEC در ویندوز**: ماژول داخلی `LinearPBFDAFAEC` + `WASAPIAudioPipeline` **فقط صدای خروجی سیستم ویندوز** را حذف می‌کند (صداهایی که از مسیر خروجی پخش ویندوز عبور کرده و توسط WASAPI loopback دریافت می‌شوند). اسپیکرهای خارجی اتاق، تلویزیون یا سایر دستگاه‌هایی که از طریق صوت ویندوز پخش نمی‌شوند در مرجع loopback حضور ندارند و توسط AEC حذف نخواهند شد.

### ۵. ارزیابی آفلاین روی فایل WAV

</div>

```powershell
python -m omega_kws --eval-wav path\to\audio.wav --profile balanced
```

<div dir="rtl">

## راهنمای ادغام در پایتون

### استریم زنده با WASAPI + AEC

</div>

```python
from omega_kws import LinearPBFDAFAEC, OmegaKWSEngine, TriggerEvent, WASAPIAudioPipeline

engine = OmegaKWSEngine.from_config("models/runtime_config.json", profile="balanced", profiles_dir="profiles")
pipeline = WASAPIAudioPipeline(engine=engine, aec_enabled=True, aec=LinearPBFDAFAEC())

def handle_trigger(ev: TriggerEvent) -> None:
    if ev.accepted:
        print(f"Accepted user={ev.user_id} s1={ev.s1_prob:.3f} path={ev.path}")

pipeline.run(on_trigger=handle_trigger)
```

<div dir="rtl">

### پردازش مستقیم گام‌به‌گام (`1,280` نمونه در `16 kHz`)

</div>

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

<div dir="rtl">

## بررسی و تایید صحت (Verification)

اجرای مجموعه تست‌های آفلاین دروازه انتشار (زیر `15` ثانیه):

</div>

```powershell
python -m py_compile omega_kws\__init__.py omega_kws\__main__.py omega_kws\frontends.py omega_kws\engine.py omega_kws\aec.py omega_kws\audio_wasapi.py omega_kws\cli.py examples\basic_stream.py examples\websocket_service.py tests\test_release_gate.py
python tests\test_release_gate.py
```

<div dir="rtl">

## مجوزها (Licenses)

- کدهای این مخزن تحت مجوز [MIT License](LICENSE) منتشر شده‌اند.
- وزن‌های از پیش اکسپورت‌شده مدل‌ها و امبدینگ‌های کوهورت تابع مجوزهای شخص ثالث مستندشده در [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) هستند.

</div>