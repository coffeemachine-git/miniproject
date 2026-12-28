# CardioPatch 5-Issue Reliable Single-Lead ECG Detector

A streamlined, rock-solid standalone build of the ESP32-S3 Heart Monitor designed specifically for high-reliability single-lead ECG classification on both live AD8232 hardware and real human patient recordings (PhysioNet MIT-BIH and PTB-XL).

## Supported Rhythm Classes (Normal + 5 Issues + Noise)

| ID | Label | Rhythm | Key Detection Rule | Alert Level |
|---|---|---|---|---|
| `0` | **Normal** | Normal Sinus Rhythm | 53-119 BPM, regular RR (`CV < 0.12`), narrow QRS (`< 48 ms`), low AE error | Normal |
| `1` | **Slow** | Bradycardia | Sustained heart rate `<= 52 BPM` | Urgent |
| `2` | **Fast** | Tachycardia / SVT | Sustained heart rate `>= 120 BPM` (`Urgent` at `>= 150 BPM`) | Unusual / Urgent |
| `3` | **Irreg** | Atrial Fibrillation | Irregular RR (`CV >= 0.13`, `>= 3` jumps `> 12%`) with unimodal QRS morphology | Urgent |
| `4` | **Extra** | Ectopic Beats (PVC/PAC) | Premature/compensatory RR or bimodal morphology (`QRS span >= 22 ms` / `MAE span >= 0.0095`) | Unusual / Urgent |
| `5` | **Wide** | Bundle Branch Block / Paced | Regular RR (`CV < 0.12`) with 3-beat median `QRS >= 48 ms` or elevated AE `MAE` | Unusual |
| `6` | **Noise** | Motion / No Contact | Scale-invariant 4-channel SQA `< 65%` or `LO+/LO-` lead-off | Noise |

## Verified Real Human Patient CSVs (`real_patient_csvs/`)

All 12 real patient recordings (2 patients per class, 250 Hz, 30 s, mV) were verified end-to-end through the causal 250 Hz DSP filter, Pan-Tompkins R-peak extractor, trained ONNX/ESP-DL 1D-CNN autoencoder, and C++ triage engine (`12 / 12 PASS`):

- `01_Normal_PatientA_MITBIH100.csv` -> **Normal**
- `02_Normal_PatientB_PTBXL57.csv` -> **Normal**
- `03_Slow_Brady_PatientA_MITBIH231.csv` -> **Slow**
- `04_Slow_Brady_PatientB_MITBIH231b.csv` -> **Slow**
- `05_Fast_Tachy_PatientA_MITBIH209.csv` -> **Fast**
- `06_Fast_Tachy_PatientB_PTBXL1219.csv` -> **Fast**
- `07_Irreg_AFib_PatientA_MITBIH201.csv` -> **Irreg**
- `08_Irreg_AFib_PatientB_MITBIH219.csv` -> **Irreg**
- `09_Extra_PVC_PatientA_MITBIH119.csv` -> **Extra**
- `10_Extra_PVC_PatientB_MITBIH200.csv` -> **Extra**
- `11_Wide_LBBB_PatientA_MITBIH109.csv` -> **Wide**
- `12_Wide_RBBB_PatientB_MITBIH118.csv` -> **Wide**

## Build & Flash (Seeed Studio XIAO ESP32S3 Plus)

```powershell
node cardiopatch_5class_reliable/firmware/scripts/embed_web_assets.mjs
pio run -d cardiopatch_5class_reliable/firmware -e xiao_esp32s3_espdl -t upload --upload-port COM10
```
