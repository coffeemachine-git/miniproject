# Budget Hardware BOM & Wiring Guide

Total prototype cost: **~$10–$18 USD** (**~₹1,000–₹1,500 INR**)

---

## 1. Recommended Low-Cost Components

| Part | Recommended Option | Approx. Price (USD) | Approx. Price (INR) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **MCU** | **ESP32 DevKit V1** (30/38-pin) *or* **ESP32-S3 SuperMini** | $4–$6 | ₹400–₹480 | Built-in BLE; S3 SuperMini is tiny (22.5×18 mm) and often includes onboard LiPo charging pads (`B+`/`B-`) |
| **ECG Sensor** | **AD8232 Single-Lead ECG Module Kit** | $3–$7 | ₹550–₹850 | Includes 3.5 mm lead cable and disposable Ag/AgCl electrode pads |
| **Battery** | **3.7V 500 mAh LiPo** | $2–$4 | ₹150–₹300 | Powers the wearable cleanly without 50/60 Hz USB hum |
| **Charger** | **TP4056 USB-C LiPo Module** *(skip if S3 SuperMini has onboard charger)* | $0.25–$0.50 | ₹20–₹40 | 1A LiPo charge + protection |
| **Extras** | Jumper wires + extra Ag/AgCl pads | $1–$2 | ₹100–₹200 | Keep lead wires short to reduce motion noise |

### Why AD8232 instead of MAX30003 or ADS1292?
- **MAX30003** breakouts cost **$25–$40** and **ADS1292** breakouts cost **$15–$30**, whereas an **AD8232** kit costs **$3–$7** and includes the cable and pads.
- **Respiratory Sinus Arrhythmia (RSA) removed:** Extracting breathing rate from a single-lead AD8232 outside a lab is unreliable under normal movement and skin-impedance drift, so the project focuses on clean heart rate, HRV, ECG waveform, and anomaly detection.

---

## 2. Wiring (3.3V Only)

> **Safety Warning:** Power the AD8232 from **3.3V only** (never 5V). Run on battery when wearing electrodes — **never** plug in a wall charger or laptop USB while electrodes are attached to your body. This is a student/hobby prototype, not a medical device.

### ESP32 DevKit V1 (Default)
| AD8232 Pin | ESP32 Pin | Purpose |
| :--- | :--- | :--- |
| `GND` | `GND` | Ground |
| `3.3V` | `3.3V` | Power |
| `OUTPUT` | `GPIO 34` | Analog ECG (ADC1 — safe with BLE) |
| `LO+` | `GPIO 23` | Lead-off detect + |
| `LO-` | `GPIO 22` | Lead-off detect - |
| `SDN` | `GPIO 26` | Shutdown enable (active high) |

### ESP32-S3
| AD8232 Pin | ESP32-S3 Pin | Purpose |
| :--- | :--- | :--- |
| `GND` | `GND` | Ground |
| `3.3V` | `3.3V` | Power |
| `OUTPUT` | `GPIO 4` | Analog ECG (ADC1_CH3) |
| `LO+` | `GPIO 5` | Lead-off detect + |
| `LO-` | `GPIO 6` | Lead-off detect - |
| `SDN` | `GPIO 7` | Shutdown enable |

### Electrode Placement
- **RA (Red):** Right upper chest (below collarbone)
- **LA (Yellow):** Left upper chest (below collarbone)
- **RL (Green/Black):** Lower right ribs / abdomen

---

## 3. Quick Upload & Test (Arduino IDE)

1. Open [CardioPatch_ESP32_Test.ino](esp32_test_sketch/CardioPatch_ESP32_Test/CardioPatch_ESP32_Test.ino) in **Arduino IDE**.
2. Install the **esp32** board package (via *Boards Manager*, no extra libraries needed) and select your board (`ESP32 Dev Module` or `ESP32S3 Dev Module`).
3. Click **Upload**.
4. Open **Serial Monitor** at `115200` baud:
   - Default mode reads the real AD8232 (`r`).
   - Testing without hardware? Send **`s`** (Normal Sinus), **`p`** (PVC), or **`t`** (VTach) in Serial Monitor to generate live synthetic ECG over BLE.
5. Open the CardioPatch web app in **Chrome or Edge**, go to **Device → Pair BLE**, and select **`CardioPatch`**.
