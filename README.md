# CardioPatch

Wearable ECG monitor with an ESP32 BLE patch, on-device TinyML anomaly detection, and a clean light-mode web app + hardware-free simulator.

---

## 1. Run the Simulator & Web App

Requires **Node.js** (no `npm install` needed):

```powershell
node testbench/server.mjs
```

- **Simulator + Phone Preview:** `http://localhost:8080/workbench`
- **Web App:** `http://localhost:8080/`

---

## 2. Test on an ESP32 (Arduino IDE)

Upload the standalone single-file sketch to any ESP32 (DevKit V1, ESP32-S3, or ESP32-C3) with zero extra libraries:

- Sketch: [CardioPatch_ESP32_Test.ino](esp32_test_sketch/CardioPatch_ESP32_Test/CardioPatch_ESP32_Test.ino)
- Cheap parts list (~$10–$18) & wiring: [HARDWARE_BOM.md](HARDWARE_BOM.md)

Once uploaded, open the web app in Chrome or Edge, tap **Device → Pair BLE**, and select **`CardioPatch`**. You can also type `s`, `p`, or `t` in the Arduino Serial Monitor (`115200` baud) to test synthetic rhythms over BLE without the AD8232 wired yet.

---

## 3. Run Benchmarks

```powershell
node testbench/run_benchmarks.mjs
```

---

## 4. Advanced PlatformIO Firmware (ESP32-S3 + INT8 Autoencoder)

```powershell
cd firmware/esp32s3_ecg_detector
pio run -e esp32s3_patch -t upload
```
