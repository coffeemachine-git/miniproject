"""
MIT-BIH Arrhythmia Database -> Quantization-Aware Training (QAT) -> INT8 TFLite Micro Exporter

Implements the exact Phase 3 training pipeline from Sections 3.2, 5.2, 6.2, 6.4, and 10.1
of the Synopsis Report:
  - Loads MIT-BIH 48 recordings @ 360 Hz via wfdb, skipping records #108, #114, #117, #203
  - Bandpass filters 0.5 Hz - 50 Hz Butterworth
  - Performs R-to-R segmentation (normal beats constrained to RR >= 170 samples, <= 127 BPM)
  - Resamples all segments to 300 samples and normalizes to [0, 1]
  - Builds DNN Autoencoder (300 -> 300 -> 128 -> 32 -> 32 -> 128 -> 300) with MAE loss
  - Applies TensorFlow Model Optimization QAT to INT8 precision
  - Computes dynamic threshold theta = mu + sigma on normal validation reconstruction errors
  - Exports .tflite flatbuffer and serializes into C byte array (xxd-compatible header)
"""

import os
import subprocess
import numpy as np
from scipy.signal import butter, filtfilt, resample

EXCLUDED_RECORDS = {"108", "114", "117", "203"}
MITBIH_RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107", "109", "111",
    "112", "113", "115", "116", "118", "119", "121", "122", "123", "124",
    "200", "201", "202", "205", "207", "208", "209", "210", "212", "213",
    "214", "215", "217", "219", "220", "221", "222", "223", "228", "230",
    "231", "232", "233", "234"
]


def bandpass_filter(sig, fs=360.0, lowcut=0.5, highcut=50.0, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return filtfilt(b, a, sig)


def extract_mitbih_segments(data_dir="mitbih_data", target_len=300, min_normal_rr=170):
    import wfdb

    os.makedirs(data_dir, exist_ok=True)
    normal_segs, abnormal_segs = [], []

    for rec_id in MITBIH_RECORDS:
        if rec_id in EXCLUDED_RECORDS:
            continue
        rec_path = os.path.join(data_dir, rec_id)
        if not os.path.exists(rec_path + ".dat"):
            wfdb.dl_database("mitdb", data_dir, records=[rec_id])

        record = wfdb.rdrecord(rec_path)
        ann = wfdb.rdann(rec_path, "atr")
        ecg = bandpass_filter(record.p_signal[:, 0], fs=record.fs)

        samples = ann.sample
        symbols = ann.symbol
        for i in range(len(samples) - 1):
            s0, s1 = int(samples[i]), int(samples[i + 1])
            rr = s1 - s0
            if rr < 80 or rr > 900:
                continue
            seg = resample(ecg[s0:s1], target_len)
            lo, hi = float(np.min(seg)), float(np.max(seg))
            if hi - lo < 1e-5:
                continue
            seg = (seg - lo) / (hi - lo)

            if symbols[i] == "N" and symbols[i + 1] == "N" and rr >= min_normal_rr:
                normal_segs.append(seg.astype(np.float32))
            elif symbols[i] in {"V", "A", "L", "R", "/", "E", "F"}:
                abnormal_segs.append(seg.astype(np.float32))

    return np.asarray(normal_segs), np.asarray(abnormal_segs)


def build_dnn_autoencoder(input_len=300):
    import tensorflow as tf
    from tensorflow import keras

    inp = keras.Input(shape=(input_len,), name="ecg_rr_segment")
    x = keras.layers.Dense(300, activation="relu", name="enc1")(inp)
    x = keras.layers.Dense(128, activation="relu", name="enc2")(x)
    x = keras.layers.Dense(32, activation="relu", name="enc3_bottleneck")(x)
    x = keras.layers.Dense(32, activation="relu", name="dec1")(x)
    x = keras.layers.Dense(128, activation="relu", name="dec2")(x)
    out = keras.layers.Dense(300, activation="sigmoid", name="dec3_recon")(x)
    model = keras.Model(inp, out, name="arrythml_dnn_autoencoder")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mae")
    return model


def train_and_export(output_dir="artifacts_tflite"):
    import tensorflow as tf
    import tensorflow_model_optimization as tfmot

    os.makedirs(output_dir, exist_ok=True)
    x_norm, x_abn = extract_mitbih_segments()
    split = int(0.8 * len(x_norm))
    x_train, x_val = x_norm[:split], x_norm[split:]

    base_model = build_dnn_autoencoder(300)
    base_model.fit(x_train, x_train, validation_data=(x_val, x_val), epochs=30, batch_size=64)

    # Quantization-Aware Training (Section 6.4)
    qat_model = tfmot.quantization.keras.quantize_model(base_model)
    qat_model.compile(optimizer=keras.optimizers.Adam(3e-4), loss="mae")
    qat_model.fit(x_train, x_train, validation_data=(x_val, x_val), epochs=10, batch_size=64)

    # Representative dataset for full INT8 quantization
    def rep_dataset():
        for i in range(min(300, len(x_val))):
            yield [x_val[i : i + 1]]

    converter = tf.lite.TFLiteConverter.from_keras_model(qat_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_bytes = converter.convert()

    tflite_path = os.path.join(output_dir, "ecg_autoencoder_int8.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_bytes)

    # Dynamic threshold calibration theta = mu + sigma (Section 6.5)
    preds = qat_model.predict(x_val, batch_size=128)
    maes = np.mean(np.abs(x_val - preds), axis=1)
    mu, sigma = float(np.mean(maes)), float(np.std(maes))
    theta = mu + sigma
    print(f"Exported {tflite_path} ({len(tflite_bytes) / 1024:.1f} KB)")
    print(f"Calibrated mu={mu:.5f}, sigma={sigma:.5f}, theta={theta:.5f}")

    # Step 1 (Section 3.2): Serialize to C byte array
    c_array_path = os.path.join(output_dir, "ecg_autoencoder_tflite_model.h")
    with open(c_array_path, "w", encoding="utf-8") as f:
        f.write("#pragma once\n#include <stdint.h>\n\n")
        f.write(f"static constexpr float TFLITE_MAE_MU = {mu:.6f}f;\n")
        f.write(f"static constexpr float TFLITE_MAE_SIGMA = {sigma:.6f}f;\n")
        f.write(f"static constexpr float TFLITE_MAE_THETA = {theta:.6f}f;\n")
        f.write(f"static constexpr unsigned int ecg_autoencoder_int8_tflite_len = {len(tflite_bytes)};\n")
        f.write("alignas(16) const unsigned char ecg_autoencoder_int8_tflite[] = {\n")
        for i in range(0, len(tflite_bytes), 16):
            chunk = ", ".join(f"0x{b:02x}" for b in tflite_bytes[i : i + 16])
            f.write(f"  {chunk},\n")
        f.write("};\n")
    print(f"Serialized C header -> {c_array_path}")


if __name__ == "__main__":
    train_and_export()
