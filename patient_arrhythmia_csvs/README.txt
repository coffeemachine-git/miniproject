Real Patient ECG Arrhythmia CSV Collection (250 Hz, mV, 30 seconds each)
========================================================================

All files are single-column millivolt (mV) ECG recordings at 250 Hz (7,500 samples = 30 s)
sourced from real human clinical recordings on PhysioNet (MIT-BIH Arrhythmia Database and PTB-XL).

How to test on your ESP32-S3 Heart Monitor:
  1. Connect to Wi-Fi "miniprojekt" (password: cardiopatch) and open http://192.168.4.1
  2. Go to Settings -> Test Signal -> Saved
  3. Tap "Or pick CSV", select any file below, and tap "Start"

Files Included:
  01_normal_sinus_mitbih_100.csv          - Normal Sinus Rhythm (MIT-BIH Record 100)
  02_pvc_extra_beat_mitbih_119.csv        - Frequent PVCs / Extra Beat (MIT-BIH Record 119)
  03_bigeminy_double_mitbih_119.csv       - Ventricular Bigeminy / Double Beat (MIT-BIH Record 119 @3m)
  04_afib_irregular_mitbih_201.csv        - Atrial Fibrillation / Irregular (MIT-BIH Record 201 @0m)
  05_vtach_very_fast_mitbih_207.csv       - Ventricular Tachycardia / Flutter (MIT-BIH Record 207 @4m, ~165 BPM)
  06_bradycardia_slow_mitbih_231.csv      - Bradycardia / 2:1 AV Block (MIT-BIH Record 231 @2m, ~37 BPM)
  07_tachycardia_fast_mitbih_209.csv      - Supraventricular Tachycardia / Fast (MIT-BIH Record 209 @12m, ~149 BPM)
  08_apb_early_beat_mitbih_232.csv        - Premature Atrial Beats / APB (MIT-BIH Record 232)
  09_lbbb_wide_beat_mitbih_109.csv        - Left Bundle Branch Block / Wide (MIT-BIH Record 109)
  10_rbbb_wide_beat_mitbih_118.csv        - Right Bundle Branch Block (MIT-BIH Record 118)
  11_paced_rhythm_mitbih_107.csv          - Ventricular Paced Rhythm (MIT-BIH Record 107)
  12_ptbxl_normal_id57.csv                - Normal Sinus Rhythm (PTB-XL Fold 10, ID 57)
  13_ptbxl_myocardial_infarction_id723.csv- Myocardial Infarction / MI (PTB-XL Fold 10, ID 723)
  14_ptbxl_conduction_block_id65.csv      - Conduction Disturbance / Block (PTB-XL Fold 10, ID 65)
  15_ptbxl_st_change_id167.csv            - ST/T Segment Change (PTB-XL Fold 10, ID 167)
  16_ptbxl_hypertrophy_id1219.csv         - Hypertrophy (PTB-XL Fold 10, ID 1219)
