VTUAD FINAL SYNTHETIC DATA — TEAM HANDOFF
========================================
Rows: 87,113; feature shape: 15 minutes x 25 frequency bands = 375.
Input columns: m01_TOL_* through m15_TOL_* (challenge-compatible order).
Target: share_added_vessel = artificially added reference energy / total synthetic energy over observed cells only, computed before Float32 output rounding.
No added reference -> target 0; ambient background may still contain natural vessels.
Missing observations: NaN for whole selected edge minutes (never set to zero). Augmentation parameters were independent of Test.csv.
Backgrounds: complete eligible South African source pool, experimental P99.5 quarantine.
Reference: real VTUAD strict-interval per-minute spectral trajectories. Random source segments, durations and placement; direct target-share scaling.
Do not split rows at random: time-overlapping windows share background data. Use site, background_overlap_group, and hull_id metadata for leakage-aware model validation.
QC reports flag extreme boosts; the flags do not imply automatically invalid rows.
IMPORTANT: source WAV powers and SA dB exports lack a verified shared physical calibration. Relative unit-energy scaling does not establish physical equivalence. No claim of reliable predictions on held-out real test data is made.
External data attribution: VTUAD (rebuilt) v1.3.3, Zenodo 23773305, CC BY 4.0; declare use on Zindi discussion per competition rules.
Design reference: https://github.com/RubenPA79/zindi-underwater-vessel-noise
Code: VTUAD_Synthetic_Data_Final_Production_v4.ipynb; No model training.
Files: vtuad_synthetic_final.parquet, vtuad_synthetic_final_manifest.csv, vtuad_synthetic_final_qc.csv, vtuad_final_background_screening.parquet, vtuad_final_run_summary.json.
