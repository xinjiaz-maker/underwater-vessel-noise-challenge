# Synthetic Data Generation — Team Handoff

**Project:** DSCI 550 — Zindi French Embassy Underwater Vessel Noise Challenge  
**Deliverable:** VTUAD Synthetic Data Final Production Pipeline (v4)  
**Scope:** Synthetic training-data generation, provenance and numerical quality control. **No prediction model was trained as part of this work.**

## 1. Executive summary

I generated a synthetic supervised dataset by mixing recorded vessel passages from **VTUAD (rebuilt) v1.3.3** into eligible 15-minute background windows from the released **South African Real Acoustics** archive. Each sample uses the competition's 15-minute × 25-frequency-band representation. The synthetic regression target, `share_added_vessel`, is computed from the **known artificially injected energy** relative to total synthetic energy over the observed cells.

The full v4 production run completed with **numerical QC PASS**. This establishes arithmetic and output consistency; it **does not establish physical-acoustic calibration or performance on real competition test data**.

### Observed final-run results

| Measure | Result |
|---|---:|
| Synthetic windows | **87,113** |
| Windows with controlled vessel addition | **65,335** |
| Zero-addition windows | **21,778 (25.0%)** |
| Acoustic feature columns per window | **375 (15 minutes × 25 bands)** |
| Unique VTUAD source clips used | **486** |
| South African background sites used | **8** |
| Windows flagged for unusually large per-bin boosts | **30,974 (35.6%)** |
| Numerical consistency tests | **PASS** |
| Physical-acoustic calibration | **NOT VERIFIED** |

The 30,974 boost flags are **review flags, not 30,974 proven invalid records**. Their high prevalence should be considered during downstream experiments.

## 2. Inputs and data provenance

**South African backgrounds**
- Source: the challenge's released South African acoustic measurements, represented by `flexible_15min_windows_sentinel_filtered.parquet`.
- Each candidate window has 15 consecutive minute positions and 25 frequency-band levels (375 cells), plus site, recorder and window-start metadata.
- v4 reviews the entire upstream-eligible candidate pool; it does **not** limit the run to the 500 pilot backgrounds or 3,000 pilot samples.
- Validity screening requires finite acoustic cells and applies upstream window-QC flags **when a uniquely matching, compatible `window_qc_flags.parquet` is present**. Whether these flags were applied is recorded in `vtuad_final_run_summary.json`.
- An **experimental** maximum-level cutoff at the candidate **99.5th percentile** quarantines extreme windows; top-five-cell energy concentration is recorded for review, not automatically used to reject a window. This is **not an official challenge threshold**.
- v4 uses at most one synthetic example per selected 15-minute source window. Source windows can overlap in the underlying time series, so examples are not necessarily independent.

**Recorded vessel passages**
- Source: **VTUAD (rebuilt) v1.3.3**, strict-interval vessel WAV archive, metadata and anonymized hull registry. Project source: <https://zenodo.org/records/23773305> (CC BY 4.0).
- Recordings are matched to metadata and `hull_id`; invalid, unmatched or too-short references are omitted and logged.
- Audio is converted to **25-band linear power, one row per full minute**, from 2-second, Hann-windowed PSD segments, or retrieved from the existing audited cache. The actual sequence of reference minutes is retained.
- A source segment of **2–12 minutes** (subject to the clip's available length) is chosen and inserted at a random valid position inside the 15-minute background. No fake audio repetition or wrapping is used.
- Optional smooth spectral tilt introduces relative-channel variation (experimental limit **±6 dB per frequency decade**).
- The pipeline **does not read `Test.csv`** to construct or calibrate synthetic training samples.


## 3. How synthetic windows and labels are produced

For each selected South African background window:

1. Create a 15 × 25 background energy matrix from the background dB levels: `E_background = 10 ** (dB / 10)`.
2. Independently choose whether this window receives a controlled vessel addition. Exactly **25%** of produced examples were assigned **zero addition**; the others receive a target added-energy fraction sampled uniformly from **0.03 to 0.85**. These are experimental prior choices.
3. For a positive sample, choose a VTUAD clip, a contiguous source segment and an insertion location. Retain the source's relative minute-to-minute and band-to-band energy pattern.
4. Independently simulate missing **whole edge minutes** with probabilities 0.15 (first), 0.05 (second) and 0.10 (last), rather than learning a missingness pattern from `Test.csv`. Missing values are stored as **NaN, not zero**.
5. Set the injection gain so the **visible-cell** energy fraction equals the chosen target:

   `share_added_vessel = sum(E_added[observed]) / sum((E_background + E_added)[observed])`

6. Add vessel and background **in linear energy**, not by adding dB values; convert the resulting observed cells back to dB. Record the label, full provenance, missingness decisions and QC metrics.

**Important interpretation:** `share_added_vessel = 0` means **no extra VTUAD passage was artificially inserted**. It does **not** prove that the original South African recording contains no vessel activity. Synthetic target fractions should not be described as independently measured true vessel-only energy fractions.

## 4. Output files

All v4 deliverables are in the `VTUAD/batch_output_final/` directory on the producing machine.

| File | Contents | Who needs it |
|---|---|---|
| **`vtuad_synthetic_final.parquet`** | `sample_id`, 375 `m01_TOL_*` through `m15_TOL_*` acoustic features in dB, `share_added_vessel`, `has_controlled_addition` | Modeling team |
| **`vtuad_synthetic_final_manifest.csv`** | Sample-level background `site`, `recorder`, timestamp, `background_overlap_group`, VTUAD clip UID, `hull_id`, vessel class, injection position and duration, target share, edge masks | Validation/data provenance |
| **`vtuad_synthetic_final_qc.csv`** | Numerical correctness checks, maximum observed cell boost, counts/flags of boosts over the experimental 30 dB review threshold, background-reference P99 exceedance, missing-cell consistency | Data QC / model ablations |
| `vtuad_final_background_screening.parquet` | Inventory of source background candidates and screening decisions | Provenance / audit |
| `vtuad_batch_clip_processing_report.csv` | Usable, reused, newly processed or skipped VTUAD reference clips and reasons | Provenance / audit |
| `vtuad_final_run_summary.json` | Exact run counts, chosen hyperparameters, site/clip coverage and QC totals | Reproducibility |
| `README_SYNTHETIC_DATA_HANDOFF.txt` | Auto-generated short handoff note | Quick reference |
| `vtuad_final_success.json` | Machine-readable completion marker; confirms **numerical**, not physical, checks | Run completion |

The full implementation is `VTUAD_Synthetic_Data_Final_Production_v4.ipynb`. The results are not overwritten by simply rerunning the notebook unless `FORCE_REBUILD=True` is set.

## 5. Example: load the features, targets, provenance and QC

```python
from pathlib import Path
import pandas as pd

folder = Path("batch_output_final")
data = pd.read_parquet(folder / "vtuad_synthetic_final.parquet")
manifest = pd.read_csv(folder / "vtuad_synthetic_final_manifest.csv")
qc = pd.read_csv(folder / "vtuad_synthetic_final_qc.csv")

feature_cols = [c for c in data.columns if c.startswith("m") and "_TOL_" in c]
assert len(feature_cols) == 375
assert data["sample_id"].is_unique
assert manifest["sample_id"].is_unique and qc["sample_id"].is_unique

X = data[feature_cols]             # dB features; can contain NaN in masked edge minutes
y = data["share_added_vessel"]  # synthetic regression target between 0 and 1

review = manifest.merge(qc, on="sample_id", validate="one_to_one")
print("Rows:", len(data), "Features:", len(feature_cols))
print("Rows flagged for review:", int(review["flag_boost_gt_review_threshold"].sum()))
```

**Do not include** `has_controlled_addition`, `share_added_vessel`, `source_clip_uid`, `hull_id`, injected target share, or other generation/provenance fields in `X` as predictive inputs. `has_controlled_addition` directly reveals whether a controlled event was injected and would cause target leakage.

## 6. Suggested downstream use and validation safeguards

- Use the **375 acoustic feature columns** as inputs and `share_added_vessel` as the regression target. Some model families accept NaNs; others require missing-value handling within each training fold.
- Preserve the **QC report** instead of immediately deleting flagged samples. Compare using all rows versus predeclared QC-filtered subsets on the **same independent validation groups**.
- **Do not use a random row-level train/validation split**: neighboring 15-minute source windows can overlap. At minimum, keep `background_overlap_group` together; also avoid placing the same `hull_id`/clip into both folds where feasible. For stronger assessment, hold out whole sites and vessel identities, accounting for site imbalance.
- Treat synthetic-validation performance as **a simulation result**, not proof of real-test generalization. Avoid fitting training distributions, labels or augmentations on competition test examples.
- Do not confuse vessel **class imbalance** with a failure of the regression task: the target is energy fraction, not vessel type. Still report per-class coverage and investigate potential source bias.

## 7. Known limitations and scientific caveats

1. **Physical calibration not established.** Source WAV digital powers and the South African exported dB levels have no verified common absolute physical reference. Direct fraction scaling eliminates dependency on raw WAV absolute amplitude **in the arithmetic**, but does not prove the spectral-temporal mixtures are physically plausible.
2. **Large spectral increments remain.** **30,974 of 87,113** samples exceed the v4 experimental **30 dB maximum observed minute-band boost** review threshold. This is a flag for scrutiny, not an automatic invalidity rule.
3. **Source sounds are not isolated vessel-only truth.** VTUAD recordings may contain ambient noise; v4 uses recorded relative band-power trajectories, not a validated clean vessel/background decomposition.
4. **Backgrounds are not guaranteed vessel-free.** A zero-addition label means no *controlled* synthetic addition only.
5. **Source repetition and temporal overlap.** A finite pool of 486 clips is reused across 65,335 positive examples; some South African source windows overlap. Leakage-aware splits are essential.
6. **Assumed synthetic distributions.** The 25% zero fraction, positive-share prior, edge-minute masking, 2–12-minute duration, spectral tilt and 99.5th-percentile screen are experiment settings, not official claims about the hidden test distribution.
7. **Class distribution is unbalanced.** This follows the available sources and the selected mixing policy; coverage should be considered when interpreting downstream results.

## 8. Reported vessel-class distribution

| Source vessel class | Rows |
|---|---:|
| Tug | 25,267 |
| Cargo | 12,902 |
| Passenger ship | 9,548 |
| Other | 5,382 |
| Fishing | 4,573 |
| Pleasure craft | 4,299 |
| Dredger | 1,076 |
| Sailing | 806 |
| Tanker | 675 |
| Rescue | 537 |
| Pilot vessel | 270 |
| **No controlled addition (`none`)** | **21,778** |
| **Total** | **87,113** |

## 9. Responsibility boundary and attribution

This deliverable provides **synthetic data, reproducibility metadata and numerical QC**. Feature engineering for predictive models, model selection, model training, cross-validation design and competition submissions are **separate modeling responsibilities**.

**Source/attribution:** VTUAD (rebuilt) v1.3.3, Zenodo <https://zenodo.org/records/23773305>, CC BY 4.0. External-data use should be declared according to the competition requirements. The released South African data remain subject to their own competition data-use terms; check those terms before publicly redistributing raw measurements or synthetic derivatives. The public RubenPA implementation is cited as a design reference, not presented as our own original research.

---

**Handoff status:** v4 generated **87,113 synthetic rows** and completed **numerical QC PASS**. Physical-acoustic calibration and predictive validity on the real hidden distribution remain **unverified**.
