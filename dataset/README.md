# MIMII Industrial Acoustic Dataset - RoboMinds Subset & Full Source Guide

## Source Dataset
- **Name:** MIMII Dataset (Malfunctioning Industrial Machine Investigation and Inspection)
- **Authors:** Harsh Purohit, Ryo Tanabe, Kenji Ichige, Takashi Endo, Yuki Nikaido, Kaori Suefusa, Yohei Kawaguchi (Hitachi, Ltd., DCASE 2019)
- **DOI:** `10.5281/zenodo.3384388`
- **URL:** https://zenodo.org/records/3384388
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)
- **Audio Format:** 16 kHz sampling rate, 16-bit PCM WAV, 10.0 seconds per clip (mono channel extracted from 8-channel circular array)

---

## Full 12-Condition Corpus Used in RoboMinds Experiments

The complete 12-condition corpus (4 industrial machine classes x 3 background factory SNR levels) totals ~45 GB uncompressed and therefore cannot be uploaded directly inside Google Drive alongside the submission. This folder includes `sample_clips/` (16 representative 10-second WAV files spanning all 4 machine types, both normal and abnormal) for immediate testing and reproducibility.

| Machine Class | Machine IDs | SNR Levels Evaluated | Phase 1 Role (Source Training) | Phase 2/3 Role (Cross-Domain Eval) |
| :--- | :---: | :---: | :--- | :--- |
| **Fan** | `id_00, id_02, id_04, id_06` | `+6 dB`, `0 dB`, `-6 dB` | `6 dB` only (first 200 normal/ID + all abnormal) | 400 unseen clips/SNR (`norm_offset=200` on `6 dB`) |
| **Pump** | `id_00, id_02, id_04, id_06` | `+6 dB`, `0 dB`, `-6 dB` | `6 dB` only (first 200 normal/ID + all abnormal) | 400 unseen clips/SNR (`norm_offset=200` on `6 dB`) |
| **Slider** | `id_00, id_02, id_04, id_06` | `+6 dB`, `0 dB`, `-6 dB` | Completely excluded from training | 400 unseen clips/SNR (zero-shot & AdaBN) |
| **Valve** | `id_00, id_02, id_04, id_06` | `+6 dB`, `0 dB`, `-6 dB` | Completely excluded from training | 400 unseen clips/SNR (zero-shot & AdaBN) |

---

## Exact Sample Allocation & Anti-Leakage Design
1. **Phase 1 Supervised Split (`ura521_mimii_project.py`):** 3,531 clips from `6 dB Fan` and `6 dB Pump`, split stratified 80/20 (`random_state=42`) into 2,824 training clips and 707 held-out test clips (320 normal, 387 abnormal).
2. **Phase 2 & 3A Cross-Domain Benchmark (`cross_snr_eval.py`, `adabn_adaptation.py`):** 400 balanced clips per condition (50 normal + 50 abnormal per machine ID x 4 IDs) across all 12 conditions (4,800 clips total). On source `6 dB Fan` and `6 dB Pump`, the first 200 normal clips per machine ID are skipped (`norm_offset=200`) to guarantee zero overlap with Phase 1 training data. AdaBN calibration uses 64 disjoint normal clips per condition.
3. **Phase 3B Unsupervised Baseline (`unsupervised_autoencoder.py`):** Trained strictly on 1,152 normal clips (128 normal validation clips, zero abnormal labels) and evaluated on the exact same 707 held-out test clips plus all 12 unseen cross-domain sets.

---

## Included Representative Audio Samples (`sample_clips/`)
`sample_clips/` contains 16 verified 10-second WAV clips (2 normal + 2 abnormal each from `6 dB Fan`, `6 dB Pump`, `6 dB Slider`, and `6 dB Valve`) so an evaluator can run single-clip diagnostics immediately without downloading all 45 GB from Zenodo.
