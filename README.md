# RoboMinds: Cross-Domain Acoustic Fault Detection and Autonomous ROS 2 Patrol

Non-contact acoustic predictive maintenance for rotating industrial machinery, pairing a Log-Mel convolutional network, zero-label test-time domain adaptation (AdaBN), Dynamic INT8 edge compression, and a closed-loop ROS 2 Humble / Ignition Gazebo 6 inspection rover.

Developed at Thapar Institute of Engineering & Technology (TIET), Patiala (URA521: Artificial Intelligence for Robotics).

| Ignition Gazebo 6 (12 x 12 m Industrial Bay) | RViz2 (Live Semantic Fault Map & LiDAR) |
| :---: | :---: |
| ![Gazebo Industrial Plant](results/ros2/gazebo_plant_world.jpg) | ![RViz2 Live Patrol](results/ros2/rviz_patrol_live.jpg) |

---

## Overview

Wired vibration accelerometers provide reliable fault telemetry, yet retrofitting sensors, cabling, and power onto every exhaust fan and water pump across a facility is rarely economical. RoboMinds replaces per-asset hardware with a single autonomous rover that patrols utility stations at a 1-meter standoff distance, captures ambient 16 kHz audio, runs millisecond onboard diagnostics, adapts to harsh background noise or concrete reverberation without fault labels, and dispatches tiered maintenance alerts over ROS 2.

```text
16 kHz Mono Audio (10 s)
        |
        v
[Optional Bandpass / Spectral Gating] -> 128-Band Log-Mel Spectrogram (128x128 float32)
        |
        v
AcousticCNN (3 double-Conv BN blocks, 8.67M params) + Zero-Label AdaBN (64 normal clips)
        |
        +--> Grad-CAM (Conv Block 3, 2-8 kHz physical harmonic verification)
        +--> Dynamic INT8 Linear Head (33.12 MB -> 9.12 MB, 6.09 ms CPU, 0.00% drop)
        |
        v
ROS 2 Humble 4-Tier Dispatch Policy -> Gazebo 6 Rover + RViz2 3D Fault Beacons
```

---

## Key Experimental Results

All evaluations follow a strict zero-leakage protocol on the public [MIMII Industrial Sound Dataset](https://doi.org/10.5281/zenodo.3384388). Supervised training uses only clean `+6 dB` Fan and Pump audio (first 200 normal clips per machine ID plus abnormal clips; stratified 80/20 split, seed 42). All 12-condition tests (`400` clips per condition, `4,800` unseen clips total) enforce `norm_offset=200` on source `6 dB` Fan and Pump so training, test, and calibration buffers never overlap.

### 1. In-Domain Held-Out Benchmark (707 Strictly Held-Out 6 dB Clips)

| Model | Paradigm | Accuracy | F1-Score | AUC-ROC | Missed Faults (FN) | Latency | Model Footprint |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DCASEFrameAE` (Hitachi baseline) | Unsupervised (0 fault labels) | 66.05% | 0.6562 | 0.7891 | MSE threshold | 2.62 ms (GPU/clip) | 0.77 MB (200.9k) |
| `MFCC + SVM (RBF)` | Supervised (160-D MFCC) | 97.74% | 0.9774 | 0.9960 | 9 / 387 | 0.24 ms (CPU) | 160-D tabular |
| `MFCC + Random Forest` | Supervised (160-D MFCC) | 98.16% | 0.9816 | 0.9988 | 5 / 387 | 0.11 ms (CPU) | 200 trees |
| **`AcousticCNN` (FP32)** | Supervised (128x128 Log-Mel) | **99.43%** | **0.9943** | **0.9998** | **2 / 387 (0.5%)** | 9.05 ms (CPU) / 0.54 ms (GPU) | 33.12 MB (8.67M) |
| **`AcousticCNN` (Dynamic INT8)** | Quantized `nn.Linear` head | **99.43%** | **0.9943** | **0.9998** | **2 / 387 (0.5%)** | **6.09 ms (CPU, 164 Hz)** | **9.12 MB (-72.5%)** |

Per-asset unseen AUC for normal-only `DCASEFrameAE` reaches `0.9922` (Fan) and `0.8159` (Pump); combined threshold accuracy is bounded by sharing one global MSE cutoff (`0.31644`) across machines with distinct baseline energy floors.

### 2. Full 12-Condition Cross-Domain Audit & Zero-Label AdaBN Recovery

Pairing stationary spectral gating (`noisereduce`, `prop_decrease=0.80`) with zero-gradient Adaptive Batch Normalization (AdaBN over `64` unlabeled normal target clips) recovers substantial accuracy without retraining or fault labels:

| Condition (400 Unseen Clips) | CNN Zero-Shot | AdaBN Only | Denoise + AdaBN | Accuracy Delta | Adapted AUC | DCASE-AE AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `6 dB Fan` (source unseen) | 100.00% | 100.00% | 99.25% | -0.75% | 0.9998 | 0.9922 |
| `6 dB Pump` (source unseen) | 83.50% | 82.50% | 85.00% | +1.50% | 0.9666 | 0.8159 |
| `0 dB Fan` | 92.25% | 90.25% | 88.75% | -3.50% | 0.9688 | 0.8395 |
| **`0 dB Pump`** | 87.75% | 88.00% | **91.00%** | **+3.25%** | **0.9730** | 0.7470 |
| `-6 dB Fan` | 70.75% | 72.75% | 73.75% | +3.00% | 0.8648 | 0.5174 |
| **`-6 dB Pump`** | 58.50% | 63.00% | **69.50%** | **+11.00%** | **0.7987** | 0.4939 |
| **`6 dB Slider`** (unseen class) | 29.50% | 33.25% | 42.50% | +13.00% | 0.3699 | **0.7578** |
| **`6 dB Valve`** (unseen class) | 52.75% | 59.50% | **66.25%** | **+13.50%** | **0.7000** | 0.3027 |

On unseen `6 dB Valve`, Denoise + AdaBN cuts missed faults from `74.5%` down to `21.0%`. On `6 dB Slider`, linear sliding friction differs physically from rotary Fan/Pump harmonics, defining the boundary of BatchNorm-only adaptation; notably, normal-only `DCASEFrameAE` reaches `0.7578` AUC there (`+0.4574` over zero-shot CNN), motivating hybrid supervised-unsupervised routing in production.

![Full 12-Condition AdaBN Matrix](results/adabn/full_12cond_heatmap.png)

### 3. Physical Explainability (Grad-CAM) & Simulated Campus Acoustic Shift

Conv Block 3 Grad-CAM overlays verify that `AcousticCNN` tracks physical `2-8 kHz` harmonic wear bands even when `-6 dB` factory noise dominates the lower spectrum. Under a physics-based utility-room shift (`T60 = 1.0 s` concrete reverberation RIR, MEMS `<200 Hz` roll-off with `3 kHz` capsule peak, and `50 Hz` Indian mains hum), reverberation lifts raw softmax scores across both classes even while ROC ranking stays near `0.89`. Moving the decision cutoff to the 90th percentile of `64` unlabeled normal calibration clips recovers Fan accuracy by **+14.75%** (`62.00% -> 76.75%`, `0.8910` AUC) and Pump accuracy by **+29.75%** (`51.75% -> 81.50%`, `0.8961` AUC).

| Conv Block 3 Grad-CAM Saliency | Simulated Concrete-Reverb Campus Shift |
| :---: | :---: |
| ![Grad-CAM Overlays](results/explainability/gradcam_spectrograms.png) | ![Campus Shift Recovery](results/campus_sim/campus_sim_comparison.png) |

### 4. Closed-Loop ROS 2 Humble & Ignition Gazebo 6 Verification

Three asynchronous ROS 2 nodes (`patrol_coordinator_node`, `acoustic_listener_node`, `fault_classifier_node`) autonomously audit four plant stations with live PyTorch CUDA inference (`1.38-1.80 ms` per station) and RViz2 3D status markers:

| Station Asset | Map `(x, y)` m | Ground Truth | Predicted `P(Anomaly)` | Latency | ROS 2 Dispatch Action |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `HVAC_A3` (Fan `id_00`) | `(-4.0, 3.0)` | Normal | `4.4%` | <2 ms | `CONTINUE_PATROL` (Green beacon) |
| `HVAC_A2` (Fan `id_02`) | `(4.0, 3.0)` | Abnormal | `100.0%` | `1.38 ms` | `IMMEDIATE_ALERT` (Red beacon, `3.0 s` halt) |
| `PUMP_W1` (Pump `id_00`) | `(4.0, -3.0)` | Abnormal | `97.4%` | `1.54 ms` | `IMMEDIATE_ALERT` (Red beacon, `3.0 s` halt) |
| `PUMP_L4` (Pump `id_04`) | `(-4.0, -3.0)` | Normal | `0.0%` | `1.80 ms` | `CONTINUE_PATROL` (Green beacon) |

---

## Repository Structure

```text
robominds-acoustic-patrol/
├── robominds_core.py              # Shared AcousticCNN, float32 Log-Mel pipeline, anti-leakage loader
├── ura521_mimii_project.py        # Phase 1 training (MFCC+SVM, MFCC+RF, AcousticCNN)
├── cross_snr_eval.py              # 12-condition leak-free zero-shot evaluation
├── adabn_adaptation.py            # Zero-label AdaBN, spectral gating, and N=8..128 calibration sweep
├── unsupervised_autoencoder.py    # Hitachi-style 5-frame DCASEFrameAE (8-D bottleneck)
├── gradcam_explainability.py      # Conv Block 3 Grad-CAM overlays
├── campus_domain_shift_sim.py     # Concrete RIR + MEMS + 50 Hz mains shift simulator
├── campus_eval.py                 # Field audio recorder and AdaBN evaluator for physical rooms
├── quantize_int8_edge.py          # Dynamic INT8 quantization & CPU latency benchmark
├── live_demo.py                   # Interactive CPU patrol & single-clip diagnostic CLI
├── RUN_ROS2_SIM.sh                # One-command ROS 2 Humble + Ignition Gazebo 6 + RViz2 launch
├── robominds_ros2_ws/             # ROS 2 Humble package source (robominds_patrol)
├── dataset/README.md              # MIMII Zenodo download guide and expected directory layout
├── results/                       # Verified plots, JSON benchmark dumps, and trained .pt weights
├── docs/                          # Final technical report PDF (14 pp) and 8-slide overview PDF
└── paper/                         # IEEEtran LaTeX manuscript (RoboMinds_IEEE_Paper.tex)
```

---

## Quickstart

### 1. Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Dataset Setup (MIMII)

Raw audio (~100 GB) is intentionally excluded from Git. Download the MIMII archives (`+6 dB`, `0 dB`, `-6 dB` for Fan, Pump, Slider, and Valve) from Zenodo (`DOI: 10.5281/zenodo.3384388`) and follow the folder mapping in [`dataset/README.md`](dataset/README.md).

### 3. Run Benchmarks or Edge Compression

```bash
# Edge INT8 quantization & CPU latency verification (uses included results/best_model.pt)
python quantize_int8_edge.py

# Interactive CPU patrol & single-clip diagnostic CLI (requires MIMII clips under dataset/)
python live_demo.py

# Full 12-condition zero-shot + AdaBN + spectral gating evaluation
python cross_snr_eval.py
python adabn_adaptation.py

# Unsupervised DCASEFrameAE, Grad-CAM, and simulated campus shift
python unsupervised_autoencoder.py
python gradcam_explainability.py
python campus_domain_shift_sim.py
```

### 4. Launch Live ROS 2 Humble + Ignition Gazebo 6 Simulation (Ubuntu 22.04)

Requires ROS 2 Humble, Ignition Gazebo 6 (`ros-humble-ros-gz`), and RViz2:

```bash
./RUN_ROS2_SIM.sh
```

---

## Documentation & Publication Manuscript

- **Full Technical Report (14 pages):** [`docs/RoboMinds_URA521_Report.pdf`](docs/RoboMinds_URA521_Report.pdf)
- **Concise Technical Deck (8 slides):** [`docs/RoboMinds_Technical_Overview.pdf`](docs/RoboMinds_Technical_Overview.pdf)
- **IEEEtran LaTeX Manuscript:** [`paper/RoboMinds_IEEE_Paper.tex`](paper/RoboMinds_IEEE_Paper.tex)

---

## Contributors (Team RoboMinds)

- **Aaditya Sabharwal** (Team Lead) - System architecture, AdaBN domain adaptation, Dynamic INT8 quantization, and ROS 2 / Gazebo integration
- **Armanpreet Kaur** - Literature review, problem framing, campus acoustic shift analysis, and technical discussion
- **Kalpna Bisht** - MIMII dataset curation, anti-leakage protocol, and signal preprocessing pipeline
- **Sukhman** - Classical MFCC baselines (SVM, Random Forest), `AcousticCNN`, and `DCASEFrameAE` benchmarking
- **Anshuman Sharma** - 12-condition cross-SNR evaluation, Grad-CAM explainability, and ROS 2 patrol verification

Supervised by **Dr. Subhash Pratap**, Thapar Institute of Engineering & Technology (TIET), Patiala.

---

## License

Released under the [MIT License](LICENSE). The MIMII dataset remains governed by its original [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license (Purohit et al., DCASE 2019).
