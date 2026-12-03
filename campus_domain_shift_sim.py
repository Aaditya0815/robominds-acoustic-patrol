"""
=============================================================================
RoboMinds — Phase 3 Experiment 5: Physics-Based Simulated Campus Acoustic
Domain Shift & Interpolated AdaBN Evaluation
=============================================================================
Models the three physical domain shifts between Hitachi's studio MIMII
recordings and a real campus mechanical corridor (e.g. TIET Block A / Pump
House) when physical field recordings are not yet captured:
  1. Concrete room reverberation (Schroeder/exponential diffuse RIR, T60=1.0s)
  2. Low-cost MEMS microphone frequency response (200 Hz HPF + 3 kHz resonance)
  3. 50 Hz Indian mains hum + harmonics + standoff distance attenuation

Evaluates Zero-Shot vs. Hard-Reset AdaBN vs. Soft-Interpolated AdaBN
(alpha=0.5) + Spectral Denoising on unseen 6 dB Fan+Pump clips.

Outputs -> results/campus_sim/
  - campus_sim_results.json
  - campus_sim_comparison.png
=============================================================================
"""

import copy
import json
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import noisereduce as nr
import numpy as np
import scipy.signal as signal
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from robominds_core import (
    CFG,
    DATASET_DIR,
    MODEL_PATH,
    RESULTS_DIR,
    load_pretrained_cnn,
    load_wav,
    spec_to_tensor,
)

OUT_DIR = RESULTS_DIR / "campus_sim"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

rng = np.random.default_rng(42)
torch.manual_seed(42)


def make_concrete_rir(sr: int = 16000, t60: float = 1.0) -> np.ndarray:
    """Synthesize a physically plausible concrete utility-room impulse response."""
    n_rir = int(sr * 0.6)
    t = np.arange(n_rir) / sr
    decay = np.exp(-6.9078 * t / t60)  # -60 dB at t = T60
    rir = rng.standard_normal(n_rir) * decay
    rir[0] = 1.0  # Direct path arrival
    # Early concrete wall reflections at ~12ms, 23ms, 38ms
    for delay_s, gain in [(0.012, 0.55), (0.023, 0.35), (0.038, 0.22)]:
        rir[int(delay_s * sr)] += gain
    rir /= np.sqrt(np.sum(rir ** 2) + 1e-12)
    return rir.astype(np.float32)


RIR_CONCRETE = make_concrete_rir(CFG["sr"], t60=1.0)
SOS_MEMS_HPF = signal.butter(4, 200.0, btype="highpass", fs=CFG["sr"], output="sos")
B_PEAK, A_PEAK = signal.iirpeak(3000.0 / (CFG["sr"] / 2.0), Q=2.5)


def simulate_campus_acoustics(y: np.ndarray) -> np.ndarray:
    """Apply room reverb + MEMS mic roll-off/3kHz resonance + 50Hz mains shift."""
    # 1. Room reverberation (concrete workshop T60=1.0s)
    y_rev = signal.fftconvolve(y, RIR_CONCRETE, mode="full")[: len(y)]
    # 2. MEMS microphone (<200 Hz roll-off + 3 kHz capsule resonance)
    y_mic = signal.sosfilt(SOS_MEMS_HPF, y_rev)
    y_mic = signal.lfilter(B_PEAK, A_PEAK, y_mic)
    # 3. 50 Hz + 100 Hz electrical hum + distance attenuation + mild sensor noise
    t = np.arange(len(y_mic), dtype=np.float32) / CFG["sr"]
    rms = float(np.sqrt(np.mean(y_mic ** 2)) + 1e-8)
    hum = 0.08 * rms * (np.sin(2 * np.pi * 50.0 * t) + 0.5 * np.sin(2 * np.pi * 100.0 * t))
    floor = 0.05 * rms * rng.standard_normal(len(y_mic)).astype(np.float32)
    return (0.75 * y_mic + hum + floor).astype(np.float32)


def bandpass_200_7500(y: np.ndarray) -> np.ndarray:
    sos = signal.butter(4, [200.0, 7500.0], btype="bandpass", fs=CFG["sr"], output="sos")
    return signal.sosfiltfilt(sos, y).astype(np.float32)


def adapt_soft_adabn(model: nn.Module, calib_x: torch.Tensor, alpha: float = 0.5) -> nn.Module:
    """
    Interpolated AdaBN: blends source BatchNorm (mu_s, var_s) with target
    campus stats (mu_t, var_t) via factor alpha to prevent small-batch collapse.
    """
    src_stats = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            src_stats[name] = (m.running_mean.clone(), m.running_var.clone())

    tgt = copy.deepcopy(model).to(DEVICE)
    for p in tgt.parameters():
        p.requires_grad = False
    for m in tgt.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None

    tgt.train()
    with torch.no_grad():
        for (bx,) in DataLoader(TensorDataset(calib_x), batch_size=32, shuffle=False):
            _ = tgt(bx.to(DEVICE))
    tgt.eval()

    if alpha < 1.0:
        for name, m in tgt.named_modules():
            if isinstance(m, nn.BatchNorm2d):
                sm, sv = src_stats[name]
                m.running_mean.copy_((1.0 - alpha) * sm.to(DEVICE) + alpha * m.running_mean)
                m.running_var.copy_((1.0 - alpha) * sv.to(DEVICE) + alpha * m.running_var)
    return tgt


@torch.no_grad()
def eval_tensors(model: nn.Module, x: torch.Tensor, y_true: np.ndarray, calib_x: torch.Tensor | None = None) -> dict:
    model.eval()
    probs = []
    for (bx,) in DataLoader(TensorDataset(x), batch_size=32, shuffle=False):
        probs.extend(torch.softmax(model(bx.to(DEVICE)), dim=1)[:, 1].cpu().numpy().tolist())
    p = np.array(probs)
    pred_fixed = (p >= 0.5).astype(int)

    # Normal-only threshold calibration (using target normal clips only, zero anomaly labels)
    thresh = 0.5
    if calib_x is not None:
        c_probs = []
        for (bx,) in DataLoader(TensorDataset(calib_x), batch_size=32, shuffle=False):
            c_probs.extend(torch.softmax(model(bx.to(DEVICE)), dim=1)[:, 1].cpu().numpy().tolist())
        thresh = float(np.percentile(c_probs, 90))
    pred_cal = (p >= thresh).astype(int)

    return {
        "acc": float(accuracy_score(y_true, pred_fixed)),
        "acc_calibrated": float(accuracy_score(y_true, pred_cal)),
        "calibrated_thresh": thresh,
        "f1_calibrated": float(f1_score(y_true, pred_cal, average="weighted")),
        "auc": float(roc_auc_score(y_true, p)),
        "fn_rate": float(np.sum((y_true == 1) & (pred_cal == 0)) / max(1, np.sum(y_true == 1))),
    }


def main():
    print("=" * 78)
    print("  ROBOMINDS — Physics-Based Simulated Campus Acoustic Domain Shift")
    print("  (T60=1.0s Concrete Reverb + MEMS Mic Roll-off/3kHz + 50Hz Mains Hum)")
    print("=" * 78)

    base_model = load_pretrained_cnn(MODEL_PATH, DEVICE)
    results = {}

    for machine in ["fan", "pump"]:
        # Strictly unseen clips (normal[200:] + abnormal[:50])
        test_p, test_y, cal_p = [], [], []
        for mid in CFG["mids"]:
            n_files = sorted((DATASET_DIR / machine / mid / "normal").glob("*.wav"))
            a_files = sorted((DATASET_DIR / machine / mid / "abnormal").glob("*.wav"))
            test_p.extend(str(f) for f in n_files[200:250])
            test_y.extend([0] * len(n_files[200:250]))
            test_p.extend(str(f) for f in a_files[:50])
            test_y.extend([1] * len(a_files[:50]))
            cal_p.extend(str(f) for f in n_files[250:266])  # 16*4 = 64 normal calibration clips
        test_y = np.array(test_y)

        print(f"\n  Simulating campus acoustics for {machine.upper()} (Test={len(test_p)}, Calib={len(cal_p)})...")
        x_clean = torch.stack([spec_to_tensor(load_wav(fp)) for fp in test_p])
        wavs_sim = [simulate_campus_acoustics(load_wav(fp)) for fp in test_p]
        x_sim = torch.stack([spec_to_tensor(w) for w in wavs_sim])
        x_sim_bp_dn = torch.stack([
            spec_to_tensor(nr.reduce_noise(y=bandpass_200_7500(w), sr=CFG["sr"], prop_decrease=0.75, stationary=True))
            for w in wavs_sim
        ])

        cal_sim = [simulate_campus_acoustics(load_wav(fp)) for fp in cal_p]
        x_cal_sim = torch.stack([spec_to_tensor(w) for w in cal_sim])
        x_cal_bp_dn = torch.stack([
            spec_to_tensor(nr.reduce_noise(y=bandpass_200_7500(w), sr=CFG["sr"], prop_decrease=0.75, stationary=True))
            for w in cal_sim
        ])

        r_clean = eval_tensors(base_model, x_clean, test_y)
        r_zs = eval_tensors(base_model, x_sim, test_y)
        m_hard = adapt_soft_adabn(base_model, x_cal_sim, alpha=1.0)
        m_soft = adapt_soft_adabn(base_model, x_cal_sim, alpha=0.5)
        m_full = adapt_soft_adabn(base_model, x_cal_bp_dn, alpha=0.5)
        r_hard = eval_tensors(m_hard, x_sim, test_y, x_cal_sim)
        r_soft = eval_tensors(m_soft, x_sim, test_y, x_cal_sim)
        r_full = eval_tensors(m_full, x_sim_bp_dn, test_y, x_cal_bp_dn)

        results[machine] = {
            "clean_studio": r_clean,
            "campus_sim_zeroshot": r_zs,
            "campus_sim_adabn_hard": r_hard,
            "campus_sim_adabn_soft": r_soft,
            "campus_sim_bp_denoise_soft_adabn": r_full,
        }
        print(f"    Studio Clean          : Acc={r_clean['acc']*100:6.2f}% | AUC={r_clean['auc']:.4f}")
        print(f"    Campus Sim Zero-Shot  : Acc={r_zs['acc']*100:6.2f}% | AUC={r_zs['auc']:.4f}")
        print(f"    Hard AdaBN + CalibTh  : Fixed={r_hard['acc']*100:5.1f}% -> Calib={r_hard['acc_calibrated']*100:6.2f}% | AUC={r_hard['auc']:.4f}")
        print(f"    Soft AdaBN + CalibTh  : Fixed={r_soft['acc']*100:5.1f}% -> Calib={r_soft['acc_calibrated']*100:6.2f}% | AUC={r_soft['auc']:.4f}")
        print(f"    BP+Dn+SoftAdaBN+Calib : Fixed={r_full['acc']*100:5.1f}% -> Calib={r_full['acc_calibrated']*100:6.2f}% | AUC={r_full['auc']:.4f}")

    out_json = OUT_DIR / "campus_sim_results.json"
    out_json.write_text(json.dumps({"timestamp": datetime.now().isoformat(), "results": results}, indent=2))
    print(f"\n  [Saved] {out_json}")

    # Plot
    stages = [
        ("clean_studio", "Studio 6dB\n(Clean)"),
        ("campus_sim_zeroshot", "Campus Sim\n(Zero-Shot)"),
        ("campus_sim_adabn_hard", "Hard AdaBN\n(alpha=1.0)"),
        ("campus_sim_adabn_soft", "Soft AdaBN\n(alpha=0.5)"),
        ("campus_sim_bp_denoise_soft_adabn", "BP+Denoise\n+Soft AdaBN"),
    ]
    x = np.arange(len(stages))
    w = 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    fan_acc = [results["fan"][k]["acc_calibrated"] * 100 for k, _ in stages]
    pump_acc = [results["pump"][k]["acc_calibrated"] * 100 for k, _ in stages]
    fan_auc = [results["fan"][k]["auc"] * 100 for k, _ in stages]
    pump_auc = [results["pump"][k]["auc"] * 100 for k, _ in stages]

    for ax, fv, pv, title, ylabel in [
        (ax1, fan_acc, pump_acc, "Calibrated Accuracy (%) Under Campus Shift", "Accuracy (%)"),
        (ax2, fan_auc, pump_auc, "AUC-ROC x100 Under Campus Shift", "AUC-ROC x100"),
    ]:
        b1 = ax.bar(x - w / 2, fv, w, label="Industrial Fan", color="#0284c7")
        b2 = ax.bar(x + w / 2, pv, w, label="Centrifugal Pump", color="#f59e0b")
        for bars in (b1, b2):
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", fontsize=8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in stages], fontsize=8.5)
        ax.set_ylim(0, 114)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)

    plt.suptitle("Simulated Campus Domain Shift (Concrete Reverb T60=1.0s + MEMS Mic + 50Hz Hum)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    out_png = OUT_DIR / "campus_sim_comparison.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {out_png}")


if __name__ == "__main__":
    main()
