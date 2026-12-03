"""
=============================================================================
RoboMinds — Phase 3 Experiment 1: Adaptive Batch Normalization (AdaBN)
& Spectral Denoising for Cross-Domain Acoustic Fault Detection
=============================================================================
Tests parameter-free test-time domain adaptation (freezing all conv/dense
weights and updating only BatchNorm running mean/variance on disjoint
calibration audio) across all discovered MIMII SNR & machine conditions.

Outputs -> results/adabn/
  - adabn_results.json
  - adabn_comparison.png
  - adabn_calibration_curve.png
=============================================================================
"""

import copy
import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from robominds_core import (
    CFG,
    MODEL_PATH,
    RESULTS_DIR,
    SpectrogramDataset,
    discover_conditions,
    get_condition_files,
    load_pretrained_cnn,
)


def preload_loader(paths: list[str], labels: np.ndarray, denoise: bool = False, batch_size: int = 32) -> DataLoader:
    """Pre-compute spectrogram tensors once in RAM to avoid repeated WAV disk I/O."""
    ds = SpectrogramDataset(paths, labels, denoise=denoise)
    xs, ys = [], []
    for i in range(len(ds)):
        x, y = ds[i]
        xs.append(x)
        ys.append(y)
    return DataLoader(TensorDataset(torch.stack(xs), torch.tensor(ys, dtype=torch.long)), batch_size=batch_size, shuffle=False)

OUT_DIR = RESULTS_DIR / "adabn"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(42)
np.random.seed(42)


def adapt_adabn(model: nn.Module, calib_loader: DataLoader, device: torch.device) -> nn.Module:
    """
    Perform Adaptive Batch Normalization (Li et al., 2018) on a cloned model.
    Freezes all parameters, resets BatchNorm running stats, and estimates
    target-domain (mu, sigma) via gradient-free forward passes.
    """
    adapted = copy.deepcopy(model).to(device)
    for p in adapted.parameters():
        p.requires_grad = False

    for m in adapted.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.reset_running_stats()
            m.momentum = None  # Exact cumulative moving average across calibration stream

    adapted.train()
    with torch.no_grad():
        for x, _ in calib_loader:
            _ = adapted(x.to(device))

    adapted.eval()
    return adapted


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """Evaluate binary anomaly classification metrics on a DataLoader."""
    model.eval()
    all_true, all_prob = [], []
    t0 = time.time()
    for x, y in loader:
        logits = model(x.to(device))
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        all_prob.extend(probs.tolist())
        all_true.extend(y.numpy().tolist())
    elapsed = time.time() - t0

    y_true = np.array(all_true)
    y_prob = np.array(all_prob)
    y_pred = (y_prob >= 0.5).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="weighted"))
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = float("nan")
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fn_rate = float(fn / max(1, fn + tp))
    fp_rate = float(fp / max(1, fp + tn))
    ms_per_clip = (elapsed / max(1, len(y_true))) * 1000.0

    return {
        "acc": acc,
        "f1": f1,
        "auc": auc,
        "fn_rate": fn_rate,
        "fp_rate": fp_rate,
        "ms_per_clip": ms_per_clip,
        "cm": cm.tolist(),
    }


def split_calibration_and_test(root: Path, n_calib_norm: int = 32, n_test_each: int = 50):
    """
    Create strictly disjoint calibration (normal-only) and evaluation splits
    per machine ID. For 6 dB Fan/Pump, skips the first 200 normal clips used
    during original training so test & calibration clips are unseen.
    """
    calib_paths, calib_labels = [], []
    test_paths, test_labels = [], []

    # Offset past training normal clips if evaluating source 6 dB Fan/Pump
    is_source = root.name in ("fan", "pump") and root.parent.name == "dataset"
    norm_offset = 200 if is_source else 0
    abn_offset = 0

    for mid in CFG["mids"]:
        norm_dir = root / mid / "normal"
        abn_dir = root / mid / "abnormal"
        if norm_dir.exists():
            n_files = sorted(norm_dir.glob("*.wav"))
            # Disjoint test normal, then disjoint calibration normal
            test_n = n_files[norm_offset : norm_offset + n_test_each]
            calib_n = n_files[norm_offset + n_test_each : norm_offset + n_test_each + max(1, n_calib_norm // len(CFG["mids"]))]
            test_paths.extend(str(f) for f in test_n)
            test_labels.extend([0] * len(test_n))
            calib_paths.extend(str(f) for f in calib_n)
            calib_labels.extend([0] * len(calib_n))
        if abn_dir.exists():
            a_files = sorted(abn_dir.glob("*.wav"))
            test_a = a_files[abn_offset : abn_offset + n_test_each]
            test_paths.extend(str(f) for f in test_a)
            test_labels.extend([1] * len(test_a))

    return (
        calib_paths,
        np.array(calib_labels, dtype=np.int64),
        test_paths,
        np.array(test_labels, dtype=np.int64),
    )


def run_comparison():
    print("=" * 78)
    print("  ROBOMINDS — Phase 3: AdaBN & Spectral Denoising Evaluation")
    print(f"  Device: {DEVICE} | Model: {MODEL_PATH.name}")
    print("=" * 78)

    base_model = load_pretrained_cnn(MODEL_PATH, DEVICE)
    conditions = discover_conditions()
    print(f"  Discovered {len(conditions)} dataset conditions.\n")

    summary = []
    for cond in conditions:
        label = cond["label"]
        root = cond["path"]
        cp, cl, tp, tl = split_calibration_and_test(root, n_calib_norm=64, n_test_each=50)
        if len(tp) == 0 or len(cp) == 0:
            print(f"  [SKIP] {label} (insufficient files)")
            continue

        print(f"  Evaluating {label} | Calib(normal)={len(cp)} | Test={len(tp)} ({(tl==0).sum()}N / {(tl==1).sum()}A)")

        test_loader = preload_loader(tp, tl, denoise=False, batch_size=32)
        calib_loader = preload_loader(cp, cl, denoise=False, batch_size=32)

        # 1. Zero-Shot
        res_zs = evaluate_loader(base_model, test_loader, DEVICE)

        # 2. AdaBN (Normal-Only Calibration)
        adabn_model = adapt_adabn(base_model, calib_loader, DEVICE)
        res_adabn = evaluate_loader(adabn_model, test_loader, DEVICE)

        # 3. Spectral Denoising + AdaBN (especially relevant for 0 dB / -6 dB)
        test_dn_loader = preload_loader(tp, tl, denoise=True, batch_size=32)
        calib_dn_loader = preload_loader(cp, cl, denoise=True, batch_size=32)
        adabn_dn_model = adapt_adabn(base_model, calib_dn_loader, DEVICE)
        res_dn = evaluate_loader(adabn_dn_model, test_dn_loader, DEVICE)

        delta_acc = (res_adabn["acc"] - res_zs["acc"]) * 100
        delta_dn = (res_dn["acc"] - res_zs["acc"]) * 100
        print(
            f"    Zero-Shot: {res_zs['acc']*100:6.2f}% (AUC {res_zs['auc']:.4f}, FN {res_zs['fn_rate']*100:4.1f}%) | "
            f"AdaBN: {res_adabn['acc']*100:6.2f}% ({delta_acc:+.2f}%, AUC {res_adabn['auc']:.4f}) | "
            f"Denoise+AdaBN: {res_dn['acc']*100:6.2f}% ({delta_dn:+.2f}%)"
        )

        summary.append({
            "label": label,
            "snr": cond["snr"],
            "machine": cond["machine"],
            "n_calib": len(cp),
            "n_test": len(tp),
            "zero_shot": res_zs,
            "adabn": res_adabn,
            "denoise_adabn": res_dn,
        })

    # Calibration clip count curve on target SNR conditions (0 dB and -6 dB Fan+Pump)
    calib_counts = [8, 16, 32, 64, 128]
    curve_targets = [c for c in conditions if c["snr"] in ("0 dB", "-6 dB") and c["machine"] in ("Fan", "Pump")]
    curve_data = {}
    if curve_targets:
        print("\n  Running streaming calibration curve (N = 8..128 unlabeled normal clips)...")
        for cond in curve_targets:
            lbl = cond["label"]
            cp_all, cl_all, tp, tl = split_calibration_and_test(cond["path"], n_calib_norm=128, n_test_each=50)
            test_loader = preload_loader(tp, tl, denoise=False, batch_size=32)
            calib_all_ds = preload_loader(cp_all, cl_all, denoise=False, batch_size=128).dataset
            zs_acc = evaluate_loader(base_model, test_loader, DEVICE)["acc"] * 100
            accs = []
            for n_c in calib_counts:
                n_take = min(n_c, len(calib_all_ds))
                sub_x, sub_y = calib_all_ds.tensors[0][:n_take], calib_all_ds.tensors[1][:n_take]
                c_loader = DataLoader(TensorDataset(sub_x, sub_y), batch_size=min(32, n_take), shuffle=False)
                adapted = adapt_adabn(base_model, c_loader, DEVICE)
                accs.append(evaluate_loader(adapted, test_loader, DEVICE)["acc"] * 100)
            curve_data[lbl] = {"zero_shot": zs_acc, "counts": calib_counts, "accs": accs}
            print(f"    {lbl:<16}: ZS={zs_acc:.1f}% -> " + ", ".join(f"N={n}:{a:.1f}%" for n, a in zip(calib_counts, accs)))

    # Save JSON
    out_json = OUT_DIR / "adabn_results.json"
    with open(out_json, "w") as f:
        json.dump(
            {
                "timestamp": datetime.now().isoformat(),
                "device": str(DEVICE),
                "conditions": summary,
                "calibration_curve": curve_data,
            },
            f,
            indent=2,
        )
    print(f"\n  [Saved] {out_json}")

    # Plot 1: Bar comparison
    if summary:
        labels = [s["label"] for s in summary]
        zs_acc = [s["zero_shot"]["acc"] * 100 for s in summary]
        ab_acc = [s["adabn"]["acc"] * 100 for s in summary]
        dn_acc = [s["denoise_adabn"]["acc"] * 100 for s in summary]

        x = np.arange(len(labels))
        w = 0.26
        fig, ax = plt.subplots(figsize=(14, 6))
        b1 = ax.bar(x - w, zs_acc, w, label="Zero-Shot (Source BN)", color="#64748b")
        b2 = ax.bar(x, ab_acc, w, label="AdaBN (Target BN, Unlabeled)", color="#0ea5e9")
        b3 = ax.bar(x + w, dn_acc, w, label="Spectral Denoise + AdaBN", color="#10b981")

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
        ax.set_ylabel("Accuracy (%)", fontsize=11)
        ax.set_ylim(0, 110)
        ax.set_title("Cross-Domain Adaptation: Zero-Shot vs. AdaBN vs. Denoise+AdaBN", fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        p1 = OUT_DIR / "adabn_comparison.png"
        plt.savefig(p1, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [Saved] {p1}")

    # Plot 2: Calibration curve
    if curve_data:
        fig, ax = plt.subplots(figsize=(9, 5))
        colors = ["#0284c7", "#059669", "#d97706", "#dc2626"]
        for (lbl, d), col in zip(curve_data.items(), colors):
            xs = [0] + d["counts"]
            ys = [d["zero_shot"]] + d["accs"]
            ax.plot(xs, ys, marker="o", lw=2.2, color=col, label=lbl)
        ax.set_xlabel("Unlabeled Calibration Clips Collected by Patrol Robot (N)", fontsize=10)
        ax.set_ylabel("Target-Domain Accuracy (%)", fontsize=10)
        ax.set_title("Few-Clip Test-Time Adaptation Curve (AdaBN)", fontsize=12, fontweight="bold")
        ax.set_xticks([0] + calib_counts)
        ax.set_xticklabels(["0\n(Zero-Shot)"] + [str(c) for c in calib_counts])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        plt.tight_layout()
        p2 = OUT_DIR / "adabn_calibration_curve.png"
        plt.savefig(p2, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [Saved] {p2}")


if __name__ == "__main__":
    run_comparison()
