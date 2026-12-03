"""
=============================================================================
URA521 - AI for Robotics | TIET 2026 | RoboMinds Team
Cross-SNR & Cross-Machine Zero-Shot Robustness Evaluation
=============================================================================
PURPOSE:
  Loads the pre-trained AcousticCNN (results/best_model.pt, trained only on
  6 dB Fan + Pump) and evaluates it inference-only across all 12 MIMII
  conditions (4 machines x 3 SNRs) using strictly unseen clips:
    - 6 dB Fan & Pump use norm_offset=200 to exclude the 200 normal clips per
      machine ID used during supervised training (zero data leakage).
    - All 12 conditions evaluate 400 balanced clips (200 normal + 200 abnormal,
      or all available clips per machine ID).

OUTPUT -> results/cross_snr/
  - cross_snr_bar_chart.png
  - confusion_matrices_all.png
  - cross_snr_results.json
  - WEEKLY_LAB_UPDATE.md

RUN:
  python cross_snr_eval.py
=============================================================================
"""

import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from robominds_core import (
    DATASET_DIR,
    MODEL_PATH,
    RESULTS_DIR,
    SpectrogramDataset,
    discover_conditions,
    get_condition_files,
    load_pretrained_cnn,
)

warnings.filterwarnings("ignore")
np.random.seed(42)

OUT_DIR = RESULTS_DIR / "cross_snr"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 32
MAX_NORM = 50
MAX_ABN = 50


def evaluate_condition(model, condition):
    label = condition["label"]
    n_off = 200 if (condition["snr"] == "6 dB" and condition["machine"] in ("Fan", "Pump")) else 0
    paths, labels = get_condition_files(
        condition["path"], max_norm=MAX_NORM, max_abn=MAX_ABN, norm_offset=n_off
    )
    if len(paths) == 0:
        print(f"  [SKIP] {label} - no audio files found at {condition['path']}")
        return None

    n_norm = int(np.sum(labels == 0))
    n_abn = int(np.sum(labels == 1))
    print(f"\n  Evaluating: {label} ({n_norm} normal, {n_abn} abnormal, offset={n_off}) ...")

    ds = SpectrogramDataset(paths, labels, denoise=False)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    all_preds, all_probs, all_true = [], [], []
    model.eval()
    t0 = time.time()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            all_preds.extend(preds.tolist())
            all_probs.extend(probs.tolist())
            all_true.extend(y.numpy().tolist())

    elapsed = time.time() - t0
    latency_ms = (elapsed / max(1, len(paths))) * 1000.0

    y_true = np.array(all_true)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="weighted")
    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = float("nan")
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fn_rate = fn / max(1, fn + tp)

    print(
        f"    Acc={acc*100:.2f}%  F1={f1:.4f}  AUC={auc:.4f}  "
        f"FN-Rate={fn_rate*100:.1f}%  Latency={latency_ms:.2f}ms/clip"
    )

    return {
        "label": label,
        "snr_tag": condition["snr"],
        "machine": condition["machine"],
        "n_total": len(paths),
        "n_normal": n_norm,
        "n_abnormal": n_abn,
        "norm_offset": n_off,
        "acc": float(acc),
        "f1": float(f1),
        "auc": float(auc),
        "fn_rate": float(fn_rate),
        "latency_ms": float(latency_ms),
        "cm": cm.tolist(),
    }


def plot_bar_chart(results):
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "axes.edgecolor": "#444444", "axes.linewidth": 0.8}
    )
    labels = [r["label"].replace(" -- ", "\n") for r in results]
    accs = [r["acc"] * 100 for r in results]
    aucs = [r["auc"] * 100 for r in results]

    snr_colors = {"6 dB": "#1B365D", "0 dB": "#B45309", "-6 dB": "#8B2635"}
    bar_colors = [snr_colors.get(r["snr_tag"], "#4A5568") for r in results]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(14, 5.4), facecolor="white")
    ax.set_facecolor("white")

    b1 = ax.bar(x - w / 2, accs, w, color=bar_colors, alpha=0.92, edgecolor="#222222", linewidth=0.45)
    b2 = ax.bar(
        x + w / 2, aucs, w, color=bar_colors, alpha=0.42, edgecolor="#222222", linewidth=0.45, hatch="//"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5, color="#222222")
    ax.set_ylabel("Score (%)", fontsize=10.5, color="#222222")
    ax.set_title(
        "Zero-Shot Cross-SNR & Cross-Machine Evaluation (AcousticCNN, Strictly Unseen Clips)",
        fontsize=11.5,
        fontweight="bold",
        color="#222222",
        pad=10,
    )
    ax.set_ylim(0, 114)
    ax.axhline(
        99.43,
        color="#1B365D",
        linewidth=1.1,
        linestyle="--",
        alpha=0.65,
    )
    ax.text(
        len(labels) - 0.55,
        101.2,
        "In-Domain Held-Out Baseline (99.43%)",
        ha="right",
        fontsize=8,
        color="#1B365D",
        style="italic",
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.25, linestyle=":")

    legend_elements = [
        Patch(facecolor=snr_colors["6 dB"], edgecolor="#222222", linewidth=0.5, label="SNR = 6 dB (Solid = Acc)"),
        Patch(facecolor=snr_colors["0 dB"], edgecolor="#222222", linewidth=0.5, label="SNR = 0 dB"),
        Patch(facecolor=snr_colors["-6 dB"], edgecolor="#222222", linewidth=0.5, label="SNR = -6 dB"),
        Patch(facecolor="#888888", alpha=0.42, hatch="//", edgecolor="#222222", linewidth=0.5, label="Hatched = AUC-ROC (x100)"),
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper right",
        ncol=2,
        fontsize=8.2,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
    )

    for bar, acc_val in zip(b1, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{acc_val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#222222",
        )

    plt.tight_layout()
    out = OUT_DIR / "cross_snr_bar_chart.png"
    plt.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"\n  [Saved] {out}")


def plot_confusion_matrices(results):
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    n = len(results)
    nc = 4
    nr = (n + nc - 1) // nc
    fig, axes = plt.subplots(nr, nc, figsize=(nc * 3.1, nr * 2.8), facecolor="white")
    axes_flat = axes.flatten() if nr * nc > 1 else [axes]
    for i, r in enumerate(results):
        ax = axes_flat[i]
        cm = np.array(r["cm"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            ax=ax,
            cmap="Blues",
            xticklabels=["Normal", "Anomaly"],
            yticklabels=["Normal", "Anomaly"],
            linewidths=0.6,
            linecolor="#DDDDDD",
            cbar=False,
            annot_kws={"size": 9, "weight": "bold"},
        )
        ax.set_title(
            f"{r['label'].replace(' -- ', ' ')} ({r['acc']*100:.1f}%)",
            fontsize=9,
            fontweight="bold",
            color="#222222",
            pad=5,
        )
        ax.tick_params(colors="#222222", labelsize=8)
        ax.set_xlabel("Predicted", color="#444444", fontsize=8)
        ax.set_ylabel("Actual", color="#444444", fontsize=8)
    for j in range(len(results), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(
        "Confusion Matrices Across All 12 MIMII Conditions (Zero-Shot, Strictly Unseen Clips)",
        fontsize=11.5,
        fontweight="bold",
        color="#222222",
        y=1.01,
    )
    plt.tight_layout()
    out = OUT_DIR / "confusion_matrices_all.png"
    plt.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [Saved] {out}")


def print_summary_table(results):
    print("\n" + "=" * 92)
    print("  ROBOMINDS - ACOUSTICCNN CROSS-SNR & CROSS-MACHINE ZERO-SHOT EVALUATION")
    print("  Trained on: 6 dB Fan+Pump | Evaluated on 400 strictly unseen clips per condition")
    print("=" * 92)
    print(f"  {'Condition':<20} {'Acc %':>7} {'F1':>7} {'AUC':>7} {'FN-Rate':>9} {'ms/clip':>9} {'Clips':>6}")
    print(f"  {'-'*20} {'-'*7} {'-'*7} {'-'*7} {'-'*9} {'-'*9} {'-'*6}")
    for r in results:
        tag = " (source)" if r["snr_tag"] == "6 dB" and r["machine"] in ("Fan", "Pump") else ""
        print(
            f"  {r['label']:<20} {r['acc']*100:>6.2f}% {r['f1']:>7.4f} {r['auc']:>7.4f} "
            f"{r['fn_rate']*100:>8.1f}% {r['latency_ms']:>8.2f}ms {r['n_total']:>6}{tag}"
        )
    print("=" * 92)


def generate_lab_update(results):
    now = datetime.now().strftime("%d %B %Y")
    table_rows = ""
    for r in results:
        note = " (source machine, unseen clips)" if r["snr_tag"] == "6 dB" and r["machine"] in ("Fan", "Pump") else ""
        table_rows += (
            f"| {r['label'].replace(' -- ', ' ')} | **{r['acc']*100:.2f}%** | {r['f1']:.4f} | "
            f"{r['auc']:.4f} | {r['fn_rate']*100:.1f}% | {r['n_total']}{note} |\n"
        )

    md = f"""# Cross-SNR & Cross-Machine Benchmark Log (RoboMinds)
**Date:** {now}  
**Course:** URA521 - AI for Robotics | Thapar Institute of Engineering & Technology  
**Evaluator:** Dr. Subhash Pratap  
**Team:** RoboMinds (Aaditya Sabharwal, Armanpreet Kaur, Kalpna Bisht, Sukhman, Anshuman Sharma)

## Protocol
Zero-shot evaluation of the pre-trained `AcousticCNN` (`results/best_model.pt`, trained solely on 6 dB Fan + Pump) across all 12 MIMII acoustic conditions (4 machines x 3 SNRs). Source 6 dB Fan and Pump clips skip the first 200 normal files per machine ID (`norm_offset=200`) to guarantee zero overlap with supervised training samples.

## Verified Results Table (400 Unseen Clips / Condition)

| Condition | Accuracy | F1-Score | AUC-ROC | Missed Faults (FN-Rate) | Clips |
|:---|---:|---:|---:|---:|:---|
{table_rows}
---
Generated by `cross_snr_eval.py` | RoboMinds Team
"""
    out_path = OUT_DIR / "WEEKLY_LAB_UPDATE.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"  [Saved] {out_path}")


def main():
    print("\n" + "=" * 68)
    print("  RoboMinds - Cross-SNR & Cross-Machine Zero-Shot Evaluation")
    print("  URA521 AI for Robotics | TIET 2026")
    print("=" * 68)
    print(f"  Device : {DEVICE}")
    print(f"  Model  : {MODEL_PATH}")
    print(f"  Output : {OUT_DIR}")

    if not MODEL_PATH.exists():
        print(f"\n[ERROR] Model not found at: {MODEL_PATH}")
        sys.exit(1)

    model = load_pretrained_cnn(MODEL_PATH, DEVICE)
    model_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"  [OK] Loaded {model_size_mb:.2f} MB ({sum(p.numel() for p in model.parameters()):,} params)")

    conditions = discover_conditions(DATASET_DIR)
    results = []
    for cond in conditions:
        r = evaluate_condition(model, cond)
        if r is not None:
            results.append(r)

    if not results:
        print("[ERROR] No results produced. Check dataset paths.")
        sys.exit(1)

    print_summary_table(results)

    json_out = OUT_DIR / "cross_snr_results.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "project": "Cross-Domain Acoustic Fault Detection",
                "course": "URA521 TIET 2026",
                "team": "RoboMinds",
                "evaluation_date": datetime.now().isoformat(),
                "device": str(DEVICE),
                "model_size_mb": model_size_mb,
                "protocol": "400 strictly unseen clips/condition; norm_offset=200 on 6 dB Fan & Pump",
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"  [Saved] {json_out}")

    plot_bar_chart(results)
    plot_confusion_matrices(results)
    generate_lab_update(results)
    print("\n  [DONE] All cross-SNR outputs updated cleanly.\n")


if __name__ == "__main__":
    main()
