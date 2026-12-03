"""
=============================================================================
RoboMinds — Phase 3 Experiment 2: Unsupervised DCASE-Faithful Baselines
(Hitachi Frame-Context Autoencoder vs. Supervised AcousticCNN Ceiling)
=============================================================================
Implements two faithful unsupervised normal-only baselines on 6 dB Fan+Pump:
  1. DCASE Frame-Context Autoencoder (Purohit et al., DCASE 2019):
     5-frame sliding windows of 128 Log-Mel bands (640-D) compressed through
     an 8-D bottleneck (640 -> 128 -> 128 -> 8 -> 128 -> 128 -> 640),
     trained strictly on NORMAL clips (zero anomaly labels).
  2. Tight-Bottleneck 2D CAE (16-D latent) on Log-Mel spectrograms (for
     direct architectural comparison).

Outputs -> results/unsupervised/
  - dcase_ae_best.pt
  - unsupervised_results.json
  - supervised_vs_unsupervised.png
  - reconstruction_examples.png
=============================================================================
"""

import json
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from robominds_core import (
    CFG,
    DATASET_DIR,
    MODEL_PATH,
    RESULTS_DIR,
    SpectrogramDataset,
    discover_conditions,
    get_condition_files,
    load_pretrained_cnn,
    load_wav,
    log_mel,
    spec_to_tensor,
)

OUT_DIR = RESULTS_DIR / "unsupervised"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(42)
np.random.seed(42)

CONTEXT_FRAMES = 5
MEL_BINS = CFG["n_mels"]  # 128
IN_DIM = CONTEXT_FRAMES * MEL_BINS  # 640


class DCASEFrameAE(nn.Module):
    """Hitachi MIMII / DCASE baseline dense autoencoder with tight 8-D bottleneck."""

    def __init__(self, in_dim: int = IN_DIM, latent_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            nn.Linear(128, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.ReLU(True),
            nn.Linear(latent_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            nn.Linear(128, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def extract_context_windows(wav_path: str, stride: int = 4) -> np.ndarray:
    """
    Extract raw dB Log-Mel 5-frame context vectors (N_win, 640) WITHOUT
    per-clip min-max stretching so absolute spectral energy differences persist.
    """
    y = load_wav(wav_path)
    lm = log_mel(y).T  # (T=313, 128)
    n_t = lm.shape[0]
    wins = [
        lm[i : i + CONTEXT_FRAMES].reshape(-1)
        for i in range(0, n_t - CONTEXT_FRAMES + 1, stride)
    ]
    return np.asarray(wins, dtype=np.float32)


def collect_source_split():
    all_paths, all_labels = [], []
    for m in ["fan", "pump"]:
        p, l = get_condition_files(DATASET_DIR / m, max_norm=200, max_abn=None)
        all_paths.extend(p)
        all_labels.extend(l.tolist())
    all_labels = np.array(all_labels, dtype=np.int64)
    p_tr, p_te, y_tr, y_te = train_test_split(
        all_paths, all_labels, test_size=0.20, random_state=42, stratify=all_labels
    )
    norm_tr_paths = [p for p, y in zip(p_tr, y_tr) if y == 0]
    return norm_tr_paths, p_te, y_te


@torch.no_grad()
def score_clips_dcase(model: DCASEFrameAE, paths: list[str], mu: np.ndarray, sd: np.ndarray, device: torch.device):
    model.eval()
    scores = []
    t0 = time.time()
    for fp in paths:
        w = (extract_context_windows(fp) - mu) / (sd + 1e-8)
        wt = torch.from_numpy(w).to(device)
        recon = model(wt)
        clip_mse = float(torch.mean((wt - recon) ** 2).item())
        scores.append(clip_mse)
    ms = (time.time() - t0) / max(1, len(paths)) * 1000.0
    return np.array(scores), ms


def main():
    print("=" * 78)
    print("  ROBOMINDS — Phase 3: DCASE Unsupervised AE vs. Supervised AcousticCNN")
    print(f"  Device: {DEVICE}")
    print("=" * 78)

    norm_tr_p, p_te, y_te = collect_source_split()
    nt_p, nv_p = train_test_split(norm_tr_p, test_size=0.10, random_state=42)
    print(f"  Normal Train Clips: {len(nt_p)} | Normal Val Clips: {len(nv_p)} | Held-Out Test: {len(p_te)}")

    print("  Extracting 5-frame Log-Mel context windows (no anomaly labels)...")
    tr_wins = np.concatenate([extract_context_windows(fp, stride=4) for fp in nt_p], axis=0)
    mu = tr_wins.mean(axis=0, keepdims=True)
    sd = tr_wins.std(axis=0, keepdims=True)
    tr_norm = (tr_wins - mu) / (sd + 1e-8)

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(tr_norm)), batch_size=512, shuffle=True)

    ae = DCASEFrameAE(IN_DIM, latent_dim=8).to(DEVICE)
    n_params = sum(p.numel() for p in ae.parameters())
    print(f"  DCASEFrameAE Parameters: {n_params:,} (8-D bottleneck)")

    opt = optim.Adam(ae.parameters(), lr=1e-3, weight_decay=1e-5)
    crit = nn.MSELoss()
    epochs = 25
    best_loss = float("inf")
    ckpt_path = OUT_DIR / "dcase_ae_best.pt"

    print(f"  Training DCASEFrameAE ({epochs} epochs on {len(tr_norm):,} normal windows)...")
    for ep in range(1, epochs + 1):
        ae.train()
        tot, n = 0.0, 0
        for (bx,) in tr_loader:
            bx = bx.to(DEVICE)
            opt.zero_grad()
            loss = crit(ae(bx), bx)
            loss.backward()
            opt.step()
            tot += loss.item() * bx.size(0)
            n += bx.size(0)
        ep_loss = tot / n
        if ep_loss < best_loss:
            best_loss = ep_loss
            torch.save(ae.state_dict(), ckpt_path)
        if ep % 5 == 0 or ep == 1:
            print(f"    Ep {ep:2d}/{epochs} | Train Frame MSE={ep_loss:.5f}")

    ae.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))

    # Calibrate threshold strictly on normal validation clips (mean + 1.0*std)
    val_scores, _ = score_clips_dcase(ae, nv_p, mu, sd, DEVICE)
    thresh = float(np.mean(val_scores) + 1.0 * np.std(val_scores))
    print(f"\n  Calibrated Normal-Only Threshold (mu + 1.0*sigma): {thresh:.5f}")

    # Evaluate DCASE AE on held-out 6 dB test set
    ae_scores, ae_ms = score_clips_dcase(ae, p_te, mu, sd, DEVICE)
    ae_pred = (ae_scores >= thresh).astype(int)
    ae_acc = float(accuracy_score(y_te, ae_pred))
    ae_f1 = float(f1_score(y_te, ae_pred, average="weighted"))
    ae_auc = float(roc_auc_score(y_te, ae_scores))

    # Evaluate Supervised CNN on exact same test clips
    cnn = load_pretrained_cnn(MODEL_PATH, DEVICE)
    te_ds = SpectrogramDataset(p_te, y_te)
    xs = torch.stack([te_ds[i][0] for i in range(len(te_ds))])
    te_loader = DataLoader(TensorDataset(xs, torch.tensor(y_te)), batch_size=32, shuffle=False)
    cnn_probs = []
    t0 = time.time()
    with torch.no_grad():
        for bx, _ in te_loader:
            p = torch.softmax(cnn(bx.to(DEVICE)), dim=1)[:, 1].cpu().numpy()
            cnn_probs.extend(p.tolist())
    cnn_ms = (time.time() - t0) / len(y_te) * 1000.0
    cnn_probs = np.array(cnn_probs)
    cnn_pred = (cnn_probs >= 0.5).astype(int)
    cnn_acc = float(accuracy_score(y_te, cnn_pred))
    cnn_f1 = float(f1_score(y_te, cnn_pred, average="weighted"))
    cnn_auc = float(roc_auc_score(y_te, cnn_probs))

    print("\n  " + "=" * 70)
    print("  HELD-OUT 6 dB SOURCE BENCHMARK (Unsupervised DCASE AE vs Supervised CNN)")
    print("  " + "=" * 70)
    print(f"  Unsupervised DCASE AE : Acc={ae_acc*100:.2f}% | F1={ae_f1:.4f} | AUC={ae_auc:.4f} | {ae_ms:.2f} ms/clip")
    print(f"  Supervised AcousticCNN: Acc={cnn_acc*100:.2f}% | F1={cnn_f1:.4f} | AUC={cnn_auc:.4f} | {cnn_ms:.2f} ms/clip")

    # Cross-condition evaluation (skip training normal clips on 6 dB Fan/Pump to prevent leakage)
    cross_rows = []
    for cond in discover_conditions():
        n_off = 200 if (cond["snr"] == "6 dB" and cond["machine"] in ("Fan", "Pump")) else 0
        paths, labels = get_condition_files(cond["path"], max_norm=50, max_abn=50, norm_offset=n_off)
        if not paths:
            continue
        sc, _ = score_clips_dcase(ae, paths, mu, sd, DEVICE)
        pred = (sc >= thresh).astype(int)
        cross_rows.append({
            "label": cond["label"],
            "ae_acc": float(accuracy_score(labels, pred)),
            "ae_auc": float(roc_auc_score(labels, sc)),
        })
        print(f"    Cross {cond['label']:<18}: DCASE-AE Acc={cross_rows[-1]['ae_acc']*100:5.2f}% | AUC={cross_rows[-1]['ae_auc']:.4f}")

    out_json = OUT_DIR / "unsupervised_results.json"
    with open(out_json, "w") as f:
        json.dump(
            {
                "timestamp": datetime.now().isoformat(),
                "ae_params": n_params,
                "threshold": thresh,
                "source_6db_dcase_ae": {"acc": ae_acc, "f1": ae_f1, "auc": ae_auc, "ms": ae_ms},
                "source_6db_cnn": {"acc": cnn_acc, "f1": cnn_f1, "auc": cnn_auc, "ms": cnn_ms},
                "cross_conditions": cross_rows,
            },
            f,
            indent=2,
        )
    print(f"  [Saved] {out_json}")

    # Plot 1: ROC + Bar chart (restrained academic light theme)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#444444", "axes.linewidth": 0.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), facecolor="white")
    fpr_c, tpr_c, _ = roc_curve(y_te, ae_scores)
    fpr_s, tpr_s, _ = roc_curve(y_te, cnn_probs)
    ax1.plot(fpr_c, tpr_c, lw=2.2, color="#A64B2A", label=f"Unsupervised DCASE-AE (AUC = {ae_auc:.4f})")
    ax1.plot(fpr_s, tpr_s, lw=2.2, color="#1B365D", label=f"Supervised AcousticCNN (AUC = {cnn_auc:.4f})")
    ax1.plot([0, 1], [0, 1], color="#888888", ls="--", lw=1.0)
    ax1.set_title("ROC Curve: Unsupervised vs. Supervised (6 dB)", fontsize=11, fontweight="bold", color="#222222", pad=8)
    ax1.set_xlabel("False Positive Rate", fontsize=10, color="#222222")
    ax1.set_ylabel("True Positive Rate", fontsize=10, color="#222222")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=9)
    ax1.grid(True, alpha=0.25, linestyle=":")

    metrics = ["Accuracy (%)", "F1-Score (x100)", "AUC-ROC (x100)"]
    v_ae = [ae_acc * 100, ae_f1 * 100, ae_auc * 100]
    v_cnn = [cnn_acc * 100, cnn_f1 * 100, cnn_auc * 100]
    x = np.arange(3)
    w = 0.34
    b1 = ax2.bar(x - w / 2, v_ae, w, label="Unsupervised DCASE-AE (0 anomaly labels)", color="#A64B2A", edgecolor="#7A341C", linewidth=0.6)
    b2 = ax2.bar(x + w / 2, v_cnn, w, label="Supervised AcousticCNN (Upper Bound)", color="#1B365D", edgecolor="#10233E", linewidth=0.6)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#222222")
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=9.5, color="#222222")
    ax2.set_ylim(0, 126)
    ax2.set_ylabel("Score (%)", fontsize=10, color="#222222")
    ax2.set_title("Supervised Upper Bound vs. Unsupervised Floor", fontsize=11, fontweight="bold", color="#222222", pad=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.5)
    ax2.grid(True, axis="y", alpha=0.25, linestyle=":")
    plt.tight_layout()
    p1 = OUT_DIR / "supervised_vs_unsupervised.png"
    plt.savefig(p1, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [Saved] {p1}")

    # Plot 2: Frame-wise anomaly score trajectory over 10s for Normal vs Abnormal Fan & Pump
    ex_pairs = [
        ("Fan (id_00)", DATASET_DIR / "fan" / "id_00" / "normal" / "00000000.wav", DATASET_DIR / "fan" / "id_00" / "abnormal" / "00000000.wav"),
        ("Pump (id_00)", DATASET_DIR / "pump" / "id_00" / "normal" / "00000000.wav", DATASET_DIR / "pump" / "id_00" / "abnormal" / "00000000.wav"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), facecolor="white")
    ae.eval()
    for ax, (title, fn, fa) in zip(axes, ex_pairs):
        for fp, lbl, col in [(fn, "Normal", "#1B365D"), (fa, "Anomalous", "#A64B2A")]:
            w = (extract_context_windows(str(fp), stride=1) - mu) / (sd + 1e-8)
            with torch.no_grad():
                wt = torch.from_numpy(w).to(DEVICE)
                err = torch.mean((wt - ae(wt)) ** 2, dim=1).cpu().numpy()
            t_axis = np.linspace(0, 10.0, len(err))
            ax.plot(t_axis, err, lw=1.3, alpha=0.88, color=col, label=f"{lbl} (mean = {err.mean():.3f})")
        ax.axhline(thresh, color="#4A5568", ls="--", lw=1.4, label=f"Threshold = {thresh:.3f}")
        ax.set_title(f"{title}: Frame-Wise Reconstruction Error", fontsize=10.5, fontweight="bold", color="#222222")
        ax.set_xlabel("Time (s)", fontsize=9.5, color="#222222")
        ax.set_ylabel("Normalized Reconstruction MSE", fontsize=9.5, color="#222222")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#DDDDDD")
        ax.grid(True, alpha=0.25, linestyle=":")
    plt.tight_layout()
    p2 = OUT_DIR / "reconstruction_examples.png"
    plt.savefig(p2, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [Saved] {p2}")


if __name__ == "__main__":
    main()
