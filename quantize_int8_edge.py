"""
=============================================================================
RoboMinds — Edge Robotics Model Compression & INT8 Quantization Benchmark
=============================================================================
Applies PyTorch Dynamic INT8 Quantization to AcousticCNN's linear classifier
head (which holds 96.7% of all 8.67M weights), benchmarks FP32 vs INT8 on CPU
across the 707-clip held-out test set, and saves results/best_model_int8.pt
plus results/edge_quantization.json.
=============================================================================
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from robominds_core import (
    DATASET_DIR,
    MODEL_PATH,
    RESULTS_DIR,
    SpectrogramDataset,
    get_condition_files,
    load_pretrained_cnn,
)


def get_heldout_test_loader():
    all_paths, all_labels = [], []
    for m in ["fan", "pump"]:
        p, l = get_condition_files(DATASET_DIR / m, max_norm=200, max_abn=None)
        all_paths.extend(p)
        all_labels.extend(l.tolist())
    all_labels = np.array(all_labels, dtype=np.int64)
    _, p_te, _, y_te = train_test_split(
        all_paths, all_labels, test_size=0.20, random_state=42, stratify=all_labels
    )
    ds = SpectrogramDataset(p_te, y_te)
    xs = torch.stack([ds[i][0] for i in range(len(ds))])
    return DataLoader(TensorDataset(xs, torch.tensor(y_te)), batch_size=32, shuffle=False), xs, y_te


@torch.no_grad()
def eval_cpu(model: nn.Module, xs: torch.Tensor, y_te: np.ndarray, n_warmup: int = 10):
    model.eval()
    # Warmup single-clip CPU latency
    sample = xs[:1]
    for _ in range(n_warmup):
        _ = model(sample)
    t0 = time.perf_counter()
    for i in range(100):
        _ = model(xs[i % len(xs) : (i % len(xs)) + 1])
    single_ms = (time.perf_counter() - t0) / 100.0 * 1000.0

    probs = []
    for (bx,) in DataLoader(TensorDataset(xs), batch_size=32, shuffle=False):
        probs.extend(torch.softmax(model(bx), dim=1)[:, 1].numpy().tolist())
    p = np.array(probs)
    pred = (p >= 0.5).astype(int)
    return {
        "acc": float(accuracy_score(y_te, pred)),
        "f1": float(f1_score(y_te, pred, average="weighted")),
        "auc": float(roc_auc_score(y_te, p)),
        "cpu_ms_per_clip": float(single_ms),
    }


def main():
    print("=" * 72)
    print("  ROBOMINDS — Edge INT8 Quantization & Size/Latency Benchmark (CPU)")
    print("=" * 72)

    cpu = torch.device("cpu")
    fp32_model = load_pretrained_cnn(MODEL_PATH, cpu)
    _, xs, y_te = get_heldout_test_loader()

    int8_model = torch.ao.quantization.quantize_dynamic(
        fp32_model, {nn.Linear}, dtype=torch.qint8
    )
    int8_path = RESULTS_DIR / "best_model_int8.pt"
    torch.save(int8_model.state_dict(), int8_path)

    fp32_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)

    r_fp32 = eval_cpu(fp32_model, xs, y_te)
    r_int8 = eval_cpu(int8_model, xs, y_te)

    print(f"  FP32 Model : {fp32_mb:5.2f} MB | Acc={r_fp32['acc']*100:.2f}% | AUC={r_fp32['auc']:.4f} | CPU={r_fp32['cpu_ms_per_clip']:.2f} ms")
    print(f"  INT8 Model : {int8_mb:5.2f} MB | Acc={r_int8['acc']*100:.2f}% | AUC={r_int8['auc']:.4f} | CPU={r_int8['cpu_ms_per_clip']:.2f} ms")
    print(f"  Size Reduction: {(1 - int8_mb/fp32_mb)*100:.1f}% smaller!")

    out_json = RESULTS_DIR / "edge_quantization.json"
    out_json.write_text(json.dumps({
        "fp32": {"size_mb": round(fp32_mb, 2), **r_fp32},
        "int8": {"size_mb": round(int8_mb, 2), **r_int8},
        "size_reduction_pct": round((1 - int8_mb / fp32_mb) * 100, 1),
    }, indent=2))
    print(f"  [Saved] {int8_path}\n  [Saved] {out_json}")


if __name__ == "__main__":
    main()
