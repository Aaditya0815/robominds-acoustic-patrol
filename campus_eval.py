"""
=============================================================================
RoboMinds — Phase 3 Experiment 4: TIET Campus Audio Ingestion, Bandpass
Normalization, Zero-Shot & AdaBN Cross-Domain Evaluation
=============================================================================
Usage:
  1) Record directly from Ubuntu mic (press Enter per 10s clip):
       .venv/bin/python campus_eval.py --record --machine "BlockA_AHU"
  2) Or drop phone recordings (.wav / .m4a / .mp3 / .ogg) into:
       dataset/campus/normal/*.wav   (or .m4a)
       dataset/campus/abnormal/*.wav (optional)
     and run:
       .venv/bin/python campus_eval.py
=============================================================================
"""

import argparse
import copy
import json
import subprocess
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from robominds_core import (
    CFG,
    DATASET_DIR,
    MODEL_PATH,
    RESULTS_DIR,
    get_robotic_action,
    load_pretrained_cnn,
    load_wav,
    spec_to_tensor,
)

CAMPUS_DIR = DATASET_DIR / "campus"
OUT_DIR = RESULTS_DIR / "campus"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def bandpass_filter(y: np.ndarray, sr: int = 16000, low: float = 200.0, high: float = 7500.0) -> np.ndarray:
    """4th-order Butterworth bandpass (200 Hz - 7.5 kHz) to mitigate mic roll-off & 50 Hz mains hum."""
    sos = signal.butter(4, [low, high], btype="bandpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, y).astype(np.float32)


def convert_to_wav_if_needed(src: Path, dst_dir: Path) -> Path:
    """Convert .m4a/.mp3/.ogg smartphone recordings to 16 kHz mono PCM WAV via ffmpeg."""
    if src.suffix.lower() == ".wav":
        return src
    dst = dst_dir / f"{src.stem}_16k.wav"
    if not dst.exists():
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src), "-ar", "16000", "-ac", "1", str(dst)],
            check=True,
            capture_output=True,
        )
    return dst


def record_campus_clips(machine: str, split: str = "normal", count: int = 5, dur: int = 10):
    target_dir = CAMPUS_DIR / split
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n  Recording {count} x {dur}s clips @ 16 kHz mono into: {target_dir}")
    for i in range(1, count + 1):
        input(f"  Press [Enter] when positioned 1m from '{machine}' to record clip {i}/{count}...")
        out_wav = target_dir / f"{machine}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{i:02d}.wav"
        subprocess.run(
            ["arecord", "-f", "S16_LE", "-r", "16000", "-c", "1", "-d", str(dur), str(out_wav)],
            check=True,
        )
        print(f"    [Saved] {out_wav.name}")


def evaluate_campus(apply_bandpass: bool = True):
    if not CAMPUS_DIR.exists():
        CAMPUS_DIR.mkdir(parents=True, exist_ok=True)
        (CAMPUS_DIR / "normal").mkdir(exist_ok=True)
        (CAMPUS_DIR / "abnormal").mkdir(exist_ok=True)
        print(f"[INFO] Created {CAMPUS_DIR}/{{normal,abnormal}}. Add recordings or run with --record.")
        return

    clips = []
    for split, lbl in [("normal", 0), ("abnormal", 1)]:
        sdir = CAMPUS_DIR / split
        if not sdir.exists():
            continue
        for f in sorted(sdir.iterdir()):
            if f.suffix.lower() in (".wav", ".m4a", ".mp3", ".ogg", ".flac"):
                wav = convert_to_wav_if_needed(f, sdir)
                clips.append((wav, lbl, split))

    if not clips:
        print(f"[INFO] No audio files found in {CAMPUS_DIR}/normal or abnormal yet.")
        return

    tensors, labels, names = [], [], []
    for wav, lbl, _ in clips:
        y = load_wav(str(wav))
        if apply_bandpass:
            y = bandpass_filter(y, CFG["sr"])
        tensors.append(spec_to_tensor(y))
        labels.append(lbl)
        names.append(wav.name)

    X = torch.stack(tensors)
    y_true = np.array(labels)
    model = load_pretrained_cnn(MODEL_PATH, DEVICE)

    with torch.no_grad():
        probs_zs = torch.softmax(model(X.to(DEVICE)), dim=1)[:, 1].cpu().numpy()

    # AdaBN adaptation on campus normal clips (if at least 4 exist)
    norm_idx = [i for i, l in enumerate(labels) if l == 0]
    probs_adabn = None
    if len(norm_idx) >= 4:
        adapted = copy.deepcopy(model).to(DEVICE)
        for p in adapted.parameters():
            p.requires_grad = False
        for m in adapted.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.reset_running_stats()
                m.momentum = None
        adapted.train()
        dl = DataLoader(TensorDataset(X[norm_idx]), batch_size=min(16, len(norm_idx)), shuffle=False)
        with torch.no_grad():
            for (bx,) in dl:
                _ = adapted(bx.to(DEVICE))
        adapted.eval()
        with torch.no_grad():
            probs_adabn = torch.softmax(adapted(X.to(DEVICE)), dim=1)[:, 1].cpu().numpy()

    print("\n" + "=" * 78)
    print("  TIET CAMPUS FIELD EVALUATION RESULTS")
    print("=" * 78)
    rows = []
    for i, name in enumerate(names):
        p_zs = float(probs_zs[i])
        act_zs, _ = get_robotic_action(p_zs)
        p_ab = float(probs_adabn[i]) if probs_adabn is not None else None
        act_ab = get_robotic_action(p_ab)[0] if p_ab is not None else "N/A"
        ab_str = f"{p_ab*100:5.1f}% ({act_ab})" if p_ab is not None else "N/A (need >=4 normal clips)"
        print(f"  {name:<32} | True={'ABN' if y_true[i] else 'NRM'} | ZS={p_zs*100:5.1f}% ({act_zs}) | AdaBN={ab_str}")
        rows.append({"file": name, "true": int(y_true[i]), "p_zeroshot": p_zs, "p_adabn": p_ab})

    with open(OUT_DIR / "campus_eval_results.json", "w") as f:
        json.dump({"timestamp": datetime.now().isoformat(), "bandpass": apply_bandpass, "clips": rows}, f, indent=2)
    print(f"\n  [Saved] {OUT_DIR / 'campus_eval_results.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true", help="Record clips from microphone")
    parser.add_argument("--machine", default="BlockA_AHU", help="Machine label for recording filenames")
    parser.add_argument("--split", default="normal", choices=["normal", "abnormal"])
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--no-bandpass", action="store_true")
    args = parser.parse_args()

    if args.record:
        record_campus_clips(args.machine, args.split, args.count)
    evaluate_campus(apply_bandpass=not args.no_bandpass)
