"""
=============================================================================
RoboMinds Core Utilities — URA521 AI for Robotics | TIET 2026
=============================================================================
Shared model definition, audio preprocessing, dataset indexing, and robotic
dispatch policy used across Phase 3 experiments (AdaBN, Unsupervised CAE,
Grad-CAM) and ROS 2 inference nodes.
=============================================================================
"""

from pathlib import Path
import numpy as np
from PIL import Image
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset

# Canonical configuration matching ura521_mimii_project.py
CFG = {
    "sr": 16000,
    "dur": 10.0,
    "n_fft": 1024,
    "hop": 512,
    "n_mels": 128,
    "H": 128,
    "W": 128,
    "mids": ["id_00", "id_02", "id_04", "id_06"],
}

BASE_DIR = Path(__file__).parent.resolve()
DATASET_DIR = BASE_DIR / "dataset"
RESULTS_DIR = BASE_DIR / "results"
MODEL_PATH = RESULTS_DIR / "best_model.pt"


class AcousticCNN(nn.Module):
    """3-block 2D CNN matching the exact state_dict keys of results/best_model.pt."""

    def __init__(self, n_classes: int = 2, drop: float = 0.5):
        super().__init__()

        def blk(in_ch: int, out_ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(True),
                nn.MaxPool2d(2, 2),
                nn.Dropout2d(drop * 0.4),
            )

        self.f = nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 128))
        self.c = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(True),
            nn.Dropout(drop),
            nn.Linear(256, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c(self.f(x))


def load_pretrained_cnn(model_path: Path = MODEL_PATH, device: torch.device = torch.device("cpu")) -> AcousticCNN:
    """Load trained AcousticCNN weights cleanly onto target device."""
    model = AcousticCNN(drop=0.5).to(device)
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    return model


def load_wav(filepath: str, sr: int = CFG["sr"], dur: float = CFG["dur"]) -> np.ndarray:
    """Load mono WAV at 16 kHz, padded/truncated to exact 10 s length."""
    y, _ = librosa.load(filepath, sr=sr, duration=dur, mono=True)
    target_len = int(sr * dur)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    return y[:target_len]


def log_mel(y: np.ndarray, sr: int = CFG["sr"]) -> np.ndarray:
    """Compute 128-band Log-Mel spectrogram in dB."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=CFG["n_mels"], n_fft=CFG["n_fft"], hop_length=CFG["hop"]
    )
    return librosa.power_to_db(mel, ref=np.max)


def spec_to_tensor(y: np.ndarray) -> torch.Tensor:
    """
    Convert waveform to normalized (1, 128, 128) float32 tensor.
    Matches ura521_mimii_project.py MIIIDS exact float32 normalization
    (avoiding uint8 quantization loss).
    """
    lm = log_mel(y)
    rs = np.array(
        Image.fromarray(lm).resize((CFG["W"], CFG["H"]), Image.BILINEAR),
        dtype=np.float32,
    )
    nm = (rs - rs.min()) / (rs.max() - rs.min() + 1e-8)
    return torch.from_numpy(nm).unsqueeze(0)


class SpectrogramDataset(Dataset):
    """Dataset returning (1, 128, 128) float32 Log-Mel tensors and integer labels."""

    def __init__(self, paths: list[str], labels: np.ndarray, denoise: bool = False):
        self.paths = paths
        self.labels = labels
        self.denoise = denoise
        if denoise:
            import noisereduce as nr
            self._nr = nr
        else:
            self._nr = None

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        y = load_wav(self.paths[idx])
        if self._nr is not None:
            y = self._nr.reduce_noise(y=y, sr=CFG["sr"], prop_decrease=0.80, stationary=True)
        x = spec_to_tensor(y)
        return x, int(self.labels[idx])


def discover_conditions(dataset_base: Path = DATASET_DIR) -> list[dict]:
    """
    Auto-discover all available MIMII machine/SNR folders inside dataset/.
    Handles both currently extracted folders and newly extracted Slider/Valve sets.
    """
    candidates = [
        {"label": "6 dB -- Fan",    "snr": "6 dB",  "machine": "Fan",    "paths": [dataset_base / "fan"]},
        {"label": "6 dB -- Pump",   "snr": "6 dB",  "machine": "Pump",   "paths": [dataset_base / "pump"]},
        {"label": "0 dB -- Fan",    "snr": "0 dB",  "machine": "Fan",    "paths": [dataset_base / "0-db fan" / "fan", dataset_base / "0_dB_fan" / "fan"]},
        {"label": "0 dB -- Pump",   "snr": "0 dB",  "machine": "Pump",   "paths": [dataset_base / "0-db-pump" / "pump", dataset_base / "0_dB_pump" / "pump"]},
        {"label": "-6 dB -- Fan",   "snr": "-6 dB", "machine": "Fan",    "paths": [dataset_base / "-6 _db fan" / "fan", dataset_base / "-6_dB_fan" / "fan"]},
        {"label": "-6 dB -- Pump",  "snr": "-6 dB", "machine": "Pump",   "paths": [dataset_base / "-6_db pump" / "pump", dataset_base / "-6_dB_pump" / "pump"]},
        {"label": "6 dB -- Slider", "snr": "6 dB",  "machine": "Slider", "paths": [dataset_base / "6-db-slider" / "slider", dataset_base / "6_dB_slider" / "slider"]},
        {"label": "0 dB -- Slider", "snr": "0 dB",  "machine": "Slider", "paths": [dataset_base / "0-db-slider" / "slider", dataset_base / "0_dB_slider" / "slider", dataset_base / "0_db_slider" / "slider"]},
        {"label": "-6 dB -- Slider","snr": "-6 dB", "machine": "Slider", "paths": [dataset_base / "-6-db-slider" / "slider", dataset_base / "-6_dB_slider" / "slider", dataset_base / "-6_db_slider" / "slider"]},
        {"label": "6 dB -- Valve",  "snr": "6 dB",  "machine": "Valve",  "paths": [dataset_base / "6-db-valve" / "valve", dataset_base / "6_dB_valve" / "valve"]},
        {"label": "0 dB -- Valve",  "snr": "0 dB",  "machine": "Valve",  "paths": [dataset_base / "0-db-valve" / "valve", dataset_base / "0_dB_valve" / "valve", dataset_base / "0_db_valve" / "valve"]},
        {"label": "-6 dB -- Valve", "snr": "-6 dB", "machine": "Valve",  "paths": [dataset_base / "-6-db-valve" / "valve", dataset_base / "-6_dB_valve" / "valve", dataset_base / "-6_db_valve" / "valve"]},
    ]
    found = []
    for c in candidates:
        for p in c["paths"]:
            if p.exists() and any(p.glob("id_*/normal/*.wav")):
                found.append({"label": c["label"], "snr": c["snr"], "machine": c["machine"], "path": p})
                break
    return found


def get_condition_files(
    root: Path,
    max_norm: int | None = 50,
    max_abn: int | None = 50,
    mids: list[str] = CFG["mids"],
    norm_offset: int = 0,
) -> tuple[list[str], np.ndarray]:
    """Collect balanced normal/abnormal WAV paths from a machine root directory."""
    paths, labels = [], []
    for mid in mids:
        for split, lbl in [("normal", 0), ("abnormal", 1)]:
            folder = root / mid / split
            if not folder.exists():
                continue
            files = sorted(folder.glob("*.wav"))
            if split == "normal" and norm_offset > 0:
                files = files[norm_offset:]
            cap = max_norm if split == "normal" else max_abn
            if cap is not None:
                files = files[:cap]
            paths.extend(str(f) for f in files)
            labels.extend([lbl] * len(files))
    return paths, np.array(labels, dtype=np.int64)


def get_robotic_action(anom_conf: float) -> tuple[str, str]:
    """4-tier perception-to-action robotic dispatch policy."""
    if anom_conf < 0.60:
        return "CONTINUE_PATROL", "Nominal condition; proceed to next waypoint"
    if anom_conf < 0.75:
        return "FLAG_FOR_REVIEW", "Suspicious acoustic signature; log GPS for 24h audit"
    if anom_conf < 0.90:
        return "DISPATCH_ROBOT", "Probable fault; halt rover & record 60s diagnostic audio"
    return "IMMEDIATE_ALERT", "Critical anomaly; trigger strobe & dispatch maintenance alert"
