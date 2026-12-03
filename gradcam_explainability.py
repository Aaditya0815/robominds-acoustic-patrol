"""
=============================================================================
RoboMinds — Phase 3 Experiment 3: Grad-CAM Spectrogram Explainability
=============================================================================
Generates Grad-CAM saliency overlays on the final convolutional block of
AcousticCNN to visually verify that the network focuses on high-frequency
fault harmonics (2-8 kHz) rather than spurious background artifacts.

Outputs -> results/explainability/gradcam_spectrograms.png
=============================================================================
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from robominds_core import (
    DATASET_DIR,
    MODEL_PATH,
    RESULTS_DIR,
    load_pretrained_cnn,
    load_wav,
    spec_to_tensor,
)

OUT_DIR = RESULTS_DIR / "explainability"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    print("=" * 72)
    print("  ROBOMINDS — Grad-CAM Acoustic Spectrogram Explainability")
    print("=" * 72)

    model = load_pretrained_cnn(MODEL_PATH, DEVICE)
    # Target the last Conv2d layer of Block 3: model.f[2][3]
    target_layers = [model.f[2][3]]

    samples = [
        ("6 dB Fan (Normal)",      DATASET_DIR / "fan" / "id_00" / "normal" / "00000000.wav",   0),
        ("6 dB Fan (Abnormal)",    DATASET_DIR / "fan" / "id_00" / "abnormal" / "00000000.wav", 1),
        ("6 dB Pump (Normal)",     DATASET_DIR / "pump" / "id_00" / "normal" / "00000000.wav",  0),
        ("6 dB Pump (Abnormal)",   DATASET_DIR / "pump" / "id_00" / "abnormal" / "00000000.wav",1),
        ("0 dB Fan (Abnormal)",    DATASET_DIR / "0-db fan" / "fan" / "id_00" / "abnormal" / "00000000.wav", 1),
        ("-6 dB Fan (Abnormal)",   DATASET_DIR / "-6 _db fan" / "fan" / "id_00" / "abnormal" / "00000000.wav", 1),
    ]
    samples = [s for s in samples if s[1].exists()]

    fig, axes = plt.subplots(len(samples), 3, figsize=(13, 3.1 * len(samples)))
    if len(samples) == 1:
        axes = np.expand_dims(axes, 0)

    with GradCAM(model=model, target_layers=target_layers) as cam:
        for row, (title, fpath, target_cls) in enumerate(samples):
            t = spec_to_tensor(load_wav(str(fpath))).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                probs = torch.softmax(model(t), dim=1)[0]
                p_anom = probs[1].item()

            grayscale_cam = cam(input_tensor=t, targets=[ClassifierOutputTarget(target_cls)])[0]
            spec_2d = t.squeeze().cpu().numpy()
            rgb_base = np.stack([spec_2d] * 3, axis=-1)
            overlay = show_cam_on_image(rgb_base, grayscale_cam, use_rgb=True)

            axes[row, 0].imshow(spec_2d, origin="lower", aspect="auto", cmap="magma")
            axes[row, 0].set_title(f"{title}\nLog-Mel Spectrogram", fontsize=9.5, fontweight="bold")
            axes[row, 0].set_ylabel("Mel Band (0-8 kHz)")

            axes[row, 1].imshow(grayscale_cam, origin="lower", aspect="auto", cmap="jet")
            axes[row, 1].set_title(f"Grad-CAM Focus (Class={target_cls})", fontsize=9.5)

            axes[row, 2].imshow(overlay, origin="lower", aspect="auto")
            axes[row, 2].set_title(f"Overlay | P(Anomaly)={p_anom*100:.1f}%", fontsize=9.5)

            for c in range(3):
                axes[row, c].set_xticks([])
                if c > 0:
                    axes[row, c].set_yticks([])

    plt.suptitle("AcousticCNN Grad-CAM Saliency Maps (Conv Block 3)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_png = OUT_DIR / "gradcam_spectrograms.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Saved] {out_png}")


if __name__ == "__main__":
    main()
