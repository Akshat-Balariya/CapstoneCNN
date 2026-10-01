"""Re-evaluate the saved CNN checkpoint and dump its test predictions.

Evaluation only, no training. Exists so the CNN and the ViT can be compared with
a paired test (McNemar) rather than by eyeballing two accuracy numbers -- both
models are scored on the identical 677-image test split, so their per-image
predictions line up index for index.

    python eval_cnn.py --ckpt models/best_leaf.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

import prepare_data as pdata

SEED = 42
VAL_SPLIT, TEST_SPLIT = 0.15, 0.15


class ConvBlock(nn.Module):
    """Conv-BN-ReLU x2, then downsample by 2. Must match the notebook exactly."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.block(x)


class PlantDiseaseCNN(nn.Module):
    def __init__(self, num_classes, width=32, dropout=0.4, in_channels=3):
        super().__init__()
        c1, c2, c3, c4, c5 = width, width*2, width*4, width*8, width*16
        self.features = nn.Sequential(
            ConvBlock(in_channels, c1), ConvBlock(c1, c2), ConvBlock(c2, c3),
            ConvBlock(c3, c4), ConvBlock(c4, c5),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(c5, 256), nn.ReLU(inplace=True), nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/best_leaf.pt")
    ap.add_argument("--data", default="data/leafdata_320")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(a.ckpt, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]

    samples, disc_classes, _ = pdata.load_sources(a.data)
    assert list(disc_classes) == list(class_names), "class list drifted from the checkpoint"
    _, _, te_i = pdata.stratified_indices(
        [y for _, y in samples], VAL_SPLIT, TEST_SPLIT, seed=SEED)

    tf = transforms.Compose([
        transforms.Resize((ckpt["img_size"], ckpt["img_size"]))
        if ckpt.get("crop_mode", "fit") == "fit" else transforms.CenterCrop(ckpt["img_size"]),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["norm_mean"], ckpt["norm_std"]),
    ])
    ds = Subset(pdata.FlatImageDataset(samples, class_names, transform=tf), te_i)
    loader = DataLoader(ds, batch_size=a.batch, num_workers=a.workers,
                        pin_memory=(device.type == "cuda"))

    model = PlantDiseaseCNN(ckpt["num_classes"], width=ckpt["width"],
                            dropout=ckpt["dropout"])
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device).eval().to(memory_format=torch.channels_last)

    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device).to(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(device.type == "cuda")):
                out = model(x)
            preds.append(out.argmax(1).cpu()); labels.append(y)

    y_pred = torch.cat(preds).numpy(); y_true = torch.cat(labels).numpy()
    healthy_of = np.array([pdata.is_healthy(c) for c in class_names])
    species_of = np.array([pdata.split_label(c)[0] for c in class_names])
    th, ph = healthy_of[y_true], healthy_of[y_pred]

    print(f"checkpoint {a.ckpt}  (epoch {ckpt['epoch']}, val {ckpt['val_acc']*100:.2f}%)")
    print(f"test images {len(y_true):,}")
    print(f"  class accuracy    {(y_pred==y_true).mean()*100:6.2f}%")
    print(f"  species accuracy  {(species_of[y_pred]==species_of[y_true]).mean()*100:6.2f}%")
    print(f"  healthy/diseased  {(th==ph).mean()*100:6.2f}%")
    print(f"     missed disease {int((~th & ph).sum()):4d} / {int((~th).sum()):,}")
    print(f"     false alarms   {int((th & ~ph).sum()):4d} / {int(th.sum()):,}")

    out = Path("models") / "cnn_leaf_preds.npz"
    np.savez(out, y_pred=y_pred, y_true=y_true, class_names=np.array(class_names))
    print(f"\npredictions -> {out}")


if __name__ == "__main__":
    main()
