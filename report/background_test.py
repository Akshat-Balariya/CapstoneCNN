"""Do the models rely on the backdrop? Re-score the test split with parts blanked.

    python report/background_test.py

Conditions (all at the 224 x 224 evaluation size):
  original         unchanged (must reproduce the saved accuracy)
  leaf only        everything outside the leaf mask painted one fixed colour
  leaf hidden      the leaf's bounding box painted with that image's backdrop colour
                   (position and size of the box still leak a little)
  backdrop sample  one 40 x 40 leaf-free corner tiled over the whole image, so no
                   leaf information of any kind remains
Nothing is trained. Writes background_test.{png,json} and a mask check sheet to
report/figures_eval/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

import prepare_data as pdata
from eval_cnn import PlantDiseaseCNN
from hybrid_mamba import build_from_ckpt
from qsvm_head import QSVMHead
from train_cvt import CvT
from train_vit import IMAGENET_MEAN, IMAGENET_STD, build_model

OUT = ROOT / "report" / "figures_eval"
MODELS = ROOT / "models"
NAMES = ["CNN", "CvT-13", "ViT-B/16", "Bit-plane ViT", "Bit-plane ViT + QSVM",
         "ViT-Mamba", "ViT-Mamba + QSVM"]
BITPLANE_INPUT = {"Bit-plane ViT", "Bit-plane ViT + QSVM", "ViT-Mamba", "ViT-Mamba + QSVM"}

samples, class_names, _ = pdata.load_sources(ROOT / "data" / "leafdata_320")
_, _, te_i = pdata.stratified_indices([y for _, y in samples], 0.15, 0.15, seed=42)
y = np.array([samples[i][1] for i in te_i])
healthy = np.array([pdata.is_healthy(c) for c in class_names])
N = len(class_names)

resize = transforms.Resize((224, 224))
images = np.stack([np.asarray(resize(Image.open(samples[i][0]).convert("RGB"))) for i in te_i])


# --------------------------------------------------------------------------- masks
def leaf_mask(img):
    """Same GrabCut mask as make_eval_figures.py."""
    cv2.setRNGSeed(42)
    label = np.zeros(img.shape[:2], np.uint8)
    cv2.grabCut(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), label, (6, 6, 212, 212),
                np.zeros((1, 65)), np.zeros((1, 65)), 8, cv2.GC_INIT_WITH_RECT)
    m = np.uint8((label == cv2.GC_FGD) | (label == cv2.GC_PR_FGD)) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 255, -1)
    return out > 0


masks = np.stack([leaf_mask(im) for im in images])
grown = np.stack([cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 for m in masks])
fixed = np.median(np.concatenate([im[~m] for im, m in zip(images, grown)]), 0).astype(np.uint8)

leaf_only, hidden, sample = images.copy(), images.copy(), np.empty_like(images)
dirty_corners = 0
for k, (img, m) in enumerate(zip(images, grown)):
    leaf_only[k][~m] = fixed
    rows, cols = np.nonzero(m)
    hidden[k][rows.min():rows.max() + 1, cols.min():cols.max() + 1] = np.median(img[~m], 0)
    corners = [(slice(0, 40), slice(0, 40)), (slice(0, 40), slice(184, 224)),
               (slice(184, 224), slice(0, 40)), (slice(184, 224), slice(184, 224))]
    c = min(corners, key=lambda s: m[s].mean())          # corner with the least leaf
    dirty_corners += bool(m[c].any())
    sample[k] = np.tile(img[c], (6, 6, 1))[:224, :224]

conditions = {"original": images, "leaf only": leaf_only,
              "leaf hidden": hidden, "backdrop sample": sample}

# mask check sheet: every 17th test image, plus leaf-only view
pick = list(range(0, len(te_i), 17))[:36]
sheet = Image.new("RGB", (6 * 448, 6 * 224), "white")
for n, k in enumerate(pick):
    outline = images[k].copy()
    cont, _ = cv2.findContours(masks[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(outline, cont, -1, (255, 255, 0), 2)
    pair = Image.fromarray(np.concatenate([outline, leaf_only[k]], 1))
    sheet.paste(pair, ((n % 6) * 448, (n // 6) * 224))
sheet.save(OUT / "background_test_masks.jpg", quality=90)


# --------------------------------------------------------------------------- models
def state(name):
    return torch.load(MODELS / f"{name}.pt", map_location="cpu", weights_only=False)["model_state"]


ck = torch.load(MODELS / "best_leaf.pt", map_location="cpu", weights_only=False)
cnn = PlantDiseaseCNN(N, width=ck["width"], dropout=ck["dropout"])
cnn.load_state_dict(ck["model_state"])
cvt = CvT(N); cvt.load_state_dict(state("cvt13_finetune_fit"))
vit = build_model(N, pretrained=False); vit.load_state_dict(state("vit_b16_finetune_fit"))
full = lambda stem: torch.load(MODELS / f"{stem}.pt", map_location="cpu", weights_only=False)
models = {"CNN": cnn, "CvT-13": cvt, "ViT-B/16": vit,
          "Bit-plane ViT": build_from_ckpt(full("bitplane_vit_p8_fold_e30"), N),
          "ViT-Mamba": build_from_ckpt(full("bitplane_vit_mamba"), N)}
for m in models.values():
    m.cuda().eval()

heads = {"Bit-plane ViT + QSVM": ("Bit-plane ViT", QSVMHead(MODELS / "qsvm_pca12_r2_e30_model.joblib")),
         "ViT-Mamba + QSVM": ("ViT-Mamba", QSVMHead(MODELS / "qsvm_pca12_r2_mamba_model.joblib"))}
mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1).cuda()
std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1).cuda()


@torch.no_grad()
def predict(name, batch_images):
    preds = []
    for s in range(0, len(batch_images), 32):
        x = torch.from_numpy(batch_images[s:s + 32].copy()).permute(0, 3, 1, 2).contiguous().cuda()
        if name not in BITPLANE_INPUT:
            x = (x.float() / 255 - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if name in heads:
                base, head = heads[name]
                preds.append(head.predict(models[base].features(x).float().cpu().numpy())[0])
            else:
                preds.append(models[name](x).argmax(1).cpu().numpy())
    return np.concatenate(preds)


results = {}
for name in NAMES:
    results[name] = {}
    for cond, imgs in conditions.items():
        p = predict(name, imgs)
        results[name][cond] = {
            "class_acc": float((p == y).mean()),
            "healthy_diseased_acc": float((healthy[p] == healthy[y]).mean()),
        }
    print(name, {c: round(v["class_acc"] * 100, 2) for c, v in results[name].items()}, flush=True)

chance = float(np.bincount(y).max() / len(y))
print(f"chance (always the largest class) {chance*100:.2f}% | fixed colour {fixed.tolist()} | "
      f"corners touching the mask {dirty_corners}/{len(y)} | mean mask area {masks.mean()*100:.1f}%")
(OUT / "background_test.json").write_text(json.dumps(
    {"chance": chance, "corners_touching_mask": dirty_corners, "results": results}, indent=2),
    encoding="utf-8")

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
fig, ax = plt.subplots(figsize=(15, 4.8))
x = np.arange(len(NAMES))
for k, (cond, color) in enumerate(zip(conditions, ["#2a78d6", "#1baf7a", "#eb6834", "#4a3aa7"])):
    vals = [results[n][cond]["class_acc"] * 100 for n in NAMES]
    ax.bar(x + (k - 1.5) * 0.2, vals, 0.19, color=color, label=cond)
    for xi, v in zip(x + (k - 1.5) * 0.2, vals):
        ax.text(xi, v + 1, f"{v:.0f}", ha="center", fontsize=9)
ax.axhline(chance * 100, ls="--", color="black", lw=1, label=f"chance ({chance*100:.1f}%)")
ax.set_xticks(x, NAMES)
ax.set(ylim=(0, 120), ylabel="22-class test accuracy (%)", title="Accuracy with parts of the image blanked")
ax.legend(frameon=False, ncol=5, loc="upper center", fontsize=9.5)
fig.savefig(OUT / "background_test.png", dpi=200, bbox_inches="tight")
