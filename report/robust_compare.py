"""Did solutions 1+2+3 fix background reliance? Original vs robust hybrids.

    python report/robust_compare.py               # solutions 1+2+3: original vs robust
    python report/robust_compare.py --set planes  # solution 4: robust vs robust 4-bit
    python report/robust_compare.py --set overlap # 4-bit vs 4-bit with overlapping 24 px patches
    python report/robust_compare.py --set stride8 # 4-bit vs 4-bit with stride-8 patches (729 tokens)
    python report/robust_compare.py --set sampler # stride 8 vs stride 8 + balanced, repeated sampling
    python report/robust_compare.py --set balpow  # balanced x2: power 1 vs power 0.5
    python report/robust_compare.py --set dropout # balanced x2: without vs with dropout 0.1

On the 677 test images (224-px bg-rand cache):
  accuracy   clean, the train_cvt_bgrand.py background conditions (flat dark, unseen
             patterns, unseen real photos, backdrop only) and solution 5 (SAM mask,
             flat backdrop fill)
  heatmaps   share of heat inside the SAM leaf mask and whether the peak is on the
             leaf, over ALL test images (Grad-CAM for the default set; Chefer et al.
             for --set planes, the faithful method per report/attribution_compare.py;
             CvT-13 has Grad-CAM only)
  McNemar    original vs robust, clean and real-photo backgrounds
Writes report/figures_eval/robust_compare{,_planes}.{json,png} and robust_gradcam{,_planes}.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import model_zoo as Z
from leaf_segment import apply_mask
from train_cvt_bgrand import CACHE, test_conditions

OUT = ROOT / "report" / "figures_eval"
ap = argparse.ArgumentParser()
ap.add_argument("--set", default="robust", choices=["robust", "planes", "overlap", "stride8", "sampler", "balpow", "dropout"])
SET = ap.parse_args().set
if SET == "robust":
    PAIRS = [("ViT-Mamba", "ViT-Mamba robust"), ("ViT + attn blocks", "ViT + attn robust")]
    REFS = ["Bit-plane ViT", "CvT-13 bg-rand"]
    SUFFIX, METHOD = "", "gradcam"
    TITLE = "Original vs background-robust hybrids (random backgrounds + consistency penalty + registers)"
    CAM_TITLE = "Grad-CAM before / after solutions 1+2+3"
elif SET in ("balpow", "dropout"):
    other = {"balpow": "ViT-Mamba robust 4-bit stride 8 balanced 0.5",
             "dropout": "ViT-Mamba robust 4-bit stride 8 balanced + dropout"}[SET]
    PAIRS = [("ViT-Mamba robust 4-bit stride 8 balanced", other)]
    REFS = ["ViT-Mamba robust 4-bit stride 8", "CvT-13 bg-rand"]     # plain stride 8 = no sampler
    SUFFIX, METHOD = f"_{SET}", "chefer"
    TITLE = {"balpow": "ViT-Mamba stride 8, balanced x2: full (1/count) vs part-way (1/sqrt(count)) balancing",
             "dropout": "ViT-Mamba stride 8, balanced x2: without vs with dropout 0.1"}[SET]
    CAM_TITLE = f"Chefer et al. relevance: {SET} comparison (CvT-13: Grad-CAM)"
elif SET == "sampler":
    PAIRS = [("ViT-Mamba robust 4-bit stride 8", "ViT-Mamba robust 4-bit stride 8 balanced")]
    REFS = ["ViT-Mamba", "CvT-13 bg-rand"]
    SUFFIX, METHOD = "_sampler", "chefer"
    TITLE = "ViT-Mamba stride 8: plain shuffle vs class-balanced sampling, 2 draws per leaf per epoch"
    CAM_TITLE = "Chefer et al. relevance: plain vs balanced sampling (CvT-13: Grad-CAM)"
elif SET == "stride8":
    # ViT-Mamba only from here on (the professor's model); the attn control is not compared
    PAIRS = [("ViT-Mamba robust 4-bit", "ViT-Mamba robust 4-bit stride 8")]
    REFS = ["ViT-Mamba", "CvT-13 bg-rand"]
    SUFFIX, METHOD = "_stride8", "chefer"
    TITLE = "4-bit robust hybrids: 196 patches (stride 16) vs 729 overlapping patches (stride 8)"
    CAM_TITLE = "Chefer et al. relevance: stride 16 vs stride 8 (CvT-13: Grad-CAM)"
elif SET == "overlap":
    PAIRS = [("ViT-Mamba robust 4-bit", "ViT-Mamba robust 4-bit overlap"),
             ("ViT + attn robust 4-bit", "ViT + attn robust 4-bit overlap")]
    REFS = ["Bit-plane ViT bg-rand", "CvT-13 bg-rand"]
    SUFFIX, METHOD = "_overlap", "chefer"
    TITLE = "4-bit robust hybrids: 16 px patches vs overlapping 24 px patches (stride 16)"
    CAM_TITLE = "Chefer et al. relevance: non-overlapping vs overlapping patches (CvT-13: Grad-CAM)"
else:
    PAIRS = [("ViT-Mamba robust", "ViT-Mamba robust 4-bit"), ("ViT + attn robust", "ViT + attn robust 4-bit")]
    REFS = ["Bit-plane ViT bg-rand", "CvT-13 bg-rand"]
    SUFFIX, METHOD = "_planes", "chefer"
    TITLE = "Robust hybrids: all 8 bit planes vs only the top 4 (solution 4)"
    CAM_TITLE = "Chefer et al. relevance: 8 vs 4 bit planes (CvT-13: Grad-CAM)"
NETS = [n for pair in PAIRS for n in pair] + REFS
NP = 2 * len(PAIRS)                      # the compared models (refs come after them in NETS)
QS = {q: base for q, (base, _) in Z.QSVMS.items() if base in NETS[:NP]}

y = np.load(CACHE / "test_labels.npy")
images = np.load(CACHE / "test_images.npy")
sam_masks = np.load(CACHE / "test_masks_sam.npy")
conds = test_conditions()
conds["SAM removed (sol 5)"] = np.stack([apply_mask(im, m, "replace") for im, m in zip(images, sam_masks)])
assert np.array_equal(conds["original"], images)


def mcnemar(a_ok, b_ok):
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    n, k = b + c, min(b, c)
    return b, c, 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


acc, preds = {}, {}
for name in NETS:
    acc[name], preds[name] = {}, {}
    feats = {}
    for cond, imgs in conds.items():
        probs, f = Z.predict_batch(name, [Image.fromarray(im) for im in imgs])
        preds[name][cond], feats[cond] = probs.argmax(1), f
        acc[name][cond] = float((preds[name][cond] == y).mean())
    print(name, {c: round(v * 100, 1) for c, v in acc[name].items()}, flush=True)
    for q, base in QS.items():
        if base == name:
            acc[q], preds[q] = {}, {}
            for cond in conds:
                preds[q][cond] = Z.qsvm(q).predict(feats[cond])[0]
                acc[q][cond] = float((preds[q][cond] == y).mean())
            print(q, {c: round(v * 100, 1) for c, v in acc[q].items()}, flush=True)

# Grad-CAM on every test image
cam_stats, cams = {}, {}
show = [int(np.flatnonzero(y == Z.class_names.index(f"{sp}___diseased"))[0])
        for sp in ("Pomegranate", "Mango", "Guava", "Lemon", "Jamun", "Arjun")]
for name in dict.fromkeys(NETS[:NP] + ["CvT-13 bg-rand"]):
    inside, peak = [], []
    for k, (img, m) in enumerate(zip(images, sam_masks)):
        _, _, cam = Z.run_network(name, Image.fromarray(img), METHOD)
        inside.append(float(cam[m].sum() / (cam.sum() + 1e-8)))
        peak.append(bool(m.flat[int(cam.argmax())]))
        if k in show:
            cams[(name, k)] = cam
    cam_stats[name] = {"heat_inside_leaf": float(np.mean(inside)), "peak_on_leaf": float(np.mean(peak)),
                       "leaf_area": float(sam_masks.mean())}
    print(METHOD, name, {k: round(v, 3) for k, v in cam_stats[name].items()}, flush=True)

tests = []
for orig, rob in PAIRS:
    for a_, b_ in ((orig, rob), (f"{orig} + QSVM", f"{rob} + QSVM")):
        if a_ not in preds or b_ not in preds:
            continue
        for cond in ("original", "real photos (unseen)", "SAM removed (sol 5)"):
            o, r, p = mcnemar(preds[a_][cond] == y, preds[b_][cond] == y)
            tests.append({"a": a_, "b": b_, "condition": cond, "a_only_right": o, "b_only_right": r, "p": p})
            print(f"McNemar {a_} vs {b_} [{cond}]: {o} vs {r}, p {p:.4g}", flush=True)

OUT.mkdir(parents=True, exist_ok=True)
(OUT / f"robust_compare{SUFFIX}.json").write_text(json.dumps(
    {"class_acc": acc, "heatmap_method": METHOD, "gradcam": cam_stats, "mcnemar": tests}, indent=2), encoding="utf-8")

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
names = list(acc)
cl = list(conds)
fig, ax = plt.subplots(figsize=(18, 5.2))
x = np.arange(len(cl))
w = 0.85 / len(names)
palette = ["#d4a017", "#7a5800", "#8a8a8a", "#444444", "#4a3aa7", "#1baf7a",
           "#f0c75e", "#b08a2e", "#bdbdbd", "#6e6e6e"]
for k, n in enumerate(names):
    ax.bar(x + (k - (len(names) - 1) / 2) * w, [acc[n][c] * 100 for c in cl], w * 0.95,
           color=palette[k % len(palette)], label=n)
ax.set_xticks(x, cl)
ax.set(ylim=(0, 105), ylabel="22-class test accuracy (%)",
       title=TITLE)
ax.legend(frameon=False, ncol=5, fontsize=8.5, loc="upper right")
ax.grid(axis="y", alpha=0.3)
fig.savefig(OUT / f"robust_compare{SUFFIX}.png", dpi=200, bbox_inches="tight")

cam_models = list(dict.fromkeys(NETS[:NP] + ["CvT-13 bg-rand"]))
fig, axes = plt.subplots(len(show), len(cam_models) + 1, figsize=(2.5 * (len(cam_models) + 1), 15.5))
for r, k in enumerate(show):
    axes[r, 0].imshow(images[k]); axes[r, 0].set_title(Z.SHORT[y[k]], fontsize=10)
    for c, name in enumerate(cam_models, 1):
        axes[r, c].imshow(Z.overlay(images[k], cams[(name, k)]))
        axes[r, c].set_title(f"{name}\nheat on leaf {cam_stats[name]['heat_inside_leaf']*100:.0f}% (all test)"
                             if r == 0 else name, fontsize=9)
for a_ in axes.flat:
    a_.axis("off")
fig.suptitle(CAM_TITLE, y=0.995)
fig.tight_layout()
fig.savefig(OUT / f"robust_gradcam{SUFFIX}.png", dpi=160)
print(f"wrote robust_compare{SUFFIX}.{{json,png}}, robust_gradcam{SUFFIX}.png")
