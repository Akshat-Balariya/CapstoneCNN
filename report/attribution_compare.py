"""Solution 6: are the background heatmaps real, or a Grad-CAM artefact?

    python report/attribution_compare.py [--deletion-every 3]

For the ViT family, three heatmaps per test image: Grad-CAM (input of the last
block), attention rollout and Chefer et al. (attribution.py; Mamba blocks via
their hidden-attention matrices).

  location   share of heat inside the SAM leaf mask and whether the peak is on the
             leaf, on all 677 test images (the leaf covers ~20% of the image)
  deletion   faithfulness check: the 196 patches are removed in the order a
             heatmap ranks them (most relevant first) and the predicted-class
             probability is tracked. A map that points at what the model really
             uses makes it fall fast -> lower area under the curve (AUC) is more
             faithful. Random order is the baseline. Run on every k-th test image.
             Two ways to remove a patch, because the answer depends on it:
               blur  Gaussian blur (sigma 12 px): keeps colour, removes detail
               flat  the flat LeafData backdrop colour: removes colour as well
                     (the change that broke the original models in the background test)
  background deletion   remove only the patches *outside* the leaf (all at once): how
             much of the predicted-class probability the background was carrying,
             independent of any heatmap

Writes report/figures_eval/attribution_compare.{json,png}, attribution_maps.png,
attribution_deletion.png.
"""

from __future__ import annotations

import argparse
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

import model_zoo as Z
from leaf_segment import BACKDROP
from train_cvt_bgrand import CACHE

OUT = ROOT / "report" / "figures_eval"
MODELS = [n for n in ["ViT-B/16", "Bit-plane ViT", "ViT-Mamba", "ViT-Mamba robust",
                      "ViT + attn blocks", "ViT + attn robust"] if n in Z.NETWORKS]
METHODS = list(Z.HEATMAPS)
LABEL = {"gradcam": "Grad-CAM", "rollout": "Attention rollout", "chefer": "Chefer et al."}
FRACS = np.array([0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0])
P, G = 16, 14                                           # patch size, grid side

ap = argparse.ArgumentParser()
ap.add_argument("--deletion-every", type=int, default=3)
ap.add_argument("--limit", type=int, default=None, help="first N test images only (smoke test)")
args = ap.parse_args()

y = np.load(CACHE / "test_labels.npy")
images = np.load(CACHE / "test_images.npy")
masks = np.load(CACHE / "test_masks_sam.npy")
if args.limit:
    y, images, masks = y[:args.limit], images[:args.limit], masks[:args.limit]
FILLS = {"blur": np.stack([cv2.GaussianBlur(im, (0, 0), 12) for im in images]),
         "flat": np.broadcast_to(np.array(BACKDROP, np.uint8), images.shape)}
show = [int(np.flatnonzero(y == Z.class_names.index(f"{sp}___diseased"))[0])
        for sp in ("Mango", "Guava", "Arjun") if (y == Z.class_names.index(f"{sp}___diseased")).any()] or [0, 1, 2]
rng = np.random.default_rng(42)


def patch_scores(cam):
    """224x224 heatmap -> 196 patch scores (mean over each 16x16 cell)."""
    return cam.reshape(G, P, G, P).mean((1, 3)).ravel()


def deleted(k, order, n, fill):
    """Image k with the first n patches of `order` replaced by the fill image."""
    out = images[k].copy()
    for p in order[:n]:
        r, c = divmod(int(p), G)
        out[r * P:(r + 1) * P, c * P:(c + 1) * P] = FILLS[fill][k, r * P:(r + 1) * P, c * P:(c + 1) * P]
    return out


@torch.no_grad()
def probs_of(name, arrs, cls):
    probs, _ = Z.predict_batch(name, [Image.fromarray(a) for a in arrs], batch=48)
    return probs[:, cls]


stats, curves, bg_del, maps = {}, {}, {}, {}
for name in MODELS:
    stats[name] = {m: {"inside": [], "peak": []} for m in METHODS}
    curves[name] = {(f, m): [] for f in FILLS for m in METHODS + ["random"]}
    bg_del[name] = {f: [] for f in FILLS}
    for k, (img, m) in enumerate(zip(images, masks)):
        pil = Image.fromarray(img)
        cams = {}
        for meth in METHODS:
            probs, _, cam = Z.run_network(name, pil, meth)
            cams[meth] = cam
            stats[name][meth]["inside"].append(float(cam[m].sum() / (cam.sum() + 1e-8)))
            stats[name][meth]["peak"].append(bool(m.flat[int(cam.argmax())]))
        cls = int(probs.argmax())
        if k in show:
            maps[(name, k)] = cams
        if k % args.deletion_every == 0:
            orders = {meth: np.argsort(-patch_scores(c), kind="stable") for meth, c in cams.items()}
            orders["random"] = rng.permutation(G * G)
            ns = (FRACS * G * G).round().astype(int)
            keys = [(f, meth) for f in FILLS for meth in orders]
            batch = [deleted(k, orders[meth], n, f) for f, meth in keys for n in ns]
            bgs = [np.where(m[..., None], img, FILLS[f][k]) for f in FILLS]   # background only
            p = probs_of(name, batch + bgs, cls) / probs[cls]
            for i, key in enumerate(keys):
                curves[name][key].append(p[i * len(ns):(i + 1) * len(ns)])
            for i, f in enumerate(FILLS):
                bg_del[name][f].append(float(p[len(batch) + i]))
    summary = {meth: {"heat_inside_leaf": float(np.mean(s["inside"])), "peak_on_leaf": float(np.mean(s["peak"]))}
               for meth, s in stats[name].items()}
    for (f, meth), cs in curves[name].items():
        c = np.mean(cs, 0)
        summary.setdefault(meth, {})[f"deletion_auc_{f}"] = float(np.trapezoid(c, FRACS))
        summary[meth][f"deletion_curve_{f}"] = c.round(4).tolist()
    for f in FILLS:
        summary[f"background_{f}_keeps"] = float(np.mean(bg_del[name][f]))
    stats[name] = summary
    print(name, json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items() if not kk.startswith("deletion_curve")}
                            if isinstance(v, dict) else round(v, 3) for k, v in summary.items()}), flush=True)

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "attribution_compare.json").write_text(json.dumps(
    {"leaf_area": float(masks.mean()), "deletion_fracs": FRACS.tolist(),
     "deletion_images": int(len(range(0, len(images), args.deletion_every))), "models": stats},
    indent=2), encoding="utf-8")

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
# --- summary bars: heat inside the leaf, per model and method
fig, axes = plt.subplots(1, 4, figsize=(24, 4.6))
x = np.arange(len(MODELS))
cols = {"gradcam": "#8a8a8a", "rollout": "#d4a017", "chefer": "#4a3aa7", "random": "#cccccc"}
for ax, key, title in ((axes[0], "heat_inside_leaf", "Share of heat inside the leaf"),
                       (axes[1], "peak_on_leaf", "Peak on the leaf"),
                       (axes[2], "deletion_auc_blur", "Deletion AUC, blur (lower = more faithful)"),
                       (axes[3], "deletion_auc_flat", "Deletion AUC, flat backdrop fill")):
    auc = key.startswith("deletion")
    meths = METHODS + (["random"] if auc else [])
    w = 0.8 / len(meths)
    for i, meth in enumerate(meths):
        ax.bar(x + (i - (len(meths) - 1) / 2) * w, [stats[n][meth][key] * (1 if auc else 100)
                                                     for n in MODELS], w * 0.95, color=cols[meth],
               label=LABEL.get(meth, "random order"))
    if key == "heat_inside_leaf":
        ax.axhline(masks.mean() * 100, color="k", ls="--", lw=1, label="leaf area (chance)")
    ax.set_xticks(x, [n.replace(" + ", "\n+ ").replace(" robust", "\nrobust") for n in MODELS], fontsize=9)
    ax.set_title(title); ax.grid(axis="y", alpha=0.3)
    ax.set_ylabel("AUC of p(class) vs fraction deleted" if auc else "%")
axes[0].legend(frameon=False, fontsize=8.5)
axes[2].legend(frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "attribution_compare.png", dpi=200, bbox_inches="tight")

# --- deletion curves (row per fill)
fig, axes = plt.subplots(len(FILLS), len(MODELS), figsize=(3.2 * len(MODELS), 3.2 * len(FILLS)),
                         sharey=True, squeeze=False)
for r, f in enumerate(FILLS):
    for ax, n in zip(axes[r], MODELS):
        for meth in METHODS + ["random"]:
            ax.plot(FRACS * 100, stats[n][meth][f"deletion_curve_{f}"], color=cols[meth], lw=2,
                    label=LABEL.get(meth, "random order"))
        ax.set_title(f"{n} ({f})", fontsize=10)
        ax.set_xlabel(f"% of patches removed ({f}), most relevant first", fontsize=9)
        ax.grid(alpha=0.3)
    axes[r, 0].set_ylabel("p(predicted class) / original")
axes[0, 0].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "attribution_deletion.png", dpi=200, bbox_inches="tight")

# --- example maps: one block of columns per example image
fig, axes = plt.subplots(len(MODELS), len(show) * (len(METHODS) + 1),
                         figsize=(1.9 * len(show) * (len(METHODS) + 1), 2.05 * len(MODELS)))
axes = np.atleast_2d(axes)
for r, n in enumerate(MODELS):
    for b, k in enumerate(show):
        c0 = b * (len(METHODS) + 1)
        axes[r, c0].imshow(images[k])
        axes[r, c0].set_ylabel(n, fontsize=9)
        if r == 0:
            axes[r, c0].set_title(Z.SHORT[y[k]], fontsize=9)
        for j, meth in enumerate(METHODS, 1):
            axes[r, c0 + j].imshow(Z.overlay(images[k], maps[(n, k)][meth]))
            if r == 0:
                axes[r, c0 + j].set_title(LABEL[meth], fontsize=9)
for a in axes.flat:
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
fig.suptitle("Grad-CAM vs attention rollout vs Chefer et al. (Mamba blocks via hidden attention)", y=1.0)
fig.tight_layout()
fig.savefig(OUT / "attribution_maps.png", dpi=150, bbox_inches="tight")
print("wrote attribution_compare.{json,png}, attribution_deletion.png, attribution_maps.png")
