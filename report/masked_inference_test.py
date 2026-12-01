"""Solution 5 check: what does removing the background before inference do?

    python report/masked_inference_test.py

For every test image (full 320-px cache resolution) and every final model:
  original              unchanged
  grabcut / sam         leaf segmented, background painted the LeafData backdrop colour
  ... + centre          then re-centred so the leaf spans the usual share of the frame
Nothing is trained. Also reports how well the two segmenters agree with the
GrabCut masks used by the background test and saves a mask sheet.
Writes report/figures_eval/masked_inference.{json,png} and masked_inference_masks.jpg.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import model_zoo as Z
from leaf_segment import apply_mask, leaf_mask

OUT = ROOT / "report" / "figures_eval"
SEGMENTERS = ("grabcut", "sam")

idx = Z.TEST_IDX
y = np.array([Z.samples[i][1] for i in idx])
rgbs = [np.asarray(Image.open(Z.samples[i][0]).convert("RGB")) for i in idx]
reference = np.load(ROOT / "data" / "bgrand_cache" / "test_masks.npy")      # (677, 224, 224)

masks, seg_time = {}, {}
for seg in SEGMENTERS:
    leaf_mask(rgbs[0], seg)                                   # warm-up / SAM download
    t = time.time()
    masks[seg] = [leaf_mask(r, seg) for r in rgbs]
    seg_time[seg] = (time.time() - t) / len(rgbs)
    print(f"{seg}: {seg_time[seg]*1000:.0f} ms per image", flush=True)


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


agreement = {}
for seg in SEGMENTERS:
    small = [cv2.resize(m.astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST) > 0
             for m in masks[seg]]
    agreement[seg] = float(np.mean([iou(a, b) for a, b in zip(small, reference)]))
    print(f"{seg}: mean IoU with the background-test GrabCut masks {agreement[seg]:.3f}", flush=True)

conditions = {"original": [Image.fromarray(r) for r in rgbs]}
for seg in SEGMENTERS:
    for mode, label in (("replace", seg), ("centre", f"{seg} + centre")):
        conditions[label] = [Image.fromarray(apply_mask(r, m, mode)) for r, m in zip(rgbs, masks[seg])]

acc, hd = {}, {}
feats = {}
for name in Z.NETWORKS:
    acc[name], hd[name], feats[name] = {}, {}, {}
    for cond, imgs in conditions.items():
        probs, f = Z.predict_batch(name, imgs)
        p = probs.argmax(1)
        acc[name][cond] = float((p == y).mean())
        hd[name][cond] = float((Z.HEALTHY[p] == Z.HEALTHY[y]).mean())
        feats[name][cond] = f
    print(name, {c: round(v * 100, 1) for c, v in acc[name].items()}, flush=True)
for name, (base, _) in Z.QSVMS.items():
    acc[name], hd[name] = {}, {}
    for cond in conditions:
        p = Z.qsvm(name).predict(feats[base][cond])[0]
        acc[name][cond] = float((p == y).mean())
        hd[name][cond] = float((Z.HEALTHY[p] == Z.HEALTHY[y]).mean())
    print(name, {c: round(v * 100, 1) for c, v in acc[name].items()}, flush=True)

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "masked_inference.json").write_text(json.dumps({
    "class_acc": acc, "healthy_diseased_acc": hd, "ms_per_image": {k: v * 1000 for k, v in seg_time.items()},
    "mask_iou_vs_background_test": agreement}, indent=2), encoding="utf-8")

# accuracy chart
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
names = list(acc)
conds = list(conditions)
colors = ["#2a78d6", "#1baf7a", "#8fd6b8", "#eb6834", "#f3b08f"]
fig, ax = plt.subplots(figsize=(18, 5))
x = np.arange(len(names))
w = 0.8 / len(conds)
for k, (c, col) in enumerate(zip(conds, colors)):
    vals = [acc[n][c] * 100 for n in names]
    ax.bar(x + (k - (len(conds) - 1) / 2) * w, vals, w * 0.95, color=col, label=c)
ax.set_xticks(x, [n.replace(" + ", "\n+ ") for n in names], fontsize=9)
ax.set(ylim=(0, 105), ylabel="22-class test accuracy (%)",
       title="Background removed before inference (no retraining)")
ax.legend(frameon=False, ncol=len(conds), loc="upper center", fontsize=9.5)
ax.grid(axis="y", alpha=0.3)
fig.savefig(OUT / "masked_inference.png", dpi=200, bbox_inches="tight")

# mask sheet: every 34th test image, original | grabcut | sam (what the models see)
pick = list(range(0, len(idx), 34))[:20]
tiles = []
for k in pick:
    row = [cv2.resize(rgbs[k], (200, 200))]
    for seg in SEGMENTERS:
        row.append(cv2.resize(apply_mask(rgbs[k], masks[seg][k], "replace"), (200, 200)))
    tiles.append(np.concatenate(row, 1))
grid = np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)], 0)
Image.fromarray(grid).save(OUT / "masked_inference_masks.jpg", quality=88)
print("wrote masked_inference.{json,png}, masked_inference_masks.jpg")
