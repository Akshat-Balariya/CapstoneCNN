"""SAM leaf masks for the 224-px bg-rand cache (data/bgrand_cache/*_masks_sam.npy).

    python make_sam_masks.py

The original GrabCut masks often keep a ring or chunk of the dark backdrop around
the leaf, so "random background" training images still carried the backdrop the
models learned to use. For each image there are three candidates: SAM prompted with
a point on the greenest area, SAM prompted with that point plus the GrabCut box, and
GrabCut itself. Candidates covering < 2% or > 90% of the image are dropped (SAM
sometimes returns the whole frame), and the smallest remaining one is kept: the
failure modes seen are all over-segmentation (backdrop included), not missed leaf.
The old *_masks.npy files are not touched.
"""

import numpy as np

from leaf_segment import SamSegmenter
from train_cvt_bgrand import CACHE

sam = SamSegmenter()


def best_mask(img, grabcut):
    r, c = np.nonzero(grabcut)
    cands = {"grabcut": grabcut, "sam point": sam(img)}
    if len(r):
        cands["sam box"] = sam(img, (c.min(), r.min(), c.max(), r.max()))
    ok = {k: m for k, m in cands.items() if 0.02 <= m.mean() <= 0.9} or {"grabcut": grabcut}
    k = min(ok, key=lambda k: ok[k].mean())
    return k, ok[k]


for name in ("train", "val", "test"):
    images = np.load(CACHE / f"{name}_images.npy")
    old = np.load(CACHE / f"{name}_masks.npy")
    out, picked = [], {}
    for img, g in zip(images, old):
        k, m = best_mask(img, g)
        picked[k] = picked.get(k, 0) + 1
        out.append(m)
    np.save(CACHE / f"{name}_masks_sam.npy", np.stack(out))
    print(f"{name}: {len(out)} masks, chosen {picked}, mean area {np.mean([m.mean() for m in out]):.3f} "
          f"vs GrabCut {old.mean():.3f}", flush=True)
