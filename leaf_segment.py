"""Inference-time background removal: find the leaf, then blank or crop around it.

    from leaf_segment import remove_background
    clean, mask = remove_background(pil_image, segmenter="grabcut", mode="replace")

Segmenters
  grabcut  OpenCV GrabCut, initialised with "everything except a thin border may be
           leaf". Fast, no download; good on LeafData-style photos (one leaf on a
           plain backdrop), unreliable on cluttered real-world photos.
  sam      Segment Anything (facebook/sam-vit-base, ~375 MB, downloaded once by
           transformers on first use), prompted with one point on the greenest
           region. Better for real photos with busy backgrounds.

Modes
  replace  everything outside the (slightly grown) leaf mask is painted the median
           LeafData backdrop colour, so the models see the leaf and nothing else
  centre   as replace, then a square crop centred on the leaf, sized so the leaf
           fills about as much of the frame as in LeafData (fixes tiny / off-centre
           leaves in phone photos)
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image

BACKDROP = (42, 45, 49)    # median LeafData backdrop outside the leaf (report/background_test.py)
WORK = 224                 # GrabCut runs at this longest side (as in the background test), mask scaled back
LEAF_SPAN = 0.71           # leaf bounding-box side / frame side in "centre" mode (LeafData test median)
SAM_NAME = "facebook/sam-vit-base"


def _largest_filled(mask: np.ndarray) -> np.ndarray:
    m = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if contours:
        cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 255, -1)
    return out > 0


def _small(rgb: np.ndarray):
    h, w = rgb.shape[:2]
    s = min(1.0, WORK / max(h, w))
    return (cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            if s < 1 else rgb)


def grabcut_mask(rgb: np.ndarray) -> np.ndarray:
    """Boolean leaf mask at the input resolution."""
    h, w = rgb.shape[:2]
    small = _small(rgb)
    sh, sw = small.shape[:2]
    b = max(4, round(0.03 * min(sh, sw)))
    cv2.setRNGSeed(42)
    label = np.zeros((sh, sw), np.uint8)
    cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), label, (b, b, sw - 2 * b, sh - 2 * b),
                np.zeros((1, 65)), np.zeros((1, 65)), 8, cv2.GC_INIT_WITH_RECT)
    m = _largest_filled((label == cv2.GC_FGD) | (label == cv2.GC_PR_FGD))
    return cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0


class SamSegmenter:
    """SAM with a single positive point on the most leaf-like (greenest) area."""

    def __init__(self, device=None):
        from transformers import SamModel, SamProcessor
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = SamProcessor.from_pretrained(SAM_NAME)
        self.model = SamModel.from_pretrained(SAM_NAME).to(self.device).eval()

    @staticmethod
    def leaf_point(rgb: np.ndarray):
        small = _small(rgb).astype(np.float32)
        exg = 2 * small[..., 1] - small[..., 0] - small[..., 2]          # excess green
        exg = cv2.GaussianBlur(exg, (0, 0), max(3, small.shape[1] / 25))
        y, x = np.unravel_index(int(exg.argmax()), exg.shape)
        s = rgb.shape[1] / small.shape[1]
        return [float(x * s), float(y * s)]

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray, box=None) -> np.ndarray:
        """box (x0, y0, x1, y1) optionally narrows the prompt, e.g. a rough GrabCut box."""
        h, w = rgb.shape[:2]
        extra = {} if box is None else {"input_boxes": [[[float(v) for v in box]]]}
        inp = self.proc(Image.fromarray(rgb), input_points=[[self.leaf_point(rgb)]],
                        return_tensors="pt", **extra).to(self.device)
        out = self.model(**inp, multimask_output=True)
        masks = self.proc.image_processor.post_process_masks(
            out.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())[0][0]
        masks, scores = masks.numpy().astype(bool), out.iou_scores[0, 0].float().cpu().numpy()
        area = masks.reshape(len(masks), -1).mean(1)
        # SAM returns sub-part / part / whole; the whole leaf is the largest confident one
        ok = [k for k in range(len(masks)) if scores[k] >= 0.8 and 0.01 <= area[k] <= 0.9]
        k = max(ok, key=lambda k: area[k]) if ok else int(scores.argmax())
        return _largest_filled(masks[k]) if masks[k].any() else np.ones((h, w), bool)


_SAM: SamSegmenter | None = None


def leaf_mask(rgb: np.ndarray, segmenter: str = "grabcut") -> np.ndarray:
    global _SAM
    if segmenter == "grabcut":
        return grabcut_mask(rgb)
    if segmenter == "sam":
        if _SAM is None:
            _SAM = SamSegmenter()
        return _SAM(rgb)
    raise ValueError(f"unknown segmenter {segmenter!r}")


def apply_mask(rgb: np.ndarray, mask: np.ndarray, mode: str = "replace") -> np.ndarray:
    """Blank the background (and optionally re-centre). Returns a new uint8 RGB array."""
    h, w = rgb.shape[:2]
    if not mask.any():                                   # nothing found: leave the image alone
        return rgb.copy()
    k = max(3, round(0.02 * max(h, w))) | 1              # grow the mask ~2% so edges survive
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    out = rgb.copy()
    out[~grown] = BACKDROP
    if mode == "replace":
        return out
    if mode != "centre":
        raise ValueError(f"unknown mode {mode!r}")
    rows, cols = np.nonzero(grown)
    cy, cx = (rows.min() + rows.max()) / 2, (cols.min() + cols.max()) / 2
    side = int(round(max(rows.max() - rows.min(), cols.max() - cols.min()) / LEAF_SPAN))
    canvas = np.full((side, side, 3), BACKDROP, np.uint8)
    y0, x0 = int(round(cy - side / 2)), int(round(cx - side / 2))
    sy, sx = max(0, y0), max(0, x0)
    ey, ex = min(h, y0 + side), min(w, x0 + side)
    canvas[sy - y0:ey - y0, sx - x0:ex - x0] = out[sy:ey, sx:ex]
    return canvas


def remove_background(img: Image.Image, segmenter: str = "grabcut", mode: str = "replace"):
    """-> (cleaned PIL image, boolean leaf mask at the original resolution)."""
    rgb = np.asarray(img.convert("RGB"))
    mask = leaf_mask(rgb, segmenter)
    return Image.fromarray(apply_mask(rgb, mask, mode)), mask
