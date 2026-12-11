"""Every final checkpoint behind one interface, for inference on arbitrary images.

Used by inference_app.py and report/masked_inference_test.py.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

import prepare_data as pdata
from eval_cnn import PlantDiseaseCNN
from attribution import METHODS, attribute, supports
from hybrid_mamba import build_from_ckpt
from qsvm_head import QSVMHead
from train_bitplane_vit import build_transforms as bit_transforms
from train_cvt import CvT
from train_vit import build_model, build_transforms as rgb_transforms

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
DATA = ROOT / "data" / "leafdata_320"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# name -> checkpoint stem ("bg-rand" = trained with random backgrounds)
NETWORKS = {"CNN": "best_leaf", "CvT-13": "cvt13_finetune_fit", "CvT-13 bg-rand": "cvt13_bgrand",
            "ViT-B/16": "vit_b16_finetune_fit", "Bit-plane ViT": "bitplane_vit_p8_fold_e30",
            "Bit-plane ViT bg-rand": "bitplane_vit_bgrand", "ViT-Mamba": "bitplane_vit_mamba",
            "ViT + attn blocks": "bitplane_vit_attn",
            # solutions 1+2+3: random backgrounds, background-consistency penalty, registers
            "ViT-Mamba robust": "bitplane_vit_mamba_robust",
            "ViT + attn robust": "bitplane_vit_attn_robust",
            # + solution 4: only the top 4 bit planes per channel
            "ViT-Mamba robust 4-bit": "bitplane_vit_mamba_robust_p4",
            "ViT + attn robust 4-bit": "bitplane_vit_attn_robust_p4",
            # + overlapping 24 px patches at stride 16
            "ViT-Mamba robust 4-bit overlap": "bitplane_vit_mamba_robust_p4_k24",
            "ViT + attn robust 4-bit overlap": "bitplane_vit_attn_robust_p4_k24",
            # stride-8 patches (27 x 27 = 729 tokens), trained on an A10G (scripts/run_stride8_a10g.sh)
            "ViT-Mamba robust 4-bit stride 8": "bitplane_vit_mamba_robust_p4_s8",
            "ViT + attn robust 4-bit stride 8": "bitplane_vit_attn_robust_p4_s8",
            # + class-balanced sampling, each leaf drawn ~2x per epoch with different augmentations
            "ViT-Mamba robust 4-bit stride 8 balanced": "bitplane_vit_mamba_robust_p4_s8_bal_r2",
            # the same with part-way balancing (1/count^0.5), and with dropout 0.1
            "ViT-Mamba robust 4-bit stride 8 balanced 0.5": "bitplane_vit_mamba_robust_p4_s8_bal0.5_r2",
            "ViT-Mamba robust 4-bit stride 8 balanced + dropout": "bitplane_vit_mamba_robust_p4_s8_bal_r2_do0.1"}
# QSVM name -> (network that makes the features, joblib stem)
QSVMS = {"Bit-plane ViT + QSVM": ("Bit-plane ViT", "qsvm_pca12_r2_e30"),
         "Bit-plane ViT bg-rand + QSVM": ("Bit-plane ViT bg-rand", "qsvm_pca12_r2_bgrand"),
         "ViT-Mamba + QSVM": ("ViT-Mamba", "qsvm_pca12_r2_mamba"),
         "ViT + attn blocks + QSVM": ("ViT + attn blocks", "qsvm_pca12_r2_attn"),
         "ViT-Mamba robust + QSVM": ("ViT-Mamba robust", "qsvm_pca12_r2_mamba_robust"),
         "ViT + attn robust + QSVM": ("ViT + attn robust", "qsvm_pca12_r2_attn_robust"),
         "ViT-Mamba robust 4-bit + QSVM": ("ViT-Mamba robust 4-bit", "qsvm_pca12_r2_mamba_robust_p4"),
         "ViT + attn robust 4-bit + QSVM": ("ViT + attn robust 4-bit", "qsvm_pca12_r2_attn_robust_p4"),
         "ViT-Mamba robust 4-bit overlap + QSVM": ("ViT-Mamba robust 4-bit overlap",
                                                   "qsvm_pca12_r2_mamba_robust_p4_k24"),
         "ViT + attn robust 4-bit overlap + QSVM": ("ViT + attn robust 4-bit overlap",
                                                    "qsvm_pca12_r2_attn_robust_p4_k24"),
         "ViT-Mamba robust 4-bit stride 8 + QSVM": ("ViT-Mamba robust 4-bit stride 8",
                                                    "qsvm_pca12_r2_mamba_robust_p4_s8"),
         "ViT + attn robust 4-bit stride 8 + QSVM": ("ViT + attn robust 4-bit stride 8",
                                                     "qsvm_pca12_r2_attn_robust_p4_s8"),
         "ViT-Mamba robust 4-bit stride 8 balanced + QSVM": ("ViT-Mamba robust 4-bit stride 8 balanced",
                                                             "qsvm_pca12_r2_mamba_robust_p4_s8_bal_r2"),
         "ViT-Mamba robust 4-bit stride 8 balanced 0.5 + QSVM": (
             "ViT-Mamba robust 4-bit stride 8 balanced 0.5", "qsvm_pca12_r2_mamba_robust_p4_s8_bal0.5_r2"),
         "ViT-Mamba robust 4-bit stride 8 balanced + dropout + QSVM": (
             "ViT-Mamba robust 4-bit stride 8 balanced + dropout", "qsvm_pca12_r2_mamba_robust_p4_s8_bal_r2_do0.1")}
# models whose files are missing (e.g. still training) are simply left out
NETWORKS = {k: v for k, v in NETWORKS.items() if (MODELS / f"{v}.pt").exists()}
# MODEL_ZOO_ONLY="name1|name2" loads just those networks (all of them no longer fit in 8 GB)
if os.environ.get("MODEL_ZOO_ONLY"):
    _only = set(os.environ["MODEL_ZOO_ONLY"].split("|"))
    NETWORKS = {k: v for k, v in NETWORKS.items() if k in _only}
QSVMS = {k: v for k, v in QSVMS.items()
         if v[0] in NETWORKS and (MODELS / f"{v[1]}_model.joblib").exists()}

samples, class_names, _ = pdata.load_sources(DATA)
_, _, TEST_IDX = pdata.stratified_indices([y for _, y in samples], 0.15, 0.15, seed=42)
N = len(class_names)
SHORT = [c.replace("___", " - ").replace("_", " ") for c in class_names]
HEALTHY = np.array([pdata.is_healthy(c) for c in class_names])


def _ckpt(stem):
    return torch.load(MODELS / f"{stem}.pt", map_location="cpu", weights_only=False)


def load_networks():
    """name -> (model, eval transform, feature module (its input = feature vector),
                Grad-CAM module, hook kind)."""
    t0, out = time.time(), {}
    # every model is optional: a machine with only some checkpoints (e.g. the cloud GPU)
    # loads just those
    if "CNN" in NETWORKS:
        ck = _ckpt(NETWORKS["CNN"])
        cnn = PlantDiseaseCNN(N, width=ck["width"], dropout=ck["dropout"])
        cnn.load_state_dict(ck["model_state"])
        out["CNN"] = (cnn, rgb_transforms(224, "fit", False), cnn.classifier[6], cnn.features[4].block[5], "map")
    for name in [n for n in ("CvT-13", "CvT-13 bg-rand") if n in NETWORKS]:
        m = CvT(N)
        m.load_state_dict(_ckpt(NETWORKS[name])["model_state"])
        out[name] = (m, rgb_transforms(224, "fit", False), m.net.classifier,
                     m.net.cvt.encoder.stages[2].layers[-1].layernorm_before, "tokens")
    if "ViT-B/16" in NETWORKS:
        vit = build_model(N, pretrained=False)
        vit.load_state_dict(_ckpt(NETWORKS["ViT-B/16"])["model_state"])
        out["ViT-B/16"] = (vit, rgb_transforms(224, "fit", False), vit.heads, vit.encoder.layers[-1], "tokens")
    rgb = {"CNN", "CvT-13", "CvT-13 bg-rand", "ViT-B/16"}
    for name in [n for n in NETWORKS if n not in rgb]:                        # bit-plane family
        m = build_from_ckpt(_ckpt(NETWORKS[name]), N)
        out[name] = (m, bit_transforms(224, False), m.vit.heads, m.vit.encoder.layers[-1], "tokens")
    for m, *_ in out.values():
        m.to(DEVICE).eval()
    print(f"networks loaded in {time.time() - t0:.0f}s", flush=True)
    return out


NET = load_networks()
_QSVM_CACHE: dict[str, QSVMHead] = {}


def qsvm(name) -> QSVMHead:
    """QSVM heads precompute support-vector statevectors, so load them on first use."""
    if name not in _QSVM_CACHE:
        _QSVM_CACHE[name] = QSVMHead(MODELS / f"{QSVMS[name][1]}_model.joblib")
    return _QSVM_CACHE[name]


HEATMAPS = ("gradcam",) + METHODS


def explains(name, method) -> bool:
    """Rollout / Chefer exist only for the ViT family (CNN and CvT-13: Grad-CAM only)."""
    return method == "gradcam" or supports(NET[name][0])


def run_network(name, img: Image.Image, method="gradcam"):
    """One image, forward + backward: (softmax probs, feature vector, heatmap in [0, 1] at 224).

    method: "gradcam" (input of the last block), or "rollout" / "chefer" (attribution.py,
    ViT family only; other models fall back to Grad-CAM, check with explains())."""
    model, tf, feat_mod, cam_mod, kind = NET[name]
    x = tf(img.convert("RGB")).unsqueeze(0).to(DEVICE)
    probs, feat, cam = _gradcam(model, x, feat_mod, cam_mod, kind)
    if method != "gradcam" and supports(model):
        _, _, rel = attribute(model, x, method, target=int(probs.argmax()))
        cam = upsample(rel)
    return probs, feat, cam


def upsample(rel):
    cam = cv2.resize(rel.astype(np.float32), (224, 224), interpolation=cv2.INTER_CUBIC).clip(0)
    return cam / (cam.max() + 1e-8)


def _gradcam(model, x, feat_mod, cam_mod, kind):
    store = {}

    def keep(t):
        if not t.requires_grad:
            t.requires_grad_(True)
        t.retain_grad()
        store["a"] = t

    h1 = feat_mod.register_forward_pre_hook(lambda m, i: store.__setitem__("f", i[0].detach()))
    h2 = (cam_mod.register_forward_hook(lambda m, i, o: keep(o)) if kind == "map"
          else cam_mod.register_forward_pre_hook(lambda m, i: keep(i[0])))
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        cls = int(logits.argmax(1))
        logits[0, cls].backward()
    finally:
        h1.remove(); h2.remove()
    a, g = store["a"].detach().float(), store["a"].grad.float()
    if kind == "map":                                   # (1, C, H, W)
        cam = (g.mean((2, 3), keepdim=True) * a).sum(1)[0]
    else:                                               # (1, 1 + H*W, C): drop CLS
        keep = getattr(model, "patch_index", None)          # skip register tokens if any
        a, g = (a[:, 1:], g[:, 1:]) if keep is None else (a[:, keep], g[:, keep])
        side = int(a.shape[1] ** 0.5)
        cam = (g.mean(1, keepdim=True) * a).sum(2).reshape(side, side)
    probs = torch.softmax(logits.detach().float(), 1)[0].cpu().numpy()
    return probs, store["f"].float().cpu().numpy().reshape(1, -1), upsample(torch.relu(cam).cpu().numpy())


@torch.no_grad()
def predict_batch(name, images: list[Image.Image], batch=32):
    """Many images, no Grad-CAM: (softmax probs (n, N), features (n, d))."""
    model, tf, feat_mod, _, _ = NET[name]
    probs, feats = [], []
    hook = feat_mod.register_forward_pre_hook(lambda m, i: feats.append(i[0].float().cpu()))
    try:
        for s in range(0, len(images), batch):
            x = torch.stack([tf(im.convert("RGB")) for im in images[s:s + batch]]).to(DEVICE)
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
                probs.append(torch.softmax(model(x).float(), 1).cpu())
    finally:
        hook.remove()
    return torch.cat(probs).numpy(), torch.cat(feats).numpy()


def overlay(img224, cam):
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    w = 0.6 * cam[..., None]
    return np.uint8(img224 * (1 - w) + heat * w)
