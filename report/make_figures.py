"""Generate every figure and the statistics used in the Phase-II report.

    python report/make_figures.py

Reads only what the training scripts already wrote to models/ and the image
cache in data/, so it never retrains anything. Writes PNGs and stats.json to
report/figures/.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import prepare_data as pdata  # noqa: E402

OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ROOT / "models"

# validated categorical slots (dataviz reference palette, light mode)
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 11, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})
stats: dict = {}


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
samples, class_names, _ = pdata.load_sources(ROOT / "data" / "leafdata_320")
targets = [y for _, y in samples]
tr_i, va_i, te_i = pdata.stratified_indices(targets, 0.15, 0.15, seed=42)
cnt = Counter(targets)
split_of = {}
for name, idx in (("train", tr_i), ("val", va_i), ("test", te_i)):
    for i in idx:
        split_of.setdefault(targets[i], Counter())[name] += 1
stats["dataset"] = {
    "n_images": len(samples), "n_classes": len(class_names),
    "split": {"train": len(tr_i), "val": len(va_i), "test": len(te_i)},
    "per_class": [{"class": c, "total": cnt[i], **split_of[i]} for i, c in enumerate(class_names)],
}

# sample grid: one healthy + one diseased leaf for six species
species_pairs = ["Mango", "Guava", "Lemon", "Pomegranate", "Jamun", "Arjun"]
fig, axes = plt.subplots(2, 6, figsize=(12, 4.4))
for j, sp in enumerate(species_pairs):
    for r, cond in enumerate(("healthy", "diseased")):
        ci = class_names.index(f"{sp}___{cond}")
        path = next(p for p, y in samples if y == ci)
        ax = axes[r, j]
        ax.imshow(Image.open(path).convert("RGB").resize((240, 240)))
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{sp}\n{cond}" if r == 0 else cond, fontsize=10, color=INK)
save(fig, "fig_samples.png")

# --------------------------------------------------------------------------- #
# bit-plane decomposition of one leaf
# --------------------------------------------------------------------------- #
leaf_path = next(p for p, y in samples if y == class_names.index("Pomegranate___diseased"))
rgb = np.asarray(Image.open(leaf_path).convert("RGB").resize((224, 224)))
g = rgb[..., 1]
fig, axes = plt.subplots(2, 5, figsize=(12, 5.2))
axes[0, 0].imshow(rgb); axes[0, 0].set_title("input (RGB, 8-bit)", fontsize=10)
axes[1, 0].imshow(g, cmap="gray", vmin=0, vmax=255); axes[1, 0].set_title("green channel", fontsize=10)
for n, k in enumerate(range(7, -1, -1)):
    ax = axes[n // 4, 1 + n % 4]
    ax.imshow((g >> k) & 1, cmap="gray", vmin=0, vmax=1)
    tag = " (MSB)" if k == 7 else " (LSB)" if k == 0 else ""
    ax.set_title(f"bit plane {k}{tag}\nweight 2^{k} = {2**k}", fontsize=10)
for ax in axes.flat:
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
save(fig, "fig_bitplanes.png")


# --------------------------------------------------------------------------- #
# block diagrams
# --------------------------------------------------------------------------- #
def box(ax, x, y, w, h, text, fc="#eef4fc", ec=BLUE, fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=INK, weight="bold" if bold else "normal", wrap=True)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.3))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


# overall system architecture
fig, ax = canvas(13, 6.2)
Q = dict(fc="#f1effb", ec=VIOLET)
C = dict(fc="#eaf7f1", ec=AQUA)
ax.text(0.2, 5.85, "Stage 0 - data layer", fontsize=11, weight="bold", color=INK2)
box(ax, 0.2, 4.6, 2.3, 1.0, "LeafData\n4,502 JPEGs\n6000x4000 px")
box(ax, 3.0, 4.6, 2.6, 1.0, "prepare_data.py\nlabel = Species___condition\n320 px cache (6.81 GB -> 98 MB)")
box(ax, 6.1, 4.6, 2.9, 1.0, "stratified split (seed 42)\ntrain 3,148 / val 677 / test 677")
box(ax, 9.5, 4.6, 3.3, 1.0, "augment (train only)\nresize 224, crop, flips,\nrotation 15 deg, colour jitter")
for x0, x1 in ((2.5, 3.0), (5.6, 6.1), (9.0, 9.5)):
    arrow(ax, x0, 5.1, x1, 5.1)

ax.text(0.2, 3.95, "Stage 1 - bit-plane Vision Transformer (GPU)", fontsize=11, weight="bold", color=INK2)
box(ax, 0.2, 2.6, 2.3, 1.0, "uint8 RGB\n3 x 224 x 224", **C)
box(ax, 3.0, 2.6, 2.6, 1.0, "BitPlaneSplit\n24 binary planes\n(3 channels x 8 bits)", **C)
box(ax, 6.1, 2.6, 2.9, 1.0, "ViT-B/16 encoder\n24-ch patch embedding\n12 layers, 196 tokens + CLS", **C)
box(ax, 9.5, 2.6, 1.5, 1.0, "linear head\n22 classes", **C)
box(ax, 11.3, 2.6, 1.5, 1.0, "768-d CLS\nfeatures", fc="#fff4e5", ec=ORANGE)
arrow(ax, 12.0, 4.6, 1.35, 3.6)
for x0, x1 in ((2.5, 3.0), (5.6, 6.1), (9.0, 9.5)):
    arrow(ax, x0, 3.1, x1, 3.1)
ax.annotate("", xy=(12.05, 3.6), xytext=(7.55, 3.6),
            arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.3, connectionstyle="arc3,rad=-0.12"))

ax.text(0.2, 1.95, "Stage 2 - quantum-kernel SVM (Qiskit statevector simulator)", fontsize=11,
        weight="bold", color=INK2)
box(ax, 0.2, 0.5, 2.3, 1.0, "standardise\n+ PCA 768 -> 12\n+ scale to [0, b*pi]", **Q)
box(ax, 3.0, 0.5, 2.6, 1.0, "ZZ feature map\n12 qubits, reps 2\nlinear entanglement", **Q)
box(ax, 6.1, 0.5, 2.9, 1.0, "fidelity kernel\nK(x,x') = |<phi(x)|phi(x')>|^2\n3,148 x 3,148 Gram matrix", **Q)
box(ax, 9.5, 0.5, 1.5, 1.0, "SVC\nprecomputed\nkernel", **Q)
box(ax, 11.3, 0.5, 1.5, 1.0, "prediction\nspecies +\nhealth", fc="#fff4e5", ec=ORANGE, bold=True)
arrow(ax, 12.05, 2.6, 1.35, 1.5)
for x0, x1 in ((2.5, 3.0), (5.6, 6.1), (9.0, 9.5), (11.0, 11.3)):
    arrow(ax, x0, 1.0, x1, 1.0)
save(fig, "fig_architecture.png")

# bit-plane ViT internals
fig, ax = canvas(13.2, 3.6)
items = [
    (0.1, 1.6, "Input image\n224 x 224 x 3\n(uint8)", C),
    (2.0, 1.6, "Bit-plane split\nb_ck = (v_c >> k) & 1\n24 x 224 x 224", C),
    (4.1, 1.6, "Patch embedding\nConv 24 -> 768\n16 x 16, stride 16", C),
    (6.2, 1.6, "+ CLS token\n+ position emb.\n197 x 768", C),
    (8.3, 1.6, "Transformer encoder\n12 x (MHSA 12 heads\n+ MLP 3072) + LN", C),
    (10.6, 1.6, "CLS output\n768-d", dict(fc="#fff4e5", ec=ORANGE)),
]
items = [(i * 2.1 + 0.1, y, t, st) for i, (_, y, t, st) in enumerate(items)]
for x, y, t, st in items:
    box(ax, x, y, 1.8 if x < 10 else 1.6, 1.3, t, fs=9.5, **st)
for i in range(5):
    arrow(ax, i * 2.1 + 1.9, 2.25, (i + 1) * 2.1 + 0.1, 2.25)
box(ax, 10.6, 0.1, 1.6, 0.9, "Linear head\n22 logits", fs=9.5, **C)
box(ax, 12.35, 1.6, 0.6, 1.3, "to\nQSVM", fs=9, fc="#f1effb", ec=VIOLET)
arrow(ax, 11.4, 1.6, 11.4, 1.0)
arrow(ax, 12.2, 2.25, 12.35, 2.25)
ax.text(4.1, 0.55, "Folded init: W'_ck = W_c * 2^k / (255 * std_c),  b' = b - sum_c W_c * mean_c / std_c\n"
        "-> at step 0 the 24-plane model equals the ImageNet RGB ViT exactly",
        fontsize=9.5, color=INK2, va="center")
save(fig, "fig_bitplane_vit.png")

# ZZ feature map circuit (small instance for readability)
try:
    from qiskit.circuit.library import zz_feature_map
    circ = zz_feature_map(4, reps=1, entanglement="linear").decompose()
    try:
        f = circ.draw("mpl", fold=-1, style={"fontsize": 9})
        f.savefig(OUT / "fig_zz_circuit.png", dpi=200, bbox_inches="tight"); plt.close(f)
        print("wrote fig_zz_circuit.png")
    except Exception as e:  # pylatexenc missing etc.
        print("mpl circuit draw failed:", e)
        txt = str(circ.draw("text", fold=-1))
        lines = txt.splitlines()
        fig = plt.figure(figsize=(0.075 * max(map(len, lines)), 0.22 * len(lines) + 0.4))
        fig.text(0.01, 0.98, txt, family="Consolas", fontsize=8, va="top")
        save(fig, "fig_zz_circuit.png")
except Exception as e:
    print("circuit skipped:", e)

# --------------------------------------------------------------------------- #
# training curves (bit-plane ViT, 30 epochs)
# --------------------------------------------------------------------------- #
rows = []
for line in (MODELS / "bitplane_train_e30.log").read_text(encoding="utf-8-sig").splitlines():
    m = re.match(r"epoch\s+(\d+)/\d+\s+train ([\d.]+)/\s*([\d.]+)%\s+val\s+([\d.]+)%", line)
    if m:
        rows.append(tuple(map(float, m.groups())))
ep, tl, ta, va = map(np.array, zip(*rows))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
a1.plot(ep, ta, color=BLUE, lw=2, label="train")
a1.plot(ep, va, color=ORANGE, lw=2, label="validation")
b = int(np.argmax(va))
a1.plot(ep[b], va[b], "o", ms=8, color=ORANGE, mec="white", mew=2)
a1.annotate(f"best val {va[b]:.2f}% (epoch {int(ep[b])})", (ep[b], va[b]), xytext=(-150, -40),
            textcoords="offset points", fontsize=9.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
a1.set_xlabel("epoch"); a1.set_ylabel("accuracy (%)"); a1.set_title("Accuracy", color=INK)
a1.legend(frameon=False, loc="lower right")
a2.plot(ep, tl, color=BLUE, lw=2)
a2.set_xlabel("epoch"); a2.set_ylabel("cross-entropy (label smoothing 0.1)")
a2.set_title("Training loss", color=INK)
save(fig, "fig_training_curves.png")
stats["bitplane_curve"] = {"epochs": len(ep), "best_val": float(va[b]), "best_epoch": int(ep[b]),
                           "final_train_acc": float(ta[-1])}

# --------------------------------------------------------------------------- #
# learned bit-plane importance
# --------------------------------------------------------------------------- #
try:
    import torch
    from torchvision.models import ViT_B_16_Weights, vit_b_16
    sd = torch.load(MODELS / "bitplane_vit_p8_fold_e30.pt", map_location="cpu",
                    weights_only=False)["model_state"]
    w_tr = sd["vit.conv_proj.weight"].float()                       # (768, 24, 16, 16)
    w0 = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1).conv_proj.weight.detach()
    std = torch.tensor([0.229, 0.224, 0.225])
    ratio = np.zeros((3, 8)); rel = np.zeros((3, 8))
    for c in range(3):
        for k in range(8):
            init = w0[:, c] * (2.0 ** k) / (255.0 * std[c])
            ratio[c, k] = (w_tr[:, c * 8 + k].norm() / init.norm()).item()
            rel[c, k] = (w_tr[:, c * 8 + k].norm() / w_tr[:, c * 8 + 7].norm()).item()
    fig, ax = plt.subplots(figsize=(8, 3.9))
    ax.plot(range(8), [2.0 ** (k - 7) for k in range(8)], "--", color=INK2, lw=1.5,
            label="at initialisation (= RGB, weight 2^k / 2^7)")
    for c, (name, col) in enumerate((("red", ORANGE), ("green", AQUA), ("blue", BLUE))):
        ax.plot(range(8), rel[c], "-o", color=col, lw=2, ms=7, mec="white", mew=1.5,
                label=f"after fine-tuning, {name} channel")
    ax.set_yscale("log")
    ax.set_xticks(range(8), [f"{k}\n(LSB)" if k == 0 else f"{k}\n(MSB)" if k == 7 else str(k)
                             for k in range(8)])
    ax.set_xlabel("bit plane k"); ax.set_ylabel("weight norm relative to MSB (log)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "fig_plane_importance.png")
    stats["plane_ratio"] = ratio.round(3).tolist(); stats["plane_rel_msb"] = rel.round(4).tolist()
except Exception as e:
    print("plane importance skipped:", e)

# --------------------------------------------------------------------------- #
# QSVM bandwidth sweep
# --------------------------------------------------------------------------- #
sweep = []
for line in (MODELS / "qsvm_pca12_e30.log").read_text(encoding="utf-8-sig").splitlines():
    m = re.match(r"\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)$", line)
    if m:
        sweep.append(tuple(map(float, m.groups())))
bw, off, bc, vacc, secs = map(np.array, zip(*sweep))
stats["sweep"] = [dict(bandwidth=a, offdiag=b_, C=c, val=d, secs=e) for a, b_, c, d, e in sweep]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
a1.plot(bw, off, "-o", color=VIOLET, lw=2, ms=8, mec="white", mew=1.5)
a1.set_yscale("log"); a1.set_xlabel("bandwidth b (feature scale = b * pi)")
a1.set_ylabel("mean off-diagonal kernel value"); a1.set_title("Kernel concentration", color=INK)
a2.plot(bw, vacc, "-o", color=BLUE, lw=2, ms=8, mec="white", mew=1.5)
a2.plot(bw[0], vacc[0], "o", ms=11, color=ORANGE, mec="white", mew=2)
a2.annotate(f"selected b = {bw[0]:g}, C = {bc[0]:g}\nval {vacc[0]:.2f}%", (bw[0], vacc[0]),
            xytext=(30, -35), textcoords="offset points", fontsize=9.5, color=INK)
a2.set_xlabel("bandwidth b"); a2.set_ylabel("validation accuracy (%)")
a2.set_title("QSVM validation accuracy", color=INK)
save(fig, "fig_bandwidth_sweep.png")

# --------------------------------------------------------------------------- #
# kernel matrices on a class-sorted validation subset
# --------------------------------------------------------------------------- #
try:
    from qiskit.circuit.library import zz_feature_map
    from qiskit_machine_learning.kernels import FidelityStatevectorKernel
    from qsvm import reduce as qreduce
    d = np.load(MODELS / "bitplane_vit_p8_fold_e30_features.npz", allow_pickle=True)
    Xtr, (Xva,) = qreduce(d["X_train"], d["y_train"], [d["X_val"]], "pca", 12)
    yva = d["y_val"]
    pick = np.concatenate([np.where(yva == c)[0][:8] for c in range(len(class_names))])
    Xs = Xva[pick]
    kern = FidelityStatevectorKernel(feature_map=zz_feature_map(12, reps=2, entanglement="linear"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, b_ in zip(axes, (0.05, 1.0)):
        K = kern.evaluate(Xs * b_ * np.pi)
        im = ax.imshow(K, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"bandwidth {b_:g}: mean off-diagonal "
                     f"{(K.sum() - np.trace(K)) / (K.size - len(K)):.3f}", color=INK, fontsize=10.5)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_xlabel("validation images, grouped by class (8 per class)")
    fig.colorbar(im, ax=axes, fraction=0.025, label="kernel value K(x, x')")
    save(fig, "fig_kernel_matrix.png")
except Exception as e:
    print("kernel matrix skipped:", e)

# --------------------------------------------------------------------------- #
# test-set comparison and paired tests (ViT family only)
# --------------------------------------------------------------------------- #
def load(stem):
    z = np.load(MODELS / f"{stem}_preds.npz", allow_pickle=True)
    return z["y_pred"], z["y_true"]


species_of = np.array([pdata.split_label(c)[0] for c in class_names])
healthy_of = np.array([pdata.is_healthy(c) for c in class_names])
runs = [
    ("vit_b16_scratch_fit", "ViT-B/16 from scratch, 15 ep"),
    ("vit_b16_scratch40_fit", "ViT-B/16 from scratch, 40 ep"),
    ("vit_b16_probe_fit", "ViT-B/16 linear probe"),
    ("vit_b16_ft8_fit", "ViT-B/16 fine-tune, 8 ep"),
    ("vit_b16_finetune_fit", "ViT-B/16 fine-tune, 15 ep"),
    ("vit_b16_finetune_center", "ViT-B/16 fine-tune, centre crop"),
    ("bitplane_vit_p8_fold", "Bit-plane ViT, 15 ep"),
    ("bitplane_vit_p8_fold_e30", "Bit-plane ViT, 30 ep"),
    ("qsvm_lda10_r2", "Bit-plane ViT 15 ep + QSVM (LDA-10)"),
    ("qsvm_pca12_r2", "Bit-plane ViT 15 ep + QSVM (PCA-12)"),
    ("qsvm_pca12_r2_e30", "Bit-plane ViT 30 ep + QSVM (PCA-12)"),
]
res, preds = [], {}
for stem, label in runs:
    yp, yt = load(stem)
    preds[stem] = (yp, yt)
    th, ph = healthy_of[yt], healthy_of[yp]
    res.append(dict(stem=stem, label=label, class_acc=float((yp == yt).mean()),
                    species_acc=float((species_of[yp] == species_of[yt]).mean()),
                    binary_acc=float((th == ph).mean()), missed=int((~th & ph).sum()),
                    alarms=int((th & ~ph).sum())))
    rj = MODELS / f"{stem}_results.json"
    if rj.exists():
        r = json.loads(rj.read_text(encoding="utf-8"))
        res[-1].update({k: r[k] for k in ("minutes", "best_epoch", "params_trainable", "best_val_acc",
                                          "val_acc", "n_support") if k in r})
stats["results"] = res
rbf = json.loads((MODELS / "qsvm_pca12_r2_e30_results.json").read_text())["rbf_reference"]
stats["rbf_e30"] = rbf


def mcnemar(a_ok, b_ok):
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    n, k = b + c, min(b, c)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return b, c, p


pairs = [
    ("vit_b16_finetune_fit", "bitplane_vit_p8_fold_e30"),
    ("bitplane_vit_p8_fold_e30", "qsvm_pca12_r2_e30"),
    ("vit_b16_finetune_fit", "qsvm_pca12_r2_e30"),
    ("vit_b16_scratch40_fit", "bitplane_vit_p8_fold_e30"),
    ("vit_b16_probe_fit", "bitplane_vit_p8_fold_e30"),
    ("bitplane_vit_p8_fold", "bitplane_vit_p8_fold_e30"),
]
lab = dict(runs)
mc = []
for a, b_ in pairs:
    (pa, yt), (pb, _) = preds[a], preds[b_]
    for metric in ("class", "binary"):
        if metric == "class":
            ok_a, ok_b = pa == yt, pb == yt
        else:
            ok_a = healthy_of[pa] == healthy_of[yt]; ok_b = healthy_of[pb] == healthy_of[yt]
        bb, cc, p = mcnemar(ok_a, ok_b)
        mc.append(dict(a=lab[a], b=lab[b_], metric=metric, a_only=bb, b_only=cc, p=p))
stats["mcnemar"] = mc

# bar chart of class accuracy
show = ["vit_b16_scratch40_fit", "vit_b16_probe_fit", "vit_b16_finetune_fit",
        "bitplane_vit_p8_fold_e30", "qsvm_pca12_r2_e30"]
short = {"vit_b16_scratch40_fit": "RGB ViT\nscratch 40 ep", "vit_b16_probe_fit": "RGB ViT\nlinear probe",
         "vit_b16_finetune_fit": "RGB ViT\nfine-tune", "bitplane_vit_p8_fold_e30": "Bit-plane ViT\n30 ep",
         "qsvm_pca12_r2_e30": "Bit-plane ViT\n+ QSVM"}
rmap = {r["stem"]: r for r in res}
fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(show)); wdt = 0.36
for off_, key, col, name in ((-wdt / 2 - 0.01, "class_acc", BLUE, "22-class accuracy"),
                             (wdt / 2 + 0.01, "binary_acc", AQUA, "healthy vs diseased")):
    vals = [rmap[s][key] * 100 for s in show]
    ax.bar(x + off_, vals, wdt, color=col, label=name)
    for xi, v in zip(x + off_, vals):
        ax.text(xi, v + 0.4, f"{v:.1f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(x, [short[s] for s in show]); ax.set_ylim(80, 101)
ax.set_ylabel("test accuracy (%)"); ax.legend(frameon=False, ncol=2, loc="upper left")
ax.grid(axis="x", visible=False)
save(fig, "fig_accuracy_comparison.png")

# confusion matrix + per-class recall, QSVM (30-ep features)
yp, yt = preds["qsvm_pca12_r2_e30"]
n = len(class_names)
cm = np.zeros((n, n), int)
for t, p in zip(yt, yp):
    cm[t, p] += 1
fig, ax = plt.subplots(figsize=(9.5, 8.5))
ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
for i in range(n):
    for j in range(n):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] / cm[i].sum() > 0.5 else INK)
names = [c.replace("___", " - ").replace("_", " ") for c in class_names]
ax.set_xticks(range(n), names, rotation=90, fontsize=8); ax.set_yticks(range(n), names, fontsize=8)
ax.set_xlabel("predicted class"); ax.set_ylabel("true class"); ax.grid(False)
save(fig, "fig_confusion_qsvm.png")

recall = {}
for stem in ("bitplane_vit_p8_fold_e30", "qsvm_pca12_r2_e30", "vit_b16_finetune_fit"):
    p_, t_ = preds[stem]
    recall[stem] = [float((p_[t_ == c] == c).mean()) for c in range(n)]
stats["per_class_recall"] = {"classes": class_names, **recall}

# --------------------------------------------------------------------------- #
# "screenshots": console output rendered as terminal images
# --------------------------------------------------------------------------- #
def terminal(lines, name, title):
    w = max(len(l) for l in lines)
    fig = plt.figure(figsize=(0.083 * w + 0.6, 0.2 * len(lines) + 0.7))
    fig.patch.set_facecolor("#1e1e1e")
    fig.text(0.012, 0.985, title, family="Consolas", fontsize=9, color="#9cdcfe", va="top")
    fig.text(0.012, 0.985 - 0.32 / (0.2 * len(lines) + 0.7), "\n".join(lines), family="Consolas",
             fontsize=9, color="#d4d4d4", va="top", linespacing=1.25)
    fig.savefig(OUT / name, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", name)


log = (MODELS / "bitplane_train_e30.log").read_text(encoding="utf-8-sig").splitlines()
terminal(log[:40], "shot_train_log.png", "PS CapstoneCNN> python train_bitplane_vit.py --epochs 30 --tag e30")
qlog = (MODELS / "qsvm_pca12_e30.log").read_text(encoding="utf-8-sig").splitlines()
terminal([l for l in qlog if l.strip() or True][:40], "shot_qsvm_log.png",
         "PS CapstoneCNN> python qsvm.py --qubits 12 --reduce pca "
         "--features models/bitplane_vit_p8_fold_e30_features.npz --tag e30")
cmp_lines = [f"{'model':38s} {'class':>7s} {'species':>8s} {'binary':>7s} {'missed':>7s} {'alarms':>7s}",
             "-" * 80]
for r in res:
    cmp_lines.append(f"{r['label']:38s} {r['class_acc']*100:6.2f}% {r['species_acc']*100:7.2f}% "
                     f"{r['binary_acc']*100:6.2f}% {r['missed']:4d}/335 {r['alarms']:4d}/342")
terminal(cmp_lines, "shot_compare.png", "PS CapstoneCNN> python compare_models.py   (ViT family, 677 test images)")

(OUT / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print("wrote stats.json")
