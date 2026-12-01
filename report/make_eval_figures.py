"""Evaluation figures for every final model on the shared 677-image test split.

    python report/make_eval_figures.py

ROC curves, confusion matrices, train/val curves, train/val/test scores, 3-D UMAP
before and after classification, Grad-CAM, weakly supervised localisation, the
ViT + Mamba ablation and paired McNemar tests. Nothing is trained here: it only
loads the checkpoints in models/. Writes to report/figures_eval/.
"""

from __future__ import annotations

import json
import re
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import torch
import umap
from PIL import Image
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.metrics import auc, precision_recall_fscore_support, roc_curve, silhouette_score
from torch.utils.data import DataLoader, Subset

import prepare_data as pdata
from eval_cnn import PlantDiseaseCNN
from hybrid_mamba import build_from_ckpt
from qsvm_head import QSVMHead
from train_bitplane_vit import build_transforms as bit_transforms
from train_cvt import CvT
from train_vit import build_model, build_transforms as rgb_transforms

OUT = ROOT / "report" / "figures_eval"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ROOT / "models"
DEVICE = torch.device("cuda")

# networks: name -> checkpoint stem; QSVMs: name -> (network that makes the features, joblib stem)
NETWORKS = {"CNN": "best_leaf", "CvT-13": "cvt13_finetune_fit", "ViT-B/16": "vit_b16_finetune_fit",
            "Bit-plane ViT": "bitplane_vit_p8_fold_e30", "ViT-Mamba": "bitplane_vit_mamba",
            "ViT + attn blocks": "bitplane_vit_attn"}
QSVMS = {"Bit-plane ViT + QSVM": ("Bit-plane ViT", "qsvm_pca12_r2_e30"),
         "ViT-Mamba + QSVM": ("ViT-Mamba", "qsvm_pca12_r2_mamba"),
         "ViT + attn blocks + QSVM": ("ViT + attn blocks", "qsvm_pca12_r2_attn")}
SAVED_PREDS = {**NETWORKS, "CNN": "cnn_leaf", **{k: v[1] for k, v in QSVMS.items()}}
ALL = list(NETWORKS) + list(QSVMS)
# the main figures; the attention-block control appears in the ablation, table and tests
MAIN = ["CNN", "CvT-13", "ViT-B/16", "Bit-plane ViT", "Bit-plane ViT + QSVM",
        "ViT-Mamba", "ViT-Mamba + QSVM"]
CAM_MODELS = ["CNN", "CvT-13", "ViT-B/16", "Bit-plane ViT", "ViT-Mamba"]
COLORS = {"CNN": "#2a78d6", "CvT-13": "#eb6834", "ViT-B/16": "#1baf7a", "Bit-plane ViT": "#4a3aa7",
          "Bit-plane ViT + QSVM": "#c03a6b", "ViT-Mamba": "#d4a017", "ViT-Mamba + QSVM": "#7a5800",
          "ViT + attn blocks": "#8a8a8a", "ViT + attn blocks + QSVM": "#444444"}

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "figure.facecolor": "white"})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name, flush=True)


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# --------------------------------------------------------------------------- data
samples, class_names, _ = pdata.load_sources(ROOT / "data" / "leafdata_320")
tr_i, va_i, te_i = pdata.stratified_indices([y for _, y in samples], 0.15, 0.15, seed=42)
SPLITS = {"train": tr_i, "val": va_i, "test": te_i}
N = len(class_names)
SHORT = [c.replace("___", " - ").replace("_", " ") for c in class_names]
healthy = np.array([pdata.is_healthy(c) for c in class_names])
species_of = np.array([pdata.split_label(c)[0] for c in class_names])
y_test = np.array([samples[i][1] for i in te_i])


# --------------------------------------------------------------------------- models
def ckpt(stem):
    return torch.load(MODELS / f"{stem}.pt", map_location="cpu", weights_only=False)


def load_models():
    """name -> (model, eval transform, module whose input is the feature vector,
                (Grad-CAM module, hook kind))."""
    out = {}
    ck = ckpt("best_leaf")
    cnn = PlantDiseaseCNN(N, width=ck["width"], dropout=ck["dropout"])
    cnn.load_state_dict(ck["model_state"])
    out["CNN"] = (cnn, rgb_transforms(224, "fit", False), cnn.classifier[6],
                  (cnn.features[4].block[5], "map"))

    cvt = CvT(N)
    cvt.load_state_dict(ckpt(NETWORKS["CvT-13"])["model_state"])
    out["CvT-13"] = (cvt, rgb_transforms(224, "fit", False), cvt.net.classifier,
                     (cvt.net.cvt.encoder.stages[2].layers[-1].layernorm_before, "tokens"))

    vit = build_model(N, pretrained=False)
    vit.load_state_dict(ckpt(NETWORKS["ViT-B/16"])["model_state"])
    # input of the last mixing block: the last place patch tokens can still reach CLS
    out["ViT-B/16"] = (vit, rgb_transforms(224, "fit", False), vit.heads,
                       (vit.encoder.layers[-1], "tokens"))

    for name in ("Bit-plane ViT", "ViT-Mamba", "ViT + attn blocks"):
        m = build_from_ckpt(ckpt(NETWORKS[name]), N)
        out[name] = (m, bit_transforms(224, False), m.vit.heads, (m.vit.encoder.layers[-1], "tokens"))
    for m, *_ in out.values():
        m.to(DEVICE).eval()
    return out


MODEL = load_models()


@torch.no_grad()
def run(name, indices):
    model, tf, feat_mod, _ = MODEL[name]
    ds = pdata.FlatImageDataset(samples, class_names, tf)
    feats = []
    hook = feat_mod.register_forward_pre_hook(lambda m, inp: feats.append(inp[0].float().cpu()))
    logits, labels = [], []
    for x, y in DataLoader(Subset(ds, indices), batch_size=32, num_workers=0):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits.append(model(x.to(DEVICE)).float().cpu())
        labels.append(y)
    hook.remove()
    return torch.softmax(torch.cat(logits), 1).numpy(), torch.cat(feats).numpy(), torch.cat(labels).numpy()


# --------------------------------------------------------------------------- inference
score, pred, feat, split_acc, net_feats = {}, {}, {}, {}, {}
for name in NETWORKS:
    split_acc[name], net_feats[name] = {}, {}
    for split, idx in SPLITS.items():
        prob, f, yy = run(name, idx)
        net_feats[name][split] = f
        split_acc[name][split] = float((prob.argmax(1) == yy).mean())
        if split == "test":
            assert np.array_equal(yy, y_test)
            score[name], pred[name], feat[name] = prob, prob.argmax(1), f
    print(name, {k: round(v * 100, 2) for k, v in split_acc[name].items()}, flush=True)

for name, (base, stem) in QSVMS.items():
    head = QSVMHead(MODELS / f"{stem}_model.joblib")
    split_acc[name] = {}
    for split, idx in SPLITS.items():
        p, s, k = head.predict(net_feats[base][split])
        split_acc[name][split] = float((p == np.array([samples[i][1] for i in idx])).mean())
        if split == "test":
            pred[name], score[name], feat[name] = p, s, k
    print(name, {k: round(v * 100, 2) for k, v in split_acc[name].items()}, flush=True)

for name, stem in SAVED_PREDS.items():
    s = np.load(MODELS / f"{stem}_preds.npz")["y_pred"]
    print(f"{name}: {int((s != pred[name]).sum())} predictions differ from the saved file", flush=True)

# --------------------------------------------------------------------------- ROC
onehot = np.eye(N)[y_test]
grid = np.linspace(0, 1, 2001)
diseased = ~healthy[y_test]
aucs = {}
for name in ALL:
    s = score[name]
    curves = [roc_curve(onehot[:, c], s[:, c])[:2] for c in range(N)]
    mean_tpr = np.mean([np.interp(grid, f, t) for f, t in curves], 0)
    mean_tpr[0] = 0
    if name in QSVMS:          # SVM scores are margins, not probabilities
        b = s[:, ~healthy].max(1) - s[:, healthy].max(1)
    else:
        b = s[:, ~healthy].sum(1)
    f, t, _ = roc_curve(diseased, b)
    aucs[name] = {"macro_ovr": float(np.mean([auc(f_, t_) for f_, t_ in curves])),
                  "healthy_vs_diseased": float(auc(f, t)), "_curves": (mean_tpr, f, t)}

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
for name in MAIN:
    mean_tpr, f, t = aucs[name]["_curves"]
    axes[0].plot(grid, mean_tpr, color=COLORS[name], lw=1.7,
                 label=f"{name} (AUC {aucs[name]['macro_ovr']:.4f})")
    axes[1].plot(f, t, color=COLORS[name], lw=1.7,
                 label=f"{name} (AUC {aucs[name]['healthy_vs_diseased']:.4f})")
for ax, title in zip(axes, ("22 classes, macro-average one-vs-rest", "Healthy vs diseased")):
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set(title=title, xlabel="false positive rate", ylabel="true positive rate",
           xlim=(-0.01, 1), ylim=(0, 1.01))
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    zoom = ax.inset_axes([0.2, 0.5, 0.42, 0.42])
    for line in ax.lines[:-1]:
        zoom.plot(line.get_xdata(), line.get_ydata(), color=line.get_color(), lw=1.3)
    zoom.set(xlim=(0, 0.1), ylim=(0.85, 1.005), title="zoom")
    zoom.tick_params(labelsize=8)
save(fig, "roc_curves.png")

fig, axes = plt.subplots(2, 4, figsize=(19, 9.5))
for ax, name in zip(axes.flat, MAIN):
    for c in range(N):
        f, t, _ = roc_curve(onehot[:, c], score[name][:, c])
        ax.plot(f, t, lw=1, color=plt.cm.turbo(c / (N - 1)), label=SHORT[c])
    ax.set(title=name, xlabel="false positive rate", ylabel="true positive rate",
           xlim=(-0.005, 0.2), ylim=(0.6, 1.005))
axes.flat[-1].axis("off")
axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center", ncol=2,
                     fontsize=8, frameon=False)
fig.suptitle("Per-class ROC curves (zoomed to the top-left corner)")
fig.tight_layout()
save(fig, "roc_per_class.png")


# --------------------------------------------------------------------------- confusion
def confusion(truth, guess, n):
    m = np.zeros((n, n), int)
    np.add.at(m, (truth, guess), 1)
    return m


for name in ALL:
    cm = confusion(y_test, pred[name], N)
    fig, ax = plt.subplots(figsize=(9.5, 8.5))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i, j in zip(*np.nonzero(cm)):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
    ax.set_xticks(range(N), SHORT, rotation=90, fontsize=8)
    ax.set_yticks(range(N), SHORT, fontsize=8)
    ax.set(xlabel="predicted class", ylabel="true class",
           title=f"{name}: test accuracy {split_acc[name]['test']*100:.2f}%")
    save(fig, f"confusion_{slug(name)}.png")

fig, axes = plt.subplots(1, len(MAIN), figsize=(3.2 * len(MAIN), 3.4))
for ax, name in zip(axes, MAIN):
    cm = confusion((~healthy[y_test]).astype(int), (~healthy[pred[name]]).astype(int), 2)
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if i == j else "black")
    ax.set_xticks([0, 1], ["healthy", "diseased"])
    ax.set_yticks([0, 1], ["healthy", "diseased"])
    ax.set_title(name, fontsize=10)
    ax.set_xlabel("predicted")
axes[0].set_ylabel("true")
fig.tight_layout()
save(fig, "confusion_healthy_vs_diseased.png")

# --------------------------------------------------------------------------- curves
history = {}
nb = json.loads((ROOT / "plant_disease_cnn.ipynb").read_text(encoding="utf-8"))
text = "".join("".join(o.get("text", "")) for c in nb["cells"] for o in c.get("outputs", []))
rows = re.findall(r"epoch\s+(\d+)/\d+\s+train [\d.]+/\s*([\d.]+)%\s+val [\d.]+/\s*([\d.]+)%", text)
history["CNN"] = [(int(e), float(t), float(v)) for e, t, v in rows]
for name in ("CvT-13", "ViT-B/16", "Bit-plane ViT", "ViT-Mamba", "ViT + attn blocks"):
    h = json.loads((MODELS / f"{NETWORKS[name]}_results.json").read_text())["history"]
    history[name] = [(r["epoch"], r["train_acc"] * 100, r["val_acc"] * 100) for r in h]

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for ax, (name, h) in zip(axes.flat, history.items()):
    ep, tr, va = map(np.array, zip(*h))
    ax.plot(ep, tr, color="#2a78d6", lw=1.8, label="train (augmented)")
    ax.plot(ep, va, color="#eb6834", lw=1.8, label="validation")
    ax.axhline(split_acc[name]["test"] * 100, ls="--", color="black", lw=1,
               label=f"test, best checkpoint: {split_acc[name]['test']*100:.2f}%")
    ax.set(title=name, xlabel="epoch", ylabel="accuracy (%)", ylim=(0, 102))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
fig.tight_layout()
save(fig, "training_curves.png")

fig, ax = plt.subplots(figsize=(14, 4.6))
x = np.arange(len(MAIN))
for k, (split, color) in enumerate((("train", "#2a78d6"), ("val", "#1baf7a"), ("test", "#eb6834"))):
    vals = [split_acc[n][split] * 100 for n in MAIN]
    ax.bar(x + (k - 1) * 0.26, vals, 0.25, color=color, label=split)
    for xi, v in zip(x + (k - 1) * 0.26, vals):
        ax.text(xi, v + 0.2, f"{v:.1f}", ha="center", fontsize=8.5)
ax.set_xticks(x, [n.replace(" + ", "\n+ ") for n in MAIN])
ax.set(ylim=(85, 102), ylabel="accuracy (%), no augmentation")
ax.legend(frameon=False, ncol=3, loc="upper left")
save(fig, "train_val_test_scores.png")

# --------------------------------------------------------------------------- ablation
ablation = ["Bit-plane ViT", "ViT + attn blocks", "ViT-Mamba"]
fig, ax = plt.subplots(figsize=(10, 4.4))
x = np.arange(len(ablation))
for k, (suffix, lab, color) in enumerate((("", "linear head", "#4a3aa7"),
                                          (" + QSVM", "quantum-kernel SVM", "#c03a6b"))):
    vals = [split_acc[a + suffix]["test"] * 100 for a in ablation]
    ax.bar(x + (k - 0.5) * 0.38, vals, 0.36, color=color, label=lab)
    for xi, v in zip(x + (k - 0.5) * 0.38, vals):
        ax.text(xi, v + 0.2, f"{v:.2f}", ha="center", fontsize=9.5)
params = [sum(p.numel() for p in MODEL[a][0].parameters()) / 1e6 for a in ablation]
ax.set_xticks(x, [f"{a}\n{p:.1f}M params" for a, p in zip(ablation, params)])
ax.set(ylim=(85, 100), ylabel="22-class test accuracy (%)",
       title="Ablation: what the inserted blocks add (same split, recipe and insertion points)")
ax.legend(frameon=False, ncol=2, loc="upper left")
save(fig, "ablation_mamba.png")


# --------------------------------------------------------------------------- McNemar
def mcnemar(a_ok, b_ok):
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    n, k = b + c, min(b, c)
    return b, c, 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


tests = []
for a, b_ in (("ViT-Mamba", "Bit-plane ViT"), ("ViT-Mamba", "ViT + attn blocks"),
              ("ViT-Mamba + QSVM", "Bit-plane ViT + QSVM"), ("ViT-Mamba + QSVM", "ViT + attn blocks + QSVM"),
              ("ViT-Mamba + QSVM", "ViT-Mamba"), ("ViT-Mamba", "ViT-B/16"), ("ViT-Mamba", "CvT-13")):
    for metric in ("class", "healthy/diseased"):
        if metric == "class":
            oa, ob = pred[a] == y_test, pred[b_] == y_test
        else:
            oa, ob = healthy[pred[a]] == healthy[y_test], healthy[pred[b_]] == healthy[y_test]
        only_a, only_b, p = mcnemar(oa, ob)
        tests.append({"a": a, "b": b_, "metric": metric, "a_only_right": only_a,
                      "b_only_right": only_b, "p": p})
        print(f"McNemar {a} vs {b_} [{metric}]: {only_a} vs {only_b}, p {p:.4f}", flush=True)

# --------------------------------------------------------------------------- UMAP 3-D
raw = np.stack([np.asarray(Image.open(samples[i][0]).convert("RGB").resize((64, 64)),
                           np.float32).ravel() / 255 for i in te_i])
spaces = {"Before: raw pixels": PCA(50, random_state=42).fit_transform(raw)}
spaces.update({f"After: {n}": feat[n] for n in MAIN})
emb, sil = {}, {}
for title, f in spaces.items():
    emb[title] = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.15,
                           random_state=42).fit_transform(f)
    sil[title] = float(silhouette_score(f, y_test))
    print("umap", title, "silhouette", round(sil[title], 3), flush=True)
for n in ALL:
    if n not in MAIN:
        sil[f"After: {n}"] = float(silhouette_score(feat[n], y_test))

species = sorted(set(species_of))
palette = [matplotlib.colors.to_hex(plt.cm.tab20(i)) for i in (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3)]
fig = plt.figure(figsize=(20, 11))
for k, (title, e) in enumerate(emb.items()):
    ax = fig.add_subplot(2, 4, k + 1, projection="3d")
    for color, sp in zip(palette, species):
        for is_h, marker in ((True, "o"), (False, "^")):
            m = (species_of[y_test] == sp) & (healthy[y_test] == is_h)
            if m.any():
                ax.scatter(*e[m].T, s=8, c=color, marker=marker,
                           label=f"{sp.replace('_', ' ')} {'healthy' if is_h else 'diseased'}")
    ax.set_title(f"{title}\nsilhouette {sil[title]:.2f}", fontsize=11)
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=9, markerscale=1.8)
fig.suptitle("3-D UMAP of the 677 test images (circle = healthy, triangle = diseased)")
fig.subplots_adjust(bottom=0.12, wspace=0.02, hspace=0.12)
save(fig, "umap_3d.png")

fig = make_subplots(2, 4, specs=[[{"type": "scene"}] * 4] * 2, subplot_titles=list(emb),
                    horizontal_spacing=0.01, vertical_spacing=0.06)
for k, (title, e) in enumerate(emb.items()):
    for c in range(N):
        m = y_test == c
        fig.add_trace(go.Scatter3d(
            x=e[m, 0], y=e[m, 1], z=e[m, 2], mode="markers", name=SHORT[c], legendgroup=SHORT[c],
            showlegend=k == 0, hovertext=SHORT[c], hoverinfo="text",
            marker=dict(size=2.6, color=palette[species.index(species_of[c])],
                        symbol="circle" if healthy[c] else "diamond")), k // 4 + 1, k % 4 + 1)
fig.update_layout(height=900, title="3-D UMAP, test set: before and after classification",
                  margin=dict(l=0, r=0, b=0))
fig.write_html(OUT / "umap_3d_interactive.html", include_plotlyjs=True)
print("wrote umap_3d_interactive.html", flush=True)


# --------------------------------------------------------------------------- Grad-CAM
def grad_cam(name, index):
    """Return (heat-map in [0, 1] at 224 x 224, predicted class)."""
    model, tf, _, (module, kind) = MODEL[name]
    x = tf(Image.open(samples[index][0]).convert("RGB")).unsqueeze(0).to(DEVICE)
    store = {}

    def keep(t):
        if not t.requires_grad:
            t.requires_grad_(True)
        t.retain_grad()
        store["a"] = t

    if kind == "map":
        hook = module.register_forward_hook(lambda m, i, o: keep(o))
    else:
        hook = module.register_forward_pre_hook(lambda m, i: keep(i[0]))
    model.zero_grad(set_to_none=True)
    logits = model(x)
    cls = int(logits.argmax(1))
    logits[0, cls].backward()
    hook.remove()
    a, g = store["a"].detach().float(), store["a"].grad.float()
    if kind == "map":                                   # (1, C, H, W)
        cam = (g.mean((2, 3), keepdim=True) * a).sum(1)[0]
    else:                                               # (1, 1 + H*W, C), drop CLS
        keep = getattr(model, "patch_index", None)          # skip register tokens if any
        a, g = (a[:, 1:], g[:, 1:]) if keep is None else (a[:, keep], g[:, keep])
        side = int(a.shape[1] ** 0.5)
        cam = (g.mean(1, keepdim=True) * a).sum(2).reshape(side, side)
    cam = torch.relu(cam).cpu().numpy()
    cam = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_CUBIC).clip(0)
    return cam / (cam.max() + 1e-8), cls


def image224(index):
    return np.asarray(Image.open(samples[index][0]).convert("RGB").resize((224, 224)))


def overlay(img, cam):
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    w = 0.6 * cam[..., None]
    return np.uint8(img * (1 - w) + heat * w)


# one diseased test leaf from each of six species (first in split order: not cherry-picked)
show = [next(i for i in te_i if class_names[samples[i][1]] == f"{sp}___diseased")
        for sp in ("Pomegranate", "Mango", "Guava", "Lemon", "Jamun", "Arjun")]
cols = len(CAM_MODELS) + 1
fig, axes = plt.subplots(len(show), cols, figsize=(2.5 * cols, 15.5))
for r, i in enumerate(show):
    img, truth = image224(i), samples[i][1]
    axes[r, 0].imshow(img)
    axes[r, 0].set_title(SHORT[truth], fontsize=10)
    for k, name in enumerate(CAM_MODELS, 1):
        cam, cls = grad_cam(name, i)
        axes[r, k].imshow(overlay(img, cam))
        ok = cls == truth
        axes[r, k].set_title(f"{name}\n{'correct' if ok else 'wrong: ' + SHORT[cls]}",
                             fontsize=9.5, color="black" if ok else "#b3261e")
for ax in axes.flat:
    ax.axis("off")
fig.suptitle("Grad-CAM for the predicted class (diseased test leaves)", y=0.995)
fig.tight_layout()
save(fig, "gradcam.png")


# --------------------------------------------------------------------------- localisation
def leaf_mask(img):
    """Leaf vs the dark backdrop: GrabCut, treating the 6 px border as background."""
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


def boxes(img, cam, thr=0.5):
    out = img.copy()
    contours, _ = cv2.findContours(np.uint8(cam >= thr) * 255, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if cv2.contourArea(c) >= 60:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(out, (x, y), (x + w, y + h), (255, 40, 40), 2)
    return out


cols = len(CAM_MODELS) + 2
fig, axes = plt.subplots(len(show), cols, figsize=(2.5 * cols, 15.5))
for r, i in enumerate(show):
    img = image224(i)
    axes[r, 0].imshow(img)
    axes[r, 0].set_title(SHORT[samples[i][1]], fontsize=10)
    outline = img.copy()
    cont, _ = cv2.findContours(np.uint8(leaf_mask(img)) * 255, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(outline, cont, -1, (255, 255, 0), 2)
    axes[r, 1].imshow(outline)
    axes[r, 1].set_title("leaf mask used for scoring", fontsize=9.5)
    for k, name in enumerate(CAM_MODELS, 2):
        axes[r, k].imshow(boxes(img, grad_cam(name, i)[0]))
        axes[r, k].set_title(name, fontsize=9.5)
for ax in axes.flat:
    ax.axis("off")
fig.suptitle("Weakly supervised localisation: boxes where Grad-CAM >= 50% of its peak", y=0.995)
fig.tight_layout()
save(fig, "localization.png")

diseased_test = [i for i in te_i if not healthy[samples[i][1]]]
masks = {i: leaf_mask(image224(i)) for i in diseased_test}
area = float(np.mean([m.mean() for m in masks.values()]))
loc = {}
for name in CAM_MODELS:
    energy, point = [], []
    for i in diseased_test:
        cam, _ = grad_cam(name, i)
        energy.append(float(cam[masks[i]].sum() / (cam.sum() + 1e-8)))
        point.append(bool(masks[i][np.unravel_index(cam.argmax(), cam.shape)]))
    loc[name] = {"heat_inside_leaf": float(np.mean(energy)), "peak_inside_leaf": float(np.mean(point))}
    print("localisation", name, loc[name], flush=True)

fig, ax = plt.subplots(figsize=(10.5, 4.2))
x = np.arange(len(CAM_MODELS))
for off, key, label, color in ((-0.19, "heat_inside_leaf", "share of heat on the leaf", "#2a78d6"),
                               (0.19, "peak_inside_leaf", "hottest pixel on the leaf", "#1baf7a")):
    vals = [loc[n][key] * 100 for n in CAM_MODELS]
    ax.bar(x + off, vals, 0.37, color=color, label=label)
    for xi, v in zip(x + off, vals):
        ax.text(xi, v + 1, f"{v:.0f}", ha="center", fontsize=9)
ax.axhline(area * 100, ls="--", color="black", lw=1, label=f"chance (leaf area, {area*100:.0f}%)")
ax.set_xticks(x, CAM_MODELS)
ax.set(ylim=(0, 125), ylabel="%", title=f"Localisation on {len(diseased_test)} diseased test images")
ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=9)
save(fig, "localization_scores.png")

# --------------------------------------------------------------------------- summary
summary = {}
for name in ALL:
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred[name], average="macro", zero_division=0)
    th, ph = healthy[y_test], healthy[pred[name]]
    summary[name] = {
        **{f"{k}_acc": v for k, v in split_acc[name].items()},
        "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f1),
        "species_acc": float((species_of[pred[name]] == species_of[y_test]).mean()),
        "healthy_diseased_acc": float((th == ph).mean()),
        "missed_disease": int((~th & ph).sum()), "false_alarms": int((th & ~ph).sum()),
        "macro_ovr_auc": aucs[name]["macro_ovr"], "healthy_vs_diseased_auc": aucs[name]["healthy_vs_diseased"],
        "silhouette": sil[f"After: {name}"],
        **loc.get(name, {}),
    }
    if name in NETWORKS:
        summary[name]["params_millions"] = sum(p.numel() for p in MODEL[name][0].parameters()) / 1e6
(OUT / "scores.json").write_text(json.dumps(
    {"models": summary, "mcnemar": tests, "umap_silhouette": sil, "leaf_area_chance": area},
    indent=2), encoding="utf-8")
keys = list(dict.fromkeys(k for s in summary.values() for k in s))
lines = ["model," + ",".join(keys)]
for name in ALL:
    lines.append(name + "," + ",".join(
        "" if k not in summary[name] else
        str(summary[name][k]) if isinstance(summary[name][k], int) else f"{summary[name][k]:.4f}"
        for k in keys))
(OUT / "scores.csv").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
