"""Evaluation report for the two final ViT-Mamba models (+ their QSVM heads).

    python report/mamba_report.py            # ~30-40 min on an 8 GB laptop GPU

Models (robust bit-plane ViT-Mamba, top 4 bit planes, 16 px patches at stride 8):
  best validation   plain sampling                 best mean(val clean, val random bg)
  best real-world   balanced x2 sampling + dropout best accuracy on unseen real-photo backgrounds

Sections, all on the held-out test split (677 images) unless stated:
  training/test   per-epoch training curves; accuracy on train / val / test and on every
                  background condition (original, flat dark, unseen patterns, real photos)
  ROC             one-vs-rest per class, micro and macro average, and healthy-vs-diseased;
                  original and real-photo backgrounds; network softmax and QSVM decision scores
  confusion       22-class confusion matrices (original and real photos), QSVM on original
  embeddings      UMAP in 2-D (figure) and 3-D (report page) of the raw pixels ("before"), the
                  768-d features the classifier sees, and the 22 class probabilities ("after")
  cluster validity ("CV score") silhouette, Calinski-Harabasz and Davies-Bouldin of the true
                  classes in each space; k-means (k = 22) agreement with the classes (ARI, NMI,
                  purity); 5-fold cross-validated accuracy of a linear classifier
  Grad-CAM        Grad-CAM (last block) next to Chefer et al. relevance (attribution.py), on
                  example leaves with the original and a real-photo background
  localization    share of heat inside the leaf mask, pointing game (peak on the leaf), IoU of
                  the hottest region with the leaf, and the deletion faithfulness test

Writes report/mamba_report/*.png and data.json (numbers + 3-D UMAP coordinates).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODELS = {"best_val": ("Best validation", "ViT-Mamba robust 4-bit stride 8",
                       "bitplane_vit_mamba_robust_p4_s8"),
          "best_real": ("Best real-world", "ViT-Mamba robust 4-bit stride 8 balanced + dropout",
                        "bitplane_vit_mamba_robust_p4_s8_bal_r2_do0.1")}
os.environ["MODEL_ZOO_ONLY"] = "|".join(m[1] for m in MODELS.values())

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import umap
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, auc, calinski_harabasz_score, confusion_matrix,
                             davies_bouldin_score, normalized_mutual_info_score, roc_curve,
                             silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

import model_zoo as Z
import prepare_data as pdata
from leaf_segment import BACKDROP
from train_cvt_bgrand import CACHE, test_conditions

OUT = ROOT / "report" / "mamba_report"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
COL = {"best_val": "#4a3aa7", "best_real": "#1baf7a"}
N, SHORT = Z.N, Z.SHORT
SPECIES = np.array([pdata.split_label(c)[0] for c in Z.class_names])
HEALTHY = Z.HEALTHY
t_start = time.time()


def log(*a):
    print(f"[{(time.time() - t_start) / 60:5.1f} min]", *a, flush=True)


def pil(arr):
    return [Image.fromarray(a) for a in arr]


# --------------------------------------------------------------------------- data
data = {s: (np.load(CACHE / f"{s}_images.npy"), np.load(CACHE / f"{s}_labels.npy"))
        for s in ("train", "val", "test")}
X_test, y = data["test"]
conds = test_conditions()                      # original, flat dark, patterns, real photos, backdrop
assert np.array_equal(conds["original"], X_test)
REAL = "real photos (unseen)"
sam_masks = np.load(CACHE / "test_masks_sam.npy")      # leaf masks of the original photos
comp_masks = np.load(CACHE / "test_masks.npy")         # masks used to paste leaves on new backgrounds
report = {"models": {k: {"label": m[0], "network": m[1]} for k, m in MODELS.items()},
          "classes": SHORT, "n_test": int(len(y))}


def summary(pred, truth):
    p_h, t_h = HEALTHY[pred], HEALTHY[truth]
    return {"class_acc": float((pred == truth).mean()),
            "species_acc": float((SPECIES[pred] == SPECIES[truth]).mean()),
            "binary_acc": float((p_h == t_h).mean()),
            "missed_diseased": int((~t_h & p_h).sum()), "n_diseased": int((~t_h).sum()),
            "false_alarms": int((t_h & ~p_h).sum()), "n_healthy": int(t_h.sum())}


# --------------------------------------------------------------------------- predictions
P, F, Q = {}, {}, {}           # probs / features / QSVM (pred, scores) per model and condition
for key, (_, net, _) in MODELS.items():
    P[key], F[key], Q[key] = {}, {}, {}
    for split in ("train", "val"):
        P[key][split], F[key][split] = Z.predict_batch(net, pil(data[split][0]), batch=24)
    for cond, imgs in conds.items():
        P[key][cond], F[key][cond] = Z.predict_batch(net, pil(imgs), batch=24)
    head = Z.qsvm(f"{net} + QSVM")
    for cond in ("original", REAL, "patterns (unseen)"):
        pred, scores, _ = head.predict(F[key][cond])
        Q[key][cond] = (np.asarray(pred), np.asarray(scores))
    log("predictions", key)

# --------------------------------------------------------------------------- 1. training / test
tt = {}
for key, (label, net, stem) in MODELS.items():
    res = json.loads((ROOT / "models" / f"{stem}_results.json").read_text(encoding="utf-8"))
    acc = {"train (clean)": summary(P[key]["train"].argmax(1), data["train"][1]),
           "val (clean)": summary(P[key]["val"].argmax(1), data["val"][1])}
    for cond in conds:
        acc[f"test: {cond}"] = summary(P[key][cond].argmax(1), y)
    for cond, (pred, _) in Q[key].items():
        acc[f"test + QSVM: {cond}"] = summary(pred, y)
    tt[key] = {"history": res["history"], "best_epoch": res.get("best_epoch"),
               "recipe": res.get("recipe"), "accuracy": acc}
report["training_test"] = tt

fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
for key, (label, _, _) in MODELS.items():
    h = tt[key]["history"]
    ep = [e["epoch"] for e in h]
    axes[0].plot(ep, [e["train_acc"] * 100 for e in h], "--", color=COL[key], label=f"{label}: train")
    axes[0].plot(ep, [e["val_acc"] * 100 for e in h], "-", color=COL[key], label=f"{label}: val")
    axes[1].plot(ep, [e["val_random_bg_acc"] * 100 for e in h], color=COL[key], label=label)
    axes[2].plot(ep, [e["train_ce"] for e in h], color=COL[key], label=f"{label}: cross-entropy")
    axes[2].plot(ep, [e["train_kl"] for e in h], ":", color=COL[key], label=f"{label}: consistency KL")
    b = tt[key]["best_epoch"]
    if b:
        axes[0].axvline(b, color=COL[key], lw=0.8, alpha=0.5)
for ax, t, yl in zip(axes, ("Train vs validation accuracy (vertical line: saved epoch)",
                            "Validation accuracy on random backgrounds", "Training losses"),
                     ("accuracy (%)", "accuracy (%)", "loss")):
    ax.set(title=t, xlabel="epoch", ylabel=yl); ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT / "training_curves.png", dpi=180); plt.close(fig)

rows = ["train (clean)", "val (clean)", "test: original", "test: flat dark (seen style)",
        "test: patterns (unseen)", f"test: {REAL}", "test + QSVM: original", f"test + QSVM: {REAL}"]
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(rows))
for i, key in enumerate(MODELS):
    ax.bar(x + (i - 0.5) * 0.38, [tt[key]["accuracy"][r]["class_acc"] * 100 for r in rows], 0.36,
           color=COL[key], label=MODELS[key][0])
    for xi, r in zip(x, rows):
        v = tt[key]["accuracy"][r]["class_acc"] * 100
        ax.text(xi + (i - 0.5) * 0.38, v + 0.8, f"{v:.1f}", ha="center", fontsize=7.5)
ax.set_xticks(x, [r.replace("test: ", "test\n").replace("test + QSVM: ", "QSVM\n") for r in rows], fontsize=8.5)
ax.set(ylim=(0, 108), ylabel="22-class accuracy (%)", title="Training, validation and test accuracy")
ax.legend(frameon=False); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "train_test_accuracy.png", dpi=180); plt.close(fig)
log("training/test done")

# --------------------------------------------------------------------------- 2. ROC
Y = label_binarize(y, classes=np.arange(N))


def roc_set(scores):
    """Per-class, micro and macro one-vs-rest ROC + healthy-vs-diseased ROC."""
    per = {}
    for c in range(N):
        fpr, tpr, _ = roc_curve(Y[:, c], scores[:, c])
        per[c] = (fpr, tpr, auc(fpr, tpr))
    fpr_mi, tpr_mi, _ = roc_curve(Y.ravel(), scores.ravel())
    grid = np.linspace(0, 1, 201)
    tpr_ma = np.mean([np.interp(grid, f, t) for f, t, _ in per.values()], 0)
    return {"per_class": per, "micro": (fpr_mi, tpr_mi, auc(fpr_mi, tpr_mi)),
            "macro": (grid, tpr_ma, auc(grid, tpr_ma))}


def binary_roc(p_diseased):
    fpr, tpr, _ = roc_curve(~HEALTHY[y], p_diseased)
    return fpr, tpr, auc(fpr, tpr)


roc_auc = {}
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
for r, key in enumerate(MODELS):
    roc_auc[key] = {}
    for c, cond in enumerate(("original", REAL)):
        ax = axes[r, c]
        s = roc_set(P[key][cond])
        for f, t, _ in s["per_class"].values():
            ax.plot(f, t, color=COL[key], lw=0.6, alpha=0.25)
        ax.plot(*s["micro"][:2], color="k", lw=2, label=f"micro-average AUC {s['micro'][2]:.4f}")
        ax.plot(*s["macro"][:2], color=COL[key], lw=2, label=f"macro-average AUC {s['macro'][2]:.4f}")
        qs = roc_set(Q[key][cond][1])
        ax.plot(*qs["micro"][:2], "--", color="#d4a017", lw=1.6, label=f"QSVM micro AUC {qs['micro'][2]:.4f}")
        ax.plot([0, 1], [0, 1], ":", color="grey", lw=1)
        ax.set(title=f"{MODELS[key][0]}: {cond} (faint: each of 22 classes)", xlabel="false positive rate",
               ylabel="true positive rate"); ax.legend(frameon=False, loc="lower right", fontsize=9)
        ax.grid(alpha=0.3)
        roc_auc[key][cond] = {"micro": s["micro"][2], "macro": s["macro"][2],
                              "per_class": {SHORT[k]: v[2] for k, v in s["per_class"].items()},
                              "qsvm_micro": qs["micro"][2], "qsvm_macro": qs["macro"][2]}
    ax = axes[r, 2]
    for cond, ls in (("original", "-"), (REAL, "--")):
        f, t, a = binary_roc(P[key][cond][:, ~HEALTHY].sum(1))
        ax.plot(f, t, ls, color=COL[key], lw=2, label=f"{cond}: AUC {a:.4f}")
        roc_auc[key][cond]["healthy_vs_diseased"] = a
    ax.plot([0, 1], [0, 1], ":", color="grey", lw=1)
    ax.set(title=f"{MODELS[key][0]}: diseased vs healthy (P(diseased) = sum of diseased classes)",
           xlabel="false positive rate (healthy called diseased)", ylabel="true positive rate")
    ax.legend(frameon=False, loc="lower right"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "roc.png", dpi=170); plt.close(fig)
report["roc_auc"] = roc_auc
log("ROC done")

# --------------------------------------------------------------------------- 3. confusion
fig, axes = plt.subplots(2, 3, figsize=(22, 14.5))
conf = {}
for r, key in enumerate(MODELS):
    conf[key] = {}
    panels = (("network, original", P[key]["original"].argmax(1)),
              (f"network, {REAL}", P[key][REAL].argmax(1)),
              ("QSVM, original", Q[key]["original"][0]))
    for c, (title, pred) in enumerate(panels):
        cm = confusion_matrix(y, pred, labels=np.arange(N))
        conf[key][title] = cm.tolist()
        cmn = cm / cm.sum(1, keepdims=True)
        ax = axes[r, c]
        ax.imshow(cmn, cmap="Greens", vmin=0, vmax=1)
        for i in range(N):
            for j in range(N):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                            color="white" if cmn[i, j] > 0.6 else "black")
        ax.set_xticks(range(N), SHORT, rotation=90, fontsize=6.5)
        ax.set_yticks(range(N), SHORT, fontsize=6.5)
        ax.set(title=f"{MODELS[key][0]}: {title} (acc {(pred == y).mean() * 100:.1f}%)",
               xlabel="predicted", ylabel="true")
fig.tight_layout(); fig.savefig(OUT / "confusion.png", dpi=150); plt.close(fig)
report["confusion"] = conf
log("confusion done")

# --------------------------------------------------------------------------- 4. embeddings
raw = np.stack([cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA) for im in X_test]).reshape(len(y), -1)
raw = StandardScaler().fit_transform(raw.astype(np.float32))
spaces = {"raw pixels (before)": raw}
for key in MODELS:
    spaces[f"{MODELS[key][0]}: features"] = StandardScaler().fit_transform(F[key]["original"])
    spaces[f"{MODELS[key][0]}: class probabilities (after)"] = P[key]["original"]
emb2, emb3 = {}, {}
for name, Xs in spaces.items():
    emb2[name] = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(Xs)
    emb3[name] = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(Xs)
log("UMAP done")
cmap = plt.get_cmap("tab20", N)
order = ["raw pixels (before)", f"{MODELS['best_val'][0]}: features",
         f"{MODELS['best_val'][0]}: class probabilities (after)", f"{MODELS['best_real'][0]}: features",
         f"{MODELS['best_real'][0]}: class probabilities (after)"]
fig, axes = plt.subplots(1, len(order), figsize=(5.2 * len(order), 5.2))
for ax, name in zip(axes, order):
    e = emb2[name]
    for c in range(N):
        m = y == c
        ax.scatter(e[m, 0], e[m, 1], s=7, color=cmap(c), marker="o" if HEALTHY[c] else "^", label=SHORT[c])
    ax.set_title(name, fontsize=11); ax.set_xticks([]); ax.set_yticks([])
axes[-1].legend(fontsize=6.5, markerscale=1.6, frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
fig.suptitle("UMAP of the 677 test leaves before and after classification (circle = healthy, triangle = diseased)")
fig.tight_layout(); fig.savefig(OUT / "umap_2d.png", dpi=160, bbox_inches="tight"); plt.close(fig)
report["umap3d"] = {name: np.round(e, 3).tolist() for name, e in emb3.items()}
report["umap_labels"] = y.tolist()

# --------------------------------------------------------------------------- 5. cluster validity ("CV score")
cv = {}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, Xs in spaces.items():
    km = KMeans(n_clusters=N, n_init=10, random_state=42).fit_predict(Xs)
    purity = sum(np.bincount(y[km == k]).max() for k in np.unique(km)) / len(y)
    lin = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    cv[name] = {"silhouette_true": float(silhouette_score(Xs, y)),
                "calinski_harabasz_true": float(calinski_harabasz_score(Xs, y)),
                "davies_bouldin_true": float(davies_bouldin_score(Xs, y)),
                "kmeans_silhouette": float(silhouette_score(Xs, km)),
                "kmeans_ari": float(adjusted_rand_score(y, km)),
                "kmeans_nmi": float(normalized_mutual_info_score(y, km)),
                "kmeans_purity": float(purity),
                "cv5_linear_acc_mean": float(np.mean(s := cross_val_score(lin, Xs, y, cv=skf))),
                "cv5_linear_acc_std": float(np.std(s))}
    log("cluster validity", name, {k: round(v, 3) for k, v in cv[name].items()})
report["cluster_validity"] = cv

names = list(cv)
metrics = [("silhouette_true", "Silhouette (true classes) (higher = better)"), ("calinski_harabasz_true", "Calinski–Harabasz (higher = better)"),
           ("davies_bouldin_true", "Davies–Bouldin (lower = better)"), ("kmeans_ari", "k-means ARI (higher = better)"),
           ("kmeans_nmi", "k-means NMI (higher = better)"), ("cv5_linear_acc_mean", "5-fold CV accuracy (higher = better)")]
fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4.6))
bar_cols = ["#999999", COL["best_val"], "#a99be0", COL["best_real"], "#8ee0c0"]
for ax, (m, t) in zip(axes, metrics):
    vals = [cv[n][m] for n in names]
    ax.bar(range(len(names)), vals, color=bar_cols)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.2f}" if v < 100 else f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(len(names)), [n.replace(": ", ":\n").replace(" (", "\n(") for n in names],
                  rotation=90, fontsize=7.5)
    ax.set_title(t, fontsize=10); ax.grid(axis="y", alpha=0.3)
fig.suptitle("Cluster validity of the test leaves in each representation")
fig.tight_layout(); fig.savefig(OUT / "cluster_validity.png", dpi=170, bbox_inches="tight"); plt.close(fig)
log("cluster validity done")

# --------------------------------------------------------------------------- 6. Grad-CAM examples
show = [int(np.flatnonzero(y == Z.class_names.index(f"{sp}___diseased"))[0])
        for sp in ("Mango", "Guava", "Arjun", "Jamun", "Pomegranate", "Lemon")]
cols = [(k, m) for k in MODELS for m in ("gradcam", "chefer")]
fig, axes = plt.subplots(2 * len(show), 1 + len(cols), figsize=(2.4 * (1 + len(cols)), 2.45 * 2 * len(show)))
for i, k in enumerate(show):
    for j, (cond, img) in enumerate((("original", X_test[k]), ("real-photo background", conds[REAL][k]))):
        r = 2 * i + j
        axes[r, 0].imshow(img)
        axes[r, 0].set_title(f"{SHORT[y[k]]}\n{cond}", fontsize=8.5)
        for c, (key, meth) in enumerate(cols, 1):
            probs, _, cam = Z.run_network(MODELS[key][1], Image.fromarray(img), meth)
            axes[r, c].imshow(Z.overlay(img, cam))
            ok = "(correct)" if probs.argmax() == y[k] else "-> " + SHORT[int(probs.argmax())]
            axes[r, c].set_title(f"{MODELS[key][0]}\n{'Grad-CAM' if meth == 'gradcam' else 'Chefer et al.'} {ok}",
                                 fontsize=8)
for a in axes.flat:
    a.axis("off")
fig.tight_layout(); fig.savefig(OUT / "gradcam_examples.png", dpi=130); plt.close(fig)
log("Grad-CAM examples done")

# --------------------------------------------------------------------------- 7. localization
G, PS = 27, 224 / 27       # stride-8 grid for patch ranking in the deletion test


def loc_stats(cam, mask):
    inside = float(cam[mask].sum() / (cam.sum() + 1e-8))
    peak = bool(mask.flat[int(cam.argmax())])
    k = max(1, int(mask.sum()))                       # hottest region of the same size as the leaf
    thr = np.partition(cam.ravel(), -k)[-k]
    hot = cam >= thr
    iou = float((hot & mask).sum() / ((hot | mask).sum() + 1e-8))
    return inside, peak, iou


loc = {}
for key, (label, net, _) in MODELS.items():
    loc[key] = {}
    for cond, imgs, masks, meth, idx in (
            ("original", X_test, sam_masks, "gradcam", range(len(y))),
            (REAL, conds[REAL], comp_masks, "gradcam", range(len(y))),
            ("original", X_test, sam_masks, "chefer", range(0, len(y), 4)),
            (REAL, conds[REAL], comp_masks, "chefer", range(0, len(y), 4))):
        st = [loc_stats(Z.run_network(net, Image.fromarray(imgs[k]), meth)[2], masks[k]) for k in idx]
        loc[key][f"{meth} | {cond}"] = {"heat_inside_leaf": float(np.mean([s[0] for s in st])),
                                        "pointing_game": float(np.mean([s[1] for s in st])),
                                        "iou_hottest_region": float(np.mean([s[2] for s in st])),
                                        "n_images": len(st), "leaf_area": float(masks.mean())}
        log("localization", key, meth, cond, {k2: round(v, 3) for k2, v in loc[key][f"{meth} | {cond}"].items()})

# deletion test (original photos, every 6th test image): blur patches in heatmap order
FRACS = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0])
blur = np.stack([cv2.GaussianBlur(im, (0, 0), 12) for im in X_test])
rng = np.random.default_rng(42)
dele = {}
for key, (label, net, _) in MODELS.items():
    curves = {m: [] for m in ("gradcam", "chefer", "random")}
    for k in range(0, len(y), 6):
        img = Image.fromarray(X_test[k])
        cams = {m: Z.run_network(net, img, m)[2] for m in ("gradcam", "chefer")}
        probs0 = Z.run_network(net, img, "gradcam")[0]
        cls = int(probs0.argmax())
        cells = 16                                    # 14 x 14 cells of 16 px for deletion
        orders = {m: np.argsort(-c.reshape(14, cells, 14, cells).mean((1, 3)).ravel(), kind="stable")
                  for m, c in cams.items()}
        orders["random"] = rng.permutation(196)
        batch = []
        for m, o in orders.items():
            for f in FRACS:
                out = X_test[k].copy()
                for p in o[:int(round(f * 196))]:
                    r_, c_ = divmod(int(p), 14)
                    out[r_ * 16:(r_ + 1) * 16, c_ * 16:(c_ + 1) * 16] = blur[k, r_ * 16:(r_ + 1) * 16, c_ * 16:(c_ + 1) * 16]
                batch.append(out)
        pr, _ = Z.predict_batch(net, pil(np.stack(batch)), batch=24)
        pr = pr[:, cls] / probs0[cls]
        for i, m in enumerate(orders):
            curves[m].append(pr[i * len(FRACS):(i + 1) * len(FRACS)])
    dele[key] = {m: {"curve": np.mean(c, 0).round(4).tolist(),
                     "auc": float(np.trapezoid(np.mean(c, 0), FRACS))} for m, c in curves.items()}
    log("deletion", key, {m: round(v["auc"], 3) for m, v in dele[key].items()})
report["localization"] = loc
report["deletion"] = {"fractions": FRACS.tolist(), "models": dele}

fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
keys_loc = ["gradcam | original", "chefer | original", f"gradcam | {REAL}", f"chefer | {REAL}"]
for ax, (m, t) in zip(axes[:2], (("heat_inside_leaf", "Share of heat inside the leaf"),
                                 ("pointing_game", "Pointing game: peak on the leaf"))):
    x = np.arange(len(keys_loc))
    for i, key in enumerate(MODELS):
        ax.bar(x + (i - 0.5) * 0.38, [loc[key][kl][m] * 100 for kl in keys_loc], 0.36, color=COL[key],
               label=MODELS[key][0])
    if m == "heat_inside_leaf":
        ax.axhline(sam_masks.mean() * 100, ls="--", color="k", lw=1, label="leaf area (chance)")
    ax.set_xticks(x, [kl.replace("gradcam", "Grad-CAM").replace("chefer", "Chefer").replace(" | ", "\n")
                      for kl in keys_loc], fontsize=8.5)
    ax.set(title=t, ylabel="%"); ax.legend(frameon=False, fontsize=8.5); ax.grid(axis="y", alpha=0.3)
ax = axes[2]
for key in MODELS:
    for m, ls in (("chefer", "-"), ("gradcam", "--"), ("random", ":")):
        ax.plot(FRACS * 100, dele[key][m]["curve"], ls, color=COL[key],
                label=f"{MODELS[key][0]}: {m} (AUC {dele[key][m]['auc']:.2f})")
ax.set(title="Deletion test: most-relevant patches blurred first (lower = more faithful)",
       xlabel="% of image blurred", ylabel="p(predicted class) / original")
ax.legend(frameon=False, fontsize=7.5); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "localization.png", dpi=170); plt.close(fig)

(OUT / "data.json").write_text(json.dumps(report), encoding="utf-8")
log("wrote", OUT)
