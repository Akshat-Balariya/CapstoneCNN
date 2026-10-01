"""Compare every trained model on the identical test split.

Reads the *_preds.npz dumps written by train_vit.py and eval_cnn.py, builds the
results table, and runs McNemar's test on each pair.

Why McNemar and not a two-proportion z-test: both models are scored on the same
677 images, so their errors are paired. McNemar conditions on the images the two
models disagree about and throws away the ones they both get right or both get
wrong -- which is where the actual evidence lives. An unpaired test ignores that
and is badly underpowered here.

    python compare_models.py
"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path

import numpy as np

import prepare_data as pdata

MODELS = Path("models")


def mcnemar_exact(b, c):
    """Two-sided exact McNemar. b, c = the two discordant counts.

    Under H0 each discordant case is a coin flip, so b ~ Binomial(b+c, 0.5).
    Exact rather than chi-square because the counts here are small (<25).
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def load(stem, label):
    p = MODELS / f"{stem}_preds.npz"
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=True)
    return {"label": label, "y_pred": d["y_pred"], "y_true": d["y_true"],
            "classes": [str(c) for c in d["class_names"]]}


def metrics(m):
    y_pred, y_true, cn = m["y_pred"], m["y_true"], m["classes"]
    species_of = np.array([pdata.split_label(c)[0] for c in cn])
    healthy_of = np.array([pdata.is_healthy(c) for c in cn])
    th, ph = healthy_of[y_true], healthy_of[y_pred]
    return {
        "class_acc": (y_pred == y_true).mean(),
        "species_acc": (species_of[y_pred] == species_of[y_true]).mean(),
        "binary_acc": (th == ph).mean(),
        "missed": int((~th & ph).sum()), "n_dis": int((~th).sum()),
        "alarms": int((th & ~ph).sum()), "n_hea": int(th.sum()),
        "correct": y_pred == y_true,
        "bin_correct": th == ph,
        "missed_mask": (~th & ph),
    }


def main():
    wanted = [
        ("cnn_leaf", "CNN from scratch"),
        ("vit_b16_scratch_fit", "ViT-B/16 scratch (15ep)"),
        ("vit_b16_scratch40_fit", "ViT-B/16 scratch (40ep)"),
        ("vit_b16_probe_fit", "ViT-B/16 linear probe"),
        ("vit_b16_ft8_fit", "ViT-B/16 fine-tune (8ep)"),
        ("vit_b16_finetune_fit", "ViT-B/16 fine-tune (15ep)"),
        ("vit_b16_finetune_center", "ViT-B/16 fine-tune (centre crop)"),
        ("bitplane_vit_p8_fold", "Bit-plane ViT (linear head)"),
        ("bitplane_vit_p8_fold_e30", "Bit-plane ViT 30ep (linear head)"),
        ("qsvm_lda10_r2", "Bit-plane ViT + QSVM (LDA-10)"),
        ("qsvm_pca12_r2", "Bit-plane ViT + QSVM (PCA-12)"),
        ("qsvm_pca12_r2_e30", "Bit-plane ViT 30ep + QSVM (PCA-12)"),
    ]
    models = [m for m in (load(s, l) for s, l in wanted) if m]
    if not models:
        raise SystemExit("no *_preds.npz found in models/ - run the training first")

    n_test = len(models[0]["y_true"])
    for m in models:
        assert np.array_equal(m["y_true"], models[0]["y_true"]), \
            f"{m['label']} was scored on a different split - not comparable"
    print(f"all {len(models)} models scored on the identical {n_test}-image test split\n")

    stats = {m["label"]: metrics(m) for m in models}

    print(f"{'model':34s} {'class':>7s} {'species':>8s} {'binary':>7s} "
          f"{'missed':>8s} {'alarms':>8s}")
    print("-" * 78)
    for m in models:
        s = stats[m["label"]]
        print(f"{m['label']:34s} {s['class_acc']*100:6.2f}% {s['species_acc']*100:7.2f}% "
              f"{s['binary_acc']*100:6.2f}% {s['missed']:4d}/{s['n_dis']:<3d} "
              f"{s['alarms']:4d}/{s['n_hea']:<3d}")

    # ------------------------------------------------------- paired testing --
    base = "CNN from scratch"
    if base in stats:
        print(f"\nMcNemar vs {base} (exact, two-sided)")
        print(f"{'comparison':34s} {'metric':>8s} {'b':>4s} {'c':>4s} {'p':>8s}   verdict")
        print("-" * 82)
        for m in models:
            if m["label"] == base:
                continue
            for metric, key in (("class", "correct"), ("binary", "bin_correct")):
                a, b_ = stats[base][key], stats[m["label"]][key]
                b = int((a & ~b_).sum())    # CNN right, other wrong
                c = int((~a & b_).sum())    # CNN wrong, other right
                p = mcnemar_exact(b, c)
                sig = "significant" if p < 0.05 else "not significant"
                print(f"{m['label']:34s} {metric:>8s} {b:4d} {c:4d} {p:8.4f}   {sig}")

    # results JSONs carry timing / params
    print("\nrun details")
    for f in sorted(MODELS.glob("*_results.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if "params_trainable" not in r:         # qsvm results: no network params
            continue
        print(f"  {f.stem:38s} {r['params_trainable']/1e6:6.1f}M trainable  "
              f"{r['minutes']:5.1f} min  best epoch {r['best_epoch']}")


if __name__ == "__main__":
    main()
