"""Bit-plane ViT with background randomisation, then a comparison of the hybrids.

    python train_cvt_bgrand.py --cache                 # once (images + leaf masks)
    python train_bitplane_bgrand.py                    # train, dump features
    python qsvm.py --qubits 12 --reduce pca --tag bgrand --features models/bitplane_vit_bgrand_features.npz
    python train_bitplane_bgrand.py --eval             # old vs new, head and QSVM

Same split, seed, learning rates, augmentation and 30 epochs as the plain
bit-plane ViT; backgrounds and test conditions are those of train_cvt_bgrand.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import prepare_data as pdata
from train_bitplane_vit import BitPlaneViT, build_transforms, extract
from train_cvt_bgrand import (CACHE, MODELS, OUT, P_REPLACE, composite, split,
                              test_conditions, training_background)
from train_vit import SEED, evaluate

STEM = "bitplane_vit_bgrand"


class LeafSet(Dataset):
    """uint8 images; mode 'train' (random background + augmentation), 'clean' or 'random'."""

    def __init__(self, name, mode):
        self.name, self.mode = name, mode
        self.labels = np.load(CACHE / f"{name}_labels.npy")
        self.images = self.masks = None
        self.tf = build_transforms(224, mode == "train")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        if self.images is None:
            self.images = np.load(CACHE / f"{self.name}_images.npy", mmap_mode="r")
            self.masks = np.load(CACHE / f"{self.name}_masks.npy", mmap_mode="r")
        img, mask = np.array(self.images[i]), np.array(self.masks[i])
        if self.mode == "train":
            rng = np.random.default_rng(int(torch.randint(0, 2**31, (1,))))
            if rng.random() < P_REPLACE:
                img = composite(img, mask, training_background(rng))
        elif self.mode == "random":
            img = composite(img, mask, training_background(np.random.default_rng(1000 + i)))
        return self.tf(Image.fromarray(img)), int(self.labels[i])


def train(epochs, batch, stem):
    torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    device, amp = torch.device("cuda"), torch.bfloat16
    _, class_names, _ = split()
    train_loader = DataLoader(LeafSet("train", "train"), batch_size=batch, shuffle=True,
                              drop_last=True, num_workers=6, pin_memory=True,
                              persistent_workers=True)
    plain = {k: DataLoader(LeafSet(k, "clean"), batch_size=batch) for k in ("train", "val", "test")}
    val_random = DataLoader(LeafSet("val", "random"), batch_size=batch)

    model = BitPlaneViT(len(class_names), 8, "fold").to(device)
    embed = list(model.vit.conv_proj.parameters())
    special = {id(p) for p in embed + model.head_params()}
    groups = [{"params": [p for p in model.parameters() if id(p) not in special], "lr": 2e-5},
              {"params": embed, "lr": 2e-4}, {"params": model.head_params(), "lr": 2e-4}]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], epochs=epochs,
        steps_per_epoch=len(train_loader), pct_start=0.25)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    ckpt = MODELS / f"{stem}.pt"
    history, best, best_val, best_epoch, t_start = [], 0.0, 0.0, 0, time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot = ok = seen = 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp):
                out = model(x); loss = criterion(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item() * len(y); ok += int((out.argmax(1) == y).sum()); seen += len(y)
        vc = evaluate(model, plain["val"], class_names, device, amp, True)["class_acc"]
        vr = evaluate(model, val_random, class_names, device, amp, True)["class_acc"]
        history.append({"epoch": epoch, "train_loss": tot / seen, "train_acc": ok / seen,
                        "val_acc": vc, "val_random_bg_acc": vr})
        flag = ""
        if (vc + vr) / 2 > best:                        # never selected on test
            best, best_val, best_epoch, flag = (vc + vr) / 2, vc, epoch, "  <- best, saved"
            torch.save({"model_state": model.state_dict(), "class_names": class_names,
                        "planes": 8, "plane_init": "fold", "img_size": 224,
                        "val_acc": vc, "epoch": epoch, "seed": SEED}, ckpt)
        print(f"epoch {epoch:2d}/{epochs}  train {ok/seen*100:5.2f}%  val {vc*100:5.2f}%  "
              f"val random-bg {vr*100:5.2f}%  {time.time()-t0:5.1f}s{flag}", flush=True)
    mins = (time.time() - t_start) / 60

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model_state"])
    te = evaluate(model, plain["test"], class_names, device, amp, True)
    feats = {}
    for name, loader in plain.items():              # clean, unaugmented, like the original
        feats[f"X_{name}"], feats[f"y_{name}"] = extract(model, loader, device, amp, True)
    np.savez(MODELS / f"{stem}_features.npz", class_names=np.array(class_names), **feats)
    np.savez(MODELS / f"{stem}_preds.npz", y_pred=te["y_pred"], y_true=te["y_true"],
             class_names=np.array(class_names))
    (MODELS / f"{stem}_results.json").write_text(json.dumps({
        "arch": "bitplane_vit_b_16", "planes": 8, "plane_init": "fold",
        "background_replace_prob": P_REPLACE, "epochs": epochs,
        "params_trainable": sum(p.numel() for p in model.parameters()),
        "minutes": mins, "best_val_acc": best_val, "best_epoch": best_epoch,
        "test": {k: v for k, v in te.items() if k not in ("y_pred", "y_true")},
        "history": history}, indent=2), encoding="utf-8")
    print(f"TEST (linear head) class {te['class_acc']*100:.2f}%  trained in {mins:.1f} min")


def evaluate_hybrids():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from compare_models import mcnemar_exact
    from predict import LeafPipeline

    _, class_names, _ = split()
    y = np.load(CACHE / "test_labels.npy")
    healthy = np.array([pdata.is_healthy(c) for c in class_names])
    conditions = test_conditions()
    runs = {"original training": ("bitplane_vit_p8_fold_e30", "qsvm_pca12_r2_e30"),
            "random backgrounds": (STEM, "qsvm_pca12_r2_bgrand")}
    results, clean = {}, {}
    for tag, (vit_stem, q_stem) in runs.items():
        pipe = LeafPipeline(MODELS / f"{vit_stem}.pt", MODELS / f"{q_stem}_model.joblib")
        for cond, imgs in conditions.items():
            head, quantum = [], []
            for s in range(0, len(imgs), 32):
                x = torch.from_numpy(imgs[s:s + 32].copy()).permute(0, 3, 1, 2).contiguous().cuda()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    f = pipe.vit.features(x)
                    head.append(pipe.vit.vit.heads(f).argmax(1).cpu().numpy())
                quantum.append(pipe.qsvm_predict(f.float().cpu().numpy())[0])
            for part, preds in (("Bit-plane ViT", head), ("Bit-plane ViT + QSVM", quantum)):
                p = np.concatenate(preds)
                th, ph = healthy[y], healthy[p]
                name = f"{part}, {tag}"
                results.setdefault(name, {})[cond] = {
                    "class_acc": float((p == y).mean()), "healthy_diseased_acc": float((th == ph).mean()),
                    "missed": int((~th & ph).sum()), "alarms": int((th & ~ph).sum())}
                if cond == "original":
                    clean[name] = p
                print(f"{name:42s} {cond:24s}", results[name][cond], flush=True)
        del pipe
        torch.cuda.empty_cache()

    for part in ("Bit-plane ViT", "Bit-plane ViT + QSVM"):
        old, new = clean[f"{part}, original training"], clean[f"{part}, random backgrounds"]
        for metric, a, b in (("class", old == y, new == y),
                             ("healthy/diseased", healthy[old] == healthy[y], healthy[new] == healthy[y])):
            m, n = int((a & ~b).sum()), int((~a & b).sum())
            print(f"McNemar {part} {metric}: old only {m}, new only {n}, p {mcnemar_exact(m, n):.4f}")
    (OUT / "bgrand_hybrid.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.4), sharex=True)
    x = np.arange(len(conditions))
    for ax, part in zip(axes, ("Bit-plane ViT", "Bit-plane ViT + QSVM")):
        for k, (tag, col) in enumerate(zip(runs, ("#2a78d6", "#eb6834"))):
            vals = [results[f"{part}, {tag}"][c]["class_acc"] * 100 for c in conditions]
            ax.bar(x + (k - 0.5) * 0.38, vals, 0.36, color=col, label=tag)
            for xi, v in zip(x + (k - 0.5) * 0.38, vals):
                ax.text(xi, v + 1, f"{v:.1f}", ha="center", fontsize=9.5)
        ax.set(ylim=(0, 118), ylabel="test accuracy (%)", title=part)
        ax.legend(frameon=False, ncol=2, loc="upper center")
    axes[1].set_xticks(x, list(conditions))
    fig.tight_layout()
    fig.savefig(OUT / "bgrand_hybrid.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--stem", default=STEM)
    a = ap.parse_args()
    if a.eval:
        evaluate_hybrids()
    else:
        train(a.epochs, a.batch, a.stem)
