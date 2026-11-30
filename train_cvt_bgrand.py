"""CvT-13 with background randomisation, then a comparison with the plain CvT-13.

    python train_cvt_bgrand.py --cache     # once: 224 px images + GrabCut leaf masks
    python train_cvt_bgrand.py             # train, then evaluate both models

Training: the leaf is cut out with its mask and, with probability 0.7, pasted onto
a procedural background (solid colour, gradient, blotchy noise, speckle, with
random patches over the background only). Everything else (split, seed, schedule,
learning rates, augmentation) follows train_cvt.py, except 20 epochs instead of 15.

Evaluation backgrounds include two styles NEVER used in training: geometric
patterns (stripes / checkerboard) and crops of real photographs (the two sample
images shipped with scikit-learn).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.datasets import load_sample_images
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import prepare_data as pdata
from train_vit import IMAGENET_MEAN, IMAGENET_STD, SEED, TEST_SPLIT, VAL_SPLIT

DATA = Path("data/leafdata_320")
CACHE = Path("data/bgrand_cache")
MODELS = Path("models")
OUT = Path("report/figures_eval")
STEM = "cvt13_bgrand"
P_REPLACE = 0.7


# --------------------------------------------------------------------------- cache
def leaf_mask(img):
    """Same GrabCut mask as report/background_test.py."""
    cv2.setRNGSeed(42)
    label = np.zeros(img.shape[:2], np.uint8)
    cv2.grabCut(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), label, (6, 6, 212, 212),
                np.zeros((1, 65)), np.zeros((1, 65)), 8, cv2.GC_INIT_WITH_RECT)
    m = np.uint8((label == cv2.GC_FGD) | (label == cv2.GC_PR_FGD)) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if contours:
        cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 255, -1)
    else:
        out[:] = 255                     # nothing found: keep the whole image
    return out > 0


def load_one(path):
    cv2.setNumThreads(1)
    img = np.asarray(transforms.Resize((224, 224))(Image.open(path).convert("RGB")))
    return img, leaf_mask(img)


def split():
    samples, class_names, _ = pdata.load_sources(DATA)
    idx = pdata.stratified_indices([y for _, y in samples], VAL_SPLIT, TEST_SPLIT, seed=SEED)
    return samples, class_names, dict(zip(("train", "val", "test"), idx))


def build_cache():
    samples, _, idx = split()
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=10) as ex:
        for name, ids in idx.items():
            done = list(ex.map(load_one, [samples[i][0] for i in ids], chunksize=8))
            np.save(CACHE / f"{name}_images.npy", np.stack([d[0] for d in done]))
            np.save(CACHE / f"{name}_masks.npy", np.stack([d[1] for d in done]))
            np.save(CACHE / f"{name}_labels.npy", np.array([samples[i][1] for i in ids]))
            print(f"{name}: {len(ids)} cached", flush=True)


# --------------------------------------------------------------------------- backgrounds
def colour(rng):
    return rng.integers(0, 256, 3).astype(np.float32)


def training_background(rng):
    kind = rng.integers(4)
    if kind == 0:                                        # solid
        bg = np.ones((224, 224, 3), np.float32) * colour(rng)
    elif kind == 1:                                      # linear gradient
        a = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:224, 0:224] / 223
        t = np.cos(a) * xx + np.sin(a) * yy
        t = ((t - t.min()) / (t.max() - t.min()))[..., None]
        bg = colour(rng) * (1 - t) + colour(rng) * t
    elif kind == 2:                                      # blotchy noise
        n = int(rng.integers(3, 20))
        bg = cv2.resize(rng.integers(0, 256, (n, n, 3)).astype(np.float32), (224, 224),
                        interpolation=cv2.INTER_CUBIC)
    else:                                                # speckle on a base colour
        bg = colour(rng) + rng.normal(0, rng.uniform(5, 50), (224, 224, 3)).astype(np.float32)
    bg = np.ascontiguousarray(bg, np.float32)
    for _ in range(int(rng.integers(0, 5))):             # patches, later covered by the leaf
        h, w = rng.integers(10, 70, 2)
        y, x = rng.integers(0, 224 - h), rng.integers(0, 224 - w)
        bg[y:y + h, x:x + w] = colour(rng)
    return bg.clip(0, 255)


def composite(img, mask, bg):
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 0)[..., None]
    return np.uint8(img * alpha + bg * (1 - alpha))


# --------------------------------------------------------------------------- training data
class LeafSet(Dataset):
    """mode: 'train' (random background + augmentation), 'clean', or 'random' (val)."""

    def __init__(self, name, mode):
        self.name, self.mode = name, mode
        self.labels = np.load(CACHE / f"{name}_labels.npy")
        self.images = self.masks = None
        norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        aug = [] if mode != "train" else [
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.11)),
            transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03)]
        self.tf = transforms.Compose(aug + [transforms.ToTensor(), norm])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        if self.images is None:                          # opened inside each worker
            self.images = np.load(CACHE / f"{self.name}_images.npy", mmap_mode="r")
            self.masks = np.load(CACHE / f"{self.name}_masks.npy", mmap_mode="r")
        img, mask = np.array(self.images[i]), np.array(self.masks[i])
        if self.mode == "train":
            # fresh generator per call, seeded from torch so every epoch differs
            rng = np.random.default_rng(int(torch.randint(0, 2**31, (1,))))
            if rng.random() < P_REPLACE:
                img = composite(img, mask, training_background(rng))
        elif self.mode == "random":                      # fixed per image, for validation
            rng = np.random.default_rng(1000 + i)
            img = composite(img, mask, training_background(rng))
        return self.tf(Image.fromarray(img)), int(self.labels[i])


@torch.no_grad()
def accuracy(model, loader):
    model.eval()
    ok = n = 0
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(x.cuda()).argmax(1).cpu()
        ok += int((p == y).sum()); n += len(y)
    return ok / n


def train(epochs, batch):
    from train_cvt import CvT
    torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
    _, class_names, _ = split()
    common = dict(num_workers=6, pin_memory=True, persistent_workers=True)
    train_loader = DataLoader(LeafSet("train", "train"), batch_size=batch, shuffle=True,
                              drop_last=True, **common)
    val_clean = DataLoader(LeafSet("val", "clean"), batch_size=batch, num_workers=0)
    val_random = DataLoader(LeafSet("val", "random"), batch_size=batch, num_workers=0)

    model = CvT(len(class_names)).cuda()
    head = list(model.net.classifier.parameters())
    ids = {id(p) for p in head}
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if id(p) not in ids], "lr": 5e-5},
        {"params": head, "lr": 5e-4}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in opt.param_groups], epochs=epochs,
        steps_per_epoch=len(train_loader), pct_start=0.25)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    history, best, t_start = [], 0.0, time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot = ok = seen = 0
        for x, y in train_loader:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x); loss = criterion(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item() * len(y); ok += int((out.argmax(1) == y).sum()); seen += len(y)
        vc, vr = accuracy(model, val_clean), accuracy(model, val_random)
        score = (vc + vr) / 2                            # checkpoint on both, never on test
        history.append({"epoch": epoch, "train_loss": tot / seen, "train_acc": ok / seen,
                        "val_acc": vc, "val_random_bg_acc": vr})
        flag = ""
        if score > best:
            best, flag = score, "  <- best, saved"
            torch.save({"model_state": model.state_dict(), "class_names": class_names,
                        "img_size": 224, "epoch": epoch, "seed": SEED}, MODELS / f"{STEM}.pt")
        print(f"epoch {epoch:2d}/{epochs}  train {ok/seen*100:5.2f}%  val {vc*100:5.2f}%  "
              f"val random-bg {vr*100:5.2f}%  {time.time()-t0:5.1f}s{flag}", flush=True)
    (MODELS / f"{STEM}_results.json").write_text(json.dumps({
        "arch": "cvt_13", "background_replace_prob": P_REPLACE, "epochs": epochs,
        "minutes": (time.time() - t_start) / 60, "history": history}, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- evaluation
def test_conditions():
    images, masks = np.load(CACHE / "test_images.npy"), np.load(CACHE / "test_masks.npy")
    grown = [cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 for m in masks]
    fixed = np.median(np.concatenate([im[~m] for im, m in zip(images, grown)]), 0)
    photos = [p.astype(np.float32) for p in load_sample_images().images]
    rng = np.random.default_rng(7)
    out = {k: [] for k in ("original", "flat dark (seen style)", "patterns (unseen)",
                           "real photos (unseen)", "backdrop sample only")}
    for i, (img, m, g) in enumerate(zip(images, masks, grown)):
        out["original"].append(img)
        flat = img.copy(); flat[~g] = fixed
        out["flat dark (seen style)"].append(flat)

        period = int(rng.integers(16, 56))
        yy, xx = np.mgrid[0:224, 0:224]
        t = ((xx // period + (yy // period if i % 2 else 0)) % 2)[..., None]
        out["patterns (unseen)"].append(composite(img, m, colour(rng) * t + colour(rng) * (1 - t)))

        ph = photos[i % len(photos)]
        y0, x0 = rng.integers(0, ph.shape[0] - 224), rng.integers(0, ph.shape[1] - 224)
        out["real photos (unseen)"].append(composite(img, m, ph[y0:y0 + 224, x0:x0 + 224]))

        corners = [(slice(0, 40), slice(0, 40)), (slice(0, 40), slice(184, 224)),
                   (slice(184, 224), slice(0, 40)), (slice(184, 224), slice(184, 224))]
        c = min(corners, key=lambda s: g[s].mean())
        out["backdrop sample only"].append(np.tile(img[c], (6, 6, 1))[:224, :224])
    return {k: np.stack(v) for k, v in out.items()}


def evaluate_both():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from train_cvt import CvT

    _, class_names, _ = split()
    y = np.load(CACHE / "test_labels.npy")
    healthy = np.array([pdata.is_healthy(c) for c in class_names])
    conditions = test_conditions()
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1).cuda()
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1).cuda()
    runs = {"CvT-13": "cvt13_finetune_fit", "CvT-13 + random backgrounds": STEM}
    results = {}
    for name, stem in runs.items():
        model = CvT(len(class_names))
        model.load_state_dict(torch.load(MODELS / f"{stem}.pt", map_location="cpu",
                                         weights_only=False)["model_state"])
        model.cuda().eval()
        results[name] = {}
        for cond, imgs in conditions.items():
            preds = []
            with torch.no_grad():
                for s in range(0, len(imgs), 32):
                    x = torch.from_numpy(imgs[s:s + 32].copy()).permute(0, 3, 1, 2).contiguous().cuda()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        preds.append(model((x.float() / 255 - mean) / std).argmax(1).cpu().numpy())
            p = np.concatenate(preds)
            th, ph = healthy[y], healthy[p]
            results[name][cond] = {"class_acc": float((p == y).mean()),
                                   "healthy_diseased_acc": float((th == ph).mean()),
                                   "missed": int((~th & ph).sum()), "alarms": int((th & ~ph).sum())}
            if cond == "original":
                np.savez(MODELS / f"{stem}_eval_preds.npz", y_pred=p, y_true=y,
                         class_names=np.array(class_names))
            print(f"{name:30s} {cond:26s}", results[name][cond], flush=True)
    (OUT / "bgrand_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    sheet = np.concatenate([np.concatenate(list(v[::97][:6]), 1) for v in conditions.values()], 0)
    Image.fromarray(sheet).save(OUT / "bgrand_conditions.jpg", quality=90)

    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
    fig, ax = plt.subplots(figsize=(12, 4.8))
    x = np.arange(len(conditions))
    for k, (name, col) in enumerate(zip(runs, ("#2a78d6", "#eb6834"))):
        vals = [results[name][c]["class_acc"] * 100 for c in conditions]
        ax.bar(x + (k - 0.5) * 0.38, vals, 0.36, color=col, label=name)
        for xi, v in zip(x + (k - 0.5) * 0.38, vals):
            ax.text(xi, v + 1, f"{v:.1f}", ha="center", fontsize=9.5)
    ax.set_xticks(x, list(conditions))
    ax.set(ylim=(0, 115), ylabel="22-class test accuracy (%)")
    ax.legend(frameon=False, ncol=2, loc="upper center")
    fig.savefig(OUT / "bgrand_comparison.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    if a.cache:
        build_cache()
    else:
        if not a.eval_only:
            train(a.epochs, a.batch)
        evaluate_both()
