"""Fine-tune a pretrained ViT-B/16 on LeafData, for comparison against the CNN.

The point of this script is a *comparable* number. It reuses prepare_data's
loader and the exact same stratified split (same seed, same function), and
reports the same three metrics as plant_disease_cnn.ipynb, so the two models
differ only in architecture and pretraining.

    python train_vit.py                       # default 15-epoch fine-tune
    python train_vit.py --crop center         # ImageNet-style preprocessing
    python train_vit.py --freeze              # linear probe (head only)
    python train_vit.py --scratch             # same model, random init

Why ViT-B/16 and not larger: measured on this 8 GB card, ViT-B/16 peaks at
3.32 GB at batch 32 while ViT-L/16 needs 9.65 GB, spills to system RAM over
PCIe and runs 59x slower. B/16 is the largest that comfortably fits.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.models import ViT_B_16_Weights, vit_b_16

import prepare_data as pdata

SEED = 42
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
VAL_SPLIT, TEST_SPLIT = 0.15, 0.15


# --------------------------------------------------------------------------- #
def build_transforms(img_size, crop_mode, train, mean=None, std=None):
    """Identical contract to the notebook's version, so preprocessing matches."""
    mean = IMAGENET_MEAN if mean is None else mean
    std = IMAGENET_STD if std is None else std
    norm = transforms.Normalize(mean, std)

    if crop_mode == "fit":
        base = [transforms.Resize((img_size, img_size))]
    elif crop_mode == "center":
        base = [transforms.Resize(int(img_size * 1.14)), transforms.CenterCrop(img_size)]
    else:
        raise ValueError(f"crop_mode must be 'fit' or 'center', got {crop_mode!r}")

    if not train:
        return transforms.Compose(base + [transforms.ToTensor(), norm])

    # Lighter than the from-scratch CNN recipe: pretrained features already
    # encode most of the invariances, and over-augmenting a fine-tune mostly
    # slows convergence. The flips stay because leaves have no canonical "up".
    return transforms.Compose(base + [
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.11)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15,
                               saturation=0.15, hue=0.03),
        transforms.ToTensor(),
        norm,
    ])


def build_model(num_classes, pretrained=True, freeze=False):
    weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
    model = vit_b_16(weights=weights)

    if freeze:                              # linear probe: backbone stays fixed
        for p in model.parameters():
            p.requires_grad = False

    in_f = model.heads.head.in_features
    model.heads.head = nn.Linear(in_f, num_classes)   # always trainable
    return model


def param_groups(model, lr_backbone, lr_head):
    """Discriminative learning rates.

    The head is randomly initialised and must move fast; the backbone already
    holds good features and a large step would wash them out (catastrophic
    forgetting). 10x separation is the standard starting point.
    """
    head_ids = {id(p) for p in model.heads.parameters()}
    backbone = [p for p in model.parameters()
                if id(p) not in head_ids and p.requires_grad]
    head = [p for p in model.heads.parameters() if p.requires_grad]
    groups = [{"params": head, "lr": lr_head}]
    if backbone:
        groups.insert(0, {"params": backbone, "lr": lr_backbone})
    return groups, len(backbone), len(head)


# --------------------------------------------------------------------------- #
def evaluate(model, loader, class_names, device, amp_dtype, use_amp):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(x)
            preds.append(out.argmax(1).cpu())
            labels.append(y)
    y_pred = torch.cat(preds).numpy()
    y_true = torch.cat(labels).numpy()

    species_of = np.array([pdata.split_label(c)[0] for c in class_names])
    healthy_of = np.array([pdata.is_healthy(c) for c in class_names])
    true_h, pred_h = healthy_of[y_true], healthy_of[y_pred]

    return {
        "y_pred": y_pred, "y_true": y_true,
        "class_acc": float((y_pred == y_true).mean()),
        "species_acc": float((species_of[y_pred] == species_of[y_true]).mean()),
        "binary_acc": float((true_h == pred_h).mean()),
        "missed": int((~true_h & pred_h).sum()), "n_diseased": int((~true_h).sum()),
        "alarms": int((true_h & ~pred_h).sum()), "n_healthy": int(true_h.sum()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/leafdata_320")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--crop", default="fit", choices=["fit", "center"])
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--lr-head", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--label-smooth", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--patience", type=int, default=5,
                    help="early stop after N epochs with no val gain; 0 disables")
    ap.add_argument("--freeze", action="store_true", help="linear probe only")
    ap.add_argument("--scratch", action="store_true", help="random init, no ImageNet weights")
    ap.add_argument("--tag", default=None, help="checkpoint name suffix")
    a = ap.parse_args()

    torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    tag = a.tag or ("scratch" if a.scratch else "probe" if a.freeze else "finetune")
    ckpt_path = Path("models") / f"vit_b16_{tag}_{a.crop}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- data --
    samples, class_names, _ = pdata.load_sources(a.data)
    num_classes = len(class_names)
    tr_i, va_i, te_i = pdata.stratified_indices(
        [y for _, y in samples], VAL_SPLIT, TEST_SPLIT, seed=SEED)

    train_tf = build_transforms(a.img_size, a.crop, True)
    eval_tf = build_transforms(a.img_size, a.crop, False)
    base_train = pdata.FlatImageDataset(samples, class_names, transform=train_tf)
    base_eval = pdata.FlatImageDataset(samples, class_names, transform=eval_tf)

    common = dict(num_workers=a.workers, pin_memory=(device.type == "cuda"))
    if a.workers > 0:
        common.update(persistent_workers=True, prefetch_factor=4)
    train_loader = DataLoader(Subset(base_train, tr_i), batch_size=a.batch,
                              shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(Subset(base_eval, va_i), batch_size=a.batch, **common)
    test_loader = DataLoader(Subset(base_eval, te_i), batch_size=a.batch, **common)

    # --------------------------------------------------------------- model --
    model = build_model(num_classes, pretrained=not a.scratch, freeze=a.freeze).to(device)
    groups, n_bb, n_hd = param_groups(model, a.lr_backbone, a.lr_head)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())

    print(f"device       {device}  ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else f"device {device}")
    print(f"weights      {'random init' if a.scratch else 'ImageNet1k (ViT_B_16_Weights.IMAGENET1K_V1)'}")
    print(f"mode         {tag}   crop={a.crop}   img={a.img_size}")
    print(f"parameters   {n_total/1e6:.1f}M total | {n_train/1e6:.1f}M trainable "
          f"({n_bb} backbone tensors, {n_hd} head)")
    print(f"data         {num_classes} classes | train {len(tr_i):,} "
          f"val {len(va_i):,} test {len(te_i):,}")
    print(f"schedule     {a.epochs} epochs, batch {a.batch}, "
          f"lr {a.lr_backbone:.0e}/{a.lr_head:.0e}, wd {a.weight_decay}\n")

    criterion = nn.CrossEntropyLoss(label_smoothing=a.label_smooth)
    optimizer = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in groups], epochs=a.epochs,
        steps_per_epoch=len(train_loader), pct_start=0.25)

    # ------------------------------------------------------------- training --
    history, best_acc, best_epoch, no_gain = [], 0.0, -1, 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tot_loss = correct = seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(x); loss = criterion(out, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in optimizer.param_groups for p in g["params"]], 1.0)
            optimizer.step(); scheduler.step()
            tot_loss += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item(); seen += y.size(0)
        tr_loss, tr_acc = tot_loss / seen, correct / seen

        va = evaluate(model, val_loader, class_names, device, amp_dtype, use_amp)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_acc": va["class_acc"]})

        flag = ""
        if va["class_acc"] > best_acc:
            best_acc, best_epoch, no_gain = va["class_acc"], epoch, 0
            torch.save({"model_state": model.state_dict(), "class_names": class_names,
                        "num_classes": num_classes, "img_size": a.img_size,
                        "crop_mode": a.crop, "arch": "vit_b_16",
                        "pretrained": not a.scratch, "frozen_backbone": a.freeze,
                        "norm_mean": IMAGENET_MEAN, "norm_std": IMAGENET_STD,
                        "val_acc": va["class_acc"], "epoch": epoch, "seed": SEED,
                        "datasets": ["leaf"], "roots": [str(a.data)]}, ckpt_path)
            flag = "  <- best, saved"
        print(f"epoch {epoch:3d}/{a.epochs}  train {tr_loss:.4f}/{tr_acc*100:5.2f}%   "
              f"val {va['class_acc']*100:5.2f}%   {time.time()-t0:5.1f}s{flag}")

        if not flag:
            no_gain += 1
            if a.patience and no_gain >= a.patience:
                print(f"\nearly stop: no val gain for {a.patience} epochs")
                break

    mins = (time.time() - t_start) / 60
    print(f"\ntrained in {mins:.1f} min | best val {best_acc*100:.2f}% @ epoch {best_epoch}")
    if device.type == "cuda":
        print(f"peak VRAM {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")

    # ----------------------------------------------------------------- test --
    model.load_state_dict(torch.load(ckpt_path, map_location=device,
                                     weights_only=False)["model_state"])
    te = evaluate(model, test_loader, class_names, device, amp_dtype, use_amp)

    print(f"\n{'='*58}\nTEST  ({len(te['y_true']):,} images, {num_classes} classes)")
    print(f"  class accuracy     {te['class_acc']*100:6.2f}%")
    print(f"  species accuracy   {te['species_acc']*100:6.2f}%")
    print(f"  healthy/diseased   {te['binary_acc']*100:6.2f}%")
    print(f"     missed disease  {te['missed']:4d} / {te['n_diseased']:,} "
          f"({te['missed']/max(te['n_diseased'],1)*100:.2f}%)")
    print(f"     false alarms    {te['alarms']:4d} / {te['n_healthy']:,} "
          f"({te['alarms']/max(te['n_healthy'],1)*100:.2f}%)")
    print("=" * 58)
    print(f"  CNN from scratch    95.86% class | 97.78% species | 97.93% binary")
    print(f"  this run           {te['class_acc']*100:6.2f}% class | "
          f"{te['species_acc']*100:5.2f}% species | {te['binary_acc']*100:5.2f}% binary")

    res = Path("models") / f"vit_b16_{tag}_{a.crop}_results.json"
    res.write_text(json.dumps({
        "arch": "vit_b_16", "tag": tag, "crop": a.crop, "epochs": a.epochs,
        "pretrained": not a.scratch, "frozen": a.freeze,
        "params_total": n_total, "params_trainable": n_train,
        "minutes": mins, "best_val_acc": best_acc, "best_epoch": best_epoch,
        "test": {k: v for k, v in te.items() if k not in ("y_pred", "y_true")},
        "history": history,
    }, indent=2), encoding="utf-8")
    np.savez(Path("models") / f"vit_b16_{tag}_{a.crop}_preds.npz",
             y_pred=te["y_pred"], y_true=te["y_true"],
             class_names=np.array(class_names))
    print(f"\ncheckpoint -> {ckpt_path}\nresults    -> {res}")


if __name__ == "__main__":
    main()
