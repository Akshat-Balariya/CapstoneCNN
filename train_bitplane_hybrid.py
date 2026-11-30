"""Train the bit-plane ViT with inserted Mamba blocks (or the attention control).

    python train_bitplane_hybrid.py --mixer mamba     # ViT + Mamba hybrid
    python train_bitplane_hybrid.py --mixer attn      # control: extra attention blocks
    python qsvm.py --qubits 12 --reduce pca --tag mamba --features models/bitplane_vit_mamba_features.npz

Everything else matches train_bitplane_vit.py --epochs 30 (the e30 run): same
split, seed, augmentation, learning rates, schedule, early stopping and
checkpoint rule, so the only difference is the inserted blocks. Those start as
an exact identity and get their own learning rate (5e-5; 2e-4 diverged), and
early stopping is not allowed during the warm-up.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

import prepare_data as pdata
from hybrid_mamba import INSERT_AFTER, BitPlaneHybrid
from train_bitplane_vit import build_transforms, extract
from train_vit import SEED, TEST_SPLIT, VAL_SPLIT, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mixer", default="mamba", choices=["mamba", "attn"])
    ap.add_argument("--data", default="data/leafdata_320")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--patience", type=int, default=5,
                    help="counted only after the OneCycle warm-up (first 25%% of epochs)")
    ap.add_argument("--lr-new", type=float, default=5e-5,
                    help="inserted blocks; 2e-4 diverged once the warm-up raised it (run 1)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device, amp = torch.device("cuda"), torch.bfloat16
    stem = f"bitplane_vit_{a.mixer}"
    out = Path("models")

    samples, class_names, _ = pdata.load_sources(a.data)
    tr_i, va_i, te_i = pdata.stratified_indices([y for _, y in samples], VAL_SPLIT, TEST_SPLIT, seed=SEED)
    base_train = pdata.FlatImageDataset(samples, class_names, build_transforms(224, True))
    base_eval = pdata.FlatImageDataset(samples, class_names, build_transforms(224, False))
    common = dict(num_workers=a.workers, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    train_loader = DataLoader(Subset(base_train, tr_i), batch_size=a.batch, shuffle=True,
                              drop_last=True, **common)
    loaders = {k: DataLoader(Subset(base_eval, idx), batch_size=a.batch, **common)
               for k, idx in (("train", tr_i), ("val", va_i), ("test", te_i))}

    model = BitPlaneHybrid(len(class_names), a.mixer).to(device)
    embed = list(model.vit.conv_proj.parameters())
    new = [p for blk in model.inserted() for p in blk.parameters()]
    special = {id(p) for p in embed + model.head_params() + new}
    backbone = [p for p in model.parameters() if id(p) not in special]
    groups = [{"params": backbone, "lr": 2e-5, "weight_decay": 0.05},
              {"params": embed, "lr": 2e-4, "weight_decay": 0.05},
              {"params": model.head_params(), "lr": 2e-4, "weight_decay": 0.05},
              {"params": [p for p in new if p.ndim >= 2], "lr": a.lr_new, "weight_decay": 0.05},
              # SSM decay / step / skip / norm parameters: no weight decay (as in Mamba)
              {"params": [p for p in new if p.ndim < 2], "lr": a.lr_new, "weight_decay": 0.0}]
    n_total = sum(p.numel() for p in model.parameters())
    print(f"mixer {a.mixer} after ViT layers {INSERT_AFTER} | {n_total/1e6:.1f}M params "
          f"({sum(p.numel() for p in new)/1e6:.1f}M new) | train {len(tr_i)} val {len(va_i)} test {len(te_i)}",
          flush=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], epochs=a.epochs,
        steps_per_epoch=len(train_loader), pct_start=0.25)

    ckpt = out / f"{stem}.pt"
    history, best, best_epoch, no_gain, t_start = [], 0.0, -1, 0, time.time()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tot = ok = seen = 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp):
                logits = model(x); loss = criterion(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item() * len(y); ok += int((logits.argmax(1) == y).sum()); seen += len(y)
        va = evaluate(model, loaders["val"], class_names, device, amp, True)
        history.append({"epoch": epoch, "train_loss": tot / seen, "train_acc": ok / seen,
                        "val_acc": va["class_acc"]})
        flag = ""
        if va["class_acc"] > best:
            best, best_epoch, no_gain, flag = va["class_acc"], epoch, 0, "  <- best, saved"
            torch.save({"model_state": model.state_dict(), "class_names": class_names,
                        "planes": 8, "plane_init": "fold", "mixer": a.mixer,
                        "insert_after": list(INSERT_AFTER), "img_size": 224,
                        "val_acc": best, "epoch": epoch, "seed": SEED}, ckpt)
        else:
            no_gain += 1
        print(f"epoch {epoch:3d}/{a.epochs}  train {tot/seen:.4f}/{ok/seen*100:5.2f}%   "
              f"val {va['class_acc']*100:5.2f}%   {time.time()-t0:5.1f}s{flag}", flush=True)
        if a.patience and no_gain >= a.patience and epoch > round(0.25 * a.epochs):
            print(f"\nearly stop: no val gain for {a.patience} epochs")
            break
    mins = (time.time() - t_start) / 60

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model_state"])
    te = evaluate(model, loaders["test"], class_names, device, amp, True)
    print(f"\nTEST (linear head)  class {te['class_acc']*100:.2f}%  species {te['species_acc']*100:.2f}%  "
          f"binary {te['binary_acc']*100:.2f}%  missed {te['missed']}/{te['n_diseased']}  "
          f"alarms {te['alarms']}/{te['n_healthy']}  | {mins:.1f} min, peak "
          f"{torch.cuda.max_memory_allocated()/1024**3:.2f} GB")

    feats = {}
    for name, loader in loaders.items():
        feats[f"X_{name}"], feats[f"y_{name}"] = extract(model, loader, device, amp, True)
    np.savez(out / f"{stem}_features.npz", class_names=np.array(class_names), **feats)
    np.savez(out / f"{stem}_preds.npz", y_pred=te["y_pred"], y_true=te["y_true"],
             class_names=np.array(class_names))
    (out / f"{stem}_results.json").write_text(json.dumps({
        "arch": f"bitplane_vit_b_16 + {a.mixer} blocks", "mixer": a.mixer, "lr_new": a.lr_new,
        "insert_after": list(INSERT_AFTER), "planes": 8, "plane_init": "fold",
        "params_trainable": n_total, "minutes": mins, "best_val_acc": best, "best_epoch": best_epoch,
        "test": {k: v for k, v in te.items() if k not in ("y_pred", "y_true")},
        "history": history}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
