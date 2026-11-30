"""Fine-tune a pretrained CvT-13 (microsoft/cvt-13) on LeafData.

Same split, seed, augmentation, schedule and metrics as train_vit.py, so the
numbers are directly comparable with the other models.

    python train_cvt.py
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
from transformers import CvtForImageClassification

import prepare_data as pdata
from train_vit import SEED, TEST_SPLIT, VAL_SPLIT, build_transforms, evaluate

HF_NAME = "microsoft/cvt-13"
STEM = "cvt13_finetune_fit"


class CvT(nn.Module):
    """Hugging Face CvT with a plain `images -> logits` forward."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.net, info = CvtForImageClassification.from_pretrained(
            HF_NAME, num_labels=num_classes, ignore_mismatched_sizes=True,
            output_loading_info=True)
        # only the 1000-class head may be re-initialised
        bad = [k for k in info["missing_keys"] if not k.startswith("classifier")]
        assert not bad, f"pretrained weights did not load: {bad[:5]}"

    def forward(self, x):
        return self.net(pixel_values=x).logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/leafdata_320")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda")
    amp = torch.bfloat16

    samples, class_names, _ = pdata.load_sources(a.data)
    tr_i, va_i, te_i = pdata.stratified_indices(
        [y for _, y in samples], VAL_SPLIT, TEST_SPLIT, seed=SEED)
    train_ds = pdata.FlatImageDataset(samples, class_names, build_transforms(224, "fit", True))
    eval_ds = pdata.FlatImageDataset(samples, class_names, build_transforms(224, "fit", False))
    common = dict(num_workers=a.workers, pin_memory=True, persistent_workers=True)
    train_loader = DataLoader(Subset(train_ds, tr_i), batch_size=a.batch, shuffle=True,
                              drop_last=True, **common)
    val_loader = DataLoader(Subset(eval_ds, va_i), batch_size=a.batch, **common)
    test_loader = DataLoader(Subset(eval_ds, te_i), batch_size=a.batch, **common)

    model = CvT(len(class_names)).to(device)
    head = list(model.net.classifier.parameters())
    head_ids = {id(p) for p in head}
    groups = [{"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": 5e-5},
              {"params": head, "lr": 5e-4}]
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CvT-13  {n_params/1e6:.1f}M params | train {len(tr_i)} val {len(va_i)} test {len(te_i)}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], epochs=a.epochs,
        steps_per_epoch=len(train_loader), pct_start=0.25)

    ckpt = Path("models") / f"{STEM}.pt"
    history, best, best_epoch, no_gain, t_start = [], 0.0, -1, 0, time.time()
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tot = correct = seen = 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp):
                out = model(x); loss = criterion(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item(); seen += y.size(0)
        va = evaluate(model, val_loader, class_names, device, amp, True)
        history.append({"epoch": epoch, "train_loss": tot / seen,
                        "train_acc": correct / seen, "val_acc": va["class_acc"]})
        flag = ""
        if va["class_acc"] > best:
            best, best_epoch, no_gain, flag = va["class_acc"], epoch, 0, "  <- best, saved"
            torch.save({"model_state": model.state_dict(), "class_names": class_names,
                        "img_size": 224, "val_acc": best, "epoch": epoch, "seed": SEED}, ckpt)
        else:
            no_gain += 1
        print(f"epoch {epoch:3d}/{a.epochs}  train {tot/seen:.4f}/{correct/seen*100:5.2f}%   "
              f"val {va['class_acc']*100:5.2f}%   {time.time()-t0:5.1f}s{flag}", flush=True)
        if no_gain >= a.patience:
            print("early stop")
            break

    mins = (time.time() - t_start) / 60
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model_state"])
    te = evaluate(model, test_loader, class_names, device, amp, True)
    print(f"\nTEST  class {te['class_acc']*100:.2f}%  species {te['species_acc']*100:.2f}%  "
          f"binary {te['binary_acc']*100:.2f}%  missed {te['missed']}/{te['n_diseased']}  "
          f"alarms {te['alarms']}/{te['n_healthy']}")
    np.savez(Path("models") / f"{STEM}_preds.npz", y_pred=te["y_pred"], y_true=te["y_true"],
             class_names=np.array(class_names))
    (Path("models") / f"{STEM}_results.json").write_text(json.dumps({
        "arch": "cvt_13", "pretrained": HF_NAME, "epochs": a.epochs,
        "params_trainable": n_params, "minutes": mins, "best_val_acc": best,
        "best_epoch": best_epoch,
        "test": {k: v for k, v in te.items() if k not in ("y_pred", "y_true")},
        "history": history,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
