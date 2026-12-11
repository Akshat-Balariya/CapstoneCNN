"""Background-robust ViT-Mamba / attention control: solutions 1 + 2 + 3 together.

    python train_hybrid_robust.py --mixer mamba
    python train_hybrid_robust.py --mixer attn
    python qsvm.py --qubits 12 --reduce pca --tag mamba_robust --features models/bitplane_vit_mamba_robust_features.npz

1  random backgrounds   the leaf is cut out with its cached SAM mask and pasted on
                         procedural backgrounds (train_cvt_bgrand.py), p = 0.7
2  background penalty    every leaf is shown twice per step with the SAME geometry and
                         colour jitter but DIFFERENT backgrounds (view A: original or random;
                         view B: another random one or the flat LeafData backdrop, i.e. what
                         inference-time removal produces). Loss = mean CE of both views
                         + lambda * symmetric KL between their predictions, so anything the
                         background says about the class is penalised directly.
                         (A Grad-CAM/input-gradient penalty needs second-order gradients
                         through the checkpointed Mamba scan, which does not fit in 8 GB.)
3  register tokens       4 learnable tokens spread through the sequence (hybrid_mamba.py),
                         so global computation stops being parked on background patches

Everything else matches train_bitplane_hybrid.py run 3: split, seed, learning rates
(new blocks and registers 2e-5), OneCycle schedule, 30 epochs, no early stopping.
The checkpoint is chosen on mean(val clean, val random background), never on test.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler, WeightedRandomSampler
from torchvision import tv_tensors
from torchvision.transforms import v2

import prepare_data as pdata
from hybrid_mamba import INSERT_AFTER, BitPlaneHybrid
from leaf_segment import BACKDROP
from train_bitplane_vit import extract
from train_cvt_bgrand import (CACHE, MODELS, P_REPLACE, composite, split, test_conditions,
                              training_background)
from train_vit import SEED, evaluate

P_FLAT = 0.25          # share of view-B backgrounds that are the flat inference-time backdrop
REGISTERS = 4
MASKS = "masks_sam"   # make_sam_masks.py: tighter than the GrabCut masks, which keep backdrop

AUG = v2.Compose([
    v2.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.11)),
    v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(), v2.RandomRotation(15),
    v2.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03)])


def to_chw(img):
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)


class PairSet(Dataset):
    """Train: (view A, view B, label), same leaf and augmentation, different backgrounds."""

    def __init__(self):
        self.labels = np.load(CACHE / "train_labels.npy")
        self.images = self.masks = None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        if self.images is None:
            self.images = np.load(CACHE / "train_images.npy", mmap_mode="r")
            self.masks = np.load(CACHE / f"train_{MASKS}.npy", mmap_mode="r")
        img, mask = np.array(self.images[i]), np.array(self.masks[i])
        rng = np.random.default_rng(int(torch.randint(0, 2**31, (1,))))
        a = composite(img, mask, training_background(rng)) if rng.random() < P_REPLACE else img
        bg_b = (np.broadcast_to(np.array(BACKDROP, np.float32), img.shape) if rng.random() < P_FLAT
                else training_background(rng))
        b = composite(img, mask, bg_b)
        # one call -> identical crop / flip / rotation / jitter for both views
        a, b = AUG(tv_tensors.Image(to_chw(a)), tv_tensors.Image(to_chw(b)))
        return a.as_subclass(torch.Tensor), b.as_subclass(torch.Tensor), int(self.labels[i])


def train_sampler(labels, balanced, power, repeats):
    """None (plain shuffle, one pass per epoch) or a sampler drawing repeats x N leaves per epoch.

    repeats > 1   every leaf is drawn about `repeats` times per epoch; each draw gets its own
                  random background, crop, flip, rotation and jitter, so the copies differ
                  (repeated augmentation, Hoffer et al. 2020; DeiT uses 3)
    balanced      draw probability per leaf ~ 1 / count(class)^power, so every class is seen
                  about equally often (power 1) or part-way (power 0.5); with replacement
    """
    n = len(labels) * repeats
    if balanced:
        counts = np.bincount(labels)
        w = 1.0 / counts[labels].astype(np.float64) ** power
        return WeightedRandomSampler(torch.as_tensor(w), num_samples=n, replacement=True)
    if repeats > 1:
        return RandomSampler(range(len(labels)), num_samples=n)     # repeats full permutations
    return None


class CachedSet(Dataset):
    """Evaluation: cached 224-px images as uint8 CHW, optionally on fixed random backgrounds."""

    def __init__(self, name, random_bg=False):
        self.labels = np.load(CACHE / f"{name}_labels.npy")
        self.images = np.load(CACHE / f"{name}_images.npy")
        if random_bg:
            masks = np.load(CACHE / f"{name}_{MASKS}.npy")
            self.images = np.stack([composite(im, m, training_background(np.random.default_rng(1000 + k)))
                                    for k, (im, m) in enumerate(zip(self.images, masks))])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return to_chw(self.images[i]), int(self.labels[i])


def sym_kl(la, lb):
    pa, pb = F.log_softmax(la.float(), 1), F.log_softmax(lb.float(), 1)
    return 0.5 * (F.kl_div(pb, pa, log_target=True, reduction="batchmean")
                  + F.kl_div(pa, pb, log_target=True, reduction="batchmean"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mixer", default="mamba", choices=["mamba", "attn"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--pairs", type=int, default=16, help="leaves per step (2 views each)")
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the consistency penalty")
    ap.add_argument("--lr-new", type=float, default=2e-5)
    ap.add_argument("--registers", type=int, default=REGISTERS)
    ap.add_argument("--planes", type=int, default=8,
                    help="solution 4: keep only the top N bit planes per channel (8 = all)")
    ap.add_argument("--patch-kernel", type=int, default=16,
                    help="patch-embedding kernel at stride 16; > 16 makes neighbouring patches overlap")
    ap.add_argument("--patch-stride", type=int, default=16,
                    help="< 16: more, overlapping patches (8 -> 27 x 27 = 729 tokens; needs a big GPU)")
    ap.add_argument("--no-grad-ckpt", action="store_true",
                    help="keep Mamba activations instead of recomputing them (faster, needs memory)")
    ap.add_argument("--accum", type=int, default=1,
                    help="gradient accumulation: optimizer step every N batches of --pairs leaves")
    ap.add_argument("--workers", type=int, default=6, help="DataLoader workers")
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--balanced", action="store_true",
                    help="class-balanced sampling: rare classes drawn as often as common ones")
    ap.add_argument("--balance-power", type=float, default=1.0,
                    help="with --balanced: weight ~ 1/count^power (1 = fully balanced, 0.5 = part-way)")
    ap.add_argument("--repeats", type=int, default=1,
                    help="draws per leaf per epoch, each differently augmented (1 = one pass)")
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="dropout rate (embedding, ViT MLPs/attention output, Mamba outputs, head)")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop each epoch early")
    a = ap.parse_args()

    torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device, amp = torch.device("cuda"), torch.bfloat16
    stem = (f"bitplane_vit_{a.mixer}_robust" + ("" if a.planes == 8 else f"_p{a.planes}")
            + ("" if a.patch_kernel == 16 else f"_k{a.patch_kernel}")
            + ("" if a.patch_stride == 16 else f"_s{a.patch_stride}")
            + ("" if not a.balanced else "_bal" if a.balance_power == 1 else f"_bal{a.balance_power:g}")
            + ("" if a.repeats == 1 else f"_r{a.repeats}")
            + ("" if not a.dropout else f"_do{a.dropout:g}"))
    _, class_names, _ = split()

    pairs = PairSet()
    sampler = train_sampler(pairs.labels, a.balanced, a.balance_power, a.repeats)
    train_loader = DataLoader(pairs, batch_size=a.pairs, shuffle=sampler is None, sampler=sampler,
                              drop_last=True, num_workers=a.workers, pin_memory=True,
                              persistent_workers=a.workers > 0)
    plain = {k: DataLoader(CachedSet(k), batch_size=a.eval_batch) for k in ("train", "val", "test")}
    val_random = DataLoader(CachedSet("val", random_bg=True), batch_size=a.eval_batch)

    model = BitPlaneHybrid(len(class_names), a.mixer, planes=a.planes, registers=a.registers,
                           patch_kernel=a.patch_kernel, patch_stride=a.patch_stride).to(device)
    for blk in model.inserted():
        if hasattr(blk, "grad_ckpt"):
            blk.grad_ckpt = not a.no_grad_ckpt
    n_drop = model.set_dropout(a.dropout) if a.dropout else 0
    embed = list(model.vit.conv_proj.parameters())
    new = model.new_params()
    special = {id(p) for p in embed + model.head_params() + new}
    groups = [{"params": [p for p in model.parameters() if id(p) not in special], "lr": 2e-5,
               "weight_decay": 0.05},
              {"params": embed, "lr": 2e-4, "weight_decay": 0.05},
              {"params": model.head_params(), "lr": 2e-4, "weight_decay": 0.05},
              {"params": [p for p in new if p.ndim >= 2 and p is not getattr(model, "registers", None)],
               "lr": a.lr_new, "weight_decay": 0.05},
              {"params": [p for p in new if p.ndim < 2 or p is getattr(model, "registers", None)],
               "lr": a.lr_new, "weight_decay": 0.0}]
    n_total = sum(p.numel() for p in model.parameters())
    print(f"{stem}: {a.mixer} after ViT layers {INSERT_AFTER}, {a.registers} registers, "
          f"top {a.planes} bit planes, {a.patch_kernel}px patches at stride {a.patch_stride} "
          f"({model.vit.encoder.pos_embedding.shape[1] - 1} tokens), grad ckpt "
          f"{'off' if a.no_grad_ckpt else 'on'}, accum {a.accum}, sampling "
          f"{'balanced^' + format(a.balance_power, 'g') if a.balanced else 'shuffle'} x{a.repeats} "
          f"({len(train_loader)} steps/epoch), dropout {a.dropout:g}"
          f"{f' in {n_drop} layers' if n_drop else ''} | "
          f"{n_total/1e6:.1f}M params | {a.pairs} leaves x 2 views per step, lambda {a.lam}", flush=True)

    opt = torch.optim.AdamW(groups)
    steps = (a.max_steps or len(train_loader)) // a.accum        # optimizer steps per epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups],
                                                epochs=a.epochs, steps_per_epoch=steps, pct_start=0.25)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    ckpt = MODELS / f"{stem}.pt"
    history, best, best_epoch, t_start = [], 0.0, -1, time.time()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tot_ce = tot_kl = ok = seen = 0
        opt.zero_grad(set_to_none=True)
        for step, (xa, xb, y) in enumerate(train_loader):
            if step == steps * a.accum:
                break
            x = torch.cat([xa, xb]).to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp):
                logits = model(x)
            la, lb = logits.float().chunk(2)
            ce = 0.5 * (criterion(la, y) + criterion(lb, y))
            kl = sym_kl(la, lb)
            loss = (ce + a.lam * kl) / a.accum
            loss.backward()
            if (step + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
                opt.zero_grad(set_to_none=True)
            n = len(y)
            tot_ce += ce.item() * n; tot_kl += kl.item() * n; seen += n
            ok += int((la.argmax(1) == y).sum())
        vc = evaluate(model, plain["val"], class_names, device, amp, True)["class_acc"]
        vr = evaluate(model, val_random, class_names, device, amp, True)["class_acc"]
        history.append({"epoch": epoch, "train_ce": tot_ce / seen, "train_kl": tot_kl / seen,
                        "train_acc": ok / seen, "val_acc": vc, "val_random_bg_acc": vr})
        flag = ""
        if (vc + vr) / 2 > best:
            best, best_epoch, flag = (vc + vr) / 2, epoch, "  <- best, saved"
            torch.save({"model_state": model.state_dict(), "class_names": class_names,
                        "planes": a.planes, "plane_init": "fold", "mixer": a.mixer,
                        "patch_kernel": a.patch_kernel, "patch_stride": a.patch_stride,
                        "insert_after": list(INSERT_AFTER), "registers": a.registers, "img_size": 224,
                        "val_acc": vc, "val_random_bg_acc": vr, "epoch": epoch, "seed": SEED}, ckpt)
        print(f"epoch {epoch:2d}/{a.epochs}  ce {tot_ce/seen:.4f}  kl {tot_kl/seen:.4f}  "
              f"train {ok/seen*100:5.2f}%  val {vc*100:5.2f}%  val random-bg {vr*100:5.2f}%  "
              f"{time.time()-t0:5.1f}s{flag}", flush=True)
    mins = (time.time() - t_start) / 60

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model_state"])
    te = evaluate(model, plain["test"], class_names, device, amp, True)
    print(f"\nTEST (linear head)  class {te['class_acc']*100:.2f}%  species {te['species_acc']*100:.2f}%  "
          f"binary {te['binary_acc']*100:.2f}%  missed {te['missed']}/{te['n_diseased']}  "
          f"alarms {te['alarms']}/{te['n_healthy']}  | {mins:.1f} min, peak "
          f"{torch.cuda.max_memory_allocated()/1024**3:.2f} GB")

    # the unseen-background conditions of train_cvt_bgrand.py
    y_test = np.load(CACHE / "test_labels.npy")
    cond_acc = {}
    model.eval()
    for cond, imgs in test_conditions().items():
        preds = []
        for s in range(0, len(imgs), 32):
            x = torch.from_numpy(imgs[s:s + 32].copy()).permute(0, 3, 1, 2).contiguous().to(device)
            with torch.no_grad(), torch.autocast("cuda", dtype=amp):
                preds.append(model(x).argmax(1).cpu().numpy())
        cond_acc[cond] = float((np.concatenate(preds) == y_test).mean())
    print("backgrounds:", {k: round(v * 100, 2) for k, v in cond_acc.items()})

    feats = {}
    for name, loader in plain.items():
        feats[f"X_{name}"], feats[f"y_{name}"] = extract(model, loader, device, amp, True)
    np.savez(MODELS / f"{stem}_features.npz", class_names=np.array(class_names), **feats)
    np.savez(MODELS / f"{stem}_preds.npz", y_pred=te["y_pred"], y_true=te["y_true"],
             class_names=np.array(class_names))
    (MODELS / f"{stem}_results.json").write_text(json.dumps({
        "arch": f"bitplane_vit_b_16 + {a.mixer} blocks + {a.registers} registers",
        "recipe": {"masks": MASKS, "random_backgrounds_p": P_REPLACE, "flat_view_b_p": P_FLAT,
                   "consistency_lambda": a.lam, "pairs_per_step": a.pairs, "lr_new": a.lr_new,
                   "balanced": a.balanced, "balance_power": a.balance_power, "repeats": a.repeats,
                   "dropout": a.dropout},
        "mixer": a.mixer, "registers": a.registers, "planes": a.planes, "patch_kernel": a.patch_kernel, "patch_stride": a.patch_stride,
        "grad_ckpt": not a.no_grad_ckpt, "accum": a.accum, "insert_after": list(INSERT_AFTER),
        "params_trainable": n_total, "minutes": mins, "best_epoch": best_epoch,
        "test": {k: v for k, v in te.items() if k not in ("y_pred", "y_true")},
        "test_backgrounds": cond_acc, "history": history}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
