"""Stage 1 of the hybrid pipeline: a ViT-B/16 that sees bit planes, not pixels.

Every 8-bit RGB image is split into 24 binary planes (3 channels x 8 bits), and
the ViT's patch embedding is widened from 3 to 24 input channels:

    plane[c*8 + k] = (pixel[c] >> k) & 1          k = 0 (LSB) .. 7 (MSB)

The 24-channel patch embedding is initialised so that, at step 0, it is
*exactly* the pretrained RGB model. A pixel is the weighted sum of its planes,
v = sum_k 2^k b_k, so folding 2^k / (255 * std) into the conv weights and the
ImageNet mean into the bias reproduces the normalised-RGB projection bit for
bit. Fine-tuning then starts from ImageNet performance and is free to re-weight
the planes -- e.g. lean on the MSBs, which carry shape and lesion structure,
and discount the LSBs, which are mostly sensor noise and JPEG artefacts.

After training, the CLS embeddings (the 768-d vector feeding the head) are
dumped for train / val / test, which is what qsvm.py classifies.

    python train_bitplane_vit.py                     # 24 planes, folded init
    python train_bitplane_vit.py --planes 4          # top 4 bits per channel only
    python train_bitplane_vit.py --plane-init random # no RGB-equivalent init

Same split, seed and metrics as train_vit.py, so the numbers are comparable.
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
from train_vit import IMAGENET_MEAN, IMAGENET_STD, SEED, TEST_SPLIT, VAL_SPLIT, evaluate


# --------------------------------------------------------------------------- #
# bit planes
# --------------------------------------------------------------------------- #
class BitPlaneSplit(nn.Module):
    """uint8 (B, 3, H, W) -> float (B, 3*planes, H, W) of {0, 1}.

    Runs on the GPU inside the model, so the DataLoader only moves uint8 --
    a quarter of the bytes of a float RGB tensor and 1/32 of 24 float planes.
    Keeps the top `planes` bits of each channel (8 = all of them).
    """

    def __init__(self, planes: int = 8):
        super().__init__()
        self.planes = planes
        self.register_buffer("shifts", torch.arange(8 - planes, 8, dtype=torch.uint8),
                             persistent=False)

    def forward(self, x):
        b, c, h, w = x.shape
        bits = (x.unsqueeze(2) >> self.shifts.view(1, 1, -1, 1, 1)) & 1
        return bits.reshape(b, c * self.planes, h, w).float()


class BitPlaneViT(nn.Module):
    def __init__(self, num_classes: int, planes: int = 8, plane_init: str = "fold",
                 pretrained: bool = True, patch_kernel: int = 16, patch_stride: int = 16):
        super().__init__()
        self.split = BitPlaneSplit(planes)
        self.vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)

        old = self.vit.conv_proj                                  # Conv2d(3, 768, 16, 16)
        new = nn.Conv2d(3 * planes, old.out_channels, old.kernel_size, old.stride)
        if plane_init == "fold":
            self._fold_rgb_into_planes(old, new, planes)
        elif plane_init != "random":
            raise ValueError(f"plane_init must be 'fold' or 'random', got {plane_init!r}")
        if patch_kernel != old.kernel_size[0]:
            new = self._overlap(new, patch_kernel)
        if patch_stride != old.stride[0]:
            new = self._restride(new, patch_stride)
        self.patch_kernel, self.patch_stride = patch_kernel, patch_stride
        self.vit.conv_proj = new
        self.vit.heads.head = nn.Linear(self.vit.heads.head.in_features, num_classes)
        self.head_drop = nn.Dropout(0.0)          # off unless set_dropout(); no parameters

    @torch.no_grad()
    def _restride(self, conv, s):
        """Smaller patch stride = more, overlapping tokens (16 px kernel at stride 8 ->
        27 x 27 = 729 patches instead of 14 x 14 = 196). The kernel keeps its pretrained
        weights; the 14 x 14 position embedding is resized bicubically to the new grid
        (align_corners: the old patch centres land exactly on every other new one)."""
        new = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, s, conv.padding)
        new.weight.copy_(conv.weight)
        new.bias.copy_(conv.bias)
        enc = self.vit.encoder
        old_side = int((enc.pos_embedding.shape[1] - 1) ** 0.5)
        side = (self.vit.image_size + 2 * conv.padding[0] - conv.kernel_size[0]) // s + 1
        pe = enc.pos_embedding
        grid = pe[:, 1:].reshape(1, old_side, old_side, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(side, side), mode="bicubic", align_corners=True)
        enc.pos_embedding = nn.Parameter(torch.cat([pe[:, :1], grid.flatten(2).transpose(1, 2)], 1))
        self.vit.seq_length = 1 + side * side
        return new

    def embed(self, x):
        """uint8 images -> patch tokens (b, n_patches, d). Same as torchvision's
        _process_input, without its assumption that the grid is image_size // 16."""
        return self.vit.conv_proj(self.split(x)).flatten(2).transpose(1, 2)

    @staticmethod
    @torch.no_grad()
    def _overlap(conv, k):
        """Overlapping patch embedding: a k x k kernel at the same stride, padded so the
        token grid stays 14 x 14. Each token sees (k - stride) / 2 extra pixels on every
        side. The old 16 x 16 kernel goes in the centre with zeros around it, so at init
        the model is exactly the non-overlapping one; training decides how much of the
        neighbouring pixels to use."""
        s = conv.stride[0]
        assert k > s and (k - s) % 2 == 0, "kernel must exceed the stride by an even amount"
        pad = (k - s) // 2
        new = nn.Conv2d(conv.in_channels, conv.out_channels, k, s, padding=pad)
        new.weight.zero_()
        new.weight[:, :, pad:pad + s, pad:pad + s] = conv.weight
        new.bias.copy_(conv.bias)
        return new

    @staticmethod
    @torch.no_grad()
    def _fold_rgb_into_planes(old, new, planes):
        """Make the plane conv equal to the pretrained conv on normalised RGB.

        conv((v/255 - mean)/std) = sum_c sum_k W_c * 2^k/(255 std_c) * b_ck
                                   + (bias - sum_c W_c.sum() * mean_c/std_c)
        With planes < 8 the dropped LSBs just read as zero, i.e. a posterised image.
        """
        mean = torch.tensor(IMAGENET_MEAN)
        std = torch.tensor(IMAGENET_STD)
        w = old.weight                                            # (768, 3, 16, 16)
        bits = torch.arange(8 - planes, 8, dtype=torch.float32)
        for c in range(3):
            for j, k in enumerate(bits):
                new.weight[:, c * planes + j] = w[:, c] * (2.0 ** k) / (255.0 * std[c])
        new.bias.copy_(old.bias - (w.sum(dim=(2, 3)) * (mean / std)).sum(dim=1))

    def features(self, x):
        """CLS embedding after the final LayerNorm -- the head's input."""
        x = self.embed(x)
        cls = self.vit.class_token.expand(x.shape[0], -1, -1)
        x = self.vit.encoder(torch.cat([cls, x], dim=1))
        return x[:, 0]

    def forward(self, x):
        return self.vit.heads(self.head_drop(self.features(x)))

    def set_dropout(self, p: float):
        """Dropout rate p everywhere the model has a dropout layer: after the patch +
        position embedding, inside every ViT MLP and after its attention, on the inserted
        Mamba blocks' output and before the classifier. All are 0 by default (ImageNet
        fine-tuning setting); dropout only acts in training mode."""
        n = 0
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.p, n = p, n + 1
        return n

    def head_params(self):
        return list(self.vit.heads.parameters())


# --------------------------------------------------------------------------- #
def build_transforms(img_size, train):
    """Same geometry and augmentation as train_vit.py, but ends in uint8.

    No ToTensor/Normalize: bit planes need the raw 0-255 integers, and the
    split happens on the GPU.
    """
    base = [transforms.Resize((img_size, img_size))]
    if not train:
        return transforms.Compose(base + [transforms.PILToTensor()])
    return transforms.Compose(base + [
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.11)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
        transforms.PILToTensor(),
    ])


@torch.no_grad()
def extract(model, loader, device, amp_dtype, use_amp):
    model.eval()
    feats, labels = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            f = model.features(x.to(device, non_blocking=True))
        feats.append(f.float().cpu())
        labels.append(y)
    return torch.cat(feats).numpy(), torch.cat(labels).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/leafdata_320")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--planes", type=int, default=8, choices=range(1, 9),
                    help="most-significant bits kept per channel")
    ap.add_argument("--plane-init", default="fold", choices=["fold", "random"])
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--lr-embed", type=float, default=2e-4,
                    help="patch-embedding lr; it is the layer that changed shape")
    ap.add_argument("--lr-head", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--label-smooth", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--tag", default=None, help="file name suffix, e.g. 'e30'")
    a = ap.parse_args()

    torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    stem = f"bitplane_vit_p{a.planes}_{a.plane_init}" + (f"_{a.tag}" if a.tag else "")
    out = Path("models")
    ckpt_path = out / f"{stem}.pt"
    out.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- data --
    samples, class_names, _ = pdata.load_sources(a.data)
    num_classes = len(class_names)
    tr_i, va_i, te_i = pdata.stratified_indices(
        [y for _, y in samples], VAL_SPLIT, TEST_SPLIT, seed=SEED)

    base_train = pdata.FlatImageDataset(samples, class_names, build_transforms(a.img_size, True))
    base_eval = pdata.FlatImageDataset(samples, class_names, build_transforms(a.img_size, False))
    common = dict(num_workers=a.workers, pin_memory=use_amp)
    if a.workers > 0:
        common.update(persistent_workers=True, prefetch_factor=4)
    train_loader = DataLoader(Subset(base_train, tr_i), batch_size=a.batch,
                              shuffle=True, drop_last=True, **common)
    loaders = {name: DataLoader(Subset(base_eval, idx), batch_size=a.batch, **common)
               for name, idx in (("train", tr_i), ("val", va_i), ("test", te_i))}

    # --------------------------------------------------------------- model --
    model = BitPlaneViT(num_classes, a.planes, a.plane_init).to(device)
    embed = list(model.vit.conv_proj.parameters())
    special = {id(p) for p in embed + model.head_params()}
    backbone = [p for p in model.parameters() if id(p) not in special]
    groups = [{"params": backbone, "lr": a.lr_backbone},
              {"params": embed, "lr": a.lr_embed},
              {"params": model.head_params(), "lr": a.lr_head}]

    print(f"device       {torch.cuda.get_device_name(0) if use_amp else device}")
    print(f"input        {3 * a.planes} bit planes (top {a.planes} bits x RGB), "
          f"init={a.plane_init}")
    print(f"parameters   {sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    print(f"data         {num_classes} classes | train {len(tr_i):,} "
          f"val {len(va_i):,} test {len(te_i):,}\n")

    criterion = nn.CrossEntropyLoss(label_smoothing=a.label_smooth)
    optimizer = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in groups], epochs=a.epochs,
        steps_per_epoch=len(train_loader), pct_start=0.25)

    # ------------------------------------------------------------- training --
    history, best_acc, best_epoch, no_gain = [], 0.0, -1, 0
    t_start = time.time()
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tot_loss = correct = seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(x); loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
            tot_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item(); seen += y.size(0)

        va = evaluate(model, loaders["val"], class_names, device, amp_dtype, use_amp)
        history.append({"epoch": epoch, "train_loss": tot_loss / seen,
                        "train_acc": correct / seen, "val_acc": va["class_acc"]})
        flag = ""
        if va["class_acc"] > best_acc:
            best_acc, best_epoch, no_gain = va["class_acc"], epoch, 0
            torch.save({"model_state": model.state_dict(), "class_names": class_names,
                        "planes": a.planes, "plane_init": a.plane_init,
                        "img_size": a.img_size, "val_acc": best_acc, "epoch": epoch,
                        "seed": SEED}, ckpt_path)
            flag = "  <- best, saved"
        else:
            no_gain += 1
        print(f"epoch {epoch:3d}/{a.epochs}  train {tot_loss/seen:.4f}/{correct/seen*100:5.2f}%   "
              f"val {va['class_acc']*100:5.2f}%   {time.time()-t0:5.1f}s{flag}")
        if a.patience and no_gain >= a.patience:
            print(f"\nearly stop: no val gain for {a.patience} epochs")
            break

    mins = (time.time() - t_start) / 60
    print(f"\ntrained in {mins:.1f} min | best val {best_acc*100:.2f}% @ epoch {best_epoch}")

    # ----------------------------------------------------------------- test --
    model.load_state_dict(torch.load(ckpt_path, map_location=device,
                                     weights_only=False)["model_state"])
    te = evaluate(model, loaders["test"], class_names, device, amp_dtype, use_amp)
    print(f"\nTEST (linear head)  class {te['class_acc']*100:.2f}%  "
          f"species {te['species_acc']*100:.2f}%  binary {te['binary_acc']*100:.2f}%")

    # ------------------------------------------------- features for the QSVM --
    feats = {}
    for name, loader in loaders.items():
        feats[f"X_{name}"], feats[f"y_{name}"] = extract(model, loader, device, amp_dtype, use_amp)
    np.savez(out / f"{stem}_features.npz", class_names=np.array(class_names), **feats)
    np.savez(out / f"{stem}_preds.npz", y_pred=te["y_pred"], y_true=te["y_true"],
             class_names=np.array(class_names))
    (out / f"{stem}_results.json").write_text(json.dumps({
        "arch": "bitplane_vit_b_16", "planes": a.planes, "plane_init": a.plane_init,
        "params_trainable": sum(p.numel() for p in model.parameters()),
        "minutes": mins, "best_val_acc": best_acc, "best_epoch": best_epoch,
        "test": {k: v for k, v in te.items() if k not in ("y_pred", "y_true")},
        "history": history,
    }, indent=2), encoding="utf-8")
    print(f"checkpoint -> {ckpt_path}\nfeatures   -> {out / f'{stem}_features.npz'}")


if __name__ == "__main__":
    main()
