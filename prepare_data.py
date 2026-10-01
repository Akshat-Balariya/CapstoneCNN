"""Dataset preparation and unified loading for the plant-disease CNN.

Two sources with two different on-disk shapes:

  LeafData (Mendeley "Plant Leaves for Image Classification")
      Mango (P0)/diseased/0012_0246.JPG          <- NESTED: species / condition
      12 species x {healthy, diseased} = 22 classes, 4502 images, 6000x4000 px

  PlantVillage (spMohanty/PlantVillage-Dataset)
      raw/color/Tomato___Early_blight/xxx.JPG    <- FLAT: species___label
      38 classes, 54305 images, 256x256 px

This module does two jobs the notebook should not have to care about:

1. Flattens both shapes into one `Species___label` namespace. Pointing
   torchvision's ImageFolder straight at LeafData is a trap: ImageFolder treats
   only the FIRST level as classes, so you would get 12 species classes with
   healthy and diseased silently merged inside each one.

2. Pre-resizes LeafData once into a cache. Measured: decoding and resizing one
   6000x4000 JPEG costs 141 ms, against 2.3 ms of GPU forward+backward per image
   at 224 px, so the GPU idles ~98% of every uncached epoch. Shrinking the short
   side to 320 px turns 6.81 GB into 98 MB and the per-image cost to 1.3 ms.

   Note the cache is pure compute reuse - the model sees identical 224x224 input
   either way. It just avoids redoing the same downscale once per epoch. Putting
   Image.draft() in the transform instead gets you to 19.3 ms without a cache,
   which is a reasonable middle ground if disk space is tight.

CLI:
    python prepare_data.py --leaf "D:/LeafData" --out data/leafdata_320
    python prepare_data.py --leaf "D:/LeafData" --out data/leafdata_320 --size 384 --force
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True          # a few PlantVillage JPEGs are clipped

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# The Mendeley folders carry a plant id we do not want in the label, and one typo.
_PLANT_ID_RE = re.compile(r"\s*\(P\d+\)\s*$", re.IGNORECASE)
SPECIES_ALIASES = {"Gauva": "Guava"}            # source spelling -> corrected

SEP = "___"                                     # PlantVillage's species/label separator


# --------------------------------------------------------------------------- #
# naming
# --------------------------------------------------------------------------- #
def canon_species(folder_name: str) -> str:
    """'Alstonia Scholaris (P2)' -> 'Alstonia_Scholaris';  'Gauva (P3)' -> 'Guava'."""
    name = _PLANT_ID_RE.sub("", folder_name).strip()
    name = SPECIES_ALIASES.get(name, name)
    return name.replace(" ", "_")


def canon_class(folder_name: str) -> str:
    """Normalise an already-flat class folder ('Pepper,_bell___healthy' stays put)."""
    return folder_name.strip().replace(" ", "_")


def split_label(class_name: str) -> tuple[str, str]:
    """'Mango___diseased' -> ('Mango', 'diseased'). Falls back to ('', whole)."""
    if SEP in class_name:
        species, label = class_name.split(SEP, 1)
        return species, label
    return "", class_name


def is_healthy(class_name: str) -> bool:
    """True for the healthy side of either dataset's naming."""
    return split_label(class_name)[1].lower() == "healthy"


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
def _images_in(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def _subdirs(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith("."))


def detect_layout(root: Path) -> str:
    """'flat' if root/<class>/*.jpg, 'nested' if root/<species>/<condition>/*.jpg."""
    flat_hits = nested_hits = 0
    for d in _subdirs(root):
        if _images_in(d):
            flat_hits += 1
        elif any(_images_in(s) for s in _subdirs(d)):
            nested_hits += 1
    if not flat_hits and not nested_hits:
        raise SystemExit(f"no class subfolders with images under {root}")
    return "nested" if nested_hits > flat_hits else "flat"


def discover(root: Path) -> list[tuple[Path, str]]:
    """Walk a dataset root and return [(image_path, flat_class_name), ...].

    Handles both layouts, so LeafData can also be read in place (slowly) without
    building the cache first.
    """
    root = Path(root)
    if not root.is_dir():
        raise SystemExit(f"dataset root does not exist: {root}")

    out: list[tuple[Path, str]] = []
    if detect_layout(root) == "nested":
        for species_dir in _subdirs(root):
            species = canon_species(species_dir.name)
            for cond_dir in _subdirs(species_dir):
                cls = f"{species}{SEP}{cond_dir.name.strip().lower()}"
                out += [(p, cls) for p in _images_in(cond_dir)]
    else:
        for cls_dir in _subdirs(root):
            cls = canon_class(cls_dir.name)
            out += [(p, cls) for p in _images_in(cls_dir)]
    return out


# --------------------------------------------------------------------------- #
# cache builder
# --------------------------------------------------------------------------- #
def _resize_one(job: tuple[str, str, int, int]) -> str | None:
    src, dst, size, quality = job
    try:
        with Image.open(src) as im:
            # draft() lets libjpeg downscale during DCT decode (1/2, 1/4, 1/8 scale).
            # On a 6000x4000 -> 320 job this alone is worth roughly 8x.
            im.draft("RGB", (size * 2, size * 2))
            im = im.convert("RGB")
            w, h = im.size
            if min(w, h) > size:
                scale = size / min(w, h)
                im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                               Image.LANCZOS)
            im.save(dst, "JPEG", quality=quality, optimize=True)
    except Exception as e:                       # keep going; report at the end
        return f"{src}: {type(e).__name__}: {e}"
    return None


def build_cache(src_root: Path, out_root: Path, size: int = 320,
                workers: int | None = None, quality: int = 92,
                force: bool = False) -> Path:
    """Resize every image under `src_root` into a flat `out_root/<class>/` cache."""
    src_root, out_root = Path(src_root), Path(out_root)
    pairs = discover(src_root)
    if not pairs:
        raise SystemExit(f"found no images under {src_root}")

    jobs, skipped = [], 0
    for p, cls in pairs:
        cls_dir = out_root / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        dst = cls_dir / (p.stem + ".jpg")
        if dst.exists() and not force:
            skipped += 1
            continue
        jobs.append((str(p), str(dst), size, quality))

    print(f"source  {src_root}")
    print(f"cache   {out_root}  (short side {size} px, quality {quality})")
    print(f"images  {len(pairs):,} total | {skipped:,} already cached | {len(jobs):,} to do")
    if not jobs:
        print("cache is already complete")
        return out_root

    workers = workers or min(16, (os.cpu_count() or 4))
    errors, done = [], 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_resize_one, j) for j in jobs]
        for f in as_completed(futures):
            err = f.result()
            if err:
                errors.append(err)
            done += 1
            if done % 200 == 0 or done == len(jobs):
                print(f"\r  {done:,}/{len(jobs):,}", end="", flush=True)
    print()

    if errors:
        print(f"\n{len(errors)} file(s) failed:")
        for e in errors[:10]:
            print("   ", e)

    before = sum(os.path.getsize(p) for p, _ in pairs)
    after = sum(f.stat().st_size for f in out_root.rglob("*.jpg"))
    print(f"size    {before / 1024**3:.2f} GB -> {after / 1024**3:.3f} GB "
          f"({before / max(after, 1):.0f}x smaller)")
    return out_root


# --------------------------------------------------------------------------- #
# unified dataset
# --------------------------------------------------------------------------- #
class FlatImageDataset(Dataset):
    """ImageFolder-compatible view over an explicit (path, label) list.

    Exposes `.classes`, `.samples` and `.targets` so the rest of the notebook --
    stratified split, class-balance chart, confusion matrix -- works unchanged.
    """

    def __init__(self, samples, classes, transform=None):
        self.samples = samples                              # [(path, class_idx)]
        self.classes = list(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.targets = [t for _, t in samples]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, target = self.samples[i]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, target


def load_sources(roots, cap_per_class: int | None = None, seed: int = 42):
    """Merge one or more dataset roots into a single label space.

    Returns (samples, classes, per_source_counts). `cap_per_class` subsamples any
    over-represented class -- useful when mixing LeafData (4.5k images) with
    PlantVillage (54k), where an uncapped union is 92% PlantVillage.
    """
    roots = [Path(r) for r in ([roots] if isinstance(roots, (str, Path)) else roots)]

    per_source, pairs = {}, []
    for r in roots:
        found = discover(r)
        if not found:
            raise SystemExit(f"found no images under {r}")
        per_source[str(r)] = len(found)
        pairs += found

    classes = sorted({c for _, c in pairs})
    idx = {c: i for i, c in enumerate(classes)}

    if cap_per_class:
        rng = np.random.default_rng(seed)
        by_class: dict[str, list[Path]] = {}
        for p, c in pairs:
            by_class.setdefault(c, []).append(p)
        pairs = []
        for c, ps in by_class.items():
            if len(ps) > cap_per_class:
                keep = sorted(rng.choice(len(ps), cap_per_class, replace=False))
                ps = [ps[i] for i in keep]
            pairs += [(p, c) for p in ps]

    pairs.sort(key=lambda t: (t[1], str(t[0])))
    samples = [(str(p), idx[c]) for p, c in pairs]
    return samples, classes, per_source


def summarise(samples, classes) -> None:
    counts = Counter(t for _, t in samples)
    healthy = sum(n for i, n in counts.items() if is_healthy(classes[i]))
    species = sorted({split_label(c)[0] for c in classes} - {""})
    print(f"classes  {len(classes)}   species {len(species)}   images {len(samples):,}")
    print(f"healthy  {healthy:,} ({healthy / len(samples):.1%})   "
          f"diseased {len(samples) - healthy:,}")
    lo, hi = min(counts.values()), max(counts.values())
    print(f"balance  smallest class {lo:,}   largest {hi:,}   ratio {hi / max(lo, 1):.1f}x")


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leaf", default=r"D:/LeafData", help="LeafData root (nested layout)")
    ap.add_argument("--out", default="data/leafdata_320", help="cache directory to write")
    ap.add_argument("--size", type=int, default=320, help="cached short side in px")
    ap.add_argument("--quality", type=int, default=92, help="cached JPEG quality")
    ap.add_argument("--workers", type=int, default=None, help="parallel resize processes")
    ap.add_argument("--force", action="store_true", help="rebuild images already cached")
    a = ap.parse_args(argv)

    out = build_cache(Path(a.leaf), Path(a.out), a.size, a.workers, a.quality, a.force)
    samples, classes, _ = load_sources(out)
    print()
    summarise(samples, classes)
    return 0


if __name__ == "__main__":
    sys.exit(main())


def stratified_indices(targets, val_frac, test_frac, seed=42):
    """Per-class shuffle and slice, so every class keeps its proportions.

    Byte-identical to the copy in plant_disease_cnn.ipynb. Kept here so that a
    second model (e.g. the ViT fine-tune) provably trains and is evaluated on the
    exact same split -- otherwise the two accuracies are not comparable.
    """
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_te = int(round(n * test_frac))
        n_va = int(round(n * val_frac))
        if n >= 3:                       # keep tiny classes present in every split
            n_te, n_va = max(1, n_te), max(1, n_va)
        te.extend(idx[:n_te])
        va.extend(idx[n_te:n_te + n_va])
        tr.extend(idx[n_te + n_va:])
    return sorted(tr), sorted(va), sorted(te)
