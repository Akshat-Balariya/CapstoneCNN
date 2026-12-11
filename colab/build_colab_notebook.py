"""Build the Google Colab notebook: data pipeline, bit-plane split and MSB experiments.

    <CapstoneCNN venv python> build_colab_notebook.py [--project <repo root>]

-> LeafData_pipeline_bitplanes_colab.ipynb (next to this script)

The notebook runs with no data at all (one real test leaf is embedded as base64), or on
the full leafdata_320 folder from Google Drive or an uploaded zip. Results of the MSB
experiments and the per-class image counts are read from the project here and embedded,
so the notebook needs no checkpoints.
"""
import argparse
import base64
import io
import json
from pathlib import Path

import nbformat as nbf
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--project", default=str(Path(__file__).resolve().parents[1]))
a = ap.parse_args()
PROJ = Path(a.project)
OUT = Path(__file__).parent / "LeafData_pipeline_bitplanes_colab.ipynb"

# ------------------------------------------------------------------ embedded data
cache = PROJ / "data/bgrand_cache"
names = sorted(p.name for p in (PROJ / "data/leafdata_320").iterdir() if p.is_dir())
counts = {n: sum(1 for f in (PROJ / "data/leafdata_320" / n).iterdir() if f.is_file()) for n in names}
labels = np.load(cache / "test_labels.npy")
idx = int(np.where(labels == names.index("Guava___diseased"))[0][3])
leaf = np.array(np.load(cache / "test_images.npy", mmap_mode="r")[idx])
buf = io.BytesIO(); Image.fromarray(leaf).save(buf, "PNG", optimize=True)
LEAF_B64 = base64.b64encode(buf.getvalue()).decode()

RUNS = [("all 8 bits, 16 px patches", "bitplane_vit_mamba_robust"),
        ("top 4 bits, 16 px patches", "bitplane_vit_mamba_robust_p4"),
        ("top 4, kernel 24", "bitplane_vit_mamba_robust_p4_k24"),
        ("top 4, stride 8", "bitplane_vit_mamba_robust_p4_s8"),
        ("top 4, stride 8, balanced x2", "bitplane_vit_mamba_robust_p4_s8_bal_r2"),
        ("top 4, stride 8, balanced^0.5 x2", "bitplane_vit_mamba_robust_p4_s8_bal0.5_r2"),
        ("top 4, stride 8, balanced x2, dropout 0.1", "bitplane_vit_mamba_robust_p4_s8_bal_r2_do0.1")]
results = {}
for label, stem in RUNS:
    d = json.loads((PROJ / f"models/{stem}_results.json").read_text())
    t = d["test"]
    results[label] = {"planes": 8 if "_p4" not in stem else 4,
                      "species_acc": round(t["species_acc"] * 100, 3),
                      "healthy_vs_diseased_acc": round(t["binary_acc"] * 100, 3),
                      **{k: round(v * 100, 3) for k, v in d["test_backgrounds"].items()}}

# ------------------------------------------------------------------ cells
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Plant-leaf disease data pipeline, bit-plane input and MSB experiments

Companion notebook for the bit-plane ViT-Mamba paper. It shows, step by step:

1. **How the data is set up**: LeafData folders, label flattening, the 320 px cache, the stratified split.
2. **How it is processed**: leaf masks, random backgrounds, the two-view pairs, the shared augmentation.
3. **How it is sampled**: plain shuffle vs the class-balanced sampler ($P(i) \propto 1/n_c^{\,p}$).
4. **The bit-plane split**: every RGB pixel becomes 24 binary planes; the model keeps the top 4 bits (MSBs) of each channel, 12 planes.
5. **The MSB experiments**: all 8 bits vs top 4 bits under the same recipe, and the later runs on the top-4 input.

**Runs anywhere.** With no data it uses one real test leaf embedded in the notebook. For the full
walk-through point it at the `leafdata_320` folder (22 class folders, about 98 MB) on Google Drive or
upload it as a zip. Training is not run here: the MSB numbers are the saved test results of the project's runs.
""")

md("## 0. Setup\nEverything used here is preinstalled on Colab (numpy, matplotlib, OpenCV, PyTorch, torchvision).")
code(r"""
import base64, io, json, os, re, zipfile
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
SEED = 42
IN_COLAB = "google.colab" in str(get_ipython())
print("torch", torch.__version__, "| GPU:", torch.cuda.is_available(), "| Colab:", IN_COLAB)
""")

md(r"""
## 1. Choose the data source

* `"sample"`: no download; one embedded test leaf (Guava, diseased) plus the real per-class counts.
* `"drive"`: mounts Google Drive and reads `DRIVE_DIR` (a folder holding the 22 `Species___label` folders).
* `"upload"`: asks for a zip of that folder.
""")
code(r"""
DATA_SOURCE = "sample"                       # "sample" | "drive" | "upload"
DRIVE_DIR = "/content/drive/MyDrive/leafdata_320"
LOCAL_DIR = "leafdata_320"                   # used when running outside Colab

DATA = None
if DATA_SOURCE == "drive":
    from google.colab import drive
    drive.mount("/content/drive")
    DATA = Path(DRIVE_DIR)
elif DATA_SOURCE == "upload":
    from google.colab import files
    up = files.upload()                      # pick leafdata_320.zip
    zipfile.ZipFile(io.BytesIO(next(iter(up.values())))).extractall("/content/data")
    hits = [p.parent.parent for p in Path("/content/data").rglob("*___*/*") if p.is_file()]
    DATA = Counter(hits).most_common(1)[0][0]
elif Path(LOCAL_DIR).is_dir():
    DATA = Path(LOCAL_DIR)
print("data folder:", DATA or "none, using the embedded sample")
""")

md(r"""
## 2. How the data is set up

**Source.** LeafData (Mendeley, *Plant Leaves for Image Classification*): 12 species photographed on a dark
backdrop at 6000x4000 px, stored as `Species (Pn)/{healthy, diseased}/*.JPG`. Bael has only diseased leaves
and Basil only healthy ones, so there are **22 classes and 4,502 images**.

**Flattening.** `torchvision.datasets.ImageFolder` takes only the first folder level as the class, so pointed
at LeafData it would merge each species' healthy and diseased leaves into one class. The folders are flattened
into `Species___label` names (and the source typo *Gauva* is corrected).
""")
code(r"""
_PLANT_ID_RE = re.compile(r"\s*\(P\d+\)\s*$", re.IGNORECASE)
SPECIES_ALIASES = {"Gauva": "Guava"}
SEP = "___"

def canon_species(folder_name):
    name = _PLANT_ID_RE.sub("", folder_name).strip()
    return SPECIES_ALIASES.get(name, name).replace(" ", "_")

for raw, cond in [("Mango (P0)", "diseased"), ("Gauva (P3)", "healthy"), ("Alstonia Scholaris (P2)", "diseased")]:
    print(f"{raw + '/' + cond:34s} ->  {canon_species(raw)}{SEP}{cond}")
""")

md(r"""
**Resize cache.** Decoding one 6000x4000 JPEG takes about 141 ms against 2.3 ms of GPU work per image, so the
images are resized once (short side 320 px, Lanczos, JPEG quality 92, using libjpeg's draft decode).
That shrinks 6.81 GB to 98 MB and the per-image load to 1.3 ms. The cache is `leafdata_320`.
The function below is the one used to build it (only needed if you start from the original photos).
""")
code(r"""
def resize_one(src, dst, size=320, quality=92):
    with Image.open(src) as im:
        im.draft("RGB", (size * 2, size * 2))      # libjpeg downscales during decode
        im = im.convert("RGB")
        w, h = im.size
        if min(w, h) > size:
            s = size / min(w, h)
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
        im.save(dst, "JPEG", quality=quality, optimize=True)
""")

code("CLASS_COUNTS = " + json.dumps(counts, indent=1) + r"""

if DATA is not None:
    CLASS_NAMES = sorted(p.name for p in DATA.iterdir() if p.is_dir())
    SAMPLES = [(f, i) for i, c in enumerate(CLASS_NAMES) for f in sorted((DATA / c).iterdir()) if f.is_file()]
    CLASS_COUNTS = dict(zip(CLASS_NAMES, np.bincount([y for _, y in SAMPLES], minlength=len(CLASS_NAMES)).tolist()))
CLASS_NAMES = sorted(CLASS_COUNTS)
n = np.array([CLASS_COUNTS[c] for c in CLASS_NAMES])
healthy = np.array([c.endswith("healthy") for c in CLASS_NAMES])
print(f"{len(CLASS_NAMES)} classes, {n.sum():,} images | healthy {n[healthy].sum():,}, diseased {n[~healthy].sum():,}"
      f" | class sizes {n.min()} to {n.max()}")

fig, ax = plt.subplots(figsize=(10, 3.4))
ax.bar(range(len(n)), n, color=[BLUE if h else ORANGE for h in healthy], width=0.75)
ax.set_xticks(range(len(n)), [c.replace("___", "\n").replace("_", " ") for c in CLASS_NAMES], rotation=90, fontsize=7)
ax.set_ylabel("images"); ax.set_title("Images per class (blue = healthy, orange = diseased)")
plt.tight_layout(); plt.show()
""")

md(r"""
**Stratified split.** Each class is shuffled with seed 42 and sliced 70 / 15 / 15, so every class keeps its
proportions in train, validation and test. Every model in the project uses this one split, which is what makes
their accuracies comparable: **train 3,148, val 677, test 677**.
""")
code(r"""
def stratified_indices(targets, val_frac=0.15, test_frac=0.15, seed=SEED):
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        k = len(idx)
        n_te, n_va = int(round(k * test_frac)), int(round(k * val_frac))
        if k >= 3:
            n_te, n_va = max(1, n_te), max(1, n_va)
        te.extend(idx[:n_te]); va.extend(idx[n_te:n_te + n_va]); tr.extend(idx[n_te + n_va:])
    return sorted(tr), sorted(va), sorted(te)

targets = np.repeat(np.arange(len(CLASS_NAMES)), n)      # same order as the sorted folder listing
SPLIT = dict(zip(("train", "val", "test"), stratified_indices(targets)))
for k, v in SPLIT.items():
    print(f"{k:5s} {len(v):5,d}")
""")

md(r"""
## 3. How the data is processed

Each image is resized to 224x224 and a **leaf mask** is computed. The project used three candidates per image
(GrabCut, SAM with a point prompt on the greenest area, SAM with point + box) and kept the smallest mask covering
2-90 % of the frame, because the failures were always the backdrop being included. SAM needs a 2.5 GB checkpoint,
so this notebook shows the **GrabCut** candidate, which is the same code the project used.
""")
code("LEAF_B64 = " + repr(LEAF_B64) + r"""

def load_224(path):
    return np.asarray(Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR))

def leaf_mask(img):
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
        out[:] = 255
    return out > 0

if DATA is not None:                                 # a few test leaves from different classes
    rng = np.random.default_rng(0)
    pick = [i for i in SPLIT["test"] if SAMPLES[i][0].parent.name.endswith("diseased")]
    LEAVES = [load_224(SAMPLES[i][0]) for i in rng.choice(pick, 4, replace=False)]
else:
    LEAVES = [np.asarray(Image.open(io.BytesIO(base64.b64decode(LEAF_B64))).convert("RGB"))]
LEAF = LEAVES[0]
MASKS = [leaf_mask(im) for im in LEAVES]

fig, axs = plt.subplots(2, len(LEAVES), figsize=(2.6 * len(LEAVES), 5.2), squeeze=False)
for j, (im, m) in enumerate(zip(LEAVES, MASKS)):
    axs[0, j].imshow(im); axs[1, j].imshow(m, cmap="gray")
    axs[1, j].set_xlabel(f"mask covers {m.mean():.0%}")
for a in axs.ravel(): a.set_xticks([]); a.set_yticks([])
axs[0, 0].set_ylabel("224x224 leaf"); axs[1, 0].set_ylabel("GrabCut mask")
plt.tight_layout(); plt.show()
""")

md(r"""
**Random backgrounds and two views.** The models first learned the dark LeafData backdrop, so on real field
photos they failed. During training every leaf is cut out with its mask and shown **twice in the same step**:

* view A: the original image, or the leaf on a random background (p = 0.7)
* view B: the leaf on another random background, or on the flat backdrop colour (p = 0.25)

Random backgrounds are solid, gradient, blotchy noise or speckle, with a few coloured patches. Both views then
get **one shared augmentation draw** (crop, flips, rotation, colour jitter), so the only difference between them
is the background. The loss is $\tfrac12(\mathrm{CE}_A+\mathrm{CE}_B) + \lambda\,\mathrm{KL}_{\mathrm{sym}}(p_A, p_B)$,
which penalises any information the model takes from the background.
""")
code(r"""
P_REPLACE, P_FLAT, BACKDROP = 0.7, 0.25, (42, 45, 49)

def colour(rng):
    return rng.integers(0, 256, 3).astype(np.float32)

def training_background(rng):
    kind = rng.integers(4)
    if kind == 0:                                                    # solid
        bg = np.ones((224, 224, 3), np.float32) * colour(rng)
    elif kind == 1:                                                  # linear gradient
        a = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:224, 0:224] / 223
        t = np.cos(a) * xx + np.sin(a) * yy
        t = ((t - t.min()) / (t.max() - t.min()))[..., None]
        bg = colour(rng) * (1 - t) + colour(rng) * t
    elif kind == 2:                                                  # blotchy noise
        k = int(rng.integers(3, 20))
        bg = cv2.resize(rng.integers(0, 256, (k, k, 3)).astype(np.float32), (224, 224), interpolation=cv2.INTER_CUBIC)
    else:                                                            # speckle
        bg = colour(rng) + rng.normal(0, rng.uniform(5, 50), (224, 224, 3)).astype(np.float32)
    bg = np.ascontiguousarray(bg, np.float32)
    for _ in range(int(rng.integers(0, 5))):                         # patches
        h, w = rng.integers(10, 70, 2)
        y, x = rng.integers(0, 224 - h), rng.integers(0, 224 - w)
        bg[y:y + h, x:x + w] = colour(rng)
    return bg.clip(0, 255)

def composite(img, mask, bg):
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 0)[..., None]
    return np.uint8(img * alpha + bg * (1 - alpha))

AUG = v2.Compose([v2.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.11)),
                  v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(), v2.RandomRotation(15),
                  v2.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03)])

def make_pair(img, mask, rng):
    a = composite(img, mask, training_background(rng)) if rng.random() < P_REPLACE else img
    bg_b = (np.broadcast_to(np.array(BACKDROP, np.float32), img.shape) if rng.random() < P_FLAT
            else training_background(rng))
    b = composite(img, mask, bg_b)
    chw = lambda x: v2.functional.to_image(np.ascontiguousarray(x))
    a, b = AUG(chw(a), chw(b))                    # one call -> same geometry and jitter for both
    return a.permute(1, 2, 0).numpy(), b.permute(1, 2, 0).numpy()

torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
fig, axs = plt.subplots(2, 6, figsize=(13, 4.6))
for j in range(6):
    A, B = make_pair(LEAF, MASKS[0], rng)
    axs[0, j].imshow(A); axs[1, j].imshow(B)
for a in axs.ravel(): a.set_xticks([]); a.set_yticks([])
axs[0, 0].set_ylabel("view A"); axs[1, 0].set_ylabel("view B")
fig.suptitle("Six training draws of one leaf: each column is one pair (same crop/flip/rotation, different background)")
plt.tight_layout(); plt.show()
""")

md(r"""
**Validation and test conditions.** Validation uses each leaf twice, clean and on a *seeded* random background,
and the checkpoint is picked on the mean of the two (the test set is never used for selection). The test set is
evaluated once under five conditions: the original lab backdrop, a flat dark backdrop, geometric patterns
(unseen kind), **real photo backgrounds** (unseen kind) and a crop of the backdrop alone with no leaf, which should
score near chance.
""")
code(r"""
from sklearn.datasets import load_sample_images                 # two real photos shipped with scikit-learn
photos = [p.astype(np.float32) for p in load_sample_images().images]
rng = np.random.default_rng(7)
img, m = LEAF, MASKS[0]
grown = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
flat = img.copy(); flat[~grown] = BACKDROP
period = int(rng.integers(16, 56)); yy, xx = np.mgrid[0:224, 0:224]
t = ((xx // period + yy // period) % 2)[..., None]
patt = composite(img, m, colour(rng) * t + colour(rng) * (1 - t))
ph = photos[0]; y0, x0 = rng.integers(0, ph.shape[0] - 224), rng.integers(0, ph.shape[1] - 224)
real = composite(img, m, ph[y0:y0 + 224, x0:x0 + 224])
corner = np.tile(img[:40, :40], (6, 6, 1))[:224, :224]
conds = [("original", img), ("flat dark (seen)", flat), ("patterns (unseen)", patt),
         ("real photo (unseen)", real), ("backdrop only", corner)]
fig, axs = plt.subplots(1, 5, figsize=(13, 2.9))
for a, (t_, im) in zip(axs, conds):
    a.imshow(im); a.set_title(t_, fontsize=9); a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.show()
""")

md(r"""
## 4. How the data is sampled

The classes are uneven (77 to 345 images). Three samplers were compared, each drawing **2N leaves per epoch**
with replacement (every draw gets its own background and augmentation, so repeats differ):

* plain shuffle: each leaf once per epoch (N draws), in proportion to class size
* fully balanced: $P(i) \propto 1/n_{c(i)}$, every class drawn equally often
* part-balanced: $P(i) \propto 1/n_{c(i)}^{0.5}$
""")
code(r"""
n_train = np.bincount(targets[SPLIT["train"]], minlength=len(CLASS_NAMES))
N = int(n_train.sum())
expected = {"plain shuffle (N)": n_train.astype(float)}
for p, name in [(1.0, "balanced, p = 1 (2N)"), (0.5, "balanced, p = 0.5 (2N)")]:
    w_leaf = 1.0 / n_train.astype(float) ** p                 # weight of one leaf in each class
    expected[name] = 2 * N * (n_train * w_leaf) / (n_train * w_leaf).sum()

order = np.argsort(n_train)
fig, ax = plt.subplots(figsize=(10, 3.6))
x = np.arange(len(order)); bw = 0.28
for k, (name, v) in enumerate(expected.items()):
    ax.bar(x + (k - 1) * bw, v[order], bw, label=name, color=[GREY, BLUE, ORANGE][k])
ax.set_xticks(x, [CLASS_NAMES[i].replace("___", "\n").replace("_", " ") for i in order], rotation=90, fontsize=7)
ax.set_ylabel("expected draws per epoch"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Expected draws per class per epoch (classes sorted by size)")
plt.tight_layout(); plt.show()

# the sampler as used in training
from torch.utils.data import WeightedRandomSampler
w = 1.0 / n_train[targets[SPLIT["train"]]].astype(np.float64) ** 1.0
sampler = WeightedRandomSampler(torch.as_tensor(w), num_samples=2 * N, replacement=True)
drawn = np.bincount(targets[SPLIT["train"]][list(sampler)], minlength=len(CLASS_NAMES))
print("one real epoch with p = 1: draws per class range", drawn.min(), "to", drawn.max())
""")

md(r"""
## 5. The bit-plane split

An 8-bit channel value is the weighted sum of its bits, $v_c = \sum_{k=0}^{7} 2^k\, b_{c,k}$, with
$b_{c,k} = \lfloor v_c / 2^k \rfloor \bmod 2$. Splitting R, G and B gives **24 binary planes**. The split runs on
the GPU inside the model, so the data loader only moves uint8 images. The layer below is the project's code.
""")
code(r"""
class BitPlaneSplit(torch.nn.Module):
    # uint8 (B, 3, H, W) -> float (B, 3*planes, H, W) of {0, 1}; keeps the top `planes` bits per channel
    def __init__(self, planes=8):
        super().__init__()
        self.planes = planes
        self.register_buffer("shifts", torch.arange(8 - planes, 8, dtype=torch.uint8), persistent=False)

    def forward(self, x):
        b, c, h, w = x.shape
        bits = (x.unsqueeze(2) >> self.shifts.view(1, 1, -1, 1, 1)) & 1
        return bits.reshape(b, c * self.planes, h, w).float()

x = torch.from_numpy(LEAF).permute(2, 0, 1)[None]               # (1, 3, 224, 224) uint8
for p in (8, 4):
    print(f"planes={p}: input {tuple(x.shape)} {x.dtype} -> {tuple(BitPlaneSplit(p)(x).shape)}")
planes = BitPlaneSplit(8)(x)[0].reshape(3, 8, 224, 224).numpy()   # [channel, bit (LSB first), H, W]
""")

code(r"""
fig, axs = plt.subplots(3, 8, figsize=(13, 5.3))
for c, ch in enumerate("RGB"):
    for j, k in enumerate(range(7, -1, -1)):
        a = axs[c, j]
        a.imshow(planes[c, k], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(True); s.set_edgecolor(ORANGE if k >= 4 else "#cccccc"); s.set_linewidth(2.5 if k >= 4 else 0.8)
        if c == 0: a.set_title(f"bit {k}" + (" (MSB)" if k == 7 else " (LSB)" if k == 0 else ""), fontsize=9)
        if j == 0: a.set_ylabel(ch, rotation=0, labelpad=12, fontsize=12, weight="bold")
fig.suptitle("24 bit planes of the leaf. Orange: the top 4 bits per channel kept by the model (12 planes)", fontsize=11)
plt.tight_layout(); plt.show()
""")

md(r"""
The high bits carry the leaf's shape, the lesions and the large colour regions; the low bits look like noise.
Rebuilding the image from a subset $K$ of the planes, $\hat v_c = \sum_{k\in K} 2^k b_{c,k}$, shows how much each
group carries. With only the top 4 bits the image is posterised (16 levels per channel) but the leaf and its lesions
are intact; the 4 LSBs alone are mostly sensor noise and JPEG texture.
""")
code(r"""
keep_top = lambda k: (LEAF >> (8 - k)) << (8 - k)
lsb = (LEAF & 15).astype(np.float32) / 15
recon = [("all 8 bits", keep_top(8)), ("top 4 bits = model input", keep_top(4)), ("top 2 bits", keep_top(2)),
         ("top 1 bit", keep_top(1)), ("4 LSBs only (stretched)", np.uint8(lsb * 255))]
fig, axs = plt.subplots(1, 5, figsize=(13, 3))
for a, (t_, im) in zip(axs, recon):
    a.imshow(im); a.set_title(t_, fontsize=9); a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.show()

# how much of the image each top-k input keeps
def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255 ** 2 / mse) if mse else float("inf")
ks = range(1, 8)
fig, ax = plt.subplots(figsize=(5, 3))
for im, col in zip(LEAVES, [ORANGE, BLUE, GREY, "#00b894"]):
    ax.plot(list(ks), [psnr(im, (im >> (8 - k)) << (8 - k)) for k in ks], "o-", color=col, lw=2, ms=5)
ax.axvline(4, color=ORANGE, ls=":", lw=1); ax.text(4.1, ax.get_ylim()[0] + 2, "model input", color=ORANGE, fontsize=8)
ax.set_xlabel("top k bits kept per channel"); ax.set_ylabel("PSNR vs original (dB)")
ax.set_title("Reconstruction quality from the top k bit planes", fontsize=10)
plt.tight_layout(); plt.show()
""")

md(r"""
**Pretrained weights still apply.** The ViT's patch embedding expects normalised RGB. Because a pixel is a weighted
sum of its planes, the pretrained convolution can be *folded* into a 24-plane (or 12-plane) convolution:

$$\mathrm{conv}\!\left(\frac{v/255-\mu}{\sigma}\right) = \sum_c \sum_k \frac{2^k W_c}{255\,\sigma_c}\, b_{c,k}
  + \Big(\text{bias} - \sum_c \frac{\mu_c}{\sigma_c}\textstyle\sum W_c\Big)$$

so at initialisation the bit-plane model computes *exactly* the RGB model. With the top 4 bits the dropped planes
read as zero, which is the same as feeding the posterised image. The check below uses a random convolution in
place of the ViT-B/16 one (same shapes), to avoid a 330 MB download.
""")
code(r"""
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
torch.manual_seed(0)
old = torch.nn.Conv2d(3, 768, 16, 16)                           # stands in for the pretrained patch embedding

def fold(old, planes):
    new = torch.nn.Conv2d(3 * planes, 768, 16, 16)
    with torch.no_grad():
        w = old.weight
        for c in range(3):
            for j, k in enumerate(range(8 - planes, 8)):
                new.weight[:, c * planes + j] = w[:, c] * (2.0 ** k) / (255.0 * STD[c])
        new.bias.copy_(old.bias - (w.sum(dim=(2, 3)) * (MEAN / STD)).sum(dim=1))
    return new

with torch.no_grad():
    for p in (8, 4):
        posterised = (x >> (8 - p)) << (8 - p)
        rgb = old((posterised.float() / 255 - MEAN.view(1, 3, 1, 1)) / STD.view(1, 3, 1, 1))
        bp = fold(old, p)(BitPlaneSplit(p)(x))
        print(f"planes={p}: max |RGB conv - folded bit-plane conv| = {(rgb - bp).abs().max():.2e}")
""")

md(r"""
## 6. MSB experiments

All runs below are the background-robust bit-plane ViT-Mamba (random backgrounds, two-view consistency loss,
register tokens, 30 epochs, same split and seed). Each run changes **one** thing. The numbers are test accuracy (%)
on the 677 test leaves, from the project's saved result files.

* **All 8 bits vs top 4 bits** is the MSB experiment proper: dropping the 4 LSBs is the only change.
* The later runs all keep the top-4 input and change the patch kernel, the patch stride, the sampler and dropout.
""")
code("RESULTS = " + json.dumps(results, indent=1) + r"""

cols = ["original", "patterns (unseen)", "real photos (unseen)", "backdrop sample only", "species_acc",
        "healthy_vs_diseased_acc"]
print(f"{'run':45s}" + "".join(f"{c[:14]:>16s}" for c in cols))
for run, r in RESULTS.items():
    print(f"{run:45s}" + "".join(f"{r[c]:16.1f}" for c in cols))
""")
code(r"""
p8, p4 = RESULTS["all 8 bits, 16 px patches"], RESULTS["top 4 bits, 16 px patches"]
conds = [("original", "clean test\n(lab backdrop)"), ("patterns (unseen)", "unseen\npatterns"),
         ("real photos (unseen)", "unseen real-\nphoto backgrounds")]
fig, (axa, axb) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.3]})
x = np.arange(3); bw = 0.36
for off, r, col, name in [(-bw / 2, p8, BLUE, "all 8 bits (24 planes)"), (bw / 2, p4, ORANGE, "top 4 MSBs (12 planes)")]:
    v = [r[k] for k, _ in conds]
    axa.bar(x + off, v, bw * 0.96, color=col, label=name)
    for xi, vi in zip(x + off, v): axa.text(xi, vi + 1, f"{vi:.1f}", ha="center", fontsize=8)
for xi, (k, _) in zip(x, conds):
    axa.text(xi, max(p4[k], p8[k]) + 8, f"+{p4[k] - p8[k]:.1f} pts", ha="center", fontsize=9, weight="bold")
axa.set_xticks(x, [t for _, t in conds]); axa.set_ylim(0, 125); axa.set_yticks(range(0, 101, 20))
axa.set_ylabel("test accuracy (%)"); axa.legend(frameon=False, ncol=2, loc="upper left", fontsize=8)
axa.set_title("(a) Same recipe, only the number of bit planes changes")

later = [k for k in RESULTS if k.startswith("top 4")]
y = np.arange(len(later))[::-1]; bh = 0.36
clean = [RESULTS[k]["original"] for k in later]; real = [RESULTS[k]["real photos (unseen)"] for k in later]
axb.barh(y + bh / 2, clean, bh * 0.96, color=GREY, label="clean test")
axb.barh(y - bh / 2, real, bh * 0.96, color=ORANGE, label="real-photo backgrounds")
for yi, c, r in zip(y, clean, real):
    axb.text(c + 0.8, yi + bh / 2, f"{c:.1f}", va="center", fontsize=8)
    axb.text(r + 0.8, yi - bh / 2, f"{r:.1f}", va="center", fontsize=8, weight="bold" if r == max(real) else None)
axb.set_yticks(y, [k.replace("top 4, ", "").replace("top 4 bits, ", "") for k in later], fontsize=8)
axb.set_xlim(0, 106); axb.set_xlabel("test accuracy (%)")
axb.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.14), fontsize=8)
axb.set_title("(b) Later runs, all on the top-4 MSB input")
plt.tight_layout(); plt.show()
""")

md(r"""
**Reading the results.**

* Dropping the 4 LSBs **helped everywhere** under the same recipe: clean test +3.8 points, unseen patterns +5.3, and
  real-photo backgrounds **+22.6** (40.2 % to 62.8 %). The LSBs carry mostly noise and the fine texture of the lab
  backdrop, which the full-bit model could latch onto; without them it has to rely on the leaf.
* On the top-4 input, stride-8 patches raised clean accuracy to 95.4 %. Fully balanced sampling (x2 draws) then
  overfit: real photos fell to 48.4 %, and a balance power of 0.5 did not fix it. Adding **dropout 0.1** did:
  **69.1 % on real-photo backgrounds**, the best ViT-Mamba, with 94.7 % clean.
* The "backdrop sample only" column stays near chance (about 7-10 % for 22 classes), so no model can classify from
  the backdrop alone.
""")

md(r"""
## 7. The whole pipeline in one picture
""")
code(r"""
from matplotlib.patches import FancyBboxPatch
STY = {"io": ("#eeeeee", "#555555"), "prep": ("#e3e9f7", "#2a4a9a"), "mod": ("#fdf0e2", "#b05a00"),
       "train": ("#e2f3e6", "#2a7a3a"), "eval": ("#f3e6f3", "#7a2a7a")}
def box(ax, x, y, w, h, text, kind):
    fc, ec = STY[kind]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec))
    head, *rest = text.split("\n")
    ax.text(x, y + 0.17 * len(rest), head, ha="center", va="center", fontsize=9, weight="bold")
    ax.text(x, y - 0.17, "\n".join(rest), ha="center", va="center", fontsize=8, linespacing=1.4)
    return x, y, w, h
def arrow(ax, p, q): ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=1))
bot = lambda b: (b[0], b[1] - b[3] / 2); top = lambda b: (b[0], b[1] + b[3] / 2)

fig, ax = plt.subplots(figsize=(12, 12)); ax.set_xlim(-8, 8); ax.set_ylim(-16.5, 0.5); ax.axis("off")
main = [("1  LeafData\n12 species, 22 classes, 4,502 JPEGs at 6000x4000", "io"),
        ("2  Flatten labels\nSpecies (Pn)/condition  ->  Species___condition", "prep"),
        ("3  Resize cache\nshort side 320 px: 6.81 GB -> 98 MB", "prep"),
        ("4  Stratified split, seed 42\ntrain 3,148 / val 677 / test 677", "prep"),
        ("5  224x224 + leaf masks\nGrabCut / SAM candidates, smallest valid mask", "prep")]
prev, y = None, -0.3
for t, k in main:
    b = box(ax, 0, y - 0.55, 9, 1.1, t, k)
    if prev: arrow(ax, bot(prev), top(b))
    prev, y = b, y - 1.5
cols = {-5.3: [("6  Sampler\nshuffle or class-balanced 1/n^p, 2N draws", "train"),
               ("7  Two backgrounds per leaf\nview A / view B, procedural bgs", "train"),
               ("8  Shared augmentation\ncrop, flips, rotation, jitter", "train")],
        0: [("Validation\nclean + seeded random bg", "eval"), ("Checkpoint\nbest mean(val clean, val bg)", "eval")],
        5.3: [("Test, frozen model\n5 background conditions", "eval")]}
ends = []
for x, items in cols.items():
    yy, p = y - 0.4, None
    arrow(ax, (x * 0.6, bot(prev)[1]), (x, yy))
    for t, k in items:
        b = box(ax, x, yy - 0.55, 5, 1.1, t, k)
        if p: arrow(ax, bot(p), top(b))
        p, yy = b, yy - 1.5
    ends.append(p)
ylow = min(bot(e)[1] for e in ends) - 0.7
bp = box(ax, 0, ylow - 0.55, 9, 1.1, "9  Bit-plane split\ntop 4 bits per channel -> 12 binary planes", "mod")
for e in ends: arrow(ax, bot(e), (e[0] * 0.5, top(bp)[1]))
m = box(ax, 0, ylow - 2.05, 9, 1.1, "10  Bit-plane ViT-Mamba\nfolded patch embed, stride 8, Mamba blocks, registers", "mod")
arrow(ax, bot(bp), top(m))
plt.show()
""")

md(r"""
---
*Source code: `prepare_data.py`, `train_cvt_bgrand.py`, `make_sam_masks.py`, `train_bitplane_vit.py`,
`train_hybrid_robust.py` in the CapstoneCNN project. Paper figures: `paper_ieee/make_data_figures.py`.*
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
    "colab": {"provenance": [], "toc_visible": True}})
nbf.write(nb, OUT)
print("wrote", OUT, f"({OUT.stat().st_size / 1024:.0f} KB, {len(cells)} cells)")
