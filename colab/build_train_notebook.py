"""Build the one-click Colab notebook that downloads LeafData, preprocesses it, trains the
background-robust bit-plane ViT-Mamba and evaluates it.

    python build_train_notebook.py   ->  ViTMamba_end_to_end_colab.ipynb

The training code is the project's (train_hybrid_robust.py, hybrid_mamba.py,
train_bitplane_vit.py, train_cvt_bgrand.py, make_sam_masks.py, prepare_data.py), inlined
so the notebook needs nothing but itself. Changes from the project code: fp16 + GradScaler
on GPUs without bfloat16 (T4), resume from a per-epoch checkpoint, and the SAM image
embedding computed once per image instead of once per prompt.
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).parent / "ViTMamba_end_to_end_colab.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Bit-plane ViT-Mamba for plant-leaf disease: data to trained model in one run

**Runtime > Change runtime type > GPU, then Runtime > Run all.** The notebook then:

1. downloads LeafData (Mendeley, CC BY 4.0: 12 species, 22 classes, 4,502 photos, 7.3 GB) and resizes it on the fly to a 320 px cache (about 98 MB)
2. flattens the labels and makes the stratified 70 / 15 / 15 split (seed 42: train 3,148, val 677, test 677)
3. builds 224x224 arrays and leaf masks (GrabCut, plus SAM for the tighter training masks)
4. trains the background-robust bit-plane ViT-Mamba: top 4 bit planes per channel, random backgrounds, two-view consistency loss, register tokens
5. evaluates it on the test set under five background conditions, fits an RBF-SVM on its features, and saves everything

**Saving and resuming.** With `USE_DRIVE = True` (default) Colab asks once for Google Drive access, and all outputs go to
`MyDrive/LeafData_ViTMamba/`. The dataset cache, the masks and a checkpoint after every epoch are kept there, so if the session
disconnects, **Run all** again continues where it stopped. With `USE_DRIVE = False` nothing needs a click, but a disconnect loses the run.

**Recipes and time** (the numbers are the project's test results on the same split):

| `RECIPE` | what it trains | clean test | real-photo backgrounds | T4 (free) | L4 / A100 |
|---|---|---|---|---|---|
| `"best"` | top 4 bits, 16 px patches at stride 8 (729 tokens), class-balanced sampler x2, dropout 0.1 | 94.7 % | 69.1 % | ~7-9 h | ~1.5-3 h |
| `"fast"` | top 4 bits, 16 px patches at stride 16 (196 tokens), plain shuffle | 93.5 % | 62.8 % | ~1.5-2 h | ~30-45 min |

`"auto"` picks `"best"` on GPUs with 20 GB or more and `"fast"` otherwise. Data preparation adds about 15-25 minutes the first time.
Results vary by about a point between runs.

**Your own variants.** Two settings override the recipe's input:

* `BIT_PLANES`: which bits of each 8-bit colour channel the model sees. An integer `k` keeps the top `k` bits (MSBs):
  `1` = only the MSB, `2`, `4` (the recipes), `8` = every bit (the full image). A list picks any bits you like, e.g. `[7, 5, 3]`
  or `[3, 2, 1, 0]` (7 = MSB, 0 = LSB). The model gets 3 x (number of bits) binary planes.
* `PATCH_STRIDE`: the step of the 16x16 patch-embedding kernel. `16` = the original ViT (14x14 = 196 tokens), `8` = half-overlapping
  patches (27x27 = 729 tokens), `4` = 53x53 = 2,809 tokens. A smaller stride means more tokens: slower, more memory, finer detail.
  Strides above 16 skip pixels.

Batch size and gradient accumulation adapt to the GPU memory (the effective batch stays 16 leaves), and each combination is saved
in its own folder (`run_<recipe>_bits<...>_s<stride>`), so variants never overwrite each other. Project results for reference
(same robust recipe, plain shuffle, clean / real-photo backgrounds): all 8 bits at stride 16: 89.7 % / 40.2 %; top 4 at stride 16:
93.5 % / 62.8 %; top 4 at stride 8: 95.4 % / 62.3 %. Other combinations were not run in the project.
""")

md("## 1. Settings")
code(r"""
RECIPE = "auto"          # "auto" | "best" | "fast"  (sampler, dropout and the defaults below)
BIT_PLANES = None        # None = recipe default (top 4 bits). Top k MSBs: 1, 2, 4, 8 ... or any bits: [7, 5, 3] (7 = MSB, 0 = LSB)
PATCH_STRIDE = None      # None = recipe default (8 "best", 16 "fast"). Any stride, e.g. 4, 8, 12, 16 (16 px kernel)
EPOCHS = 30
USE_DRIVE = True         # keep data, masks and checkpoints in Google Drive (resume after a disconnect)
DRIVE_DIR = "/content/drive/MyDrive/LeafData_ViTMamba"
LOCAL_DIR = "/content/LeafData_ViTMamba"
USE_SAM = True           # SAM training masks (as in the project); False = GrabCut only, faster, a little worse
DOWNLOAD_THREADS = 16
SMOKE_TEST = False       # True: tiny subset, a few steps, to check the whole notebook in minutes
""")

md("## 2. Setup")
code(r"""
import json, math, os, re, sys, time, threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import matplotlib.pyplot as plt
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset, RandomSampler, WeightedRandomSampler
from torchvision import tv_tensors
from torchvision.transforms import v2

ImageFile.LOAD_TRUNCATED_IMAGES = True
SEED = 42
assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > GPU, then run again."
device = torch.device("cuda")
gpu = torch.cuda.get_device_properties(0)
GPU_GB = gpu.total_memory / 1024**3
BF16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
AMP = torch.bfloat16 if BF16 else torch.float16
print(f"{gpu.name}, {GPU_GB:.1f} GB, autocast {AMP} | torch {torch.__version__}")

IN_COLAB = "google.colab" in sys.modules
if USE_DRIVE and IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path(DRIVE_DIR)
else:
    ROOT = Path(LOCAL_DIR if IN_COLAB else os.environ.get("VITMAMBA_DIR", "LeafData_ViTMamba"))
ROOT.mkdir(parents=True, exist_ok=True)
CACHE320 = ROOT / "leafdata_320"
ARRAYS = ROOT / "arrays"; ARRAYS.mkdir(exist_ok=True)
if RECIPE == "auto":
    RECIPE = "best" if GPU_GB >= 20 else "fast"
CFG = {"best": dict(bits=4, patch_kernel=16, patch_stride=8, balanced=True, balance_power=1.0, repeats=2, dropout=0.1),
       "fast": dict(bits=4, patch_kernel=16, patch_stride=16, balanced=False, balance_power=1.0, repeats=1, dropout=0.0)}[RECIPE]
if BIT_PLANES is not None:
    CFG["bits"] = BIT_PLANES
if PATCH_STRIDE is not None:
    CFG["patch_stride"] = PATCH_STRIDE

def parse_bits(b):
    # int k -> the top k bits [8-k .. 7]; list -> those bits. Stored LSB-first, as in the project's code.
    if isinstance(b, (int, np.integer)):
        assert 1 <= b <= 8, "BIT_PLANES as a number must be 1-8 (how many top bits to keep)"
        return list(range(8 - int(b), 8))
    bits = sorted({int(k) for k in b})
    assert bits and all(0 <= k <= 7 for k in bits), "BIT_PLANES as a list holds bit indices 0 (LSB) to 7 (MSB)"
    return bits

CFG["bits"] = parse_bits(CFG["bits"])
s_ = CFG["patch_stride"] = int(CFG["patch_stride"])
assert s_ >= 1, "PATCH_STRIDE must be a positive integer"
side = (224 - CFG["patch_kernel"]) // s_ + 1
TOKENS = side * side
if s_ > CFG["patch_kernel"]:
    print(f"note: stride {s_} > kernel {CFG['patch_kernel']}: some pixels fall between patches and are never seen")
if (224 - CFG["patch_kernel"]) % s_:
    print(f"note: with stride {s_} the last {(224 - CFG['patch_kernel']) % s_} pixel rows/columns are not covered")

# memory: ~0.82 GB per image at 729 tokens (measured), roughly linear in tokens; ~2.5 GB for weights + optimiser
LEAVES_PER_STEP = 16                     # effective batch: 16 leaves x 2 views, as in the project
mem_img = 0.82 * TOKENS / 729
budget = 0.85 * GPU_GB - 2.5
CFG["pairs"] = next((p for p in (8, 4, 2, 1) if 2 * p * mem_img <= budget), 1)
CFG["accum"] = LEAVES_PER_STEP // CFG["pairs"]
CFG["grad_ckpt"] = GPU_GB < 40
if 2 * mem_img > budget:
    print(f"warning: {TOKENS} tokens may not fit in {GPU_GB:.0f} GB even at 1 leaf per step; try a larger PATCH_STRIDE")
CFG.update(epochs=EPOCHS, lam=1.0, lr_new=2e-5, registers=4, p_replace=0.7, p_flat=0.25, recipe=RECIPE)
if SMOKE_TEST:
    CFG.update(epochs=2, pairs=min(2, CFG["pairs"]), accum=2)
TAG = f"{RECIPE}_bits{''.join(str(k) for k in CFG['bits'][::-1])}_s{s_}"
OUT = ROOT / (("run_smoke_" if SMOKE_TEST else "run_") + TAG); OUT.mkdir(exist_ok=True)
rel = TOKENS / 196 * (2 if CFG["repeats"] == 2 else 1)
print(f"input: bits {CFG['bits'][::-1]} of each channel -> {3 * len(CFG['bits'])} binary planes; "
      f"16 px patches at stride {s_} -> {side}x{side} = {TOKENS} tokens (~{rel:.1f}x the compute of the 'fast' recipe)")
print("output folder:", OUT)
print("config:", CFG)
""")

md(r"""
## 3. Download LeafData and build the 320 px cache

Each photo (6000x4000) is downloaded, decoded at reduced size (libjpeg draft mode) and saved with its short side at 320 px,
so the 7.3 GB original never has to be stored. The folders are flattened on the way: `Mango (P0)/diseased` becomes
`Mango___diseased` (and the source typo *Gauva* becomes *Guava*), because torchvision's `ImageFolder` would otherwise
merge each species' healthy and diseased leaves into one class. Already-cached files are skipped, so this resumes too.
""")
code(r"""
API = "https://data.mendeley.com/public-api/datasets/hb74ynkjcn"
VERSION = 5
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; leafdata-colab)"}
_PLANT_ID_RE = re.compile(r"\s*\(P\d+\)\s*$", re.IGNORECASE)
SPECIES_ALIASES = {"Gauva": "Guava"}
SEP = "___"

def canon_species(name):
    name = _PLANT_ID_RE.sub("", name).strip()
    return SPECIES_ALIASES.get(name, name).replace(" ", "_")

def http_get(url, tries=6):
    import urllib.request
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=120).read()
        except Exception as e:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)

def list_files():
    folders = json.loads(http_get(f"{API}/folders/{VERSION}"))
    by_id = {f["id"]: f for f in folders}
    jobs = []
    for f in folders:
        parent = by_id.get(f.get("parent_id"))
        if parent is None:
            continue                                         # top level = species folder
        cls = f"{canon_species(parent['name'])}{SEP}{f['name'].strip().lower()}"
        for e in json.loads(http_get(f"{API}/files?folder_id={f['id']}&version={VERSION}")):
            jobs.append((cls, Path(e["filename"]).stem, e["content_details"]["download_url"]))
    return jobs

def resize_bytes(data, dst, size=320, quality=92):
    with Image.open(BytesIO(data)) as im:
        im.draft("RGB", (size * 2, size * 2))
        im = im.convert("RGB")
        w, h = im.size
        if min(w, h) > size:
            s = size / min(w, h)
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
        tmp = dst.with_suffix(".part")
        im.save(tmp, "JPEG", quality=quality, optimize=True)
        tmp.replace(dst)

def fetch_one(url, dst, tries=5):
    for k in range(tries):                            # a throttled reply is not an image: wait and retry
        try:
            return resize_bytes(http_get(url), dst)
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(3 * 2 ** k)

def build_cache():
    jobs = list_files()
    print(f"{len(jobs):,} images listed in {len({c for c, _, _ in jobs})} classes")
    if SMOKE_TEST:
        per = Counter(); keep = []
        for j in jobs:
            if per[j[0]] < 20:
                per[j[0]] += 1; keep.append(j)
        jobs = keep
    todo = []
    for cls, stem, url in jobs:
        (CACHE320 / cls).mkdir(parents=True, exist_ok=True)
        dst = CACHE320 / cls / f"{stem}.jpg"
        if not dst.exists():
            todo.append((url, dst))
    print(f"{len(jobs) - len(todo):,} already cached, {len(todo):,} to download")
    for attempt in range(1, 4):                       # failed files get two more passes
        done, failed, t0 = 0, [], time.time()
        with ThreadPoolExecutor(DOWNLOAD_THREADS) as ex:
            futs = {ex.submit(fetch_one, u, d): (u, d) for u, d in todo}
            for f in as_completed(futs):
                done += 1
                if f.exception():
                    failed.append(futs[f])
                if done % 250 == 0 or done == len(todo):
                    rate = done / (time.time() - t0)
                    print(f"  {done:,}/{len(todo):,}  {rate:.1f} img/s  eta "
                          f"{(len(todo) - done) / max(rate, 1e-9) / 60:.1f} min", flush=True)
        if not failed:
            break
        print(f"pass {attempt}: {len(failed)} failed, retrying them", flush=True)
        todo = failed; time.sleep(30)
    if failed:
        raise RuntimeError(f"{len(failed)} downloads still failing, e.g. {failed[0][1].name}. Run this cell again.")
    return len(jobs)

expected = build_cache()
n_cached = sum(1 for _ in CACHE320.glob("*/*.jpg"))
assert n_cached >= expected, f"cache has {n_cached} of {expected} images; run this cell again"
print(f"cache complete: {n_cached:,} images in {CACHE320}")
""")

md(r"""
## 4. Classes and the stratified split

Every class is shuffled with seed 42 and cut 70 / 15 / 15, so each class keeps its proportions in every split.
This is the split all the project's models were trained and tested on.
""")
code(r"""
CLASS_NAMES = sorted(p.name for p in CACHE320.iterdir() if p.is_dir())
SAMPLES = [(f, i) for i, c in enumerate(CLASS_NAMES) for f in sorted((CACHE320 / c).glob("*.jpg"))]
TARGETS = np.array([y for _, y in SAMPLES])

def stratified_indices(targets, val_frac=0.15, test_frac=0.15, seed=SEED):
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_te, n_va = int(round(n * test_frac)), int(round(n * val_frac))
        if n >= 3:
            n_te, n_va = max(1, n_te), max(1, n_va)
        te.extend(idx[:n_te]); va.extend(idx[n_te:n_te + n_va]); tr.extend(idx[n_te + n_va:])
    return sorted(tr), sorted(va), sorted(te)

SPLIT = dict(zip(("train", "val", "test"), stratified_indices(TARGETS)))
counts = np.bincount(TARGETS)
print(f"{len(CLASS_NAMES)} classes, {len(SAMPLES):,} images, class sizes {counts.min()}-{counts.max()}")
print({k: len(v) for k, v in SPLIT.items()})
fig, ax = plt.subplots(figsize=(11, 3))
ax.bar(range(len(counts)), counts, color=["#257de0" if c.endswith("healthy") else "#f47230" for c in CLASS_NAMES])
ax.set_xticks(range(len(counts)), [c.replace(SEP, "\n").replace("_", " ") for c in CLASS_NAMES], rotation=90, fontsize=7)
ax.set_title("Images per class (blue healthy, orange diseased)"); plt.tight_layout(); plt.show()
""")

md(r"""
## 5. 224x224 arrays and leaf masks

* **GrabCut** mask for every image (used for the test-time background conditions, as in the project).
* **SAM** (`facebook/sam-vit-base`) for the training and validation masks: candidates are GrabCut, SAM prompted with a point on the
  greenest area, and SAM prompted with that point plus the GrabCut box. Masks covering under 2 % or over 90 % of the frame are dropped and
  the smallest remaining one is kept, because the failures are always the dark backdrop being included.

Saved to the output folder, so this runs once.
""")
code(r"""
def load_224(path):
    return np.asarray(v2.functional.resize(Image.open(path).convert("RGB"), [224, 224]))

def largest_filled(mask):
    m = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if contours:
        cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 255, -1)
    return out > 0

def grabcut_mask(img):
    cv2.setRNGSeed(42)
    label = np.zeros(img.shape[:2], np.uint8)
    cv2.grabCut(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), label, (6, 6, 212, 212),
                np.zeros((1, 65)), np.zeros((1, 65)), 8, cv2.GC_INIT_WITH_RECT)
    m = largest_filled((label == cv2.GC_FGD) | (label == cv2.GC_PR_FGD))
    return m if m.any() else np.ones(img.shape[:2], bool)

class Sam:
    def __init__(self):
        from transformers import SamModel, SamProcessor
        self.proc = SamProcessor.from_pretrained("facebook/sam-vit-base")
        self.model = SamModel.from_pretrained("facebook/sam-vit-base").to(device).eval()

    @staticmethod
    def leaf_point(img):
        exg = 2 * img[..., 1].astype(np.float32) - img[..., 0] - img[..., 2]      # excess green
        exg = cv2.GaussianBlur(exg, (0, 0), max(3, img.shape[1] / 25))
        y, x = np.unravel_index(int(exg.argmax()), exg.shape)
        return [float(x), float(y)]

    @torch.no_grad()
    def candidates(self, img, box):
        pil = Image.fromarray(img)
        base = self.proc(pil, return_tensors="pt").to(device)
        emb = self.model.get_image_embeddings(base["pixel_values"])           # one encoder pass per image
        out = []
        for b in (None, box):
            extra = {} if b is None else {"input_boxes": [[[float(v) for v in b]]]}
            inp = self.proc(pil, input_points=[[self.leaf_point(img)]], return_tensors="pt", **extra).to(device)
            res = self.model(image_embeddings=emb, input_points=inp["input_points"],
                             input_boxes=inp.get("input_boxes"), multimask_output=True)
            masks = self.proc.image_processor.post_process_masks(
                res.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())[0][0]
            masks, scores = masks.numpy().astype(bool), res.iou_scores[0, 0].float().cpu().numpy()
            area = masks.reshape(len(masks), -1).mean(1)
            ok = [k for k in range(len(masks)) if scores[k] >= 0.8 and 0.01 <= area[k] <= 0.9]
            k = max(ok, key=lambda k: area[k]) if ok else int(scores.argmax())
            out.append(largest_filled(masks[k]) if masks[k].any() else np.ones(img.shape[:2], bool))
        return out

def best_mask(img, grabcut, sam):
    r, c = np.nonzero(grabcut)
    cands = [grabcut] + (sam.candidates(img, (c.min(), r.min(), c.max(), r.max())) if sam is not None else [])
    ok = [m for m in cands if 0.02 <= m.mean() <= 0.9] or [grabcut]
    return min(ok, key=lambda m: m.mean())

if SMOKE_TEST:                                         # a few leaves per class per split
    rng = np.random.default_rng(0)
    SPLIT = {k: sorted(rng.permutation(v)[: {"train": 88, "val": 44, "test": 44}[k]].tolist()) for k, v in SPLIT.items()}

sam = None
for name, ids in SPLIT.items():
    f = ARRAYS / f"{name}{'_smoke' if SMOKE_TEST else ''}.npz"
    if f.exists():
        continue
    t0 = time.time()
    images = np.stack([load_224(SAMPLES[i][0]) for i in ids])
    with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
        grab = np.stack(list(ex.map(grabcut_mask, images)))
    if USE_SAM and name != "test" and sam is None:
        try:
            sam = Sam()
        except Exception as e:
            print("SAM unavailable, using GrabCut masks only:", type(e).__name__, e)
            USE_SAM = False
    if USE_SAM and name != "test":
        tight = []
        for k, (im, g) in enumerate(zip(images, grab)):
            tight.append(best_mask(im, g, sam))
            if (k + 1) % 500 == 0:
                print(f"  {name}: SAM {k + 1}/{len(images)}", flush=True)
        tight = np.stack(tight)
    else:
        tight = grab
    np.savez(f, images=images, grabcut=grab, masks=tight, labels=TARGETS[ids])
    print(f"{name}: {len(ids)} images, mask area GrabCut {grab.mean():.3f} / used {tight.mean():.3f}, "
          f"{time.time() - t0:.0f}s", flush=True)
del sam; torch.cuda.empty_cache()

DATA = {k: dict(np.load(ARRAYS / f"{k}{'_smoke' if SMOKE_TEST else ''}.npz")) for k in ("train", "val", "test")}
fig, axs = plt.subplots(2, 6, figsize=(13, 4.4))
for j, k in enumerate(np.linspace(0, len(DATA["train"]["labels"]) - 1, 6).astype(int)):
    axs[0, j].imshow(DATA["train"]["images"][k]); axs[1, j].imshow(DATA["train"]["masks"][k], cmap="gray")
    axs[0, j].set_title(CLASS_NAMES[DATA["train"]["labels"][k]].replace(SEP, "\n"), fontsize=8)
for a in axs.ravel(): a.axis("off")
plt.tight_layout(); plt.show()
""")

md(r"""
## 6. Backgrounds, two-view pairs, sampler

Each training leaf is cut out with its mask and shown twice per step with **the same crop, flips, rotation and colour jitter** but
different backgrounds: view A is the original photo or a random background (p = 0.7); view B is another random background or the flat
LeafData backdrop colour (p = 0.25). Random backgrounds are solid, gradient, blotchy noise or speckle, with a few coloured patches.
""")
code(r"""
BACKDROP = (42, 45, 49)

def colour(rng):
    return rng.integers(0, 256, 3).astype(np.float32)

def training_background(rng):
    kind = rng.integers(4)
    if kind == 0:
        bg = np.ones((224, 224, 3), np.float32) * colour(rng)
    elif kind == 1:
        a = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:224, 0:224] / 223
        t = np.cos(a) * xx + np.sin(a) * yy
        t = ((t - t.min()) / (t.max() - t.min()))[..., None]
        bg = colour(rng) * (1 - t) + colour(rng) * t
    elif kind == 2:
        n = int(rng.integers(3, 20))
        bg = cv2.resize(rng.integers(0, 256, (n, n, 3)).astype(np.float32), (224, 224), interpolation=cv2.INTER_CUBIC)
    else:
        bg = colour(rng) + rng.normal(0, rng.uniform(5, 50), (224, 224, 3)).astype(np.float32)
    bg = np.ascontiguousarray(bg, np.float32)
    for _ in range(int(rng.integers(0, 5))):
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

def to_chw(img):
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)

class PairSet(Dataset):
    def __init__(self, d):
        self.images, self.masks, self.labels = d["images"], d["masks"], d["labels"]
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, i):
        img, mask = self.images[i], self.masks[i]
        rng = np.random.default_rng(int(torch.randint(0, 2**31, (1,))))
        a = composite(img, mask, training_background(rng)) if rng.random() < CFG["p_replace"] else img
        bg_b = (np.broadcast_to(np.array(BACKDROP, np.float32), img.shape) if rng.random() < CFG["p_flat"]
                else training_background(rng))
        b = composite(img, mask, bg_b)
        a, b = AUG(tv_tensors.Image(to_chw(a)), tv_tensors.Image(to_chw(b)))
        return a.as_subclass(torch.Tensor), b.as_subclass(torch.Tensor), int(self.labels[i])

class ArraySet(Dataset):
    def __init__(self, images, labels):
        self.images, self.labels = images, labels
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, i):
        return to_chw(self.images[i]), int(self.labels[i])

def train_sampler(labels, balanced, power, repeats):
    n = len(labels) * repeats
    if balanced:
        w = 1.0 / np.bincount(labels)[labels].astype(np.float64) ** power
        return WeightedRandomSampler(torch.as_tensor(w), num_samples=n, replacement=True)
    if repeats > 1:
        return RandomSampler(range(len(labels)), num_samples=n)
    return None

val_random_images = np.stack([composite(im, m, training_background(np.random.default_rng(1000 + k)))
                              for k, (im, m) in enumerate(zip(DATA["val"]["images"], DATA["val"]["masks"]))])

torch.manual_seed(0)
demo = PairSet(DATA["train"])
fig, axs = plt.subplots(2, 6, figsize=(13, 4.4))
for j in range(6):
    a, b, y = demo[j * 37 % len(demo)]
    axs[0, j].imshow(a.permute(1, 2, 0)); axs[1, j].imshow(b.permute(1, 2, 0))
for a in axs.ravel(): a.axis("off")
fig.suptitle("Training pairs: top row view A, bottom row view B"); plt.tight_layout(); plt.show()
""")

md(r"""
## 7. The model

* **Bit-plane split** inside the model: uint8 RGB -> the chosen bits of each channel (`BIT_PLANES`; top 4 by default) -> 3 x bits binary planes.
* **Patch embedding** folded from the pretrained ViT-B/16 RGB weights, so at step 0 the network computes exactly the pretrained ViT on the
  posterised image. With stride 8 the 14x14 position embedding is resized to 27x27.
* **Bidirectional Mamba-2 blocks** (plain PyTorch, chunked SSD scan) inserted after ViT layers 9-12, zero-initialised, plus 4 register tokens.
""")
code(r"""
from torchvision.models import ViT_B_16_Weights, vit_b_16

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
INSERT_AFTER = (9, 10, 11, 12)

class BitPlaneSplit(nn.Module):
    # uint8 (B, 3, H, W) -> float (B, 3 * len(bits), H, W) of {0, 1}: the chosen bits of every channel
    def __init__(self, bits):
        super().__init__()
        self.planes = len(bits)
        self.register_buffer("shifts", torch.tensor(bits, dtype=torch.uint8), persistent=False)
    def forward(self, x):
        b, c, h, w = x.shape
        bits = (x.unsqueeze(2) >> self.shifts.view(1, 1, -1, 1, 1)) & 1
        return bits.reshape(b, c * self.planes, h, w).float()

class BitPlaneViT(nn.Module):
    def __init__(self, num_classes, bits=(4, 5, 6, 7), pretrained=True, patch_kernel=16, patch_stride=16):
        super().__init__()
        bits = list(bits); planes = len(bits)
        self.split = BitPlaneSplit(bits)
        self.vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        old = self.vit.conv_proj
        new = nn.Conv2d(3 * planes, old.out_channels, old.kernel_size, old.stride)
        self._fold_rgb_into_planes(old, new, bits)
        if patch_kernel != old.kernel_size[0]:
            new = self._overlap(new, patch_kernel)
        if patch_stride != old.stride[0]:
            new = self._restride(new, patch_stride)
        self.vit.conv_proj = new
        self.vit.heads.head = nn.Linear(self.vit.heads.head.in_features, num_classes)
        self.head_drop = nn.Dropout(0.0)

    @staticmethod
    @torch.no_grad()
    def _fold_rgb_into_planes(old, new, bits):
        # conv on normalised RGB == sum over kept bits of W_c 2^k / (255 std_c) * b_ck (+ folded bias):
        # missing bits read as zero, so the start point is the pretrained ViT on the bit-reduced image
        mean, std = torch.tensor(IMAGENET_MEAN), torch.tensor(IMAGENET_STD)
        w = old.weight; planes = len(bits)
        for c in range(3):
            for j, k in enumerate(bits):
                new.weight[:, c * planes + j] = w[:, c] * (2.0 ** k) / (255.0 * std[c])
        new.bias.copy_(old.bias - (w.sum(dim=(2, 3)) * (mean / std)).sum(dim=1))

    @staticmethod
    @torch.no_grad()
    def _overlap(conv, k):
        s = conv.stride[0]; pad = (k - s) // 2
        new = nn.Conv2d(conv.in_channels, conv.out_channels, k, s, padding=pad)
        new.weight.zero_(); new.weight[:, :, pad:pad + s, pad:pad + s] = conv.weight
        new.bias.copy_(conv.bias)
        return new

    @torch.no_grad()
    def _restride(self, conv, s):
        new = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, s, conv.padding)
        new.weight.copy_(conv.weight); new.bias.copy_(conv.bias)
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
        return self.vit.conv_proj(self.split(x)).flatten(2).transpose(1, 2)

    def features(self, x):
        x = self.embed(x)
        x = self.vit.encoder(torch.cat([self.vit.class_token.expand(x.shape[0], -1, -1), x], dim=1))
        return x[:, 0]

    def forward(self, x):
        return self.vit.heads(self.head_drop(self.features(x)))

    def set_dropout(self, p):
        n = 0
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.p, n = p, n + 1
        return n

    def head_params(self):
        return list(self.vit.heads.parameters())

# ---------------------------------------------------------------- Mamba-2 (SSD) in plain PyTorch
def segsum(x):
    T = x.size(-1)
    x = x[..., None].expand(*x.shape, T)
    x = x.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), -1), 0)
    out = torch.cumsum(x, dim=-2)
    return out.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device)), -torch.inf)

def ssd(X, A, B, C, chunk):
    b, L, h, p = X.shape
    c = L // chunk
    X = X.reshape(b, c, chunk, h, p); B = B.reshape(b, c, chunk, -1); C = C.reshape(b, c, chunk, -1)
    A = A.reshape(b, c, chunk, h).permute(0, 3, 1, 2)
    A_cum = torch.cumsum(A, -1)
    scores = torch.einsum("bcln,bcsn->bcls", C, B)[:, None] * torch.exp(segsum(A))
    y_diag = torch.einsum("bhcls,bcshp->bclhp", scores, X)
    decay = torch.exp(A_cum[..., -1:] - A_cum).permute(0, 2, 3, 1)[..., None]
    states = torch.einsum("bcln,bclhp->bchpn", B, X * decay)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], 1)
    decay_chunk = torch.exp(segsum(F.pad(A_cum[..., -1], (1, 0))))
    states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)[:, :-1]
    y_off = torch.einsum("bcln,bchpn->bclhp", C, states) * torch.exp(A_cum).permute(0, 2, 3, 1)[..., None]
    return (y_diag + y_off).reshape(b, L, h, p)

class GatedRMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps
    def forward(self, x, z):
        x = x * F.silu(z)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

class BiMamba2Block(nn.Module):
    def __init__(self, d_model=768, d_state=64, expand=2, headdim=64, d_conv=4, chunk=32):
        super().__init__()
        self.d_inner, self.d_state, self.chunk = expand * d_model, d_state, chunk
        self.heads, self.headdim = self.d_inner // headdim, headdim
        self.conv_dim = self.d_inner + 2 * d_state
        self.norm = nn.LayerNorm(d_model, eps=1e-6)
        self.in_proj = nn.Linear(d_model, self.d_inner + self.conv_dim + self.heads, bias=False)
        self.conv = nn.ModuleList(nn.Conv1d(self.conv_dim, self.conv_dim, d_conv, groups=self.conv_dim,
                                            padding=d_conv - 1) for _ in range(2))
        dt = torch.exp(torch.rand(2, self.heads) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.empty(2, self.heads).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(2, self.heads))
        self.out_norm = GatedRMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        self.grad_ckpt = True
        self.out_drop = nn.Dropout(0.0)

    def scan(self, xBC, dt, d):
        L = xBC.shape[1]
        xBC = F.silu(self.conv[d](xBC.transpose(1, 2))[..., :L].transpose(1, 2))
        pad = (-L) % self.chunk
        xBC, dt = F.pad(xBC, (0, 0, 0, pad)), F.pad(dt, (0, 0, 0, pad), value=-1e4)
        x, Bm, Cm = xBC.split([self.d_inner, self.d_state, self.d_state], -1)
        dt = F.softplus(dt + self.dt_bias[d])
        x = x.reshape(*x.shape[:2], self.heads, self.headdim)
        y = ssd(x * dt[..., None], -torch.exp(self.A_log[d]) * dt, Bm, Cm, self.chunk)
        y = y + x * self.D[d][:, None]
        return y[:, :L].reshape(y.shape[0], L, self.d_inner)

    def forward(self, u):
        if self.grad_ckpt and self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(self._forward, u, use_reentrant=False)
        return self._forward(u)

    def _forward(self, u):
        z, xBC, dt = self.in_proj(self.norm(u)).split([self.d_inner, self.conv_dim, self.heads], -1)
        with torch.autocast("cuda", enabled=False):
            xBC, dt, z = xBC.float(), dt.float(), z.float()
            y = self.scan(xBC, dt, 0) + self.scan(xBC.flip(1), dt.flip(1), 1).flip(1)
            y = self.out_norm(y, z)
        return u + self.out_drop(self.out_proj(y))

class BitPlaneHybrid(BitPlaneViT):
    def __init__(self, num_classes, bits=(4, 5, 6, 7), pretrained=True, registers=4, patch_kernel=16, patch_stride=16):
        super().__init__(num_classes, bits, pretrained, patch_kernel, patch_stride)
        self.n_registers = registers
        self.registers = nn.Parameter(torch.randn(1, registers, self.vit.hidden_dim) * 0.02)
        n_patch = self.vit.encoder.pos_embedding.shape[1] - 1
        every = n_patch // registers
        order, r = [0], 0
        for i in range(n_patch):
            if r < registers and i == r * every + every // 2:
                order.append(1 + r); r += 1
            order.append(1 + registers + i)
        self.register_buffer("token_order", torch.tensor(order), persistent=False)
        layers, self.new_idx = [], []
        for i, blk in enumerate(self.vit.encoder.layers, 1):
            layers.append(blk)
            if i in INSERT_AFTER:
                self.new_idx.append(len(layers)); layers.append(BiMamba2Block())
        self.vit.encoder.layers = nn.Sequential(*layers)

    def inserted(self):
        return [self.vit.encoder.layers[i] for i in self.new_idx]

    def new_params(self):
        return [p for blk in self.inserted() for p in blk.parameters()] + [self.registers]

    def features(self, x):
        enc = self.vit.encoder
        x = self.embed(x)
        x = torch.cat([self.vit.class_token.expand(x.shape[0], -1, -1), x], dim=1) + enc.pos_embedding
        x = torch.cat([x[:, :1], self.registers.expand(x.shape[0], -1, -1), x[:, 1:]], dim=1)
        x = enc.ln(enc.layers(enc.dropout(x[:, self.token_order])))
        return x[:, 0]

torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
model = BitPlaneHybrid(len(CLASS_NAMES), CFG["bits"], registers=CFG["registers"],
                       patch_kernel=CFG["patch_kernel"], patch_stride=CFG["patch_stride"]).to(device)
for blk in model.inserted():
    blk.grad_ckpt = CFG["grad_ckpt"]
n_drop = model.set_dropout(CFG["dropout"]) if CFG["dropout"] else 0
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
      f"{model.vit.encoder.pos_embedding.shape[1] - 1} patch tokens, {3 * len(CFG['bits'])} input planes, "
      f"dropout {CFG['dropout']} in {n_drop} layers")

# what the model sees: a training leaf rebuilt from the chosen bits only
leaf = DATA["train"]["images"][0]
kept = sum(((leaf >> k) & 1) << k for k in CFG["bits"]).astype(np.uint8)
planes_img = model.split(to_chw(leaf)[None].to(device))[0].cpu().numpy()      # (3 * bits, H, W)
nb = len(CFG["bits"])
fig, axs = plt.subplots(1, 2 + min(nb, 8), figsize=(2.3 * (2 + min(nb, 8)), 2.6))
axs[0].imshow(leaf); axs[0].set_title("original")
axs[1].imshow(kept); axs[1].set_title(f"bits {CFG['bits'][::-1]} only")
for j in range(min(nb, 8)):                          # green channel, MSB first
    jj = nb - 1 - j
    axs[2 + j].imshow(planes_img[nb + jj], cmap="gray", vmin=0, vmax=1)
    axs[2 + j].set_title(f"G bit {CFG['bits'][jj]}")
for a in axs: a.axis("off")
plt.tight_layout(); plt.show()
""")

md(r"""
## 8. Train

Loss = mean cross-entropy of the two views (label smoothing 0.1) + symmetric KL between their predictions, so anything the background
tells the model is penalised. AdamW with OneCycle; learning rates 2e-5 for the pretrained ViT and the new Mamba blocks, 2e-4 for the
patch embedding and the head. The checkpoint is chosen on the mean of clean and random-background **validation** accuracy, never on test.
A full training state is saved after every epoch, so re-running this cell after a disconnect resumes.
""")
code(r"""
species_of = np.array([c.split(SEP)[0] for c in CLASS_NAMES])
healthy_of = np.array([c.split(SEP)[1] == "healthy" for c in CLASS_NAMES])

@torch.no_grad()
def predict(model, images, batch=32):
    model.eval(); out = []
    for s in range(0, len(images), batch):
        x = torch.from_numpy(np.ascontiguousarray(images[s:s + batch])).permute(0, 3, 1, 2).to(device)
        with torch.autocast("cuda", dtype=AMP):
            out.append(model(x).float().argmax(1).cpu())
    return torch.cat(out).numpy()

def scores(y_pred, y_true):
    th, ph = healthy_of[y_true], healthy_of[y_pred]
    return {"class_acc": float((y_pred == y_true).mean()),
            "species_acc": float((species_of[y_pred] == species_of[y_true]).mean()),
            "binary_acc": float((th == ph).mean()),
            "missed": int((~th & ph).sum()), "n_diseased": int((~th).sum()),
            "alarms": int((th & ~ph).sum()), "n_healthy": int(th.sum())}

def sym_kl(la, lb):
    pa, pb = F.log_softmax(la.float(), 1), F.log_softmax(lb.float(), 1)
    return 0.5 * (F.kl_div(pb, pa, log_target=True, reduction="batchmean")
                  + F.kl_div(pa, pb, log_target=True, reduction="batchmean"))

WORKERS = 0 if os.name == "nt" else min(8, os.cpu_count() or 2)    # notebook-defined Dataset cannot be pickled on Windows
pairs = PairSet(DATA["train"])
sampler = train_sampler(pairs.labels, CFG["balanced"], CFG["balance_power"], CFG["repeats"])
loader = DataLoader(pairs, batch_size=CFG["pairs"], shuffle=sampler is None, sampler=sampler, drop_last=True,
                    num_workers=WORKERS, pin_memory=True, persistent_workers=WORKERS > 0)
embed = list(model.vit.conv_proj.parameters()); new = model.new_params()
special = {id(p) for p in embed + model.head_params() + new}
groups = [{"params": [p for p in model.parameters() if id(p) not in special], "lr": 2e-5, "weight_decay": 0.05},
          {"params": embed, "lr": 2e-4, "weight_decay": 0.05},
          {"params": model.head_params(), "lr": 2e-4, "weight_decay": 0.05},
          {"params": [p for p in new if p.ndim >= 2 and p is not model.registers], "lr": CFG["lr_new"], "weight_decay": 0.05},
          {"params": [p for p in new if p.ndim < 2 or p is model.registers], "lr": CFG["lr_new"], "weight_decay": 0.0}]
opt = torch.optim.AdamW(groups)
steps = len(loader) // CFG["accum"]
if SMOKE_TEST:
    steps = 3
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], epochs=CFG["epochs"],
                                            steps_per_epoch=steps, pct_start=0.25)
scaler = torch.amp.GradScaler("cuda", enabled=AMP == torch.float16)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

LAST, BEST = OUT / "last_state.pt", OUT / "vit_mamba_best.pt"
start, history, best, best_epoch = 1, [], 0.0, -1
if LAST.exists():
    st = torch.load(LAST, map_location=device, weights_only=False)
    if st["cfg"] == CFG:
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"]); torch.set_rng_state(st["rng"].cpu())
        start, history, best, best_epoch = st["epoch"] + 1, st["history"], st["best"], st["best_epoch"]
        print(f"resuming after epoch {st['epoch']} (best so far {best * 100:.2f}% at epoch {best_epoch})")
    else:
        print("a saved run with different settings exists; starting fresh (it will be overwritten)")
print(f"{RECIPE}: {CFG['pairs']} leaves x 2 views x accum {CFG['accum']}, {steps} optimizer steps per epoch, "
      f"epochs {start}-{CFG['epochs']}")

t_run = time.time()
for epoch in range(start, CFG["epochs"] + 1):
    t0 = time.time(); model.train()
    tot_ce = tot_kl = ok = seen = 0
    opt.zero_grad(set_to_none=True)
    for step, (xa, xb, y) in enumerate(loader):
        if step == steps * CFG["accum"]:
            break
        x = torch.cat([xa, xb]).to(device, non_blocking=True); y = y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=AMP):
            logits = model(x)
        la, lb = logits.float().chunk(2)
        ce = 0.5 * (criterion(la, y) + criterion(lb, y))
        kl = sym_kl(la, lb)
        scaler.scale((ce + CFG["lam"] * kl) / CFG["accum"]).backward()
        if (step + 1) % CFG["accum"] == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            opt.zero_grad(set_to_none=True)
        n = len(y); tot_ce += ce.item() * n; tot_kl += kl.item() * n; seen += n
        ok += int((la.argmax(1) == y).sum())
        if epoch == start and step == 20 * CFG["accum"]:
            per = (time.time() - t0) / (step + 1)
            print(f"  ~{per * steps * CFG['accum'] / 60:.1f} min per epoch -> about "
                  f"{per * steps * CFG['accum'] * (CFG['epochs'] - epoch + 1) / 3600:.1f} h of training left", flush=True)
    vc = (predict(model, DATA["val"]["images"]) == DATA["val"]["labels"]).mean()
    vr = (predict(model, val_random_images) == DATA["val"]["labels"]).mean()
    history.append({"epoch": epoch, "train_ce": tot_ce / seen, "train_kl": tot_kl / seen, "train_acc": ok / seen,
                    "val_acc": float(vc), "val_random_bg_acc": float(vr)})
    flag = ""
    if (vc + vr) / 2 > best:
        best, best_epoch, flag = float((vc + vr) / 2), epoch, "  <- best, saved"
        torch.save({"model_state": model.state_dict(), "class_names": CLASS_NAMES, "cfg": CFG,
                    "epoch": epoch, "val_acc": float(vc), "val_random_bg_acc": float(vr)}, BEST)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "scaler": scaler.state_dict(), "rng": torch.get_rng_state(), "cfg": CFG, "epoch": epoch,
                "history": history, "best": best, "best_epoch": best_epoch}, LAST)
    print(f"epoch {epoch:2d}/{CFG['epochs']}  ce {tot_ce / seen:.4f}  kl {tot_kl / seen:.4f}  train {ok / seen * 100:5.2f}%  "
          f"val {vc * 100:5.2f}%  val random-bg {vr * 100:5.2f}%  {(time.time() - t0) / 60:.1f} min{flag}", flush=True)
print(f"training done in {(time.time() - t_run) / 60:.0f} min this session; best epoch {best_epoch}")
""")

md(r"""
## 9. Test

The best checkpoint is evaluated once on the 677 test leaves: 22-class, species and healthy-vs-diseased accuracy, then under the
five background conditions (the leaf pasted on a flat dark backdrop, on unseen geometric patterns and on unseen real photos, and the
backdrop alone with no leaf, which should score near chance).
""")
code(r"""
from sklearn.datasets import load_sample_images
from sklearn.metrics import confusion_matrix

ck = torch.load(BEST, map_location=device, weights_only=False)
model.load_state_dict(ck["model_state"]); model.eval()
T = DATA["test"]
te_pred = predict(model, T["images"])
test = scores(te_pred, T["labels"])
print(f"TEST  class {test['class_acc'] * 100:.2f}%  species {test['species_acc'] * 100:.2f}%  "
      f"healthy/diseased {test['binary_acc'] * 100:.2f}%  missed {test['missed']}/{test['n_diseased']}  "
      f"false alarms {test['alarms']}/{test['n_healthy']}  (best epoch {ck['epoch']})")

def test_conditions(images, masks):
    grown = [cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 for m in masks]
    fixed = np.median(np.concatenate([im[~g] for im, g in zip(images, grown)]), 0)
    photos = [p.astype(np.float32) for p in load_sample_images().images]
    rng = np.random.default_rng(7)
    out = {k: [] for k in ("original", "flat dark (seen style)", "patterns (unseen)", "real photos (unseen)",
                           "backdrop sample only")}
    for i, (img, m, g) in enumerate(zip(images, masks, grown)):
        out["original"].append(img)
        flat = img.copy(); flat[~g] = fixed; out["flat dark (seen style)"].append(flat)
        period = int(rng.integers(16, 56)); yy, xx = np.mgrid[0:224, 0:224]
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

conds = test_conditions(T["images"], T["grabcut"])
cond_acc = {k: float((predict(model, v) == T["labels"]).mean()) for k, v in conds.items()}
for k, v in cond_acc.items():
    print(f"  {k:24s} {v * 100:6.2f}%")

fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.1, 1, 1.25]})
h = history
axs[0].plot([e["epoch"] for e in h], [e["train_acc"] * 100 for e in h], label="train (two views)")
axs[0].plot([e["epoch"] for e in h], [e["val_acc"] * 100 for e in h], label="val clean")
axs[0].plot([e["epoch"] for e in h], [e["val_random_bg_acc"] * 100 for e in h], label="val random background")
axs[0].set_xlabel("epoch"); axs[0].set_ylabel("accuracy (%)"); axs[0].legend(frameon=False); axs[0].set_title("Training")
axs[1].barh(list(cond_acc)[::-1], [v * 100 for v in cond_acc.values()][::-1], color="#f47230")
for i, v in enumerate([v * 100 for v in cond_acc.values()][::-1]):
    axs[1].text(v + 1, i, f"{v:.1f}", va="center")
axs[1].set_xlim(0, 110); axs[1].set_title("Test accuracy by background (%)")
cm = confusion_matrix(T["labels"], te_pred, labels=range(len(CLASS_NAMES)))
axs[2].imshow(cm, cmap="Blues"); axs[2].set_title("Test confusion matrix")
axs[2].set_xticks(range(len(CLASS_NAMES)), [c.replace(SEP, " ").replace("_", " ") for c in CLASS_NAMES], rotation=90, fontsize=6)
axs[2].set_yticks(range(len(CLASS_NAMES)), [c.replace(SEP, " ").replace("_", " ") for c in CLASS_NAMES], fontsize=6)
plt.tight_layout(); plt.savefig(OUT / "results.png", dpi=150); plt.show()
""")

md(r"""
## 10. RBF-SVM on the model's features

The 768-d CLS features of the trained model are standardised and classified with an RBF-SVM (C and gamma chosen on validation),
the classical reference used in the paper.
""")
code(r"""
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

@torch.no_grad()
def features(images, batch=32):
    model.eval(); out = []
    for s in range(0, len(images), batch):
        x = torch.from_numpy(np.ascontiguousarray(images[s:s + batch])).permute(0, 3, 1, 2).to(device)
        with torch.autocast("cuda", dtype=AMP):
            out.append(model.features(x).float().cpu())
    return torch.cat(out).numpy()

FX = {k: features(DATA[k]["images"]) for k in ("train", "val", "test")}
sc = StandardScaler().fit(FX["train"])
best_svm = max(((C, g) for C in (1, 10, 100) for g in ("scale", 1e-3, 1e-4)),
               key=lambda p: SVC(C=p[0], gamma=p[1]).fit(sc.transform(FX["train"]), DATA["train"]["labels"])
               .score(sc.transform(FX["val"]), DATA["val"]["labels"]))
svm = SVC(C=best_svm[0], gamma=best_svm[1]).fit(sc.transform(FX["train"]), DATA["train"]["labels"])
svm_test = scores(svm.predict(sc.transform(FX["test"])), T["labels"])
print(f"RBF-SVM (C={best_svm[0]}, gamma={best_svm[1]}): test class {svm_test['class_acc'] * 100:.2f}%  "
      f"species {svm_test['species_acc'] * 100:.2f}%  healthy/diseased {svm_test['binary_acc'] * 100:.2f}%")
np.savez(OUT / "features.npz", class_names=np.array(CLASS_NAMES), **{f"X_{k}": v for k, v in FX.items()},
         **{f"y_{k}": DATA[k]["labels"] for k in FX})
""")

md("## 11. Save results and try the model on an image")
code(r"""
(OUT / "results.json").write_text(json.dumps({
    "recipe": CFG, "best_epoch": ck["epoch"], "test": test, "test_backgrounds": cond_acc,
    "rbf_svm_test": svm_test, "history": history, "gpu": gpu.name}, indent=2))

def classify(path_or_array, top=3):
    # Any leaf photo -> top classes. Photos unlike LeafData (busy backgrounds) do better with the leaf centred.
    img = path_or_array if isinstance(path_or_array, np.ndarray) else np.asarray(Image.open(path_or_array).convert("RGB"))
    x = to_chw(np.asarray(v2.functional.resize(Image.fromarray(img), [224, 224])))[None].to(device)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=AMP):
        p = model(x).float().softmax(1)[0].cpu().numpy()
    return [(CLASS_NAMES[i], round(float(p[i]) * 100, 1)) for i in p.argsort()[::-1][:top]]

k = int(np.random.default_rng(1).integers(len(T["labels"])))
print("true:", CLASS_NAMES[T["labels"][k]], "| predicted:", classify(T["images"][k]))
print("\nsaved in", OUT)
for f in sorted(OUT.iterdir()):
    print(f"  {f.name:24s} {f.stat().st_size / 1e6:8.1f} MB")
print("\nTo load the model elsewhere: c = ck['cfg']; m = BitPlaneHybrid(22, c['bits'], pretrained=False, "
      "patch_kernel=c['patch_kernel'], patch_stride=c['patch_stride']); "
      "m.load_state_dict(torch.load('vit_mamba_best.pt')['model_state'])")
if IN_COLAB and not USE_DRIVE:
    from google.colab import files
    files.download(str(BEST))
""")

md(r"""
## 12. Predictions

Eight random test leaves, as photographed (top) and pasted on an unseen real-photo background (bottom). The title is the model's
prediction (green = right, red = wrong); the true class is printed under each column.
""")
code(r"""
rng = np.random.default_rng(3)
ks = rng.choice(len(T["labels"]), 8, replace=False)
rows = [("as photographed", T["images"]), ("real-photo background", conds["real photos (unseen)"])]
fig, axs = plt.subplots(2, 8, figsize=(17, 5.6))
for r, (name, imgs) in enumerate(rows):
    pred = predict(model, imgs[ks])
    for j, k in enumerate(ks):
        right = pred[j] == T["labels"][k]
        axs[r, j].imshow(imgs[k]); axs[r, j].set_xticks([]); axs[r, j].set_yticks([])
        axs[r, j].set_title(CLASS_NAMES[pred[j]].replace(SEP, "\n").replace("_", " "), fontsize=7.5,
                            color="#008a17" if right else "#dc3c3d")
    axs[r, 0].set_ylabel(name, fontsize=9)
for j, k in enumerate(ks):
    axs[1, j].set_xlabel("true: " + CLASS_NAMES[T["labels"][k]].replace(SEP, " ").replace("_", " "), fontsize=7)
fig.suptitle(f"Predictions of the {len(CFG['bits'])}-bit model (bits {CFG['bits'][::-1]}), stride {CFG['patch_stride']}")
plt.tight_layout(); plt.savefig(OUT / "predictions.png", dpi=130); plt.show()
""")

md(r"""
## 13. Try your own leaf photos

Set `TRY_YOUR_OWN_PHOTO = True` and run this cell: Colab asks for one or more images and prints the top 3 classes for each.
Photos on a plain, dark background like LeafData's work best; on busy backgrounds crop close to the leaf first.
""")
code(r"""
TRY_YOUR_OWN_PHOTO = False
if TRY_YOUR_OWN_PHOTO:
    if IN_COLAB:
        from google.colab import files
        photos = [(n, np.asarray(Image.open(BytesIO(d)).convert("RGB"))) for n, d in files.upload().items()]
    else:
        photos = [(p.name, np.asarray(Image.open(p).convert("RGB"))) for p in sorted(Path("my_photos").glob("*"))]
    fig, axs = plt.subplots(1, max(1, len(photos)), figsize=(3.2 * max(1, len(photos)), 3.6), squeeze=False)
    for a, (name, img) in zip(axs[0], photos):
        top = classify(img)
        print(name, top)
        a.imshow(img); a.axis("off")
        a.set_title("\n".join(f"{c.replace(SEP, ' ').replace('_', ' ')} {p}%" for c, p in top), fontsize=7.5)
    plt.tight_layout(); plt.show()
""")

# optional preset copies:  python build_train_notebook.py --preset 1bit_fast
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--preset", default=None, help="NAME: also write a copy with these settings (see PRESETS)")
_a = _ap.parse_args()
PRESETS = {"1bit_fast": {'RECIPE = "auto" ': 'RECIPE = "fast" ', "BIT_PLANES = None ": "BIT_PLANES = 1    "}}

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True}})
nbf.write(nb, OUT)
print("wrote", OUT, f"({len(cells)} cells)")

if _a.preset:
    for c in nb.cells:
        for old, new in PRESETS[_a.preset].items():
            c.source = c.source.replace(old, new)
    settings = next(c.source for c in nb.cells if "BIT_PLANES =" in c.source)
    assert all(new in settings for new in PRESETS[_a.preset].values()), "preset did not apply"
    out = OUT.with_name(f"ViTMamba_{_a.preset}_colab.ipynb")
    nbf.write(nb, out)
    print("wrote", out)
