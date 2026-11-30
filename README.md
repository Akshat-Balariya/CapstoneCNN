# Plant Disease Detection — CNN from Scratch

A convolutional network built from `nn.Module` up (no pretrained weights), trained
locally on an NVIDIA RTX 4060 Laptop GPU (8 GB, compute 8.9).

## Layout

| file | what it is |
|---|---|
| `plant_disease_cnn.ipynb` | the project: config → data → model → training → evaluation → inference |
| `prepare_data.py` | dataset adapter and cache builder, importable and runnable standalone |
| `data/` | generated image caches (gitignored) |
| `models/` | checkpoints, one per dataset combination (gitignored) |

## Datasets

| key | source | classes | images | native size |
|---|---|---|---|---|
| `leaf` | Mendeley — *Plant Leaves for Image Classification* | 22 (12 species × healthy/diseased) | 4,502 | 6000×4000 |
| `plantvillage` | `spMohanty/PlantVillage-Dataset` → `raw/color` | 38 | 54,305 | 256×256 |

Set `DATASETS` in the notebook's config cell to `["leaf"]`, `["plantvillage"]`, or
both. `prepare_data.py` flattens the two into a single `Species___label` namespace,
so the union is a clean 60-class problem — the species sets are disjoint, nothing
appears in both.

Each combination writes its own checkpoint (`models/best_leaf.pt`,
`models/best_leaf+plantvillage.pt`), so runs do not overwrite each other.

## Why `prepare_data.py` exists

**The silent problem.** LeafData is nested `Species (P0)/diseased/img.JPG`, and
torchvision's `ImageFolder` treats only the *first* directory level as classes.
Pointing it at LeafData yields 12 species classes with healthy and diseased merged
inside each one — the disease label, the entire point of the project, quietly
discarded. Nothing raises; you just train the wrong model and never find out.

**The slow problem.** LeafData's originals are 24 MP. Measured on this machine,
decoding and resizing one costs **141 ms**, against **2.3 ms** of GPU
forward+backward per image at 224 px — so an uncached epoch leaves the GPU about
98% idle and takes ~7.4 minutes of pure decoding. A one-time resize to 320 px
short side turns 6.81 GB into 98 MB and the per-image cost to **1.3 ms**, a 108×
reduction.

Feeding the 24 MP images to the network directly is not an option either: at
batch size 1 that needs 15.12 GB, which on an 8 GB card spills to system RAM over
PCIe and runs at 47.7 **seconds** per image — about 42 hours per epoch.

The module also auto-detects layout, so a flat root (PlantVillage) and a nested one
(LeafData) load through the same call.

## Running it

```bash
python prepare_data.py --leaf "D:/LeafData" --out data/leafdata_320
```

Optional — the notebook builds the cache itself on first run, and `build_cache` is
idempotent, so re-running only processes files that are missing.

Then open `plant_disease_cnn.ipynb` and run the cells top to bottom.

## Two decisions worth knowing about

**`CROP_MODE = "fit"`.** LeafData images are 3:2 landscape with the leaf spanning
most of the frame. The usual `Resize(short side) + CenterCrop` throws away ~42% of
the width and clips both leaf tips — often exactly where the lesions are. `"fit"`
resizes the whole image to a square instead. The aspect distortion costs nothing
here because the augmentation already flips leaves both ways, so the network has no
canonical shape to be confused about. PlantVillage is already square, so `"fit"` is
a no-op for it. Set `CROP_MODE = "center"` for the classic behaviour.

**`PV_CAP_PER_CLASS = 400`.** PlantVillage has 12× LeafData's images. Uncapped,
the union is 58,807 images of which 92% are PlantVillage, so LeafData's 22 classes
barely move the loss. A cap of 400 brings that to 19,233 images and 77% — better,
but still lopsided; go to roughly 150 for parity. LeafData's largest class is 345,
under the cap, so LeafData itself is never trimmed. Set to `None` to train on every
PlantVillage image.

## Measured results

`DATASETS = ["leaf"]`, 40 epochs, RTX 4060 Laptop, 9.3 min wall clock, 1.52 GB peak VRAM:

| metric | value |
|---|---|
| test accuracy (22 classes) | **95.86%** |
| species accuracy | 97.78% |
| healthy vs diseased | 97.93% |
| missed disease | 5 / 335 (1.49%) |
| false alarms | 9 / 342 (2.63%) |

Most of the residual error is within-species healthy/diseased confusion, which the
"worst classes by recall" output flags explicitly — the model has essentially
solved species identification and the remaining difficulty is the disease call.

Epoch time settles at ~9.6 s. The first epoch costs ~58 s because Windows pays the
`DataLoader` worker spawn once; `persistent_workers=True` keeps that off every
subsequent epoch.

## Metrics

Evaluation reports three numbers in increasing order of practical relevance:

- **Class accuracy** — the full `Species___label` problem the loss optimises.
- **Species accuracy** — did it at least identify the plant?
- **Healthy vs diseased** — the question a grower actually asks, split into
  *missed disease* (diseased called healthy — the expensive error) and
  *false alarms* (healthy called diseased — one wasted inspection).

## Caveats

- **Both datasets are lab-shot.** Every LeafData image is a single detached leaf on
  a uniform dark background; PlantVillage is the same idea on grey. Field accuracy
  will be substantially lower, and neither test split can tell you by how much.
- **No leaf-level grouping is available.** LeafData filenames encode only the class
  (`0012_*` = Mango diseased), not which physical leaf a photo came from. If the set
  contains several shots of one leaf, a random split can place them on both sides
  and inflate the test number. Nothing in the data lets you rule this out.
