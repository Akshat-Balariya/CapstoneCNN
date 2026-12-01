# Plant Leaf Disease Detection

Hybrid quantum-classical leaf disease detection: a Vision Transformer that reads
**bit planes** instead of pixels, with a **quantum-kernel SVM** on its features,
compared against a from-scratch CNN, pretrained ViT-B/16 and CvT-13, and
**ViT + Mamba** hybrids. All trained locally on an NVIDIA RTX 4060 Laptop GPU (8 GB).

The task is 22 classes: 12 plant species × healthy/diseased (Bael has only
diseased leaves, Basil only healthy).

- Report: [`report/Capstone_Phase2_Report.pdf`](report/Capstone_Phase2_Report.pdf)
- Slides: [`report/Review2_Presentation.pptx`](report/Review2_Presentation.pptx)
- Evaluation figures: [`report/figures_eval/`](report/figures_eval)

The report and slides are dated October 2026; this README and the figures folder
may include newer experiments.

## Results

### On the LeafData test split

Same stratified split for every model (seed 42): 3,148 train, 677 validation,
677 test. Source: [`scores.csv`](report/figures_eval/scores.csv).

| model | class | species | healthy vs diseased | params (M) |
|---|---|---|---|---|
| ViT-B/16 (pretrained, fine-tuned) | **96.90%** | 99.26% | 97.49% | 85.8 |
| CvT-13 | 96.75% | 98.08% | 98.67% | 19.6 |
| CNN from scratch | 96.01% | 97.78% | 98.08% | 4.9 |
| ViT-Mamba hybrid (bit planes) | 95.57% | 99.11% | 96.45% | 104.6 |
| ViT + extra attention blocks (control) | 94.53% | 98.08% | 96.16% | 118.3 |
| Bit-plane ViT | 94.39% | 98.38% | 95.42% | 89.9 |
| ViT-Mamba + QSVM | 93.94% | 98.38% | 95.27% | |
| ViT + attention blocks + QSVM | 93.65% | 98.38% | 95.27% | |
| Bit-plane ViT + QSVM | 93.35% | 97.78% | 94.83% | |

What these do and don't show:

- **No quantum advantage.** On the same bit-plane features, a classical RBF-SVM
  scored 93.65% and the QSVM 93.35%.
- **Mamba is not clearly better than extra attention.** 95.57% vs 94.53% is not
  significant (paired McNemar test, p = 0.26).
- The CNN notebook's own run logged 95.86%; 96.01% is the re-evaluation of the
  saved checkpoint on the shared split (`eval_cnn.py`).

### When the background changes

Models trained only on LeafData lean heavily on its dark backdrop. Here each test
leaf is cut out and pasted onto a different background (class accuracy):

| model | original | flat dark | patterns | photo backgrounds |
|---|---|---|---|---|
| Bit-plane ViT | 94.4% | 56.4% | 17.3% | 11.2% |
| ViT-Mamba | 95.6% | 61.2% | 14.6% | 10.0% |
| CvT-13 | 96.8% | 79.8% | 59.2% | 39.7% |
| **CvT-13, random backgrounds** | 96.3% | 95.4% | 95.0% | **93.1%** |
| Bit-plane ViT, random backgrounds | 91.9% | 87.0% | 87.6% | 46.5% |
| ViT-Mamba robust (8 bit planes) | 89.8% | 89.7% | 86.0% | 40.2% |
| ViT-Mamba robust (top 4 bit planes) | 93.5% | 93.4% | 91.3% | 62.8% |
| ViT + attention robust (top 4 bit planes) | 93.9% | 93.2% | 89.7% | 60.1% |

"Robust" means random backgrounds, a two-view consistency loss and register tokens
(`train_hybrid_robust.py`). Dropping the four low bit planes helps a lot.

**These are not field photos.** The "photo backgrounds" test composites the same
lab leaves onto scikit-learn's two sample photographs. Lighting, camera, pose and
clutter in front of the leaf are unchanged, so real outdoor accuracy is still
unmeasured.

## Layout

| file | what it is |
|---|---|
| `prepare_data.py` | dataset adapter, cache builder and the shared split |
| `plant_disease_cnn.ipynb` | CNN from scratch: config → data → model → training → evaluation |
| `train_vit.py`, `train_cvt.py` | pretrained ViT-B/16 and CvT-13 baselines |
| `train_bitplane_vit.py` | bit-plane ViT; also dumps features for the QSVM |
| `hybrid_mamba.py`, `train_bitplane_hybrid.py` | Mamba blocks (or the attention control) inside the bit-plane ViT |
| `train_cvt_bgrand.py`, `train_bitplane_bgrand.py` | random-background training and background tests |
| `make_sam_masks.py`, `train_hybrid_robust.py` | SAM leaf masks and the background-robust hybrids |
| `qsvm.py`, `qsvm_head.py` | quantum-kernel SVM: train, and apply a saved one |
| `eval_cnn.py`, `compare_models.py` | shared-split evaluation and McNemar tests |
| `attribution.py` | attention rollout and Chefer et al. heatmaps |
| `leaf_segment.py` | background removal at inference (GrabCut or SAM) |
| `predict.py`, `app.py` | bit-plane ViT + QSVM on new photos: command line and web page |
| `model_zoo.py`, `inference_app.py` | run all final models side by side |
| `report/` | report, slides, figures and the scripts that make them |
| `data/`, `models/` | generated caches and checkpoints (gitignored) |

## Setup

Python with PyTorch (CUDA) and torchvision, plus `numpy`, `pillow`, `matplotlib`,
`scikit-learn`, `opencv-python`, `qiskit`, `qiskit-machine-learning`, `joblib`,
`transformers` (CvT-13 and SAM), `gradio` (web pages), and `plotly`, `pandas`,
`umap-learn` (figures). There is no pinned requirements file yet.

Checkpoints are not in the repository, so train before evaluating or running the apps.

## Running it

Build the image cache once:

```bash
python prepare_data.py --leaf "D:/LeafData" --out data/leafdata_320
```

CNN: open `plant_disease_cnn.ipynb`, run the cells top to bottom, then
`python eval_cnn.py --ckpt models/best_leaf.pt`.

Baselines:

```bash
python train_vit.py
python train_cvt.py
```

Bit-plane ViT and QSVM:

```bash
python train_bitplane_vit.py --epochs 30 --tag e30
python qsvm.py --qubits 12 --reduce pca --features models/bitplane_vit_p8_fold_e30_features.npz --tag e30
```

Mamba hybrid and its attention control:

```bash
python train_bitplane_hybrid.py --mixer mamba
python train_bitplane_hybrid.py --mixer attn
```

Background-robust models:

```bash
python train_cvt_bgrand.py --cache     # 224 px images and leaf masks, once
python train_cvt_bgrand.py             # CvT-13 with random backgrounds
python make_sam_masks.py               # SAM masks, once
python train_hybrid_robust.py --mixer mamba             # all 8 bit planes
python train_hybrid_robust.py --mixer attn
python train_hybrid_robust.py --mixer mamba --planes 4  # top 4 bit planes
python train_hybrid_robust.py --mixer attn --planes 4
python report/robust_compare.py --set planes
```

`--patch-kernel 24` tries overlapping patches; no results are reported for it yet.

Try it on photos:

```bash
python predict.py leaf.jpg             # one or more images
python app.py                          # simple web page, http://127.0.0.1:7860
python inference_app.py                # all models side by side, http://127.0.0.1:7861
```

`predict.py` and `app.py` use the original bit-plane ViT + QSVM, which is **not**
background-robust (see the table above).

## Data

[LeafData](https://data.mendeley.com/datasets/hb74ynkjcn) (Mendeley, *A Database
of Leaf Images*): 4,502 images at 6000×4000, 12 species, 22 classes.

`prepare_data.py` can also load PlantVillage (`spMohanty/PlantVillage-Dataset` →
`raw/color`, 38 classes, 54,305 images). Set `DATASETS` in the notebook to
`["leaf"]`, `["plantvillage"]` or both; the species sets are disjoint, giving a
60-class problem. No results are reported for that combination.

### Why `prepare_data.py` exists

**The silent problem.** LeafData is nested `Species (P0)/diseased/img.JPG`, and
torchvision's `ImageFolder` treats only the *first* directory level as classes.
Pointing it at LeafData yields 12 species classes with healthy and diseased merged
inside each one, quietly discarding the disease label. Nothing raises; you just
train the wrong model.

**The slow problem.** LeafData's originals are 24 MP. Measured on this machine,
decoding and resizing one costs **141 ms**, against **2.3 ms** of GPU
forward+backward per image at 224 px, so an uncached epoch leaves the GPU about
98% idle. A one-time resize to 320 px short side turns 6.81 GB into 98 MB and the
per-image cost to **1.3 ms**, a 108× reduction.

Feeding the 24 MP images to the network directly is not an option either: at batch
size 1 that needs 15.12 GB, which on an 8 GB card spills to system RAM and runs at
47.7 seconds per image.

## Two decisions worth knowing about

**`CROP_MODE = "fit"`.** LeafData images are 3:2 landscape with the leaf spanning
most of the frame. The usual `Resize(short side) + CenterCrop` throws away part of
the width and clips both leaf tips, often exactly where the lesions are. `"fit"`
resizes the whole image to a square instead. Set `CROP_MODE = "center"` for the
classic behaviour.

**`PV_CAP_PER_CLASS = 400`.** PlantVillage has 12× LeafData's images. Uncapped,
the union is 92% PlantVillage, so LeafData's classes barely move the loss. A cap
of 400 brings it to 19,233 images and 77%. Set to `None` to use every image.

## Metrics

- **Class accuracy**: the full `Species___label` problem the loss optimises.
- **Species accuracy**: did it at least identify the plant?
- **Healthy vs diseased**: the question a grower asks, split into *missed disease*
  (diseased called healthy, the expensive error) and *false alarms*.

## Caveats

- **All training images are lab-shot.** Single detached leaves on a uniform
  background. Field accuracy is expected to be lower and has not been measured.
- **Classes are imbalanced.** Training images per class range from 53 to 241.
- **No leaf-level grouping is available.** LeafData filenames encode only the
  class, not which physical leaf a photo came from. If the set contains several
  shots of one leaf, a random split can place them on both sides and inflate the
  test numbers.
