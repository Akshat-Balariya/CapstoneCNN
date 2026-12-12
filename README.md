# Bit-Plane ViT-Mamba for Leaf Disease Classification

A pretrained ViT-B/16 that reads the **top four bit planes** of each colour channel
instead of RGB pixels, with four bidirectional **Mamba-2** blocks inserted after its
last four encoder layers. It is trained so that it relies less on the photograph's
background. The task is 22 classes over 12 plant species (healthy/diseased; Bael has
only diseased leaves, Basil only healthy).

This repository holds the code for the paper *Bit-Plane Vision Transformer with
Bidirectional Mamba-2 Blocks for Background-Robust Leaf Disease Classification*.
Paper sources and figure scripts are in [`paper/`](paper), Colab notebooks in
[`colab/`](colab).

## Results

All numbers are on the same 677-image test split (seed 42: 3,148 train, 677
validation, 677 test).

### Final model

| metric | value |
|---|---|
| class accuracy (22 classes) | **94.68%** |
| species accuracy | 98.08% |
| healthy vs diseased | 96.31% (19 of 335 diseased missed, 6 false alarms of 342 healthy) |
| macro ROC-AUC | 0.998 |
| unseen patterned backgrounds | 92.9% |
| unseen real-photograph backgrounds | **69.1%** |

### When the background changes

Each test leaf is cut out and pasted onto a background never used in training
(class accuracy):

| model | original | species | patterns | real photos |
|---|---|---|---|---|
| ViT-B/16 (RGB) | 96.90% | 99.26% | - | - |
| Bit-plane ViT (8 bits) | 94.39% | 98.38% | 17.3% | 11.2% |
| ViT-Mamba (8 bits) | 95.57% | 99.11% | 14.6% | 10.0% |
| **ViT-Mamba robust (final)** | 94.68% | 98.08% | **92.9%** | **69.1%** |

### Ablation

One change at a time; indented rows build on the row above them.

| variant | original | patterns | real photos |
|---|---|---|---|
| Robust, 8 bit planes, stride 16 | 89.66% | 86.0% | 40.2% |
| + top 4 bit planes | 93.50% | 91.3% | 62.8% |
| &emsp;+ 24x24 overlapping kernel | 89.81% | 86.0% | 64.5% |
| &emsp;+ stride 8 | 95.42% | 94.4% | 62.3% |
| &emsp;&emsp;+ balanced sampler x2 | 94.53% | 93.1% | 48.4% |
| &emsp;&emsp;+ balance power 0.5 x2 | 95.13% | 92.6% | 47.1% |
| &emsp;&emsp;+ balanced x2 + dropout 0.1 | 94.68% | 92.9% | **69.1%** |

With only the most significant bit (3 planes, stride 16, trained with the Colab
notebook) the model scored 81.4% on original images, 82.7% on patterns and 65.4% on
real photos.

### Classifiers on the final model's features

| classifier | class | species | healthy vs diseased |
|---|---|---|---|
| Linear head | 94.68% | 98.08% | 96.31% |
| RBF-SVM | 94.53% | 97.93% | 96.31% |
| Quantum-kernel SVM | 94.68% | 98.08% | 96.16% |

The kernels match the linear head but do not beat it: no quantum advantage here.

**These are not field photos.** The real-photograph test composites the same lab
leaves onto scikit-learn's two sample photographs. Real outdoor accuracy is
unmeasured.

The repository also contains other baselines and controls that the paper does not
cover, some of which score higher on the background tests than the model above. They
are documented in [`report/`](report) (dated October 2026).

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
| `paper/` | IEEE paper sources and figure scripts |
| `colab/` | one-click training and data/bit-plane walkthrough notebooks |
| `report/` | report, slides, figures and the scripts that make them |
| `data/`, `models/` | generated caches and checkpoints (gitignored) |

## Setup

Python with PyTorch (CUDA) and torchvision, plus `numpy`, `pillow`, `matplotlib`,
`scikit-learn`, `opencv-python`, `qiskit`, `qiskit-machine-learning`, `joblib`,
`transformers` (CvT-13 and SAM), `gradio` (web pages), and `plotly`, `pandas`,
`umap-learn` (figures). There is no pinned requirements file yet.

Checkpoints are not in the repository, so train before evaluating or running the apps.

## Setup

Python with PyTorch (CUDA) and torchvision, plus `numpy`, `pillow`, `matplotlib`,
`scikit-learn`, `opencv-python`, `qiskit`, `qiskit-machine-learning`, `joblib`,
`transformers` (CvT-13 and SAM), `gradio` (web pages), and `plotly`, `pandas`,
`umap-learn` (figures). There is no pinned requirements file yet.

Checkpoints are not in the repository, so train before evaluating or running the apps.

## Running it

Build the image cache and leaf masks once:

```bash
python prepare_data.py --leaf "D:/LeafData" --out data/leafdata_320
python train_cvt_bgrand.py --cache     # 224 px images and masks
python make_sam_masks.py               # SAM masks
```

Train the final model (about 98 minutes on one cloud GPU):

```bash
python train_hybrid_robust.py --mixer mamba --planes 4 --patch-stride 8 --pairs 8 --accum 2 --balanced --repeats 2 --dropout 0.1
```

Quantum-kernel SVM on its features:

```bash
python qsvm.py --qubits 12 --reduce pca --features models/bitplane_vit_mamba_robust_p4_s8_bal_r2_do0.1_features.npz --tag mamba_robust_p4_s8_bal_r2_do0.1
```

Without a local GPU, use
[`colab/ViTMamba_end_to_end_colab.ipynb`](colab/ViTMamba_end_to_end_colab.ipynb).

## Data

[LeafData](https://data.mendeley.com/datasets/hb74ynkjcn/5) (Chouhan et al.,
*A Database of Leaf Images*, Mendeley Data, v5): 4,502 usable images, 12 species,
22 classes.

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
