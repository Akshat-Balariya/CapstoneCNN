# Project Status — Plant Disease Detection Capstone

_Last updated: 2026-10-02 · branch `bitplane-vit-qsvm`_

## Done so far

### 1. CNN built from scratch (commit `eb86f5d`)

- **`prepare_data.py`** fixes two data problems:
  - **ImageFolder trap.** Pointed at LeafData, `ImageFolder` would silently merge
    each species' healthy and diseased leaves into one class.
  - **Image cache.** Resizing once to 320 px cuts loading cost 108× (6.81 GB down to 98 MB).
- **`plant_disease_cnn.ipynb`** is a VGG-style CNN with about 4.85M parameters and
  no pretrained weights.
  - LeafData, 22 classes: **95.86% test accuracy**
  - species accuracy: 97.78%
  - healthy vs diseased: 97.93%

### 2. ViT baselines, bit-plane ViT and QSVM (commit `b8038c6`)

| model | val | test (677 images) |
|---|---|---|
| RGB ViT-B/16, pretrained and fine-tuned | 97.5–97.8% | **96.90%** |
| CNN from scratch | — | 96.01% |
| Bit-plane ViT (24 bit planes, 30 epochs) | 93.06% | 94.39% |
| Bit-plane ViT features → classical RBF-SVM | — | 93.65% |
| Bit-plane ViT features → **QSVM** (12 qubits, PCA-12, ZZ kernel) | 92.47% | 93.35% |
| ViT trained from scratch, 40 epochs | 89.5% | — |
| ViT linear probe (backbone frozen) | 87.0% | — |

Supporting scripts:

- **`train_vit.py`** trains the RGB ViT baselines.
- **`train_bitplane_vit.py`** trains the bit-plane ViT and dumps its CLS features
  for the QSVM.
- **`qsvm.py`** runs a ZZ-feature-map fidelity kernel on Qiskit's statevector
  simulator, with a classical RBF-SVM on the same features as a reference.
- **`eval_cnn.py`** re-evaluates the CNN on the shared test split.
- **`compare_models.py`** runs McNemar significance tests between models.
- **`vault/`** is an Obsidian study vault with concept notes, a presentation script
  and likely questions.

### 3. Not committed yet

- README and notebook edits that swap the old rough timings for measured ones
  (141 ms decode, 2.3 ms GPU step, 15.12 GB at full resolution).
- `vault/`, `vault.zip` and `.idea/misc.xml` are untracked.

## Still needed

1. **The QSVM shows no advantage.** It scores slightly below a classical RBF-SVM on
   the same features (93.35% vs 93.65%), and both score below the bit-plane ViT's
   own linear head (94.39%). Either:
   - present this honestly as "no quantum advantage at this scale", or
   - try more: other qubit counts or reps, LDA vs PCA (LDA-10 only reached 86.7% on
     val), other entanglement patterns, or a projected kernel.
2. **Bit-plane ViT vs plain RGB ViT.** The bit-plane input costs about 2.5 points
   against plain RGB (94.4% vs 96.9%). The project needs a stated reason for using
   bit planes, such as robustness, an ablation or interpretability. Otherwise it
   reads as a negative result.
3. **Fix the CNN number mismatch.** The README and vault say 95.86%, but the shared
   split gives 96.01%. Pick one canonical evaluation and use it everywhere.
4. **Update the docs.** The README and the vault still describe only the CNN. Add:
   - sections on the ViTs, the bit-plane ViT and the QSVM
   - a results table
   - the McNemar significance results
   - how to run each script
5. **Run McNemar on the final models and save the output.** `compare_models.py`
   exists, but its results aren't saved anywhere yet.
6. **Optional, if time allows:**
   - the 60-class LeafData + PlantVillage run (supported in code, no checkpoint yet)
   - QSVM on IBM hardware or a noisy simulator
   - field-image or out-of-distribution testing to address the "lab-shot only" caveat
7. **Housekeeping:**
   - commit the README and notebook edits
   - decide whether `vault/` goes into git, and drop `vault.zip` either way
   - add `.idea/misc.xml` to `.gitignore`

## Suggested order

1. Fix the CNN number (item 3).
2. Run McNemar and save the output (item 5).
3. Update the README and vault (item 4), framing items 1 and 2 as findings rather
   than open problems.
