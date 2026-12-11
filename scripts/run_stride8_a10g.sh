#!/usr/bin/env bash
# Stride-8 (overlapping, 27 x 27 = 729 patch) 4-bit robust hybrids on an NVIDIA A10G (24 GB).
#
#     bash scripts/run_stride8_a10g.sh            # both mixers, then their QSVM heads
#     MIXERS=mamba bash scripts/run_stride8_a10g.sh
#     SMOKE=1 bash scripts/run_stride8_a10g.sh    # 6 steps x 1 epoch per mixer: checks memory, ~5 min
#     MIXERS=mamba BALANCED=1 REPEATS=2 bash scripts/run_stride8_a10g.sh
#         + class-balanced sampling, each leaf drawn ~2x per epoch with different augmentations
#           (file names get _bal_r2; about 2x the training time)
#     MIXERS=mamba BALANCED=1 BALANCE_POWER=0.5 REPEATS=2 bash ...   # part-way balancing (_bal0.5_r2)
#     MIXERS=mamba BALANCED=1 REPEATS=2 DROPOUT=0.1 bash ...         # + dropout (_bal_r2_do0.1)
#
# What it trains: the same recipe as the 4-bit robust models (random backgrounds with SAM
# masks, background-consistency penalty, 4 registers, top 4 bit planes, 30 epochs), but the
# 16 px patch embedding runs at stride 8 instead of 16, so neighbouring patches overlap by
# half and the ViT sees 729 tokens instead of 196. Pretrained kernel kept; the 14 x 14
# position embedding is resized to 27 x 27 (old centres land exactly on every other point).
#
# No gradient checkpointing (--no-grad-ckpt). Memory measured without it (bf16 autocast):
#     ViT-Mamba  ~0.82 GB per image -> 32 images/step ~27 GB: does NOT fit in 24 GB,
#                so 16 images/step (--pairs 8) x 2 accumulation steps = the same effective batch
#     ViT + attn ~0.34 GB per image -> 32 images/step ~13 GB: fits (--pairs 16, no accumulation)
# If the Mamba run still runs out of memory, use MAMBA_PAIRS=4 MAMBA_ACCUM=4.
#
# Copy to the machine (keep the folder layout; paths are relative to the repo root):
#   code   train_hybrid_robust.py hybrid_mamba.py train_bitplane_vit.py train_cvt_bgrand.py
#          train_vit.py prepare_data.py leaf_segment.py qsvm.py scripts/run_stride8_a10g.sh
#   data   data/leafdata_320/      (112 MB; class names and the split)
#          data/bgrand_cache/      (1.1 GB; *_images, *_labels, *_masks, *_masks_sam .npy)
#   torchvision downloads the ImageNet ViT-B/16 weights (~330 MB) on first run.
# Python packages (versions used on the laptop):
#   pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu126
#   pip install numpy==2.4.6 scikit-learn==1.9.0 opencv-python-headless pillow \
#               qiskit==2.5.2 qiskit-machine-learning==0.9.1 joblib
#
# Bring back (into models/ on the laptop) for the inference app and report/robust_compare.py:
#   models/bitplane_vit_{mamba,attn}_robust_p4_s8{.pt,_features.npz,_preds.npz,_results.json}
#   models/qsvm_pca12_r2_{mamba,attn}_robust_p4_s8_{model.joblib,results.json}
#   models/robust_{mamba,attn}_p4_s8_train.log, models/qsvm_{mamba,attn}_robust_p4_s8.log

set -euo pipefail
cd "$(dirname "$0")/.."

MIXERS=${MIXERS:-"mamba attn"}
PY=${PY:-python}
WORKERS=${WORKERS:-$(( $(nproc) > 8 ? 8 : $(nproc) ))}
MAMBA_PAIRS=${MAMBA_PAIRS:-8};  MAMBA_ACCUM=${MAMBA_ACCUM:-2}
ATTN_PAIRS=${ATTN_PAIRS:-16};   ATTN_ACCUM=${ATTN_ACCUM:-1}
SMOKE=${SMOKE:-0}
BALANCED=${BALANCED:-0}       # 1: class-balanced sampling
BALANCE_POWER=${BALANCE_POWER:-1}   # with BALANCED=1: weight ~ 1/count^power (0.5 = part-way)
REPEATS=${REPEATS:-1}         # draws per leaf per epoch, each differently augmented
DROPOUT=${DROPOUT:-0}         # dropout rate in the ViT MLPs, Mamba outputs and head (e.g. 0.1)
SAMPLING=(); SUFFIX=""
if [ "$BALANCED" = 1 ]; then
    SAMPLING+=(--balanced --balance-power "$BALANCE_POWER")
    if [ "$BALANCE_POWER" = 1 ]; then SUFFIX+=_bal; else SUFFIX+=_bal$BALANCE_POWER; fi
fi
if [ "$REPEATS" != 1 ]; then SAMPLING+=(--repeats "$REPEATS"); SUFFIX+=_r$REPEATS; fi
if [ "$DROPOUT" != 0 ]; then SAMPLING+=(--dropout "$DROPOUT"); SUFFIX+=_do$DROPOUT; fi

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True     # less fragmentation at 734 tokens

for f in data/bgrand_cache/train_images.npy data/bgrand_cache/train_masks_sam.npy \
         data/bgrand_cache/test_masks.npy data/leafdata_320; do
    [ -e "$f" ] || { echo "missing $f (see the copy list at the top of this script)"; exit 1; }
done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))"
mkdir -p models

for MIX in $MIXERS; do
    if [ "$MIX" = mamba ]; then PAIRS=$MAMBA_PAIRS; ACCUM=$MAMBA_ACCUM; else PAIRS=$ATTN_PAIRS; ACCUM=$ATTN_ACCUM; fi
    TAG=${MIX}_robust_p4_s8${SUFFIX}
    STEM=bitplane_vit_${TAG}
    ARGS=(--mixer "$MIX" --planes 4 --patch-stride 8 --no-grad-ckpt
          --pairs "$PAIRS" --accum "$ACCUM" --workers "$WORKERS" --eval-batch 32 "${SAMPLING[@]}")
    if [ "$SMOKE" = 1 ]; then
        echo "== smoke test $MIX: ${PAIRS} leaves x 2 views x accum ${ACCUM}"
        "$PY" train_hybrid_robust.py "${ARGS[@]}" --epochs 1 --max-steps $((6 * ACCUM))
        rm -f models/${STEM}.pt models/${STEM}_features.npz models/${STEM}_preds.npz models/${STEM}_results.json
        continue
    fi
    echo "== training $MIX ($(date))"
    "$PY" train_hybrid_robust.py "${ARGS[@]}" 2>&1 | tee models/robust_${MIX}_p4_s8${SUFFIX}_train.log
    echo "== QSVM head for $MIX ($(date))"
    "$PY" qsvm.py --qubits 12 --reduce pca --tag ${TAG} \
        --features models/${STEM}_features.npz 2>&1 | tee models/qsvm_${TAG}.log
done
echo "== done ($(date))"
