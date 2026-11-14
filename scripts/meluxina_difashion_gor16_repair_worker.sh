#!/bin/bash
# Numeric-only OOM repair; keep the existing allocation and all original results.
set -euo pipefail
cd /home/users/u105014/DSP-Fashion
GPU_SOURCE=${SLURM_STEP_GPUS:-${CUDA_VISIBLE_DEVICES:-}}
IFS=',' read -r -a GPU_IDS <<< "$GPU_SOURCE"
if (( ${#GPU_IDS[@]} > 1 )); then
  export CUDA_VISIBLE_DEVICES="${GPU_IDS[${SLURM_LOCALID:-0}]}"
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_HOME=/home/users/u105014/model-cache/torch
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DIFASHION_UNET_MICROBATCH=${1:?microbatch}
unset DIFASHION_TASK_LIMIT DIFASHION_VERIFY_MICROBATCH
exec /project/home/p201573/conda-envs/difashion/bin/python -u -m fashion_psp.benchmarks.benchmark_difashion_extra_bon_sharded \
 --data-root /home/users/u105014/difashion-stream-data \
 --image-root /project/home/p201573/u105014/dualfashion-assets/dataset_download/ifashion/semantic_category \
 --checkpoint-root /project/home/p201573/u105014/difashion-assets/extracted/checkpoint-15000 \
 --base-model /project/home/p201573/u105014/difashion-assets/pretrained_models/stable-diffusion-2-base \
 --personal-clip-weights /home/users/u105014/model-cache/openclip/open_clip_model.safetensors \
 --output-root "${2:?output-root}" --methods "${3:-psp,dsp}" --multipliers 16 \
 --task-types gor --tasks 12 --repeats 3 --sample-seed 20261112 --seed-base 2026
