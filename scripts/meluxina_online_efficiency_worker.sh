#!/bin/bash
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
exec /project/home/p201573/conda-envs/difashion/bin/python -u -m fashion_psp.benchmarks.benchmark_difashion_online_efficiency \
 --data-root /home/users/u105014/difashion-stream-data \
 --image-root /project/home/p201573/u105014/dualfashion-assets/dataset_download/ifashion/semantic_category \
 --checkpoint-root /project/home/p201573/u105014/difashion-assets/extracted/checkpoint-15000 \
 --base-model /project/home/p201573/u105014/difashion-assets/pretrained_models/stable-diffusion-2-base \
 --personal-clip-weights /home/users/u105014/model-cache/openclip/open_clip_model.safetensors \
 --output-root "${EFFICIENCY_OUTPUT:?}" "$@"
