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
echo "rank=${SLURM_PROCID:-0} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
exec /project/home/p201573/conda-envs/dualfashion/bin/python -u -m fashion_psp.experiments.run_dualfashion_stream_metrics \
 --data-root /project/home/p201573/u105014/dualfashion-assets/dataset_download/ifashion \
 --image-root /project/home/p201573/u105014/dualfashion-assets/dataset_download/ifashion/semantic_category \
 --model-path /project/home/p201573/u105014/dualfashion-assets/checkpoint/0057501 \
 --processed-info-root /home/users/u105014/DSP-Fashion/DualFashion-main/processed_info \
 --personal-clip-weights /home/users/u105014/model-cache/openclip/open_clip_model.safetensors \
 --evaluator /home/users/u105014/DSP-Fashion/DualFashion-main/eval/compatibility_evaluator/ifashion-ckpt/ifashion_evaluator.pth \
 --output-root "${DUAL_STREAM_OUTPUT:?}" --seed-batch-size 4 --batch-size 8 --decode-batch-size 2 "$@"
