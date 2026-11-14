#!/bin/bash
set -euo pipefail
cd /home/users/u105014/DSP-Fashion
# MeluXina's CUDA_VISIBLE_DEVICES may contain all four GPUs or a socket pair
# shared by multiple ranks. Use the step's complete allocation for unique IDs.
STREAM_GPU_SOURCE=${SLURM_STEP_GPUS:-${CUDA_VISIBLE_DEVICES:-}}
if [[ -n "$STREAM_GPU_SOURCE" ]]; then
  IFS=',' read -r -a STREAM_GPU_IDS <<< "$STREAM_GPU_SOURCE"
  if (( ${#STREAM_GPU_IDS[@]} > 1 )); then
    export CUDA_VISIBLE_DEVICES="${STREAM_GPU_IDS[${SLURM_LOCALID:-0}]}"
  fi
fi
echo "rank=${SLURM_PROCID:-0} local_rank=${SLURM_LOCALID:-0} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
if [[ "${STREAM_BIND_ONLY:-0}" == 1 ]]; then
  exit 0
fi
exec /project/home/p201573/conda-envs/difashion/bin/python -u -m "${STREAM_MODULE:-fashion_psp.experiments.run_difashion_stream_metrics}" \
  --data-root /home/users/u105014/difashion-stream-data \
  --image-root /project/home/p201573/u105014/dualfashion-assets/dataset_download/ifashion/semantic_category \
  --checkpoint-root /project/home/p201573/u105014/difashion-assets/extracted/checkpoint-15000 \
  --base-model /project/home/p201573/u105014/difashion-assets/pretrained_models/stable-diffusion-2-base \
  --personal-clip-weights /home/users/u105014/model-cache/openclip/open_clip_model.safetensors \
  --evaluator /home/users/u105014/DSP-Fashion/DualFashion-main/eval/compatibility_evaluator/ifashion-ckpt/ifashion_evaluator.pth \
  --output-root "${STREAM_OUTPUT:?}" --world-size 4 --rank "${SLURM_PROCID:-0}" --device cuda:0 \
  --seed-batch-size 16 --batch-size 16 --decode-batch-size 4 "$@"
