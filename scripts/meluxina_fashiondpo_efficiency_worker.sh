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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYTHON=/project/home/p201573/conda-envs/fashiondpo/bin/python
BASE=/home/users/u105014/fashiondpo-stream-results
COMMON=(--data-root /home/users/u105014/difashion-stream-data
 --image-root /project/home/p201573/u105014/dualfashion-assets/dataset_download/ifashion/semantic_category
 --model-path /project/home/p201573/u105014/fashiondpo-assets
 --base-model /project/home/p201573/u105014/difashion-assets/pretrained_models/stable-diffusion-2-base
 --personal-clip-weights /home/users/u105014/model-cache/openclip/open_clip_model.safetensors
 --tasks 12)
run() { "$PYTHON" -u -m fashion_psp.benchmarks.benchmark_fashiondpo_online_efficiency "${COMMON[@]}" "$@"; }
if [[ "${1:?}" == smoke ]]; then
  run --output-root "$BASE/online-efficiency-ddim50-smoke-v2" --repeats 1 --smoke
elif [[ "$1" == full ]]; then
  run --output-root "$BASE/online-efficiency-ddim50-v1" --repeats 3
  if "$PYTHON" -c 'import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); sys.exit(0 if any(json.loads(s)["status"]!="ok" for s in p.read_text().splitlines() if s) else 1)' "$BASE/online-efficiency-ddim50-v1/measurements_rank${SLURM_PROCID:-0}.jsonl"; then
    run --output-root "$BASE/online-efficiency-ddim50-microbatch64-v1" --repeats 3 \
      --unet-microbatch 64 --retry-failures-from "$BASE/online-efficiency-ddim50-v1"
  fi
else
  echo 'Expected smoke or full' >&2
  exit 2
fi
