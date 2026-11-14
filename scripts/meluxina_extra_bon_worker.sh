#!/bin/bash
# Runs only within the existing allocation; never cancels or releases it.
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
PYTHON=/project/home/p201573/conda-envs/difashion/bin/python
BASE=/home/users/u105014/difashion-stream-results
RANK=${SLURM_PROCID:-0}
PHASE=${1:?}
COMMON=(--data-root /home/users/u105014/difashion-stream-data
 --image-root /project/home/p201573/u105014/dualfashion-assets/dataset_download/ifashion/semantic_category
 --checkpoint-root /project/home/p201573/u105014/difashion-assets/extracted/checkpoint-15000
 --base-model /project/home/p201573/u105014/difashion-assets/pretrained_models/stable-diffusion-2-base
 --personal-clip-weights /home/users/u105014/model-cache/openclip/open_clip_model.safetensors)
run_extra() {
  "$PYTHON" -u -m fashion_psp.benchmarks.benchmark_difashion_extra_bon "${COMMON[@]}" "$@"
}
run_sharded() {
  "$PYTHON" -u -m fashion_psp.benchmarks.benchmark_difashion_extra_bon_sharded "${COMMON[@]}" "$@"
}
has_success() {
  "$PYTHON" -c 'import json,sys,pathlib; rows=[json.loads(s) for p in pathlib.Path(sys.argv[1]).glob("measurements_rank*.jsonl") for s in p.read_text().splitlines() if s]; sys.exit(0 if any(r["status"]=="ok" and r["task_type"]=="gor" for r in rows) else 1)' "$1"
}
if [[ "$PHASE" == smoke ]]; then
  export DIFASHION_TASK_LIMIT=1
  run_extra --output-root "$BASE/online-efficiency-bon-extra-smoke-v1" --methods bon --multipliers 3,6,12,24 --tasks 12 --repeats 1
elif [[ "$PHASE" == oom-smoke ]]; then
  export DIFASHION_TASK_LIMIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  case "$RANK" in
    0) LABEL=bon24-expandable; METHOD=bon; MULT=24; TYPES=gor ;;
    1) LABEL=psp16-expandable; METHOD=psp; MULT=16; TYPES=gor ;;
    2) LABEL=dsp16-expandable; METHOD=dsp; MULT=16; TYPES=gor ;;
    3) LABEL=bon24-microbatch64; METHOD=bon; MULT=24; TYPES=pfitb,gor
       export DIFASHION_UNET_MICROBATCH=64 DIFASHION_VERIFY_MICROBATCH=1 ;;
  esac
  run_extra --output-root "$BASE/online-efficiency-oom-probes-v1/$LABEL" --methods "$METHOD" --multipliers "$MULT" --task-types "$TYPES" --tasks 12 --repeats 1 --rank 0 --world-size 1
elif [[ "$PHASE" == full ]]; then
  run_sharded --output-root "$BASE/online-efficiency-bon-extra-v1" --methods bon --multipliers 3,6,12,24 --tasks 12 --repeats 3
    if ! "$PYTHON" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); rows=[json.loads(s) for s in p.read_text().splitlines() if s]; sys.exit(0 if sum(r["task_type"]=="gor" and r["multiplier"]==24 and r["status"]=="ok" for r in rows)==9 else 1)' "$BASE/online-efficiency-bon-extra-v1/measurements_rank$RANK.jsonl"; then
      export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
      if has_success "$BASE/online-efficiency-oom-probes-v1/bon24-expandable"; then
        LABEL=bon24-gor-expandable-v1
      elif has_success "$BASE/online-efficiency-oom-probes-v1/bon24-microbatch64"; then
        LABEL=bon24-gor-microbatch64-v1
        export DIFASHION_UNET_MICROBATCH=64
      else
        echo 'No validated mitigation for BoN24 GOR; baseline OOM observations preserved.'
        LABEL=
      fi
      if [[ -n "$LABEL" ]]; then
        run_sharded --output-root "$BASE/online-efficiency-$LABEL" --methods bon --multipliers 24 --task-types gor --tasks 12 --repeats 3
      fi
    fi
  if [[ "$RANK" == 2 ]]; then
    # Finish the ten immutable-key records still pending in the original experiment.
    "$PYTHON" -u -m fashion_psp.benchmarks.benchmark_difashion_online_efficiency "${COMMON[@]}" --output-root "$BASE/online-efficiency-strict50-v1" --tasks 12 --repeats 3 --rank 2 --world-size 4
    "$PYTHON" scripts/summarize_online_efficiency.py "$BASE/online-efficiency-strict50-v1"
  fi
else
  echo "Unknown phase: $PHASE" >&2
  exit 2
fi
