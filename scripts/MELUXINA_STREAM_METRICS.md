# DiFashion 50-step metrics without generated image files

## Sparse-tail continuation requested on 2026-11-09

The active continuation uses `run_difashion_stream_sparse_metrics.py`, keeping
the original generator file, frozen generation protocol, assets and seed batches
unchanged. PSP seed positions are one-based here:

| Seed positions | Compatibility/Personal steps | Terminal CS/CIS/LPIPS |
| --- | --- | --- |
| 1–16 | All 1–50 | 50 |
| 17–24 | 13, 24, 37, 50 | 50 |
| 25–32 | 13, 24, 50 | 50 |

BoN still scores all five metrics at step 50. Every trajectory still executes
50 diffusion calls; savings come from skipped intermediate VAE decoding and
metric evaluation. Completed full trajectories are never deleted or recomputed.
New `collection_plans` and `candidate_plans` SQLite tables bind the sparse source
fingerprints and per-candidate schedule to the same transaction as the scores
and completion ledger. Existing unmarked candidates retain the full schedule.
The exporter validates each candidate against its own recorded schedule. Its
single table now includes `evaluation_policy` (113 columns); blank cells for
unrequested steps are intentional. Candidate count stays 317,808. Total metric
rows depend on how many full trajectories were preserved at the switch.

`meluxina_stream_sparse_resume.sh` runs as a small overlapping CPU step inside
the existing GPU allocation. It verifies and pauses only the original batch
shell, terminates only the original generation step, and makes consistent SQLite
backups in `before_sparse_resume/`. It tests four sparse task pools, compares
their requested metrics against preserved full trajectories, and starts four
continuation workers in the SAME allocation. Original logs remain in place;
new logs are `rank-N-sparse.log`. The allocation is not canceled or requeued.
If validation or continuation fails, the allocation remains held for recovery.
Only after complete coverage and successful table export is the original batch
shell resumed for normal resource release. Because its legacy srun was
intentionally stopped, Slurm may mark the legacy batch FAILED at that point;
this is distinct from collector failure. `status.json` and the independent
`afterany` CPU export validate scientific completion.

Verified handoff on 2026-11-09 (Beijing 15:45): allocation **5433506** stayed
RUNNING on mel2174 with four A100s; continuation step **5433506.15** committed
new results on all four ranks. The preserved cutoff is 87,296 candidates and
2,937,920 score records. A read-only SQL comparison of every original score and
completion field against the four backups found zero missing or changed values,
and the original protocol JSON is identical. The sparse four-task smoke passed
with 192 candidates / 3,488 score rows, no saved generated images, and maximum
native metric difference 7.63e-6 (Compatibility and LPIPS matched exactly).
The sparse second PSP batch writes 56 rows instead of 800 and took about
35.6–37.2 seconds warm versus about 93–96 seconds for full scoring. The first
production batch took about 47 seconds including cold LPIPS initialization.
Each rank resumed from 21,824 candidates and reached 21,840 (87,360 total).

GPU binding must use the complete `SLURM_STEP_GPUS` list indexed by local rank:
this cluster can expose the same socket GPU pair to two ranks through
`CUDA_VISIBLE_DEVICES`. The worker's diagnostic `STREAM_BIND_ONLY=1` verified
unique GPU IDs 0/1/2/3 before the successful launch. The initial smoke step .9
failed before generation due to that binding issue; step .13 passed after the
fix. Its startup errors remain in append-only smoke logs for traceability.

The original full-step protocol and its initial tests/submission history follow.

The online collector evaluates every candidate, without pruning or selecting a
policy. It never writes generated images, intermediate latents, or per-task
metadata files. Images are decoded to PIL objects in memory and discarded after
FP32 scoring with the existing native offline evaluator.

Protocol:

| Pool | Groups | Seeds per task | Base seed | Scores |
| --- | --- | --- | --- | --- |
| BoN | 0, 1, 2 | 16 | 42 | All five metrics at step 50 |
| PSP | 0, 1, 2 | 32 | 2026 | Compatibility and Personal at steps 1–50; CS, CIS, LPIPS also at step 50 |

The seed is `base + group*1000000 + original_task_index*10000 + candidate_index`.
The strict existing protocol uses PNDM inference argument **49**, yielding
**50 actual UNet calls**. Steps 1–49 decode the native pre-update x_prediction;
step 50 decodes the terminal scheduler latent. CS, CIS and Personal are cosine
similarities scaled by 100; Compatibility is the native sigmoid score; LPIPS
uses VGG. Ground-truth metadata is validated up front and used only for terminal
diagnostics; scores do not alter generation. The source, asset signatures, batches, and settings are frozen in
each SQLite shard to reject incompatible resumes.

Verified server paths:

- Code: `/home/users/u105014/DSP-Fashion`
- Dataset: `/project/home/p201573/u105014/dualfashion-assets/dataset_download/ifashion`
- Metadata view: `/home/users/u105014/difashion-stream-data/ifashion`
- DiFashion checkpoint parent: `/project/home/p201573/u105014/difashion-assets/extracted/checkpoint-15000`
- Base model: `/project/home/p201573/u105014/difashion-assets/pretrained_models/stable-diffusion-2-base`
- Compatibility checkpoint: `DualFashion-main/eval/compatibility_evaluator/ifashion-ckpt/ifashion_evaluator.pth`
- OpenCLIP: `/home/users/u105014/model-cache/openclip/open_clip_model.safetensors`
- Torch cache: `/home/users/u105014/model-cache/torch`
- Default full output: `/home/users/u105014/difashion-stream-results/strict50_bon16_psp32`

The two source datasets have exactly equal image-path arrays and FITB condition
arrays (uids, oids, outfits, category, input_ids). There are 2,207 tasks and
344,187 image index entries, with zero missing image files in the shared image
tree. The metadata view adds seven symlinks and copies no datasets.

Four Slurm tasks each own one A100 and disjoint task indices modulo four. Each
process batches 16 seeds for diffusion and 16 images for FP32 metrics, with
intermediate VAE decode microbatches of four images.
Each complete batch commits its candidate metrics and completion records in a
single SQLite transaction. Interrupted batches are regenerated on restart.
Resubmit the same configuration and output directory to resume; changing batch
sizes, assets, or scoring source requires a new output directory.

Submission after the smoke run passes:

```bash
cd /home/users/u105014/DSP-Fashion
sbatch scripts/meluxina_stream.sbatch
# Use the returned GPU job ID below. Export runs even if interrupted,
# and returns a nonzero status if the candidate pool is incomplete.
sbatch --dependency=afterany:GPU_JOB_ID scripts/meluxina_stream_export.sbatch
```

The default GPU allocation uses the permitted long QoS with a six-day maximum;
Slurm releases it as soon as computation ends. The independent CPU export starts after GPU allocation
release. All allocations are managed and released by Slurm on exit, failure,
or cancellation; no unmanaged GPU processes are started on login nodes.

The full output contains four `metrics_rankN.sqlite` files, four rank logs,
`candidate_metrics.csv` and `status.json`, plus a temporary SQLite journal or
CSV export file during writes. It does not scale the file count with tasks,
seeds or steps. Slurm logs reside in the code directory. Expected full coverage
is **317,808 candidates** and **10,699,536 underlying step metrics**. The single
CSV has **317,808 rows and 112 columns**: one row per seed, containing group,
method, task, uid, oid, seed slot, seed, the five terminal metrics, and 50 pairs
of Compatibility/Personal step columns. BoN intermediate columns are empty.
The row count fits an Excel worksheet; the authoritative SQLite shards retain
the full long-format data, including step timesteps and image semantics.
The standalone CPU exporter validates seeds, task shards, every expected step,
finite metrics, completion ledgers, source fingerprints, and absence of output
image/latent files before declaring complete coverage.

Checks include interrupted transaction rollback, incomplete export detection,
mixed protocol rejection, a GPU comparison of native file and in-memory
scoring within 1e-6 for all five metrics, and a four-GPU smoke run across all
three groups. A complete smoke with four seeds per method and four tasks has
96 candidates and 2,448 metric rows.

The worker explicitly isolates `CUDA_VISIBLE_DEVICES` using `SLURM_LOCALID`:
this cluster currently supplies all four GPU IDs to each srun process even
when per-task GPU binding is requested.

Submitted jobs on 2026-11-08:

- CPU input audit: `5433435` (completed; zero missing images).
- CPU weight provisioning: `5433452` (completed).
- Four-GPU, three-group smoke: `5433480`; CPU export `5433492`
  (completed; 96 candidates, 2,448 step rows, zero saved images).
- Larger batch verification: GPU `5433497`; CPU export `5433500`.
- Full GPU run: `5433506`, dependent on successful larger-batch export.
- Full CPU table export: `5433507`, dependent on full GPU exit.

The larger-batch sample measured about 41–43 seconds for 16 BoN terminal
candidates and 94–96 seconds for 16 complete PSP trajectories. Four-card
utilization was 87–88% in the sampled generation/scoring interval, with about
14.6 GiB peak allocated VRAM per card. Extrapolation suggests roughly 4–5 days
for all tasks and groups, plus queue time; the four-task sample is an estimate,
not a completion guarantee.

```bash
squeue -u u105014
sacct -j 5433506,5433507 --format=JobID,State,Elapsed,ExitCode
```

Only resubmit to the same output directory after the previous allocation has
exited. Keep the frozen generation/scoring files unchanged while the run is
active: resume and export intentionally reject changed source fingerprints.
