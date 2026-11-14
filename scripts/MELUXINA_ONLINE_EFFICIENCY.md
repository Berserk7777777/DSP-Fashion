# DiFashion online efficiency experiment

The completed strict50 candidate pool remains unchanged. A separate online
benchmark uses the same DiFashion checkpoint, guidance (12/4/5), resolution512,
50 actual PNDM calls (argument49), FP16 diffusion, FP32 Personal reward, and
disabled TF32. It never reads the candidate database to simulate inference.
No generated images or latents are saved.

| Nominal multiplier | BoN initial seeds | PSP initial seeds | DSP initial seeds | Particle steps per generated slot |
| --- | --- | --- | --- | --- |
| 2 | 2 | 4 | 3 | 100 |
| 4 | 4 | 8 | 6 | 200 |
| 8 | 8 | 16 | 12 | 400 |
| 16 | 16 | 32 | 24 | 800 |

For multiplier B, PSP retains B seeds at call13 and B/2 at call24. DSP retains
B at call13 and B/2 at call37. Both select one at call50. These integer nodes
make the denoising particle budget exactly equal to BoN (50B). The multiplier
is a denoising-work ratio, not a claim of equal measured time: decode, reward,
selection and launch overhead are included in the measured runtime.

PFITB fills one blank using its visible three-item context. GOR jointly
generates all four items from empty slots and supplied category/text conditions;
one GOR seed is one whole outfit, so its item-particle budget is four times the
PFITB budget. GOR Personal is the mean of the four generated item scores. No GT
image, terminal cache score, or offline oracle enters selection.

All live seeds form a single tensor batch, including after pruning. Scheduler
history (PNDM ets, cur_sample, cur_model_output, counter), prior mutual-guidance
latents and initial latents are retained and sliced by complete outfit blocks.
Existing frozen backbone sources are imported unchanged. CPU tests using the
real DiFashion loop verified bitwise-equivalent terminal latents after batch
reordering/pruning for both one-item PFITB and four-item GOR.

The paired 12 task indices sampled before timing with Python Random(20261112):
474,720,841,849,863,997,1023,1450,1566,1783,1942,2069.
Each task type/configuration is measured three times with identical nested
seed pools: 2026 + original_task_index*10000 + seed_slot. This benchmark uses
group0 only; repetitions measure timing variation, not independent quality runs.
Method order is deterministically shuffled for each task/repeat. One unrecorded
warmup runs per method/task type/multiplier. Models remain resident on GPU.

Runtime starts before context loading/encoding and initialization, and ends
after final online selection with CUDA synchronization. It includes all
reached VAE decode (microbatch4), Personal scoring (microbatch16), pruning and
state continuation. Cold model loading, warmup, result serialization, and
post-selection CS/CIS/LPIPS/Compatibility evaluation are excluded. UNet CUDA
event time and generation/decode/reward/prune wall times are also recorded.
Peak CUDA allocated/reserved GiB includes resident generator and reward models;
this is distinct from sampled nvidia-smi memory. No CPU offload is enabled.

Each of the four A100s owns one multiplier, and methods within a multiplier
share the same GPU. There are24 configurations and864 intended measured
task/repeat records. This layout measures per-request GPU latency; it does not
claim that four-GPU concurrency accelerates a single request. Cross-multiplier
comparisons should account for device placement. An OOM is recorded, and later
records of that task type/method/multiplier are marked skipped; no seed-count
reduction or serial fallback is substituted for a missing parallel result.

Outputs under `/home/users/u105014/difashion-stream-results/`:

- `online-efficiency-strict50-smoke-v1/`: one-task GPU preflight for all24 configurations.
- `online-efficiency-strict50-v1/`: independent per-rank JSONL measurements,
  warmup records, source/asset contracts, completion status, and aggregated
  `per_task.csv`, `summary.csv`, `summary.json` after the workers finish.
- `strict50_bon16_psp32/online-efficiency-control.log`: smoke gate and production control log.

The controller runs inside allocation5433506 and never cancels/requeues it or
resumes its stopped original batch shell. The existing hold watcher continues
to retain all four GPUs until the Slurm hard deadline, Nov14 10:29:46 Beijing,
even when the benchmark finishes or errors. No new allocation is requested.
