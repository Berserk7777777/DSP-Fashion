# DualFashion native online efficiency

User request 2026-11-13: export supplementary DiFashion results, then run
DualFashion online BoN/PSP/DSP at compute multipliers 2/4/8/16, plus BoN
3/6/12/24 seeds matching DSP initial pools. Quality-pool collection stays paused.

Existing allocation 5433506 on mel2174 (4xA100 40GB) remains held by step.30
until its original hard deadline 2026-11-14 10:29:46 Beijing. Never cancel the
allocation, resume stopped original batch28153/supervisor13955, or restart
the DualFashion quality pool without user instruction.

Initial controller step.72/smoke.73 was superseded during preflight: the native
Personal loader casts loaded weights to FP16, and casting them back to FP32
does not restore checkpoint precision. That smoke was stopped (only step.73,
never the allocation) and all records preserved in `online-efficiency-strict28-smoke-v1`.
The corrected loader loads checkpoint tensors directly into FP32 and exactly
audits the visual.conv1.weight tensor against the original checkpoint.
New logs are under:
`/home/users/u105014/dualfashion-stream-results/online-efficiency-control-v2/`.
Corrected controller step.77 (launcherPID2002637), started 2026-11-13
05:18:37 CET; smoke step.78; CPU watcher step.79 (launcherPID1059661).
All four smoke configs have identical benchmark SHA256
`7046aa9c191641c47f57a720af2fd2ecba7c9ddc71b4686ecab52b3ad29f7900`.
At2026-11-13 05:27CET all eight corrected smoke records (four PFITB, four GOR)
were successful, all four completion markers present and all four exact FP32
checkpoint conv1 audits passed. BoN2 full-GOR measured runtime was23.155-23.156s,
peak allocated18.70558GiB, reserved18.98633GiB (smoke only, not full-sample means).
Full output: `online-efficiency-strict28-v1`; smoke: `online-efficiency-strict28-smoke-v2`;
separately labelled OOM retry: `online-efficiency-strict28-microbatch32-v1`.
The initial CPU watcher step.74 ended after controller.72. Its replacement
exports live CSV/JSON numerics and makes a final export after the new controller ends.
Its log is `online-efficiency-control-v2/summary-watch.log`. Expected mitigation
rank identities are derived from each completed baseline shard, including
nonconsecutive affected GPU ranks; completion is not falsely labelled by a
fixed four-rank assumption. The watcher never releases the allocation.

Native BF16 generator, FP32 frozen Personal, no TF32 or CPU offload. All
configurations use expandable_segments:True. Full sample: same sampling seed
20261112 and 12 task indices as DiFashion if dataset ordering/count matches;
3 repeats, seed_base2026, nested candidate seeds. Each GPU owns three tasks
and all 16 configurations: 288 records/GPU, 1152 total. Four extra BoN pools
are 3/6/12/24, matching DSP initial pools at compute multipliers2/4/8/16.

All methods have exactly 28*multiplier particle steps per item:

| Method | Initial seeds | Keep after step7 | Second pruning | Terminal |
| --- | --- | --- | --- | --- |
| BoN | multiplier | none | none | step28 keep1 |
| PSP | 2*multiplier | multiplier | step14 keep multiplier/2 | step28 keep1 |
| DSP | 3*multiplier/2 | multiplier | step21 keep multiplier/2 | step28 keep1 |

Live candidates are one tensor batch; reached pruning nodes decode and score
online. No cached candidate images/latents or offline replay. Runtime includes
input encoding, text prompts, generation, reached decoding/reward/pruning;
excludes model load, warmup and numerical result serialization. Memory includes
resident model, text encoder and FP32 reward; report peak allocated and reserved.

PFITB generates one missing item. GOR follows released native autoregressive
generation: four sequential items, selected generated items become context,
current-item Personal selection. No GT images or GT item IDs are used for GOR.
Report full four-item time and 4*28*multiplier item-particle steps. This differs
from DiFashion's joint four-slot denoiser; do not claim identical GOR architecture.
Terminal scoring uses the post-Euler scheduler latent; intermediate scoring uses
pre-update flow x0. Frozen quality collector/native helper sources remain intact.

Tests cover exact budgets, disjoint task shards, survivor latent continuation
and post-Euler terminal scoring. All three passed on remote native Torch.
Controller verifies 44 frozen source hashes before smoke. The bounded smoke is
one BoN2 PFITB and one BoN2 four-item GOR on a distinct sampled task per GPU
(8 measured records). Every full policy has a separate unrecorded warmup and
strict per-inference budget/launch checks; all maximum pools remain unchanged.

OOM records remain in baseline. Automatic transformer-microbatch32 retries only
an affected rank's own failed configurations in a separate output root. Numerical
BF16 batch-layout effects can change trajectories; do not mix retry timings or
selections with unchunked results. Physical transformer launches and logical
denoising steps are recorded separately; actual launch/budget checks run per row.

DiFashion supplementary export downloaded and SHA256/ZIP CRC verified:
`difashion_supplement_20261113_044929.zip`, SHA256
`5a8b5662de94122a11f12344aa036a9ce97ee285eb87fada475fafd13cdcc06c`.
329 numerical records (288 default, 36 BoN24GOR expandable, 5 single-task
probes). Local workbook `difashion-supplement/difashion_supplement_efficiency.xlsx`
has summary, 329 raw measurements and protocol/source provenance. Baseline OOM
and mitigated timings are kept separate. All three sheets rendered and checked.
