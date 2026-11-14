# FashionDPO default-step online efficiency

Requested sequence: export completed DualFashion measurements first, then run
FashionDPO with its default step argument. DualFashion was validated at
1152/1152 successful measurements and exported locally as
`outputs/01a1b8a6-ab72-79c1-b0f7-30d01c9b5dfc/efficiency-results-20261113/dualfashion-export/dualfashion_efficiency.xlsx`.
The numerical archive SHA256 is
`a4aaa4e9635618b493b1e2779127ebbd0867c14532cfcdb945e6bddd636e56f5`.

## Allocation and paths

- Reuse existing job `5433506` on `mel2174`, four A100 40GB.
- Holder step `.30` must remain; never cancel the allocation.
- Hard deadline: 2026-11-14 10:29:46 Beijing.
- DualFashion quality collection stays paused. Never resume legacy
  batch28153/supervisor13955 or quality collection without user instruction.
- Current controller launch: 2026-11-13 17:52:27 Beijing, login launcher
  PID1759363, CPU step `.88`, smoke step `.89`. The initial controller `.85` / smoke `.86` exited during the
  reference-return adapter preflight, before any production measurements.
  Those logs/configurations remain preserved; smoke-v1 is marked superseded.
- Results: `/home/users/u105014/fashiondpo-stream-results`.
- Controller log: `online-efficiency-control-v2/control.log`.
- Per-GPU logs: `online-efficiency-control-v2/{smoke,full}/rank-N.log`.
- Smoke: `online-efficiency-ddim50-smoke-v2`.
- Baseline: `online-efficiency-ddim50-v1`.
- Separate OOM mitigation: `online-efficiency-ddim50-microbatch64-v1`.
- Isolated venv: `/project/home/p201573/conda-envs/fashiondpo`; immutable system
  packages inherited from the verified DiFashion runtime, no package installs
  or changes to either existing runtime.

## Published model and reconstruction

Both official FashionDPO `sample.py` and `inf4eval.py` default to 50 steps.
The paper explicitly uses DDIM for comparisons. This benchmark uses **50
actual DDIM steps**, deterministic DDIM eta=0, guidance category12/history4/
mutual5 and mutual-mix eta0.1. It does not apply DiFashion's 49-argument PNDM
workaround or DualFashion's 28 steps.

Published repository revision: `43381cca9cbe2013ffd9081e92b92c7b0a318df3`.
Use `checkpoint_ifashion/unet`, all 256 tensors from
`checkpoint_ifashion/attn/pytorch_lora_weights.bin` and the released root
encoder file. That encoder's SHA256
`91d1d7eec0dcde9c604707d1610fd2acbf9819bbed101cba5ed9c207dc4a45df`
exactly matches the original iFashion non-EMA encoder. Both files are verified
before every worker starts; no Polyvore checkpoint substitution is made.

The official FashionDPO repository omits `models/difashion.py`, although its
scripts import it. The adapter uses the inherited DiFashion architecture with
the official FashionDPO U-Net and active LoRA. LoRA remains **unmerged** in
128 rank-4 projections, scale1, with SDPA attention; its runtime and memory
are included. Smoke checks compare the batched DDIM rollout against the
inherited model's uninterrupted DDIM path, on both PFITB and four-slot GOR.
Record relative L2/cosine, and require <=0.01 / >=0.9999 before production.
This is an audited reconstruction of the missing sampling integration;
the complete original FashionDPO sampler was not publicly provided.
Scalar tensor category keys are normalized to integers in the history mapping
for both the online rollout and inherited reference path, so intended history
latents are used consistently. This does not change the frozen DiFashion source.
U-Net loading rejects missing/mismatched base parameters or unconsumed keys
other than the published legacy LoRA keys. All LoRA keys are subsequently loaded
into the active projection modules from the released attention file.

At 2026-11-13 18:01 Beijing all eight inherited-reference checks (PFITB and
GOR on each GPU) passed with **relative L2=0**, i.e. identical final latent
tensors. Four CPU unit checks passed, all four base-weight/LoRA/FP32 reward
audits passed, and 44 frozen quality-source hashes were unchanged.
All 24 smoke measurements passed validation. Full four-GPU production step
`.90` started at approximately 2026-11-13 18:01:43 Beijing, under the same
allocation; all smoke data remains separate from the 1152-record full suite.

Generator: FP16 autocast with FP32 parameter storage. Personal reward: direct
FP32 OpenCLIP from original checkpoint with an exact conv1 audit. TF32 off,
no CPU offload. One allocator for all runs: expandable_segments:True.

## Measurement protocol

Same 12 sampled tasks, sample seed20261112, 3 repeats. Base generation seed2026,
nested `base + task_index*10000 + slot`, same candidates across methods/repeats.
Four disjoint task shards, all 16 configurations per GPU: 288 measurements
per GPU, 1152 total. GOR jointly generates four slots with empty-image
context and zero item IDs. No GT images or GT IDs are used for GOR.

| Method | Initial seeds | First pruning | Second pruning | Final |
| --- | ---: | --- | --- | --- |
| BoN | m | none | none | step50 keep1 |
| PSP | 2m | step13 keep m | step24 keep m/2 | step50 keep1 |
| DSP | 1.5m | step13 keep m | step37 keep m/2 | step50 keep1 |

Main multipliers m=2/4/8/16. Extra BoN pools3/6/12/24 match DSP initial pools.
The 13/24/37 positions retain exactly 50m particle steps per item for every
main method. GOR counts four items; report full-outfit runtime, not runtime/4.

All reached scoring/pruning is online. Survivors retain actual next-step
DDIM latents and associated four-slot conditioning; no decoded-image replay.
Intermediate scores decode the inherited guided-epsilon x0, clamped [-1,1].
Final scores decode the post-DDIM latent. No images/latents are saved.

Timing is synchronized end-to-end and includes input load/encode, text prompts,
generation, reached decoding/FP32 reward/pruning. Exclude model load, separate
per-configuration warmup and serialization. Record mean/sample SD/max runtime,
allocated/reserved peaks, phase timings, actual physical/logical calls and
candidate particle budget. CSV/JSON summaries refresh every 60s and at exit.

Smoke: distinct task on each GPU, BoN/PSP/DSP at multiplier2, PFITB and GOR,
one measured repeat after warmup:24 records. Run budget, LoRA arithmetic,
scalar category-history lookup and DDIM survivor-continuation checks first.
All smoke records and inherited
rollout audits must pass before the full experiment.

If a full-batch configuration OOMs, retain its failures and only retry that
rank's own affected configurations with U-Net microbatch64 in a separate
directory. All live candidates remain resident; logical steps are unchanged.
Physical launch count and FP16 layout differences are recorded. Never mix
mitigation results with full-batch timings.

Export verified on Nov13 at22:05 Beijing. Baseline1152 records comprise1116
successes and36 skips following4 warmup OOMs (one per GPU), exclusively GOR
PSP multiplier16 /32 initial seeds. All36 microbatch64 retries succeeded;
no retry warmup OOM. Combined successful unique-key coverage1152, default50
DDIM and all particle budgets validated. Retry runtime mean133.5779295s,
peak allocated13.1720572GiB, reserved14.23046875GiB. Failed warmups recorded
38.9412374GiB allocated peak and39.013671875GiB reserved peak; attempted
allocation5.00GiB with~1.40GiB device memory free.

Raw archive `fashiondpo_efficiency_20261113_150502.zip` is preserved under
`/home/users/u105014/fashiondpo-stream-results/` and downloaded to local
`outputs/01a1b8a6-ab72-79c1-b0f7-30d01c9b5dfc/fashiondpo-efficiency-20261113/`.
SHA256 `141f17cc784a5fcacbdb67dc71b84ad69bd32fe22ce65ec4ebd0ff0513299c44`.
The local `fashiondpo_efficiency.xlsx` preserves1188 raw baseline/retry rows,
33 separate configuration summaries,4 OOM warmup events and protocol.
`export_fashiondpo_efficiency_bundle.py` validates the original and retry
key coverage before export. The user's next explicit instruction authorized
resuming DualFashion quality collection after this export.
