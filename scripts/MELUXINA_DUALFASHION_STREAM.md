# DualFashion strict28 full candidate experiment

User switch on 2026-11-12: pause DiFashion efficiency, collect DualFashion
overnight, resume efficiency only when the user notifies us tomorrow. Do not
automatically switch, resume stopped holder/supervisor shells, or release GPUs.
Use allocation5433506 on mel2174 until Slurm deadline (Beijing Nov14 10:29:46).

Separate outputs: `/home/users/u105014/dualfashion-stream-results/`.
The old DiFashion collector and results are immutable.

Protocol: same complete PFITB test split and groups0/1/2 as the previous quality
experiment. BoN16 seeds base42, PSP32 seeds base2026. Exact mapping:
base + group*1000000 + original_task_index*10000 + zero_based_candidate_slot.
Native DualFashion0057501, BF16 generator, deterministic VAE context mode,
512px,28 actual Transformer calls, guidance text8/context7/preference8.

| Pool | Seed slots, one-based | Intermediate Compatibility/Personal | Terminal five metrics |
|---|---|---|---|
| BoN |1–16|none|28|
| PSP shared pool |1–16|every step1–27|28|
| PSP shared pool |17–24|7,14,21|28|
| PSP shared pool |25–32|7,14|28|

Intermediate images use pre-update native flow x0 = latent - sigma*velocity.
Terminal uses actual scheduler output (last sigma zero). Floor uint8 quantizer
matches native DualFashion reward. Metrics are native FP32 ViT-H/14 CS/CIS,
LPIPS-VGG, raw-feature FashionEvaluator sigmoid, category-history Personal;
TF32 disabled. Reuse frozen scorer with in-memory pixels; save no images or
latent files. One atomic SQLite transaction commits each seed batch including
completion ledger. Interrupted uncommitted batches regenerate deterministically.

PSP replay pruning at7/14 (25%/50%), DSP at7/21 (25%/75%), winner28.
Full collection does not physically prune requested candidates, since all seed
terminal diagnostics and the first16 complete trajectories are required. The
common PSP pool supports both policies; DSP is not a third independent pool.
Each complete task/group yields48 candidate rows and520 score records.

Each GPU owns tasks with task_index%4 == rank. All four GPUs run independent
workers; default seed tensor batch4, metric batch8, VAE microbatch2. Source and
asset signatures are frozen per run and checked on resumption and export.
Four-task smoke covers sparse tier boundaries0/15/16/23/24/31 and native scorer
equivalence. A real FP32 scheduler/guidance test checks batch/serial indexing.
The GPU audit checks identical seed latents, first-step velocity cosine >=.999,
and bitwise repeatability of a complete fixed batch. BF16 serial/batch terminal
drift is recorded as a diagnostic, not claimed to be identical. The production
batch layout is fixed at4 seeds and frozen in the resume contract.

Checkpoint upload prerequisite: copy the complete local
`DualFashion-main/checkpoint/0057501` directory to
`/project/home/p201573/u105014/dualfashion-assets/checkpoint/0057501`.
SHA256 verification uses `transfer_manifest.json` from the local source.15files,
14,551,763,715bytes; the manifest is authoritative.
The waiting CPU controller was prepared but never started. User subsequently
uploaded `checkpoint.zip` (11,467,738,183bytes) and explicitly requested another
pause of efficiency, extraction and DualFashion launch. All15 checkpoint files
passed ZIP CRC and local SHA256 validation. Archive is preserved. Extraction
report is `dualfashion-assets/checkpoint_extraction_verification.json`.
Initial smoke-v1 step5433506.53 failed the overly strict BF16 serial/batch
equality check. Its partial metrics and source snapshot remain preserved.
Replacement CPU controller5433506.57 runs `meluxina_dualfashion_validated_start.sh`;
all3 CPU tests and checkpoint SHA256 checks passed. Four-GPU smoke-v2 is step.58.
Control log: `/home/users/u105014/dualfashion-stream-results/validated-start-control.log`.
Full production is gated on successful four-task smoke and strict coverage export.
Smoke-v2 passed:32 candidates,288 score records, no generated image/latent files.
Fixed-batch terminal latents reproduced bitwise; first-step serial/batch cosine
0.9998585582. BF16 serial/batch terminal relative L2 drift was0.1863318533.
Production step5433506.60 started at~18:43CET Nov12. All4 ranks began committing
BoN candidates, protocol groups[0,1,2], seed batches4. Full target317808 candidate
rows and3442920 score records. Initialization time is excluded from throughput.

Excel export uses the same Artifact Tool layout builder and bounded-memory
OpenXML writer as DiFashion, generalized from113 columns to69 for28 steps.
One candidate per row, same identity/terminal columns, sparse unmeasured cells
remain blank. `watch_dualfashion_excel_export.py` reads transactional SQLite
backups, exports after completion, and creates a clearly named partial workbook
20minutes before the allocation deadline if collection remains incomplete.
It never interrupts workers or releases resources. Native metrics stay in SQLite.
Remote end-to-end32row snapshot/Excel export passed. Export watcher login PID
1584604, log`dualfashion-stream-results/excel-watch.log`, launch metadata
`excel-watch-launch.json`; attached CPU step uses2 CPUs and no GPUs.
Full workbook path:
`strict28_bon16_psp32/dualfashion_strict28_candidate_metrics.xlsx`.
If incomplete near expiry it writes `dualfashion_strict28_candidate_metrics_partial.xlsx`.
The associated CSV/status/verification are under`strict28_bon16_psp32/excel-export`.

Efficiency results remain in
`/home/users/u105014/difashion-stream-results/online-efficiency-strict50-v1`.
Pause request at15:26CET saved362 successful records(142/111/72/37 per rank).
The efficiency GPU step5433506.43 was terminated, its parent controller exited;
batch shell28153 and supervisor13955 remain stopped, hold watcher19054 lives.
The original efficiency runner already supports resumption by immutable JSONL
task/method/multiplier/repeat identity. Its source signatures and362 unique
records were verified before restarting production directly (no repeated smoke).
Resume controller: `scripts/meluxina_online_efficiency_resume.sh`, control log:
`online-efficiency-strict50-v1/resume-control.log`. Completed rows are skipped;
fresh warmups on resumed processes remain outside the measured dataset.

Second pause at18:20CET Nov12 (=01:20Beijing Nov13) stopped efficiency step.48.
Preserved854 records:782 successful,72 skipped after GOR multiplier16 OOM,
10 outstanding multiplier8 records. Ranks216/216/206/216; no duplicates or
deletions. Partial `summary.csv`, `per_task.csv`, `summary.json` exported;
summary explicitly reports `all_ranks_finished=false`. Restore the remaining
10 later using the same unchanged runner/contract.

Nov13 user explicitly requested FashionDPO efficiency export followed by
DualFashion full quality inference. FashionDPO export has1152 successful
unique-key measurements including separately labeled OOM mitigation rows.
`resume_dualfashion_quality_20261113.py` verifies the finished export,
all11 frozen quality-source hashes, all asset sizes/mtimes, SQLite quick_check,
and unchanged protocol before starting existing allocation5433506 step.93.
Launched22:08:53 Beijing from login process951006; no new allocation.
Preserved7092 candidates/76920 scores per rank (28368/307680 total).
Same28steps, groups0/1/2, BoNbase42/16seeds and PSPbase2026/32seeds,
seed tensor batch4 and original sparse tiers. Logs append to separate
`strict28_bon16_psp32/resume-20261113-rank-N.log`; launch metadata is
`resume_quality_20261113.json`. Existing Excel watcher step.62 and holder
step.30 remain active. Legacy batch28153/supervisor13955 remain stopped.
At22:17 all4 workers had committed new batches without traceback:7120
candidates/76976 score records per rank (28480/307904 total), increasing
from the preserved7092 each. Logged peak GPU allocation18.05GiB. Resume
step.93, Excel watcher.62 and holder.30 all remained active.
