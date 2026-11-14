# DiFashion GOR16 repair and automatic DualFashion continuation

User instruction Nov14: pause DualFashion quality inference, complete the
missing DiFashion OOM efficiency measurements, then automatically resume
DualFashion. Keep allocation5433506 held until hard deadline Nov14
10:29:46 Beijing. Never cancel/requeue the allocation or resume legacy
batch28153/supervisor13955. Existing holder step.30 and Excel watcher.62 stay.

DualFashion production step.93 received TERM at08:19:33 Beijing. All4
workers finished their current atomic batch and exited cleanly at08:19:52.
Preserved15860 candidates/171728 score rows each:63440 candidates and
686912 score rows total. Pause metadata:
`dualfashion-stream-results/strict28_bon16_psp32/pause_for_difashion_oom_20261114.json`.

Original DiFashion main864 observations contain792 successes and72 OOM
skips: GOR PSP multiplier16 (32 initial seeds) and DSP multiplier16
(24 initial seeds),36 measurements each. Extra BoN baseline252 successes
and36 BoN24GOR expandable successes already complete the other288 keys.
The original files and OOM evidence remain unchanged.

New runner reuses the immutable `benchmark_difashion_extra_bon_sharded`.
All4 GPUs get3 sampled tasks each, both PSP/DSP at multiplier16,3 repeats,
GOR only:18 records/GPU,72 total. Same task sample seed20261112,
generation seed2026,50 actual PNDM calls (scheduler argument49),FP16
generator/direct FP32 Personal,no TF32,online reward/pruning. PSP13/24/50,
DSP13/37/50. All logical candidate states stay live; split only U-Net
forwards, microbatch64 and expandable_segments:True. No CPU offload,
generated images or latent files. This changes FP16 forward batch layout;
do not claim identical complete trajectories or mix with full-batch timings.
Existing96-input cap64 forward audit passed cosine1.0,relativeL2.0002241.

Scripts: `meluxina_difashion_gor16_repair_worker.sh`,
`control_difashion_gor16_repair.py`, `launch_difashion_gor16_repair.py`.
Launched08:23:51 Beijing, login PID536416. Controller runs in an overlapping
2-CPU/no-GPU Slurm step and starts4 GPU tasks of16 CPUs each.
Control log:
`difashion-stream-results/online-efficiency-gor16-repair-control-v1/control.log`.
Output: `online-efficiency-gor16-microbatch64-v1`. If64 OOMs, the controller
tries only the still-missing methods at32 in a separate output directory.
CSV/JSON summaries refresh while running. Each row is validated for50
logical calls,800 particle steps/item,3200 four-item particle steps,
candidate counts,pruning nodes,finite runtime and allocated/reserved peaks.
Physical U-Net launches are200 atcap64,400 atcap32.

Only after72 successful unique keys and1152 total suite successes are
validated does the controller write `validation.json`, a numeric ZIP archive,
and start the unchanged DualFashion collector in the same SQLite directory.
Original quality source hashes and all asset size/mtime signatures are
rechecked. Resume logs:
`strict28_bon16_psp32/resume-after-oom-20261114-rank-N.log`;
metadata `resume_after_oom_20261114.json`. Steps/groups/seeds/batches remain
28/groups0,1,2/BoN42+PSP2026/batch4. If validation fails the controller
refuses to report a successful repair or resume under that false premise.
The allocation holder is independent and remains alive on either outcome.
