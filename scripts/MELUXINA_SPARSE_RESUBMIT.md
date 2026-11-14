# Resume after an allocation has ended

Current allocation policy updated on 2026-11-11 at the user's explicit request:
job 5433506 must remain allocated until its Slurm hard deadline, 2026-11-14
03:29:46 CET (10:29:46 Beijing). Do not cancel/requeue it or resume its original
batch shell PID 28153. Legacy supervisor PID 13955 was stopped while waiting
on production step 5433506.25, preventing its already-loaded release command
from running. Only these two shells are stopped; production workers continue.
The on-disk sparse supervisor now holds after exporting instead of releasing.
The separate `meluxina_stream_hold.py` CPU step watches the recorded worker PID
start times, exports when they exit, and holds even if export reports incomplete
results. It does not start any extra experiments. The afterany CPU export still
follows the allocation's actual end. Slurm remains responsible for final cleanup.

For the current mixed full/sparse evaluation database, use the sparse collector
when submitting a NEW allocation. Do not submit the original full collector.
Keep assets, data paths, frozen sources, world size 4, seed batches 16, metric
batches 16, and decode microbatches 4 unchanged so that protocol validation passes.
Each completed candidate is skipped. Only an interrupted, uncommitted batch is
regenerated. All existing scores and their per-candidate evaluation plans remain.

Before submitting, verify that the previous allocation and ALL generator
processes have exited; never let two collectors write the same rank database.
If the current allocation is held by a stopped batch shell, release it explicitly
only when authorized to end that allocation. Stopping GPU computation alone does
not release its resources or stop allocation charging.

After the project has adequate compute quota and storage access, submit from
`/home/users/u105014/DSP-Fashion`:

```bash
sbatch --export=ALL,STREAM_MODULE=fashion_psp.experiments.run_difashion_stream_sparse_metrics scripts/meluxina_stream.sbatch
# Substitute the NEW GPU job ID returned above; do not reuse 5433506 here.
sbatch --dependency=afterany:NEW_GPU_JOB_ID scripts/meluxina_stream_export.sbatch
```

The default output remains
`/home/users/u105014/difashion-stream-results/strict50_bon16_psp32`.
The new standard batch allocation releases resources when its workers exit.
The dependency on the new job is essential: the old CPU export 5433507 follows
only the old allocation and cannot serve as the new allocation's final export.
Its incomplete export, if any, is not a loss of the SQLite score records.

The SQLite checkpoints make resumption in December technically possible, but
the December allocation, quota enforcement, project access dates and retention
policy require confirmation from MeluXina Support. An allocation need not and
should not be retained idle until December. No December job has been submitted
by preparing these instructions.

Restart on 2026-11-11: the user requested resumption inside the existing
allocation. Supervisor step 5433506.23 reused the preserved snapshot, rechecked
the existing 192-candidate / 3,488-row smoke and native comparison, and launched
production step 5433506.25. Its supervisor log is
`strict50_bon16_psp32/sparse-resume-20261111.log` and the append-only production
logs remain `rank-N-sparse.log`.

Confirmed at Beijing time 2026-11-11 17:58: all four ranks advanced from 54,400
to 54,448 committed candidates, giving 217,792/317,808 total. The interrupted
task's full and sparse PSP batches were successfully regenerated/committed;
each rank then committed the next task's BoN batch. The old results were kept.
