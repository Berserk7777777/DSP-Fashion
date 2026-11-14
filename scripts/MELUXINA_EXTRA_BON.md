# DiFashion supplementary online efficiency and OOM investigation

User switch2026-11-13: pause DualFashion, add BoN3/6/12/24seed efficiency on
PFITB/GOR, investigate OOM. Keep allocation5433506 onmel2174 held until hard
deadline2026-11-14 10:29:46 Beijing. Never resume stopped batch28153 or legacy
supervisor13955. Holder19054 remains responsible for retaining the allocation.

DualFashion step5433506.60 stopped gracefully at02:26CET Nov13. All4 ranks
preserved7092 candidates and76920 metric records each:28368 candidates,
307680 scores total. Partial CSV exported. Resume the same strict28 frozen
collector only when requested. Pause record:
`dualfashion-stream-results/strict28_bon16_psp32/pause_for_extra_bon_20261113.json`.

New baseline preserves the original12-task sample, sample_seed20261112,
3repeats,50actual PNDM calls, FP16 generator, FP32 Personal reward, noTF32,
same end-to-end timing definition. GOR jointly generates4items per seed.
Efficiency uses its original shared/nested seed_base2026; this is separate
from quality-pool BoNbase42 and PSPbase2026. No generated images/latents saved.
New288 observations target:4seed counts*2task types*12tasks*3repeats.

Immutable original runner and generator remain unchanged. New extension:
`fashion_psp/benchmarks/benchmark_difashion_extra_bon.py`.
Remote control step5433506.66, four-card smoke step.67.
Control log:
`/home/users/u105014/difashion-stream-results/online-efficiency-bon-extra-control/control.log`.
Baseline output`online-efficiency-bon-extra-v1`; smoke`online-efficiency-bon-extra-smoke-v1`.

Before full baseline, four separate OOM probes use the same first task474:
BoN24GOR expandable allocator; PSP16GOR expandable(32seeds); DSP16GOR
expandable(24seeds); BoN24PFITB/GOR U-Netmicrobatch64+expandable. Probe outputs
are under`online-efficiency-oom-probes-v1/<label>`. Probe size1task,1repeat;
warmups remain separate. The microbatch audit uses a fitting PFITB96-input
U-Net forward as reference, cosine>=.9999 and relativeL2<=.01; it does not claim
full50-step trajectories are identical across FP16 batch layouts.

Original GOR16DSP failed requesting3.75GiB with7.10GiB reserved/unallocated;
GOR16PSP failed requesting5GiB with5.19GiB reserved/unallocated. Both actual
activation volume and allocator fragmentation matter. Expandable segments
does not change tensor batch/policy; it is recorded as a separate config.
If needed microbatch64 splits only U-Net forward inputs after complete mutual
outfit conditioning; all candidate/PNDM states remain live, same seeds/budget.
Physical U-Net forward counts are reported separately from logical50steps.

GPU single-forward audit passed:cosine1.0,relativeL2=0.0002241046604,
maxabs=0.00390625 for96inputs split64/32. This audit excludes full-trajectory
equivalence. PSP16GOR expandable-only probe still OOM; it does not remove all
activation-capacity limits. Default BoN24GOR smoke also OOM requesting3.75GiB,
with7.32GiB cached/unallocated; baseline OOM evidence is preserved.
Completed one-task GOR probe results(task474; warmups excluded):
BoN24expandable194.8936s,allocated35.80598GiB,reserved39.125GiB;
BoN24microbatch64+expandable189.9719s,allocated14.72085GiB,reserved16.15430GiB;
DSP16(initial24seeds)expandable138.8457s,allocated35.80598GiB,reserved39.125GiB.
These are single observations, not full-sample averages. Default BoN24GOR and
expandable-only PSP16(initial32seeds)GOR remain OOM. Physical forward counts:
BoN24GOR expandable50;microbatch64 version300,with50logical denoising steps.
Full task-sharded GPU step5433506.70 started~02:56CET Nov13 after all probes.

Full baseline uses default allocator, so original BoN comparisons remain direct.
Task-sharded adapter`benchmark_difashion_extra_bon_sharded.py` distributes the
12sampled tasks by sample-position modulo4. Each GPU runs3tasks, all4seed
counts and3repeats (72baseline records per rank). The pure CPU partition test
verifies all48task/seed-count pairs occur exactly once. This balances GPU work.
If BoN24GOR fails, each affected shard selects only a successful validated
probe's mitigation and measures its9GOR samples in a separate shared output:
`online-efficiency-bon24-gor-expandable-v1` or
`online-efficiency-bon24-gor-microbatch64-v1`. OOM observations remain intact;
mitigated timings never replace default-allocator baseline values.

After new rank2baseline and any validated mitigation end, that GPU resumes the original immutable-key
runner for its10 outstanding multiplier8 records. Other original ranks remain
complete. Old result root`online-efficiency-strict50-v1` is not deleted.

The summary helper retains its default4ranks. Single-rank OOM probe summaries
explicitly use`--expected-ranks1` so completion is labelled correctly.
