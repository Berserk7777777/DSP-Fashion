# DSP-Fashion

**Inference-Time Scaling for Preference Alignment in Generative Fashion Recommendation**

DSP (**Delayed Seed Pruning**) searches random seeds while delaying candidate
elimination until later denoising stages. The current DualFashion DSP-6 uses
`6 -> 4 -> 2 -> 1` candidates at steps `7, 21, 28`, with 112 particle-denoising
steps. This configuration has fixed pruning nodes; it is not adaptive pruning.

## Motivation

For a fixed user and outfit task, different random seeds can produce
substantially different recommendations. A larger candidate pool increases the
chance of finding an item that matches the user's preferences, but fully
generating every candidate is expensive. Intermediate predictions can also be
misleading because details such as texture, color, and silhouette may only
become clear late in generation. The examples below show how DSP improves the
selected recommendation for both DiFashion fill-in-the-blank (FITB) and
DualFashion generative outfit recommendation (GOR).

![Motivating examples for inference-time scaling in fashion recommendation](asset/motivation.png)

## Method

DSP reallocates a fixed inference budget across a larger initial seed pool. It
starts `1.5n` trajectories, keeps the top `n` candidates at the first pruning
point, keeps `n/2` at a later pruning point, and selects the final candidate by
terminal reward. Delaying the second pruning decision gives the generated
items more time to reveal preference-relevant visual details while preserving
the trajectory of every surviving seed. In the standard schedule, the cuts are
made at `T/4` and `3T/4`, which corresponds to the `6 -> 4 -> 2 -> 1`
configuration used by the DualFashion DSP-6 setup above.

![Delayed Seed Pruning method and computation allocation](asset/method.png)

## Projects

```text
DSP-Fashion/
├── DiFashion-main/      # Backbone and local inference modifications
├── DualFashion-main/    # Backbone and local inference modifications
├── FashionDPO-main/     # FashionDPO reference implementation
├── fashion_psp/         # Shared experiments, reward evaluation, and replay
├── environments/        # Core versions from the working environments
├── scripts/             # Packaging and GitHub upload helpers
└── SERVER_DEPLOYMENT.md
```

The Python package remains `fashion_psp` to preserve existing imports. The
original `PSP-main` reference checkout is not included; current FITB offline
collection and metric evaluation do not require it. Keep the backbones in
separate Python environments.

## Deployment and offline evaluation

See [SERVER_DEPLOYMENT.md](SERVER_DEPLOYMENT.md) for setup and external assets.
Dataset arrays/images, model weights, generated caches, and environments are
transferred separately rather than included in Git.

- DiFashion strict50: BoN saves only step 50; PSP saves steps 1--50. This
  protocol uses PNDM argument 49 to execute exactly 50 UNet calls. The old
  argument-50 protocol executes 51 calls and is a different experiment.
- DualFashion: BoN saves only step 28; PSP saves steps 1--28.
- Both collections support 16 candidates, groups 0/1/2, original task ordering,
  and concurrent task workers. The seed mapping is
  `base_seed + group_id*1000000 + original_task_index*10000 + slot`, with
  base 42 for BoN and 2026 for PSP.
- Offline metrics: BoN terminal images get CS/CIS/LPIPS/Compatibility/Personal;
  PSP gets Compatibility/Personal at every step and CS/CIS/LPIPS at the final
  step. SQLite, CSV, and Excel exports support partial pools and resume.

Commands and tables:
[OFFLINE_FITB_POOL_METRICS.md](fashion_psp/evaluation/OFFLINE_FITB_POOL_METRICS.md).
Historical contracts: [fashion_psp/README.md](fashion_psp/README.md).

## Streaming metrics and online efficiency

The MeluXina workflows evaluate generated tensors in memory and save numerical
metrics rather than images or latents. DiFashion uses exactly 50 actual PNDM
calls; DualFashion uses 28 Transformer calls. Quality collection supports
groups 0/1/2, BoN16 with base seed42, and a shared PSP32 pool with base seed2026,
including sparse step evaluation for candidates17--32. SQLite completion ledgers
support resume, and exporters preserve the candidate-level Excel layout.

- [DiFashion streaming metrics](scripts/MELUXINA_STREAM_METRICS.md) and
  [sparse resume](scripts/MELUXINA_SPARSE_RESUBMIT.md).
- [DualFashion strict28 streaming metrics](scripts/MELUXINA_DUALFASHION_STREAM.md).
- Online BoN/PSP/DSP efficiency at multipliers2/4/8/16:
  [DiFashion](scripts/MELUXINA_ONLINE_EFFICIENCY.md),
  [DualFashion](scripts/MELUXINA_DUALFASHION_EFFICIENCY.md), and
  [FashionDPO default50 DDIM](scripts/MELUXINA_FASHIONDPO_EFFICIENCY.md).
- Supplementary BoN3/6/12/24 measurements:
  [protocol](scripts/MELUXINA_EXTRA_BON.md);
  [DiFashion OOM repair](scripts/MELUXINA_DIFASHION_OOM_REPAIR.md).
- Generation FLOPs profiling: scripts/profile_generation_flops.py.

Efficiency measurements perform live batched inference and pruning, recording
runtime and peak allocated/reserved GPU memory. Original OOM records and
microbatch mitigation measurements remain separately identified. The FashionDPO
adapter reconstructs the missing released sampling integration using its
published U-Net and active LoRA; see its protocol for checks and limitations.

MeluXina scripts and runbooks preserve the experiment's site paths and historical
Slurm allocation IDs. Configure current paths and a valid allocation before
launching a new run. Downloaded assets, environments, databases, measurement
logs, and generated workbooks are provisioned separately; the small Excel layout
template in scripts/ is required by the exporter.

## Evaluation boundaries

Pruning uses only the current task's surviving candidates and reached reward
observations. GT and CS/CIS/LPIPS never enter pruning. Final-score oracles and
regret are posthoc diagnostics, not policy results. The previously examined
200 tasks belong to the test set; exploratory analysis on them is not
independent validation and must not be used to fit pruning thresholds.

## Upstream attribution

The backbone directories retain their upstream readmes and paper citations.
Refer to them for terms and attribution. This repository does not assign a
new blanket license to third-party implementations.
