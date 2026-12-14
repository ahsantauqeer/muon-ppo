# Deviations from PROJECT_SPEC.md

Every place where the implementation differs from, or makes a choice the spec leaves open, with the reason.

## Environment and tooling

1. **No local GPU; phase-0 GPU timing comes from Kaggle.** The development machine (Windows 11, 4 CPU cores)
   has no CUDA GPU. Code, tests and the phase-0 smoke run were done on CPU. The spec asks for the wall-clock time
   of a 10M-step run with 10 seeds vmapped on a GPU. That must be measured with `jobs/phase0/timing.json` and
   `jobs/phase0/timing_w64.json` on Kaggle and `jobs/phase0/timing_w1024.json` on RunPod (item 20).
   `scripts/make_jobs.py` reads those results to size the jobs.
2. **Windows install without orbax.** On Windows without long-path support, `flax`'s dependency
   `orbax-checkpoint` cannot be installed (path > 260 characters). Locally, `flax` and `gymnax` are installed with
   `--no-deps` plus their other dependencies. Orbax is never imported. This does not affect Linux/Kaggle.
3. **gymnax 1.1 API.** gymnax ≥ 1.0 returns `terminated` and `truncated` separately; PureJaxRL was written for
   the old single `done`. We recombine `done = terminated OR truncated`. This keeps PureJaxRL's behaviour,
   in which hitting the 1000-step time limit is treated as termination (no bootstrapping).
4. **Unit-test speed.** To keep the suite under 2 minutes on a 4-core CPU, tests run with `pytest-xdist`
   (`-n auto`) and a persistent XLA compile cache (`.jax_cache/`). The CartPole sanity config
   (`configs/ppo_cartpole.json`) uses 32 envs and 65,536 steps (PureJaxRL: 4 envs, 5e5 steps). Cold run: 1 min 39 s.
   Warm run: 52 s.

## Optimizers

5. **Muon from Optax building blocks, not `optax.contrib.muon`.** Optax 0.2.9 has Muon, so no fallback was
   written. We chain `scale_by_muon` (momentum 0.95, Nesterov, 5 Newton–Schulz steps, coefficients
   (3.4445, −4.7750, 2.0315)), then `scale_by_shape`, then the learning rate, inside our own `optax.partition`.
   We avoid `optax.contrib.muon` because it labels **every** 2D parameter as Muon (heads included) and its
   Adam branch is NAdam (`nesterov=True`). A pure-JAX reference Muon is kept in `optimizers.py`, used only by
   tests to check Optax's implementation.
   `scale_by_shape` is imported from `optax.contrib._muon`, because 0.2.9 does not re-export it.
6. **Shape scaling = Optax default** (`sqrt(max(1, fan_out / fan_in))`), the one `optax.contrib.muon` uses
   when `consistent_rms=None`. For our matrices this is 1 except when the input layer is wider than the
   observation: W=1024 input layers get ×1.6 (Breakout/Asterix, 400 inputs) or ×1.31 (SpaceInvaders,
   600 inputs). This should be stated in the paper.
7. **AdamW weight decay (1e-4) applies to all parameters**, biases and heads included. This follows the spec table
   ("everything else: AdamW") and Optax's default (no mask).
8. **Adam epsilon = 1e-5** (PureJaxRL value) for every Adam/AdamW branch, including in Muon conditions.

## Logging and diagnostics

9. **Per-update metrics are saved for every update** (1,220 per 10M-step run), not thinned to about 100 points.
   This is a superset: plots can bin them. Return curves come from the sum and count of episodes finished in each
   update.
10. **Gradient SNR, dormant fraction and srank are measured every K = ⌊updates/100⌋ updates** (about 100 points
    per run). The spec asks for about 100 SNR points and about 10 checkpoints for dormant/srank, so this is a
    superset. The cost is small: these updates do one extra forward/backward over the batch plus two small SVDs.
11. **How SNR is measured.** At the parameters *before* that update's SGD steps, the rollout batch is shuffled
    into the same 8 minibatches PPO uses. The raw (unclipped) gradient of the full PPO loss is computed on each
    minibatch. Actor and critic hidden kernels are concatenated per tower. SNR = ‖mean‖² / mean‖g − mean‖²,
    as specified. The signal and noise terms are also saved, so a bias-corrected SNR (signal − noise/(M−1))
    can be reported too. With M = 8 the plain estimate is biased upward when the SNR is low.
12. **Fixed batch for dormant/srank.** 1,024 observations (64 envs × 16 steps of a uniform-random policy),
    drawn once per seed at the start of training. Dormant neurons are measured on post-ReLU outputs of the last
    hidden layer (τ = 0.1). srank uses the singular values of that 1,024 × W feature matrix (δ = 0.01).
13. **Training length and score window.** As in PureJaxRL, `NUM_UPDATES = floor(1e7 / (64·128)) = 1220`
    updates = 9,994,240 env steps. The score uses the episodes finished in the last ⌈0.05 · 1220⌉ = 61 updates
    (5.0% of steps).

## Experiment procedure

14. **Phase 1 and the phase-3 re-tune run in two stages.** Muon conditions need `lr_adam` fixed at the tuned
    `adam` value, so `adam`/`adamw` are swept and selected first (`phase1a`, `phase3_tune_a`). The Muon
    conditions follow (`phase1b`, `phase3_tune_b`). For selection, the normalization uses the best mean score
    among the tuning runs available at selection time; the normalizers are saved in `configs/chosen_lrs.json`.
15. **Phase-3 re-tune grid** = the W=256 best value and its two neighbours on the phase-1 grid it came from
    (Muon, e.g. best 1e-2 → {3e-3, 1e-2, 3e-2}; Adam, e.g. best 5e-3 → {3e-3, 5e-3, 1e-2}). If the best value is at
    an edge of the grid, the grid is extended by the ratio of its last step, rounded to one significant figure
    (Adam 1e-2 → {5e-3, 1e-2, 2e-2}; Muon 1e-1 → {3e-2, 1e-1, 3e-1}). At W=64/1024, Muon conditions use the `adam`
    learning rate re-tuned at that width as `lr_adam`.
16. **Seeds 1000–1009 are used for the smoke and timing runs**, so neither tuning seeds (0–2) nor
    evaluation seeds (100–109) are touched. `muonppo.run` refuses seeds 100–109 unless the job's phase is
    `phase2` or `phase3_main`.
17. **Learning rates are vmapped together with seeds.** `lr_adam` and `lr_muon` are traced arguments, so one
    compiled function runs, e.g., 4 learning rates × 3 seeds in a single batch. Each (configuration, seed batch)
    still gets its own result file.

18. **Adam/AdamW learning-rate grid extended with 5e-3 and 1e-2** (decided 2026-12-13).
    Spec grid: `{1e-4, 3e-4, 1e-3, 3e-3}`. Used grid: **`{1e-4, 3e-4, 1e-3, 3e-3, 5e-3, 1e-2}`**, for both
    `adam` and `adamw`. Reasons:
    - The spec says the sweep starts "from the PureJaxRL MinAtar default". That default
      (`examples/brax_minatar.ipynb`) is 5e-3, and it lay outside the spec grid. Leaving it out would risk a
      weaker Adam baseline than the standard configuration, which is an unfair comparison against Muon.
    - 1e-2 is added so that, if 5e-3 is best, the best value is not at the edge of the grid.

    The Muon grid is unchanged. Effect on compute: phase-1 `adam`/`adamw` runs go from 72 to 108 (+36). With the
    spec's other counts, the study goes from about 585 to about 621 runs. Because the grid is no longer an even log
    grid, the phase-3 Adam re-tune uses neighbours on this grid (item 15).
19. **Default vmapped batch size raised from 16 to 18 runs** (`run.py`, `make_jobs.py`). One Adam (condition, game)
    group in phase 1 is now 6 learning rates × 3 seeds = 18 runs. At 16 it would be split into two compiled calls.
    This changes only how runs are grouped on the GPU, not what is run.
20. **Hardware split: Kaggle T4 for W=64 and W=256, RunPod RTX 4090 for W=1024** (decided 2026-12-13).
    The compute budget is free Kaggle GPU time plus $7 of RunPod credit. On a T4, Muon at W=1024 (Newton–Schulz
    on 1024×1024 matrices) would take over 20 GPU-hours. So:
    - **Kaggle T4:** phase 0 timing, phase 1, phase 2, and the W=64 part of phase 3 (re-tune and main runs).
    - **RunPod RTX 4090:** the W=1024 part of phase 3 (re-tune and main runs; 114 runs).

    Consequences:
    - Every width runs entirely on one GPU type, so all condition comparisons *within* a width are on identical
      hardware.
    - The width sweep (IQM vs W) compares W=1024 (4090) with W=64/256 (T4) across hardware. Neither GPU uses
      TF32 by default for fp32 matmuls (TF32 is an Ampere/Hopper datacenter-GPU default in XLA), so both run full
      fp32. Results are therefore not bitwise comparable across GPUs, but no precision mode differs.
    - Every result file records the GPU (`timing.device_kind`). The paper must state this split.

    Tooling: `scripts/make_jobs.py --widths 64|1024` restricts the phase-3 stages to one width and writes the jobs
    to `jobs/<stage>_w<W>/`. The configurations run are unchanged.
21. **Kaggle runs use Python 3.13, not 3.11.** Kaggle's GPU image ships Python 3.13.16. All pinned packages
    (JAX 0.10.2, Optax 0.2.9, Flax 0.12.8, gymnax 1.1.0, …) are the same versions as locally. Each result file
    records its Python and package versions. The image also has a `jax-cuda13-plugin` (0.11.1) that does not match
    jaxlib 0.10.2. JAX ignores it and uses `jax-cuda12-plugin` 0.10.2, which prints a harmless
    "PJRT_Api already exists" traceback at start-up. Every run reports `device: Tesla T4 (gpu)`.
22. **Phase-1 normalizers come from all phase-1 results, and selection was re-run once phase 1b finished.**
    The spec normalizes as (score − random)/(best tuning mean − random). Phase 1a (adam/adamw) was first selected
    before the Muon sweeps existed, so "best tuning mean" then covered only Adam/AdamW runs. After phase 1b,
    `select_lrs.py` was re-run for all five conditions, so every condition now uses one normalizer per game: the
    best mean across all phase-1 configurations (Asterix 30.6, Breakout 83.3, SpaceInvaders 185.4). This changes
    only the scale of each game. Re-running did not change any chosen LR. `configs/chosen_lrs.json` holds the
    final values.
23. **Phase 1b ran on Kaggle T4.** The first submission (T4 ×2) waited in Kaggle's queue for over 2 hours. It
    was cancelled and resubmitted with `--accelerator NvidiaL4X1`. Kaggle accepted the request but ran the
    session on Tesla T4 (see `results/kaggle_logs/run2/`, which records the device). This is the same hardware
    as phase 1a, so it changes nothing.
24. **Analysis environment: pandas 2.3.3 and arch 7.2.0, not pandas 3.1.2.** rliable 1.2.0 needs `arch<8`. arch
    7.2.0 does not import with pandas 3 (`deprecate_kwarg` signature change). arch 8 and 9 dropped the
    `random_state` argument that rliable passes. `requirements.txt` now pins `pandas==2.3.3` and `arch==7.2.0`.
    pandas and arch are used only for analysis (rliable's bootstrap), not for training, so no training result
    is affected.
25. **The W=64 part of phase 3 runs as one Kaggle session, with tuning and selection done on the machine.**
    The notebook has a `PIPELINE` mode that runs, in order:
    `make_jobs.py --stage phase3_tune_a --widths 64` → those jobs → `select_lrs.py --phase phase3_tune --width 64
    --conditions adam` → `phase3_tune_b` → select muon, muon_critic → `phase3_main`.
    These are the same scripts and the same selection rule as when they are run locally. This only avoids three
    separate Kaggle queue waits. The session writes `chosen_lrs.json` and the generated `jobs/` to its output;
    both are copied back into the repo.
26. **W=1024 runs on a secure-cloud RTX 4090 with a newer container image.** Item 20 planned a community-cloud
    RTX 4090 ($0.34/h). On 2026-12-14, about 20 community 4090 pods (Taiwan, Czechia, Canada, France) were
    unusable:
    - most had a host-side fault where `/dev/nvidia-uvm` fails with an I/O error, so `cuInit` fails;
    - others never opened SSH;
    - one had almost no network.
    No community RTX A6000 was available. With the user's approval, W=1024 runs on a **secure-cloud RTX 4090
    ($0.89/h)**.
    - Image: `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04`. JAX uses its own pip CUDA
      wheels, so the image only supplies the driver and Python 3.11.
    - Package versions are the same as everywhere else (`requirements.txt`, `jax[cuda12]==0.10.2`).
    - The GPU is the planned model, so item 20's hardware note is unchanged. Result files record `device_kind`.
    - Failed test pods cost about $0.77 in total.
    - Measured W=1024 Muon speed on the 4090: 14.1 s per run per million steps (10 seeds vmapped). Projected
      phase-3 W=1024 cost: $4.12 for 114 runs. The run script stops before phase 3 if the projection exceeds
      $5.00.
    Outcome: pipeline finished 14:28 UTC 2026-12-14 (tune_a 12:33 → main done 14:28, ~2 h wall clock vs 4.6 h projected); pod terminated by the watcher. Balance $6.42 → $4.55, i.e. $1.87 for this pod (≈ $2.64 total RunPod spend on W=1024 including failed pods). Chosen W=1024 LRs: adam lr_adam=1e-3 (lowest value in its tune_a window — edge of grid), muon lr_muon=3e-3, muon_critic lr_muon=1e-2 (both interior). Logs: results/runpod_logs/w1024_run.log.
27. **Analysis choices in `analysis/analyze.py` where the spec leaves room.**
    - **Normalizer "best mean score of any condition":** taken per game over every evaluated cell (seeds
      100–109) at every width, so one normalizer per game serves both the W=256 comparison and the width
      sweep, and widths are on the same scale. The tuning phases keep their own tuning-only normalizers
      (`configs/chosen_lrs.json`), so normalized values in the summary differ slightly from those used for
      selection.
    - **Width-sweep W=256 point:** the phase-2 runs (same seeds, same learning rates), restricted to Breakout and
      SpaceInvaders.
    - **Gradient SNR:** besides the raw ‖mean‖²/mean‖g − mean‖² the spec asks for, the summary reports a
      bias-corrected value (raw − 1/(M−1), M = 8 minibatches), because pure minibatch noise gives a raw value of
      about 1/7. Actor SNR sits close to that level (see item 11).
    - **Added outputs not named in the spec:** a sample-efficiency aggregate (IQM of normalized mean return over
      all of training), per-width learning curves, a gradient-clipping-rate table, and a GPU-hours table.
    - **Learning curves:** per-update episodic returns are pooled into 100 bins (total return / episodes finished
      in the bin); CIs are percentile bootstraps over seeds.
    - **Runtime:** about 10 minutes on a laptop CPU at the default 20000 bootstrap repetitions (`--reps` lowers
      it).
28. **Extra Adam re-tuning at W=1024, toward lower learning rates.** The phase-3 rule re-tunes 3 values around the
    W=256 choice; for Adam at W=1024 that gave {1e-3, 3e-3, 5e-3}, and 1e-3 (the low end) won by a wide margin.
    Because the baseline could be under-tuned there, the grid was extended to {1e-4, 3e-4, 5e-4} (seeds 0–2,
    Breakout and SpaceInvaders, 10M steps; `jobs/phase3_tune_a2_w1024/`), and `select_lrs.py` re-picked from all
    six values with the usual rule. The selected value comes from tuning seeds only.
    - **Disclosure:** this extension was decided *after* seeing the W=1024 evaluation results (Muon ahead of Adam),
      so it is a post-hoc check of the baseline, run only for Adam. Muon conditions whose picks sit at a grid edge
      (muon and muon_critic at W=64) were not extended.
    - If the Adam choice changes, the Adam W=1024 evaluation runs (seeds 100–109) are re-run at the new value and
      the earlier ones move to `results/superseded/` (kept, not deleted). The muon and muon_critic W=1024 runs keep
      `lr_adam` = 1e-3 for their Adam-trained parameters (heads, biases, and the non-Muon tower); the spec ties that
      value to the tuned Adam rate, and re-running both Muon conditions was outside the budget for this check.
    - Ran on a secure-cloud RTX 4090 ($0.89/h), spending cap $2.00.
    - **Outcome:** the selection over all six values again chose lr_adam = 1e-3 (mean normalized 0.950 vs 0.930 at
      3e-4 and 0.896 at 5e-4; 1e-4 scored 0.464), so 1e-3 is now an interior point of the grid and the existing
      Adam W=1024 evaluation runs stand unchanged. No seed-100–109 runs were made. Cost: $0.40 (balance
      $4.53 → $4.13), plus a few minutes of two pods rejected by the network check. Log:
      `results/runpod_logs/w1024_adam_retune_run.log`.
