# Project spec: Does the Muon optimizer help PPO?

The study design, written before any experiment was run. Build and run it phase by phase, and review the results
after each phase before starting the next.

---

## 1. Goal

A small, careful empirical study for a first research paper (target: arXiv and TMLR, or an RL workshop).

**Main question:** Does Muon, an optimizer that orthogonalizes the update of each weight matrix, improve PPO
compared with a tuned Adam baseline? If it does, where in the network does it help: the actor, the critic, or both?

**Research questions**
- RQ1, performance: with equal tuning, does Muon change final return and sample efficiency in PPO on MinAtar?
- RQ2, where it helps: is the effect different when Muon trains only the critic or only the actor?
- RQ3, network size: does the effect grow with network width?

**Hypothesis to test (it may be wrong, and that is fine):** Muon helps the critic, which is trained by regression
and gets low-noise gradients, and helps less or hurts the actor, which gets noisy policy gradients. This fits a 2026
report that Muon fails on low signal-to-noise gradients in LLM RL (arXiv 2605.19282). We measure gradient noise
directly (section 7) so the paper can check this explanation and not just guess at it.

**Related work to cite and read first:**
- When Does Muon Help Agentic RL? (arXiv 2607.16169): LLM agents, mixed results.
- Rethinking Muon Beyond Pretraining (arXiv 2605.19282): Muon fails in RLVR, low-SNR explanation.
- Long-Horizon RL Needs Muon (arXiv 2610.20256): LLM software-engineering RL.
- SingularClip (arXiv 2608.18319): Muon and plasticity in continual supervised learning.
- ZAYA1-8B report (arXiv 2605.05365): uses Muon for the RL actor, with no controlled comparison.
- PureJaxRL (Lu et al. 2022), gymnax, MinAtar (Young & Tian 2019), rliable (Agarwal et al. 2021).
- Muon (Keller Jordan 2024 blog; Liu et al. 2025, "Muon is scalable for LLM training").

As of 2026-12-13, none of these test Muon in classic deep RL (PPO on game environments). That gap is this paper.

## 2. Scope

**In scope:** PPO only; 3 MinAtar games; 5 optimizer conditions; a learning-rate sweep for every condition;
10 seeds per final run; a width sweep on 2 games; gradient-noise measurements.

**Out of scope (future work, do not build):** DQN, Craftax, Brax, plasticity or continual-learning tests,
other optimizers (Lion, Shampoo, SOAP).

## 3. Tech stack

- Python 3.11, JAX (GPU build), Flax (linen), Optax, distrax, gymnax.
- Base the code on PureJaxRL's single-file PPO (`github.com/luchris429/purejaxrl`, file `purejaxrl/ppo.py`).
  Copy it into this repo, keep the license and attribution header, and change it as described below.
  For MinAtar defaults, read the repo's `examples/brax_minatar.ipynb`.
- Muon: use `optax.contrib.muon` / `optax.contrib.scale_by_muon`. Check the installed Optax version's signature
  first, because the API has changed between versions. If it is missing or does not allow per-parameter masks,
  implement Muon yourself (momentum, then Newton-Schulz orthogonalization with 5 iterations and the standard
  coefficients (3.4445, -4.7750, 2.0315), then shape scaling) and test it.
- Statistics: `rliable`. Plots: matplotlib.
- Pin exact versions in `requirements.txt` and write them to every results file.

## 4. Environments

gymnax: `Breakout-MinAtar`, `SpaceInvaders-MinAtar`, `Asterix-MinAtar` (the main 3).
The width sweep uses `Breakout-MinAtar` and `SpaceInvaders-MinAtar`.
Observations are flattened as in PureJaxRL (`FlattenObservationWrapper`).

Training length: 10M environment steps per run, the usual MinAtar budget for PPO in PureJaxRL. If a pilot shows
curves are still rising steeply at 10M, report it, and I will decide whether to extend.

## 5. Network

The actor and critic are **separate** MLP towers, as in PureJaxRL. This matters, because it lets the actor and
critic use different optimizers cleanly.

- Each tower: `Dense(W) → act → Dense(W) → act → head`.
- Actor head: `Dense(num_actions)`. Critic head: `Dense(1)`.
- Initialization as in PureJaxRL: orthogonal(√2) for hidden layers, orthogonal(0.01) for the actor head,
  orthogonal(1.0) for the critic head, zero biases.
- Activation: use the PureJaxRL MinAtar default (check the notebook); keep it the same for every condition.
- **Main width W = 256.** The PureJaxRL default of 64 leaves very little for Muon to act on.
- **Width sweep:** W ∈ {64, 256, 1024}.

Parameters must have stable, readable names (e.g. `actor/hidden_0/kernel`, `critic/head/kernel`) so the
optimizer masks in section 6 can select them by name.

## 6. Optimizer conditions

"Hidden matrices" means the 2D kernels of the two hidden Dense layers in a tower, **including the input layer**.
Muon **never** touches heads, biases or any 1D parameter. Those always use Adam.

| ID | Actor hidden matrices | Critic hidden matrices | Everything else |
|---|---|---|---|
| `adam` | Adam | Adam | Adam |
| `adamw` | AdamW | AdamW | AdamW |
| `muon` | Muon | Muon | Adam |
| `muon_critic` | Adam | Muon | Adam |
| `muon_actor` | Muon | Adam | Adam |

Rules:
- Build each condition with `optax.multi_transform` (or `optax.partition`) using a label function on parameter
  paths. Write a unit test that prints the label of every parameter and asserts that **no head, bias or 1D
  parameter ever gets the Muon label**. Optax's Muon applies to all 2D parameters by default, which would wrongly
  include the heads. That test is how we prevent it.
- Keep everything else identical across conditions: PPO hyperparameters, gradient clipping
  (`MAX_GRAD_NORM`), the linear learning-rate decay, seeds and network.
- Use separate learning rates: `lr_muon` for Muon parameters and `lr_adam` for Adam parameters.
  - In Muon conditions, `lr_adam` stays fixed at the tuned value from the `adam` condition.
  - Only `lr_muon` is swept.
  - The linear decay applies to both learning rates.
- Note for the paper: global-norm gradient clipping happens before Muon. Muon normalizes its update anyway, so
  clipping barely affects Muon parameters. Log how often clipping fires in each condition.
- Muon momentum: Optax default (0.95), with Nesterov on. Do not tune it; state this in the paper.
- AdamW weight decay: 1e-4, fixed.

## 7. What to log

Every run logs at regular intervals (about 100 points per run):
- Mean episodic return of finished episodes (training curve).
- Policy entropy, value loss, approximate KL, clip fraction.
- Update norms per parameter group (actor hidden, critic hidden, heads).
- Fraction of steps where gradient clipping fired.
- **Gradient signal-to-noise ratio (SNR)** for actor hidden matrices and critic hidden matrices, separately.
  Within one update, compute the gradient on each minibatch, then take ‖mean‖² / mean‖g − mean‖² across
  minibatches. This is the measurement that tests the hypothesis in section 1.
- At about 10 checkpoints: dormant-neuron fraction (τ = 0.1, as in Sokar et al. 2023) and effective rank
  (srank, δ = 0.01) of each tower's last hidden layer, computed on a fixed batch of observations.

At the end of each run: the mean return over the last 5% of training steps. This is the **score** used for all
statistics.

## 8. Experiment phases

Run many seeds or configurations together in one compiled function (`jax.vmap` over seeds, as in PureJaxRL),
so one GPU process runs ~10 runs at once.

**Phase 0: setup and smoke test (do this first, then stop and report).**
- Build the code, unit tests and a smoke run (`adam` and `muon`, Breakout, 1 seed, 1M steps).
- Report wall-clock time per 10M-step run with 10 seeds vmapped, on the GPU available.
- Use that time to produce a compute estimate for phases 1–3.

**Phase 1: learning-rate sweep.** Seeds 0–2 (only for tuning; never reused later).
- `adam`, `adamw`: `lr_adam` ∈ {1e-4, 3e-4, 1e-3, 3e-3}, starting from the PureJaxRL MinAtar default.
- `muon`, `muon_critic`, `muon_actor`: `lr_muon` ∈ {1e-3, 3e-3, 1e-2, 3e-2, 1e-1}, with `lr_adam` fixed at the
  best `adam` value.
- All 3 games, W = 256, 10M steps.
- Choose **one** learning rate per condition across all 3 games: the one with the highest mean normalized
  score. Save the whole sweep table; the paper reports learning-rate sensitivity as a result.

**Phase 2: main comparison.** Seeds 100–109 (new seeds, never used for tuning).
- 5 conditions × 3 games × 10 seeds, W = 256, with the learning rates chosen in phase 1.

**Phase 3: width sweep.** Seeds 100–109.
- Conditions `adam`, `muon`, `muon_critic`; W ∈ {64, 1024} (W = 256 comes from phase 2); Breakout and
  SpaceInvaders.
- Re-tune learning rates for W = 64 and 1024 with a smaller sweep (3 values around the W = 256 best, seeds 0–2).

## 9. Analysis

Produce `analysis/analyze.py`, which reads all result files and writes tables and figures into `paper_figures/`.

- **Normalized score** per game: (score − random-policy score) / (best mean score of any condition − random).
  Measure the random-policy score with 100 episodes per game.
- **Aggregate with rliable:** IQM and mean of normalized scores, with 95% stratified bootstrap confidence
  intervals, plus the probability of improvement for each condition vs `adam`.
- **Figures:**
  1. Learning curves per game (mean ± 95% CI over seeds), all conditions.
  2. Aggregate IQM bar chart with CIs.
  3. Learning-rate sensitivity: score vs learning rate for each condition (from phase 1).
  4. Gradient SNR over training, actor vs critic (tests the hypothesis).
  5. Width sweep: IQM vs W for each condition.
  6. Dormant-neuron fraction and effective rank over training.
- **Table:** per-game final scores (mean ± 95% CI) for every condition.
- Write `analysis/summary.md` with the main numbers in plain language. State what is and is not statistically
  clear, and do not round away uncertainty. A null or negative result is fine and must be reported as such.

## 10. Running on Kaggle (free GPU)

- Provide `kaggle/run.ipynb`, which installs dependencies, clones or copies the code, and runs one "job" (a list of
  (condition, game, width, lr, seed range) configurations) given at the top of the notebook.
- Kaggle sessions have a time limit, so every job must be **resumable**:
  - Write one result file per finished (configuration, seed batch) to `/kaggle/working/results/`.
  - Skip configurations whose result file already exists.
- Provide `scripts/make_jobs.py`, which splits each phase into jobs that each fit in one session, based on the
  timing measured in phase 0.
- The code must also run unchanged on a rented GPU or locally, through `python -m muonppo.run --job jobs/xxx.json`.

## 11. Repo layout

```
muonppo/
  ppo.py            PPO training (adapted from PureJaxRL), vmapped over seeds
  networks.py       actor and critic towers with named parameters
  optimizers.py     the 5 conditions, label function, Muon fallback implementation
  diagnostics.py    gradient SNR, dormant neurons, effective rank
  run.py            runs a job file, writes results, resumable
configs/            base PPO hyperparameters (copied from PureJaxRL MinAtar, with source noted)
jobs/               generated job files
scripts/make_jobs.py
kaggle/run.ipynb
analysis/analyze.py
tests/              unit tests (CPU, fast)
results/            raw outputs (git-ignored except small summaries)
paper_figures/
README.md           how to reproduce every number
```

## 12. Tests (all must pass on CPU in under 2 minutes)

- Parameter labels: no head, bias or 1D parameter is labelled Muon in any condition; the right towers are labelled
  in `muon_critic` and `muon_actor`.
- The Muon update for a random matrix is close to orthogonal (singular values near 1 before scaling).
- Same seed gives identical results; different seeds give different results.
- A short training run on CartPole with each condition finishes and improves return (sanity check only).
- The diagnostics return correct values on small hand-made examples.

## 13. Implementation rules

- Stop after each phase and show me results and timing before starting the next phase.
- Never use seeds 100–109 for tuning or debugging.
- Do not change PPO hyperparameters between conditions. If you think one should change, ask me.
- Record every deviation from this spec in `DEVIATIONS.md` with the reason.
- Do not report a result that a script did not produce; every number in `summary.md` must come from a file in
  `results/`.

## 14. Definition of done

- All tests pass.
- Phases 1–3 are complete, with result files for every configuration.
- `analysis/analyze.py` regenerates every figure and table from the raw results.
- `analysis/summary.md` answers RQ1–RQ3 with confidence intervals.
- `README.md` explains how to reproduce the whole study from scratch.

## 15. Rough compute budget (to be replaced by phase 0 measurements)

About 585 runs of 10M steps in total, batched up to 10 seeds per process:
phase 1 sweep 207 (adam/adamw 72, three Muon conditions 135), phase 2 main 150,
phase 3 width re-tune 108 and width main 120.
Expected: roughly 15–40 GPU-hours on a T4-class GPU, which fits in 1–2 weeks of Kaggle's free quota.
Phase 0 must confirm or correct this.
