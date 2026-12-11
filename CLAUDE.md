# CLAUDE.md

Research code studying time-series foundation models (TSFMs: Chronos-2, Moirai)
as learned dynamics models ("world models") for reinforcement learning, and as
forecasting components for building-energy control in CityLearn. Baselines are
small task-specific models (MLP, VARX). This repo is the starting point for the
BU CDS × Schneider Electric clinic on TSFM world models for building control.

## Setup and commands

- Python 3.11 (`.python-version`), managed with `uv`. Always run through `uv run`.
- `uv sync --locked` installs; `uv run python scripts/smoke.py` checks CityLearn.
- `uv run ruff check .` lints. There is no test suite.
- Chronos/Moirai weights download from Hugging Face on first use.
- `scripts/slurm/` holds the cluster (SCC) job scripts and submit wrappers.

## Layout

```
experiments/
  dyna_standard/            core study: TSFMs vs MLP/VARX as one-step and rollout
                            dynamics models on Pendulum, MountainCar, CartPole
  dyna_standard_ppo/        PPO trained inside each learned model, scored in the
                            real Gymnasium env
  citylearn_forecast_component/  pure forecasting on CityLearn series (no RL)
  citylearn_exog_forecast/  SAC on CityLearn with Chronos forecast features as
                            extra observations (price/weather/demand arms, oracle,
                            seasonal-naive)
  citylearn_tsfm/           PPO inside a Chronos-2 surrogate of CityLearn (wandb)
  citylearn_modelfree/      PPO directly on CityLearn, the model-free baseline
  mechanics_ablations/, context_length_sweep/   CityLearn TSFM-surrogate ablations
notebooks/                  early exploration (pendulum, LunarLander, CityLearn)
scripts/                    smoke test, slurm
challenge/                  take-home challenge for clinic candidates (handout
                            and surrogate_gap.py: train PPO in a learned model,
                            score it in reality)
```

## dyna_standard (the core study)

Read `experiments/dyna_standard/README_DEV.md` before changing anything here; it
documents every protocol choice.

- `config.py` holds every knob (models, budgets, sweeps, plot selection).
  `envs.py` discovers environments from `<env>/env.py` (Acrobot is disabled).
- `pipeline.py` has three cached stages, `probe`, `grid` and `rollout`, each
  writing `<env>/results/*.csv`. Stages resume, so only missing rows are
  computed. Notebooks only plot from the CSVs.
- Run: `uv run python experiments/dyna_standard/run_all.py [--envs --stages
  --models --budgets --windows --results-dir --force]`.
- Every model implements `predict(ctx_states, ctx_actions, fut_actions) ->
  (B, H, n_obs)` on levels (`models/__init__.py`, `models.build`).

Conventions that matter:

- **Action alignment:** `ctx_a[:, t]` is the action that *produced*
  `ctx_s[:, t]`; `fut_a[:, 0]` drives the first predicted step. Most subtle bugs
  in this codebase have been alignment bugs.
- **Budget N** means context steps for a TSFM and fitted transitions for MLP/VARX.
- **NMSE** is normalised by the mean square of the one-step increment, so
  persistence ("no change") scores 1.0.
- **TSFM variants** are a presentation (`level` or `diff`) and a stretch factor
  `r`, implemented in `models/wrappers.py`.

## dyna_standard_ppo

- `dyna_standard_ppo.ipynb` is the source of truth. `run_train.py` execs its first
  4 code cells (keep `SETUP_CELLS` in sync if the notebook is restructured).
- `ModelEnv` in the notebook wraps a dynamics model as a Gym env.
- Results are in `ppo_results.csv` (real vs in-model return, divergence rate).
- On CPU, PPO runs at ~2.5k steps/s on MLP/VARX surrogates and ~140 steps/s
  on Chronos-2 S at N=64.

## CityLearn

- `citylearn==2.5.0`; schemas `citylearn_challenge_2022_phase_1` / `2023_phase_1`;
  datasets cache under `~/.cache/citylearn/`.
- `citylearn_tsfm/train_citylearn_tsfm.py` predicts the observation vector with
  Chronos-2 (deltas as targets, actions as covariates) and recomputes the reward
  through the real env's reward function.
- `citylearn_exog_forecast` reward classes live in `common.py` because CityLearn
  re-imports them.

## Working notes

- This is a public fork (`origin`) of `upstream` (JohannesWittmann9/tsfm-rl).
  `main` mirrors upstream; `dev` is the working baseline. Branch topic branches
  from `dev` and merge them back into it. Nothing goes upstream.
- Result CSVs, figures and `.tex` tables are committed. Re-running stages
  overwrites them, so use `--results-dir` for scratch runs.
- Slurm `logs/` and `models/` directories are gitignored.
