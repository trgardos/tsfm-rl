"""Train a policy inside a learned dynamics model, then score it in reality.

For each surrogate model and seed this script:

1. fits the dynamics model on N real transitions (or, for Chronos-2, gives it N
   steps of real context),
2. trains PPO entirely inside that model (``ModelEnv`` from
   experiments/dyna_standard_ppo/dyna_standard_ppo.ipynb),
3. runs the trained policy inside the model and in the real Gymnasium
   environment, and reports how long the episodes last in each.

Episode length is the score in both places: for CartPole the real reward is +1
per step the pole stays up (max 500), and for MountainCar it is -1 per step until
the car reaches the flag (max 200 steps). The in-model number is "how good the
model thinks the policy is"; the real number is how good it actually is.

    uv run python challenge/surrogate_gap.py                     # ~1 min on CPU
    uv run python challenge/surrogate_gap.py --n 256 --seeds 0 1
    uv run python challenge/surrogate_gap.py --horizon 50
    uv run python challenge/surrogate_gap.py --models "Chronos-2 S (diff, r=1)" --n 64

Chronos-2 runs at roughly 140 PPO steps/s on a laptop CPU at N=64 (about 2.5
minutes per seed at the default 20k steps), and slower at larger N.
"""

import argparse
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "dyna_standard_ppo"))
import run_train

MODEL_CHOICES = [
    "MLP",
    "VARX",
    "Chronos-2 S (level)",
    "Chronos-2 S (diff, r=1)",
    "Chronos-2 S (diff, r=6)",
]
MAX_LENGTH = {"CartPole-v1": 500, "MountainCar-v0": 200}


def run_episodes(agent, venv, n_episodes):
    """Episode lengths and divergence flags for a deterministic policy."""
    lengths, diverged = [], []
    obs = venv.reset()
    steps = 0
    while len(lengths) < n_episodes:
        action, _ = agent.predict(obs, deterministic=True)
        obs, _, dones, infos = venv.step(action)
        steps += 1
        if dones[0]:
            lengths.append(steps)
            diverged.append(bool(infos[0].get("diverged", False)))
            steps = 0
    return np.array(lengths), np.array(diverged)


def real_env(env_id, train_env, seed):
    """The real simulator, normalised with the statistics the policy trained on."""
    venv = VecNormalize(
        DummyVecEnv([lambda: gym.make(env_id)]), training=False, norm_reward=False
    )
    venv.obs_rms = train_env.obs_rms
    venv.seed(seed)
    return venv


def one_run(ns, env_id, model_name, n, seed, timesteps, eval_real, eval_model):
    t0 = time.time()
    dynamics, context_len = ns["make_dynamics"](env_id, model_name, n)
    train_env = ns["make_train_env"](env_id, dynamics, context_len, seed, None)
    agent = ns["PPO"]("MlpPolicy", train_env, verbose=0, seed=seed)
    agent.learn(total_timesteps=timesteps)

    train_env.training = False
    train_env.norm_reward = False
    model_len, model_div = run_episodes(agent, train_env, eval_model)
    real_len, _ = run_episodes(agent, real_env(env_id, train_env, seed), eval_real)
    train_env.close()
    return {
        "model": model_name,
        "N": n,
        "seed": seed,
        "in_model_length": model_len.mean(),
        "real_length": real_len.mean(),
        "real_length_min": real_len.min(),
        "real_length_max": real_len.max(),
        "in_model_diverged": model_div.mean(),
        "seconds": round(time.time() - t0, 1),
    }


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--env", default="CartPole-v1", choices=list(MAX_LENGTH))
    p.add_argument("--models", nargs="+", default=["MLP", "VARX"], choices=MODEL_CHOICES)
    p.add_argument("--n", type=int, default=1024, help="data budget N for the model")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--timesteps", type=int, default=20_000, help="PPO training steps")
    p.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="cap on steps per episode inside the model before it is restarted "
        "from a fresh real context (default: the full episode)",
    )
    p.add_argument("--eval-real", type=int, default=20, help="real episodes per run")
    p.add_argument("--eval-model", type=int, default=5, help="in-model episodes per run")
    p.add_argument("--out", type=Path, help="also write the per-run table to this CSV")
    args = p.parse_args()

    ns = run_train.setup()
    ns["MODEL_HORIZON"] = args.horizon

    rows = []
    for model_name in args.models:
        for seed in args.seeds:
            print(f"training {model_name}, N={args.n}, seed={seed} ...", flush=True)
            rows.append(
                one_run(
                    ns, args.env, model_name, args.n, seed,
                    args.timesteps, args.eval_real, args.eval_model,
                )
            )

    runs = pd.DataFrame(rows)
    summary = runs.groupby(["model", "N"], sort=False).agg(
        in_model_length=("in_model_length", "mean"),
        real_length=("real_length", "mean"),
        real_min_seed=("real_length", "min"),
        real_max_seed=("real_length", "max"),
        in_model_diverged=("in_model_diverged", "mean"),
    )
    pd.set_option("display.width", 120)
    print(f"\n{args.env}: mean episode length (max {MAX_LENGTH[args.env]})")
    print("\nPer run:")
    print(runs.round(2).to_string(index=False))
    print("\nAveraged over seeds:")
    print(summary.round(1).to_string())
    if args.out:
        runs.to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
