# Take-home challenge: can a forecaster be a world model?

BU CDS Clinic × Schneider Electric: time-series foundation models for control

## The idea

Training a reinforcement-learning (RL) controller needs an environment to
practise in. For a building, the real environment is a slow, expensive
simulator (or the building itself). One alternative is to learn a model of
the dynamics from data and let the controller practise inside the learned
model. Time-series foundation models (TSFMs) such as Amazon's Chronos-2 forecast
well out of the box, so they are tempting candidates for this.

This repository tests the idea on small control problems before moving to
buildings. A *policy* (the controller) is trained entirely inside a learned
model of CartPole and then tested in the real CartPole simulator. Sometimes that
works. Sometimes a policy that looks perfect inside the model is useless in
reality. Your job is to understand the setup and reason about why.

## Ground rules

- **Spend about 2 hours, then stop.** Unfinished is fine; tell us what you would
  have done next. Installing the environment does not count toward the 2 hours.
- **No RL background is assumed.** If RL is new to you, the
  [Spinning Up "Key Concepts" page](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)
  (about 20 minutes, counted in your 2 hours) covers the vocabulary you need.
- **Any resources are allowed, including AI assistants.** The deliverable is a
  face-to-face conversation, where you will be asked to explain and defend
  everything you bring. Only bring what you understand.
- **Please keep your answers to yourself** until the selection process is over.
  Work in your local clone; don't push your work to a public fork or repository.

## Setup (not timed)

You need Python 3.10+, Git and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/trgardos/tsfm-rl.git
cd tsfm-rl
uv sync --locked
uv run python challenge/surrogate_gap.py
```

Clone this repository, not the upstream one linked in the top-level README:
only this one contains the `challenge/` folder.

The last command takes about a minute on a laptop CPU and should end with a
small table. If setup fails and you cannot fix it in 30 minutes, stop and do the
tasks from the table below and the code alone. Tell us what went wrong.

## Background you'll need

- The game: in [CartPole](https://gymnasium.farama.org/environments/classic_control/cart_pole/)
  you push a cart left or right (action 0 or 1) to keep a pole balanced.
  Each step the pole stays up scores +1, up to 500. A random policy lasts
  about 20–25 steps.
- [experiments/dyna_standard/README.md](../experiments/dyna_standard/README.md)
  and sections 2–3 of [README_DEV.md](../experiments/dyna_standard/README_DEV.md)
  describe the dynamics models and how they are evaluated.
- [experiments/dyna_standard_ppo/dyna_standard_ppo.ipynb](../experiments/dyna_standard_ppo/dyna_standard_ppo.ipynb)
  wraps a dynamics model as an environment (`ModelEnv`) and trains a policy in
  it with PPO, a standard RL algorithm. You do not need to know how PPO works
  internally.
- [challenge/surrogate_gap.py](surrogate_gap.py) runs that train-then-test loop
  for you.

## Task 1: Explain it to me (~60 min)

Explain the following for a reader who knows deep learning well but not RL.
Point to specific files and lines.

1. **Trace one step.** A policy picks an action inside `ModelEnv`. Then:
   - What goes into the dynamics model, and what comes out?
   - How are the reward and the end of an episode decided?
   - What happens if the prediction leaves the range of valid states?
   - When an episode starts, where does the model's starting context come from?

   Draw one diagram of this data flow.
2. **From forecaster to world model.** Chronos-2 was built to forecast time
   series. How does this repo make it predict the effect of an action? Why
   are some channels passed to it as differences rather than raw values?

## Task 2: Good in the model, bad in reality (~45 min)

Below are results already in the repo: PPO policies trained inside different
learned models of CartPole. "In model" is how long the pole stayed up
*according to the learned model*. "Real" is how long it stayed up in the real
simulator. Each cell is a mean over 3 training seeds.

N is the data budget. For MLP and VARX it is the number of real transitions the
model was fitted on. For Chronos-2 it is the number of real steps the model
receives as context; Chronos-2 is not trained.

| model | N = 64 (in model / real) | N = 256 | N = 1024 |
|---|---|---|---|
| MLP (small neural net, fitted) | 296 / 30 | 416 / 75 | 500 / 137 |
| VARX (linear model, fitted) | 500 / 500 | 500 / 500 | 500 / 500 |
| Chronos-2 S, raw inputs ("level") | 27 / 16 | 29 / 270 | 60 / 57 |
| Chronos-2 S, differenced, r=1 | 147 / 9 | 149 / 9 | 215 / 248 |
| Chronos-2 S, differenced, r=6 | 195 / 9 | 151 / 9 | 134 / 9 |

Source: [ppo_results.csv](../experiments/dyna_standard_ppo/ppo_results.csv),
columns `model_length` and `real_reward`. Some cells vary a lot across seeds. For
example, Chronos-2 S differenced r=1 at N=1024 ranges from 71 to 496 in reality.
`r` is a time-stretching factor explained in README_DEV §3.

Run `uv run python challenge/surrogate_gap.py` to reproduce the MLP and VARX rows
at N=1024 yourself (`--help` lists the options). Your numbers will not match
exactly. The table above kept the checkpoint with the best in-model score, and
the script keeps the final policy.

Answer briefly:

1. Give **two hypotheses** for why a policy can score well inside the model but
   poorly in reality. Ground each in something specific in the code or the data.
2. VARX is a linear model with about 70 parameters. Why might it beat a neural
   net and a 28M-parameter foundation model here? (Look at how the CartPole
   training data is collected.)
3. The differenced Chronos-2 policies last about 9 steps in reality, worse than
   random. What might these policies have learned, and how would you check?
4. **Design one experiment** that would tell your two hypotheses apart. Say what
   you would change, what you would measure, and what result would support
   each hypothesis. Running it is optional. The script's `--n`, `--horizon`,
   `--models` and `--timesteps` flags may help.

## Task 3: Open questions (~15 min)

List what you don't understand yet, what looks questionable to you in the code
or the experimental design, and what you would look at next.

## What to bring

- Notes or up to 5 slides covering the three tasks, including your diagram.
  Please send them a day before we meet.
- The meeting is about 30–40 minutes: you walk us through Task 1 (about 10
  minutes), then we discuss your answers and ask follow-up questions.

## What we're looking for

- Accurate understanding of what the code actually does.
- Clear explanation at the right level for the audience.
- Hypotheses tied to evidence, and experiments that could tell them apart.
- Honesty about what you don't know. "I'm not sure, but here's how I'd find
  out" is a good answer.

We are not looking for RL vocabulary, and we don't expect a complete answer to
everything.
