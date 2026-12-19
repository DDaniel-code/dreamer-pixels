# Does the agent's imagination match what it earns?

Dreamer trains its policy inside the world model, so in every update it holds a belief about how much reward lies ahead. This compares that belief with the return the agent then got in the simulator, for all 65 runs in this repository that have a value function. It uses only the logs already here: no new training.

Interactive page: [`docs/imagination_gap/index.html`](../../docs/imagination_gap/index.html) (open it in a browser; English and Chinese).

## What we found

- **When a run learns, belief and reality agree.** Over the 59 runs that learn, the belief at the end of training is 0.94 times the earned value (median; range 0.59 to 1.42). 51 of the 59 are within 20%, and 38 within 10%.
- **`walker-walk` starts optimistic and corrects itself.** In episodes 21 to 60 the three horizon-15 runs imagine 1.6 to 2.3 times what they earn. At the end the ratio is 1.02 to 1.05.
- **One run fools itself for good.** With a horizon of 5 on `walker-walk` the belief passes the largest possible value (200) at episode 2 and stays above it for the remaining 599 episodes, reaching 1.9e11. The agent earns 22 of 1000.
- **A run that is stuck does not fool itself.** The five runs that never learn imagine 0.59 to 0.66 times what they earn. Their failure cannot be seen in the belief. (Five entries, four separate starts: `fix_ctrl_aug_s2` continues `delta_aug_s2` from episode 300.)
- **"Above the ceiling" alone is a poor alarm.** It fires on the failing run at episode 2, and also on four healthy runs: two `walker-walk` runs whose true value (about 190) sits just under the ceiling, and two single-episode spikes (829 at episode 26 of `delta_walker_s0`, 231 at episode 447 of `fix_ctrl_aug_s6`). Requiring two episodes in a row removes all four and still fires at episode 3 on the failing run. With one failing run this is an example, not a test.

## How the two numbers are compared

- `imag_return` in the logs is the mean λ-return over one training batch, written once per episode. It is discounted with γ = 0.99 and counted per agent step. One agent step is worth at most 2 (action repeat 2, rewards summed), so no state can be worth more than 2 / (1 − 0.99) = 200.
- An episode has 500 agent steps. If reward came at an even rate, a state would be worth `return / 5`. We use the evaluation return (no exploration noise) divided by 5 as the earned value.
- "End of training" is the last 50 episodes of a run: the median belief and the mean of the ten evaluation episodes in that window.
- A run is "not learning" when its evaluation return at the end is below 120 on `cartpole-swingup` (90 on `walker-walk`), and "runaway" when its belief at the end is above twice the ceiling.

## Limits

- `return / 5` is a ruler, not a measurement of the true value. Rewards are not even over an episode, the batch holds states from older policies, and only one batch per episode is logged. Differences of 10 to 20% mean little.
- The 12 repair runs share their first 300 episodes with the run they resume. The alarm test counts those episodes once.
- The 10 runs without a value function are left out: their logged number is a sum over the horizon only.
- This page compares logs only. The direct test, with the saved checkpoints played in the simulator, is in [`results/dream_vs_real`](../dream_vs_real/README.md).

## Files

- [`imagination_gap.csv`](imagination_gap.csv): one row per run.
- [`../../scripts/imagination_gap.py`](../../scripts/imagination_gap.py): rebuilds the CSV and the page's data file with `python scripts/imagination_gap.py`.
