# What reaches the actor in a stuck run

[`../startup`](../startup/README.md) shows that a run that does not learn has a policy that outputs one end of the action range in every step, and leaves open why such a run stays there. Here we measure it. For saved checkpoints of three stuck runs and two learning runs we repeat the actor's part of one training step on replay data, without training anything, and record the gradient at each point on the way from the actor's loss to the actor's parameters.

## Summary

- In all five checkpoints of stuck runs the actor's output before squashing averages 11 to 17 in absolute value and has the same sign in every state. The action is beyond ±0.99 in 100% of states (±0.9999 on average), and the slope from the output to the action is about 10⁻⁶.
- The world model still gives a signal there. The gradient of the actor's loss with respect to the imagined actions is 0.2 to 0.5 per imagined step, against 4 to 10 in a learning run with the default settings. After the squashing only 4·10⁻⁷ to 3·10⁻⁶ of it is left.
- The norm of the actor's parameter gradient is 3·10⁻⁶ to 3·10⁻⁵, against 3 to 17 in the learning default run: five to six orders of magnitude smaller.
- Every actor parameter has a gradient below 10⁻⁴, the epsilon of the Adam optimizer in this implementation. Adam then no longer rescales the step: with the optimizer state saved in the checkpoint, its step is 6·10⁻⁶ to 1.2·10⁻⁴ of the learning rate, against 0.1 to 0.4 in the learning runs. The actor is close to frozen.
- The stuck runs' own world models predict more reward for other actions. For augmentation seed 2 at 300 episodes the predicted reward per imagined step is 0.133 for the actor's action, 0.153 for a constant 0 and 0.176 for the opposite end. The information needed to leave the bound is in the model and does not reach the parameters.
- A policy can be saturated in most states and still learn. Augmentation seed 0 at 300 episodes has an action beyond ±0.99 in 97% of states, but at different ends in different states (mean action -0.37), and its parameter gradient norm is 0.28. What the stuck runs have in common is that every state is at the same end.
- This describes the state a stuck run is in. It does not show how a run gets there, and we have not yet tested whether a change to the optimizer or the actor frees a stuck run.

![Gradient before and after the squashing, and per parameter](figures/actor_gradient.png)

Left: the gradient of the actor's loss at the imagined action and at the actor's output, one line per checkpoint. Right: the median absolute gradient of an actor parameter. Open markers and dashed lines are checkpoints of stuck runs.

## The actor's output and the path of the gradient

The actor network outputs a mean `m` and a standard deviation `σ` for each state, and the action is `a = tanh(5 · tanh(m / 5) + σ · noise)`. The gradient of the loss with respect to `m` is the gradient with respect to `a` times the slope `(1 − a²) · (1 − tanh²(m / 5))`. At `m = 16` the first factor is about 2·10⁻⁴ and the second about 7·10⁻³.

Evaluation return is the mean of ten evaluation episodes at the checkpoint. Gradients are per imagined step (see Method).

| Checkpoint | Evaluation return | Mean output `m` | Mean action, no noise | States with action beyond ±0.99 | Slope from `m` to action, median | Gradient w.r.t. action | Gradient w.r.t. `m` |
|---|---|---|---|---|---|---|---|
| Augmentation, seed 2, 300 episodes (stuck) | 75.2 | -16.2 | -0.9999 | 100% | 1.1·10⁻⁶ | 0.33 | 6.3·10⁻⁷ |
| Augmentation, seed 2, 600 episodes (stuck) | 75.2 | -17.0 | -0.9999 | 100% | 7.2·10⁻⁷ | 0.24 | 3.7·10⁻⁷ |
| Augmentation, seed 2, 1,000 episodes (stuck) | 75.2 | -15.3 | -0.9999 | 100% | 1.5·10⁻⁶ | 0.22 | 6.0·10⁻⁷ |
| Augmentation, seed 6, 300 episodes (stuck) | 74.8 | +15.4 | +0.9999 | 100% | 1.5·10⁻⁶ | 0.53 | 1.1·10⁻⁶ |
| Augmentation, seed 7, 300 episodes (stuck) | 74.8 | +11.5 | +0.9999 | 100% | 8.5·10⁻⁶ | 0.30 | 3.4·10⁻⁶ |
| Augmentation, seed 0, 300 episodes (learning) | 145.2 | -14.1 | -0.37 | 97% | 8.1·10⁻¹⁰ | 1.5 | 0.010 |
| Augmentation, seed 0, 600 episodes | 408.5 | +34.7 | +0.44 | 85% | 3.7·10⁻¹⁰ | 4.1 | 0.22 |
| Augmentation, seed 0, 1,000 episodes | 863.8 | +46.4 | +0.35 | 55% | 1.6·10⁻³ | 6.8 | 1.7 |
| Default, seed 2, control, 300 episodes (learning) | 416.1 | -3.4 | -0.03 | 28% | 0.72 | 4.4 | 2.0 |
| Default, seed 2, control, 600 episodes | 779.2 | -2.9 | -0.11 | 24% | 0.66 | 10.0 | 5.0 |
| Default, seed 2, control, 1,000 episodes | 867.0 | -2.3 | -0.10 | 27% | 0.71 | 7.4 | 2.9 |

- In the stuck runs the output is on the same side in every state: the mean of `m` and the mean of its absolute value are equal (for example 16.15 and 16.15). In augmentation seed 0 they differ (-14.1 against 33.7 at 300 episodes), because the output is large and positive in some states and large and negative in others.
- Augmentation seed 0 has the smallest median slope of all checkpoints and still learns. Its gradient with respect to `m` is carried by the minority of states that are not saturated, and is four orders of magnitude larger than in the stuck runs at the same number of episodes.
- The run with the default settings keeps most states in the range where the slope is of order 1.

## What the optimizer does with it

| Checkpoint | Norm of the actor's parameter gradient | Median absolute parameter gradient | Parameters with gradient below 10⁻⁴ | Adam step relative to the learning rate, median |
|---|---|---|---|---|
| Augmentation, seed 2, 300 episodes (stuck) | 6.7·10⁻⁶ | 2.8·10⁻⁹ | 100% | 1.8·10⁻⁵ |
| Augmentation, seed 2, 600 episodes (stuck) | 3.9·10⁻⁶ | 1.6·10⁻⁹ | 100% | 9.6·10⁻⁶ |
| Augmentation, seed 2, 1,000 episodes (stuck) | 3.5·10⁻⁶ | 8.1·10⁻¹⁰ | 100% | 1.2·10⁻⁵ |
| Augmentation, seed 6, 300 episodes (stuck) | 5.6·10⁻⁶ | 1.5·10⁻⁹ | 100% | 6.0·10⁻⁶ |
| Augmentation, seed 7, 300 episodes (stuck) | 3.2·10⁻⁵ | 1.2·10⁻⁸ | 100% | 1.2·10⁻⁴ |
| Augmentation, seed 0, 300 episodes (learning) | 0.28 | 4.5·10⁻⁵ | 70% | 0.23 |
| Augmentation, seed 0, 600 episodes | 2.3 | 4.8·10⁻⁴ | 17% | 0.13 |
| Augmentation, seed 0, 1,000 episodes | 3.8 | 6.1·10⁻⁴ | 16% | 0.24 |
| Default, seed 2, control, 300 episodes (learning) | 6.0 | 6.6·10⁻⁴ | 12% | 0.30 |
| Default, seed 2, control, 600 episodes | 16.7 | 1.1·10⁻³ | 9% | 0.41 |
| Default, seed 2, control, 1,000 episodes | 3.1 | 4.6·10⁻⁴ | 19% | 0.11 |

- Adam divides each parameter's averaged gradient by the square root of its averaged squared gradient plus epsilon. When gradients are far above epsilon the step is of the order of the learning rate whatever their size; when they are far below it, the step shrinks in proportion to the gradient. The stuck runs are in the second case for every parameter.
- The implementation uses epsilon = 10⁻⁴ for the world model, the actor and the value function. This is the value in the published PlaNet configuration ([`configs.py`](https://github.com/google-research/planet/blob/master/planet/scripts/configs.py)). The reference Dreamer implementation builds its optimizers with the TensorFlow default ([`tools.py`](https://github.com/danijar/dreamer/blob/master/tools.py)), which is 10⁻⁷. Whether a smaller epsilon lets a stuck run leave the bound has not been tested yet.
- The learning rate is 8·10⁻⁵, so a step of 10⁻⁵ of it changes a parameter by about 10⁻⁹ per update. The 70,000 updates between episode 300 and episode 1,000 of augmentation seed 2 left its output where it was (-16.2, -17.0, -15.3).

## What the world model predicts for other actions

Mean predicted reward per imagined step over 15 steps from the same start states, when the actions come from the actor or are held constant.

| Checkpoint | Actor | Constant -1 | Constant 0 | Constant +1 | Uniform random |
|---|---|---|---|---|---|
| Augmentation, seed 2, 300 episodes (stuck at -1) | 0.133 | 0.133 | 0.153 | 0.176 | 0.153 |
| Augmentation, seed 2, 600 episodes (stuck at -1) | 0.138 | 0.137 | 0.159 | 0.180 | 0.158 |
| Augmentation, seed 2, 1,000 episodes (stuck at -1) | 0.119 | 0.118 | 0.146 | 0.173 | 0.146 |
| Augmentation, seed 6, 300 episodes (stuck at +1) | 0.139 | 0.162 | 0.154 | 0.139 | 0.152 |
| Augmentation, seed 7, 300 episodes (stuck at +1) | 0.135 | 0.149 | 0.147 | 0.135 | 0.147 |
| Augmentation, seed 0, 300 episodes (learning) | 0.277 | 0.275 | 0.268 | 0.258 | 0.267 |
| Default, seed 2, control, 300 episodes (learning) | 0.742 | 0.637 | 0.766 | 0.599 | 0.712 |
| Default, seed 2, control, 1,000 episodes | 1.086 | 0.860 | 1.150 | 0.808 | 1.064 |

- In every stuck checkpoint the actor's action and the constant at the same end have the lowest predicted reward of the five (they are the same policy up to the action noise), and the opposite end has the highest. The differences are small in absolute terms (0.01 to 0.05 per step), and apart from the first 20 random episodes the start states come from episodes in which the cart was pushed to one side, so this says what the model predicts, not what the environment would return.
- The rewards are per agent step, which is two environment steps; a reward of 0.133 per step over the 500 steps of an episode is 67, close to the 73 to 75 these runs score.

## Method

- Checkpoints: the stage checkpoints saved at 300, 600 and 1,000 agent episodes of the runs in [`../delta_1m`](../delta_1m/README.md) and [`../startup`](../startup/README.md). The stuck runs are augmentation seeds 2, 6 and 7; augmentation seed 0 and the control run with the default settings and seed 2 are the learning runs.
- Start states: 50 sequences of 50 steps from 8 training episodes spread evenly over the replay buffer as it was at the checkpoint, passed through the world model's encoder and posterior, which gives 2,500 start states. Runs trained with augmentation get the same random shift here.
- From each start state the actor and the world model imagine 15 steps, and the actor's loss is computed as in training (λ-returns with the value function, discounted, averaged). The world model and the value function are not updated.
- The loss is a mean over 15 × 2,500 terms. Gradients with respect to an action or an output are multiplied by that number, so they are per imagined step. The parameter gradient is the one the optimizer would receive.
- The Adam step uses the first and second moment estimates stored in the checkpoint: learning rate × |first moment| / (√second moment + epsilon), median over all actor parameters.
- Every number is the mean over three draws of the start states and the action noise.
- The measurement runs on a CPU in a few seconds per checkpoint.

## Files

- `summary.csv`: one row per checkpoint with the quantities in the tables above.
- `figures/actor_gradient.png`: the figure above.
- `per_checkpoint/<run>_ep<episodes>.json`: everything the measurement records for one checkpoint.

The per-checkpoint files are written by `scripts/actor_gradient_diagnosis.py`, which needs the training script, a checkpoint and the run's saved episodes; `scripts/run_gradient_diagnosis.sh` runs it for the eleven checkpoints. Checkpoints and episodes are not in this repository. `python scripts/actor_gradient_table.py` rebuilds `summary.csv` and the figure from the per-checkpoint files.
