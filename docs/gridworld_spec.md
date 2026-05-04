# Gridworld specification

## Environment

- 5×5 grid, no obstacles
- Agent and goal occupy single cells
- Each episode: random start, random goal (different from start)
- Deterministic transitions

## State representation

- 2-element float vector: `(x / 4.0, y / 4.0)`, both in [0, 1]
- Continuous-looking encoding of discrete positions
- Goal is encoded the same way; the planner needs the goal vector at inference time

## Action space

- 4 discrete actions: 0=up, 1=down, 2=left, 3=right
- One-hot encoded as a 4-element float vector for network input

## Transitions

```
up:    y -> max(y - 1, 0)
down:  y -> min(y + 1, 4)
left:  x -> max(x - 1, 0)
right: x -> min(x + 1, 4)
```

If the move would leave the grid, agent stays put.

## Episode structure

- Data collection: 50-step episodes, no early termination, agent keeps moving even after touching goal cell
- Evaluation: terminate on goal-reach OR step limit (50)

## World model network

- Input: `concat(state, action)` → 6-dim vector
- Architecture: 6 → 32 → 32 → 2, ReLU activations on hidden layers, no activation on output
- Loss: MSE against actual `next_state`
- ~1100 parameters

## Training data

- 10,000 transitions collected via random policy
- 9,000 train / 1,000 held-out test
- Adam optimizer, 30 epochs, batch size 32, lr 1e-3

## Validation gates

- Held-out test MSE < 0.01 (in normalized [0,1] coordinates)
- Rollout MSE at H=10 < 0.3
- Random-shooting planner success rate ≥ 70% over 100 evaluation episodes
- CEM planner success rate ≥ 90%

## Planner

Receding-horizon (MPC-style): replan every environment step, execute only first action.

**Random shooting:** sample N=64 sequences of length H=10, score by negative L2 distance from predicted final state to goal, return best first action.

**CEM:** maintain per-timestep categorical distribution `π[t][a]`. Initialize uniform. For I=4 iterations:
1. Sample N=64 sequences
2. Score via world-model rollout
3. Take top K=8 (top 12.5%)
4. Refit each `π[t]` to elite empirical frequencies
5. Smooth: `π = 0.3 * π_old + 0.7 * π_empirical`

Return action with highest probability at `π[0]` after final iteration.
