#ifndef GRID_H
#define GRID_H

#include <stdint.h>
#include "random.h"

/*
 * Gridworld environment.
 *
 * 5x5 grid, no obstacles. Agent and goal occupy single cells, both
 * randomized at episode start. Deterministic transitions; out-of-bounds
 * moves leave the agent in place.
 *
 * State and action encoding are designed to plug straight into the
 * world model network: 2D normalized position, 4D one-hot action.
 */

#define GRID_SIZE       5
#define GRID_N_ACTIONS  4
#define GRID_STATE_DIM  2
#define GRID_ACTION_DIM 4

#define ACTION_UP    0
#define ACTION_DOWN  1
#define ACTION_LEFT  2
#define ACTION_RIGHT 3

typedef struct {
    int agent_x, agent_y;
    int goal_x,  goal_y;
    int steps;
    int max_steps;
    int done;       /* 1 if agent reached goal, 0 otherwise */
} Grid;

/* Initialize a grid with a step limit. Does not place agent/goal — call
 * grid_reset for that. */
void grid_init(Grid *g, int max_steps);

/* Place agent and goal at random distinct cells. Resets step counter
 * and done flag. */
void grid_reset(Grid *g, RNG *rng);

/* Apply an action. Returns 1 if the agent reached the goal this step
 * (sets g->done = 1), 0 otherwise. Always increments g->steps. */
int grid_step(Grid *g, int action);

/* Write the agent's normalized (x, y) into out[0..1]. */
void grid_encode_state(const Grid *g, float *out);

/* Write the goal's normalized (x, y) into out[0..1]. Same encoding as
 * agent state — the planner uses this as the target the world model
 * should rollout toward. */
void grid_encode_goal(const Grid *g, float *out);

/* Write a one-hot action vector into out[0..3]. */
void grid_encode_action(int action, float *out);

/* Decode a continuous state vector back to integer cell coordinates.
 * Used by the planner when stepping the real environment after the
 * world model rolled out continuous predictions. Rounds to nearest cell
 * and clamps to grid bounds. */
void grid_decode_state(const float *state, int *x, int *y);

#endif /* GRID_H */
