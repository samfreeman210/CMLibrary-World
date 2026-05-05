/* grid.h - 5x5 gridworld environment */
#ifndef GRID_H
#define GRID_H

#include <stdint.h>
#include "random.h"

/* Deterministic transitions; out-of-bounds moves leave agent in place.
 * State and action encodings plug straight into the world model. */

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
    int done;
} Grid;

void grid_init(Grid *g, int max_steps);
void grid_reset(Grid *g, RNG *rng);

/* returns 1 if agent reached goal this step */
int  grid_step(Grid *g, int action);

void grid_encode_state(const Grid *g, float *out);
void grid_encode_goal(const Grid *g, float *out);
void grid_encode_action(int action, float *out);

/* round to nearest cell, clamp to grid bounds */
void grid_decode_state(const float *state, int *x, int *y);

#endif
