/* grid.c - 5x5 gridworld */
#include "grid.h"

#include <math.h>
#include <stddef.h>

void grid_init(Grid *g, int max_steps) {
    if (g == NULL) return;
    g->agent_x = 0;
    g->agent_y = 0;
    g->goal_x  = 0;
    g->goal_y  = 0;
    g->steps   = 0;
    g->max_steps = max_steps;
    g->done    = 0;
}

void grid_reset(Grid *g, RNG *rng) {
    if (g == NULL || rng == NULL) return;

    g->agent_x = (int)(rng_u32(rng) % GRID_SIZE);
    g->agent_y = (int)(rng_u32(rng) % GRID_SIZE);

    /* rejection sample goal until distinct from agent */
    do {
        g->goal_x = (int)(rng_u32(rng) % GRID_SIZE);
        g->goal_y = (int)(rng_u32(rng) % GRID_SIZE);
    } while (g->goal_x == g->agent_x && g->goal_y == g->agent_y);

    g->steps = 0;
    g->done  = 0;
}

int grid_step(Grid *g, int action) {
    if (g == NULL) return 0;

    switch (action) {
        case ACTION_UP:    if (g->agent_y > 0)             g->agent_y--; break;
        case ACTION_DOWN:  if (g->agent_y < GRID_SIZE - 1) g->agent_y++; break;
        case ACTION_LEFT:  if (g->agent_x > 0)             g->agent_x--; break;
        case ACTION_RIGHT: if (g->agent_x < GRID_SIZE - 1) g->agent_x++; break;
        default: break;
    }

    g->steps++;

    int reached = (g->agent_x == g->goal_x && g->agent_y == g->goal_y);
    if (reached) g->done = 1;
    return reached;
}

void grid_encode_state(const Grid *g, float *out) {
    if (g == NULL || out == NULL) return;
    /* {0..4} -> {0, 0.25, 0.5, 0.75, 1.0} */
    float scale = 1.0f / (float)(GRID_SIZE - 1);
    out[0] = (float)g->agent_x * scale;
    out[1] = (float)g->agent_y * scale;
}

void grid_encode_goal(const Grid *g, float *out) {
    if (g == NULL || out == NULL) return;
    float scale = 1.0f / (float)(GRID_SIZE - 1);
    out[0] = (float)g->goal_x * scale;
    out[1] = (float)g->goal_y * scale;
}

void grid_encode_action(int action, float *out) {
    if (out == NULL) return;
    for (int i = 0; i < GRID_N_ACTIONS; i++) out[i] = 0.0f;
    if (action >= 0 && action < GRID_N_ACTIONS) out[action] = 1.0f;
}

void grid_decode_state(const float *state, int *x, int *y) {
    if (state == NULL || x == NULL || y == NULL) return;

    float scale = (float)(GRID_SIZE - 1);
    int xi = (int)roundf(state[0] * scale);
    int yi = (int)roundf(state[1] * scale);

    if (xi < 0)              xi = 0;
    if (xi > GRID_SIZE - 1)  xi = GRID_SIZE - 1;
    if (yi < 0)              yi = 0;
    if (yi > GRID_SIZE - 1)  yi = GRID_SIZE - 1;

    *x = xi;
    *y = yi;
}
