/* planner.h - random shooting and CEM planners */
#ifndef PLANNER_H
#define PLANNER_H

#include <stddef.h>
#include "model.h"
#include "random.h"
#include "arena.h"

/* World model takes input (state_dim + n_actions, 1): state concatenated
 * with one-hot action. Output is (state_dim, 1) — predicted next state.
 * Both planners return the first action of the best sequence found. */

typedef struct {
    int n_samples;
    int horizon;
    int n_actions;
    size_t state_dim;
} RandomShootingConfig;

int plan_random(Model *world_model,
                const float *current_state,
                const float *goal_state,
                const RandomShootingConfig *cfg,
                Arena *scratch,
                RNG *rng);

typedef struct {
    int   n_samples;
    int   n_elites;       /* typically n_samples / 8 */
    int   n_iterations;
    int   horizon;
    int   n_actions;
    size_t state_dim;
    float smoothing;      /* alpha in [0, 1]; 0.7 reasonable default */
} CEMConfig;

int plan_cem(Model *world_model,
             const float *current_state,
             const float *goal_state,
             const CEMConfig *cfg,
             Arena *scratch,
             RNG *rng);

#endif
