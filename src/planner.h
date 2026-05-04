#ifndef PLANNER_H
#define PLANNER_H

#include <stddef.h>
#include "model.h"
#include "random.h"
#include "arena.h"

/*
 * Planners.
 *
 * Both planners take:
 *   - a trained world model (predicts next_state from concat(state, action))
 *   - the agent's current state (state_dim floats)
 *   - the goal state (state_dim floats)
 *   - configuration (samples, horizon, etc.)
 *
 * Both return: an integer action in [0, n_actions) — the first action of
 * the best action sequence found. The caller is responsible for executing
 * this action in the real environment, observing the result, and calling
 * the planner again with the new state (receding horizon / MPC).
 *
 * The world model is assumed to take input shape (state_dim + n_actions, 1)
 * — a state vector concatenated with a one-hot action vector — and produce
 * output shape (state_dim, 1). This matches what train_world.c builds.
 */

typedef struct {
    int n_samples;       /* number of action sequences to evaluate    */
    int horizon;         /* length of each sequence                   */
    int n_actions;       /* size of action space (one-hot dim)        */
    size_t state_dim;
} RandomShootingConfig;

/* Random-shooting planner. Samples N action sequences uniformly at random,
 * scores each by predicted final-state distance to goal, returns the first
 * action of the best sequence.
 *
 * scratch is used for temporary buffers (sampled actions, predicted states).
 * scratch must have at least:
 *   n_samples * horizon * sizeof(int)            // sampled actions
 *   2 * state_dim * sizeof(float)                // pred + working state
 * Plus a few hundred bytes of slop. ~50 KB is comfortable for our scale.
 *
 * Returns the chosen action, or -1 on validation failure. */
int plan_random(Model *world_model,
                const float *current_state,
                const float *goal_state,
                const RandomShootingConfig *cfg,
                Arena *scratch,
                RNG *rng);

/* ----- CEM planner ------------------------------------------------------*/

typedef struct {
    int   n_samples;     /* sequences per CEM iteration                  */
    int   n_elites;      /* top-K to refit on (typically n_samples / 8)  */
    int   n_iterations;  /* CEM refinement iterations                    */
    int   horizon;
    int   n_actions;
    size_t state_dim;
    float smoothing;     /* alpha in [0, 1]; 0.7 is a reasonable default */
} CEMConfig;

/* Cross-entropy method planner.
 *
 * Maintains a per-timestep categorical distribution over actions. Each
 * iteration: sample n_samples sequences, score them, take top n_elites,
 * refit each timestep's distribution to the elite empirical frequencies
 * with smoothing.
 *
 * After all iterations, returns the action with highest probability at
 * timestep 0 of the final distribution.
 *
 * scratch usage scales with n_samples * horizon. ~100 KB is comfortable
 * for our config.
 *
 * Returns chosen action in [0, n_actions), or -1 on validation failure. */
int plan_cem(Model *world_model,
             const float *current_state,
             const float *goal_state,
             const CEMConfig *cfg,
             Arena *scratch,
             RNG *rng);

#endif /* PLANNER_H */
