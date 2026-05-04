#include "planner.h"

#include <math.h>
#include <string.h>
#include "mat.h"
#include "tensor.h"

/* ----- Shared helpers ---------------------------------------------------*/

/* Roll out a single action sequence through the world model.
 * Starting from current_state, predict each next_state by feeding
 * (state, one_hot(action)) into the network. Returns the predicted final
 * state via out_final_state.
 *
 * The world model's input tensor is sized (state_dim + n_actions, 1).
 * We write into it directly. */
static void rollout(Model *wm,
                    const float *current_state,
                    const int *actions,
                    int horizon,
                    int n_actions,
                    size_t state_dim,
                    float *out_final_state) {
    /* Working state copy: starts as current_state, gets overwritten with
     * each prediction. */
    float state[16];   /* generous stack scratch; state_dim is always 2 here */
    if (state_dim > 16) return;  /* defensive: spec says state_dim is small */
    memcpy(state, current_state, state_dim * sizeof(float));

    float *input_data = wm->input->value.data;

    for (int t = 0; t < horizon; t++) {
        /* Build network input: (state, one_hot(action)). */
        for (size_t i = 0; i < state_dim; i++) {
            input_data[i] = state[i];
        }
        for (int a = 0; a < n_actions; a++) {
            input_data[state_dim + (size_t)a] = (a == actions[t]) ? 1.0f : 0.0f;
        }

        program_forward(wm->forward_prog);

        /* Copy predicted next_state out as the new current state for next iter. */
        for (size_t i = 0; i < state_dim; i++) {
            state[i] = MAT_AT(wm->output->value, i, 0);
        }
    }

    memcpy(out_final_state, state, state_dim * sizeof(float));
}

/* L2 distance between two same-dim float vectors. */
static float l2_distance(const float *a, const float *b, size_t dim) {
    float sum = 0.0f;
    for (size_t i = 0; i < dim; i++) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sqrtf(sum);
}

/* ----- Random shooting --------------------------------------------------*/

int plan_random(Model *world_model,
                const float *current_state,
                const float *goal_state,
                const RandomShootingConfig *cfg,
                Arena *scratch,
                RNG *rng) {
    if (world_model == NULL || current_state == NULL || goal_state == NULL ||
        cfg == NULL || scratch == NULL || rng == NULL) {
        return -1;
    }
    if (cfg->n_samples <= 0 || cfg->horizon <= 0 || cfg->n_actions <= 0) {
        return -1;
    }

    /* Allocate sampled-actions buffer in scratch. */
    int *actions = (int *)arena_push(scratch, sizeof(int),
                                      (size_t)cfg->n_samples * cfg->horizon);
    if (actions == NULL) return -1;

    /* Sample all sequences uniformly at random. Doing this up front rather
     * than interleaved with rollouts is cleaner and lets the rollout loop
     * be entirely deterministic given the actions array. */
    for (int i = 0; i < cfg->n_samples * cfg->horizon; i++) {
        actions[i] = (int)(rng_u32(rng) % (uint32_t)cfg->n_actions);
    }

    /* Score each sequence. Track the best by predicted distance to goal. */
    float final_state[16];   /* state_dim is small */
    if (cfg->state_dim > 16) return -1;

    int   best_first_action = 0;
    float best_score = -1e30f;   /* score = -distance, so higher is better */

    for (int s = 0; s < cfg->n_samples; s++) {
        int *seq = actions + s * cfg->horizon;
        rollout(world_model, current_state, seq, cfg->horizon,
                cfg->n_actions, cfg->state_dim, final_state);

        float dist = l2_distance(final_state, goal_state, cfg->state_dim);
        float score = -dist;   /* higher = better */

        if (score > best_score) {
            best_score = score;
            best_first_action = seq[0];
        }
    }

    return best_first_action;
}
