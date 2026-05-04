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

#include <stdlib.h>   /* qsort */

/* ----- Categorical sampling helpers -----------------------------------*/

/* Sample one action from a probability vector of length n.
 * Inverse-CDF method: walk the cumulative sum until u <= cum_prob.
 * Assumes the input is a valid probability distribution (sums to ~1.0). */
static int sample_categorical(const float *probs, int n, RNG *rng) {
    float u = rng_f32(rng);
    float cum = 0.0f;
    for (int i = 0; i < n; i++) {
        cum += probs[i];
        if (u <= cum) return i;
    }
    /* Float roundoff edge case: u was slightly above the total. Return
     * the last valid index. */
    return n - 1;
}

/* ----- Sort scaffolding -----------------------------------------------*/

/* (score, sequence_index) pair used for sorting candidates by score. */
typedef struct {
    float score;
    int   index;
} ScoredIndex;

/* qsort comparator: descending by score (best first). */
static int score_desc(const void *a, const void *b) {
    float sa = ((const ScoredIndex *)a)->score;
    float sb = ((const ScoredIndex *)b)->score;
    if (sa > sb) return -1;
    if (sa < sb) return  1;
    return 0;
}

/* ----- CEM ------------------------------------------------------------*/

int plan_cem(Model *world_model,
             const float *current_state,
             const float *goal_state,
             const CEMConfig *cfg,
             Arena *scratch,
             RNG *rng) {
    if (world_model == NULL || current_state == NULL || goal_state == NULL ||
        cfg == NULL || scratch == NULL || rng == NULL) {
        return -1;
    }
    if (cfg->n_samples <= 0 || cfg->n_elites <= 0 ||
        cfg->n_iterations <= 0 || cfg->horizon <= 0 ||
        cfg->n_actions <= 0) {
        return -1;
    }
    if (cfg->n_elites > cfg->n_samples) return -1;
    if (cfg->state_dim > 16) return -1;

    int H = cfg->horizon;
    int A = cfg->n_actions;
    int N = cfg->n_samples;
    int K = cfg->n_elites;
    float alpha = cfg->smoothing;

    /* Allocate buffers in scratch. */
    /* pi[t * A + a] = probability of action a at timestep t. */
    float *pi = (float *)arena_push(scratch, sizeof(float),
                                     (size_t)H * (size_t)A);
    /* actions[s * H + t] = action chosen at timestep t in sequence s. */
    int *actions = (int *)arena_push(scratch, sizeof(int),
                                      (size_t)N * (size_t)H);
    /* scored[s] = (score, s) for sorting. */
    ScoredIndex *scored = (ScoredIndex *)arena_push(scratch,
                                                     sizeof(ScoredIndex),
                                                     (size_t)N);
    if (pi == NULL || actions == NULL || scored == NULL) return -1;

    /* Initialize pi to uniform: 1/A everywhere. */
    float uniform = 1.0f / (float)A;
    for (int t = 0; t < H; t++) {
        for (int a = 0; a < A; a++) {
            pi[t * A + a] = uniform;
        }
    }

    float final_state[16];

    for (int iter = 0; iter < cfg->n_iterations; iter++) {
        /* --- Sample N action sequences from pi. --- */
        for (int s = 0; s < N; s++) {
            for (int t = 0; t < H; t++) {
                actions[s * H + t] =
                    sample_categorical(&pi[t * A], A, rng);
            }
        }

        /* --- Score every sequence by predicted distance to goal. --- */
        for (int s = 0; s < N; s++) {
            int *seq = actions + s * H;
            rollout(world_model, current_state, seq, H, A,
                    cfg->state_dim, final_state);
            float dist = l2_distance(final_state, goal_state, cfg->state_dim);
            scored[s].score = -dist;   /* higher = better */
            scored[s].index = s;
        }

        /* --- Sort, take top K elites. --- */
        qsort(scored, (size_t)N, sizeof(ScoredIndex), score_desc);

        /* --- Refit pi to elite empirical frequencies, with smoothing. --- */
        for (int t = 0; t < H; t++) {
            /* Count action frequencies among elites at timestep t. */
            int counts[16] = {0};   /* assume A <= 16 */
            if (A > 16) return -1;
            for (int e = 0; e < K; e++) {
                int seq_idx = scored[e].index;
                int chosen = actions[seq_idx * H + t];
                counts[chosen]++;
            }
            /* Empirical distribution: counts / K. Then mix with old pi:
             * pi_new = (1 - alpha) * pi_old + alpha * empirical. */
            for (int a = 0; a < A; a++) {
                float empirical = (float)counts[a] / (float)K;
                pi[t * A + a] = (1.0f - alpha) * pi[t * A + a]
                              + alpha * empirical;
            }
        }
    }

    /* --- Final action: argmax of pi[0]. ---
     * After all iterations, pi[0] should be peaked at the action that
     * dominated the elites. Argmax is the deterministic version of
     * sampling from the final distribution. */
    int best_action = 0;
    float best_prob = pi[0];
    for (int a = 1; a < A; a++) {
        if (pi[a] > best_prob) {
            best_prob = pi[a];
            best_action = a;
        }
    }
    return best_action;
}
