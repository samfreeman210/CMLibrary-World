/* planner.c - random shooting and CEM */
#include "planner.h"

#include <math.h>
#include <string.h>
#include "mat.h"
#include "tensor.h"

/* Roll out one action sequence through the world model.
 * Writes (state, one_hot(action)) into wm->input each step. */
static void rollout(Model *wm,
                    const float *current_state,
                    const int *actions,
                    int horizon,
                    int n_actions,
                    size_t state_dim,
                    float *out_final_state) {
    float state[16];
    if (state_dim > 16) return;
    memcpy(state, current_state, state_dim * sizeof(float));

    float *input_data = wm->input->value.data;

    for (int t = 0; t < horizon; t++) {
        for (size_t i = 0; i < state_dim; i++) {
            input_data[i] = state[i];
        }
        for (int a = 0; a < n_actions; a++) {
            input_data[state_dim + (size_t)a] = (a == actions[t]) ? 1.0f : 0.0f;
        }

        program_forward(wm->forward_prog);

        for (size_t i = 0; i < state_dim; i++) {
            state[i] = MAT_AT(wm->output->value, i, 0);
        }
    }

    memcpy(out_final_state, state, state_dim * sizeof(float));
}

static float l2_distance(const float *a, const float *b, size_t dim) {
    float sum = 0.0f;
    for (size_t i = 0; i < dim; i++) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sqrtf(sum);
}

/* ----- random shooting --------------------------------------------------*/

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

    int *actions = (int *)arena_push(scratch, sizeof(int),
                                      (size_t)cfg->n_samples * cfg->horizon);
    if (actions == NULL) return -1;

    for (int i = 0; i < cfg->n_samples * cfg->horizon; i++) {
        actions[i] = (int)(rng_u32(rng) % (uint32_t)cfg->n_actions);
    }

    float final_state[16];
    if (cfg->state_dim > 16) return -1;

    int   best_first_action = 0;
    float best_score = -1e30f;   /* score = -distance */

    for (int s = 0; s < cfg->n_samples; s++) {
        int *seq = actions + s * cfg->horizon;
        rollout(world_model, current_state, seq, cfg->horizon,
                cfg->n_actions, cfg->state_dim, final_state);

        float dist = l2_distance(final_state, goal_state, cfg->state_dim);
        float score = -dist;

        if (score > best_score) {
            best_score = score;
            best_first_action = seq[0];
        }
    }

    return best_first_action;
}

#include <stdlib.h>

/* inverse-CDF sample from a probability vector */
static int sample_categorical(const float *probs, int n, RNG *rng) {
    float u = rng_f32(rng);
    float cum = 0.0f;
    for (int i = 0; i < n; i++) {
        cum += probs[i];
        if (u <= cum) return i;
    }
    return n - 1;
}

typedef struct {
    float score;
    int   index;
} ScoredIndex;

static int score_desc(const void *a, const void *b) {
    float sa = ((const ScoredIndex *)a)->score;
    float sb = ((const ScoredIndex *)b)->score;
    if (sa > sb) return -1;
    if (sa < sb) return  1;
    return 0;
}

/* ----- CEM --------------------------------------------------------------*/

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

    /* pi[t*A + a] = P(action=a | timestep t) */
    float *pi = (float *)arena_push(scratch, sizeof(float),
                                     (size_t)H * (size_t)A);
    /* actions[s*H + t] */
    int *actions = (int *)arena_push(scratch, sizeof(int),
                                      (size_t)N * (size_t)H);
    ScoredIndex *scored = (ScoredIndex *)arena_push(scratch,
                                                     sizeof(ScoredIndex),
                                                     (size_t)N);
    if (pi == NULL || actions == NULL || scored == NULL) return -1;

    float uniform = 1.0f / (float)A;
    for (int t = 0; t < H; t++) {
        for (int a = 0; a < A; a++) {
            pi[t * A + a] = uniform;
        }
    }

    float final_state[16];

    for (int iter = 0; iter < cfg->n_iterations; iter++) {
        for (int s = 0; s < N; s++) {
            for (int t = 0; t < H; t++) {
                actions[s * H + t] =
                    sample_categorical(&pi[t * A], A, rng);
            }
        }

        for (int s = 0; s < N; s++) {
            int *seq = actions + s * H;
            rollout(world_model, current_state, seq, H, A,
                    cfg->state_dim, final_state);
            float dist = l2_distance(final_state, goal_state, cfg->state_dim);
            scored[s].score = -dist;
            scored[s].index = s;
        }

        qsort(scored, (size_t)N, sizeof(ScoredIndex), score_desc);

        /* refit pi to elite frequencies, smoothed against previous pi */
        for (int t = 0; t < H; t++) {
            int counts[16] = {0};
            if (A > 16) return -1;
            for (int e = 0; e < K; e++) {
                int seq_idx = scored[e].index;
                int chosen = actions[seq_idx * H + t];
                counts[chosen]++;
            }
            for (int a = 0; a < A; a++) {
                float empirical = (float)counts[a] / (float)K;
                pi[t * A + a] = (1.0f - alpha) * pi[t * A + a]
                              + alpha * empirical;
            }
        }
    }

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
