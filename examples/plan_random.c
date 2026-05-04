/*
 * Random-shooting planner evaluation.
 *
 * Loads the trained world model from data/world_model.bin, then runs
 * many evaluation episodes:
 *   - random start cell, random goal cell (held-out from training)
 *   - at each step, call plan_random to choose an action
 *   - apply the action to the real environment, observe new state
 *   - repeat until goal reached or step limit hit
 *
 * Reports:
 *   - success rate (fraction of episodes that reached goal)
 *   - average steps to goal (over successful episodes)
 *
 * Validation gate: success rate >= 70% over 100 episodes.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/arena.h"
#include "../src/random.h"
#include "../src/mat.h"
#include "../src/tensor.h"
#include "../src/ops.h"
#include "../src/model.h"
#include "../src/save_load.h"
#include "../src/grid.h"
#include "../src/planner.h"

#define INPUT_DIM    (GRID_STATE_DIM + GRID_ACTION_DIM)
#define HIDDEN_DIM   32
#define OUTPUT_DIM   GRID_STATE_DIM

#define N_EPISODES   100
#define MAX_STEPS    50

#define N_SAMPLES    64
#define HORIZON      10

/* ----- Build the same network architecture as train_world.c -----------*/

typedef struct {
    Model *model;
} WorldNet;

static WorldNet build_network(Arena *a) {
    WorldNet net = {0};
    Model *m = model_create(a);
    net.model = m;

    Tensor *x = tensor_input(a, INPUT_DIM, 1);
    Tensor *y = tensor_input(a, OUTPUT_DIM, 1);

    Tensor *W0 = tensor_param(a, HIDDEN_DIM, INPUT_DIM);
    Tensor *b0 = tensor_param(a, HIDDEN_DIM, 1);
    Tensor *W1 = tensor_param(a, HIDDEN_DIM, HIDDEN_DIM);
    Tensor *b1 = tensor_param(a, HIDDEN_DIM, 1);
    Tensor *W2 = tensor_param(a, OUTPUT_DIM, HIDDEN_DIM);
    Tensor *b2 = tensor_param(a, OUTPUT_DIM, 1);

    Tensor *t0a = tensor_matmul(a, W0, x);
    Tensor *t0b = tensor_add(a, t0a, b0);
    Tensor *h1  = tensor_relu(a, t0b);
    Tensor *t1a = tensor_matmul(a, W1, h1);
    Tensor *t1b = tensor_add(a, t1a, b1);
    Tensor *h2  = tensor_relu(a, t1b);
    Tensor *t2a = tensor_matmul(a, W2, h2);
    Tensor *out = tensor_add(a, t2a, b2);

    /* MSE cost so model_compile sees the cost program; we won't use it
     * for inference, but model_compile requires output and cost set. */
    Tensor *cost = tensor_mse(a, y, out);

    model_set_input(m, x);
    model_set_output(m, out);
    model_set_desired_output(m, y);
    model_set_cost(m, cost);
    model_compile(m);
    return net;
}

/* ----- Main ------------------------------------------------------------*/

int main(void) {
    printf("random-shooting planner evaluation\n");
    printf("==================================\n\n");

    Arena model_arena;
    arena_create(&model_arena, 16 * 1024 * 1024);
    Arena scratch_arena;
    arena_create(&scratch_arena, 4 * 1024 * 1024);

    /* Build the architecture, then load saved weights. The architecture
     * must match exactly what was saved by train_world.c. */
    WorldNet net = build_network(&model_arena);
    if (net.model == NULL) {
        fprintf(stderr, "build_network failed\n");
        return 1;
    }

    if (!model_load(net.model, "data/world_model.bin")) {
        fprintf(stderr, "model_load failed (did you run train_world first?)\n");
        return 1;
    }
    printf("loaded world model (%zu params)\n\n", net.model->n_params);

    RNG rng;
    rng_seed(&rng, 7777);   /* fixed seed: deterministic eval */

    RandomShootingConfig cfg = {
        .n_samples = N_SAMPLES,
        .horizon   = HORIZON,
        .n_actions = GRID_N_ACTIONS,
        .state_dim = GRID_STATE_DIM,
    };

    int n_successes = 0;
    long total_steps_to_goal = 0;
    int  failures_first_5[5] = {-1, -1, -1, -1, -1};   /* track for diagnostic */
    int  n_recorded_failures = 0;

    printf("running %d episodes (max %d steps each)...\n", N_EPISODES, MAX_STEPS);

    for (int ep = 0; ep < N_EPISODES; ep++) {
        Grid g;
        grid_init(&g, MAX_STEPS);
        grid_reset(&g, &rng);

        /* Encode goal once; it's fixed for the episode. */
        float goal[GRID_STATE_DIM];
        grid_encode_goal(&g, goal);

        int reached = 0;
        for (int step = 0; step < MAX_STEPS; step++) {
            float current[GRID_STATE_DIM];
            grid_encode_state(&g, current);

            /* Reset scratch arena per planning call. The planner allocates
             * a temporary actions buffer; we don't want it to grow without
             * bound across many episodes. */
            arena_reset(&scratch_arena);

            int action = plan_random(net.model, current, goal, &cfg,
                                      &scratch_arena, &rng);
            if (action < 0) {
                fprintf(stderr, "plan_random returned error at ep %d\n", ep);
                return 1;
            }

            if (grid_step(&g, action)) {
                reached = 1;
                total_steps_to_goal += g.steps;
                break;
            }
        }

        if (reached) {
            n_successes++;
        } else if (n_recorded_failures < 5) {
            failures_first_5[n_recorded_failures++] = ep;
        }
    }

    float success_rate = (float)n_successes / (float)N_EPISODES;
    float avg_steps = n_successes > 0
        ? (float)total_steps_to_goal / (float)n_successes
        : 0.0f;

    printf("\nresults:\n");
    printf("  successes:           %d / %d  (%.1f%%)\n",
           n_successes, N_EPISODES, success_rate * 100.0f);
    printf("  avg steps (success): %.1f\n", (double)avg_steps);

    if (n_recorded_failures > 0) {
        printf("  first failed episodes:");
        for (int i = 0; i < n_recorded_failures; i++) {
            printf(" %d", failures_first_5[i]);
        }
        printf("\n");
    }

    int passed = success_rate >= 0.70f;
    printf("\n%s\n", passed
        ? "PASS — random-shooting planner validated"
        : "FAIL — success rate below 70% threshold");

    arena_destroy(&model_arena);
    arena_destroy(&scratch_arena);
    return passed ? 0 : 1;
}
