/*
 * CEM planner evaluation.
 *
 * Same setup as plan_random.c but uses the cross-entropy method planner.
 * Direct comparison: reports success rate and avg steps for the same
 * evaluation seed and gridworld, so any difference is attributable to
 * the planner.
 *
 * Validation gate: success rate >= 90%.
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
#define N_ELITES     8
#define N_ITERS      4
#define HORIZON      10
#define SMOOTHING    0.7f

/* Same architecture as train_world.c and plan_random.c. */
typedef struct { Model *model; } WorldNet;

static WorldNet build_network(Arena *a) {
    WorldNet net = {0};
    Model *m = model_create(a);
    net.model = m;

    Tensor *x  = tensor_input(a, INPUT_DIM, 1);
    Tensor *y  = tensor_input(a, OUTPUT_DIM, 1);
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
    Tensor *cost = tensor_mse(a, y, out);

    model_set_input(m, x);
    model_set_output(m, out);
    model_set_desired_output(m, y);
    model_set_cost(m, cost);
    model_compile(m);
    return net;
}

int main(void) {
    printf("CEM planner evaluation\n");
    printf("======================\n\n");

    Arena model_arena, scratch_arena;
    arena_create(&model_arena, 16 * 1024 * 1024);
    arena_create(&scratch_arena, 4 * 1024 * 1024);

    WorldNet net = build_network(&model_arena);
    if (!model_load(net.model, "data/world_model.bin")) {
        fprintf(stderr, "model_load failed\n");
        return 1;
    }
    printf("loaded world model\n\n");

    /* Critical: same RNG seed as plan_random.c so the episodes are
     * identical. Any difference in success rate is then attributable to
     * the planner, not the evaluation distribution. */
    RNG rng;
    rng_seed(&rng, 7777);

    CEMConfig cfg = {
        .n_samples    = N_SAMPLES,
        .n_elites     = N_ELITES,
        .n_iterations = N_ITERS,
        .horizon      = HORIZON,
        .n_actions    = GRID_N_ACTIONS,
        .state_dim    = GRID_STATE_DIM,
        .smoothing    = SMOOTHING,
    };

    int n_successes = 0;
    long total_steps_to_goal = 0;

    printf("config: N=%d K=%d iters=%d H=%d alpha=%.2f\n",
           N_SAMPLES, N_ELITES, N_ITERS, HORIZON, (double)SMOOTHING);
    printf("running %d episodes (max %d steps each)...\n\n",
           N_EPISODES, MAX_STEPS);

    for (int ep = 0; ep < N_EPISODES; ep++) {
        Grid g;
        grid_init(&g, MAX_STEPS);
        grid_reset(&g, &rng);

        float goal[GRID_STATE_DIM];
        grid_encode_goal(&g, goal);

        int reached = 0;
        for (int step = 0; step < MAX_STEPS; step++) {
            float current[GRID_STATE_DIM];
            grid_encode_state(&g, current);
            arena_reset(&scratch_arena);

            int action = plan_cem(net.model, current, goal, &cfg,
                                   &scratch_arena, &rng);
            if (action < 0) {
                fprintf(stderr, "plan_cem returned error at ep %d\n", ep);
                return 1;
            }
            if (grid_step(&g, action)) {
                reached = 1;
                total_steps_to_goal += g.steps;
                break;
            }
        }
        if (reached) n_successes++;
    }

    float success_rate = (float)n_successes / (float)N_EPISODES;
    float avg_steps = n_successes > 0
        ? (float)total_steps_to_goal / (float)n_successes
        : 0.0f;

    printf("\nresults:\n");
    printf("  successes:           %d / %d  (%.1f%%)\n",
           n_successes, N_EPISODES, success_rate * 100.0f);
    printf("  avg steps (success): %.1f\n", (double)avg_steps);

    int passed = success_rate >= 0.90f;
    printf("\n%s\n", passed
        ? "PASS — CEM planner validated"
        : "FAIL — success rate below 90% threshold");

    arena_destroy(&model_arena);
    arena_destroy(&scratch_arena);
    return passed ? 0 : 1;
}
