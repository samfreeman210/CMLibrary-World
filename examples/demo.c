/*
 * Full pipeline demo.
 *
 * Runs the complete world-model agent end to end:
 *   1. Collect transitions via random policy in gridworld
 *   2. Train a world model to predict next_state from (state, action)
 *   3. Evaluate two planners on identical episodes:
 *        - random shooting (baseline)
 *        - cross-entropy method (CEM)
 *   4. Print comparison
 *
 * If artifacts already exist on disk, we reuse them. Pass --fresh to force
 * regeneration. This makes the demo fast to re-run while still being a
 * complete cold-start pipeline.
 *
 * Usage:
 *   ./build/demo              # use cached artifacts if present
 *   ./build/demo --fresh      # regenerate everything
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "../src/arena.h"
#include "../src/random.h"
#include "../src/mat.h"
#include "../src/tensor.h"
#include "../src/ops.h"
#include "../src/model.h"
#include "../src/train.h"
#include "../src/save_load.h"
#include "../src/grid.h"
#include "../src/replay.h"
#include "../src/planner.h"

/* Architecture (must match across all programs touching the world model). */
#define INPUT_DIM    (GRID_STATE_DIM + GRID_ACTION_DIM)
#define HIDDEN_DIM   32
#define OUTPUT_DIM   GRID_STATE_DIM

/* Data + training. */
#define N_TRANSITIONS  10000
#define EPISODE_LEN    50
#define N_TRAIN        9000
#define N_TEST         (N_TRANSITIONS - N_TRAIN)

/* Evaluation. */
#define N_EVAL_EPISODES 100
#define MAX_EVAL_STEPS  50

/* Planner config. Same for both planners so the comparison is fair. */
#define N_SAMPLES   64
#define HORIZON     10
#define N_ELITES    8
#define N_ITERS     4
#define SMOOTHING   0.7f

/* File paths. */
#define TRANSITIONS_PATH "data/transitions.bin"
#define MODEL_PATH       "data/world_model.bin"

/* ----- Utility: file existence ------------------------------------------*/

static int file_exists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) return 0;
    fclose(f);
    return 1;
}

/* ----- Network construction (shared across train and eval) --------------*/

static Model *build_world_model(Arena *a, RNG *rng, int initialize) {
    Model *m = model_create(a);

    Tensor *x  = tensor_input(a, INPUT_DIM, 1);
    Tensor *y  = tensor_input(a, OUTPUT_DIM, 1);
    Tensor *W0 = tensor_param(a, HIDDEN_DIM, INPUT_DIM);
    Tensor *b0 = tensor_param(a, HIDDEN_DIM, 1);
    Tensor *W1 = tensor_param(a, HIDDEN_DIM, HIDDEN_DIM);
    Tensor *b1 = tensor_param(a, HIDDEN_DIM, 1);
    Tensor *W2 = tensor_param(a, OUTPUT_DIM, HIDDEN_DIM);
    Tensor *b2 = tensor_param(a, OUTPUT_DIM, 1);

    if (initialize) {
        /* He initialization for ReLU layers. */
        float r0 = sqrtf(6.0f / (float)INPUT_DIM);
        float r1 = sqrtf(6.0f / (float)HIDDEN_DIM);
        float r2 = sqrtf(6.0f / (float)HIDDEN_DIM);
        mat_fill_rand(W0->value, rng, -r0, r0);
        mat_fill_rand(W1->value, rng, -r1, r1);
        mat_fill_rand(W2->value, rng, -r2, r2);
        /* Biases stay at zero (arena init). */
    }
    /* When loading from disk, we don't initialize — model_load overwrites
     * everything anyway. */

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
    if (!model_compile(m)) return NULL;
    return m;
}

/* ----- Stage 1: data collection -----------------------------------------*/

static int collect_data(Arena *arena, RNG *rng) {
    Replay buffer;
    if (!replay_create(&buffer, arena, N_TRANSITIONS, GRID_STATE_DIM)) {
        fprintf(stderr, "  replay_create failed\n");
        return 0;
    }

    Grid g;
    grid_init(&g, EPISODE_LEN);
    int n_episodes = N_TRANSITIONS / EPISODE_LEN;

    for (int ep = 0; ep < n_episodes; ep++) {
        grid_reset(&g, rng);
        for (int step = 0; step < EPISODE_LEN; step++) {
            float s[GRID_STATE_DIM], ns[GRID_STATE_DIM];
            grid_encode_state(&g, s);
            int a = (int)(rng_u32(rng) % GRID_N_ACTIONS);
            grid_step(&g, a);
            grid_encode_state(&g, ns);
            replay_push(&buffer, s, a, ns);
        }
    }

    if (!replay_save(&buffer, TRANSITIONS_PATH)) {
        fprintf(stderr, "  replay_save failed\n");
        return 0;
    }
    printf("  collected %zu transitions\n", buffer.size);
    return 1;
}

/* ----- Stage 2: training ------------------------------------------------*/

static void encode_dataset(const Replay *r, size_t start, size_t n,
                           float *inputs, float *targets) {
    for (size_t i = 0; i < n; i++) {
        float s[GRID_STATE_DIM], ns[GRID_STATE_DIM];
        int action;
        replay_get(r, start + i, s, &action, ns);

        float *in = inputs + i * INPUT_DIM;
        in[0] = s[0]; in[1] = s[1];
        for (int a = 0; a < GRID_N_ACTIONS; a++) {
            in[GRID_STATE_DIM + a] = (a == action) ? 1.0f : 0.0f;
        }
        float *tgt = targets + i * OUTPUT_DIM;
        tgt[0] = ns[0]; tgt[1] = ns[1];
    }
}

static int train_model(Arena *model_arena, Arena *scratch_arena,
                        Arena *data_arena, RNG *rng) {
    /* Load the just-collected transitions. */
    Replay buffer;
    if (!replay_create(&buffer, data_arena, N_TRANSITIONS, GRID_STATE_DIM)) {
        fprintf(stderr, "  replay_create failed\n");
        return 0;
    }
    if (!replay_load(&buffer, TRANSITIONS_PATH)) {
        fprintf(stderr, "  replay_load failed\n");
        return 0;
    }

    /* Encode train + test sets. Heap-allocated; lifetime is this function. */
    float *train_in  = malloc(sizeof(float) * N_TRAIN * INPUT_DIM);
    float *train_tgt = malloc(sizeof(float) * N_TRAIN * OUTPUT_DIM);
    float *test_in   = malloc(sizeof(float) * N_TEST  * INPUT_DIM);
    float *test_tgt  = malloc(sizeof(float) * N_TEST  * OUTPUT_DIM);
    if (!train_in || !train_tgt || !test_in || !test_tgt) {
        fprintf(stderr, "  malloc failed\n");
        return 0;
    }
    encode_dataset(&buffer, 0,       N_TRAIN, train_in, train_tgt);
    encode_dataset(&buffer, N_TRAIN, N_TEST,  test_in,  test_tgt);

    /* Build + initialize. */
    Model *m = build_world_model(model_arena, rng, /*initialize=*/1);
    if (m == NULL) { fprintf(stderr, "  build failed\n"); return 0; }

    Dataset ds = {
        .inputs = train_in, .targets = train_tgt,
        .n_examples = N_TRAIN,
        .input_size = INPUT_DIM, .target_size = OUTPUT_DIM,
    };
    AdamConfig cfg = {
        .epochs = 30, .batch_size = 32,
        .learning_rate = 1e-3f,
        .beta1 = 0.9f, .beta2 = 0.999f, .epsilon = 1e-8f,
        .verbose = 0,    /* quiet during demo run; per-epoch loss isn't needed */
    };

    printf("  training (Adam, 30 epochs)...");
    fflush(stdout);
    float final_loss = train_adam(m, &ds, &cfg, scratch_arena, rng);
    if (final_loss < 0) {
        fprintf(stderr, " failed\n");
        return 0;
    }
    printf(" final loss = %.6f\n", (double)final_loss);

    /* Evaluate test MSE for the report. */
    float test_sum = 0.0f;
    for (size_t i = 0; i < N_TEST; i++) {
        memcpy(m->input->value.data,          test_in  + i * INPUT_DIM,
               INPUT_DIM * sizeof(float));
        memcpy(m->desired_output->value.data, test_tgt + i * OUTPUT_DIM,
               OUTPUT_DIM * sizeof(float));
        program_forward(m->cost_prog);
        Tensor *cost = m->cost_prog->tensors[m->cost_prog->size - 1];
        test_sum += mat_sum(cost->value);
    }
    float test_mse = test_sum / (float)(N_TEST * OUTPUT_DIM);
    printf("  test MSE: %.6f\n", (double)test_mse);

    if (!model_save(m, MODEL_PATH)) {
        fprintf(stderr, "  model_save failed\n");
        return 0;
    }

    free(train_in); free(train_tgt); free(test_in); free(test_tgt);
    return 1;
}

/* ----- Stage 3: evaluation ----------------------------------------------*/

typedef struct {
    int   n_successes;
    float success_rate;
    float avg_steps_to_goal;
} EvalResult;

/* Run N_EVAL_EPISODES with the given planner and return aggregate stats.
 * planner_kind: 0 = random shooting, 1 = CEM.
 * Uses fixed RNG seed so both planners see identical episodes. */
static EvalResult evaluate_planner(Model *world_model, int planner_kind,
                                    Arena *scratch_arena, RNG *rng) {
    EvalResult r = {0};
    long total_steps = 0;

    RandomShootingConfig rs_cfg = {
        .n_samples = N_SAMPLES, .horizon = HORIZON,
        .n_actions = GRID_N_ACTIONS, .state_dim = GRID_STATE_DIM,
    };
    CEMConfig cem_cfg = {
        .n_samples = N_SAMPLES, .n_elites = N_ELITES,
        .n_iterations = N_ITERS, .horizon = HORIZON,
        .n_actions = GRID_N_ACTIONS, .state_dim = GRID_STATE_DIM,
        .smoothing = SMOOTHING,
    };

    for (int ep = 0; ep < N_EVAL_EPISODES; ep++) {
        Grid g;
        grid_init(&g, MAX_EVAL_STEPS);
        grid_reset(&g, rng);

        float goal[GRID_STATE_DIM];
        grid_encode_goal(&g, goal);

        int reached = 0;
        for (int step = 0; step < MAX_EVAL_STEPS; step++) {
            float current[GRID_STATE_DIM];
            grid_encode_state(&g, current);
            arena_reset(scratch_arena);

            int action = (planner_kind == 0)
                ? plan_random(world_model, current, goal, &rs_cfg, scratch_arena, rng)
                : plan_cem   (world_model, current, goal, &cem_cfg, scratch_arena, rng);
            if (action < 0) {
                fprintf(stderr, "  planner returned error at ep %d\n", ep);
                return r;
            }
            if (grid_step(&g, action)) {
                reached = 1;
                total_steps += g.steps;
                break;
            }
        }
        if (reached) r.n_successes++;
    }

    r.success_rate = (float)r.n_successes / (float)N_EVAL_EPISODES;
    r.avg_steps_to_goal = r.n_successes > 0
        ? (float)total_steps / (float)r.n_successes
        : 0.0f;
    return r;
}

/* ----- Main -------------------------------------------------------------*/

int main(int argc, char **argv) {
    int force_fresh = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--fresh") == 0) force_fresh = 1;
    }

    printf("=========================================\n");
    printf(" world-model agent: full pipeline demo\n");
    printf("=========================================\n\n");

    /* Three arenas for clean lifetime separation. */
    Arena model_arena, scratch_arena, data_arena;
    if (!arena_create(&model_arena,   16 * 1024 * 1024)) return 1;
    if (!arena_create(&scratch_arena,  4 * 1024 * 1024)) return 1;
    if (!arena_create(&data_arena,     4 * 1024 * 1024)) return 1;

    /* Stage 1: data collection. */
    printf("[1/4] data collection\n");
    if (force_fresh || !file_exists(TRANSITIONS_PATH)) {
        RNG collect_rng;
        rng_seed(&collect_rng, 12345);
        if (!collect_data(&data_arena, &collect_rng)) return 1;
        arena_reset(&data_arena);
    } else {
        printf("  reusing %s (pass --fresh to regenerate)\n", TRANSITIONS_PATH);
    }
    printf("\n");

    /* Stage 2: training. */
    printf("[2/4] world model training\n");
    if (force_fresh || !file_exists(MODEL_PATH)) {
        RNG train_rng;
        rng_seed(&train_rng, 4242);
        if (!train_model(&model_arena, &scratch_arena, &data_arena, &train_rng))
            return 1;
        /* model_arena now holds the trained model — but we'll rebuild and
         * reload from disk for the eval stage so the build path is the
         * same whether we trained fresh or not. Reset model_arena. */
        arena_reset(&model_arena);
        arena_reset(&scratch_arena);
        arena_reset(&data_arena);
    } else {
        printf("  reusing %s (pass --fresh to regenerate)\n", MODEL_PATH);
    }
    printf("\n");

    /* Build the network architecture and load trained weights. */
    Model *world_model = build_world_model(&model_arena, NULL, /*initialize=*/0);
    if (world_model == NULL) {
        fprintf(stderr, "build_world_model failed\n");
        return 1;
    }
    if (!model_load(world_model, MODEL_PATH)) {
        fprintf(stderr, "model_load failed\n");
        return 1;
    }

    /* Stage 3: evaluation — random shooting. */
    printf("[3/4] evaluation: random-shooting planner\n");
    RNG eval_rng;
    rng_seed(&eval_rng, 7777);  /* fixed seed so both planners see same episodes */
    EvalResult rs = evaluate_planner(world_model, 0, &scratch_arena, &eval_rng);
    printf("  success: %d/%d (%.1f%%)   avg steps: %.1f\n\n",
           rs.n_successes, N_EVAL_EPISODES, (double)rs.success_rate * 100.0,
           (double)rs.avg_steps_to_goal);

    /* Stage 4: evaluation — CEM. Re-seed to get the same episodes. */
    printf("[4/4] evaluation: CEM planner\n");
    rng_seed(&eval_rng, 7777);
    EvalResult cem = evaluate_planner(world_model, 1, &scratch_arena, &eval_rng);
    printf("  success: %d/%d (%.1f%%)   avg steps: %.1f\n\n",
           cem.n_successes, N_EVAL_EPISODES, (double)cem.success_rate * 100.0,
           (double)cem.avg_steps_to_goal);

    /* ----- Final comparison ----- */
    printf("=========================================\n");
    printf(" planner comparison (same episodes)\n");
    printf("=========================================\n");
    printf("                  | success |  avg steps\n");
    printf("  ----------------|---------|-----------\n");
    printf("  random shooting | %5.1f%%  | %8.1f\n",
           (double)rs.success_rate * 100.0, (double)rs.avg_steps_to_goal);
    printf("  CEM             | %5.1f%%  | %8.1f\n",
           (double)cem.success_rate * 100.0, (double)cem.avg_steps_to_goal);
    printf("\n");
    printf("CEM advantage: +%.1f%% success, %.1f fewer steps on average\n",
           (double)(cem.success_rate - rs.success_rate) * 100.0,
           (double)(rs.avg_steps_to_goal - cem.avg_steps_to_goal));

    arena_destroy(&model_arena);
    arena_destroy(&scratch_arena);
    arena_destroy(&data_arena);
    return 0;
}
