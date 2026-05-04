/*
 * World model training.
 *
 * Loads (state, action, next_state) transitions from data/transitions.bin,
 * trains a 6 -> 32 -> 32 -> 2 MLP to predict next_state from
 * concat(state, one_hot(action)), and reports:
 *   - final train MSE
 *   - held-out test MSE
 *   - rollout MSE at horizons H = 1, 2, 5, 10
 *
 * Validation gates (from gridworld_spec.md):
 *   - test MSE < 0.01 in normalized coords
 *   - rollout MSE at H=10 < 0.3
 *
 * Saves trained weights to data/world_model.bin.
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

#define INPUT_DIM    (GRID_STATE_DIM + GRID_ACTION_DIM)   /* 6 */
#define HIDDEN_DIM   32
#define OUTPUT_DIM   GRID_STATE_DIM                       /* 2 */
#define N_TRANSITIONS 10000
#define N_TRAIN       9000
#define N_TEST        (N_TRANSITIONS - N_TRAIN)
#define WEIGHTS_PATH  "data/world_model.bin"

/* ----- Network construction ---------------------------------------------*/

typedef struct {
    Model  *model;
    Tensor *W0, *b0, *W1, *b1, *W2, *b2;
} WorldNet;

static void he_init(Mat m, RNG *rng, size_t fan_in) {
    float r = sqrtf(6.0f / (float)fan_in);
    mat_fill_rand(m, rng, -r, r);
}

static WorldNet build_network(Arena *a, RNG *rng) {
    WorldNet net = {0};
    Model *m = model_create(a);
    net.model = m;

    Tensor *x = tensor_input(a, INPUT_DIM, 1);
    Tensor *y = tensor_input(a, OUTPUT_DIM, 1);

    net.W0 = tensor_param(a, HIDDEN_DIM, INPUT_DIM);
    net.b0 = tensor_param(a, HIDDEN_DIM, 1);
    net.W1 = tensor_param(a, HIDDEN_DIM, HIDDEN_DIM);
    net.b1 = tensor_param(a, HIDDEN_DIM, 1);
    net.W2 = tensor_param(a, OUTPUT_DIM, HIDDEN_DIM);
    net.b2 = tensor_param(a, OUTPUT_DIM, 1);

    he_init(net.W0->value, rng, INPUT_DIM);
    he_init(net.W1->value, rng, HIDDEN_DIM);
    he_init(net.W2->value, rng, HIDDEN_DIM);

    /* Forward graph: x -> ReLU(W0 x + b0) -> ReLU(W1 . + b1) -> W2 . + b2 */
    Tensor *t0a = tensor_matmul(a, net.W0, x);
    Tensor *t0b = tensor_add(a, t0a, net.b0);
    Tensor *h1  = tensor_relu(a, t0b);
    Tensor *t1a = tensor_matmul(a, net.W1, h1);
    Tensor *t1b = tensor_add(a, t1a, net.b1);
    Tensor *h2  = tensor_relu(a, t1b);
    Tensor *t2a = tensor_matmul(a, net.W2, h2);
    Tensor *out = tensor_add(a, t2a, net.b2);   /* no activation: regression */

    Tensor *cost = tensor_mse(a, y, out);

    model_set_input(m, x);
    model_set_output(m, out);
    model_set_desired_output(m, y);
    model_set_cost(m, cost);

    if (!model_compile(m)) {
        fprintf(stderr, "model_compile failed\n");
        net.model = NULL;
    }
    return net;
}

/* ----- Encoding ---------------------------------------------------------*/

/* Encode the entire replay buffer into flat float arrays the trainer can use:
 *   inputs  [n, 6]  = (state, one_hot_action) per transition
 *   targets [n, 2]  = next_state per transition
 *
 * Caller pre-allocates inputs and targets. */
static void encode_dataset(const Replay *r, size_t start, size_t n,
                           float *inputs, float *targets) {
    for (size_t i = 0; i < n; i++) {
        size_t idx = start + i;
        float state[GRID_STATE_DIM];
        float next_state[GRID_STATE_DIM];
        int action;
        replay_get(r, idx, state, &action, next_state);

        /* inputs[i] = (state[0], state[1], a0, a1, a2, a3) */
        float *in = inputs + i * INPUT_DIM;
        in[0] = state[0];
        in[1] = state[1];
        for (int a = 0; a < GRID_N_ACTIONS; a++) {
            in[GRID_STATE_DIM + a] = (a == action) ? 1.0f : 0.0f;
        }

        /* targets[i] = next_state */
        float *tgt = targets + i * OUTPUT_DIM;
        tgt[0] = next_state[0];
        tgt[1] = next_state[1];
    }
}

/* ----- Evaluation -------------------------------------------------------*/

/* Compute mean MSE over a dataset by running forward and accumulating
 * per-element squared error. Same loss the model trained on, evaluated
 * without backward. */
static float dataset_mse(WorldNet *net, const float *inputs,
                         const float *targets, size_t n) {
    Model *m = net->model;
    float sum = 0.0f;

    for (size_t i = 0; i < n; i++) {
        memcpy(m->input->value.data, inputs + i * INPUT_DIM,
               INPUT_DIM * sizeof(float));
        memcpy(m->desired_output->value.data, targets + i * OUTPUT_DIM,
               OUTPUT_DIM * sizeof(float));

        program_forward(m->cost_prog);
        Tensor *cost = m->cost_prog->tensors[m->cost_prog->size - 1];
        sum += mat_sum(cost->value);
    }
    /* mat_mse writes per-element squared errors. Sum over OUTPUT_DIM
     * elements per example, then mean over examples. To get mean per-
     * element MSE: total_sum / (n * OUTPUT_DIM). */
    return sum / (float)(n * OUTPUT_DIM);
}

/* Rollout error diagnostic. For each horizon H in {1, 2, 5, 10}:
 *   - sample many random starting transitions from the test set
 *   - fix a random action sequence of length H
 *   - rollout the world model H steps using its own predictions
 *   - simultaneously rollout the TRUE environment H steps from the same
 *     start with the same actions
 *   - measure L2 distance between predicted and true final state
 *   - average over samples
 *
 * This is the metric that predicts planner success. Single-step MSE can
 * be tiny while H=10 rollout error is huge. */
static void rollout_diagnostic(WorldNet *net, RNG *rng, int n_samples) {
    Model *m = net->model;
    int horizons[] = {1, 2, 5, 10};

    printf("\nrollout MSE diagnostic (%d samples per horizon):\n", n_samples);
    printf("  horizon |  mean L2 error\n");
    printf("  --------|---------------\n");

    for (size_t hi = 0; hi < sizeof(horizons) / sizeof(horizons[0]); hi++) {
        int H = horizons[hi];
        float total_err = 0.0f;

        for (int s = 0; s < n_samples; s++) {
            /* Random starting cell. */
            Grid g;
            grid_init(&g, 100);
            g.agent_x = (int)(rng_u32(rng) % GRID_SIZE);
            g.agent_y = (int)(rng_u32(rng) % GRID_SIZE);
            g.goal_x = 0; g.goal_y = 0;  /* unused for rollout */

            /* Predicted state starts as a copy of the encoded true state. */
            float pred_state[GRID_STATE_DIM];
            grid_encode_state(&g, pred_state);

            /* Roll out H steps. */
            for (int t = 0; t < H; t++) {
                int action = (int)(rng_u32(rng) % GRID_N_ACTIONS);

                /* Predict: feed (pred_state, action) into network. */
                float in[INPUT_DIM];
                in[0] = pred_state[0];
                in[1] = pred_state[1];
                for (int a = 0; a < GRID_N_ACTIONS; a++) {
                    in[GRID_STATE_DIM + a] = (a == action) ? 1.0f : 0.0f;
                }
                memcpy(m->input->value.data, in, INPUT_DIM * sizeof(float));
                program_forward(m->forward_prog);
                pred_state[0] = MAT_AT(m->output->value, 0, 0);
                pred_state[1] = MAT_AT(m->output->value, 1, 0);

                /* True: apply action to real grid. */
                grid_step(&g, action);
            }

            /* Compare predicted final state to true final state. */
            float true_state[GRID_STATE_DIM];
            grid_encode_state(&g, true_state);
            float dx = pred_state[0] - true_state[0];
            float dy = pred_state[1] - true_state[1];
            total_err += sqrtf(dx * dx + dy * dy);
        }

        float mean_err = total_err / (float)n_samples;
        printf("  %7d | %.6f\n", H, mean_err);
    }
}

/* ----- Main -------------------------------------------------------------*/

int main(void) {
    printf("world model training\n");
    printf("====================\n\n");

    Arena model_arena;
    if (!arena_create(&model_arena, 16 * 1024 * 1024)) return 1;
    Arena scratch_arena;
    if (!arena_create(&scratch_arena, 4 * 1024 * 1024)) return 1;
    Arena data_arena;
    if (!arena_create(&data_arena, 4 * 1024 * 1024)) return 1;

    /* Load replay buffer. */
    Replay buffer;
    if (!replay_create(&buffer, &data_arena, N_TRANSITIONS, GRID_STATE_DIM)) {
        fprintf(stderr, "replay_create failed\n");
        return 1;
    }
    if (!replay_load(&buffer, "data/transitions.bin")) {
        fprintf(stderr, "replay_load failed (did you run collect_data first?)\n");
        return 1;
    }
    if (buffer.size != N_TRANSITIONS) {
        fprintf(stderr, "expected %d transitions, got %zu\n",
                N_TRANSITIONS, buffer.size);
        return 1;
    }
    printf("loaded %zu transitions\n", buffer.size);

    /* Encode train and test sets. We use heap allocation rather than the
     * arena because these arrays are large and we want to free them
     * cleanly at end (and because the trainer expects raw float pointers).
     *
     * Train: first N_TRAIN transitions. Test: rest.
     * The collect_data program saves transitions in episode order (random
     * starts), so this split is effectively random. */
    float *train_in  = malloc(sizeof(float) * N_TRAIN * INPUT_DIM);
    float *train_tgt = malloc(sizeof(float) * N_TRAIN * OUTPUT_DIM);
    float *test_in   = malloc(sizeof(float) * N_TEST  * INPUT_DIM);
    float *test_tgt  = malloc(sizeof(float) * N_TEST  * OUTPUT_DIM);
    if (!train_in || !train_tgt || !test_in || !test_tgt) {
        fprintf(stderr, "encoding malloc failed\n");
        return 1;
    }

    encode_dataset(&buffer, 0,        N_TRAIN, train_in, train_tgt);
    encode_dataset(&buffer, N_TRAIN,  N_TEST,  test_in,  test_tgt);
    printf("encoded %d train + %d test examples\n\n", N_TRAIN, N_TEST);

    /* Build network. */
    RNG rng;
    rng_seed(&rng, 4242);

    WorldNet net = build_network(&model_arena, &rng);
    if (net.model == NULL) return 1;

    size_t total_params = 0;
    for (size_t i = 0; i < net.model->n_params; i++) {
        total_params += net.model->params[i]->value.rows *
                        net.model->params[i]->value.cols;
    }
    printf("network: %d -> %d -> %d -> %d  (%zu params)\n\n",
           INPUT_DIM, HIDDEN_DIM, HIDDEN_DIM, OUTPUT_DIM, total_params);

    /* Pre-training MSE for context. */
    float pre_test = dataset_mse(&net, test_in, test_tgt, N_TEST);
    printf("pre-training test MSE: %.6f\n\n", pre_test);

    /* Train. */
    Dataset ds = {
        .inputs      = train_in,
        .targets     = train_tgt,
        .n_examples  = N_TRAIN,
        .input_size  = INPUT_DIM,
        .target_size = OUTPUT_DIM,
    };
    AdamConfig cfg = {
        .epochs        = 30,
        .batch_size    = 32,
        .learning_rate = 1e-3f,
        .beta1         = 0.9f,
        .beta2         = 0.999f,
        .epsilon       = 1e-8f,
        .verbose       = 1,
    };

    printf("training (%d epochs, batch %d, Adam lr %.0e)...\n",
           cfg.epochs, cfg.batch_size, (double)cfg.learning_rate);
    float final_loss = train_adam(net.model, &ds, &cfg, &scratch_arena, &rng);
    if (final_loss < 0) {
        fprintf(stderr, "train_adam failed\n");
        return 1;
    }
    printf("\n");

    /* Evaluate. */
    float train_mse = dataset_mse(&net, train_in, train_tgt, N_TRAIN);
    float test_mse  = dataset_mse(&net, test_in,  test_tgt,  N_TEST);
    printf("final train MSE: %.6f\n", train_mse);
    printf("final test  MSE: %.6f\n", test_mse);

    /* Rollout diagnostic. */
    rollout_diagnostic(&net, &rng, 500);

    /* Validation gates. */
    printf("\nvalidation gates:\n");
    int passed = 1;
    int gate1 = test_mse < 0.01f;
    printf("  test MSE < 0.01:                     %s  (%.6f)\n",
           gate1 ? "PASS" : "FAIL", test_mse);
    if (!gate1) passed = 0;

    /* Recompute rollout error at H=10 just for the gate. */
    int H10_samples = 500;
    float h10_total = 0.0f;
    for (int s = 0; s < H10_samples; s++) {
        Grid g;
        grid_init(&g, 100);
        g.agent_x = (int)(rng_u32(&rng) % GRID_SIZE);
        g.agent_y = (int)(rng_u32(&rng) % GRID_SIZE);
        float pred[GRID_STATE_DIM];
        grid_encode_state(&g, pred);
        for (int t = 0; t < 10; t++) {
            int a = (int)(rng_u32(&rng) % GRID_N_ACTIONS);
            float in[INPUT_DIM];
            in[0] = pred[0]; in[1] = pred[1];
            for (int k = 0; k < GRID_N_ACTIONS; k++)
                in[GRID_STATE_DIM + k] = (k == a) ? 1.0f : 0.0f;
            memcpy(net.model->input->value.data, in, INPUT_DIM * sizeof(float));
            program_forward(net.model->forward_prog);
            pred[0] = MAT_AT(net.model->output->value, 0, 0);
            pred[1] = MAT_AT(net.model->output->value, 1, 0);
            grid_step(&g, a);
        }
        float t_state[GRID_STATE_DIM];
        grid_encode_state(&g, t_state);
        float dx = pred[0] - t_state[0];
        float dy = pred[1] - t_state[1];
        h10_total += sqrtf(dx * dx + dy * dy);
    }
    float h10_mean = h10_total / (float)H10_samples;
    int gate2 = h10_mean < 0.3f;
    printf("  rollout MSE at H=10 < 0.3:           %s  (%.6f)\n",
           gate2 ? "PASS" : "FAIL", h10_mean);
    if (!gate2) passed = 0;

    /* Save weights. */
    if (!model_save(net.model, WEIGHTS_PATH)) {
        fprintf(stderr, "model_save failed\n");
        return 1;
    }
    printf("\nsaved weights to %s\n", WEIGHTS_PATH);

    printf("\n%s\n", passed ? "PASS — world model validated"
                            : "FAIL — gates not met, see above");

    free(train_in); free(train_tgt); free(test_in); free(test_tgt);
    arena_destroy(&model_arena);
    arena_destroy(&scratch_arena);
    arena_destroy(&data_arena);
    return passed ? 0 : 1;
}
