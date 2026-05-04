/*
 * MNIST validation benchmark.
 *
 * Builds a 784 -> 32 -> 32 -> 10 MLP with a residual connection on the
 * second hidden layer, trains with mini-batch SGD, and reports test
 * accuracy. This is the validation gate for the whole library: if it
 * trains to >85% test accuracy, the library is correct end to end.
 *
 * Architecture:
 *   x (784) -> linear(32) -> relu -> z1
 *   z1 -> linear(32) -> relu -> z2
 *   z2 + z1 -> linear(10) -> softmax -> probs   (residual)
 *   cross_entropy(target, probs) -> cost
 *
 * The residual is included specifically because magicalbat's network has
 * one — and exercising a non-trivial DAG is exactly what our autograd's
 * topo sort is for. Plain stacked MLPs are a weaker test.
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

#define INPUT_DIM   784
#define HIDDEN_DIM  32
#define OUTPUT_DIM  10
#define TRAIN_N     60000
#define TEST_N      10000

/* ----- Data loading ------------------------------------------------------*/

/* Read a flat binary float file. Returns 1 on success, 0 on failure. */
static int read_floats(const char *path, float *buf, size_t n) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        fprintf(stderr, "error: could not open %s\n", path);
        return 0;
    }
    size_t got = fread(buf, sizeof(float), n, f);
    fclose(f);
    if (got != n) {
        fprintf(stderr, "error: read %zu / %zu floats from %s\n", got, n, path);
        return 0;
    }
    return 1;
}

/* ----- Network construction ----------------------------------------------*/

typedef struct {
    Model  *model;
    Tensor *W0, *b0, *W1, *b1, *W2, *b2;
} MnistNet;

/* He initialization for ReLU networks: weights ~ uniform[-r, r] where
 * r = sqrt(6 / fan_in). Keeps activations from collapsing or exploding
 * across layers. Critical for deep networks; helpful even for shallow ones. */
static void he_init(Mat m, RNG *rng, size_t fan_in) {
    float r = sqrtf(6.0f / (float)fan_in);
    mat_fill_rand(m, rng, -r, r);
}

static MnistNet build_network(Arena *a, RNG *rng) {
    MnistNet net = {0};
    Model *m = model_create(a);
    net.model = m;

    /* Input and target placeholders. */
    Tensor *x = tensor_input(a, INPUT_DIM, 1);
    Tensor *y = tensor_input(a, OUTPUT_DIM, 1);

    /* Parameters. */
    net.W0 = tensor_param(a, HIDDEN_DIM, INPUT_DIM);
    net.b0 = tensor_param(a, HIDDEN_DIM, 1);
    net.W1 = tensor_param(a, HIDDEN_DIM, HIDDEN_DIM);
    net.b1 = tensor_param(a, HIDDEN_DIM, 1);
    net.W2 = tensor_param(a, OUTPUT_DIM, HIDDEN_DIM);
    net.b2 = tensor_param(a, OUTPUT_DIM, 1);

    he_init(net.W0->value, rng, INPUT_DIM);
    he_init(net.W1->value, rng, HIDDEN_DIM);
    he_init(net.W2->value, rng, HIDDEN_DIM);
    /* Biases stay at zero (arena init). Standard practice. */

    /* Layer 0: x -> ReLU(W0 x + b0) = z1 */
    Tensor *t0a = tensor_matmul(a, net.W0, x);
    Tensor *t0b = tensor_add(a, t0a, net.b0);
    Tensor *z1  = tensor_relu(a, t0b);

    /* Layer 1: z1 -> ReLU(W1 z1 + b1) = h2 */
    Tensor *t1a = tensor_matmul(a, net.W1, z1);
    Tensor *t1b = tensor_add(a, t1a, net.b1);
    Tensor *h2  = tensor_relu(a, t1b);

    /* Residual: z2 = h2 + z1 */
    Tensor *z2  = tensor_add(a, h2, z1);

    /* Output layer: z2 -> W2 z2 + b2 -> softmax */
    Tensor *t2a   = tensor_matmul(a, net.W2, z2);
    Tensor *t2b   = tensor_add(a, t2a, net.b2);
    Tensor *probs = tensor_softmax(a, t2b);

    /* Cost: cross-entropy(target, probs). */
    Tensor *cost = tensor_cross_entropy(a, y, probs);

    model_set_input(m, x);
    model_set_output(m, probs);
    model_set_desired_output(m, y);
    model_set_cost(m, cost);

    if (!model_compile(m)) {
        fprintf(stderr, "error: model_compile failed\n");
        net.model = NULL;
        return net;
    }
    return net;
}

/* ----- Evaluation --------------------------------------------------------*/

/* Run inference on each test example, count how many argmax predictions
 * match the argmax of the one-hot target. Returns accuracy in [0, 1]. */
static float evaluate(MnistNet *net, const float *test_x, const float *test_y,
                      size_t n) {
    Model *m = net->model;
    size_t correct = 0;

    for (size_t i = 0; i < n; i++) {
        memcpy(m->input->value.data, test_x + i * INPUT_DIM,
               INPUT_DIM * sizeof(float));

        /* forward_prog skips the cost computation — slightly faster than
         * cost_prog for inference. We still need the target loaded if
         * cost_prog were used; since we use forward_prog, we don't. */
        program_forward(m->forward_prog);

        size_t predicted = mat_argmax(m->output->value);
        size_t actual = 0;
        for (size_t k = 0; k < OUTPUT_DIM; k++) {
            if (test_y[i * OUTPUT_DIM + k] > 0.5f) { actual = k; break; }
        }
        if (predicted == actual) correct++;
    }
    return (float)correct / (float)n;
}

/* ----- Main --------------------------------------------------------------*/

int main(void) {
    printf("MNIST validation benchmark\n");
    printf("==========================\n\n");

    /* Big arena: model + intermediate tensors + scratch.
     * Network is small (~26K params) so memory pressure is minimal. */
    Arena model_arena;
    if (!arena_create(&model_arena, 64 * 1024 * 1024)) {
        fprintf(stderr, "model arena allocation failed\n");
        return 1;
    }

    /* Separate scratch arena for the trainer's shuffle index array. */
    Arena scratch_arena;
    if (!arena_create(&scratch_arena, 4 * 1024 * 1024)) {
        fprintf(stderr, "scratch arena allocation failed\n");
        return 1;
    }

    /* Allocate dataset buffers on the heap directly — they're large
     * (~190 MB total) and live for the whole program. Heap allocation
     * is appropriate; stack would overflow and arena would inflate the
     * model arena. */
    float *train_x = malloc(sizeof(float) * TRAIN_N * INPUT_DIM);
    float *train_y = malloc(sizeof(float) * TRAIN_N * OUTPUT_DIM);
    float *test_x  = malloc(sizeof(float) * TEST_N  * INPUT_DIM);
    float *test_y  = malloc(sizeof(float) * TEST_N  * OUTPUT_DIM);
    if (!train_x || !train_y || !test_x || !test_y) {
        fprintf(stderr, "dataset malloc failed\n");
        return 1;
    }

    printf("loading data...\n");
    if (!read_floats("data/mnist_train_x.bin", train_x, TRAIN_N * INPUT_DIM)) return 1;
    if (!read_floats("data/mnist_train_y.bin", train_y, TRAIN_N * OUTPUT_DIM)) return 1;
    if (!read_floats("data/mnist_test_x.bin",  test_x,  TEST_N  * INPUT_DIM)) return 1;
    if (!read_floats("data/mnist_test_y.bin",  test_y,  TEST_N  * OUTPUT_DIM)) return 1;
    printf("  loaded %d train, %d test examples\n\n", TRAIN_N, TEST_N);

    /* Build the network. */
    RNG rng;
    rng_seed(&rng, 1234);

    printf("building network...\n");
    MnistNet net = build_network(&model_arena, &rng);
    if (net.model == NULL) return 1;
    printf("  %zu parameter tensors, %zu tensors total in cost program\n\n",
           net.model->n_params, net.model->cost_prog->size);

    /* Initial accuracy (untrained — should be near 10%). */
    float acc0 = evaluate(&net, test_x, test_y, TEST_N);
    printf("untrained test accuracy: %.2f%%\n\n", acc0 * 100.0f);

    /* Train. */
    Dataset ds = {
        .inputs      = train_x,
        .targets     = train_y,
        .n_examples  = TRAIN_N,
        .input_size  = INPUT_DIM,
        .target_size = OUTPUT_DIM,
    };
    AdamConfig cfg = {
        .epochs        = 3,
        .batch_size    = 50,
        .learning_rate = 1e-3f,
        .beta1         = 0.9f,
        .beta2         = 0.999f,
        .epsilon       = 1e-8f,
        .verbose       = 1,
    };

    printf("training with Adam (%d epochs, batch %d, lr %.0e)...\n",
           cfg.epochs, cfg.batch_size, (double)cfg.learning_rate);
    float final_loss = train_adam(net.model, &ds, &cfg, &scratch_arena, &rng);
    if (final_loss < 0) {
        fprintf(stderr, "training failed\n");
        return 1;
    }
    printf("\n");

    /* Final accuracy. */
    float acc_trained = evaluate(&net, test_x, test_y, TEST_N);
    printf("trained test accuracy: %.2f%%\n", acc_trained * 100.0f);

    /* ---- Save / load round-trip validation ---- */
    const char *weights_path = "data/mnist_trained.bin";
    if (!model_save(net.model, weights_path)) {
        fprintf(stderr, "save failed\n");
        return 1;
    }
    printf("saved weights to %s\n", weights_path);

    Arena fresh_arena;
    if (!arena_create(&fresh_arena, 64 * 1024 * 1024)) {
        fprintf(stderr, "fresh arena allocation failed\n");
        return 1;
    }
    RNG fresh_rng;
    rng_seed(&fresh_rng, 9999);  /* different seed — proves load overwrote init */
    MnistNet fresh = build_network(&fresh_arena, &fresh_rng);
    if (fresh.model == NULL) return 1;

    if (!model_load(fresh.model, weights_path)) {
        fprintf(stderr, "load failed\n");
        return 1;
    }
    printf("loaded weights into fresh network\n");

    float acc_loaded = evaluate(&fresh, test_x, test_y, TEST_N);
    printf("loaded test accuracy:  %.2f%%\n", acc_loaded * 100.0f);

    int round_trip_ok = (acc_trained == acc_loaded);
    if (!round_trip_ok) {
        fprintf(stderr, "FAIL — round-trip accuracy mismatch (%.6f vs %.6f)\n",
                (double)acc_trained, (double)acc_loaded);
    } else {
        printf("round-trip exact match — save/load validated\n");
    }

    int pass = (acc_trained >= 0.85f) && round_trip_ok;
    printf("\n%s\n", pass ? "PASS — library validated"
                          : "FAIL");

    free(train_x); free(train_y); free(test_x); free(test_y);
    arena_destroy(&fresh_arena);
    arena_destroy(&model_arena);
    arena_destroy(&scratch_arena);
    return pass ? 0 : 1;
}
