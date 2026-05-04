#include "../src/arena.h"
#include "../src/random.h"
#include "../src/tensor.h"
#include "../src/ops.h"
#include "../src/model.h"
#include "../src/gradcheck.h"
#include "../src/mat.h"

#include <stdio.h>
#include <stdlib.h>

/* Test helpers --------------------------------------------------------------*/

static int tests_run = 0;
static int tests_passed = 0;

#define CHECK(cond, name) do {                                            \
    tests_run++;                                                          \
    if (cond) {                                                           \
        tests_passed++;                                                   \
        printf("  PASS  %s\n", name);                                     \
    } else {                                                              \
        printf("  FAIL  %s  (line %d)\n", name, __LINE__);                \
    }                                                                     \
} while (0)

/* ----- Test: forward pass on a trivial graph -----------------------------*/

static void test_forward_trivial(Arena *a) {
    printf("test_forward_trivial\n");

    /* y = a + b, where a and b are 1x1 input tensors. */
    Model *m = model_create(a);
    Tensor *ta = tensor_input(a, 1, 1);
    Tensor *tb = tensor_input(a, 1, 1);
    Tensor *ty = tensor_add(a, ta, tb);

    /* Cost = MSE(y, target). For a forward sanity check we don't care
     * about the cost value, just need the program to compile. */
    Tensor *target = tensor_input(a, 1, 1);
    Tensor *cost = tensor_mse(a, target, ty);

    model_set_input(m, ta);   /* arbitrary; just need something */
    model_set_output(m, ty);
    model_set_desired_output(m, target);
    model_set_cost(m, cost);

    int compiled = model_compile(m);
    CHECK(compiled == 1, "model compiles");

    /* a = 3, b = 4, target = doesn't matter. y should be 7. */
    MAT_AT(ta->value, 0, 0) = 3.0f;
    MAT_AT(tb->value, 0, 0) = 4.0f;
    MAT_AT(target->value, 0, 0) = 0.0f;

    program_forward(m->forward_prog);
    CHECK(MAT_AT(ty->value, 0, 0) == 7.0f, "forward: 3 + 4 = 7");
}

/* ----- Test: gradcheck on a small MLP (the real test) --------------------*/

/* Build a 2-layer MLP: input(2) -> linear(3) -> relu -> linear(2) -> mse(target).
 *
 * "Linear" means matmul(W, x) + b, with W and b as parameters.
 *
 * This network has:
 *   - W0: (3, 2) = 6 params
 *   - b0: (3, 1) = 3 params
 *   - W1: (2, 3) = 6 params
 *   - b1: (2, 1) = 2 params
 *   Total: 17 parameters. Gradcheck verifies all 17 against finite diffs. */
static void test_gradcheck_mlp(Arena *a) {
    printf("test_gradcheck_mlp\n");
    /* Per-test seed so test order doesn't change parameter init and
     * trip ReLU-kink artifacts in finite-difference checks. */
    RNG _rng; rng_seed(&_rng, 1001); RNG *rng = &_rng;

    Model *m = model_create(a);

    /* Inputs and targets. */
    Tensor *x = tensor_input(a, 2, 1);
    Tensor *y = tensor_input(a, 2, 1);

    /* Layer 0 parameters. */
    Tensor *W0 = tensor_param(a, 3, 2);
    Tensor *b0 = tensor_param(a, 3, 1);

    /* Layer 1 parameters. */
    Tensor *W1 = tensor_param(a, 2, 3);
    Tensor *b1 = tensor_param(a, 2, 1);

    /* Initialize parameters with small random values. Random non-zero values
     * exercise gradient paths that zero-init might leave dormant — and avoid
     * ReLU's kink at 0 where finite-diff is unreliable. */
    mat_fill_rand(W0->value, rng, -0.5f, 0.5f);
    mat_fill_rand(b0->value, rng, -0.5f, 0.5f);
    mat_fill_rand(W1->value, rng, -0.5f, 0.5f);
    mat_fill_rand(b1->value, rng, -0.5f, 0.5f);

    /* Set input and target to fixed non-trivial values. */
    MAT_AT(x->value, 0, 0) = 0.7f;
    MAT_AT(x->value, 1, 0) = -0.3f;
    MAT_AT(y->value, 0, 0) = 0.5f;
    MAT_AT(y->value, 1, 0) = -0.2f;

    /* Build the graph: layer 0. */
    Tensor *z0a = tensor_matmul(a, W0, x);
    Tensor *z0b = tensor_add(a, z0a, b0);
    Tensor *h0  = tensor_relu(a, z0b);

    /* Layer 1 (output layer, no activation — predicting continuous targets). */
    Tensor *z1a = tensor_matmul(a, W1, h0);
    Tensor *out = tensor_add(a, z1a, b1);

    /* Loss: MSE between target y and output. */
    Tensor *cost = tensor_mse(a, y, out);

    /* Sanity: every constructor returned non-NULL. */
    CHECK(z0a && z0b && h0 && z1a && out && cost, "all ops constructed");

    model_set_input(m, x);
    model_set_output(m, out);
    model_set_desired_output(m, y);
    model_set_cost(m, cost);

    int compiled = model_compile(m);
    CHECK(compiled == 1, "MLP compiles");
    CHECK(m->n_params == 4, "found 4 parameter tensors");

    /* The validation gate: gradcheck. */
    printf("  running gradcheck on %d parameter tensors...\n", (int)m->n_params);
    GradCheckReport r = gradcheck(m, /*eps=*/1e-3f, /*tol=*/1e-2f);
    gradcheck_print(&r);
    CHECK(r.passed == 1, "gradcheck passes (max rel err < 1e-2)");
    CHECK(r.n_elements_checked == 17, "checked all 17 parameter elements");
}

/* ----- Test: gradcheck on a network with softmax + cross-entropy ---------*/

/* Build a classifier: input(3) -> linear(4) -> relu -> linear(3) -> softmax -> CE(target).
 *
 * This validates the softmax and cross_entropy backward paths, which the
 * MSE-only test above doesn't exercise. */
static void test_gradcheck_classifier(Arena *a) {
    printf("test_gradcheck_classifier\n");
    RNG _rng; rng_seed(&_rng, 2002); RNG *rng = &_rng;

    Model *m = model_create(a);

    Tensor *x = tensor_input(a, 3, 1);
    Tensor *y = tensor_input(a, 3, 1);  /* one-hot target */

    Tensor *W0 = tensor_param(a, 4, 3);
    Tensor *b0 = tensor_param(a, 4, 1);
    Tensor *W1 = tensor_param(a, 3, 4);
    Tensor *b1 = tensor_param(a, 3, 1);

    mat_fill_rand(W0->value, rng, -0.5f, 0.5f);
    mat_fill_rand(b0->value, rng, -0.5f, 0.5f);
    mat_fill_rand(W1->value, rng, -0.5f, 0.5f);
    mat_fill_rand(b1->value, rng, -0.5f, 0.5f);

    /* Random non-trivial input. */
    MAT_AT(x->value, 0, 0) =  0.5f;
    MAT_AT(x->value, 1, 0) = -0.2f;
    MAT_AT(x->value, 2, 0) =  0.8f;

    /* One-hot target: class 1 is the true label. */
    MAT_AT(y->value, 0, 0) = 0.0f;
    MAT_AT(y->value, 1, 0) = 1.0f;
    MAT_AT(y->value, 2, 0) = 0.0f;

    Tensor *z0a = tensor_matmul(a, W0, x);
    Tensor *z0b = tensor_add(a, z0a, b0);
    Tensor *h0  = tensor_relu(a, z0b);
    Tensor *z1a = tensor_matmul(a, W1, h0);
    Tensor *z1b = tensor_add(a, z1a, b1);
    Tensor *probs = tensor_softmax(a, z1b);
    Tensor *cost = tensor_cross_entropy(a, y, probs);

    CHECK(probs && cost, "softmax + CE constructed");

    model_set_input(m, x);
    model_set_output(m, probs);
    model_set_desired_output(m, y);
    model_set_cost(m, cost);

    int compiled = model_compile(m);
    CHECK(compiled == 1, "classifier compiles");

    printf("  running gradcheck...\n");
    GradCheckReport r = gradcheck(m, /*eps=*/1e-3f, /*tol=*/1e-2f);
    gradcheck_print(&r);
    CHECK(r.passed == 1, "gradcheck passes for softmax+CE network");
}

/* ----- Test: gradcheck on a network with concat (the world-model shape) --*/

/* Build a network shaped like the world model:
 *   state(4) and action(2) → concat → linear(8) → relu → linear(4) → MSE(next_state).
 *
 * Validates that concat's forward and backward are correct. */
static void test_gradcheck_concat(Arena *a) {
    printf("test_gradcheck_concat\n");
    RNG _rng; rng_seed(&_rng, 3003); RNG *rng = &_rng;

    Model *m = model_create(a);

    Tensor *state  = tensor_input(a, 4, 1);
    Tensor *action = tensor_input(a, 2, 1);
    Tensor *next_state = tensor_input(a, 4, 1);

    /* Concat input. */
    Tensor *sa = tensor_concat(a, state, action);  /* shape (6, 1) */

    Tensor *W0 = tensor_param(a, 8, 6);
    Tensor *b0 = tensor_param(a, 8, 1);
    Tensor *W1 = tensor_param(a, 4, 8);
    Tensor *b1 = tensor_param(a, 4, 1);

    mat_fill_rand(W0->value, rng, -0.4f, 0.4f);
    mat_fill_rand(b0->value, rng, -0.4f, 0.4f);
    mat_fill_rand(W1->value, rng, -0.4f, 0.4f);
    mat_fill_rand(b1->value, rng, -0.4f, 0.4f);

    /* Non-trivial input values. */
    for (size_t i = 0; i < 4; i++) MAT_AT(state->value, i, 0)      =  0.1f * (float)(i + 1);
    for (size_t i = 0; i < 2; i++) MAT_AT(action->value, i, 0)     = -0.2f * (float)(i + 1);
    for (size_t i = 0; i < 4; i++) MAT_AT(next_state->value, i, 0) =  0.05f * (float)(i + 1);

    Tensor *z0a = tensor_matmul(a, W0, sa);
    Tensor *z0b = tensor_add(a, z0a, b0);
    Tensor *h0  = tensor_relu(a, z0b);
    Tensor *z1a = tensor_matmul(a, W1, h0);
    Tensor *pred = tensor_add(a, z1a, b1);
    Tensor *cost = tensor_mse(a, next_state, pred);

    CHECK(sa && cost, "concat-based world model constructed");

    model_set_input(m, state);
    model_set_output(m, pred);
    model_set_desired_output(m, next_state);
    model_set_cost(m, cost);

    int compiled = model_compile(m);
    CHECK(compiled == 1, "concat network compiles");

    printf("  running gradcheck...\n");
    GradCheckReport r = gradcheck(m, /*eps=*/1e-3f, /*tol=*/1e-2f);
    gradcheck_print(&r);
    CHECK(r.passed == 1, "gradcheck passes for concat network");
}

/* ----- Entry point -------------------------------------------------------*/

int main(void) {
    Arena a;
    /* Need a generous arena: each test builds its own model. ~16 MB plenty. */
    if (!arena_create(&a, 16 * 1024 * 1024)) {
        printf("arena_create failed\n");
        return 1;
    }
    test_forward_trivial(&a);
    arena_reset(&a);                 /* fresh arena per test for isolation */

    test_gradcheck_mlp(&a);
    arena_reset(&a);

    test_gradcheck_classifier(&a);
    arena_reset(&a);

    test_gradcheck_concat(&a);

    printf("\n%d / %d tests passed\n", tests_passed, tests_run);

    arena_destroy(&a);
    return (tests_passed == tests_run) ? 0 : 1;
}
