#include "../src/mat.h"
#include "../src/arena.h"
#include "../src/random.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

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

/* Float comparison with absolute tolerance. Floating-point math is not
 * exact; results that differ in the last few bits are still "equal" in
 * any meaningful sense. */
static int approx_eq(float a, float b, float tol) {
    float diff = a - b;
    if (diff < 0) diff = -diff;
    return diff < tol;
}

/* Matrix-wide equality check with tolerance. */
__attribute__((unused))
static int mat_approx_eq(Mat a, Mat b, float tol) {
    if (a.rows != b.rows || a.cols != b.cols) return 0;
    size_t n = a.rows * a.cols;
    for (size_t i = 0; i < n; i++) {
        if (!approx_eq(a.data[i], b.data[i], tol)) return 0;
    }
    return 1;
}

/* Set a matrix to specific values from a flat array. Used to construct
 * known-input test cases. */
static void mat_set_from(Mat m, const float *values) {
    size_t n = m.rows * m.cols;
    for (size_t i = 0; i < n; i++) m.data[i] = values[i];
}

/* ----- Basic ops ----------------------------------------------------------*/

static void test_create_and_access(Arena *a) {
    printf("test_create_and_access\n");

    Mat m = mat_create(a, 3, 4);
    CHECK(m.rows == 3, "create sets rows");
    CHECK(m.cols == 4, "create sets cols");
    CHECK(m.data != NULL, "create allocates data");

    /* Newly created matrices should be zero-initialized (arena does this). */
    int all_zero = 1;
    for (size_t i = 0; i < 12; i++) {
        if (m.data[i] != 0.0f) { all_zero = 0; break; }
    }
    CHECK(all_zero, "new matrix is zero-initialized");

    /* MAT_AT macro both reads and writes correctly. */
    MAT_AT(m, 1, 2) = 5.0f;
    CHECK(MAT_AT(m, 1, 2) == 5.0f, "MAT_AT round-trip");

    /* Row-major: m[1][2] should be at flat index 1*4 + 2 = 6. */
    CHECK(m.data[6] == 5.0f, "row-major layout: m[1][2] at offset 6");
}

static void test_copy_clear_fill(Arena *a) {
    printf("test_copy_clear_fill\n");

    Mat m1 = mat_create(a, 2, 3);
    Mat m2 = mat_create(a, 2, 3);

    mat_fill(m1, 7.0f);
    CHECK(MAT_AT(m1, 0, 0) == 7.0f && MAT_AT(m1, 1, 2) == 7.0f, "fill sets all elements");

    mat_copy(m2, m1);
    CHECK(MAT_AT(m2, 1, 2) == 7.0f, "copy duplicates contents");

    mat_clear(m1);
    CHECK(MAT_AT(m1, 0, 0) == 0.0f && MAT_AT(m1, 1, 2) == 0.0f, "clear zeros");
    CHECK(MAT_AT(m2, 1, 2) == 7.0f, "clear of m1 doesn't affect m2");

    /* Shape mismatch on copy should fail without crashing. */
    Mat m3 = mat_create(a, 4, 5);
    int ok = mat_copy(m3, m1);
    CHECK(ok == 0, "copy with shape mismatch returns 0");
}

static void test_sum_argmax_scale(Arena *a) {
    printf("test_sum_argmax_scale\n");

    Mat m = mat_create(a, 2, 3);
    float vals[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    mat_set_from(m, vals);

    CHECK(approx_eq(mat_sum(m), 21.0f, 1e-6f), "sum: 1+2+3+4+5+6 = 21");
    CHECK(mat_argmax(m) == 5, "argmax: largest is at flat index 5");

    mat_scale(m, 2.0f);
    CHECK(approx_eq(MAT_AT(m, 1, 2), 12.0f, 1e-6f), "scale by 2: m[1][2] = 12");
    CHECK(approx_eq(mat_sum(m), 42.0f, 1e-6f), "scale by 2: sum doubles");
}

static void test_add_sub(Arena *a) {
    printf("test_add_sub\n");

    Mat x = mat_create(a, 2, 2);
    Mat y = mat_create(a, 2, 2);
    Mat z = mat_create(a, 2, 2);

    float xv[] = {1.0f, 2.0f, 3.0f, 4.0f};
    float yv[] = {10.0f, 20.0f, 30.0f, 40.0f};
    mat_set_from(x, xv);
    mat_set_from(y, yv);

    mat_add(z, x, y);
    CHECK(approx_eq(MAT_AT(z, 0, 0), 11.0f, 1e-6f), "add: 1+10");
    CHECK(approx_eq(MAT_AT(z, 1, 1), 44.0f, 1e-6f), "add: 4+40");

    mat_sub(z, y, x);
    CHECK(approx_eq(MAT_AT(z, 0, 0), 9.0f, 1e-6f), "sub: 10-1");
    CHECK(approx_eq(MAT_AT(z, 1, 1), 36.0f, 1e-6f), "sub: 40-4");
}

/* ----- Matmul -------------------------------------------------------------*/

static void test_matmul_nn(Arena *a) {
    printf("test_matmul_nn (no transpose)\n");

    /* A = [[1, 2], [3, 4]],  B = [[5, 6], [7, 8]]
     * A @ B = [[19, 22], [43, 50]]   (hand-computed) */
    Mat A = mat_create(a, 2, 2);
    Mat B = mat_create(a, 2, 2);
    Mat C = mat_create(a, 2, 2);
    float Av[] = {1, 2, 3, 4};
    float Bv[] = {5, 6, 7, 8};
    mat_set_from(A, Av);
    mat_set_from(B, Bv);

    mat_mul(C, A, B, 1, 0, 0);
    CHECK(approx_eq(MAT_AT(C, 0, 0), 19.0f, 1e-5f), "C[0][0] = 19");
    CHECK(approx_eq(MAT_AT(C, 0, 1), 22.0f, 1e-5f), "C[0][1] = 22");
    CHECK(approx_eq(MAT_AT(C, 1, 0), 43.0f, 1e-5f), "C[1][0] = 43");
    CHECK(approx_eq(MAT_AT(C, 1, 1), 50.0f, 1e-5f), "C[1][1] = 50");

    /* Test accumulate mode: zero_dst=0 should add to existing values. */
    mat_mul(C, A, B, 0, 0, 0);  /* should now hold 2x the previous result */
    CHECK(approx_eq(MAT_AT(C, 0, 0), 38.0f, 1e-5f), "accumulate mode adds");
}

static void test_matmul_transposes(Arena *a) {
    printf("test_matmul_transposes\n");

    /* Use rectangular matrices so transposition actually changes shape.
     * A is 2x3, B is 2x3. Compute all four variants where shapes match. */
    Mat A = mat_create(a, 2, 3);
    Mat B = mat_create(a, 2, 3);
    float Av[] = {1, 2, 3, 4, 5, 6};   /* [[1,2,3],[4,5,6]] */
    float Bv[] = {7, 8, 9, 10, 11, 12};/* [[7,8,9],[10,11,12]] */
    mat_set_from(A, Av);
    mat_set_from(B, Bv);

    /* A @ B^T:  (2x3) @ (3x2) = (2x2)
     * A @ B^T = [[1*7+2*8+3*9, 1*10+2*11+3*12],
     *            [4*7+5*8+6*9, 4*10+5*11+6*12]]
     *         = [[50, 68], [122, 167]] */
    Mat C_nt = mat_create(a, 2, 2);
    mat_mul(C_nt, A, B, 1, 0, 1);
    CHECK(approx_eq(MAT_AT(C_nt, 0, 0), 50.0f,  1e-5f), "A@B^T [0][0]");
    CHECK(approx_eq(MAT_AT(C_nt, 0, 1), 68.0f,  1e-5f), "A@B^T [0][1]");
    CHECK(approx_eq(MAT_AT(C_nt, 1, 0), 122.0f, 1e-5f), "A@B^T [1][0]");
    CHECK(approx_eq(MAT_AT(C_nt, 1, 1), 167.0f, 1e-5f), "A@B^T [1][1]");

    /* A^T @ B:  (3x2) @ (2x3) = (3x3) */
    Mat C_tn = mat_create(a, 3, 3);
    mat_mul(C_tn, A, B, 1, 1, 0);
    /* A^T @ B element [i][j] = sum_k A[k][i] * B[k][j]
     * [0][0] = 1*7 + 4*10 = 47
     * [2][2] = 3*9 + 6*12 = 99 */
    CHECK(approx_eq(MAT_AT(C_tn, 0, 0), 47.0f, 1e-5f), "A^T@B [0][0]");
    CHECK(approx_eq(MAT_AT(C_tn, 2, 2), 99.0f, 1e-5f), "A^T@B [2][2]");

    /* Shape mismatch should be detected. */
    Mat wrong = mat_create(a, 2, 2);
    int ok = mat_mul(wrong, A, B, 1, 0, 0);  /* (2x3)@(2x3) without transpose: invalid */
    CHECK(ok == 0, "shape mismatch detected");
}

/* ----- Activations --------------------------------------------------------*/

static void test_relu(Arena *a) {
    printf("test_relu\n");

    Mat src = mat_create(a, 1, 5);
    Mat dst = mat_create(a, 1, 5);
    float vals[] = {-2.0f, -0.5f, 0.0f, 0.5f, 2.0f};
    mat_set_from(src, vals);

    mat_relu(dst, src);
    CHECK(MAT_AT(dst, 0, 0) == 0.0f, "relu(-2) = 0");
    CHECK(MAT_AT(dst, 0, 1) == 0.0f, "relu(-0.5) = 0");
    CHECK(MAT_AT(dst, 0, 2) == 0.0f, "relu(0) = 0");
    CHECK(MAT_AT(dst, 0, 3) == 0.5f, "relu(0.5) = 0.5");
    CHECK(MAT_AT(dst, 0, 4) == 2.0f, "relu(2) = 2");
}

static void test_softmax(Arena *a) {
    printf("test_softmax\n");

    Mat src = mat_create(a, 1, 3);
    Mat dst = mat_create(a, 1, 3);

    /* Uniform input -> uniform distribution. */
    mat_fill(src, 1.0f);
    mat_softmax(dst, src);
    CHECK(approx_eq(MAT_AT(dst, 0, 0), 1.0f / 3, 1e-6f), "uniform input -> 1/3");
    CHECK(approx_eq(mat_sum(dst), 1.0f, 1e-6f), "softmax sums to 1");

    /* Test numerical stability: large inputs shouldn't overflow. */
    float big[] = {1000.0f, 1001.0f, 1002.0f};
    mat_set_from(src, big);
    mat_softmax(dst, src);
    CHECK(approx_eq(mat_sum(dst), 1.0f, 1e-5f), "large inputs: still sums to 1");
    CHECK(MAT_AT(dst, 0, 2) > MAT_AT(dst, 0, 0), "largest input -> largest output");

    /* Output values are always in (0, 1]. */
    int in_range = 1;
    for (size_t i = 0; i < 3; i++) {
        float v = MAT_AT(dst, 0, i);
        if (v <= 0.0f || v > 1.0f) { in_range = 0; break; }
    }
    CHECK(in_range, "softmax outputs in (0, 1]");
}

/* ----- Loss functions -----------------------------------------------------*/

static void test_mse(Arena *a) {
    printf("test_mse\n");

    Mat p = mat_create(a, 1, 3);
    Mat q = mat_create(a, 1, 3);
    Mat dst = mat_create(a, 1, 3);

    float pv[] = {1.0f, 2.0f, 3.0f};
    float qv[] = {1.5f, 2.0f, 5.0f};
    mat_set_from(p, pv);
    mat_set_from(q, qv);

    /* (q - p)^2: (0.5)^2 = 0.25, (0)^2 = 0, (2)^2 = 4 */
    mat_mse(dst, p, q);
    CHECK(approx_eq(MAT_AT(dst, 0, 0), 0.25f, 1e-6f), "mse: (1.5-1)^2 = 0.25");
    CHECK(approx_eq(MAT_AT(dst, 0, 1), 0.0f,  1e-6f), "mse: (2-2)^2 = 0");
    CHECK(approx_eq(MAT_AT(dst, 0, 2), 4.0f,  1e-6f), "mse: (5-3)^2 = 4");
}

static void test_cross_entropy(Arena *a) {
    printf("test_cross_entropy\n");

    Mat p = mat_create(a, 1, 3);
    Mat q = mat_create(a, 1, 3);
    Mat dst = mat_create(a, 1, 3);

    /* One-hot p with q = [0.7, 0.2, 0.1].
     * Cross-entropy = -log(0.7) ~= 0.3567 (only index 0 contributes) */
    float pv[] = {1.0f, 0.0f, 0.0f};
    float qv[] = {0.7f, 0.2f, 0.1f};
    mat_set_from(p, pv);
    mat_set_from(q, qv);

    mat_cross_entropy(dst, p, q);
    CHECK(approx_eq(MAT_AT(dst, 0, 0), -logf(0.7f), 1e-5f), "ce: target index = -log(q)");
    CHECK(MAT_AT(dst, 0, 1) == 0.0f, "ce: p=0 contributes 0");
    CHECK(MAT_AT(dst, 0, 2) == 0.0f, "ce: p=0 contributes 0");
}

/* ----- Gradient checking via finite differences ---------------------------
 *
 * For each gradient function: pick a small random input, compute the gradient
 * analytically (using our _add_grad function), then compute it numerically
 * via finite differences. They should agree to within ~1e-3 relative error
 * for float32.
 *
 * This is the test that proves the math is correct. If a gradient is wrong,
 * the network will train but converge to garbage, which is a bug you can
 * spend days hunting. Gradient checking finds it in seconds.
 *
 * The pattern:
 *   1. Pick input x.
 *   2. Compute scalar cost L(x) = sum(forward(x)).
 *   3. Numerical gradient: dL/dx_i ~= (L(x + eps*e_i) - L(x - eps*e_i)) / (2*eps)
 *   4. Analytic gradient: call _add_grad with grad of all 1s.
 *   5. Compare element-wise.
 *
 * Why grad of all 1s: we're computing d(sum(forward))/dx, which means the
 * outer derivative is dL/d(forward[i]) = 1 for all i.
 */

static const float EPS = 1e-3f;
static const float TOL = 1e-2f;  /* float precision is loose; relative tol */

/* Helper: run fn with x perturbed by +delta at index i, return scalar output. */
typedef int (*forward_fn)(Mat dst, Mat src);

static float perturbed_sum(forward_fn fn, Mat src, Mat scratch_out,
                           size_t i, float delta) {
    float saved = src.data[i];
    src.data[i] = saved + delta;
    fn(scratch_out, src);
    float s = mat_sum(scratch_out);
    src.data[i] = saved;
    return s;
}

static int gradient_check_relu(Arena *a, RNG *rng) {
    /* Forward: y = relu(x). Cost: L = sum(y).
     * Analytic dL/dx[i] = (1 if x[i] > 0 else 0). */
    Mat x      = mat_create(a, 1, 6);
    Mat y      = mat_create(a, 1, 6);
    Mat g_ana  = mat_create(a, 1, 6);
    Mat upstream = mat_create(a, 1, 6);

    mat_fill_rand(x, rng, -1.0f, 1.0f);
    mat_fill(upstream, 1.0f);

    /* Analytic gradient. */
    mat_relu(y, x);
    mat_relu_add_grad(g_ana, x, upstream);

    /* Numerical gradient. Compare element by element. */
    for (size_t i = 0; i < 6; i++) {
        float plus  = perturbed_sum(mat_relu, x, y, i, +EPS);
        float minus = perturbed_sum(mat_relu, x, y, i, -EPS);
        float numerical = (plus - minus) / (2.0f * EPS);
        float analytic  = g_ana.data[i];
        /* ReLU gradient is exactly 0 or 1, so absolute tolerance is fine. */
        if (!approx_eq(numerical, analytic, TOL)) return 0;
    }
    return 1;
}

static int gradient_check_softmax(Arena *a, RNG *rng) {
    /* Forward: y = softmax(x). Cost: L = sum(y) = 1 (always).
     * That makes dL/dx = 0 for all x — not a useful gradient check.
     *
     * Instead, use cost L = sum(c * y) for some random fixed c. Then
     * dL/dy = c, and we feed c as the upstream gradient. */
    const size_t N = 5;
    Mat x        = mat_create(a, 1, N);
    Mat y        = mat_create(a, 1, N);
    Mat g_ana    = mat_create(a, 1, N);
    Mat upstream = mat_create(a, 1, N);

    mat_fill_rand(x, rng, -1.0f, 1.0f);
    mat_fill_rand(upstream, rng, 0.0f, 1.0f);  /* random fixed coefficients */

    mat_softmax(y, x);
    mat_softmax_add_grad(g_ana, y, upstream);

    /* Numerical: L = sum_i upstream[i] * softmax(x)[i] */
    for (size_t i = 0; i < N; i++) {
        float saved = x.data[i];

        x.data[i] = saved + EPS;
        mat_softmax(y, x);
        float L_plus = 0;
        for (size_t j = 0; j < N; j++) L_plus += upstream.data[j] * y.data[j];

        x.data[i] = saved - EPS;
        mat_softmax(y, x);
        float L_minus = 0;
        for (size_t j = 0; j < N; j++) L_minus += upstream.data[j] * y.data[j];

        x.data[i] = saved;
        float numerical = (L_plus - L_minus) / (2.0f * EPS);
        float analytic  = g_ana.data[i];
        if (!approx_eq(numerical, analytic, TOL)) return 0;
    }
    return 1;
}

static int gradient_check_mse(Arena *a, RNG *rng) {
    /* L = sum((q - p)^2). dL/dq = 2(q - p). */
    const size_t N = 5;
    Mat p     = mat_create(a, 1, N);
    Mat q     = mat_create(a, 1, N);
    Mat loss  = mat_create(a, 1, N);
    Mat g_ana = mat_create(a, 1, N);
    Mat upstream = mat_create(a, 1, N);
    Mat null_grad = {0};

    mat_fill_rand(p, rng, -1.0f, 1.0f);
    mat_fill_rand(q, rng, -1.0f, 1.0f);
    mat_fill(upstream, 1.0f);

    mat_mse(loss, p, q);
    mat_mse_add_grad(null_grad, g_ana, p, q, upstream);

    for (size_t i = 0; i < N; i++) {
        float saved = q.data[i];

        q.data[i] = saved + EPS;
        mat_mse(loss, p, q);
        float L_plus = mat_sum(loss);

        q.data[i] = saved - EPS;
        mat_mse(loss, p, q);
        float L_minus = mat_sum(loss);

        q.data[i] = saved;
        float numerical = (L_plus - L_minus) / (2.0f * EPS);
        float analytic  = g_ana.data[i];
        if (!approx_eq(numerical, analytic, TOL)) return 0;
    }
    return 1;
}

static int gradient_check_cross_entropy(Arena *a, RNG *rng) {
    /* L = sum(-p * log(q)). dL/dq = -p/q.
     * Use a softmax output as q so q stays in (0, 1) and far from 0. */
    const size_t N = 5;
    Mat logits = mat_create(a, 1, N);
    Mat q      = mat_create(a, 1, N);
    Mat p      = mat_create(a, 1, N);
    Mat loss   = mat_create(a, 1, N);
    Mat g_ana  = mat_create(a, 1, N);
    Mat upstream = mat_create(a, 1, N);
    Mat null_grad = {0};

    mat_fill_rand(logits, rng, -1.0f, 1.0f);
    mat_softmax(q, logits);

    /* p = soft random distribution, normalized. */
    mat_fill_rand(p, rng, 0.1f, 1.0f);
    float p_sum = mat_sum(p);
    mat_scale(p, 1.0f / p_sum);

    mat_fill(upstream, 1.0f);

    mat_cross_entropy(loss, p, q);
    mat_cross_entropy_add_grad(null_grad, g_ana, p, q, upstream);

    for (size_t i = 0; i < N; i++) {
        float saved = q.data[i];

        q.data[i] = saved + EPS;
        mat_cross_entropy(loss, p, q);
        float L_plus = mat_sum(loss);

        q.data[i] = saved - EPS;
        mat_cross_entropy(loss, p, q);
        float L_minus = mat_sum(loss);

        q.data[i] = saved;
        float numerical = (L_plus - L_minus) / (2.0f * EPS);
        float analytic  = g_ana.data[i];
        if (!approx_eq(numerical, analytic, TOL)) return 0;
    }
    return 1;
}

static void test_gradients(Arena *a, RNG *rng) {
    printf("test_gradients (finite-difference checks)\n");
    CHECK(gradient_check_relu(a, rng),          "relu gradient matches finite diff");
    CHECK(gradient_check_softmax(a, rng),       "softmax gradient matches finite diff");
    CHECK(gradient_check_mse(a, rng),           "mse gradient matches finite diff");
    CHECK(gradient_check_cross_entropy(a, rng), "cross-entropy gradient matches finite diff");
}

/* Entry point --------------------------------------------------------------*/

int main(void) {
    Arena a;
    if (!arena_create(&a, 1 << 20)) {  /* 1 MB arena */
        printf("arena_create failed\n");
        return 1;
    }
    RNG rng;
    rng_seed(&rng, 42);

    test_create_and_access(&a);
    test_copy_clear_fill(&a);
    test_sum_argmax_scale(&a);
    test_add_sub(&a);
    test_matmul_nn(&a);
    test_matmul_transposes(&a);
    test_relu(&a);
    test_softmax(&a);
    test_mse(&a);
    test_cross_entropy(&a);
    test_gradients(&a, &rng);

    printf("\n%d / %d tests passed\n", tests_passed, tests_run);

    arena_destroy(&a);
    return (tests_passed == tests_run) ? 0 : 1;
}
