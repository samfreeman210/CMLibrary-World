#include "mat.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

/* ----- Construction and basic mutation ------------------------------------*/

Mat mat_create(Arena *a, size_t rows, size_t cols) {
    Mat m = {0};   /* zero-initialize: rows=0, cols=0, data=NULL */
    if (a == NULL || rows == 0 || cols == 0) {
        return m;
    }
    m.rows = rows;
    m.cols = cols;
    m.data = (float *)arena_push(a, sizeof(float), rows * cols);
    /* If arena_push fails, m.data is NULL and the caller can detect it. */
    return m;
}

int mat_copy(Mat dst, Mat src) {
    if (dst.rows != src.rows || dst.cols != src.cols) {
        return 0;
    }
    if (dst.data == NULL || src.data == NULL) {
        return 0;
    }
    /* memcpy is fastest for contiguous identical-shape copies. */
    memcpy(dst.data, src.data, sizeof(float) * dst.rows * dst.cols);
    return 1;
}

void mat_clear(Mat m) {
    if (m.data == NULL) return;
    /* memset to 0 produces all-zero floats on every IEEE-754 platform.
     * (The bit pattern 0x00000000 represents +0.0f.) */
    memset(m.data, 0, sizeof(float) * m.rows * m.cols);
}

void mat_fill(Mat m, float value) {
    if (m.data == NULL) return;
    size_t n = m.rows * m.cols;
    for (size_t i = 0; i < n; i++) {
        m.data[i] = value;
    }
}

void mat_fill_rand(Mat m, RNG *rng, float lo, float hi) {
    if (m.data == NULL || rng == NULL) return;
    size_t n = m.rows * m.cols;
    for (size_t i = 0; i < n; i++) {
        m.data[i] = rng_f32_range(rng, lo, hi);
    }
}

/* ----- Reductions and scalar ops ------------------------------------------*/

float mat_sum(Mat m) {
    if (m.data == NULL) return 0.0f;
    size_t n = m.rows * m.cols;
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        sum += m.data[i];
    }
    return sum;
}

size_t mat_argmax(Mat m) {
    if (m.data == NULL || m.rows == 0 || m.cols == 0) {
        return 0;
    }
    size_t n = m.rows * m.cols;
    size_t best = 0;
    float  best_val = m.data[0];
    for (size_t i = 1; i < n; i++) {
        if (m.data[i] > best_val) {
            best_val = m.data[i];
            best = i;
        }
    }
    return best;
}

void mat_scale(Mat m, float scalar) {
    if (m.data == NULL) return;
    size_t n = m.rows * m.cols;
    for (size_t i = 0; i < n; i++) {
        m.data[i] *= scalar;
    }
}

/* ----- Elementwise arithmetic ---------------------------------------------*/

int mat_add(Mat dst, Mat a, Mat b) {
    if (dst.rows != a.rows || dst.cols != a.cols) return 0;
    if (dst.rows != b.rows || dst.cols != b.cols) return 0;
    if (dst.data == NULL || a.data == NULL || b.data == NULL) return 0;

    size_t n = dst.rows * dst.cols;
    for (size_t i = 0; i < n; i++) {
        dst.data[i] = a.data[i] + b.data[i];
    }
    return 1;
}

int mat_sub(Mat dst, Mat a, Mat b) {
    if (dst.rows != a.rows || dst.cols != a.cols) return 0;
    if (dst.rows != b.rows || dst.cols != b.cols) return 0;
    if (dst.data == NULL || a.data == NULL || b.data == NULL) return 0;

    size_t n = dst.rows * dst.cols;
    for (size_t i = 0; i < n; i++) {
        dst.data[i] = a.data[i] - b.data[i];
    }
    return 1;
}

/* ----- Matrix multiplication ----------------------------------------------
 *
 * Four variants based on transpose flags. Each is a separate inner-loop
 * function so the compiler can optimize for the specific access pattern.
 * The dispatcher mat_mul checks shapes and routes to the right kernel.
 *
 * Notation in the kernels:
 *   M = output rows
 *   N = output cols
 *   K = inner dimension being summed over
 *
 * For all kernels: dst[M, N] += A_view[M, K] @ B_view[K, N]
 * where A_view and B_view are A and B with appropriate transpose applied.
 */

/* C = A @ B
 * A: (M, K), B: (K, N), dst: (M, N)
 * Loop order is M, K, N — chosen so the innermost loop walks contiguously
 * across both b's row and dst's row simultaneously. Best cache locality. */
static void matmul_nn(Mat dst, Mat a, Mat b) {
    size_t M = dst.rows;
    size_t N = dst.cols;
    size_t K = a.cols;

    for (size_t i = 0; i < M; i++) {
        for (size_t k = 0; k < K; k++) {
            float a_ik = MAT_AT(a, i, k);
            for (size_t j = 0; j < N; j++) {
                MAT_AT(dst, i, j) += a_ik * MAT_AT(b, k, j);
            }
        }
    }
}

/* C = A @ B^T
 * A: (M, K), B: (N, K), dst: (M, N)
 * B is logically transposed, so we read B[j, k] instead of B[k, j].
 * Loop order M, N, K — both A's row and B's row walk contiguously
 * in the inner loop, accumulating into a single dst element. */
static void matmul_nt(Mat dst, Mat a, Mat b) {
    size_t M = dst.rows;
    size_t N = dst.cols;
    size_t K = a.cols;

    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < N; j++) {
            float sum = 0.0f;
            for (size_t k = 0; k < K; k++) {
                sum += MAT_AT(a, i, k) * MAT_AT(b, j, k);
            }
            MAT_AT(dst, i, j) += sum;
        }
    }
}

/* C = A^T @ B
 * A: (K, M), B: (K, N), dst: (M, N)
 * A is logically transposed, so we read A[k, i] instead of A[i, k].
 * Loop order K, I, J — for fixed k, we walk a row of A and a row of B
 * in the inner loops. */
static void matmul_tn(Mat dst, Mat a, Mat b) {
    size_t M = dst.rows;
    size_t N = dst.cols;
    size_t K = a.rows;

    for (size_t k = 0; k < K; k++) {
        for (size_t i = 0; i < M; i++) {
            float a_ki = MAT_AT(a, k, i);
            for (size_t j = 0; j < N; j++) {
                MAT_AT(dst, i, j) += a_ki * MAT_AT(b, k, j);
            }
        }
    }
}

/* C = A^T @ B^T
 * A: (K, M), B: (N, K), dst: (M, N)
 * Both transposed. Slowest variant due to non-contiguous access on both
 * inputs. Rarely used in practice, included for completeness. */
static void matmul_tt(Mat dst, Mat a, Mat b) {
    size_t M = dst.rows;
    size_t N = dst.cols;
    size_t K = a.rows;

    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < N; j++) {
            float sum = 0.0f;
            for (size_t k = 0; k < K; k++) {
                sum += MAT_AT(a, k, i) * MAT_AT(b, j, k);
            }
            MAT_AT(dst, i, j) += sum;
        }
    }
}

int mat_mul(Mat dst, Mat a, Mat b,
            int zero_dst, int transpose_a, int transpose_b) {
    if (dst.data == NULL || a.data == NULL || b.data == NULL) {
        return 0;
    }

    /* Compute the effective shape of A and B after transposes are applied. */
    size_t a_rows = transpose_a ? a.cols : a.rows;
    size_t a_cols = transpose_a ? a.rows : a.cols;
    size_t b_rows = transpose_b ? b.cols : b.rows;
    size_t b_cols = transpose_b ? b.rows : b.cols;

    /* Inner dimensions must match: A_view.cols == B_view.rows. */
    if (a_cols != b_rows) {
        return 0;
    }
    /* Output shape must match: dst is (A_view.rows, B_view.cols). */
    if (dst.rows != a_rows || dst.cols != b_cols) {
        return 0;
    }

    if (zero_dst) {
        mat_clear(dst);
    }

    /* Pack the two transpose flags into a 2-bit selector. This is just
     * a clean way to dispatch to the right kernel. */
    int kernel = (transpose_a ? 2 : 0) | (transpose_b ? 1 : 0);
    switch (kernel) {
        case 0: matmul_nn(dst, a, b); break;
        case 1: matmul_nt(dst, a, b); break;
        case 2: matmul_tn(dst, a, b); break;
        case 3: matmul_tt(dst, a, b); break;
    }

    return 1;
}

/* ----- Activations --------------------------------------------------------*/

int mat_relu(Mat dst, Mat src) {
    if (dst.rows != src.rows || dst.cols != src.cols) return 0;
    if (dst.data == NULL || src.data == NULL) return 0;

    size_t n = dst.rows * dst.cols;
    for (size_t i = 0; i < n; i++) {
        float x = src.data[i];
        dst.data[i] = x > 0.0f ? x : 0.0f;
    }
    return 1;
}

int mat_relu_add_grad(Mat dst, Mat input, Mat grad) {
    if (dst.rows != input.rows || dst.cols != input.cols) return 0;
    if (dst.rows != grad.rows  || dst.cols != grad.cols)  return 0;
    if (dst.data == NULL || input.data == NULL || grad.data == NULL) return 0;

    /* d/dx relu(x) = 1 if x > 0 else 0
     * Chain rule: dst += grad * (1 if input > 0 else 0)
     * Note we test input, not output. They give the same result for ReLU
     * (since output is 0 exactly when input <= 0), but using input is the
     * standard convention and works for ReLU variants where the boundary
     * differs. */
    size_t n = dst.rows * dst.cols;
    for (size_t i = 0; i < n; i++) {
        if (input.data[i] > 0.0f) {
            dst.data[i] += grad.data[i];
        }
    }
    return 1;
}

int mat_softmax(Mat dst, Mat src) {
    if (dst.rows != src.rows || dst.cols != src.cols) return 0;
    if (dst.data == NULL || src.data == NULL) return 0;

    size_t n = dst.rows * dst.cols;
    if (n == 0) return 1;

    /* Numerical stability trick: subtract max before exponentiating.
     * exp(x_i) / sum(exp(x_j)) == exp(x_i - c) / sum(exp(x_j - c))
     * for any constant c. Choosing c = max(x) keeps all exponents <= 0,
     * preventing overflow when inputs are large.
     *
     * Without this trick, softmax on inputs > ~88 produces inf/inf = NaN. */
    float max_val = src.data[0];
    for (size_t i = 1; i < n; i++) {
        if (src.data[i] > max_val) max_val = src.data[i];
    }

    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        dst.data[i] = expf(src.data[i] - max_val);
        sum += dst.data[i];
    }

    /* Normalize. sum is guaranteed > 0 because at least one term is
     * exp(0) = 1.0 (the max element after subtraction). */
    float inv_sum = 1.0f / sum;
    for (size_t i = 0; i < n; i++) {
        dst.data[i] *= inv_sum;
    }
    return 1;
}

int mat_softmax_add_grad(Mat dst, Mat softmax_out, Mat grad) {
    if (dst.rows != softmax_out.rows || dst.cols != softmax_out.cols) return 0;
    if (dst.rows != grad.rows        || dst.cols != grad.cols)        return 0;
    if (dst.data == NULL || softmax_out.data == NULL || grad.data == NULL) return 0;

    /* Softmax Jacobian element: J[i,j] = s[i] * (delta(i,j) - s[j])
     *   where s = softmax_out and delta is Kronecker delta.
     *
     * Vector-Jacobian product (gradient w.r.t. input) for output i:
     *   din[i] = sum_j J[j,i] * grad[j]    (note J^T because we want input grad)
     *          = sum_j s[j] * (delta(j,i) - s[i]) * grad[j]
     *          = s[i] * grad[i] - s[i] * sum_j s[j] * grad[j]
     *          = s[i] * (grad[i] - sum_j s[j] * grad[j])
     *
     * The expensive part — sum_j s[j] * grad[j] — is the same for every i,
     * so we compute it once outside the loop. O(n) total instead of O(n^2). */
    size_t n = dst.rows * dst.cols;

    float dot = 0.0f;
    for (size_t i = 0; i < n; i++) {
        dot += softmax_out.data[i] * grad.data[i];
    }

    for (size_t i = 0; i < n; i++) {
        dst.data[i] += softmax_out.data[i] * (grad.data[i] - dot);
    }
    return 1;
}

/* ----- Loss functions -----------------------------------------------------*/

int mat_mse(Mat dst, Mat p, Mat q) {
    if (dst.rows != p.rows || dst.cols != p.cols) return 0;
    if (dst.rows != q.rows || dst.cols != q.cols) return 0;
    if (dst.data == NULL || p.data == NULL || q.data == NULL) return 0;

    size_t n = dst.rows * dst.cols;
    for (size_t i = 0; i < n; i++) {
        float diff = q.data[i] - p.data[i];
        dst.data[i] = diff * diff;
    }
    return 1;
}

int mat_mse_add_grad(Mat p_grad, Mat q_grad, Mat p, Mat q, Mat grad) {
    if (p.rows != q.rows || p.cols != q.cols) return 0;
    if (p.rows != grad.rows || p.cols != grad.cols) return 0;
    if (p.data == NULL || q.data == NULL || grad.data == NULL) return 0;

    size_t n = p.rows * p.cols;

    /* d/dq (q - p)^2 = 2(q - p) */
    if (q_grad.data != NULL) {
        if (q_grad.rows != p.rows || q_grad.cols != p.cols) return 0;
        for (size_t i = 0; i < n; i++) {
            q_grad.data[i] += 2.0f * (q.data[i] - p.data[i]) * grad.data[i];
        }
    }

    /* d/dp (q - p)^2 = -2(q - p) = 2(p - q)
     * Rarely used (target usually doesn't need gradient) but provided for
     * completeness. */
    if (p_grad.data != NULL) {
        if (p_grad.rows != p.rows || p_grad.cols != p.cols) return 0;
        for (size_t i = 0; i < n; i++) {
            p_grad.data[i] += 2.0f * (p.data[i] - q.data[i]) * grad.data[i];
        }
    }

    return 1;
}

int mat_cross_entropy(Mat dst, Mat p, Mat q) {
    if (dst.rows != p.rows || dst.cols != p.cols) return 0;
    if (dst.rows != q.rows || dst.cols != q.cols) return 0;
    if (dst.data == NULL || p.data == NULL || q.data == NULL) return 0;

    size_t n = dst.rows * dst.cols;
    for (size_t i = 0; i < n; i++) {
        /* Common case: p[i] = 0 means class i is not the target.
         * 0 * log(anything) is mathematically 0, but log(0) is -inf, and
         * 0 * -inf is NaN in IEEE float. Short-circuit to 0 to avoid that. */
        if (p.data[i] == 0.0f) {
            dst.data[i] = 0.0f;
        } else {
            /* If q[i] is 0 here, logf(0) = -inf and we propagate inf. That's
             * a real bug in the caller — q should come from softmax, which
             * never produces exact 0. We don't defend against it because
             * silently masking the bug is worse than crashing on it. */
            dst.data[i] = -p.data[i] * logf(q.data[i]);
        }
    }
    return 1;
}

int mat_cross_entropy_add_grad(Mat p_grad, Mat q_grad, Mat p, Mat q, Mat grad) {
    if (p.rows != q.rows || p.cols != q.cols) return 0;
    if (p.rows != grad.rows || p.cols != grad.cols) return 0;
    if (p.data == NULL || q.data == NULL || grad.data == NULL) return 0;

    size_t n = p.rows * p.cols;

    /* d/dq -p*log(q) = -p/q */
    if (q_grad.data != NULL) {
        if (q_grad.rows != p.rows || q_grad.cols != p.cols) return 0;
        for (size_t i = 0; i < n; i++) {
            if (p.data[i] == 0.0f) continue;  /* gradient is 0 here */
            q_grad.data[i] += -p.data[i] / q.data[i] * grad.data[i];
        }
    }

    /* d/dp -p*log(q) = -log(q) */
    if (p_grad.data != NULL) {
        if (p_grad.rows != p.rows || p_grad.cols != p.cols) return 0;
        for (size_t i = 0; i < n; i++) {
            p_grad.data[i] += -logf(q.data[i]) * grad.data[i];
        }
    }

    return 1;
}
