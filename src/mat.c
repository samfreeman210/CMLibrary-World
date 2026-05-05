/* mat.c - matrix operations */
#include "mat.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

Mat mat_create(Arena *a, size_t rows, size_t cols) {
    Mat m = {0};
    if (a == NULL || rows == 0 || cols == 0) {
        return m;
    }
    m.rows = rows;
    m.cols = cols;
    m.data = (float *)arena_push(a, sizeof(float), rows * cols);
    return m;
}

int mat_copy(Mat dst, Mat src) {
    if (dst.rows != src.rows || dst.cols != src.cols) {
        return 0;
    }
    if (dst.data == NULL || src.data == NULL) {
        return 0;
    }
    memcpy(dst.data, src.data, sizeof(float) * dst.rows * dst.cols);
    return 1;
}

void mat_clear(Mat m) {
    if (m.data == NULL) return;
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

/* Four matmul kernels. M = output rows, N = output cols, K = inner dim.
 * Loop order picked per kernel for inner-loop contiguity. */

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

    size_t a_rows = transpose_a ? a.cols : a.rows;
    size_t a_cols = transpose_a ? a.rows : a.cols;
    size_t b_rows = transpose_b ? b.cols : b.rows;
    size_t b_cols = transpose_b ? b.rows : b.cols;

    if (a_cols != b_rows) {
        return 0;
    }
    if (dst.rows != a_rows || dst.cols != b_cols) {
        return 0;
    }

    if (zero_dst) {
        mat_clear(dst);
    }

    int kernel = (transpose_a ? 2 : 0) | (transpose_b ? 1 : 0);
    switch (kernel) {
        case 0: matmul_nn(dst, a, b); break;
        case 1: matmul_nt(dst, a, b); break;
        case 2: matmul_tn(dst, a, b); break;
        case 3: matmul_tt(dst, a, b); break;
    }

    return 1;
}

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

    /* subtract max before exp to avoid overflow on large inputs */
    float max_val = src.data[0];
    for (size_t i = 1; i < n; i++) {
        if (src.data[i] > max_val) max_val = src.data[i];
    }

    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        dst.data[i] = expf(src.data[i] - max_val);
        sum += dst.data[i];
    }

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

    /* J[i,j] = s[i] * (delta(i,j) - s[j]); din[i] = s[i] * (g[i] - sum_j s[j] g[j]).
     * The dot is the same for every i, so compute once. O(n) instead of O(n^2). */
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

    if (q_grad.data != NULL) {
        if (q_grad.rows != p.rows || q_grad.cols != p.cols) return 0;
        for (size_t i = 0; i < n; i++) {
            q_grad.data[i] += 2.0f * (q.data[i] - p.data[i]) * grad.data[i];
        }
    }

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
        /* p=0 short-circuits to 0; otherwise 0 * log(0) = NaN */
        if (p.data[i] == 0.0f) {
            dst.data[i] = 0.0f;
        } else {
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

    if (q_grad.data != NULL) {
        if (q_grad.rows != p.rows || q_grad.cols != p.cols) return 0;
        for (size_t i = 0; i < n; i++) {
            if (p.data[i] == 0.0f) continue;
            q_grad.data[i] += -p.data[i] / q.data[i] * grad.data[i];
        }
    }

    if (p_grad.data != NULL) {
        if (p_grad.rows != p.rows || p_grad.cols != p.cols) return 0;
        for (size_t i = 0; i < n; i++) {
            p_grad.data[i] += -logf(q.data[i]) * grad.data[i];
        }
    }

    return 1;
}
