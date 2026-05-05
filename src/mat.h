/* mat.h - row-major float matrices, arena-allocated */
#ifndef MAT_H
#define MAT_H

#include <stddef.h>
#include "arena.h"
#include "random.h"

/* int returns: 1 = ok, 0 = shape mismatch / null.
 * "_add_grad" suffix means accumulate into dst (do not zero first). */

typedef struct {
    size_t rows;
    size_t cols;
    float *data;
} Mat;

#define MAT_AT(m, r, c) ((m).data[(r) * (m).cols + (c)])

Mat    mat_create(Arena *a, size_t rows, size_t cols);
int    mat_copy(Mat dst, Mat src);
void   mat_clear(Mat m);
void   mat_fill(Mat m, float value);
void   mat_fill_rand(Mat m, RNG *rng, float lo, float hi);

float  mat_sum(Mat m);
size_t mat_argmax(Mat m);
void   mat_scale(Mat m, float scalar);

int    mat_add(Mat dst, Mat a, Mat b);
int    mat_sub(Mat dst, Mat a, Mat b);

/* dst = (transpose_a ? a^T : a) @ (transpose_b ? b^T : b)
 * zero_dst=0 accumulates into dst (used for gradient accumulation). */
int    mat_mul(Mat dst, Mat a, Mat b,
               int zero_dst, int transpose_a, int transpose_b);

int    mat_relu(Mat dst, Mat src);
/* `input` is the input to relu (not its output). */
int    mat_relu_add_grad(Mat dst, Mat input, Mat grad);

int    mat_softmax(Mat dst, Mat src);
/* `softmax_out` is the output of softmax (not its input). */
int    mat_softmax_add_grad(Mat dst, Mat softmax_out, Mat grad);

/* losses write per-element values; sum yourself for a scalar.
 * convention: p = target, q = prediction. */
int    mat_mse(Mat dst, Mat p, Mat q);
int    mat_mse_add_grad(Mat p_grad, Mat q_grad, Mat p, Mat q, Mat grad);

/* q[i] must be in (0, 1] — pass softmax output, never raw logits. */
int    mat_cross_entropy(Mat dst, Mat p, Mat q);
int    mat_cross_entropy_add_grad(Mat p_grad, Mat q_grad, Mat p, Mat q, Mat grad);

#endif
