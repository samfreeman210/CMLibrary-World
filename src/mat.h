#ifndef MAT_H
#define MAT_H

#include <stddef.h>
#include "arena.h"
#include "random.h"

/*
 * Matrix layer.
 *
 * 2D dense matrices of float, row-major, stored contiguously.
 * All matrices are allocated from arenas — no individual free.
 *
 * Conventions:
 * - Functions returning int return 1 on success, 0 on failure (size mismatch,
 *   null pointer, etc).
 * - Output matrices are passed as the first argument by convention,
 *   matching memcpy/strcpy.
 * - "_add_grad" suffix means: add the computed gradient to the destination
 *   matrix (do not zero it first). This lets gradients accumulate across
 *   training samples in a batch.
 */

typedef struct {
    size_t rows;
    size_t cols;
    float *data;   /* rows * cols floats, row-major: data[r*cols + c] */
} Mat;

/* Element access. Macro because we want it inlined and used in hot loops. */
#define MAT_AT(m, r, c) ((m).data[(r) * (m).cols + (c)])

/* ----- Construction and basic mutation ------------------------------------*/

/* Allocate a rows x cols matrix from the arena. Returns a Mat with
 * data = NULL if allocation fails. */
Mat mat_create(Arena *a, size_t rows, size_t cols);

/* Copy src into dst. Both must have the same shape. */
int mat_copy(Mat dst, Mat src);

/* Set every element to 0.0f. */
void mat_clear(Mat m);

/* Set every element to the given value. */
void mat_fill(Mat m, float value);

/* Fill every element with a uniform random value in [lo, hi). */
void mat_fill_rand(Mat m, RNG *rng, float lo, float hi);

/* ----- Reductions and scalar ops ------------------------------------------*/

/* Sum of all elements. */
float mat_sum(Mat m);

/* Index of the largest element, treating m as a flat row-major array.
 * Returns 0 for empty matrices. Useful for argmax-style classification. */
size_t mat_argmax(Mat m);

/* Multiply every element by scalar in place. */
void mat_scale(Mat m, float scalar);

/* ----- Elementwise arithmetic ---------------------------------------------*/

/* dst = a + b, all same shape. */
int mat_add(Mat dst, Mat a, Mat b);

/* dst = a - b, all same shape. */
int mat_sub(Mat dst, Mat a, Mat b);

/* ----- Matrix multiplication ----------------------------------------------*/
/* Implemented in sub-chunk 3b. */

/* dst = (transpose_a ? a^T : a) @ (transpose_b ? b^T : b)
 * If zero_dst is 1, dst is cleared before the multiplication.
 * If zero_dst is 0, the result is added to dst (useful for gradient accumulation).
 *
 * Shape constraints depend on the transpose flags. Returns 1 on success,
 * 0 on shape mismatch. */
int mat_mul(Mat dst, Mat a, Mat b,
            int zero_dst, int transpose_a, int transpose_b);

/* ----- Activations --------------------------------------------------------*/

/* dst[i] = max(0, src[i]). Same shape required. */
int mat_relu(Mat dst, Mat src);

/* Add the ReLU gradient to dst:
 *   dst[i] += grad[i]  if input[i] > 0
 *   dst[i] += 0        otherwise
 * `input` is the matrix that was fed INTO the relu (not the relu's output).
 * `grad` is the gradient flowing back from downstream.
 * dst, input, and grad must all have the same shape. */
int mat_relu_add_grad(Mat dst, Mat input, Mat grad);

/* dst = softmax(src), applied to the entire matrix as a single flat vector.
 * For our use case, src will always be a 1xN or Nx1 vector representing
 * unnormalized class scores ("logits"). */
int mat_softmax(Mat dst, Mat src);

/* Add the softmax gradient to dst.
 * `softmax_out` is the OUTPUT of softmax (not its input).
 * `grad` is the gradient flowing back.
 *
 * Softmax's Jacobian is dense: every output depends on every input.
 * For input/output of length N, the Jacobian J has shape (N, N) where
 *   J[i, j] = softmax_out[i] * (delta(i,j) - softmax_out[j])
 * The gradient w.r.t. input is J^T @ grad. We compute this without
 * materializing J. */
int mat_softmax_add_grad(Mat dst, Mat softmax_out, Mat grad);

/* ----- Loss functions -----------------------------------------------------*/

/* Mean Squared Error.
 * dst[i] = (q[i] - p[i])^2 for each element.
 *
 * Note: this writes per-element squared errors, not a scalar. The autograd
 * framework treats the final output as if its sum is the loss, so writing
 * per-element values gives correct gradients while preserving information
 * about which elements contributed most. Sum the result yourself if you
 * want a scalar loss for reporting.
 *
 * p and q are typically: p = target, q = network prediction. */
int mat_mse(Mat dst, Mat p, Mat q);

/* Add MSE gradient to dst.
 *   d/dq (q - p)^2 = 2 * (q - p)
 *
 * grad is the upstream gradient (typically a 1xN matrix of ones if MSE is
 * the final loss). p and q are the same matrices passed to mat_mse forward.
 *
 * If p_grad is non-NULL, add gradient w.r.t. p.
 * If q_grad is non-NULL, add gradient w.r.t. q.
 * Most common case: p is the target (no gradient needed, pass NULL),
 *                   q is the prediction (gradient flows back through it). */
int mat_mse_add_grad(Mat p_grad, Mat q_grad, Mat p, Mat q, Mat grad);

/* Cross-entropy.
 * dst[i] = -p[i] * log(q[i])  (or 0 if p[i] == 0)
 *
 * p is typically the target distribution (often one-hot).
 * q is typically the predicted distribution (output of softmax).
 * Sum the result yourself to get scalar loss.
 *
 * Important: q[i] must be in (0, 1]. Pass the output of softmax, never raw
 * logits. log(0) is undefined. */
int mat_cross_entropy(Mat dst, Mat p, Mat q);

/* Add cross-entropy gradient to dst.
 *   d/dp -p*log(q) = -log(q)
 *   d/dq -p*log(q) = -p/q
 *
 * Same pass-NULL convention as mat_mse_add_grad. */
int mat_cross_entropy_add_grad(Mat p_grad, Mat q_grad, Mat p, Mat q, Mat grad);

#endif /* MAT_H */
