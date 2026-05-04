#ifndef OPS_H
#define OPS_H

#include "tensor.h"
#include "arena.h"

/*
 * Op constructors.
 *
 * Each function builds a new Tensor representing the result of applying an op
 * to one or more input tensors. The returned tensor:
 *   - has its value matrix allocated (but not yet computed)
 *   - has its grad matrix allocated iff any input requires grad
 *   - has forward/backward function pointers set
 *   - is linked to its input tensors so the autograd engine can traverse
 *
 * The actual forward computation does NOT happen at construction. It happens
 * when program_forward() walks the compiled program and calls each tensor's
 * forward() function pointer.
 *
 * All constructors return NULL on shape mismatch or allocation failure.
 */

/* ----- Linear algebra -----------------------------------------------------*/

/* Matrix multiplication: out = a @ b
 * Requires a.cols == b.rows. Output shape is (a.rows, b.cols). */
Tensor *tensor_matmul(Arena *arena, Tensor *a, Tensor *b);

/* Elementwise addition: out = a + b. Same shape required. */
Tensor *tensor_add(Arena *arena, Tensor *a, Tensor *b);

/* Elementwise subtraction: out = a - b. Same shape required. */
Tensor *tensor_sub(Arena *arena, Tensor *a, Tensor *b);

/* ----- Activations (next sub-chunk) ---------------------------------------*/

Tensor *tensor_relu(Arena *arena, Tensor *x);
Tensor *tensor_softmax(Arena *arena, Tensor *x);

/* ----- Losses (sub-chunk after) -------------------------------------------*/

/* MSE: out[i] = (q[i] - p[i])^2. p is target, q is prediction. Same shape. */
Tensor *tensor_mse(Arena *arena, Tensor *p, Tensor *q);

/* Cross-entropy: out[i] = -p[i] * log(q[i]). p target, q predicted (softmax). */
Tensor *tensor_cross_entropy(Arena *arena, Tensor *p, Tensor *q);

/* ----- Concatenation ------------------------------------------------------*/

/* Concatenate two vectors end-to-end.
 * a and b must both be column vectors (cols == 1).
 * Result is a column vector of shape (a.rows + b.rows, 1).
 * For the world model: tensor_concat(state, action) → input vector. */
Tensor *tensor_concat(Arena *arena, Tensor *a, Tensor *b);

#endif /* OPS_H */
