/* ops.h - per-op tensor constructors */
#ifndef OPS_H
#define OPS_H

#include "tensor.h"
#include "arena.h"

/* Each constructor allocates the output tensor (value and grad if needed),
 * links inputs, and sets forward/backward fn pointers. The forward
 * computation does NOT run until program_forward walks the compiled graph.
 * Returns NULL on shape mismatch or allocation failure. */

Tensor *tensor_matmul(Arena *arena, Tensor *a, Tensor *b);
Tensor *tensor_add(Arena *arena, Tensor *a, Tensor *b);
Tensor *tensor_sub(Arena *arena, Tensor *a, Tensor *b);

Tensor *tensor_relu(Arena *arena, Tensor *x);
Tensor *tensor_softmax(Arena *arena, Tensor *x);

/* p is target, q is prediction */
Tensor *tensor_mse(Arena *arena, Tensor *p, Tensor *q);
Tensor *tensor_cross_entropy(Arena *arena, Tensor *p, Tensor *q);

/* concat two column vectors end-to-end; out shape is (a.rows + b.rows, 1).
 * for the world model: concat(state, action) → input vector. */
Tensor *tensor_concat(Arena *arena, Tensor *a, Tensor *b);

#endif
