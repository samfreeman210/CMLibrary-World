/* tensor.h - tensor type, op dispatch via function pointers */
#ifndef TENSOR_H
#define TENSOR_H

#include <stddef.h>
#include <stdint.h>
#include "arena.h"
#include "mat.h"

/* Each tensor carries its own forward/backward fn pointers. The op enum is
 * for introspection only — does not drive dispatch. */

#define TENSOR_MAX_INPUTS 2

typedef enum {
    OP_NONE = 0,
    OP_MATMUL,
    OP_ADD,
    OP_SUB,
    OP_RELU,
    OP_SOFTMAX,
    OP_MSE,
    OP_CROSS_ENTROPY,
    OP_CONCAT,
    OP_COUNT
} Op;

typedef enum {
    FLAG_NONE           = 0,
    FLAG_REQUIRES_GRAD  = 1 << 0,
    FLAG_PARAMETER      = 1 << 1,
    FLAG_INPUT          = 1 << 2,
    FLAG_OUTPUT         = 1 << 3,
    FLAG_DESIRED_OUTPUT = 1 << 4,
    FLAG_COST           = 1 << 5
} TensorFlags;

typedef struct Tensor Tensor;

typedef void (*ForwardFn)(Tensor *out);
typedef void (*BackwardFn)(Tensor *out);

struct Tensor {
    Mat value;
    Mat grad;

    Tensor *inputs[TENSOR_MAX_INPUTS];
    int     n_inputs;

    ForwardFn  forward;
    BackwardFn backward;

    Op    op;
    int   flags;

    /* op-specific scratch (currently: concat split point) */
    uint8_t op_data[16];
};

Tensor *tensor_create(Arena *a, size_t rows, size_t cols, int flags);
Tensor *tensor_input(Arena *a, size_t rows, size_t cols);
Tensor *tensor_param(Arena *a, size_t rows, size_t cols);

/* used by op constructors; does NOT set forward/backward — caller must */
Tensor *tensor_internal(Arena *a, size_t rows, size_t cols,
                        Op op, Tensor **inputs, int n_inputs);

static inline int tensor_has_flag(const Tensor *t, TensorFlags flag) {
    return (t->flags & flag) != 0;
}

#endif
