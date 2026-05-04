#ifndef TENSOR_H
#define TENSOR_H

#include <stddef.h>
#include <stdint.h>
#include "arena.h"
#include "mat.h"

/*
 * Tensor: a node in the autograd computation graph.
 *
 * A Tensor wraps a Mat (its value), a gradient Mat (allocated only if
 * requires_grad is set), and bookkeeping for the autograd engine: pointers
 * to input tensors, an op identity for introspection, and function pointers
 * for forward/backward dispatch.
 *
 * Memory: every Tensor and its associated Mats are allocated from a model
 * arena. Tensors live for the lifetime of the model. There is no per-tensor
 * cleanup; destroying the arena destroys every tensor in it.
 *
 * Dispatch: each Tensor carries its own forward and backward function
 * pointers, set by the constructor that created it. The autograd engine
 * calls them via t->forward(t) and t->backward(t) — no central op table.
 * The op enum exists for debugging and gradient checking, not for dispatch.
 */

/* Maximum inputs an op can have. Binary ops use both, unary ops use only
 * inputs[0], leaf tensors (parameters, inputs) use neither. Bumping this
 * to 3 would let us add ops with three inputs (e.g., fused multiply-add)
 * without changing the struct layout. */
#define TENSOR_MAX_INPUTS 2

/* Op identity. For introspection only — does not drive dispatch. */
typedef enum {
    OP_NONE = 0,        /* leaf node (input, parameter, or constant)         */
    OP_MATMUL,
    OP_ADD,
    OP_SUB,
    OP_RELU,
    OP_SOFTMAX,
    OP_MSE,
    OP_CROSS_ENTROPY,
    OP_CONCAT,
    OP_COUNT            /* sentinel for size of the enum                     */
} Op;

/* Flags. Bitfield identifying special tensors and their behavior.
 * Combine with bitwise OR. */
typedef enum {
    FLAG_NONE           = 0,
    FLAG_REQUIRES_GRAD  = 1 << 0,  /* allocate grad mat; participate in backward */
    FLAG_PARAMETER      = 1 << 1,  /* updated by optimizer; grad accumulates    */
    FLAG_INPUT          = 1 << 2,  /* model input; its value is set per-batch   */
    FLAG_OUTPUT         = 1 << 3,  /* network output                            */
    FLAG_DESIRED_OUTPUT = 1 << 4,  /* training target                           */
    FLAG_COST           = 1 << 5   /* loss value; backward starts here          */
} TensorFlags;

/* Forward declaration so Tensor can hold function pointers that take Tensor*. */
typedef struct Tensor Tensor;

/* Function pointer types for forward and backward dispatch.
 * Both take only the output Tensor; everything they need (input values,
 * upstream gradient, output value) is reachable from `out`. */
typedef void (*ForwardFn)(Tensor *out);
typedef void (*BackwardFn)(Tensor *out);

struct Tensor {
    /* Data. */
    Mat value;
    Mat grad;                          /* zero-initialized Mat if no grad needed */

    /* Graph structure. */
    Tensor *inputs[TENSOR_MAX_INPUTS]; /* parents in the graph; NULL for leaves   */
    int     n_inputs;                  /* number of valid entries in inputs[]    */

    /* Dispatch. */
    ForwardFn  forward;                /* NULL for leaf tensors                  */
    BackwardFn backward;               /* NULL for leaves and non-grad tensors   */

    /* Identity. */
    Op    op;                          /* introspection only                     */
    int   flags;                       /* bitwise OR of TensorFlags              */

    /* Op-specific scratch. Used by ops that need extra state at backward time
     * (currently only concat, which needs to know split sizes). 16 bytes is
     * enough for a few size_t values. Keeping this as raw bytes lets ops
     * cast it to whatever struct they need without inflating the Tensor size
     * for ops that don't use it. */
    uint8_t op_data[16];
};

/* ----- Constructors -------------------------------------------------------*/

/* Allocate a leaf tensor from the arena. Op is OP_NONE, no inputs, no
 * forward/backward functions. Used internally by tensor_input and
 * tensor_param; ops construct intermediate tensors via their own helpers
 * in ops.c.
 *
 * If FLAG_REQUIRES_GRAD is set in flags, also allocates the grad Mat.
 * Returns NULL if any allocation fails. */
Tensor *tensor_create(Arena *a, size_t rows, size_t cols, int flags);

/* Convenience constructor for input tensors (data fed in per-batch).
 * Equivalent to tensor_create(a, rows, cols, FLAG_INPUT). */
Tensor *tensor_input(Arena *a, size_t rows, size_t cols);

/* Convenience constructor for parameter tensors (weights/biases trained by
 * the optimizer). Equivalent to:
 *   tensor_create(a, rows, cols, FLAG_REQUIRES_GRAD | FLAG_PARAMETER);
 *
 * The value mat is zero-initialized; the caller is responsible for filling
 * with random initialization (e.g., mat_fill_rand) before training. */
Tensor *tensor_param(Arena *a, size_t rows, size_t cols);

/* Internal: used by op constructors in ops.c. Allocates an intermediate
 * tensor with given shape, sets its op identity, links inputs, and sets
 * up requires_grad based on input flags (if any input requires grad,
 * the output does too).
 *
 * Does NOT set forward/backward — the caller op must do that. */
Tensor *tensor_internal(Arena *a, size_t rows, size_t cols,
                        Op op, Tensor **inputs, int n_inputs);

/* ----- Helpers ------------------------------------------------------------*/

/* Returns 1 if the given flag is set on the tensor. */
static inline int tensor_has_flag(const Tensor *t, TensorFlags flag) {
    return (t->flags & flag) != 0;
}

#endif /* TENSOR_H */
