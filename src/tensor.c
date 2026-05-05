/* tensor.c - tensor allocation and helpers */
#include "tensor.h"

#include <string.h>

static Tensor *alloc_tensor(Arena *a) {
    Tensor *t = (Tensor *)arena_push(a, sizeof(Tensor), 1);
    /* arena zero-inits everything; that's the right default for a tensor */
    return t;
}

Tensor *tensor_create(Arena *a, size_t rows, size_t cols, int flags) {
    if (a == NULL || rows == 0 || cols == 0) return NULL;

    Tensor *t = alloc_tensor(a);
    if (t == NULL) return NULL;

    t->value = mat_create(a, rows, cols);
    if (t->value.data == NULL) return NULL;

    t->flags = flags;

    if (flags & FLAG_REQUIRES_GRAD) {
        t->grad = mat_create(a, rows, cols);
        if (t->grad.data == NULL) return NULL;
    }

    return t;
}

Tensor *tensor_input(Arena *a, size_t rows, size_t cols) {
    return tensor_create(a, rows, cols, FLAG_INPUT);
}

Tensor *tensor_param(Arena *a, size_t rows, size_t cols) {
    return tensor_create(a, rows, cols, FLAG_REQUIRES_GRAD | FLAG_PARAMETER);
}

Tensor *tensor_internal(Arena *a, size_t rows, size_t cols,
                        Op op, Tensor **inputs, int n_inputs) {
    if (a == NULL || rows == 0 || cols == 0) return NULL;
    if (n_inputs < 0 || n_inputs > TENSOR_MAX_INPUTS) return NULL;
    if (n_inputs > 0 && inputs == NULL) return NULL;

    /* requires_grad propagates from any input */
    int needs_grad = 0;
    for (int i = 0; i < n_inputs; i++) {
        if (inputs[i] == NULL) return NULL;
        if (tensor_has_flag(inputs[i], FLAG_REQUIRES_GRAD)) {
            needs_grad = 1;
        }
    }

    int flags = needs_grad ? FLAG_REQUIRES_GRAD : FLAG_NONE;
    Tensor *t = tensor_create(a, rows, cols, flags);
    if (t == NULL) return NULL;

    t->op = op;
    t->n_inputs = n_inputs;
    for (int i = 0; i < n_inputs; i++) {
        t->inputs[i] = inputs[i];
    }

    return t;
}
