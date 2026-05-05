/* ops.c - per-op forward/backward implementations */
#include "ops.h"
#include "mat.h"

#include <stddef.h>
#include <string.h>

/* backward funcs always accumulate into input grads (zero_dst=0) — a tensor
 * may feed multiple downstream ops and their gradients must sum. */

/* ----- matmul -----------------------------------------------------------*/

static void matmul_forward(Tensor *t) {
    mat_mul(t->value, t->inputs[0]->value, t->inputs[1]->value, 1, 0, 0);
}

static void matmul_backward(Tensor *t) {
    /* t = a @ b  =>  da = t.grad @ b^T,  db = a^T @ t.grad */
    Tensor *a = t->inputs[0];
    Tensor *b = t->inputs[1];

    if (a->grad.data != NULL) {
        mat_mul(a->grad, t->grad, b->value, 0, 0, 1);
    }
    if (b->grad.data != NULL) {
        mat_mul(b->grad, a->value, t->grad, 0, 1, 0);
    }
}

Tensor *tensor_matmul(Arena *arena, Tensor *a, Tensor *b) {
    if (a == NULL || b == NULL) return NULL;
    if (a->value.cols != b->value.rows) return NULL;

    Tensor *inputs[2] = { a, b };
    Tensor *out = tensor_internal(arena, a->value.rows, b->value.cols,
                                   OP_MATMUL, inputs, 2);
    if (out == NULL) return NULL;

    out->forward  = matmul_forward;
    out->backward = matmul_backward;
    return out;
}

/* ----- add --------------------------------------------------------------*/

static void add_forward(Tensor *t) {
    mat_add(t->value, t->inputs[0]->value, t->inputs[1]->value);
}

static void add_backward(Tensor *t) {
    Tensor *a = t->inputs[0];
    Tensor *b = t->inputs[1];

    if (a->grad.data != NULL) {
        mat_add(a->grad, a->grad, t->grad);
    }
    if (b->grad.data != NULL) {
        mat_add(b->grad, b->grad, t->grad);
    }
}

Tensor *tensor_add(Arena *arena, Tensor *a, Tensor *b) {
    if (a == NULL || b == NULL) return NULL;
    if (a->value.rows != b->value.rows) return NULL;
    if (a->value.cols != b->value.cols) return NULL;

    Tensor *inputs[2] = { a, b };
    Tensor *out = tensor_internal(arena, a->value.rows, a->value.cols,
                                   OP_ADD, inputs, 2);
    if (out == NULL) return NULL;

    out->forward  = add_forward;
    out->backward = add_backward;
    return out;
}

/* ----- sub --------------------------------------------------------------*/

static void sub_forward(Tensor *t) {
    mat_sub(t->value, t->inputs[0]->value, t->inputs[1]->value);
}

static void sub_backward(Tensor *t) {
    Tensor *a = t->inputs[0];
    Tensor *b = t->inputs[1];

    if (a->grad.data != NULL) {
        mat_add(a->grad, a->grad, t->grad);
    }
    if (b->grad.data != NULL) {
        mat_sub(b->grad, b->grad, t->grad);
    }
}

Tensor *tensor_sub(Arena *arena, Tensor *a, Tensor *b) {
    if (a == NULL || b == NULL) return NULL;
    if (a->value.rows != b->value.rows) return NULL;
    if (a->value.cols != b->value.cols) return NULL;

    Tensor *inputs[2] = { a, b };
    Tensor *out = tensor_internal(arena, a->value.rows, a->value.cols,
                                   OP_SUB, inputs, 2);
    if (out == NULL) return NULL;

    out->forward  = sub_forward;
    out->backward = sub_backward;
    return out;
}

/* ----- relu -------------------------------------------------------------*/

static void relu_forward(Tensor *t) {
    mat_relu(t->value, t->inputs[0]->value);
}

static void relu_backward(Tensor *t) {
    Tensor *x = t->inputs[0];
    if (x->grad.data == NULL) return;
    mat_relu_add_grad(x->grad, x->value, t->grad);
}

Tensor *tensor_relu(Arena *arena, Tensor *x) {
    if (x == NULL) return NULL;

    Tensor *inputs[1] = { x };
    Tensor *out = tensor_internal(arena, x->value.rows, x->value.cols,
                                   OP_RELU, inputs, 1);
    if (out == NULL) return NULL;

    out->forward  = relu_forward;
    out->backward = relu_backward;
    return out;
}

/* ----- softmax ----------------------------------------------------------*/

static void softmax_forward(Tensor *t) {
    mat_softmax(t->value, t->inputs[0]->value);
}

static void softmax_backward(Tensor *t) {
    /* softmax grad depends on output, not input — read t->value */
    Tensor *x = t->inputs[0];
    if (x->grad.data == NULL) return;
    mat_softmax_add_grad(x->grad, t->value, t->grad);
}

Tensor *tensor_softmax(Arena *arena, Tensor *x) {
    if (x == NULL) return NULL;

    Tensor *inputs[1] = { x };
    Tensor *out = tensor_internal(arena, x->value.rows, x->value.cols,
                                   OP_SOFTMAX, inputs, 1);
    if (out == NULL) return NULL;

    out->forward  = softmax_forward;
    out->backward = softmax_backward;
    return out;
}

/* ----- mse --------------------------------------------------------------*/

static void mse_forward(Tensor *t) {
    mat_mse(t->value, t->inputs[0]->value, t->inputs[1]->value);
}

static void mse_backward(Tensor *t) {
    Tensor *p = t->inputs[0];
    Tensor *q = t->inputs[1];

    /* null Mat for inputs that don't need grad — mat_*_add_grad skips them */
    Mat null_mat = {0};
    Mat p_grad = (p->grad.data != NULL) ? p->grad : null_mat;
    Mat q_grad = (q->grad.data != NULL) ? q->grad : null_mat;

    mat_mse_add_grad(p_grad, q_grad, p->value, q->value, t->grad);
}

Tensor *tensor_mse(Arena *arena, Tensor *p, Tensor *q) {
    if (p == NULL || q == NULL) return NULL;
    if (p->value.rows != q->value.rows) return NULL;
    if (p->value.cols != q->value.cols) return NULL;

    Tensor *inputs[2] = { p, q };
    Tensor *out = tensor_internal(arena, p->value.rows, p->value.cols,
                                   OP_MSE, inputs, 2);
    if (out == NULL) return NULL;

    out->forward  = mse_forward;
    out->backward = mse_backward;
    return out;
}

/* ----- cross-entropy ----------------------------------------------------*/

static void ce_forward(Tensor *t) {
    mat_cross_entropy(t->value, t->inputs[0]->value, t->inputs[1]->value);
}

static void ce_backward(Tensor *t) {
    Tensor *p = t->inputs[0];
    Tensor *q = t->inputs[1];

    Mat null_mat = {0};
    Mat p_grad = (p->grad.data != NULL) ? p->grad : null_mat;
    Mat q_grad = (q->grad.data != NULL) ? q->grad : null_mat;

    mat_cross_entropy_add_grad(p_grad, q_grad, p->value, q->value, t->grad);
}

Tensor *tensor_cross_entropy(Arena *arena, Tensor *p, Tensor *q) {
    if (p == NULL || q == NULL) return NULL;
    if (p->value.rows != q->value.rows) return NULL;
    if (p->value.cols != q->value.cols) return NULL;

    Tensor *inputs[2] = { p, q };
    Tensor *out = tensor_internal(arena, p->value.rows, p->value.cols,
                                   OP_CROSS_ENTROPY, inputs, 2);
    if (out == NULL) return NULL;

    out->forward  = ce_forward;
    out->backward = ce_backward;
    return out;
}

/* ----- concat -----------------------------------------------------------*/

/* column-vector only: a (Ra, 1) and b (Rb, 1) -> out (Ra+Rb, 1).
 * backward: gradient is a literal slice — d(out[i])/d(in[i]) = 1 in range. */

typedef struct {
    size_t split;
} ConcatData;

static void concat_forward(Tensor *t) {
    Tensor *a = t->inputs[0];
    Tensor *b = t->inputs[1];
    size_t a_bytes = a->value.rows * sizeof(float);
    size_t b_bytes = b->value.rows * sizeof(float);

    memcpy(t->value.data,                  a->value.data, a_bytes);
    memcpy(t->value.data + a->value.rows,  b->value.data, b_bytes);
}

static void concat_backward(Tensor *t) {
    Tensor *a = t->inputs[0];
    Tensor *b = t->inputs[1];
    ConcatData *cd = (ConcatData *)t->op_data;
    size_t split = cd->split;

    if (a->grad.data != NULL) {
        for (size_t i = 0; i < split; i++) {
            a->grad.data[i] += t->grad.data[i];
        }
    }
    if (b->grad.data != NULL) {
        size_t b_size = b->value.rows;
        for (size_t i = 0; i < b_size; i++) {
            b->grad.data[i] += t->grad.data[split + i];
        }
    }
}

Tensor *tensor_concat(Arena *arena, Tensor *a, Tensor *b) {
    if (a == NULL || b == NULL) return NULL;
    if (a->value.cols != 1 || b->value.cols != 1) return NULL;

    size_t out_rows = a->value.rows + b->value.rows;

    Tensor *inputs[2] = { a, b };
    Tensor *out = tensor_internal(arena, out_rows, 1,
                                   OP_CONCAT, inputs, 2);
    if (out == NULL) return NULL;

    ConcatData *cd = (ConcatData *)out->op_data;
    cd->split = a->value.rows;

    out->forward  = concat_forward;
    out->backward = concat_backward;
    return out;
}
