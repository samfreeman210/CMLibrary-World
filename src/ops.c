#include "ops.h"
#include "mat.h"

#include <stddef.h>
#include <string.h>

/*
 * Pattern for every op:
 *
 *   Constructor (tensor_xxx):
 *     1. Validate input shapes.
 *     2. Compute output shape.
 *     3. Call tensor_internal to allocate the output tensor and link inputs.
 *     4. Set forward and backward function pointers.
 *     5. Return.
 *
 *   Forward (xxx_forward):
 *     Read from t->inputs[i]->value, write to t->value.
 *     No allocation, no I/O.
 *
 *   Backward (xxx_backward):
 *     Read from t->grad (upstream gradient flowing in).
 *     Read from t->inputs[i]->value (and t->value if needed).
 *     Add contributions to t->inputs[i]->grad (only if input has grad allocated).
 *     Never overwrite — always accumulate, because a tensor may be used in
 *     multiple downstream ops and gradients from each path must sum.
 */

/* ----- Matmul -------------------------------------------------------------*/

static void matmul_forward(Tensor *t) {
    /* out = a @ b, no transposes, zero output before writing. */
    mat_mul(t->value, t->inputs[0]->value, t->inputs[1]->value,
            /*zero_dst=*/1, /*transpose_a=*/0, /*transpose_b=*/0);
}

static void matmul_backward(Tensor *t) {
    /* Forward was: t = a @ b
     * Backward identities (standard, derivable in a few lines via index notation):
     *   da = t.grad @ b^T
     *   db = a^T @ t.grad
     *
     * We add to existing grads (zero_dst=0) because a or b may be used in
     * multiple ops; the engine clears non-parameter grads before each backward
     * pass, but during a backward walk this op may run before sibling ops
     * that also contribute to a and b. */
    Tensor *a = t->inputs[0];
    Tensor *b = t->inputs[1];

    if (a->grad.data != NULL) {
        /* a.grad += t.grad @ b^T */
        mat_mul(a->grad, t->grad, b->value,
                /*zero_dst=*/0, /*transpose_a=*/0, /*transpose_b=*/1);
    }
    if (b->grad.data != NULL) {
        /* b.grad += a^T @ t.grad */
        mat_mul(b->grad, a->value, t->grad,
                /*zero_dst=*/0, /*transpose_a=*/1, /*transpose_b=*/0);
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

/* ----- Elementwise add ----------------------------------------------------*/

static void add_forward(Tensor *t) {
    mat_add(t->value, t->inputs[0]->value, t->inputs[1]->value);
}

static void add_backward(Tensor *t) {
    /* Forward: t = a + b. Both partials are 1.
     * Chain rule: a.grad += t.grad,  b.grad += t.grad. */
    Tensor *a = t->inputs[0];
    Tensor *b = t->inputs[1];

    if (a->grad.data != NULL) {
        /* In-place: a.grad = a.grad + t.grad. mat_add doesn't have an in-place
         * variant, so we use it with a.grad as both source and destination.
         * This is safe because mat_add reads a[i] and b[i] before writing
         * dst[i], and dst==a in this case means dst[i] = a.grad[i] + t.grad[i]
         * which is exactly the accumulation we want. */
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

/* ----- Elementwise sub ----------------------------------------------------*/

static void sub_forward(Tensor *t) {
    mat_sub(t->value, t->inputs[0]->value, t->inputs[1]->value);
}

static void sub_backward(Tensor *t) {
    /* Forward: t = a - b. Partials: dt/da = 1, dt/db = -1.
     * Chain rule: a.grad += t.grad,  b.grad -= t.grad. */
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

/* ----- ReLU ---------------------------------------------------------------*/

static void relu_forward(Tensor *t) {
    mat_relu(t->value, t->inputs[0]->value);
}

static void relu_backward(Tensor *t) {
    /* mat_relu_add_grad takes (dst_grad, original_input, upstream_grad).
     * Here dst_grad is inputs[0].grad, original_input is inputs[0].value
     * (the input to relu, NOT relu's output), upstream is t.grad. */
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

/* ----- Softmax ------------------------------------------------------------*/

static void softmax_forward(Tensor *t) {
    mat_softmax(t->value, t->inputs[0]->value);
}

static void softmax_backward(Tensor *t) {
    /* mat_softmax_add_grad takes (dst_grad, softmax_output, upstream_grad).
     * The output (t->value) is what softmax produced; the gradient depends
     * on the output, not the input — so we read from t->value. */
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

/* ----- MSE loss -----------------------------------------------------------*/

static void mse_forward(Tensor *t) {
    /* mat_mse takes (dst, p, q). p is target (inputs[0]), q is prediction (inputs[1]). */
    mat_mse(t->value, t->inputs[0]->value, t->inputs[1]->value);
}

static void mse_backward(Tensor *t) {
    /* mat_mse_add_grad takes (p_grad, q_grad, p, q, upstream_grad).
     * Pass NULL-mat for any input that doesn't require grad. */
    Tensor *p = t->inputs[0];
    Tensor *q = t->inputs[1];

    /* If an input doesn't require grad, we pass a "null mat" — a Mat with
     * data=NULL — and the loss gradient function skips writing to it.
     * This is the calling convention we set up in mat.c. */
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

/* ----- Cross-entropy loss -------------------------------------------------*/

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

/* ----- Concat -------------------------------------------------------------
 *
 * No reference library has this op; we're designing it from scratch.
 *
 * Restricted to column vectors: a is (Ra, 1), b is (Rb, 1). Output is
 * (Ra+Rb, 1). For the world model, this lets us build the input vector
 * from (state, action) at every transition.
 *
 * Forward: copy a's elements to out[0..Ra], then b's elements to out[Ra..Ra+Rb].
 * Backward: split the upstream gradient back into the two pieces and add
 * to each input's grad.
 *
 * The op_data field on the tensor stores Ra (the split point) so backward
 * doesn't have to recompute it from inputs[0]->value.rows. Slight redundancy
 * for clarity. */

typedef struct {
    size_t split;  /* number of rows from inputs[0]; rest belong to inputs[1] */
} ConcatData;

static void concat_forward(Tensor *t) {
    /* Layout: t.value is (Ra+Rb, 1) column vector. memcpy is safe and fast
     * since both are contiguous floats. */
    Tensor *a = t->inputs[0];
    Tensor *b = t->inputs[1];
    size_t a_bytes = a->value.rows * sizeof(float);
    size_t b_bytes = b->value.rows * sizeof(float);

    memcpy(t->value.data,                  a->value.data, a_bytes);
    memcpy(t->value.data + a->value.rows,  b->value.data, b_bytes);
}

static void concat_backward(Tensor *t) {
    /* Split t.grad into two segments and add each to the corresponding input's
     * grad. The math: for concat, d(out[i])/d(in[i]) = 1 for i in the input's
     * range, 0 otherwise. So the gradient is a literal slice — no scaling,
     * no transformation. Just add the appropriate segment. */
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

    /* Restricted to column vectors. This restriction simplifies the
     * implementation significantly and matches our use case (state ⊕ action).
     * If a 2D version is ever needed, it goes in a separate function. */
    if (a->value.cols != 1 || b->value.cols != 1) return NULL;

    size_t out_rows = a->value.rows + b->value.rows;

    Tensor *inputs[2] = { a, b };
    Tensor *out = tensor_internal(arena, out_rows, 1,
                                   OP_CONCAT, inputs, 2);
    if (out == NULL) return NULL;

    /* Stash the split point in op_data for backward. */
    ConcatData *cd = (ConcatData *)out->op_data;
    cd->split = a->value.rows;

    out->forward  = concat_forward;
    out->backward = concat_backward;
    return out;
}
