/* train.c - SGD and Adam training loops */
#include "train.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include "mat.h"
#include "tensor.h"

static void shuffle(int *arr, size_t n, RNG *rng) {
    for (size_t i = n - 1; i > 0; i--) {
        size_t j = (size_t)(rng_u32(rng) % (uint32_t)(i + 1));
        int tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
}

static void load_example(Model *m, const Dataset *ds, size_t example_idx) {
    const float *in_src  = ds->inputs  + example_idx * ds->input_size;
    const float *tgt_src = ds->targets + example_idx * ds->target_size;
    memcpy(m->input->value.data,          in_src,  ds->input_size  * sizeof(float));
    memcpy(m->desired_output->value.data, tgt_src, ds->target_size * sizeof(float));
}

static void sgd_step(Model *m, float lr) {
    for (size_t p = 0; p < m->n_params; p++) {
        Tensor *param = m->params[p];
        size_t n = param->value.rows * param->value.cols;
        for (size_t i = 0; i < n; i++) {
            param->value.data[i] -= lr * param->grad.data[i];
        }
    }
}

static void scale_param_grads(Model *m, float factor) {
    for (size_t p = 0; p < m->n_params; p++) {
        mat_scale(m->params[p]->grad, factor);
    }
}

float train_sgd(Model *m, const Dataset *ds, const TrainConfig *cfg,
                Arena *scratch, RNG *rng) {
    if (m == NULL || ds == NULL || cfg == NULL || scratch == NULL || rng == NULL) {
        return -1.0f;
    }
    if (m->cost_prog == NULL || m->input == NULL || m->desired_output == NULL) {
        return -1.0f;
    }
    if (ds->input_size  != m->input->value.rows)          return -1.0f;
    if (ds->target_size != m->desired_output->value.rows) return -1.0f;
    if (cfg->batch_size <= 0 || cfg->epochs <= 0)         return -1.0f;
    if (ds->n_examples == 0)                              return -1.0f;

    int *order = (int *)arena_push(scratch, sizeof(int), ds->n_examples);
    if (order == NULL) return -1.0f;
    for (size_t i = 0; i < ds->n_examples; i++) order[i] = (int)i;

    Tensor *cost_tensor = m->cost_prog->tensors[m->cost_prog->size - 1];
    float final_epoch_loss = 0.0f;

    for (int epoch = 0; epoch < cfg->epochs; epoch++) {
        shuffle(order, ds->n_examples, rng);

        float epoch_loss_sum = 0.0f;
        size_t epoch_examples = 0;

        for (size_t start = 0; start < ds->n_examples; start += (size_t)cfg->batch_size) {
            size_t end = start + (size_t)cfg->batch_size;
            if (end > ds->n_examples) end = ds->n_examples;
            size_t actual_batch = end - start;

            model_zero_param_grads(m);

            float batch_loss = 0.0f;
            for (size_t i = start; i < end; i++) {
                load_example(m, ds, (size_t)order[i]);
                program_forward(m->cost_prog);
                batch_loss += mat_sum(cost_tensor->value);
                program_backward(m->cost_prog);
            }

            scale_param_grads(m, 1.0f / (float)actual_batch);
            sgd_step(m, cfg->learning_rate);

            epoch_loss_sum += batch_loss;
            epoch_examples += actual_batch;
        }

        float avg_loss = epoch_loss_sum / (float)epoch_examples;
        if (cfg->verbose) {
            printf("  epoch %3d / %d   avg loss = %.6f\n",
                   epoch + 1, cfg->epochs, avg_loss);
        }
        final_epoch_loss = avg_loss;
    }

    return final_epoch_loss;
}

/* ----- Adam -------------------------------------------------------------*/

typedef struct {
    Mat *m;
    Mat *v;
    int  step;
} AdamState;

static int adam_state_init(AdamState *st, Model *m, Arena *scratch) {
    st->m = (Mat *)arena_push(scratch, sizeof(Mat), m->n_params);
    st->v = (Mat *)arena_push(scratch, sizeof(Mat), m->n_params);
    if (st->m == NULL || st->v == NULL) return 0;

    for (size_t i = 0; i < m->n_params; i++) {
        Tensor *p = m->params[i];
        st->m[i] = mat_create(scratch, p->value.rows, p->value.cols);
        st->v[i] = mat_create(scratch, p->value.rows, p->value.cols);
        if (st->m[i].data == NULL || st->v[i].data == NULL) return 0;
    }
    st->step = 0;
    return 1;
}

/*   m = β1·m + (1-β1)·g
 *   v = β2·v + (1-β2)·g²
 *   w -= lr · (m / (1-β1^t)) / (sqrt(v / (1-β2^t)) + ε)  */
static void adam_step(AdamState *st, Model *model, const AdamConfig *cfg) {
    st->step++;
    float bc1 = 1.0f - powf(cfg->beta1, (float)st->step);
    float bc2 = 1.0f - powf(cfg->beta2, (float)st->step);

    for (size_t p = 0; p < model->n_params; p++) {
        Tensor *param = model->params[p];
        size_t n = param->value.rows * param->value.cols;
        float *w  = param->value.data;
        float *g  = param->grad.data;
        float *m  = st->m[p].data;
        float *v  = st->v[p].data;

        for (size_t i = 0; i < n; i++) {
            float gi = g[i];
            m[i] = cfg->beta1 * m[i] + (1.0f - cfg->beta1) * gi;
            v[i] = cfg->beta2 * v[i] + (1.0f - cfg->beta2) * gi * gi;

            float m_hat = m[i] / bc1;
            float v_hat = v[i] / bc2;

            w[i] -= cfg->learning_rate * m_hat / (sqrtf(v_hat) + cfg->epsilon);
        }
    }
}

float train_adam(Model *m, const Dataset *ds, const AdamConfig *cfg,
                 Arena *scratch, RNG *rng) {
    if (m == NULL || ds == NULL || cfg == NULL || scratch == NULL || rng == NULL) {
        return -1.0f;
    }
    if (m->cost_prog == NULL || m->input == NULL || m->desired_output == NULL) {
        return -1.0f;
    }
    if (ds->input_size  != m->input->value.rows)          return -1.0f;
    if (ds->target_size != m->desired_output->value.rows) return -1.0f;
    if (cfg->batch_size <= 0 || cfg->epochs <= 0)         return -1.0f;
    if (ds->n_examples == 0)                              return -1.0f;

    AdamState st;
    if (!adam_state_init(&st, m, scratch)) return -1.0f;

    int *order = (int *)arena_push(scratch, sizeof(int), ds->n_examples);
    if (order == NULL) return -1.0f;
    for (size_t i = 0; i < ds->n_examples; i++) order[i] = (int)i;

    Tensor *cost_tensor = m->cost_prog->tensors[m->cost_prog->size - 1];
    float final_epoch_loss = 0.0f;

    for (int epoch = 0; epoch < cfg->epochs; epoch++) {
        shuffle(order, ds->n_examples, rng);

        float epoch_loss_sum = 0.0f;
        size_t epoch_examples = 0;

        for (size_t start = 0; start < ds->n_examples; start += (size_t)cfg->batch_size) {
            size_t end = start + (size_t)cfg->batch_size;
            if (end > ds->n_examples) end = ds->n_examples;
            size_t actual_batch = end - start;

            model_zero_param_grads(m);

            float batch_loss = 0.0f;
            for (size_t i = start; i < end; i++) {
                load_example(m, ds, (size_t)order[i]);
                program_forward(m->cost_prog);
                batch_loss += mat_sum(cost_tensor->value);
                program_backward(m->cost_prog);
            }

            scale_param_grads(m, 1.0f / (float)actual_batch);
            adam_step(&st, m, cfg);

            epoch_loss_sum += batch_loss;
            epoch_examples += actual_batch;
        }

        float avg_loss = epoch_loss_sum / (float)epoch_examples;
        if (cfg->verbose) {
            printf("  epoch %3d / %d   avg loss = %.6f\n",
                   epoch + 1, cfg->epochs, avg_loss);
        }
        final_epoch_loss = avg_loss;
    }

    return final_epoch_loss;
}
