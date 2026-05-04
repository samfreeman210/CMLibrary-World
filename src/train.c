#include "train.h"

#include <stdio.h>
#include <string.h>
#include "mat.h"
#include "tensor.h"

/* Fisher-Yates shuffle of an int array. Standard algorithm. */
static void shuffle(int *arr, size_t n, RNG *rng) {
    for (size_t i = n - 1; i > 0; i--) {
        /* Pick j uniformly in [0, i]. rng_u32 % (i+1) has slight modulo
         * bias for small ranges; for n up to millions and i up to n-1
         * this bias is negligible. */
        size_t j = (size_t)(rng_u32(rng) % (uint32_t)(i + 1));
        int tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
}

/* Copy one example's input and target into the model's input and
 * desired_output tensors. */
static void load_example(Model *m, const Dataset *ds, size_t example_idx) {
    const float *in_src  = ds->inputs  + example_idx * ds->input_size;
    const float *tgt_src = ds->targets + example_idx * ds->target_size;
    memcpy(m->input->value.data,          in_src,  ds->input_size  * sizeof(float));
    memcpy(m->desired_output->value.data, tgt_src, ds->target_size * sizeof(float));
}

/* Apply SGD update to all parameters: param -= lr * param.grad.
 * Done after the mini-batch's accumulated gradients have been averaged. */
static void sgd_step(Model *m, float lr) {
    for (size_t p = 0; p < m->n_params; p++) {
        Tensor *param = m->params[p];
        size_t n = param->value.rows * param->value.cols;
        for (size_t i = 0; i < n; i++) {
            param->value.data[i] -= lr * param->grad.data[i];
        }
    }
}

/* Scale every parameter's gradient by `factor`. Used to convert the
 * batch-summed gradient into a batch-averaged one. */
static void scale_param_grads(Model *m, float factor) {
    for (size_t p = 0; p < m->n_params; p++) {
        mat_scale(m->params[p]->grad, factor);
    }
}

float train_sgd(Model *m, const Dataset *ds, const TrainConfig *cfg,
                Arena *scratch, RNG *rng) {
    /* Validation. */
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

    /* Allocate index array for shuffling. Lives in scratch arena so it
     * doesn't pollute the model arena. */
    int *order = (int *)arena_push(scratch, sizeof(int), ds->n_examples);
    if (order == NULL) return -1.0f;
    for (size_t i = 0; i < ds->n_examples; i++) order[i] = (int)i;

    Tensor *cost_tensor = m->cost_prog->tensors[m->cost_prog->size - 1];
    float final_epoch_loss = 0.0f;

    for (int epoch = 0; epoch < cfg->epochs; epoch++) {
        shuffle(order, ds->n_examples, rng);

        float epoch_loss_sum = 0.0f;
        size_t epoch_examples = 0;

        /* Walk through the dataset in mini-batches. The last batch may be
         * smaller than batch_size if n_examples isn't a multiple. We handle
         * that by scaling by the actual batch size at the end. */
        for (size_t start = 0; start < ds->n_examples; start += (size_t)cfg->batch_size) {
            size_t end = start + (size_t)cfg->batch_size;
            if (end > ds->n_examples) end = ds->n_examples;
            size_t actual_batch = end - start;

            /* Zero parameter gradients. The backward pass accumulates into
             * them, and we want each batch's gradient to start fresh. */
            model_zero_param_grads(m);

            /* Forward + backward for each example in the batch. */
            float batch_loss = 0.0f;
            for (size_t i = start; i < end; i++) {
                load_example(m, ds, (size_t)order[i]);
                program_forward(m->cost_prog);
                batch_loss += mat_sum(cost_tensor->value);
                program_backward(m->cost_prog);
            }

            /* Average the accumulated gradients across the batch. */
            scale_param_grads(m, 1.0f / (float)actual_batch);

            /* Apply the SGD update. */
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
