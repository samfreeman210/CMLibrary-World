#ifndef TRAIN_H
#define TRAIN_H

#include <stddef.h>
#include "model.h"
#include "random.h"

/*
 * SGD training loop.
 *
 * A Dataset is a pair of flat float buffers — inputs and targets — that
 * the training loop reads from one example at a time. The buffers must
 * be packed in row-major order:
 *   inputs[i * input_size .. (i+1) * input_size]   = example i's input
 *   targets[i * target_size .. (i+1) * target_size] = example i's target
 *
 * The caller owns these buffers and is responsible for filling them
 * before calling train_sgd. The training loop does not allocate or copy.
 */

typedef struct {
    const float *inputs;     /* [n_examples, input_size]  flat row-major  */
    const float *targets;    /* [n_examples, target_size] flat row-major  */
    size_t n_examples;
    size_t input_size;       /* must equal model->input->value.rows       */
    size_t target_size;      /* must equal model->desired_output->value.rows */
} Dataset;

typedef struct {
    int   epochs;
    int   batch_size;
    float learning_rate;
    int   verbose;           /* if 1, print per-epoch loss; if 0, silent  */
} TrainConfig;

/* Train a model with mini-batch SGD.
 *
 * Caller responsibilities:
 *   - Model is compiled.
 *   - Parameters are initialized (e.g., via mat_fill_rand).
 *   - Dataset shapes match model.
 *
 * Returns the average loss over the final epoch (useful for sanity checks
 * and stopping criteria), or -1.0 on validation failure. */
float train_sgd(Model *m, const Dataset *ds, const TrainConfig *cfg,
                Arena *scratch, RNG *rng);

#endif /* TRAIN_H */
