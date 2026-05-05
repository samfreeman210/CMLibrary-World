/* train.h - SGD and Adam optimizers */
#ifndef TRAIN_H
#define TRAIN_H

#include <stddef.h>
#include "model.h"
#include "random.h"

/* Inputs and targets are flat row-major: example i lives at offset
 * i*input_size and i*target_size. Caller owns the buffers. */

typedef struct {
    const float *inputs;
    const float *targets;
    size_t n_examples;
    size_t input_size;
    size_t target_size;
} Dataset;

typedef struct {
    int   epochs;
    int   batch_size;
    float learning_rate;
    int   verbose;
} TrainConfig;

/* returns avg loss over final epoch, or -1.0 on validation failure */
float train_sgd(Model *m, const Dataset *ds, const TrainConfig *cfg,
                Arena *scratch, RNG *rng);

typedef struct {
    int   epochs;
    int   batch_size;
    float learning_rate;       /* paper default 1e-3 */
    float beta1;               /* 0.9                */
    float beta2;               /* 0.999              */
    float epsilon;             /* 1e-8               */
    int   verbose;
} AdamConfig;

float train_adam(Model *m, const Dataset *ds, const AdamConfig *cfg,
                 Arena *scratch, RNG *rng);

#endif
