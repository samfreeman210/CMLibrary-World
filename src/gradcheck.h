/* gradcheck.h - finite-difference gradient checker */
#ifndef GRADCHECK_H
#define GRADCHECK_H

#include "model.h"

/* Compares analytic (autograd) gradients against numerical (central diff).
 * Caller must compile the model, init params (non-zero), and write inputs
 * and desired_output before calling. Pass eps=1e-3, tolerance=1e-2 for
 * float32. */

typedef struct {
    float max_abs_error;
    float max_rel_error;

    int   worst_param_index;
    int   worst_element_index;
    float worst_numerical;
    float worst_analytic;
    Op    worst_op;            /* always OP_NONE — params are leaves */

    int   n_elements_checked;
    int   passed;
} GradCheckReport;

GradCheckReport gradcheck(Model *m, float eps, float tolerance);
void            gradcheck_print(const GradCheckReport *r);

#endif
