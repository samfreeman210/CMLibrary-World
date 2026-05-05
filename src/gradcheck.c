/* gradcheck.c - finite-difference gradient checker */
#include "gradcheck.h"

#include <math.h>
#include <stdio.h>

/* sum(cost.value) is the scalar loss — our losses write per-element values */
static float compute_scalar_cost(Program *cost_prog) {
    program_forward(cost_prog);
    Tensor *cost = cost_prog->tensors[cost_prog->size - 1];
    return mat_sum(cost->value);
}

static float relative_error(float a, float b) {
    float abs_a = fabsf(a);
    float abs_b = fabsf(b);
    float denom = abs_a > abs_b ? abs_a : abs_b;
    if (denom < 1e-6f) denom = 1e-6f;   /* avoid div-by-zero on near-zero values */
    return fabsf(a - b) / denom;
}

GradCheckReport gradcheck(Model *m, float eps, float tolerance) {
    GradCheckReport r = {0};
    r.passed = 1;

    if (m == NULL || m->cost_prog == NULL || m->n_params == 0) {
        r.passed = 0;
        return r;
    }

    model_zero_param_grads(m);
    program_forward(m->cost_prog);
    program_backward(m->cost_prog);

    for (size_t p = 0; p < m->n_params; p++) {
        Tensor *param = m->params[p];
        size_t  n_elem = param->value.rows * param->value.cols;

        for (size_t e = 0; e < n_elem; e++) {
            float saved   = param->value.data[e];
            float analytic = param->grad.data[e];

            param->value.data[e] = saved + eps;
            float cost_plus = compute_scalar_cost(m->cost_prog);

            param->value.data[e] = saved - eps;
            float cost_minus = compute_scalar_cost(m->cost_prog);

            param->value.data[e] = saved;

            /* central difference: (f(x+h) - f(x-h)) / 2h */
            float numerical = (cost_plus - cost_minus) / (2.0f * eps);

            float abs_err = fabsf(numerical - analytic);
            float rel_err = relative_error(numerical, analytic);

            if (abs_err > r.max_abs_error) r.max_abs_error = abs_err;
            if (rel_err > r.max_rel_error) {
                r.max_rel_error = rel_err;
                r.worst_param_index   = (int)p;
                r.worst_element_index = (int)e;
                r.worst_numerical     = numerical;
                r.worst_analytic      = analytic;
                r.worst_op            = param->op;
            }
            r.n_elements_checked++;

            if (rel_err > tolerance) r.passed = 0;
        }
    }

    return r;
}

void gradcheck_print(const GradCheckReport *r) {
    if (r == NULL) {
        printf("gradcheck: NULL report\n");
        return;
    }

    printf("gradcheck: %s\n", r->passed ? "PASSED" : "FAILED");
    printf("  elements checked:   %d\n", r->n_elements_checked);
    printf("  max relative error: %.6e\n", r->max_rel_error);
    printf("  max absolute error: %.6e\n", r->max_abs_error);

    if (!r->passed || r->max_rel_error > 1e-3f) {
        printf("  worst offender:\n");
        printf("    param[%d] element %d\n",
               r->worst_param_index, r->worst_element_index);
        printf("    analytic:  %.6e\n", r->worst_analytic);
        printf("    numerical: %.6e\n", r->worst_numerical);
    }
}
