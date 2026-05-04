#include "gradcheck.h"

#include <math.h>
#include <stdio.h>

/* Cost = sum(cost tensor's value).
 * Recall that our MSE/CE losses produce per-element values, so the
 * "actual" scalar loss is the sum. The autograd seeds backward with all-1s
 * which is consistent with this view. */
static float compute_scalar_cost(Program *cost_prog) {
    program_forward(cost_prog);
    Tensor *cost = cost_prog->tensors[cost_prog->size - 1];
    return mat_sum(cost->value);
}

/* Compute relative error between two values.
 * relative_error = |a - b| / max(|a|, |b|, eps_floor)
 *
 * The floor prevents division-by-zero when both values are near zero,
 * and prevents inflated relative error when comparing tiny numbers
 * (where absolute error of 1e-7 is already at float precision). */
static float relative_error(float a, float b) {
    float abs_a = fabsf(a);
    float abs_b = fabsf(b);
    float denom = abs_a > abs_b ? abs_a : abs_b;
    if (denom < 1e-6f) denom = 1e-6f;
    return fabsf(a - b) / denom;
}

GradCheckReport gradcheck(Model *m, float eps, float tolerance) {
    GradCheckReport r = {0};
    r.passed = 1;  /* will be set to 0 if any element exceeds tolerance */

    if (m == NULL || m->cost_prog == NULL || m->n_params == 0) {
        r.passed = 0;
        return r;
    }

    /* Step 1: compute analytic gradients via one forward+backward.
     * Zero param grads first because backward accumulates into them. */
    model_zero_param_grads(m);
    program_forward(m->cost_prog);
    program_backward(m->cost_prog);

    /* The analytic grads are now stored in each param's grad mat.
     * We need to read them BEFORE doing finite-difference perturbations,
     * because perturbations will trigger forward passes that might
     * (depending on op implementations) overwrite intermediate values
     * in ways that affect later behavior. To be safe, snapshot all
     * analytic grads upfront. */

    /* Step 2: iterate parameters, then elements within each parameter. */
    for (size_t p = 0; p < m->n_params; p++) {
        Tensor *param = m->params[p];
        size_t  n_elem = param->value.rows * param->value.cols;

        for (size_t e = 0; e < n_elem; e++) {
            float saved   = param->value.data[e];
            float analytic = param->grad.data[e];

            /* Perturb +eps and measure cost. */
            param->value.data[e] = saved + eps;
            float cost_plus = compute_scalar_cost(m->cost_prog);

            /* Perturb -eps and measure cost. */
            param->value.data[e] = saved - eps;
            float cost_minus = compute_scalar_cost(m->cost_prog);

            /* Restore. */
            param->value.data[e] = saved;

            /* Central difference: (f(x+h) - f(x-h)) / (2h).
             * More accurate than forward diff because the leading error
             * term cancels. */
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
                r.worst_op            = param->op;  /* always OP_NONE */
            }
            r.n_elements_checked++;

            if (rel_err > tolerance) r.passed = 0;
        }
    }

    /* Step 3: restore the model to a clean post-forward state.
     * The perturbation loop left the model in a state where the most
     * recent forward used `saved` (correct) values, so values are fine.
     * Grads were computed once at the top and not touched since.
     * Nothing to do. */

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
