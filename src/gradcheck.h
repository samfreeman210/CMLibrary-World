#ifndef GRADCHECK_H
#define GRADCHECK_H

#include "model.h"

/*
 * Finite-difference gradient checker.
 *
 * Given a compiled model with input/desired_output set and parameter values
 * initialized, this function:
 *   1. Runs one forward+backward pass to get analytic gradients.
 *   2. For each parameter element, perturbs by ±eps and re-runs forward
 *      to get a numerical estimate of the gradient.
 *   3. Compares numerical and analytic gradients element-by-element.
 *   4. Reports the maximum relative error across all parameters.
 *
 * If max_relative_error < ~1e-2, the autograd is correct (float32 precision
 * is too loose for tighter bounds). If it's much larger, there's a bug
 * somewhere in the forward or backward path of one of the ops.
 *
 * Caller responsibilities BEFORE calling:
 *   - Model is compiled.
 *   - Input and desired_output tensors have valid values written into them.
 *   - Parameter values are initialized (random non-zero values work best;
 *     zeros can hide bugs because some gradient paths multiply by parameters).
 *
 * The function modifies and restores parameter values during checking,
 * so the model is left in its pre-call state when the function returns.
 */

typedef struct {
    float max_abs_error;       /* largest |numerical - analytic| seen        */
    float max_rel_error;       /* largest relative error seen                */

    /* Detail of the worst offender, for debugging. */
    int   worst_param_index;   /* index into model->params                   */
    int   worst_element_index; /* flat index into that param's values        */
    float worst_numerical;
    float worst_analytic;
    Op    worst_op;            /* the op that produced the worst param's grad
                                  (always OP_NONE since params are leaves —
                                  this field is reserved for future use)    */

    int   n_elements_checked;  /* total elements compared                    */
    int   passed;              /* 1 if max_rel_error < tolerance, 0 otherwise */
} GradCheckReport;

/* Run gradient check. eps is the perturbation size (1e-3 is a good default
 * for float32). tolerance is the max relative error to accept (1e-2 for
 * float32). Returns a filled-in report. */
GradCheckReport gradcheck(Model *m, float eps, float tolerance);

/* Print a human-readable summary of the report to stdout. */
void gradcheck_print(const GradCheckReport *r);

#endif /* GRADCHECK_H */
