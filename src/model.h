#ifndef MODEL_H
#define MODEL_H

#include <stddef.h>
#include "arena.h"
#include "tensor.h"

/*
 * Model: container for an autograd computation graph.
 *
 * A Model holds the arena that backs every tensor in the graph, plus
 * compiled "programs" for forward and backward execution.
 *
 * Workflow:
 *   1. model_create(arena)                         — make an empty model
 *   2. Build tensors via tensor_input / tensor_param / tensor_xxx ops.
 *      Mark special tensors using model_set_input / output / cost.
 *   3. model_compile(model)                        — topo-sort, build programs
 *   4. Per training step:
 *        - copy data into input->value, target into desired_output->value
 *        - program_forward(model->cost_prog)        — runs forward+loss
 *        - program_backward(model->cost_prog)       — runs backward
 *        - optimizer step
 *   5. After training, optionally use model->forward_prog for inference
 *      (which skips the cost computation).
 */

/* A compiled program: a topologically sorted list of tensor pointers.
 * program_forward walks left-to-right, calling each tensor's forward fn.
 * program_backward walks right-to-left, calling each tensor's backward fn.
 *
 * The tensors are NOT owned by the program — they live in the model's arena.
 * The Program struct just owns the array of pointers. */
typedef struct {
    Tensor **tensors;   /* topologically sorted: parents before children     */
    size_t   size;      /* number of tensors in the program                  */
} Program;

typedef struct {
    Arena *arena;       /* backing storage for tensors and programs          */

    /* Special tensors. Set via model_set_*. NULL until set. */
    Tensor *input;             /* fed data per-batch                         */
    Tensor *output;            /* network's prediction                       */
    Tensor *desired_output;    /* training target                            */
    Tensor *cost;              /* scalar/vector loss; backward starts here   */

    /* Parameters list. Built during model_compile by scanning the cost
     * program for tensors with FLAG_PARAMETER. The optimizer iterates this. */
    Tensor **params;
    size_t   n_params;

    /* Compiled programs. Both NULL until model_compile is called. */
    Program *forward_prog;     /* forward only, ends at output               */
    Program *cost_prog;        /* forward + cost, ends at cost               */
} Model;

/* ----- Construction -------------------------------------------------------*/

/* Create an empty model backed by the given arena.
 * Returns NULL on allocation failure. */
Model *model_create(Arena *arena);

/* Designate a tensor as the model's input/output/desired_output/cost.
 * Each of these can be set at most once. The functions also OR the
 * corresponding flag into the tensor for later inspection. */
void model_set_input(Model *m, Tensor *t);
void model_set_output(Model *m, Tensor *t);
void model_set_desired_output(Model *m, Tensor *t);
void model_set_cost(Model *m, Tensor *t);

/* Topologically sort the graph and build forward and cost programs.
 * Must be called after the graph is fully built and special tensors
 * are marked. Returns 1 on success, 0 if the model is missing required
 * special tensors or if allocation fails.
 *
 * After this returns, m->forward_prog, m->cost_prog, m->params, and
 * m->n_params are populated. */
int model_compile(Model *m);

/* ----- Execution ----------------------------------------------------------*/

/* Run the forward pass of a compiled program.
 * Walks tensors in topo order, calling each one's forward function.
 * Caller is responsible for setting input values before calling. */
void program_forward(Program *p);

/* Run the backward pass of a compiled program.
 *
 * Behavior:
 *   1. Sets the last tensor's grad to all-ones (treats sum-of-output as L).
 *   2. Clears grad on every requires_grad tensor EXCEPT parameters.
 *      (Parameter grads accumulate across mini-batch examples.)
 *   3. Walks tensors in reverse topo order, calling each one's backward fn.
 *
 * Caller is responsible for clearing parameter grads at batch boundaries
 * (typically via model_zero_param_grads). */
void program_backward(Program *p);

/* Zero the gradient on every parameter in the model. Call this at the
 * start of each mini-batch, before the per-example forward+backward loop. */
void model_zero_param_grads(Model *m);

#endif /* MODEL_H */
