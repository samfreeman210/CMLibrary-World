/* model.h - program (computation graph) and execution */
#ifndef MODEL_H
#define MODEL_H

#include <stddef.h>
#include "arena.h"
#include "tensor.h"

/* Workflow:
 *   model_create -> build tensors -> mark special tensors -> model_compile
 *   per step: load input/target, program_forward, program_backward, optimizer */

typedef struct {
    Tensor **tensors;   /* topo-sorted: parents before children */
    size_t   size;
} Program;

typedef struct {
    Arena *arena;

    Tensor *input;
    Tensor *output;
    Tensor *desired_output;
    Tensor *cost;

    Tensor **params;
    size_t   n_params;

    Program *forward_prog;     /* ends at output */
    Program *cost_prog;        /* ends at cost   */
} Model;

Model *model_create(Arena *arena);

void model_set_input(Model *m, Tensor *t);
void model_set_output(Model *m, Tensor *t);
void model_set_desired_output(Model *m, Tensor *t);
void model_set_cost(Model *m, Tensor *t);

int  model_compile(Model *m);

void program_forward(Program *p);
/* seeds output grad to ones; clears non-param grads; walks reverse topo.
 * params accumulate across batch — clear them yourself between batches. */
void program_backward(Program *p);

void model_zero_param_grads(Model *m);

#endif
