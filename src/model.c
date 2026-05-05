/* model.c - topo sort, forward/backward, compile */
#include "model.h"

#include <stddef.h>
#include "mat.h"

Model *model_create(Arena *arena) {
    if (arena == NULL) return NULL;

    Model *m = (Model *)arena_push(arena, sizeof(Model), 1);
    if (m == NULL) return NULL;

    m->arena = arena;
    return m;
}

void model_set_input(Model *m, Tensor *t) {
    if (m == NULL || t == NULL) return;
    m->input = t;
    t->flags |= FLAG_INPUT;
}

void model_set_output(Model *m, Tensor *t) {
    if (m == NULL || t == NULL) return;
    m->output = t;
    t->flags |= FLAG_OUTPUT;
}

void model_set_desired_output(Model *m, Tensor *t) {
    if (m == NULL || t == NULL) return;
    m->desired_output = t;
    t->flags |= FLAG_DESIRED_OUTPUT;
}

void model_set_cost(Model *m, Tensor *t) {
    if (m == NULL || t == NULL) return;
    m->cost = t;
    t->flags |= FLAG_COST;
}

/* iterative DFS post-order topo sort.
 * visited: 0=unseen 1=in-progress 2=done. The three states are needed
 * because post-order emits a node on its second visit, not its first. */

typedef struct {
    Tensor **stack;
    size_t   stack_size;
    size_t   stack_cap;

    uint8_t *visited;
    Tensor **all_tensors;
    size_t   n_tensors;

    Tensor **output;
    size_t   output_size;
    size_t   output_cap;
} TopoState;

static size_t topo_index_of(TopoState *s, Tensor *t) {
    for (size_t i = 0; i < s->n_tensors; i++) {
        if (s->all_tensors[i] == t) return i;
    }
    return s->n_tensors;
}

static size_t topo_register(TopoState *s, Tensor *t) {
    size_t idx = topo_index_of(s, t);
    if (idx < s->n_tensors) return idx;
    s->all_tensors[s->n_tensors] = t;
    s->visited[s->n_tensors] = 0;
    return s->n_tensors++;
}

static void topo_dfs(TopoState *s, Tensor *root) {
    s->stack[s->stack_size++] = root;

    while (s->stack_size > 0) {
        Tensor *cur = s->stack[s->stack_size - 1];
        size_t  idx = topo_register(s, cur);

        if (s->visited[idx] == 0) {
            s->visited[idx] = 1;
            for (int i = 0; i < cur->n_inputs; i++) {
                Tensor *child = cur->inputs[i];
                if (child == NULL) continue;
                size_t cidx = topo_register(s, child);
                if (s->visited[cidx] == 0) {
                    s->stack[s->stack_size++] = child;
                }
            }
        } else if (s->visited[idx] == 1) {
            s->visited[idx] = 2;
            s->stack_size--;
            s->output[s->output_size++] = cur;
        } else {
            s->stack_size--;
        }
    }
}

static Program *build_program(Arena *arena, Tensor *root, size_t max_nodes) {
    if (root == NULL) return NULL;

    TopoState s = {0};
    s.stack       = (Tensor **)arena_push(arena, sizeof(Tensor *), max_nodes);
    s.visited     = (uint8_t *) arena_push(arena, sizeof(uint8_t),  max_nodes);
    s.all_tensors = (Tensor **)arena_push(arena, sizeof(Tensor *), max_nodes);
    s.output      = (Tensor **)arena_push(arena, sizeof(Tensor *), max_nodes);
    s.stack_cap   = max_nodes;
    s.output_cap  = max_nodes;

    if (s.stack == NULL || s.visited == NULL ||
        s.all_tensors == NULL || s.output == NULL) {
        return NULL;
    }

    topo_dfs(&s, root);

    Program *p = (Program *)arena_push(arena, sizeof(Program), 1);
    if (p == NULL) return NULL;
    p->tensors = s.output;
    p->size    = s.output_size;
    return p;
}

#define MODEL_MAX_NODES 1024

int model_compile(Model *m) {
    if (m == NULL || m->arena == NULL) return 0;

    if (m->cost == NULL || m->output == NULL) return 0;

    m->forward_prog = build_program(m->arena, m->output, MODEL_MAX_NODES);
    if (m->forward_prog == NULL) return 0;

    m->cost_prog = build_program(m->arena, m->cost, MODEL_MAX_NODES);
    if (m->cost_prog == NULL) return 0;

    /* cost program is a strict superset of forward, so scan it for params */
    m->params = (Tensor **)arena_push(m->arena, sizeof(Tensor *),
                                       m->cost_prog->size);
    if (m->params == NULL) return 0;
    m->n_params = 0;
    for (size_t i = 0; i < m->cost_prog->size; i++) {
        Tensor *t = m->cost_prog->tensors[i];
        if (tensor_has_flag(t, FLAG_PARAMETER)) {
            m->params[m->n_params++] = t;
        }
    }

    return 1;
}

void program_forward(Program *p) {
    if (p == NULL) return;
    for (size_t i = 0; i < p->size; i++) {
        Tensor *t = p->tensors[i];
        if (t->forward != NULL) {
            t->forward(t);
        }
    }
}

void program_backward(Program *p) {
    if (p == NULL || p->size == 0) return;

    /* clear non-param grads; params accumulate across batch */
    for (size_t i = 0; i < p->size; i++) {
        Tensor *t = p->tensors[i];
        if (tensor_has_flag(t, FLAG_REQUIRES_GRAD) &&
            !tensor_has_flag(t, FLAG_PARAMETER)) {
            mat_clear(t->grad);
        }
    }

    /* seed output grad with ones — backward computes d(sum(output))/d(params) */
    Tensor *root = p->tensors[p->size - 1];
    if (root->grad.data != NULL) {
        mat_fill(root->grad, 1.0f);
    }

    for (size_t i = p->size; i > 0; i--) {
        Tensor *t = p->tensors[i - 1];
        if (t->backward != NULL) {
            t->backward(t);
        }
    }
}

void model_zero_param_grads(Model *m) {
    if (m == NULL) return;
    for (size_t i = 0; i < m->n_params; i++) {
        mat_clear(m->params[i]->grad);
    }
}
