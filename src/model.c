#include "model.h"

#include <stddef.h>
#include "mat.h"

/* ----- Construction -------------------------------------------------------*/

Model *model_create(Arena *arena) {
    if (arena == NULL) return NULL;

    Model *m = (Model *)arena_push(arena, sizeof(Model), 1);
    if (m == NULL) return NULL;
    /* arena_push zero-inits, so all pointer fields are NULL by default. */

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

/* ----- Topological sort ---------------------------------------------------
 *
 * Iterative DFS post-order. Walks from the root tensor backward through
 * inputs, marking each tensor visited as we descend, appending each tensor
 * to the output array as we ascend. Result: parents come before children
 * in the output array.
 *
 * The "iterative" part matters: a recursive DFS on a deep graph could blow
 * the stack. Iterative uses a heap-allocated work stack, bounded by total
 * graph size.
 *
 * Two-state visited tracking:
 *   0 = unseen
 *   1 = in-progress (on the DFS stack, descendants not yet emitted)
 *   2 = done (already emitted to the output array)
 *
 * Why three states instead of one boolean: when we revisit a tensor that's
 * already in-progress, we know we've completed all its descendants and can
 * safely emit it. A boolean would conflate "have I started" with "have I
 * finished," which doesn't work for post-order. */

typedef struct {
    Tensor **stack;        /* DFS work stack: pointers into the tensor arena */
    size_t   stack_size;
    size_t   stack_cap;

    uint8_t *visited;      /* parallel array: visited state per tensor       */
    Tensor **all_tensors;  /* enumeration of tensors we've encountered       */
    size_t   n_tensors;

    Tensor **output;       /* topo-sorted result, growable                   */
    size_t   output_size;
    size_t   output_cap;
} TopoState;

/* Look up a tensor in all_tensors, returning its index or n_tensors if not
 * present. Linear scan — graphs in this project have <100 nodes, so this
 * is fine. A hash table would help for larger graphs. */
static size_t topo_index_of(TopoState *s, Tensor *t) {
    for (size_t i = 0; i < s->n_tensors; i++) {
        if (s->all_tensors[i] == t) return i;
    }
    return s->n_tensors;  /* sentinel: not found */
}

/* Register a tensor with the topo state, returning its index. If already
 * registered, returns the existing index. */
static size_t topo_register(TopoState *s, Tensor *t) {
    size_t idx = topo_index_of(s, t);
    if (idx < s->n_tensors) return idx;
    /* Not yet registered. Append to all_tensors and visited. */
    s->all_tensors[s->n_tensors] = t;
    s->visited[s->n_tensors] = 0;
    return s->n_tensors++;
}

/* Iterative DFS post-order from the given root.
 * Algorithm:
 *   push root onto stack
 *   while stack non-empty:
 *     peek top
 *     if not visited:
 *       mark in-progress; push all unvisited children
 *     else if in-progress:
 *       mark done; pop; append to output
 *     else (done):
 *       pop (already emitted on a previous path)
 *
 * Note: a tensor can be reached via multiple paths (DAG, not tree). The
 * visited array ensures we only emit it once. */
static void topo_dfs(TopoState *s, Tensor *root) {
    s->stack[s->stack_size++] = root;

    while (s->stack_size > 0) {
        Tensor *cur = s->stack[s->stack_size - 1];   /* peek, don't pop */
        size_t  idx = topo_register(s, cur);

        if (s->visited[idx] == 0) {
            /* First visit: mark in-progress, push children. */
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
            /* Second visit: all descendants emitted, time to emit this node. */
            s->visited[idx] = 2;
            s->stack_size--;  /* pop */
            s->output[s->output_size++] = cur;
        } else {
            /* visited[idx] == 2: already emitted via another path, just pop. */
            s->stack_size--;
        }
    }
}

/* Build a Program by topo-sorting the graph rooted at `root`.
 * Allocates everything in the model's arena. Returns NULL on failure. */
static Program *build_program(Arena *arena, Tensor *root, size_t max_nodes) {
    if (root == NULL) return NULL;

    /* Use a scratch arena for working memory. We could allocate in the
     * model arena and accept the waste, but a scratch arena is cleaner.
     * Since we don't have nested arenas in this project, just use the
     * model arena; the working memory is small relative to the model. */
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

    /* Build the Program struct. The output array we used for DFS is now
     * the program's tensor list. We could compact it (allocate exactly
     * s.output_size pointers) but the small over-allocation is harmless. */
    Program *p = (Program *)arena_push(arena, sizeof(Program), 1);
    if (p == NULL) return NULL;
    p->tensors = s.output;
    p->size    = s.output_size;
    return p;
}

/* ----- Compile ------------------------------------------------------------*/

/* Estimate of the maximum graph size. Used as upper bound for topo arrays.
 * The world-model networks we'll build top out around ~30-50 tensors total;
 * 1024 is comfortably oversized and costs only a few KB of arena. */
#define MODEL_MAX_NODES 1024

int model_compile(Model *m) {
    if (m == NULL || m->arena == NULL) return 0;

    /* Cost is required to compile (we need to know where backward starts).
     * Output is required to compile the forward-only program. */
    if (m->cost == NULL || m->output == NULL) return 0;

    m->forward_prog = build_program(m->arena, m->output, MODEL_MAX_NODES);
    if (m->forward_prog == NULL) return 0;

    m->cost_prog = build_program(m->arena, m->cost, MODEL_MAX_NODES);
    if (m->cost_prog == NULL) return 0;

    /* Collect parameters by scanning the cost program. We use the cost
     * program (not forward) because it's a strict superset. */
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

/* ----- Execution ----------------------------------------------------------*/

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

    /* Step 1: clear grad on every requires_grad tensor EXCEPT parameters.
     * Parameters accumulate across mini-batch examples; the training loop
     * clears them between batches. */
    for (size_t i = 0; i < p->size; i++) {
        Tensor *t = p->tensors[i];
        if (tensor_has_flag(t, FLAG_REQUIRES_GRAD) &&
            !tensor_has_flag(t, FLAG_PARAMETER)) {
            mat_clear(t->grad);
        }
    }

    /* Step 2: seed the output gradient with all-ones. The autograd convention
     * is that backward computes d(sum(output))/d(params), which means the
     * upstream gradient flowing into the final node is a tensor of ones with
     * the same shape as the output.
     *
     * For loss functions where the output is per-element (like our MSE/CE
     * which write per-element values), this produces the correct gradients
     * because d(sum(out))/d(out_i) = 1 for every i. */
    Tensor *root = p->tensors[p->size - 1];
    if (root->grad.data != NULL) {
        mat_fill(root->grad, 1.0f);
    }

    /* Step 3: walk in reverse topo order, calling each backward fn.
     * Use a signed counter to avoid size_t underflow at the loop boundary. */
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
