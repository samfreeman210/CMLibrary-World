#ifndef REPLAY_H
#define REPLAY_H

#include <stddef.h>
#include "arena.h"
#include "random.h"

/*
 * Transition replay buffer.
 *
 * Stores (state, action, next_state) tuples in three flat float/int buffers.
 * Capacity is fixed at creation. Pushing past capacity overwrites oldest
 * entries (ring buffer semantics) — though for our use case we only push
 * up to capacity once during data collection.
 *
 * Sampling: uniform random with replacement. The trainer encodes actions
 * to one-hot at batch-load time.
 *
 * File I/O: dump and load to a flat binary format. Lets us collect data
 * once and reuse across training runs.
 */

typedef struct {
    float *states;       /* [capacity, state_dim]      flat row-major  */
    int   *actions;      /* [capacity]                                 */
    float *next_states;  /* [capacity, state_dim]      flat row-major  */

    size_t capacity;
    size_t size;         /* number of transitions actually stored      */
    size_t head;         /* next write position; wraps at capacity     */

    size_t state_dim;
} Replay;

/* Allocate a replay buffer in the arena.
 * Returns 1 on success, 0 on allocation failure. */
int replay_create(Replay *r, Arena *a, size_t capacity, size_t state_dim);

/* Append a transition. Wraps and overwrites if full.
 * `state` and `next_state` must each point to state_dim floats. */
void replay_push(Replay *r, const float *state, int action,
                 const float *next_state);

/* Sample a mini-batch of `batch_size` transitions uniformly with
 * replacement from the indices [0, size).
 *
 * Output buffers must be pre-allocated by the caller with sizes:
 *   batch_states:      batch_size * state_dim floats
 *   batch_actions:     batch_size ints
 *   batch_next_states: batch_size * state_dim floats
 *
 * Used only when we want a single batch in isolation; the trainer can
 * also iterate the buffer directly via replay_get if it prefers. */
void replay_sample_batch(const Replay *r, size_t batch_size, RNG *rng,
                          float *batch_states, int *batch_actions,
                          float *batch_next_states);

/* Read transition at index i into the provided buffers. Used by trainers
 * that walk the buffer in shuffled order. */
void replay_get(const Replay *r, size_t i,
                float *state, int *action, float *next_state);

/* Save the buffer's current contents to a file. Format:
 *   [4 bytes:  uint32 magic, "RPLY"]
 *   [4 bytes:  uint32 version (1)]
 *   [4 bytes:  uint32 size (number of transitions)]
 *   [4 bytes:  uint32 state_dim]
 *   [size * state_dim * 4 bytes: states, float32]
 *   [size * 4 bytes:             actions, int32]
 *   [size * state_dim * 4 bytes: next_states, float32]
 *
 * Returns 1 on success, 0 on failure. */
int replay_save(const Replay *r, const char *path);

/* Load a buffer's contents from a file. The buffer must already be
 * created with capacity >= the file's stored size and state_dim matching
 * the file's stored state_dim.
 *
 * Returns 1 on success, 0 on failure (file missing, corrupt, capacity
 * too small, state_dim mismatch). */
int replay_load(Replay *r, const char *path);

#endif /* REPLAY_H */
