/* replay.h - replay buffer for (state, action, next_state) transitions */
#ifndef REPLAY_H
#define REPLAY_H

#include <stddef.h>
#include "arena.h"
#include "random.h"

/* Ring buffer; pushing past capacity overwrites oldest. Sampling is uniform
 * with replacement. Actions stored as ints; trainer one-hots at load time. */

typedef struct {
    float *states;
    int   *actions;
    float *next_states;

    size_t capacity;
    size_t size;
    size_t head;

    size_t state_dim;
} Replay;

int  replay_create(Replay *r, Arena *a, size_t capacity, size_t state_dim);
void replay_push(Replay *r, const float *state, int action,
                 const float *next_state);

void replay_sample_batch(const Replay *r, size_t batch_size, RNG *rng,
                          float *batch_states, int *batch_actions,
                          float *batch_next_states);

void replay_get(const Replay *r, size_t i,
                float *state, int *action, float *next_state);

/* file format:
 *   magic "RPLY" | version u32 | size u32 | state_dim u32
 *   states (size*state_dim f32) | actions (size i32) | next_states (size*state_dim f32) */
int replay_save(const Replay *r, const char *path);
int replay_load(Replay *r, const char *path);

#endif
