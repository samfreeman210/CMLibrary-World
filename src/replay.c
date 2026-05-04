#include "replay.h"

#include <stdio.h>
#include <stdint.h>
#include <string.h>

#define RPLY_MAGIC   0x594C5052u  /* "RPLY" little-endian */
#define RPLY_VERSION 1u

int replay_create(Replay *r, Arena *a, size_t capacity, size_t state_dim) {
    if (r == NULL || a == NULL || capacity == 0 || state_dim == 0) return 0;

    memset(r, 0, sizeof(*r));
    r->capacity  = capacity;
    r->state_dim = state_dim;

    r->states      = (float *)arena_push(a, sizeof(float), capacity * state_dim);
    r->actions     = (int   *)arena_push(a, sizeof(int),   capacity);
    r->next_states = (float *)arena_push(a, sizeof(float), capacity * state_dim);

    if (r->states == NULL || r->actions == NULL || r->next_states == NULL) {
        return 0;
    }
    return 1;
}

void replay_push(Replay *r, const float *state, int action,
                 const float *next_state) {
    if (r == NULL || state == NULL || next_state == NULL) return;

    size_t idx = r->head;
    memcpy(r->states      + idx * r->state_dim, state,
           r->state_dim * sizeof(float));
    r->actions[idx] = action;
    memcpy(r->next_states + idx * r->state_dim, next_state,
           r->state_dim * sizeof(float));

    r->head = (r->head + 1) % r->capacity;
    if (r->size < r->capacity) r->size++;
}

void replay_get(const Replay *r, size_t i,
                float *state, int *action, float *next_state) {
    if (r == NULL || i >= r->size) return;

    if (state)
        memcpy(state, r->states + i * r->state_dim,
               r->state_dim * sizeof(float));
    if (action)
        *action = r->actions[i];
    if (next_state)
        memcpy(next_state, r->next_states + i * r->state_dim,
               r->state_dim * sizeof(float));
}

void replay_sample_batch(const Replay *r, size_t batch_size, RNG *rng,
                          float *batch_states, int *batch_actions,
                          float *batch_next_states) {
    if (r == NULL || rng == NULL || r->size == 0) return;

    for (size_t b = 0; b < batch_size; b++) {
        /* Uniform random index in [0, r->size). Modulo is fine — see the
         * shuffle discussion in train.c; for r->size up to a few million
         * the modulo bias on a 32-bit RNG is negligible. */
        size_t i = (size_t)(rng_u32(rng) % (uint32_t)r->size);

        if (batch_states)
            memcpy(batch_states + b * r->state_dim,
                   r->states    + i * r->state_dim,
                   r->state_dim * sizeof(float));
        if (batch_actions)
            batch_actions[b] = r->actions[i];
        if (batch_next_states)
            memcpy(batch_next_states + b * r->state_dim,
                   r->next_states     + i * r->state_dim,
                   r->state_dim * sizeof(float));
    }
}

/* ----- File I/O ---------------------------------------------------------*/

int replay_save(const Replay *r, const char *path) {
    if (r == NULL || path == NULL) return 0;

    FILE *f = fopen(path, "wb");
    if (f == NULL) return 0;

    uint32_t magic     = RPLY_MAGIC;
    uint32_t version   = RPLY_VERSION;
    uint32_t size      = (uint32_t)r->size;
    uint32_t state_dim = (uint32_t)r->state_dim;

    if (fwrite(&magic,     sizeof(uint32_t), 1, f) != 1) goto fail;
    if (fwrite(&version,   sizeof(uint32_t), 1, f) != 1) goto fail;
    if (fwrite(&size,      sizeof(uint32_t), 1, f) != 1) goto fail;
    if (fwrite(&state_dim, sizeof(uint32_t), 1, f) != 1) goto fail;

    /* Note: we save only `size` entries, not full capacity, and we save
     * them in storage order (positions 0..size-1). For a buffer that's
     * been used as a ring (size == capacity, head wrapped), this means
     * the file's logical order is the buffer's index order, not insertion
     * order. For our use case (collect-once, no wrap), this is the same
     * thing. If we ever needed insertion-order semantics, we'd reorder
     * here using `head`. */
    size_t state_floats = r->size * r->state_dim;
    if (fwrite(r->states, sizeof(float), state_floats, f) != state_floats)
        goto fail;
    if (fwrite(r->actions, sizeof(int), r->size, f) != r->size)
        goto fail;
    if (fwrite(r->next_states, sizeof(float), state_floats, f) != state_floats)
        goto fail;

    fclose(f);
    return 1;

fail:
    fclose(f);
    return 0;
}

int replay_load(Replay *r, const char *path) {
    if (r == NULL || path == NULL || r->states == NULL) return 0;

    FILE *f = fopen(path, "rb");
    if (f == NULL) return 0;

    uint32_t magic, version, size, state_dim;
    if (fread(&magic,     sizeof(uint32_t), 1, f) != 1) goto fail;
    if (fread(&version,   sizeof(uint32_t), 1, f) != 1) goto fail;
    if (fread(&size,      sizeof(uint32_t), 1, f) != 1) goto fail;
    if (fread(&state_dim, sizeof(uint32_t), 1, f) != 1) goto fail;

    if (magic     != RPLY_MAGIC)            goto fail;
    if (version   != RPLY_VERSION)          goto fail;
    if (state_dim != (uint32_t)r->state_dim) goto fail;
    if ((size_t)size > r->capacity)         goto fail;

    size_t state_floats = (size_t)size * r->state_dim;
    if (fread(r->states, sizeof(float), state_floats, f) != state_floats)
        goto fail;
    if (fread(r->actions, sizeof(int), size, f) != size)
        goto fail;
    if (fread(r->next_states, sizeof(float), state_floats, f) != state_floats)
        goto fail;

    r->size = (size_t)size;
    r->head = (size_t)size % r->capacity;  /* next write would go after data */

    fclose(f);
    return 1;

fail:
    fclose(f);
    return 0;
}
