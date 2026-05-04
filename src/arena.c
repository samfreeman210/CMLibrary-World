#include "arena.h"

#include <stdlib.h>
#include <string.h>

/* Alignment for all returned pointers. 16 bytes is sufficient for SIMD types
 * and for any standard scalar (double, int64_t, pointers on 64-bit). */
#define ARENA_ALIGN 16

/* Round `n` up to the next multiple of `align`. `align` must be a power of 2. */
static size_t align_up(size_t n, size_t align) {
    return (n + (align - 1)) & ~(align - 1);
}

int arena_create(Arena *a, size_t capacity) {
    if (a == NULL || capacity == 0) {
        return 0;
    }
    a->data = (uint8_t *)malloc(capacity);
    if (a->data == NULL) {
        return 0;
    }
    a->size = capacity;
    a->pos  = 0;
    return 1;
}

void *arena_push(Arena *a, size_t item_size, size_t count) {
    if (a == NULL || a->data == NULL) {
        return NULL;
    }

    /* Overflow-safe size computation: if item_size * count would overflow,
     * reject the request. SIZE_MAX / item_size gives the largest count that
     * won't overflow when multiplied. */
    if (item_size != 0 && count > (SIZE_MAX / item_size)) {
        return NULL;
    }
    size_t bytes = item_size * count;

    /* Align the current bump position up to ARENA_ALIGN before allocating. */
    size_t aligned_pos = align_up(a->pos, ARENA_ALIGN);

    /* Check that aligned_pos + bytes fits in the arena. Done in two steps
     * to avoid integer overflow on aligned_pos + bytes. */
    if (aligned_pos > a->size || bytes > a->size - aligned_pos) {
        return NULL;
    }

    void *ptr = a->data + aligned_pos;
    a->pos = aligned_pos + bytes;

    /* Zero-initialize so callers don't see uninitialized memory. */
    memset(ptr, 0, bytes);

    return ptr;
}

void arena_reset(Arena *a) {
    if (a == NULL) {
        return;
    }
    a->pos = 0;
}

void arena_destroy(Arena *a) {
    if (a == NULL) {
        return;
    }
    free(a->data);
    a->data = NULL;
    a->size = 0;
    a->pos  = 0;
}
