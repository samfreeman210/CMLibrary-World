#ifndef ARENA_H
#define ARENA_H

#include <stddef.h>
#include <stdint.h>

/*
 * Arena allocator.
 *
 * An arena is a single contiguous block of memory. Allocations are made by
 * advancing a "bump" pointer; individual allocations cannot be freed.
 * The entire arena is freed at once with arena_destroy.
 *
 * Why: simpler memory model, no leaks possible, fast allocation. Good fit
 * for ML graphs where the entire compute graph lives and dies together.
 */

typedef struct {
    uint8_t *data;   /* base pointer to the underlying buffer            */
    size_t   size;   /* total capacity in bytes                          */
    size_t   pos;    /* current bump offset; bytes used so far           */
} Arena;

/* Allocate an arena with `capacity` bytes of backing storage.
 * Returns 1 on success, 0 on failure (out of memory). */
int arena_create(Arena *a, size_t capacity);

/* Allocate `count` items of `item_size` bytes each from the arena.
 * Returns NULL if the request would exceed the arena's capacity.
 * Memory is zero-initialized. Returned pointer is aligned to 16 bytes. */
void *arena_push(Arena *a, size_t item_size, size_t count);

/* Reset the arena's bump pointer to 0 without freeing the backing storage.
 * After this, the arena is empty and can be reused. Any pointers previously
 * returned by arena_push are invalidated. */
void arena_reset(Arena *a);

/* Free the arena's backing storage. After this, the Arena struct is zeroed
 * and must not be used unless re-initialized via arena_create. */
void arena_destroy(Arena *a);

#endif /* ARENA_H */
