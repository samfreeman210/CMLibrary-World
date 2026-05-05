/* arena.h - bump allocator: reserve/commit, no individual frees */
#ifndef ARENA_H
#define ARENA_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *data;
    size_t   size;
    size_t   pos;
} Arena;

int   arena_create(Arena *a, size_t capacity);
void *arena_push(Arena *a, size_t item_size, size_t count);
void  arena_reset(Arena *a);
void  arena_destroy(Arena *a);

#endif
