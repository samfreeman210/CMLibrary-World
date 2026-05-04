#ifndef ARENA_H
#define ARENA_H

#include <stddef.h>
#include <stdint.h>

#endif // ARENA_H

typedef struct {
    uint8_t *data;
    size_t size;
    size_t pos;
} Arena;
