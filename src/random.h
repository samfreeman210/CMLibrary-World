/* random.h - PCG-XSH-RR rng; deterministic from seed */
#ifndef RANDOM_H
#define RANDOM_H

#include <stdint.h>

typedef struct {
    uint64_t state;
    uint64_t inc;    /* must be odd */
} RNG;

void     rng_seed(RNG *r, uint64_t seed);
uint32_t rng_u32(RNG *r);
float    rng_f32(RNG *r);
float    rng_f32_range(RNG *r, float lo, float hi);

#endif
