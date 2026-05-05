/* random.c - PCG-XSH-RR */
#include "random.h"

#include <stddef.h>

#define PCG_DEFAULT_INC 0xda3e39cb94b95bdbULL

void rng_seed(RNG *r, uint64_t seed) {
    if (r == NULL) {
        return;
    }
    r->state = 0;
    r->inc   = PCG_DEFAULT_INC;
    /* mix seed in; PCG reference does this dance to avoid bad first output */
    (void)rng_u32(r);
    r->state += seed;
    (void)rng_u32(r);
}

uint32_t rng_u32(RNG *r) {
    if (r == NULL) {
        return 0;
    }

    uint64_t oldstate = r->state;
    r->state = oldstate * 6364136223846793005ULL + r->inc;

    uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint32_t rot = (uint32_t)(oldstate >> 59u);

    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
}

float rng_f32(RNG *r) {
    /* 24 high bits / 2^24: matches float mantissa, strictly < 1.0 */
    uint32_t bits = rng_u32(r) >> 8;
    return (float)bits / (float)(1u << 24);
}

float rng_f32_range(RNG *r, float lo, float hi) {
    return lo + (hi - lo) * rng_f32(r);
}
