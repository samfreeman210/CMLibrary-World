#include "random.h"

#include <stddef.h>

/* PCG default stream selector. Any odd 64-bit constant works; this one
 * is the recommended default from the PCG paper. */
#define PCG_DEFAULT_INC 0xda3e39cb94b95bdbULL

void rng_seed(RNG *r, uint64_t seed) {
    if (r == NULL) {
        return;
    }
    r->state = 0;
    r->inc   = PCG_DEFAULT_INC;
    /* Two iterations to mix the seed into the state. The PCG reference
     * implementation does this dance to avoid a poor-quality first output
     * when the seed is small (e.g., 0 or 1). */
    (void)rng_u32(r);
    r->state += seed;
    (void)rng_u32(r);
}

uint32_t rng_u32(RNG *r) {
    if (r == NULL) {
        return 0;
    }

    /* Step 1: advance the linear congruential state.
     * The multiplier is the LCG constant from Knuth / PCG reference. */
    uint64_t oldstate = r->state;
    r->state = oldstate * 6364136223846793005ULL + r->inc;

    /* Step 2: produce output by permuting the old state.
     * XSH = "xorshift high bits", RR = "random rotation".
     * The output is a 32-bit value derived from the high bits of the state,
     * with a rotation amount also derived from the state. This decorrelates
     * the output from the simple LCG sequence. */
    uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint32_t rot = (uint32_t)(oldstate >> 59u);

    /* Rotate xorshifted right by `rot` bits.
     * The `(-rot) & 31` trick computes (32 - rot) mod 32 without branching. */
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
}

float rng_f32(RNG *r) {
    /* Take 24 high bits of the random uint32 and divide by 2^24.
     * 24 bits matches the precision of a float's mantissa, so we don't
     * waste random bits we can't represent. Division by exact 2^24 keeps
     * the result strictly less than 1.0 and uniformly distributed. */
    uint32_t bits = rng_u32(r) >> 8;
    return (float)bits / (float)(1u << 24);
}

float rng_f32_range(RNG *r, float lo, float hi) {
    return lo + (hi - lo) * rng_f32(r);
}
