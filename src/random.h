#ifndef RANDOM_H
#define RANDOM_H

#include <stdint.h>

/*
 * PCG (Permuted Congruential Generator) random number generator.
 *
 * Why PCG: better statistical quality than C's rand(), platform-independent
 * (rand() varies across libc implementations), small state, fast. Same seed
 * always produces the same sequence — important for reproducible training.
 *
 * Reference: https://www.pcg-random.org/
 *
 * This is a single-stream PCG-XSH-RR with 64-bit state and 32-bit output.
 * Sufficient quality for ML weight initialization and stochastic training;
 * NOT cryptographically secure.
 */

typedef struct {
    uint64_t state;
    uint64_t inc;    /* stream selector; must be odd */
} RNG;

/* Initialize RNG with a seed. The same seed always produces the same
 * sequence of outputs. */
void rng_seed(RNG *r, uint64_t seed);

/* Produce a uniformly distributed 32-bit unsigned integer.
 * Each call advances the RNG state. */
uint32_t rng_u32(RNG *r);

/* Produce a uniformly distributed float in [0.0, 1.0). */
float rng_f32(RNG *r);

/* Produce a uniformly distributed float in [lo, hi). Caller must ensure
 * lo < hi; otherwise behavior is undefined. */
float rng_f32_range(RNG *r, float lo, float hi);

#endif /* RANDOM_H */
