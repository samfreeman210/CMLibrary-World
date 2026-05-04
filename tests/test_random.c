#include "../src/random.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Test helpers --------------------------------------------------------------*/

static int tests_run = 0;
static int tests_passed = 0;

#define CHECK(cond, name) do {                                            \
    tests_run++;                                                          \
    if (cond) {                                                           \
        tests_passed++;                                                   \
        printf("  PASS  %s\n", name);                                     \
    } else {                                                              \
        printf("  FAIL  %s  (line %d)\n", name, __LINE__);                \
    }                                                                     \
} while (0)

/* Tests --------------------------------------------------------------------*/

static void test_determinism(void) {
    printf("test_determinism\n");

    /* Two RNGs with the same seed must produce identical sequences.
     * This is the contract that makes ML training reproducible. */
    RNG a, b;
    rng_seed(&a, 42);
    rng_seed(&b, 42);

    int identical = 1;
    for (int i = 0; i < 1000; i++) {
        if (rng_u32(&a) != rng_u32(&b)) { identical = 0; break; }
    }
    CHECK(identical, "same seed produces same sequence");

    /* Different seeds should produce different sequences. */
    RNG c, d;
    rng_seed(&c, 42);
    rng_seed(&d, 43);

    int any_different = 0;
    for (int i = 0; i < 100; i++) {
        if (rng_u32(&c) != rng_u32(&d)) { any_different = 1; break; }
    }
    CHECK(any_different, "different seeds produce different sequences");
}

static void test_f32_range(void) {
    printf("test_f32_range\n");

    /* rng_f32 must always return a value in [0, 1).
     * Sample many values and confirm none escape the range. */
    RNG r;
    rng_seed(&r, 12345);

    int in_range = 1;
    float min_seen =  1e30f;
    float max_seen = -1e30f;
    for (int i = 0; i < 100000; i++) {
        float x = rng_f32(&r);
        if (x < 0.0f || x >= 1.0f) { in_range = 0; break; }
        if (x < min_seen) min_seen = x;
        if (x > max_seen) max_seen = x;
    }
    CHECK(in_range, "rng_f32 stays in [0, 1)");

    /* With 100k samples, we should see values close to both endpoints. */
    CHECK(min_seen < 0.01f,  "rng_f32 produces values near 0");
    CHECK(max_seen > 0.99f,  "rng_f32 produces values near 1");
}

static void test_f32_range_custom(void) {
    printf("test_f32_range_custom\n");

    /* rng_f32_range(r, lo, hi) must always return a value in [lo, hi). */
    RNG r;
    rng_seed(&r, 7);

    int in_range = 1;
    for (int i = 0; i < 50000; i++) {
        float x = rng_f32_range(&r, -5.0f, 5.0f);
        if (x < -5.0f || x >= 5.0f) { in_range = 0; break; }
    }
    CHECK(in_range, "rng_f32_range stays in [lo, hi)");

    /* Asymmetric range should also work. */
    in_range = 1;
    for (int i = 0; i < 50000; i++) {
        float x = rng_f32_range(&r, 100.0f, 200.0f);
        if (x < 100.0f || x >= 200.0f) { in_range = 0; break; }
    }
    CHECK(in_range, "asymmetric range works");
}

static void test_uniformity(void) {
    printf("test_uniformity\n");

    /* Bucket many samples into 10 bins. With uniform distribution and N
     * samples, each bin should hold ~N/10 samples. We allow a ±15% margin
     * for sampling variance — generous, but the point is to catch a broken
     * RNG that piles everything into one bin, not to do real statistics. */
    RNG r;
    rng_seed(&r, 99);

    const int N = 100000;
    const int BINS = 10;
    int counts[10] = {0};
    for (int i = 0; i < N; i++) {
        float x = rng_f32(&r);
        int bin = (int)(x * BINS);
        if (bin >= BINS) bin = BINS - 1;  /* safety, x should be < 1 */
        counts[bin]++;
    }

    int expected = N / BINS;
    int margin   = expected * 15 / 100;
    int balanced = 1;
    for (int i = 0; i < BINS; i++) {
        if (counts[i] < expected - margin || counts[i] > expected + margin) {
            balanced = 0;
            break;
        }
    }
    CHECK(balanced, "rng_f32 distribution is roughly uniform across 10 bins");
}

static void test_no_obvious_correlation(void) {
    printf("test_no_obvious_correlation\n");

    /* A trivial sanity check: consecutive outputs should not be identical.
     * A broken RNG (e.g., one that returns the same value forever) would
     * fail this immediately. This is not a real statistical correlation
     * test — just a smoke alarm. */
    RNG r;
    rng_seed(&r, 2024);

    uint32_t prev = rng_u32(&r);
    int duplicates = 0;
    for (int i = 0; i < 1000; i++) {
        uint32_t cur = rng_u32(&r);
        if (cur == prev) duplicates++;
        prev = cur;
    }
    /* In 1000 samples of uint32, expected duplicates ≈ 0. Allow up to 2
     * for paranoid safety. */
    CHECK(duplicates <= 2, "no consecutive duplicates in 1000 samples");
}

static void test_null_safety(void) {
    printf("test_null_safety\n");

    /* These must not crash. */
    rng_seed(NULL, 42);
    uint32_t v = rng_u32(NULL);
    CHECK(v == 0, "rng_u32(NULL) returns 0");
}

/* Entry point --------------------------------------------------------------*/

int main(void) {
    test_determinism();
    test_f32_range();
    test_f32_range_custom();
    test_uniformity();
    test_no_obvious_correlation();
    test_null_safety();

    printf("\n%d / %d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
