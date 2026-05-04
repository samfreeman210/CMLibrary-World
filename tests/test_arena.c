#include "../src/arena.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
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

static void test_basic_allocation(void) {
    printf("test_basic_allocation\n");
    Arena a;
    CHECK(arena_create(&a, 1024) == 1, "arena_create succeeds");

    int *xs = (int *)arena_push(&a, sizeof(int), 10);
    CHECK(xs != NULL, "arena_push returns non-NULL");

    for (int i = 0; i < 10; i++) xs[i] = i * 3;
    for (int i = 0; i < 10; i++) {
        if (xs[i] != i * 3) {
            CHECK(0, "values survive write/read");
            arena_destroy(&a);
            return;
        }
    }
    CHECK(1, "values survive write/read");

    arena_destroy(&a);
}

static void test_zero_initialization(void) {
    printf("test_zero_initialization\n");
    Arena a;
    arena_create(&a, 1024);

    /* Push, write garbage, reset, push again — the new allocation
     * should be zeroed even though the underlying bytes are dirty. */
    int *first = (int *)arena_push(&a, sizeof(int), 16);
    for (int i = 0; i < 16; i++) first[i] = 0xDEADBEEF;

    arena_reset(&a);

    int *second = (int *)arena_push(&a, sizeof(int), 16);
    int all_zero = 1;
    for (int i = 0; i < 16; i++) {
        if (second[i] != 0) { all_zero = 0; break; }
    }
    CHECK(all_zero, "memory is zero-initialized after push");

    arena_destroy(&a);
}

static void test_capacity_exhaustion(void) {
    printf("test_capacity_exhaustion\n");
    Arena a;
    arena_create(&a, 256);

    /* First push fits. */
    void *p1 = arena_push(&a, 1, 200);
    CHECK(p1 != NULL, "first push within capacity succeeds");

    /* Second push exceeds remaining capacity. Should return NULL,
     * not crash, not silently wrap. */
    void *p2 = arena_push(&a, 1, 200);
    CHECK(p2 == NULL, "push exceeding capacity returns NULL");

    /* Arena should still be usable for smaller requests. */
    void *p3 = arena_push(&a, 1, 16);
    CHECK(p3 != NULL, "smaller push after rejection still works");

    arena_destroy(&a);
}

static void test_alignment(void) {
    printf("test_alignment\n");
    Arena a;
    arena_create(&a, 4096);

    /* Make several allocations of awkward sizes; every returned pointer
     * should still be 16-byte aligned. */
    int aligned = 1;
    size_t weird_sizes[] = {1, 3, 7, 13, 17, 23, 31};
    for (size_t i = 0; i < sizeof(weird_sizes) / sizeof(weird_sizes[0]); i++) {
        void *p = arena_push(&a, weird_sizes[i], 1);
        if (((uintptr_t)p) % 16 != 0) {
            aligned = 0;
            break;
        }
    }
    CHECK(aligned, "all returned pointers are 16-byte aligned");

    arena_destroy(&a);
}

static void test_no_overlap(void) {
    printf("test_no_overlap\n");
    Arena a;
    arena_create(&a, 1024);

    char *buf1 = (char *)arena_push(&a, sizeof(char), 32);
    char *buf2 = (char *)arena_push(&a, sizeof(char), 32);

    /* Write distinct patterns into each, confirm they don't bleed into each other. */
    memset(buf1, 0xAA, 32);
    memset(buf2, 0xBB, 32);

    int buf1_clean = 1, buf2_clean = 1;
    for (int i = 0; i < 32; i++) {
        if ((unsigned char)buf1[i] != 0xAA) buf1_clean = 0;
        if ((unsigned char)buf2[i] != 0xBB) buf2_clean = 0;
    }
    CHECK(buf1_clean && buf2_clean, "separate allocations don't overlap");

    arena_destroy(&a);
}

static void test_reset_reuses_memory(void) {
    printf("test_reset_reuses_memory\n");
    Arena a;
    arena_create(&a, 256);

    void *p1 = arena_push(&a, 1, 200);
    arena_reset(&a);
    void *p2 = arena_push(&a, 1, 200);

    CHECK(p1 == p2, "reset returns bump pointer to start");

    arena_destroy(&a);
}

static void test_null_safety(void) {
    printf("test_null_safety\n");

    /* These must not crash. */
    arena_reset(NULL);
    arena_destroy(NULL);
    void *p = arena_push(NULL, 4, 4);
    CHECK(p == NULL, "arena_push(NULL, ...) returns NULL");

    Arena a;
    int ok = arena_create(NULL, 1024);
    CHECK(ok == 0, "arena_create(NULL, ...) returns 0");
    ok = arena_create(&a, 0);
    CHECK(ok == 0, "arena_create(_, 0) returns 0");
}

static void test_overflow_rejection(void) {
    printf("test_overflow_rejection\n");
    Arena a;
    arena_create(&a, 1024);

    /* SIZE_MAX/2 items of 4 bytes each would overflow size_t when multiplied.
     * arena_push must detect this and return NULL, not silently allocate
     * a small amount. */
    void *p = arena_push(&a, 4, SIZE_MAX / 2);
    CHECK(p == NULL, "huge multiplication overflow rejected");

    /* Valid request of size 0 items: depending on philosophy, this could
     * return NULL or a pointer to zero bytes. We accept either as long as
     * it doesn't crash and doesn't advance the bump pointer in a broken way. */
    size_t pos_before = a.pos;
    void *p_zero = arena_push(&a, 4, 0);
    (void)p_zero;
    CHECK(a.pos >= pos_before, "zero-count push doesn't corrupt arena state");

    arena_destroy(&a);
}

/* Entry point --------------------------------------------------------------*/

int main(void) {
    test_basic_allocation();
    test_zero_initialization();
    test_capacity_exhaustion();
    test_alignment();
    test_no_overlap();
    test_reset_reuses_memory();
    test_null_safety();
    test_overflow_rejection();

    printf("\n%d / %d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
