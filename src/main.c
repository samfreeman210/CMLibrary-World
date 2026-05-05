/* main.c - arena smoke test */
#include <stdio.h>
#include "arena.h"

int main(void) {
    Arena a;
    if (!arena_create(&a, 1024)) {
        printf("arena_create failed\n");
        return 1;
    }
    int *xs = (int *)arena_push(&a, sizeof(int), 10);
    if (xs == NULL) {
        printf("arena_push failed\n");
        arena_destroy(&a);
        return 1;
    }
    for (int i = 0; i < 10; i++) {
        xs[i] = i * i;
    }
    printf("arena smoke test: xs[7] = %d (expected 49)\n", xs[7]);
    arena_destroy(&a);
    return 0;
}
