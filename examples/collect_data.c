/* collect_data.c - random-policy rollouts; dumps transitions to data/transitions.bin */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/arena.h"
#include "../src/random.h"
#include "../src/grid.h"
#include "../src/replay.h"

#define N_TRANSITIONS  10000
#define EPISODE_LEN    50
#define N_EPISODES     (N_TRANSITIONS / EPISODE_LEN)
#define OUTPUT_PATH    "data/transitions.bin"

int main(void) {
    printf("data collection\n");
    printf("===============\n\n");

    Arena arena;
    if (!arena_create(&arena, 4 * 1024 * 1024)) {
        fprintf(stderr, "arena_create failed\n");
        return 1;
    }

    Replay buffer;
    if (!replay_create(&buffer, &arena, N_TRANSITIONS, GRID_STATE_DIM)) {
        fprintf(stderr, "replay_create failed\n");
        return 1;
    }

    RNG rng;
    rng_seed(&rng, 12345);

    Grid g;
    grid_init(&g, EPISODE_LEN);

    int action_counts[GRID_N_ACTIONS] = {0};
    int episodes_with_goal = 0;

    printf("running %d episodes of %d steps each...\n", N_EPISODES, EPISODE_LEN);

    /* No early termination — agent keeps moving past goal-reach so the data
     * uniformly samples dynamics rather than biasing toward easy starts. */
    for (int ep = 0; ep < N_EPISODES; ep++) {
        grid_reset(&g, &rng);

        int touched_goal_this_ep = 0;

        for (int step = 0; step < EPISODE_LEN; step++) {
            float state[GRID_STATE_DIM];
            grid_encode_state(&g, state);

            int action = (int)(rng_u32(&rng) % GRID_N_ACTIONS);
            action_counts[action]++;

            int reached = grid_step(&g, action);
            if (reached) touched_goal_this_ep = 1;

            float next_state[GRID_STATE_DIM];
            grid_encode_state(&g, next_state);

            replay_push(&buffer, state, action, next_state);
        }

        if (touched_goal_this_ep) episodes_with_goal++;
    }

    printf("collected %zu transitions\n", buffer.size);
    printf("\naction distribution (should be roughly uniform):\n");
    for (int a = 0; a < GRID_N_ACTIONS; a++) {
        const char *names[] = {"UP", "DOWN", "LEFT", "RIGHT"};
        float pct = 100.0f * (float)action_counts[a] / (float)N_TRANSITIONS;
        printf("  %-5s  %5d  (%.1f%%)\n", names[a], action_counts[a], pct);
    }

    printf("\n%d / %d episodes touched goal at least once (%.0f%%)\n",
           episodes_with_goal, N_EPISODES,
           100.0f * (float)episodes_with_goal / (float)N_EPISODES);

    printf("\nsaving to %s ...\n", OUTPUT_PATH);
    if (!replay_save(&buffer, OUTPUT_PATH)) {
        fprintf(stderr, "replay_save failed\n");
        return 1;
    }

    /* round-trip check */
    Arena verify_arena;
    arena_create(&verify_arena, 4 * 1024 * 1024);
    Replay verified;
    replay_create(&verified, &verify_arena, N_TRANSITIONS, GRID_STATE_DIM);
    if (!replay_load(&verified, OUTPUT_PATH)) {
        fprintf(stderr, "replay_load failed during verification\n");
        return 1;
    }

    if (verified.size != buffer.size) {
        fprintf(stderr, "FAIL: loaded size %zu != saved size %zu\n",
                verified.size, buffer.size);
        return 1;
    }

    int mismatch = 0;
    for (int k = 0; k < 10; k++) {
        size_t i = (size_t)(rng_u32(&rng) % (uint32_t)buffer.size);
        float s1[GRID_STATE_DIM], s2[GRID_STATE_DIM];
        float ns1[GRID_STATE_DIM], ns2[GRID_STATE_DIM];
        int a1, a2;
        replay_get(&buffer,   i, s1, &a1, ns1);
        replay_get(&verified, i, s2, &a2, ns2);
        if (a1 != a2) mismatch = 1;
        for (size_t d = 0; d < GRID_STATE_DIM; d++) {
            if (s1[d]  != s2[d])  mismatch = 1;
            if (ns1[d] != ns2[d]) mismatch = 1;
        }
    }
    if (mismatch) {
        fprintf(stderr, "FAIL: round-trip mismatch in spot check\n");
        return 1;
    }

    printf("round-trip verified (10 random transitions match exactly)\n");
    printf("\ndone.\n");

    arena_destroy(&arena);
    arena_destroy(&verify_arena);
    return 0;
}
