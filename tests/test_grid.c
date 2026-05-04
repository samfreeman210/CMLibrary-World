#include "../src/grid.h"
#include "../src/random.h"

#include <math.h>
#include <stdio.h>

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

static int approx_eq(float a, float b, float tol) {
    float d = a - b; if (d < 0) d = -d;
    return d < tol;
}

/* ----- Reset placement ---------------------------------------------------*/

static void test_reset_distinct(RNG *rng) {
    printf("test_reset_distinct\n");
    int all_in_bounds = 1;
    int all_distinct  = 1;
    for (int i = 0; i < 100; i++) {
        Grid g;
        grid_init(&g, 50);
        grid_reset(&g, rng);
        if (g.agent_x < 0 || g.agent_x >= GRID_SIZE) all_in_bounds = 0;
        if (g.agent_y < 0 || g.agent_y >= GRID_SIZE) all_in_bounds = 0;
        if (g.goal_x  < 0 || g.goal_x  >= GRID_SIZE) all_in_bounds = 0;
        if (g.goal_y  < 0 || g.goal_y  >= GRID_SIZE) all_in_bounds = 0;
        if (g.agent_x == g.goal_x && g.agent_y == g.goal_y) all_distinct = 0;
        if (g.steps != 0) { CHECK(0, "reset zeroes steps"); return; }
        if (g.done  != 0) { CHECK(0, "reset zeroes done");  return; }
    }
    CHECK(all_in_bounds, "reset places agent and goal in-bounds");
    CHECK(all_distinct,  "reset places agent and goal at distinct cells");
}

/* ----- Step transitions --------------------------------------------------*/

static void test_step_basic(void) {
    printf("test_step_basic\n");
    Grid g; grid_init(&g, 50);
    g.agent_x = 2; g.agent_y = 2;
    g.goal_x  = 0; g.goal_y  = 0;  /* far away — no goal-reach interference */

    grid_step(&g, ACTION_UP);
    CHECK(g.agent_x == 2 && g.agent_y == 1, "up: y decreases");

    grid_step(&g, ACTION_DOWN);
    CHECK(g.agent_x == 2 && g.agent_y == 2, "down: y increases");

    grid_step(&g, ACTION_LEFT);
    CHECK(g.agent_x == 1 && g.agent_y == 2, "left: x decreases");

    grid_step(&g, ACTION_RIGHT);
    CHECK(g.agent_x == 2 && g.agent_y == 2, "right: x increases");

    CHECK(g.steps == 4, "step counter increments each step");
}

static void test_step_bounds_clamp(void) {
    printf("test_step_bounds_clamp\n");
    Grid g; grid_init(&g, 50);

    /* Top-left corner: up and left should be no-ops. */
    g.agent_x = 0; g.agent_y = 0;
    g.goal_x  = 4; g.goal_y  = 4;
    grid_step(&g, ACTION_UP);
    CHECK(g.agent_x == 0 && g.agent_y == 0, "up at top edge: stays put");
    grid_step(&g, ACTION_LEFT);
    CHECK(g.agent_x == 0 && g.agent_y == 0, "left at left edge: stays put");

    /* Bottom-right corner: down and right should be no-ops. */
    g.agent_x = GRID_SIZE - 1; g.agent_y = GRID_SIZE - 1;
    grid_step(&g, ACTION_DOWN);
    CHECK(g.agent_x == GRID_SIZE - 1 && g.agent_y == GRID_SIZE - 1, "down at bottom: stays put");
    grid_step(&g, ACTION_RIGHT);
    CHECK(g.agent_x == GRID_SIZE - 1 && g.agent_y == GRID_SIZE - 1, "right at right edge: stays put");
}

static void test_goal_reach(void) {
    printf("test_goal_reach\n");
    Grid g; grid_init(&g, 50);
    g.agent_x = 2; g.agent_y = 2;
    g.goal_x  = 3; g.goal_y  = 2;

    int reached = grid_step(&g, ACTION_RIGHT);
    CHECK(reached == 1, "step returns 1 when reaching goal");
    CHECK(g.done == 1,  "done flag set on reach");

    /* Reset and confirm a non-goal step does NOT set done. */
    g.agent_x = 0; g.agent_y = 0;
    g.goal_x  = 4; g.goal_y  = 4;
    g.done    = 0;
    int r2 = grid_step(&g, ACTION_RIGHT);
    CHECK(r2 == 0, "step returns 0 when not reaching goal");
    CHECK(g.done == 0, "done flag unset when not reaching goal");
}

/* ----- Encoding ----------------------------------------------------------*/

static void test_encode_state_range(void) {
    printf("test_encode_state_range\n");
    Grid g; grid_init(&g, 50);
    int all_in_unit = 1;
    for (int x = 0; x < GRID_SIZE; x++) {
        for (int y = 0; y < GRID_SIZE; y++) {
            g.agent_x = x; g.agent_y = y;
            float s[2];
            grid_encode_state(&g, s);
            if (s[0] < 0.0f || s[0] > 1.0f) all_in_unit = 0;
            if (s[1] < 0.0f || s[1] > 1.0f) all_in_unit = 0;
        }
    }
    CHECK(all_in_unit, "encoded state in [0, 1] for every cell");

    /* Spot-check the endpoints. */
    g.agent_x = 0; g.agent_y = 0;
    float s0[2]; grid_encode_state(&g, s0);
    CHECK(approx_eq(s0[0], 0.0f, 1e-6f) && approx_eq(s0[1], 0.0f, 1e-6f),
          "(0,0) encodes to (0.0, 0.0)");

    g.agent_x = GRID_SIZE - 1; g.agent_y = GRID_SIZE - 1;
    float s1[2]; grid_encode_state(&g, s1);
    CHECK(approx_eq(s1[0], 1.0f, 1e-6f) && approx_eq(s1[1], 1.0f, 1e-6f),
          "(4,4) encodes to (1.0, 1.0)");
}

static void test_encode_decode_roundtrip(void) {
    printf("test_encode_decode_roundtrip\n");
    Grid g; grid_init(&g, 50);
    int all_match = 1;
    for (int x = 0; x < GRID_SIZE; x++) {
        for (int y = 0; y < GRID_SIZE; y++) {
            g.agent_x = x; g.agent_y = y;
            float s[2];
            grid_encode_state(&g, s);
            int xi, yi;
            grid_decode_state(s, &xi, &yi);
            if (xi != x || yi != y) { all_match = 0; break; }
        }
    }
    CHECK(all_match, "encode/decode round-trips for every cell");
}

static void test_encode_action_onehot(void) {
    printf("test_encode_action_onehot\n");
    int all_valid = 1;
    for (int a = 0; a < GRID_N_ACTIONS; a++) {
        float v[GRID_N_ACTIONS];
        grid_encode_action(a, v);
        float sum = 0;
        for (int i = 0; i < GRID_N_ACTIONS; i++) {
            sum += v[i];
            if (i == a) {
                if (v[i] != 1.0f) { all_valid = 0; }
            } else {
                if (v[i] != 0.0f) { all_valid = 0; }
            }
        }
        if (sum != 1.0f) all_valid = 0;
    }
    CHECK(all_valid, "encode_action produces one-hot for every action");

    /* Out-of-range action: all zeros. */
    float v[GRID_N_ACTIONS];
    grid_encode_action(-1, v);
    int all_zero = 1;
    for (int i = 0; i < GRID_N_ACTIONS; i++) if (v[i] != 0.0f) all_zero = 0;
    CHECK(all_zero, "out-of-range action encodes to all zeros");
}

/* ----- Entry point -------------------------------------------------------*/

int main(void) {
    RNG rng;
    rng_seed(&rng, 7);

    test_reset_distinct(&rng);
    test_step_basic();
    test_step_bounds_clamp();
    test_goal_reach();
    test_encode_state_range();
    test_encode_decode_roundtrip();
    test_encode_action_onehot();

    printf("\n%d / %d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
