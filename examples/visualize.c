/*
 * World model agent visualizer.
 *
 * Stage 4: wire to real world model + planner. Animated single episode.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <signal.h>
#include <stdarg.h>
#include <math.h>
#include <sys/ioctl.h>

#include "../src/arena.h"
#include "../src/random.h"
#include "../src/mat.h"
#include "../src/tensor.h"
#include "../src/ops.h"
#include "../src/model.h"
#include "../src/save_load.h"
#include "../src/grid.h"
#include "../src/planner.h"

/* ----- Architecture (must match train_world.c) -------------------------*/

#define INPUT_DIM    (GRID_STATE_DIM + GRID_ACTION_DIM)
#define HIDDEN_DIM   32
#define OUTPUT_DIM   GRID_STATE_DIM

/* ----- Animation pacing ------------------------------------------------*/

/* Microseconds per pause. The "predict" pause shows the imagination panel
 * so the viewer reads what the agent thinks will happen, then "act" pause
 * lets them see the real world update. */
#define PAUSE_PREDICT_US 350000   /* 0.35 s */
#define PAUSE_ACT_US     200000   /* 0.20 s */

/* ----- ANSI sequences --------------------------------------------------*/

#define ANSI_ALT_SCREEN_ON  "\x1b[?1049h"
#define ANSI_ALT_SCREEN_OFF "\x1b[?1049l"
#define ANSI_CURSOR_HIDE    "\x1b[?25l"
#define ANSI_CURSOR_SHOW    "\x1b[?25h"
#define ANSI_CLEAR_SCREEN   "\x1b[2J"
#define ANSI_CURSOR_HOME    "\x1b[H"
#define ANSI_RESET          "\x1b[0m"
#define ANSI_FG_DIM         "\x1b[2m"
#define ANSI_FG_BRIGHT      "\x1b[1m"
#define ANSI_FG_BRIGHT_CYAN  "\x1b[96m"
#define ANSI_FG_BRIGHT_GREEN "\x1b[92m"
#define ANSI_FG_MAGENTA     "\x1b[35m"
#define ANSI_FG_YELLOW      "\x1b[33m"

/* ----- Terminal state management (unchanged from stage 3) --------------*/

static volatile sig_atomic_t g_in_alt_screen = 0;

static int term_get_size(int *rows, int *cols) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0) {
        *rows = ws.ws_row;
        *cols = ws.ws_col;
        return 1;
    }
    *rows = 24; *cols = 80;
    return 0;
}

static void term_cleanup(void) {
    if (g_in_alt_screen) {
        fputs(ANSI_CURSOR_SHOW, stdout);
        fputs(ANSI_RESET, stdout);
        fputs(ANSI_ALT_SCREEN_OFF, stdout);
        fflush(stdout);
        g_in_alt_screen = 0;
    }
}

static void term_sigint_handler(int sig) {
    (void)sig;
    term_cleanup();
    _exit(130);
}

static int term_init(void) {
    if (!isatty(STDOUT_FILENO)) {
        fprintf(stderr, "visualize: stdout is not a terminal\n");
        return 0;
    }
    setvbuf(stdout, NULL, _IOFBF, 4096);
    struct sigaction sa = {0};
    sa.sa_handler = term_sigint_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, NULL);

    fputs(ANSI_ALT_SCREEN_ON, stdout);
    fputs(ANSI_CLEAR_SCREEN,  stdout);
    fputs(ANSI_CURSOR_HOME,   stdout);
    fputs(ANSI_CURSOR_HIDE,   stdout);
    fflush(stdout);
    g_in_alt_screen = 1;
    return 1;
}

static void term_goto(int row, int col) {
    printf("\x1b[%d;%dH", row, col);
}

static void term_printf_at(int row, int col, const char *fmt, ...) {
    term_goto(row, col);
    va_list args;
    va_start(args, fmt);
    vprintf(fmt, args);
    va_end(args);
}

/* Clear a rectangular region by printing spaces. Used to wipe panel
 * contents before re-rendering, so stale text doesn't bleed through. */
static void term_clear_region(int row, int col, int width, int height) {
    for (int r = 0; r < height; r++) {
        term_goto(row + r, col);
        for (int c = 0; c < width; c++) putchar(' ');
    }
}

/* ----- Panel rendering -------------------------------------------------*/

#define PANEL_W   28
#define PANEL_H   13
#define GRID_COLS 9
#define PANEL_GAP 2
#define LOG_LINES 6

#define BOX_TL "\xe2\x94\x8c"
#define BOX_TR "\xe2\x94\x90"
#define BOX_BL "\xe2\x94\x94"
#define BOX_BR "\xe2\x94\x98"
#define BOX_H  "\xe2\x94\x80"
#define BOX_V  "\xe2\x94\x82"

static const char *ACTION_NAMES[GRID_N_ACTIONS] = { "UP", "DOWN", "LEFT", "RIGHT" };

static void render_panel_frame(int row, int col, int w, int h, const char *title) {
    term_goto(row, col);
    fputs(BOX_TL, stdout);
    fputs(BOX_H, stdout);
    printf(" %s ", title);
    int title_consumed = 2 + 1 + (int)strlen(title) + 1;
    int remaining = w - title_consumed - 1;
    for (int i = 0; i < remaining; i++) fputs(BOX_H, stdout);
    fputs(BOX_TR, stdout);

    for (int r = 1; r < h - 1; r++) {
        term_goto(row + r, col);
        fputs(BOX_V, stdout);
        term_goto(row + r, col + w - 1);
        fputs(BOX_V, stdout);
    }
    term_goto(row + h - 1, col);
    fputs(BOX_BL, stdout);
    for (int i = 0; i < w - 2; i++) fputs(BOX_H, stdout);
    fputs(BOX_BR, stdout);
}

static void render_world_panel(int row, int col, const Grid *g) {
    /* Wipe the interior before rendering so previous frame's content
     * doesn't bleed through. Don't wipe the border — re-rendering it
     * is wasted work. */
    term_clear_region(row + 1, col + 1, PANEL_W - 2, PANEL_H - 2);

    int grid_col = col + 1 + (PANEL_W - 2 - GRID_COLS) / 2;
    int grid_row = row + 2;

    for (int y = 0; y < GRID_SIZE; y++) {
        term_goto(grid_row + y, grid_col);
        for (int x = 0; x < GRID_SIZE; x++) {
            const char *glyph;
            const char *color;
            if (x == g->agent_x && y == g->agent_y) {
                glyph = "A"; color = ANSI_FG_BRIGHT_CYAN;
            } else if (x == g->goal_x && y == g->goal_y) {
                glyph = "G"; color = ANSI_FG_BRIGHT_GREEN;
            } else {
                glyph = "."; color = ANSI_FG_DIM;
            }
            printf("%s%s%s ", color, glyph, ANSI_RESET);
        }
    }

    int status_row = row + GRID_SIZE + 3;
    term_printf_at(status_row,     col + 2, "agent: (%d, %d)", g->agent_x, g->agent_y);
    term_printf_at(status_row + 1, col + 2, "goal:  (%d, %d)", g->goal_x,  g->goal_y);
}

static void render_imagination_panel(int row, int col,
                                      const Grid *g,
                                      const int (*predicted)[2],
                                      int predicted_count,
                                      float pred_error) {
    term_clear_region(row + 1, col + 1, PANEL_W - 2, PANEL_H - 2);

    int grid_col = col + 1 + (PANEL_W - 2 - GRID_COLS) / 2;
    int grid_row = row + 2;

    for (int y = 0; y < GRID_SIZE; y++) {
        term_goto(grid_row + y, grid_col);
        for (int x = 0; x < GRID_SIZE; x++) {
            const char *glyph;
            const char *color;
            if (x == g->goal_x && y == g->goal_y) {
                glyph = "G"; color = ANSI_FG_BRIGHT_GREEN;
            } else if (x == g->agent_x && y == g->agent_y) {
                glyph = "a"; color = ANSI_FG_BRIGHT_CYAN;
            } else {
                int is_predicted = 0;
                for (int i = 0; i < predicted_count; i++) {
                    if (predicted[i][0] == x && predicted[i][1] == y) {
                        is_predicted = 1; break;
                    }
                }
                if (is_predicted) {
                    glyph = "p"; color = ANSI_FG_MAGENTA;
                } else {
                    glyph = "."; color = ANSI_FG_DIM;
                }
            }
            printf("%s%s%s ", color, glyph, ANSI_RESET);
        }
    }

    int status_row = row + GRID_SIZE + 3;
    term_printf_at(status_row,     col + 2, "horizon:    %d steps", predicted_count);
    term_printf_at(status_row + 1, col + 2, "pred error: %.4f", (double)pred_error);
}

typedef struct {
    int episode, episode_total;
    int step, step_max;
    const char *planner_name;
    int last_action;
    int n_samples;
    float best_score;
} PlannerInfo;

static void render_planner_panel(int row, int col, const PlannerInfo *info) {
    term_clear_region(row + 1, col + 1, PANEL_W - 2, PANEL_H - 2);

    int r = row + 2;
    term_printf_at(r++, col + 2, "Episode  %d / %d", info->episode, info->episode_total);
    term_printf_at(r++, col + 2, "Step     %d / %d", info->step,    info->step_max);
    term_printf_at(r++, col + 2, "Method   %s%s%s",
        ANSI_FG_BRIGHT, info->planner_name, ANSI_RESET);
    r++;

    if (info->last_action >= 0 && info->last_action < GRID_N_ACTIONS) {
        term_printf_at(r++, col + 2, "Action   %s%s%s",
            ANSI_FG_YELLOW, ACTION_NAMES[info->last_action], ANSI_RESET);
    } else {
        term_printf_at(r++, col + 2, "Action   ---");
    }
    r++;
    term_printf_at(r++, col + 2, "Samples  %d", info->n_samples);
    term_printf_at(r++, col + 2, "Score    %.3f", (double)info->best_score);
}

/* ----- Episode log -----------------------------------------------------*/

/* Circular buffer of recent events. Rendered below the panels.
 * On overflow, oldest line is overwritten. */
typedef struct {
    char lines[LOG_LINES][80];
    int  next;        /* next write index */
    int  count;       /* number of valid lines */
} EventLog;

static void log_init(EventLog *log) {
    memset(log, 0, sizeof(*log));
}

static void log_pushf(EventLog *log, const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(log->lines[log->next], sizeof(log->lines[0]), fmt, args);
    va_end(args);
    log->next = (log->next + 1) % LOG_LINES;
    if (log->count < LOG_LINES) log->count++;
}

static void render_log(int row, int col, int width, const EventLog *log) {
    /* Wipe area first. */
    term_clear_region(row, col, width, LOG_LINES + 1);
    term_printf_at(row, col, "%sEpisode log:%s", ANSI_FG_DIM, ANSI_RESET);

    /* Print in chronological order: oldest first. Compute starting index
     * such that we walk count entries forward from there. */
    int start = (log->count < LOG_LINES) ? 0 : log->next;
    for (int i = 0; i < log->count; i++) {
        int idx = (start + i) % LOG_LINES;
        term_printf_at(row + 1 + i, col + 2, "%s>%s %s",
            ANSI_FG_DIM, ANSI_RESET, log->lines[idx]);
    }
}

/* ----- World model: build + load --------------------------------------*/

static Model *build_world_model(Arena *a) {
    Model *m = model_create(a);
    Tensor *x  = tensor_input(a, INPUT_DIM, 1);
    Tensor *y  = tensor_input(a, OUTPUT_DIM, 1);
    Tensor *W0 = tensor_param(a, HIDDEN_DIM, INPUT_DIM);
    Tensor *b0 = tensor_param(a, HIDDEN_DIM, 1);
    Tensor *W1 = tensor_param(a, HIDDEN_DIM, HIDDEN_DIM);
    Tensor *b1 = tensor_param(a, HIDDEN_DIM, 1);
    Tensor *W2 = tensor_param(a, OUTPUT_DIM, HIDDEN_DIM);
    Tensor *b2 = tensor_param(a, OUTPUT_DIM, 1);

    Tensor *t0a = tensor_matmul(a, W0, x);
    Tensor *t0b = tensor_add(a, t0a, b0);
    Tensor *h1  = tensor_relu(a, t0b);
    Tensor *t1a = tensor_matmul(a, W1, h1);
    Tensor *t1b = tensor_add(a, t1a, b1);
    Tensor *h2  = tensor_relu(a, t1b);
    Tensor *t2a = tensor_matmul(a, W2, h2);
    Tensor *out = tensor_add(a, t2a, b2);
    Tensor *cost = tensor_mse(a, y, out);

    model_set_input(m, x);
    model_set_output(m, out);
    model_set_desired_output(m, y);
    model_set_cost(m, cost);
    if (!model_compile(m)) return NULL;
    return m;
}

/* ----- Planner glue ----------------------------------------------------*/

/* Roll out an action sequence through the world model and decode each
 * predicted state to integer cell coordinates for visualization. The
 * planner uses continuous floats internally; the visualizer needs cells. */
static void rollout_for_viz(Model *wm,
                             const float *current_state,
                             const int *actions, int horizon,
                             int (*out_cells)[2]) {
    float state[GRID_STATE_DIM];
    memcpy(state, current_state, GRID_STATE_DIM * sizeof(float));

    for (int t = 0; t < horizon; t++) {
        float *in = wm->input->value.data;
        in[0] = state[0]; in[1] = state[1];
        for (int a = 0; a < GRID_N_ACTIONS; a++) {
            in[GRID_STATE_DIM + a] = (a == actions[t]) ? 1.0f : 0.0f;
        }
        program_forward(wm->forward_prog);
        state[0] = MAT_AT(wm->output->value, 0, 0);
        state[1] = MAT_AT(wm->output->value, 1, 0);

        int cx, cy;
        grid_decode_state(state, &cx, &cy);
        out_cells[t][0] = cx;
        out_cells[t][1] = cy;
    }
}

/* Plan + populate visualization data. We call the planner like the
 * regular evaluation programs do, but we ALSO need the action sequence
 * the planner committed to (not just the first action) so we can show
 * the predicted trajectory.
 *
 * The simplest approach: re-run a single rollout starting from the chosen
 * action, plus continued actions sampled greedily (i.e., the planner's
 * "best sequence"). Since random shooting and CEM both internally
 * compute many sequences but only return the first action, we don't
 * have direct access to the sequence they preferred.
 *
 * For the visualizer we cheat slightly: we let the planner return the
 * first action, then we sample a follow-on rollout using random actions
 * to fill in the imagined trajectory. Honest framing: the imagination
 * panel shows "where the agent thinks it could end up if it continues
 * with the chosen action and improvises after". This is qualitatively
 * what the planner is doing — only the first action is committed; later
 * steps will be re-planned with fresh information. */
static int plan_and_visualize(Model *wm,
                               const float *current_state,
                               const float *goal_state,
                               int planner_kind,
                               Arena *scratch, RNG *rng,
                               int horizon,
                               int (*out_predicted_cells)[2],
                               float *out_pred_error,
                               float *out_score,
                               int *out_n_samples) {
    arena_reset(scratch);

    int chosen;
    float score = 0.0f;

    if (planner_kind == 0) {
        RandomShootingConfig cfg = {
            .n_samples = 64, .horizon = horizon,
            .n_actions = GRID_N_ACTIONS, .state_dim = GRID_STATE_DIM,
        };
        chosen = plan_random(wm, current_state, goal_state, &cfg, scratch, rng);
        *out_n_samples = cfg.n_samples;
    } else {
        CEMConfig cfg = {
            .n_samples = 64, .n_elites = 8, .n_iterations = 4,
            .horizon = horizon,
            .n_actions = GRID_N_ACTIONS, .state_dim = GRID_STATE_DIM,
            .smoothing = 0.7f,
        };
        chosen = plan_cem(wm, current_state, goal_state, &cfg, scratch, rng);
        *out_n_samples = cfg.n_samples;
    }

    if (chosen < 0) return -1;

    /* Build the visualization rollout: first action is the chosen one,
     * followed by random fill-ins. */
    int vis_actions[16];
    if (horizon > 16) horizon = 16;
    vis_actions[0] = chosen;
    for (int t = 1; t < horizon; t++) {
        vis_actions[t] = (int)(rng_u32(rng) % GRID_N_ACTIONS);
    }
    rollout_for_viz(wm, current_state, vis_actions, horizon, out_predicted_cells);

    /* Score = negative L2 distance from final predicted cell to goal cell. */
    int gx, gy;
    grid_decode_state(goal_state, &gx, &gy);
    int fx = out_predicted_cells[horizon - 1][0];
    int fy = out_predicted_cells[horizon - 1][1];
    float dx = (float)(fx - gx);
    float dy = (float)(fy - gy);
    score = -sqrtf(dx * dx + dy * dy);
    *out_score = score;

    /* Approximate prediction "error" for display: distance between the
     * final predicted cell and where the chosen action would actually
     * lead in one real step. Cheap approximation that gives a sense of
     * model confidence. */
    Grid sim;
    grid_init(&sim, 50);
    int cx, cy;
    grid_decode_state(current_state, &cx, &cy);
    sim.agent_x = cx; sim.agent_y = cy;
    grid_step(&sim, chosen);
    /* True next state in normalized coords. */
    float scale = 1.0f / (float)(GRID_SIZE - 1);
    float true_next[2] = {
        (float)sim.agent_x * scale,
        (float)sim.agent_y * scale,
    };
    /* Predicted next state (continuous, before decoding). */
    float pred_next[2] = { current_state[0], current_state[1] };
    {
        float *in = wm->input->value.data;
        in[0] = current_state[0]; in[1] = current_state[1];
        for (int a = 0; a < GRID_N_ACTIONS; a++) {
            in[GRID_STATE_DIM + a] = (a == chosen) ? 1.0f : 0.0f;
        }
        program_forward(wm->forward_prog);
        pred_next[0] = MAT_AT(wm->output->value, 0, 0);
        pred_next[1] = MAT_AT(wm->output->value, 1, 0);
    }
    float ex = pred_next[0] - true_next[0];
    float ey = pred_next[1] - true_next[1];
    *out_pred_error = sqrtf(ex * ex + ey * ey);

    return chosen;
}

/* ----- Episode runner --------------------------------------------------*/

typedef struct {
    int reached;       /* 1 if goal reached, 0 if step-limit hit */
    int steps_taken;   /* g.steps at episode end, regardless of outcome */
} EpisodeOutcome;

static EpisodeOutcome run_episode(Model *wm,
                        Arena *scratch,
                        RNG *rng,
                        int episode_idx,
                        int episode_total,
                        int planner_kind,
                        int top_row, int col0, int col1, int col2,
                        int log_row,
                        int max_steps,
                        int horizon) {
    Grid g;
    grid_init(&g, max_steps);
    grid_reset(&g, rng);

    EventLog log;
    log_init(&log);
    log_pushf(&log, "episode start: agent (%d,%d) -> goal (%d,%d)",
              g.agent_x, g.agent_y, g.goal_x, g.goal_y);

    /* Draw the panel frames once. The render_*_panel functions only wipe
     * and redraw the interiors each frame, so the borders persist and
     * we save the frame-drawing cost on every step. */
    render_panel_frame(top_row, col0, PANEL_W, PANEL_H, "REAL WORLD");
    render_panel_frame(top_row, col1, PANEL_W, PANEL_H, "IMAGINATION");
    render_panel_frame(top_row, col2, PANEL_W, PANEL_H, "PLANNER");

    PlannerInfo info = {
        .episode = episode_idx + 1,
        .episode_total = episode_total,
        .step = 0,
        .step_max = max_steps,
        .planner_name = planner_kind == 0 ? "RANDOM" : "CEM",
        .last_action = -1,
        .n_samples = 0,
        .best_score = 0.0f,
    };

    /* Initial render: show starting state with no predictions yet. */
    int empty_cells[1][2] = {{0,0}};
    render_world_panel       (top_row, col0, &g);
    render_imagination_panel (top_row, col1, &g, empty_cells, 0, 0.0f);
    render_planner_panel     (top_row, col2, &info);
    render_log(log_row, col0, PANEL_W * 3 + PANEL_GAP * 2, &log);
    fflush(stdout);
    usleep(PAUSE_PREDICT_US);

    int reached = 0;
    for (int step = 0; step < max_steps; step++) {
        info.step = step + 1;

        float current[GRID_STATE_DIM], goal[GRID_STATE_DIM];
        grid_encode_state(&g, current);
        grid_encode_goal (&g, goal);

        int predicted[16][2];
        float pred_error = 0.0f;
        float score      = 0.0f;
        int   n_samples  = 0;

        int action = plan_and_visualize(wm, current, goal,
                                         planner_kind, scratch, rng,
                                         horizon, predicted,
                                         &pred_error, &score, &n_samples);
        if (action < 0) {
            log_pushf(&log, "ERROR: planner failed at step %d", step + 1);
            break;
        }

        info.last_action = action;
        info.n_samples   = n_samples;
        info.best_score  = score;

        /* Show prediction first. */
        render_imagination_panel(top_row, col1, &g, predicted, horizon, pred_error);
        render_planner_panel    (top_row, col2, &info);
        fflush(stdout);
        usleep(PAUSE_PREDICT_US);

        /* Apply action and re-render real world. */
        int got_goal = grid_step(&g, action);
        log_pushf(&log, "step %2d: %-5s -> (%d,%d)",
                  step + 1, ACTION_NAMES[action], g.agent_x, g.agent_y);

        render_world_panel(top_row, col0, &g);
        render_log(log_row, col0, PANEL_W * 3 + PANEL_GAP * 2, &log);
        fflush(stdout);
        usleep(PAUSE_ACT_US);

        if (got_goal) {
            reached = 1;
            log_pushf(&log, "GOAL REACHED in %d steps", g.steps);
            render_log(log_row, col0, PANEL_W * 3 + PANEL_GAP * 2, &log);
            fflush(stdout);
            break;
        }
    }

    if (!reached) {
        log_pushf(&log, "step limit reached, goal not found");
        render_log(log_row, col0, PANEL_W * 3 + PANEL_GAP * 2, &log);
        fflush(stdout);
    }

    EpisodeOutcome out = { .reached = reached, .steps_taken = g.steps };
    return out;
}

/* ----- Summary screen --------------------------------------------------*/

typedef struct {
    int   reached;          /* 1 if goal reached, 0 if step-limit */
    int   steps;            /* steps taken (whether reached or not) */
    int   planner_kind;     /* 0 = random, 1 = CEM */
} EpisodeResult;

static void render_summary(int top_row, int col,
                            const EpisodeResult *results, int n) {
    /* Wipe the area we'll write to. Generous bounds. */
    term_clear_region(top_row, col, 70, n + 8);

    term_printf_at(top_row, col, "%s%sEPISODE SUMMARY%s",
        ANSI_FG_BRIGHT, ANSI_FG_BRIGHT_CYAN, ANSI_RESET);

    int r = top_row + 2;
    term_printf_at(r++, col,
        "  ep | planner | result        | steps");
    term_printf_at(r++, col,
        "  ----|---------|---------------|------");

    int total_random_succ = 0, total_random = 0, random_steps = 0;
    int total_cem_succ    = 0, total_cem    = 0, cem_steps    = 0;

    for (int i = 0; i < n; i++) {
        const EpisodeResult *e = &results[i];
        const char *name = (e->planner_kind == 0) ? "RANDOM" : "CEM   ";
        const char *result_str;
        const char *result_color;
        if (e->reached) {
            result_str   = "GOAL REACHED ";
            result_color = ANSI_FG_BRIGHT_GREEN;
        } else {
            result_str   = "step limit   ";
            result_color = ANSI_FG_DIM;
        }
        term_printf_at(r++, col,
            "  %2d | %s  | %s%s%s | %3d",
            i + 1, name, result_color, result_str, ANSI_RESET, e->steps);

        if (e->planner_kind == 0) {
            total_random++;
            if (e->reached) { total_random_succ++; random_steps += e->steps; }
        } else {
            total_cem++;
            if (e->reached) { total_cem_succ++; cem_steps += e->steps; }
        }
    }

    r++;  /* blank line before aggregate stats */

    if (total_random > 0) {
        float pct = 100.0f * (float)total_random_succ / (float)total_random;
        float avg = total_random_succ > 0
            ? (float)random_steps / (float)total_random_succ
            : 0.0f;
        term_printf_at(r++, col,
            "  RANDOM: %d/%d success (%.0f%%)   avg steps: %.1f",
            total_random_succ, total_random, (double)pct, (double)avg);
    }
    if (total_cem > 0) {
        float pct = 100.0f * (float)total_cem_succ / (float)total_cem;
        float avg = total_cem_succ > 0
            ? (float)cem_steps / (float)total_cem_succ
            : 0.0f;
        term_printf_at(r++, col,
            "  CEM:    %d/%d success (%.0f%%)   avg steps: %.1f",
            total_cem_succ, total_cem, (double)pct, (double)avg);
    }
}

/* ----- Wait helper -----------------------------------------------------*/

/* Print prompt, wait for Enter. Used between episodes. */
static void prompt_continue(int row, int col, const char *msg) {
    term_clear_region(row, col, 70, 1);
    term_printf_at(row, col, "%s%s%s", ANSI_FG_DIM, msg, ANSI_RESET);
    fflush(stdout);
    /* Drain any leftover characters in the input buffer, then wait for Enter.
     * This is needed because if the user presses keys during animation, those
     * keystrokes accumulate and would skip the prompt. */
    int c;
    while ((c = getchar()) != '\n' && c != EOF) {
        /* discard */
    }
}

/* ----- Main ------------------------------------------------------------*/

int main(int argc, char **argv) {
    /* CLI flags. */
    int planner_kind = 1;     /* default: CEM */
    int n_episodes   = 3;
    int compare_mode = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--planner") == 0 && i + 1 < argc) {
            if      (strcmp(argv[i+1], "random") == 0) planner_kind = 0;
            else if (strcmp(argv[i+1], "cem")    == 0) planner_kind = 1;
            i++;
        } else if (strcmp(argv[i], "--episodes") == 0 && i + 1 < argc) {
            n_episodes = atoi(argv[i+1]);
            if (n_episodes < 1)  n_episodes = 1;
            if (n_episodes > 20) n_episodes = 20;
            i++;
        } else if (strcmp(argv[i], "--compare") == 0) {
            compare_mode = 1;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf(
                "usage: visualize [options]\n"
                "  --planner random|cem    select planner (default: cem)\n"
                "  --episodes N            run N episodes (default: 3)\n"
                "  --compare               alternate random/CEM each episode\n"
                "  --help                  show this message\n");
            return 0;
        }
    }

    /* Sanity check terminal size (same as before). */
    int term_rows, term_cols;
    term_get_size(&term_rows, &term_cols);
    int needed_w = PANEL_W * 3 + PANEL_GAP * 2 + 4;
    int needed_h = PANEL_H + LOG_LINES + 6;
    if (term_cols < needed_w) {
        fprintf(stderr, "visualize: terminal too narrow (need %d cols, got %d)\n",
                needed_w, term_cols);
        return 1;
    }
    if (term_rows < needed_h) {
        fprintf(stderr, "visualize: terminal too short (need %d rows, got %d)\n",
                needed_h, term_rows);
        return 1;
    }

    /* Build network and load weights — once, reused across episodes. */
    Arena model_arena, scratch;
    arena_create(&model_arena, 16 * 1024 * 1024);
    arena_create(&scratch,      4 * 1024 * 1024);

    Model *wm = build_world_model(&model_arena);
    if (wm == NULL) {
        fprintf(stderr, "build_world_model failed\n");
        return 1;
    }
    if (!model_load(wm, "data/world_model.bin")) {
        fprintf(stderr,
            "could not load data/world_model.bin\n"
            "did you run `make train_world` first?\n");
        return 1;
    }

    if (!term_init()) return 1;

    RNG rng;
    rng_seed(&rng, 314159);

    /* Episode results for the summary. */
    EpisodeResult results[20];
    int n_results = 0;

    /* Layout. */
    int top = 2;
    int col0 = 2;
    int col1 = col0 + PANEL_W + PANEL_GAP;
    int col2 = col1 + PANEL_W + PANEL_GAP;
    int log_row = top + PANEL_H + 2;
    int prompt_row = log_row + LOG_LINES + 2;

    for (int ep = 0; ep < n_episodes; ep++) {
        int this_planner = compare_mode ? (ep % 2) : planner_kind;

        EpisodeOutcome outcome = run_episode(wm, &scratch, &rng,
                                              ep, n_episodes,
                                              this_planner,
                                              top, col0, col1, col2,
                                              log_row,
                                              /*max_steps=*/30,
                                              /*horizon=*/8);

        results[n_results].reached      = outcome.reached;
        results[n_results].steps        = outcome.steps_taken;
        results[n_results].planner_kind = this_planner;
        n_results++;

        /* Pause between episodes (but not after the last). */
        if (ep < n_episodes - 1) {
            prompt_continue(prompt_row, col0,
                "press Enter for next episode...");
        }
    }

    /* Summary screen. Clear panels first to free up space. */
    fputs(ANSI_CLEAR_SCREEN, stdout);
    fputs(ANSI_CURSOR_HOME,  stdout);
    render_summary(2, 2, results, n_results);

    term_printf_at(2 + n_results + 8, 2,
        "%spress Enter to exit...%s", ANSI_FG_DIM, ANSI_RESET);
    fflush(stdout);
    getchar();

    term_cleanup();
    arena_destroy(&model_arena);
    arena_destroy(&scratch);
    return 0;
}
