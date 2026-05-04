CC := cc
CSTD := -std=c11
WARN := -Wall -Wextra -Werror
INCLUDES := -Isrc
LDLIBS := -lm

BUILD_DIR := build
SRC := $(wildcard src/*.c)
LIB_SRC := $(filter-out src/main.c,$(SRC))
SAN := -fsanitize=address,undefined

.PHONY: build sanitize release test mnist collect_data train_world plan_random plan_cem demo visualize clean

# Library sources excluding gradcheck (only needed for tests).
EXAMPLE_LIB_SRC := $(filter-out src/gradcheck.c,$(LIB_SRC))

build: $(BUILD_DIR)/main

$(BUILD_DIR)/main: $(SRC)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -g -O0 $(INCLUDES) $(SRC) -o $@ $(LDLIBS)

sanitize:
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -g -O1 -fsanitize=address,undefined $(INCLUDES) $(SRC) -o $(BUILD_DIR)/main $(LDLIBS)

release:
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -O2 -DNDEBUG $(INCLUDES) $(SRC) -o $(BUILD_DIR)/main $(LDLIBS)

test:
	@mkdir -p $(BUILD_DIR)
	@set -e; \
	for t in tests/test_*.c; do \
		[ -e "$$t" ] || { echo "no tests found"; exit 0; }; \
		name=$$(basename $$t .c); \
		echo "==> building $$name"; \
		$(CC) $(CSTD) $(WARN) -g -O1 $(SAN) $(INCLUDES) $$t $(LIB_SRC) -o $(BUILD_DIR)/$$name $(LDLIBS); \
		echo "==> running $$name"; \
		$(BUILD_DIR)/$$name; \
	done

collect_data: $(BUILD_DIR)/collect_data
	./$(BUILD_DIR)/collect_data

# Minimal link: this example only needs grid + replay primitives, no ML stack.
$(BUILD_DIR)/collect_data: examples/collect_data.c src/arena.c src/random.c src/grid.c src/replay.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -g -O1 $(SAN) $(INCLUDES) examples/collect_data.c src/arena.c src/random.c src/grid.c src/replay.c -o $@ $(LDLIBS)

train_world: $(BUILD_DIR)/train_world
	./$(BUILD_DIR)/train_world

# Uses the full library (math, autograd, training, save_load, grid, replay).
$(BUILD_DIR)/train_world: examples/train_world.c $(EXAMPLE_LIB_SRC)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -O2 -DNDEBUG $(INCLUDES) examples/train_world.c $(EXAMPLE_LIB_SRC) -o $@ $(LDLIBS)

plan_random: $(BUILD_DIR)/plan_random
	./$(BUILD_DIR)/plan_random

# Inference + planning; no training needed but EXAMPLE_LIB_SRC sweeps in
# planner.c automatically via the wildcard.
$(BUILD_DIR)/plan_random: examples/plan_random.c $(EXAMPLE_LIB_SRC)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -O2 -DNDEBUG $(INCLUDES) examples/plan_random.c $(EXAMPLE_LIB_SRC) -o $@ $(LDLIBS)

plan_cem: $(BUILD_DIR)/plan_cem
	./$(BUILD_DIR)/plan_cem

$(BUILD_DIR)/plan_cem: examples/plan_cem.c $(EXAMPLE_LIB_SRC)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -O2 -DNDEBUG $(INCLUDES) examples/plan_cem.c $(EXAMPLE_LIB_SRC) -o $@ $(LDLIBS)

# Full pipeline: data collection -> training -> both planners + comparison.
# Caches artifacts in data/; pass --fresh to regenerate.
demo: $(BUILD_DIR)/demo
	./$(BUILD_DIR)/demo

$(BUILD_DIR)/demo: examples/demo.c $(EXAMPLE_LIB_SRC)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -O2 -DNDEBUG $(INCLUDES) examples/demo.c $(EXAMPLE_LIB_SRC) -o $@ $(LDLIBS)

# Visualizer: real-time terminal rendering of the agent. Stage 1 has no
# library dependencies; later stages will link grid/model/planner.
visualize: $(BUILD_DIR)/visualize
	./$(BUILD_DIR)/visualize

$(BUILD_DIR)/visualize: examples/visualize.c $(EXAMPLE_LIB_SRC)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -O2 -DNDEBUG $(INCLUDES) examples/visualize.c $(EXAMPLE_LIB_SRC) -o $@ $(LDLIBS)

mnist: $(BUILD_DIR)/mnist
	./$(BUILD_DIR)/mnist

# Built with -O2 (no sanitizers): the benchmark runs 180k forward+backward
# passes; correctness is already validated under sanitizers via `make test`.
$(BUILD_DIR)/mnist: examples/mnist.c $(EXAMPLE_LIB_SRC)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CSTD) $(WARN) -O2 -DNDEBUG $(INCLUDES) examples/mnist.c $(EXAMPLE_LIB_SRC) -o $@ $(LDLIBS)

clean:
	rm -rf $(BUILD_DIR)
