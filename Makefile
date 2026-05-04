CC := cc
CSTD := -std=c11
WARN := -Wall -Wextra -Werror
INCLUDES := -Isrc
LDLIBS := -lm

BUILD_DIR := build
SRC := $(wildcard src/*.c)
LIB_SRC := $(filter-out src/main.c,$(SRC))
SAN := -fsanitize=address,undefined

.PHONY: build sanitize release test clean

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

clean:
	rm -rf $(BUILD_DIR)
