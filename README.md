# worldmodel-c

A from-scratch C implementation skeleton for exploring world models, neural
networks, and small language models in plain C11. Intentionally minimal:
single-file translation units, hand-rolled math, no external deps beyond libm.

## Layout

- `src/`      — library and `main.c` entrypoint
- `tests/`    — `test_*.c` files; each is built and run by `make test`
- `examples/` — small standalone programs
- `data/`     — datasets and weights (`*.bin` ignored by git)
- `docs/`     — notes
- `build/`    — build artifacts (ignored)

## Build

```sh
make            # debug build -> build/main
make sanitize   # ASan + UBSan build
make release    # -O2 build
make test       # build & run every tests/test_*.c
make clean
```

Toolchain: `cc`, C11, `-Wall -Wextra -Werror`, linked with `-lm`.

## References / attribution

This project learns from and borrows ideas from:

- [tsoding/nn.h](https://github.com/tsoding/nn.h) — minimal neural net in C
- [Magicalbat/videos](https://github.com/Magicalbat/videos) — graphics/math from-scratch in C
- [karpathy/micrograd](https://github.com/karpathy/micrograd) — autograd engine
- [karpathy/llama2.c](https://github.com/karpathy/llama2.c) — LLM inference in pure C
