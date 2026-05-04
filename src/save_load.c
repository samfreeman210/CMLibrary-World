#include "save_load.h"

#include <stdio.h>
#include <stdint.h>
#include "tensor.h"

/* ----- Save -------------------------------------------------------------*/

int model_save(const Model *m, const char *path) {
    if (m == NULL || path == NULL) return 0;
    if (m->params == NULL) return 0;

    FILE *f = fopen(path, "wb");
    if (f == NULL) return 0;

    /* Header. */
    uint32_t magic     = WMLB_MAGIC;
    uint32_t version   = WMLB_VERSION;
    uint32_t n_params  = (uint32_t)m->n_params;

    if (fwrite(&magic,    sizeof(uint32_t), 1, f) != 1) goto fail;
    if (fwrite(&version,  sizeof(uint32_t), 1, f) != 1) goto fail;
    if (fwrite(&n_params, sizeof(uint32_t), 1, f) != 1) goto fail;

    /* Per-parameter blocks. */
    for (size_t i = 0; i < m->n_params; i++) {
        Tensor *p = m->params[i];
        uint32_t rows = (uint32_t)p->value.rows;
        uint32_t cols = (uint32_t)p->value.cols;
        size_t   n    = p->value.rows * p->value.cols;

        if (fwrite(&rows, sizeof(uint32_t), 1, f) != 1)   goto fail;
        if (fwrite(&cols, sizeof(uint32_t), 1, f) != 1)   goto fail;
        if (fwrite(p->value.data, sizeof(float), n, f) != n) goto fail;
    }

    fclose(f);
    return 1;

fail:
    fclose(f);
    return 0;
}

/* ----- Load -------------------------------------------------------------*/

/* Load reads the entire file, validates everything, and only then writes
 * into the model. This means a partially-corrupt file cannot leave the
 * model in a half-loaded state.
 *
 * To do this without dynamic allocation outside the model's scope, we
 * use a two-pass approach:
 *   Pass 1: read header, then for each parameter, read its shape header
 *           and validate against model. Skip past the value bytes via fseek.
 *   Pass 2: rewind to first parameter, read each parameter's values into
 *           the model's parameter mats.
 *
 * If pass 1 fails, the model is untouched. If pass 2 fails mid-read (rare —
 * we already validated the file structure), some parameters may have new
 * values and others old. We document this as a known edge case rather than
 * adding a third pass with a temp buffer. */
int model_load(Model *m, const char *path) {
    if (m == NULL || path == NULL) return 0;
    if (m->params == NULL) return 0;

    FILE *f = fopen(path, "rb");
    if (f == NULL) return 0;

    /* --- Pass 1: validate. --- */
    uint32_t magic, version, n_params;
    if (fread(&magic,    sizeof(uint32_t), 1, f) != 1) goto fail;
    if (fread(&version,  sizeof(uint32_t), 1, f) != 1) goto fail;
    if (fread(&n_params, sizeof(uint32_t), 1, f) != 1) goto fail;

    if (magic   != WMLB_MAGIC)            goto fail;
    if (version != WMLB_VERSION)          goto fail;
    if ((size_t)n_params != m->n_params)  goto fail;

    /* Save the position just after the header so we can rewind here. */
    long params_start = ftell(f);
    if (params_start < 0) goto fail;

    for (size_t i = 0; i < m->n_params; i++) {
        Tensor *p = m->params[i];
        uint32_t rows, cols;

        if (fread(&rows, sizeof(uint32_t), 1, f) != 1) goto fail;
        if (fread(&cols, sizeof(uint32_t), 1, f) != 1) goto fail;

        if ((size_t)rows != p->value.rows) goto fail;
        if ((size_t)cols != p->value.cols) goto fail;

        /* Skip past the values; we'll come back in pass 2. */
        long n_bytes = (long)rows * (long)cols * (long)sizeof(float);
        if (fseek(f, n_bytes, SEEK_CUR) != 0) goto fail;
    }

    /* --- Pass 2: read values into model parameters. --- */
    if (fseek(f, params_start, SEEK_SET) != 0) goto fail;

    for (size_t i = 0; i < m->n_params; i++) {
        Tensor *p = m->params[i];
        size_t n = p->value.rows * p->value.cols;

        /* Skip the shape header bytes (already validated in pass 1). */
        if (fseek(f, 2 * sizeof(uint32_t), SEEK_CUR) != 0) goto fail;

        if (fread(p->value.data, sizeof(float), n, f) != n) goto fail;
    }

    fclose(f);
    return 1;

fail:
    fclose(f);
    return 0;
}
