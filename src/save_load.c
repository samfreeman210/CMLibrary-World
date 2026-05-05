/* save_load.c - model serialization */
#include "save_load.h"

#include <stdio.h>
#include <stdint.h>
#include "tensor.h"

int model_save(const Model *m, const char *path) {
    if (m == NULL || path == NULL) return 0;
    if (m->params == NULL) return 0;

    FILE *f = fopen(path, "wb");
    if (f == NULL) return 0;

    uint32_t magic     = WMLB_MAGIC;
    uint32_t version   = WMLB_VERSION;
    uint32_t n_params  = (uint32_t)m->n_params;

    if (fwrite(&magic,    sizeof(uint32_t), 1, f) != 1) goto fail;
    if (fwrite(&version,  sizeof(uint32_t), 1, f) != 1) goto fail;
    if (fwrite(&n_params, sizeof(uint32_t), 1, f) != 1) goto fail;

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

/* Two-pass load: validate everything first, then write. A partially-corrupt
 * file can't leave the model half-loaded. */
int model_load(Model *m, const char *path) {
    if (m == NULL || path == NULL) return 0;
    if (m->params == NULL) return 0;

    FILE *f = fopen(path, "rb");
    if (f == NULL) return 0;

    uint32_t magic, version, n_params;
    if (fread(&magic,    sizeof(uint32_t), 1, f) != 1) goto fail;
    if (fread(&version,  sizeof(uint32_t), 1, f) != 1) goto fail;
    if (fread(&n_params, sizeof(uint32_t), 1, f) != 1) goto fail;

    if (magic   != WMLB_MAGIC)            goto fail;
    if (version != WMLB_VERSION)          goto fail;
    if ((size_t)n_params != m->n_params)  goto fail;

    long params_start = ftell(f);
    if (params_start < 0) goto fail;

    for (size_t i = 0; i < m->n_params; i++) {
        Tensor *p = m->params[i];
        uint32_t rows, cols;

        if (fread(&rows, sizeof(uint32_t), 1, f) != 1) goto fail;
        if (fread(&cols, sizeof(uint32_t), 1, f) != 1) goto fail;

        if ((size_t)rows != p->value.rows) goto fail;
        if ((size_t)cols != p->value.cols) goto fail;

        long n_bytes = (long)rows * (long)cols * (long)sizeof(float);
        if (fseek(f, n_bytes, SEEK_CUR) != 0) goto fail;
    }

    if (fseek(f, params_start, SEEK_SET) != 0) goto fail;

    for (size_t i = 0; i < m->n_params; i++) {
        Tensor *p = m->params[i];
        size_t n = p->value.rows * p->value.cols;

        if (fseek(f, 2 * sizeof(uint32_t), SEEK_CUR) != 0) goto fail;

        if (fread(p->value.data, sizeof(float), n, f) != n) goto fail;
    }

    fclose(f);
    return 1;

fail:
    fclose(f);
    return 0;
}
