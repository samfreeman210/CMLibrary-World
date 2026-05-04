#ifndef SAVE_LOAD_H
#define SAVE_LOAD_H

#include "model.h"

/*
 * Model serialization.
 *
 * File format (little-endian, no padding):
 *   [4 bytes: magic "WMLB"]
 *   [4 bytes: format version, uint32]
 *   [4 bytes: number of parameters, uint32]
 *   for each parameter, in order matching model->params:
 *     [4 bytes: rows, uint32]
 *     [4 bytes: cols, uint32]
 *     [rows * cols * 4 bytes: values, float32 row-major]
 *
 * Saving writes parameter values from model->params in order.
 * Loading reads the same and validates that shapes match before writing
 * any data into the model.
 */

#define WMLB_MAGIC   0x424C4D57u  /* "WMLB" little-endian */
#define WMLB_VERSION 1u

/* Save model parameters to a file.
 * Returns 1 on success, 0 on failure (file write error, NULL inputs). */
int model_save(const Model *m, const char *path);

/* Load model parameters from a file.
 * The model must already be built and compiled with the SAME architecture
 * the file was saved from. This function does NOT reconstruct the graph;
 * it only overwrites parameter values.
 *
 * Returns 1 on success, 0 on failure. Failure modes include:
 *   - file does not exist or cannot be opened
 *   - magic number mismatch (not our file)
 *   - version mismatch (file from a future or incompatible version)
 *   - parameter count mismatch (different architecture)
 *   - per-parameter shape mismatch (different architecture)
 *   - I/O error mid-read
 *
 * On failure, the model's parameter values are unchanged. */
int model_load(Model *m, const char *path);

#endif /* SAVE_LOAD_H */
