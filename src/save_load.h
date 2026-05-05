/* save_load.h - binary serialization for trained models */
#ifndef SAVE_LOAD_H
#define SAVE_LOAD_H

#include "model.h"

/* file format (little-endian):
 *   magic "WMLB" | version u32 | n_params u32
 *   per param:  rows u32 | cols u32 | rows*cols floats (row-major)
 *
 * load only overwrites parameter values — the model graph must already
 * be built and compiled with the same architecture. */

#define WMLB_MAGIC   0x424C4D57u
#define WMLB_VERSION 1u

int model_save(const Model *m, const char *path);
int model_load(Model *m, const char *path);

#endif
