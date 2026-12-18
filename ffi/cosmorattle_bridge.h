/* Copyright 2026 CosmoRattle contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * C ABI for linking external C, C++, Fortran (iso_c_binding), and persistent
 * Python/Cobaya/CAMB workers into CosmoRattle with minimal overhead.
 */

#ifndef COSMORATTLE_BRIDGE_H
#define COSMORATTLE_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Standard C/C++/Fortran likelihood plugin signatures.
 *
 * A shared library loaded via `type: shared_library` must export at least:
 *   double cosmorattle_logpost(const double* theta, size_t dim, void* ctx);
 *
 * Optional lifecycle hooks (may be omitted if stateless):
 *   void* cosmorattle_init(const char* config_str);
 *   void  cosmorattle_free(void* ctx);
 */
typedef void*  (*cr_init_fn)(const char* config_str);
typedef double (*cr_eval_fn)(const double* theta, size_t dim, void* ctx);
typedef void   (*cr_free_fn)(void* ctx);

typedef struct cr_so_handle cr_so_handle;
typedef struct cr_worker_handle cr_worker_handle;

/* Dynamically loads a C/C++/Fortran shared library (.so / .dylib). */
cr_so_handle* cr_so_open(
    const char* so_path,
    const char* init_sym,
    const char* eval_sym,
    const char* free_sym,
    const char* config_str,
    char* err_buf,
    size_t err_buf_len
);

double cr_so_eval(const cr_so_handle* h, const double* theta, size_t dim);
void   cr_so_close(cr_so_handle* h);

/* Spawns a persistent binary-framed Cobaya/CAMB Python worker process. */
cr_worker_handle* cr_worker_spawn(
    const char* python_bin,
    const char* worker_script,
    const char* cobaya_yaml,
    const char* param_names_csv,
    int use_logpost,
    int omp_threads,
    char* err_buf,
    size_t err_buf_len
);

double cr_worker_eval(cr_worker_handle* h, const double* theta, size_t dim);
void   cr_worker_close(cr_worker_handle* h);

#ifdef __cplusplus
}
#endif

#endif /* COSMORATTLE_BRIDGE_H */
