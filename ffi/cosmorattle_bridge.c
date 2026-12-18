/* Copyright 2026 CosmoRattle contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Portable POSIX C99 bridge for:
 *   1. Direct dlopen/dlsym calls into compiled C / C++ / Fortran shared libraries
 *      (~3 ns call overhead, zero GIL, thread-safe when library is re-entrant).
 *   2. Persistent binary-framed IPC workers for Python Cobaya + CAMB
 *      (one process per chain bypasses the GIL; raw IEEE-754 f64 pipes avoid JSON).
 */

#define _POSIX_C_SOURCE 200809L

#include "cosmorattle_bridge.h"

#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

static void set_err(char* buf, size_t len, const char* msg) {
    if (buf && len > 0) {
        snprintf(buf, len, "%s", msg ? msg : "unknown error");
    }
}

/* ---- 1. Shared-library C / C++ / Fortran FFI ---- */

struct cr_so_handle {
    void* dl;
    cr_eval_fn eval_fn;
    cr_free_fn free_fn;
    void* ctx;
};

cr_so_handle* cr_so_open(
    const char* so_path,
    const char* init_sym,
    const char* eval_sym,
    const char* free_sym,
    const char* config_str,
    char* err_buf,
    size_t err_buf_len
) {
    if (!so_path || !so_path[0]) {
        set_err(err_buf, err_buf_len, "shared library path is empty");
        return NULL;
    }
    const char* eval_name = (eval_sym && eval_sym[0]) ? eval_sym : "cosmorattle_logpost";

    dlerror();
    void* dl = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        set_err(err_buf, err_buf_len, dlerror());
        return NULL;
    }

    dlerror();
    void* raw_eval = dlsym(dl, eval_name);
    const char* derr = dlerror();
    if (derr || !raw_eval) {
        if (err_buf && err_buf_len > 0) {
            snprintf(err_buf, err_buf_len, "failed to resolve symbol '%s': %s",
                     eval_name, derr ? derr : "null symbol");
        }
        dlclose(dl);
        return NULL;
    }

    cr_init_fn init_fn = NULL;
    if (init_sym && init_sym[0]) {
        init_fn = (cr_init_fn)dlsym(dl, init_sym);
    }
    cr_free_fn free_fn = NULL;
    if (free_sym && free_sym[0]) {
        free_fn = (cr_free_fn)dlsym(dl, free_sym);
    }

    void* ctx = NULL;
    if (init_fn) {
        ctx = init_fn(config_str ? config_str : "");
    }

    cr_so_handle* h = (cr_so_handle*)calloc(1, sizeof(cr_so_handle));
    if (!h) {
        if (free_fn && ctx) free_fn(ctx);
        dlclose(dl);
        set_err(err_buf, err_buf_len, "out of memory allocating cr_so_handle");
        return NULL;
    }
    h->dl = dl;
    h->eval_fn = (cr_eval_fn)raw_eval;
    h->free_fn = free_fn;
    h->ctx = ctx;
    return h;
}

double cr_so_eval(const cr_so_handle* h, const double* theta, size_t dim) {
    if (!h || !h->eval_fn) return -INFINITY;
    return h->eval_fn(theta, dim, h->ctx);
}

void cr_so_close(cr_so_handle* h) {
    if (!h) return;
    if (h->free_fn && h->ctx) {
        h->free_fn(h->ctx);
    }
    if (h->dl) {
        dlclose(h->dl);
    }
    free(h);
}

/* ---- 2. Persistent binary-framed Cobaya / CAMB worker ---- */

struct cr_worker_handle {
    pid_t pid;
    int fd_to_child;
    int fd_from_child;
    int alive;
};

static int write_exact(int fd, const void* ptr, size_t n) {
    const unsigned char* p = (const unsigned char*)ptr;
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = write(fd, p + sent, n - sent);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        sent += (size_t)w;
    }
    return 0;
}

static int read_exact(int fd, void* ptr, size_t n) {
    unsigned char* p = (unsigned char*)ptr;
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, p + got, n - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

cr_worker_handle* cr_worker_spawn(
    const char* python_bin,
    const char* worker_script,
    const char* cobaya_yaml,
    const char* param_names_csv,
    int use_logpost,
    int omp_threads,
    char* err_buf,
    size_t err_buf_len
) {
    int to_child[2] = {-1, -1};
    int from_child[2] = {-1, -1};
    if (pipe(to_child) != 0 || pipe(from_child) != 0) {
        set_err(err_buf, err_buf_len, "pipe() failed while spawning Cobaya worker");
        if (to_child[0] >= 0) { close(to_child[0]); close(to_child[1]); }
        if (from_child[0] >= 0) { close(from_child[0]); close(from_child[1]); }
        return NULL;
    }

    pid_t pid = fork();
    if (pid < 0) {
        set_err(err_buf, err_buf_len, "fork() failed while spawning Cobaya worker");
        close(to_child[0]); close(to_child[1]);
        close(from_child[0]); close(from_child[1]);
        return NULL;
    }

    if (pid == 0) {
        /* Child process: wire stdin/stdout to binary pipes and exec Python worker. */
        dup2(to_child[0], STDIN_FILENO);
        dup2(from_child[1], STDOUT_FILENO);
        close(to_child[0]); close(to_child[1]);
        close(from_child[0]); close(from_child[1]);

        if (omp_threads > 0) {
            char tbuf[16];
            snprintf(tbuf, sizeof(tbuf), "%d", omp_threads);
            setenv("OMP_NUM_THREADS", tbuf, 1);
            setenv("OPENBLAS_NUM_THREADS", tbuf, 1);
            setenv("MKL_NUM_THREADS", tbuf, 1);
        }

        const char* mode = use_logpost ? "logpost" : "loglike";
        char* const argv[] = {
            (char*)python_bin,
            "-u",
            (char*)worker_script,
            "--cobaya-yaml", (char*)cobaya_yaml,
            "--params", (char*)param_names_csv,
            "--mode", (char*)mode,
            NULL
        };
        execvp(python_bin, argv);
        perror("execvp(cobaya_worker) failed");
        _exit(127);
    }

    /* Parent process. */
    close(to_child[0]);
    close(from_child[1]);

    unsigned char magic = 0;
    if (read_exact(from_child[0], &magic, 1) != 0 || magic != 'C') {
        if (magic == 'E') {
            uint32_t msg_len = 0;
            if (read_exact(from_child[0], &msg_len, 4) == 0 && msg_len > 0 && msg_len < 4096) {
                char* tmp = (char*)malloc(msg_len + 1);
                if (tmp) {
                    if (read_exact(from_child[0], tmp, msg_len) == 0) {
                        tmp[msg_len] = '\0';
                        set_err(err_buf, err_buf_len, tmp);
                    }
                    free(tmp);
                }
            }
        } else {
            set_err(err_buf, err_buf_len,
                    "Cobaya worker failed handshake (check python_bin, cobaya_yaml, and stderr)");
        }
        close(to_child[1]);
        close(from_child[0]);
        int st = 0;
        waitpid(pid, &st, 0);
        return NULL;
    }

    cr_worker_handle* h = (cr_worker_handle*)calloc(1, sizeof(cr_worker_handle));
    if (!h) {
        unsigned char q = 'Q';
        (void)write_exact(to_child[1], &q, 1);
        close(to_child[1]);
        close(from_child[0]);
        int st = 0;
        waitpid(pid, &st, 0);
        set_err(err_buf, err_buf_len, "out of memory allocating cr_worker_handle");
        return NULL;
    }
    h->pid = pid;
    h->fd_to_child = to_child[1];
    h->fd_from_child = from_child[0];
    h->alive = 1;
    return h;
}

double cr_worker_eval(cr_worker_handle* h, const double* theta, size_t dim) {
    if (!h || !h->alive || !theta) return -INFINITY;
    unsigned char op = 'E';
    if (write_exact(h->fd_to_child, &op, 1) != 0 ||
        write_exact(h->fd_to_child, theta, dim * sizeof(double)) != 0) {
        h->alive = 0;
        return -INFINITY;
    }
    double result = -INFINITY;
    if (read_exact(h->fd_from_child, &result, sizeof(double)) != 0) {
        h->alive = 0;
        return -INFINITY;
    }
    return result;
}

void cr_worker_close(cr_worker_handle* h) {
    if (!h) return;
    if (h->alive) {
        unsigned char op = 'Q';
        (void)write_exact(h->fd_to_child, &op, 1);
        h->alive = 0;
    }
    if (h->fd_to_child >= 0) close(h->fd_to_child);
    if (h->fd_from_child >= 0) close(h->fd_from_child);
    if (h->pid > 0) {
        int st = 0;
        waitpid(h->pid, &st, 0);
    }
    free(h);
}
