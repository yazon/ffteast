/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* bti_ind.c -- the indirect-call check of the AArch64 static kernels under BTI enforcement (stage S7).
 *
 * Calls each of the ten neon_static_* kernels of the library twice on the same input: by name (a direct BL) and
 * through a volatile function pointer (BLR). Built with -mbranch-protection=standard and linked statically against a
 * library built the same way, the program is marked BTI, so its code pages are guarded under qemu-aarch64 -cpu max,
 * and a BLR to an entry without a "bti c" landing pad stops it with SIGILL. Both calls must give identical output.
 * e and o run on a real plan of the library (ffts_init_1d: N = 256 takes the e kernels, N = 128 the o kernels; the plans
 * for N = 32 and 64 are those of src/ffts_small.c, without the tables of these kernels), x4 on
 * 16 complex values with 8 twiddle floats, x8 and x8_t on 64 complex values with 48 twiddle floats (24 per 32
 * values), as src/ffts_static.c calls them.
 * Prints one line per kernel and "bti_ind: <n> of 10 kernels ..." last; exit 0 if all ten matched, 1 otherwise.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ffts.h"
#include "ffts_internal.h"
#include "neon.h"

typedef void (*leaf_fn)(ffts_plan_t *, const void *, void *);
typedef void (*x4_fn)(float *, const float *);
typedef void (*x8_fn)(float *, size_t, const float *);

/* buf <floats> <seed>: a 64-byte aligned buffer with deterministic values in [-0.5, 0.5) */
static float *buf(size_t nfloats, unsigned seed)
{
    float *b = NULL;
    if (posix_memalign((void **) &b, 64, nfloats * sizeof(float))) return NULL;
    for (size_t i = 0; i < nfloats; i++)
        b[i] = (float) (((i + seed) * 2654435761u) % 1000) / 1000.0f - 0.5f;
    return b;
}

static int report(const char *name, int same)
{
    printf("%s: direct (BL) and indirect (BLR) calls %s\n", name, same ? "identical" : "DIFFER");
    return same;
}

/* e and o: one plan of the library, input in, outputs a (direct) and b (indirect) */
#define LEAF(fn, N, sign) do {                                                              \
        leaf_fn volatile ind = fn;                                                          \
        ffts_plan_t *p = ffts_init_1d(N, sign);                                             \
        float *in = buf(2 * (N), 1), *a = buf(2 * (N), 2), *b = buf(2 * (N), 2);            \
        int same = 0;                                                                       \
        if (p && in && a && b) {                                                            \
            fn(p, in, a);                                                                   \
            ind(p, in, b);                                                                  \
            same = !memcmp(a, b, 2 * (N) * sizeof(float));                                  \
        }                                                                                   \
        if (p) ffts_free(p);                                                                \
        free(in); free(a); free(b);                                                         \
        n += report(#fn, same);                                                             \
    } while (0)

/* x4: in place on a and b (the same input), twiddles ws */
#define X4(fn) do {                                                                         \
        x4_fn volatile ind = fn;                                                            \
        float *a = buf(32, 3), *b = buf(32, 3), *ws = buf(8, 4);                            \
        int same = 0;                                                                       \
        if (a && b && ws) {                                                                 \
            fn(a, ws);                                                                      \
            ind(b, ws);                                                                     \
            same = !memcmp(a, b, 32 * sizeof(float));                                       \
        }                                                                                   \
        free(a); free(b); free(ws);                                                         \
        n += report(#fn, same);                                                             \
    } while (0)

/* x8 and x8_t: in place on a and b (the same input), 64 complex values, twiddles ws */
#define X8(fn) do {                                                                         \
        x8_fn volatile ind = fn;                                                            \
        float *a = buf(128, 5), *b = buf(128, 5), *ws = buf(48, 6);                         \
        int same = 0;                                                                       \
        if (a && b && ws) {                                                                 \
            fn(a, 64, ws);                                                                  \
            ind(b, 64, ws);                                                                 \
            same = !memcmp(a, b, 128 * sizeof(float));                                      \
        }                                                                                   \
        free(a); free(b); free(ws);                                                         \
        n += report(#fn, same);                                                             \
    } while (0)

int main(void)
{
    int n = 0;
    setvbuf(stdout, NULL, _IOLBF, 0);
    LEAF(neon_static_e_f, 256, -1);
    LEAF(neon_static_e_i, 256, 1);
    LEAF(neon_static_o_f, 128, -1);
    LEAF(neon_static_o_i, 128, 1);
    X4(neon_static_x4_f);
    X4(neon_static_x4_i);
    X8(neon_static_x8_f);
    X8(neon_static_x8_i);
    X8(neon_static_x8_t_f);
    X8(neon_static_x8_t_i);
    printf("bti_ind: %d of 10 kernels gave identical output through BL and BLR\n", n);
    return n == 10 ? 0 : 1;
}
