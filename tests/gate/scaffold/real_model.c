/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* real_model.c -- the real transforms of N = 2*M values, N even and no power of two, in scalar C: the model of the loops
 * of src/ffts_real.c that compute each output on its own (every build but the AArch64 NEON one, whose model is
 * patches/model.patch). It is written from the formulas and not from those loops.
 *
 * With z the complex transform of M values, s = sin(2*pi*k/N), c = cos(2*pi*k/N) and k = 0 ... M - 1:
 *     A[k] = h * (1 - s - i*c), B[k] = h * (1 + s + i*c)
 *     forward, h = 1/2:  x = z(input), x[M] = x[0]
 *         output[k] = A[k] * x[k] + B[k] * conj(x[M - k]), output[M] = re x[0] - im x[0]
 *     inverse, h = 1:    y[k] = conj(A[k]) * x[k] + conj(B[k] * x[M - k]), output = z(y)
 * The imaginary part of output M is +0.
 *
 * Rounding: s and c are floats, then the parts of A and B. Each part of an output is the sum of four rounded products:
 * p1 and p2 with x[k], p3 and p4 with x[M - k], those with a real part of A or B first (p1 and p3 in the real parts, p1
 * and p4 in the imaginary ones). REAL_SUMS is the order of the sums:
 *     0  ((p1 + p2) + p3) + p4   the portable C; the imaginary part of output 0 is then set to +0
 *     1  (p1 + p2) + (p3 + p4)   SSE3
 *     2  (p1 + p3) + (p2 + p4)   the inline assembly of ARM32
 * No operation is fused.
 *
 * Linked with ld --wrap=ffts_init_1d_real to a library of b22d839, which computes powers of two only: its
 * ffts_init_1d_real, also for the rows of a 2-D transform, then gives the plans of this model for the other even sizes. */
#include "ffts.h"
#include "ffts_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef REAL_SUMS
#define REAL_SUMS 0
#endif

ffts_plan_t *__real_ffts_init_1d_real(size_t N, int sign);

struct model {
    ffts_plan_t p;                  /* first: the library sees only this part */
    ffts_plan_t *half;              /* the complex transform of M values */
    float *A, *B, *x;
};

/* p1 + p2 + p3 + p4; the SSE3 loop subtracts the second pair in the inverse transform, which is another zero sign */
static float sum(float p1, float p2, float p3, float p4, int inv)
{
#if REAL_SUMS == 1
    return inv ? (p1 + p2) - (-p4 - p3) : (p1 + p2) + (p3 + p4);
#elif REAL_SUMS == 2
    (void) inv;
    return (p1 + p3) + (p2 + p4);
#else
    (void) inv;
    return ((p1 + p2) + p3) + p4;
#endif
}

/* y[k] from x[k] and r = x[M - k] */
static void output(float *y, const float *x, const float *r, const float *a, const float *b, int inv)
{
    const float ai = inv ? -a[1] : a[1], bi = inv ? -b[1] : b[1];

    y[0] = sum(x[0] * a[0], -(x[1] * ai), r[0] * b[0], r[1] * bi, inv);
    y[1] = sum(x[1] * a[0], x[0] * ai, r[0] * bi, -(r[1] * b[0]), inv);
}

static void forward(ffts_plan_t *p, const void *in, void *out)
{
    struct model *m = (struct model *) p;
    const size_t M = p->N / 2;
    float *x = m->x, *y = out;
    size_t k;

    ffts_execute(m->half, in, x);
    x[2 * M] = x[0];
    x[2 * M + 1] = x[1];
    for (k = 0; k < M; k++) output(y + 2 * k, x + 2 * k, x + 2 * (M - k), m->A + 2 * k, m->B + 2 * k, 0);
#if REAL_SUMS == 0
    y[1] = 0.0f;
#endif
    y[2 * M] = x[0] - x[1];
    y[2 * M + 1] = 0.0f;
}

static void inverse(ffts_plan_t *p, const void *in, void *out)
{
    struct model *m = (struct model *) p;
    const size_t M = p->N / 2;
    const float *x = in;
    size_t k;

    for (k = 0; k < M; k++) output(m->x + 2 * k, x + 2 * k, x + 2 * (M - k), m->A + 2 * k, m->B + 2 * k, 1);
    ffts_execute(m->half, m->x, out);
}

static void destroy(ffts_plan_t *p)
{
    struct model *m = (struct model *) p;
    ffts_free(m->half);
    ffts_aligned_free(m->x);
    free(m->A);
    free(m->B);
    free(m);
}

/* No clean-up: a model without memory ends the program */
static void *need(void *q)
{
    if (!q) abort();
    return q;
}

ffts_plan_t *__wrap_ffts_init_1d_real(size_t N, int sign)
{
    const double pi = 3.14159265358979323846, h = sign < 0 ? 0.5 : 1.0;
    const size_t M = N / 2;
    struct model *m;
    size_t k;

    if (N < 4 || N % 2 || !(N & (N - 1))) return __real_ffts_init_1d_real(N, sign);
    m = need(calloc(1, sizeof *m));
    m->p.N = N;
    m->p.rank = 1;
    m->p.transform = sign < 0 ? forward : inverse;
    m->p.destroy = destroy;
    m->half = need(ffts_init_1d(M, sign));
    m->x = need(ffts_aligned_malloc((2 * M + 2 + 7) / 8 * 8 * sizeof(float)));
    m->A = need(malloc(2 * M * sizeof(float)));
    m->B = need(malloc(2 * M * sizeof(float)));
    for (k = 0; k < M; k++) {
        /* the angle in the first quarter; from N/4 on, included, the value of M - k with the other sign of the cosine: at
         * N/4 that is the sign of a zero */
        const int low = 2 * k < M;
        const size_t j = low ? k : M - k;
        const float s = (float) sin(2 * pi * (double) j / (double) N);
        const float c = (float) sin(2 * pi * (double) (N - 4 * j) / (double) (4 * N));
        const float hc = (float) (h * c);

        m->A[2 * k] = (float) (h * (1.0 - s));
        m->B[2 * k] = (float) (h * (1.0 + s));
        m->A[2 * k + 1] = low ? -hc : hc;
        m->B[2 * k + 1] = low ? hc : -hc;
    }
    return &m->p;
}
