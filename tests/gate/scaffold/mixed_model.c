/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* mixed_model.c -- the complex transforms of N = P * M values, P = 2^a and M = 3^b * 5^c > 1, in scalar C: the
 * model of src/ffts_mixed.c, written from the formulas and not from its loops. Decimation in time, by recursion: with R
 * the last factor of M (the factors 5 come first, then the factors 3) and L = N / R,
 *     Y[r] = the transform of x[r], x[r + R], x[r + 2*R], ... (L values), r = 0 ... R - 1
 *     X[i + q*L] = sum over r of w^(q*L*r) * (w^(i*r) * Y[r][i]), w = exp(-+2*pi*i/N), i < L, q < R
 * and at the end of the recursion the transforms of P values by the power-of-two code of the library; one value is its
 * own transform.
 *
 * The factor of i = 0 is 1. Where L is 1, 2 or 3, which only an N with P < 4 has, z = Y[r][0] then, without a product; for
 * every larger L the product with 1 + 0*i or 1 - 0*i is done too. A finite value stays the same in both, but the sign of a
 * zero can change, and an infinity becomes a NaN.
 *
 * Rounding, with z = w^(i*r) * Y[r][i]: in each part of the product the one with Re Y is rounded and the other one is
 * added to it.
 *     R = 3, s = -+sin(2*pi/3):  p = z1 + z2, d = z1 - z2, m = z0 - p * 1/2
 *         X0 = z0 + p, X1 and X2 = m + and - i*s*d
 *     R = 5, c1, c2 the cosines and s1, s2 = -+ the sines of 2*pi/5 and 4*pi/5:
 *         p1 = z1 + z4, d1 = z1 - z4, p2 = z2 + z3, d2 = z2 - z3
 *         m1 = (z0 + p1 * c1) + p2 * c2, m2 = (z0 + p1 * c2) + p2 * c1, n1 = d1 * s1 + d2 * s2, n2 = d1 * s2 - d2 * s1
 *         X0 = z0 + (p1 + p2), X1 and X4 = m1 + and - i*n1, X2 and X3 = m2 + and - i*n2
 * With -DREF_FUSED every a + b * c and a - b * c above is one fused operation, as in the AArch64 NEON build; without it
 * the product is rounded, as in every other build.
 *
 * Two uses:
 *   in the place of src/ffts_mixed.c, with -DREF_FUSED: the C model of the library under test, with the length of the
 *   transforms inside Bluestein's algorithm too (ffts_mixed_chirp_size);
 *   with -DMIXED_WRAP, linked with ld --wrap=ffts_init_1d to a library of b22d839, which takes Bluestein's algorithm for
 *   these sizes: its ffts_init_1d, also for the dimensions of a 2-D transform, then gives the plans of this model. */
#include "ffts.h"
#include "ffts_internal.h"
#include "ffts_trig.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef MIXED_WRAP
ffts_plan_t *__real_ffts_init_1d(size_t N, int sign);
#define POW2_PLAN __real_ffts_init_1d
#else
#include "ffts_mixed.h"
#define POW2_PLAN ffts_init_1d
#endif

#define MAX_FACTORS 20

struct model {
    ffts_plan_t p;                  /* first: the library sees only this part */
    ffts_plan_t *pow2;
    size_t P;
    int inv, factors, factor[MAX_FACTORS];
    float *w[MAX_FACTORS];          /* per factor: w^(i*r), i < L, r = 1 ... R - 1 */
    float *copy, *in, *out;         /* the input; one sequence of P values and its transform */
};

typedef struct { float re, im; } cpx;

/* a + b * c and a - b * c. Neither inlined nor cloned, so that the model has one fused instruction */
#ifdef REF_FUSED
static __attribute__((noinline, noclone)) float mla(float a, float b, float c) { return fmaf(b, c, a); }
#else
static float mla(float a, float b, float c) { return a + b * c; }
#endif
static float mls(float a, float b, float c) { return mla(a, -b, c); }

/* the value at y, as it is and times w */
static cpx get(const float *y)
{
    cpx z;
    z.re = y[0];
    z.im = y[1];
    return z;
}

static cpx mul(const float *y, const float *w)
{
    cpx z;
    z.re = mls(y[0] * w[0], y[1], w[1]);
    z.im = mla(y[0] * w[1], y[1], w[0]);
    return z;
}

static void put(float *x, float re, float im)
{
    x[0] = re;
    x[1] = im;
}

/* the sums of 3 and of 5 values z, results at x, d floats apart */
static void sum3(const cpx *z, float *x, size_t d, int inv)
{
    const float s = inv ? 0.866025403784438647f : -0.866025403784438647f;
    const float pr = z[1].re + z[2].re, pi = z[1].im + z[2].im, dr = z[1].re - z[2].re, di = z[1].im - z[2].im;
    const float mr = mls(z[0].re, pr, 0.5f), mi = mls(z[0].im, pi, 0.5f);

    put(x, z[0].re + pr, z[0].im + pi);
    put(x + d, mls(mr, di, s), mla(mi, dr, s));
    put(x + 2 * d, mla(mr, di, s), mls(mi, dr, s));
}

static void sum5(const cpx *z, float *x, size_t d, int inv)
{
    const float c1 = 0.309016994374947424f, c2 = -0.809016994374947424f;
    const float s1 = inv ? 0.951056516295153572f : -0.951056516295153572f;
    const float s2 = inv ? 0.587785252292473129f : -0.587785252292473129f;
    const float p1r = z[1].re + z[4].re, p1i = z[1].im + z[4].im, d1r = z[1].re - z[4].re, d1i = z[1].im - z[4].im;
    const float p2r = z[2].re + z[3].re, p2i = z[2].im + z[3].im, d2r = z[2].re - z[3].re, d2i = z[2].im - z[3].im;
    const float m1r = mla(mla(z[0].re, p1r, c1), p2r, c2), m1i = mla(mla(z[0].im, p1i, c1), p2i, c2);
    const float m2r = mla(mla(z[0].re, p1r, c2), p2r, c1), m2i = mla(mla(z[0].im, p1i, c2), p2i, c1);
    const float n1r = mla(d1r * s1, d2r, s2), n1i = mla(d1i * s1, d2i, s2);
    const float n2r = mls(d1r * s2, d2r, s1), n2i = mls(d1i * s2, d2i, s1);

    put(x, z[0].re + (p1r + p2r), z[0].im + (p1i + p2i));
    put(x + d, m1r - n1i, m1i + n1r);
    put(x + 2 * d, m2r - n2i, m2i + n2r);
    put(x + 3 * d, m2r + n2i, m2i - n2r);
    put(x + 4 * d, m1r + n1i, m1i - n1r);
}

/* y = the transform of the n values x[0], x[step], x[2*step], ..., with the first k factors */
static void transform(struct model *m, const float *x, size_t step, size_t n, int k, float *y)
{
    size_t i, L;
    int r, R;

    if (k == 0) {
        if (n == 1) {
            memcpy(y, x, 2 * sizeof(float));
            return;
        }
        for (i = 0; i < n; i++) memcpy(m->in + 2 * i, x + 2 * i * step, 2 * sizeof(float));
        ffts_execute(m->pow2, m->in, m->out);
        memcpy(y, m->out, 2 * n * sizeof(float));
        return;
    }
    R = m->factor[k - 1];
    L = n / R;
    for (r = 0; r < R; r++) transform(m, x + 2 * r * step, step * R, L, k - 1, y + 2 * r * L);
    for (i = 0; i < L; i++) {
        cpx z[5];
        z[0] = get(y + 2 * i);
        for (r = 1; r < R; r++) {
            const float *v = y + 2 * (r * L + i);
            z[r] = i == 0 && L < 4 ? get(v) : mul(v, m->w[k - 1] + 2 * (i * (R - 1) + r - 1));
        }
        if (R == 3) sum3(z, y + 2 * i, 2 * L, m->inv); else sum5(z, y + 2 * i, 2 * L, m->inv);
    }
}

static void execute(ffts_plan_t *p, const void *in, void *out)
{
    struct model *m = (struct model *) p;
    memcpy(m->copy, in, 2 * p->N * sizeof(float));
    transform(m, m->copy, 1, p->N, m->factors, out);
}

static void destroy(ffts_plan_t *p)
{
    struct model *m = (struct model *) p;
    int k;
    for (k = 0; k < m->factors; k++) free(m->w[k]);
    if (m->pow2) ffts_free(m->pow2);
    ffts_aligned_free(m->copy);
    ffts_aligned_free(m->in);
    ffts_aligned_free(m->out);
    free(m);
}

/* No clean-up: a model without memory ends the program */
static void *need(void *q)
{
    if (!q) abort();
    return q;
}

static int supports(size_t N)
{
    int odd = 0;
    if (N < 3) return 0;
    while (N % 2 == 0) N /= 2;
    for (; N % 3 == 0; odd = 1) N /= 3;
    for (; N % 5 == 0; odd = 1) N /= 5;
    return odd && N == 1;
}

static ffts_plan_t *init(size_t N, int sign)
{
    struct model *m = need(calloc(1, sizeof *m));
    size_t i, L, M = N;
    int r, k;

    m->p.N = N;
    m->p.rank = 1;
    m->p.transform = execute;
    m->p.destroy = destroy;
    m->inv = sign > 0;
    for (m->P = 1; M % 2 == 0; M /= 2) m->P *= 2;
    for (; M % 5 == 0; M /= 5) m->factor[m->factors++] = 5;
    for (; M % 3 == 0; M /= 3) m->factor[m->factors++] = 3;
    if (m->P > 1) m->pow2 = need(POW2_PLAN(m->P, sign));
    m->copy = need(ffts_aligned_malloc(2 * N * sizeof(float)));
    m->in = need(ffts_aligned_malloc(2 * m->P * sizeof(float)));
    m->out = need(ffts_aligned_malloc(2 * m->P * sizeof(float)));
    for (k = 0, L = m->P; k < m->factors; L *= m->factor[k], k++) {
        const int R = m->factor[k];
        float *w = m->w[k] = need(malloc(2 * L * (R - 1) * sizeof(float)));
        for (i = 0; i < L; i++) for (r = 1; r < R; r++, w += 2) {
            ffts_cexp_32f(i * r, L * R, w);
            if (!m->inv) w[1] = -w[1];
        }
    }
    return &m->p;
}

#ifdef MIXED_WRAP
ffts_plan_t *__wrap_ffts_init_1d(size_t N, int sign)
{
    return supports(N) ? init(N, sign) : __real_ffts_init_1d(N, sign);
}
#else
int ffts_mixed_supports(size_t N) { return supports(N); }
ffts_plan_t *ffts_mixed_init(size_t N, int sign) { return init(N, sign); }

/* The transforms inside Bluestein's algorithm for N values, by the rule itself: the smallest number from 2N - 2 upwards that
 * is 2^k, or 9 * 2^k from 288 on, 5 * 2^k from 80 on or 3 * 2^k from 1536 on */
size_t ffts_mixed_chirp_size(size_t N)
{
    size_t n = 2 * N - 2, q;
    for (;; n++) {
        for (q = n; q % 2 == 0; q /= 2) { }
        if (q == 1 || (q == 9 && n >= 288) || (q == 5 && n >= 80) || (q == 3 && n >= 1536)) return n;
    }
}
#endif
