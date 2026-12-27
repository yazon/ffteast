/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* small_model.c -- the complex transforms of N = 32 and 64 values in scalar C: the model of src/ffts_small.c, written from
 * the formulas and not from its vectors. In the place of src/ffts_small.c in the model library of the gate. Decimation in
 * frequency, N = R * 8 with R = 4 or 8, for the forward transform:
 *     y[n][k]    = sum over j < R of exp(-2*pi*i*j*k/R) * x[n + 8*j], n < 8, k < R
 *     X[k + R*m] = sum over n < 8 of exp(-2*pi*i*n*m/8) * (w^(n*k) * y[n][k]), w = exp(-2*pi*i/N), m < 8
 * The product with w^0 = 1 - 0*i is done for k > 0 (n = 0) and not done for k = 0: a finite value stays the same in both,
 * but the sign of a zero can change, and an infinity becomes a NaN.
 * The inverse transform is the forward one of the values with their real and imaginary parts exchanged, with the parts of
 * its results exchanged. The factors come from the function of the library that gives cos and sin as floats, not from
 * the table of src/ffts_small.c. They are the floats next to the exact values in every rounding mode, as constants are:
 * under RMode = RM that function would give others, so it is called with rounding to nearest.
 *
 * Rounding. A product with a factor: in each part the one with Re y is rounded and the other one is fused to it.
 *     R = 4:  X0 and X2 = (x0 + x2) + and - (x1 + x3), X1 and X3 = (x0 - x2) - and + i*(x1 - x3)
 *     8 points, s[n] = x[n] + x[n + 4], d[n] = x[n] - x[n + 4], h = sqrt(1/2):
 *         X0, X2, X4, X6 = the transform of 4 points of s, as above
 *         X1 and X5 = (d0 - i*d2) + and - h * ((d1 - d3) - i*(d1 + d3))
 *         X3 and X7 = (d0 + i*d2) - and + h * ((d1 - d3) + i*(d1 + d3))
 * where each sum and difference is rounded, and the product with h is fused to the sum outside.
 *
 * Four columns at a time, as src/ffts_small.c does them in 2-D transforms, are no method of their own: every column has the
 * results of the 1-D transform above. So the model has nothing for them and says so, and the 2-D transforms of the model
 * library take every column alone, on the paths of the other shapes. The library under test must equal that. */
#include "ffts.h"
#include "ffts_small.h"
#include "ffts_trig.h"

#include <fenv.h>
#include <math.h>
#include <stdlib.h>

#ifndef REF_FUSED
#error "the model of src/ffts_small.c is fused in every build that has it"
#endif

typedef struct { float re, im; } cpx;

/* a + b * c. Neither inlined nor cloned, so that the model has one fused instruction */
static __attribute__((noinline, noclone)) float mla(float a, float b, float c) { return fmaf(b, c, a); }

static cpx add(cpx a, cpx b) { cpx z; z.re = a.re + b.re; z.im = a.im + b.im; return z; }
static cpx sub(cpx a, cpx b) { cpx z; z.re = a.re - b.re; z.im = a.im - b.im; return z; }
/* a + s*i*b, s = 1 or -1 */
static cpx addi(cpx a, cpx b, int s)
{
    cpx z;
    z.re = s > 0 ? a.re - b.im : a.re + b.im;
    z.im = s > 0 ? a.im + b.re : a.im - b.re;
    return z;
}
/* a + s*sqrt(1/2)*b */
static cpx addh(cpx a, cpx b, int s)
{
    const float h = 0.707106781186547524f;
    cpx z;
    z.re = mla(a.re, s > 0 ? b.re : -b.re, h);
    z.im = mla(a.im, s > 0 ? b.im : -b.im, h);
    return z;
}
static cpx times(cpx y, const float *w)
{
    cpx z;
    z.re = mla(y.re * w[0], -y.im, w[1]);
    z.im = mla(y.re * w[1], y.im, w[0]);
    return z;
}

/* the output k of the transform of 4 points */
static cpx sum4(const cpx *x, int k)
{
    if (k % 2 == 0) return k ? sub(add(x[0], x[2]), add(x[1], x[3])) : add(add(x[0], x[2]), add(x[1], x[3]));
    return addi(sub(x[0], x[2]), sub(x[1], x[3]), k == 1 ? -1 : 1);
}
/* and of 8 */
static cpx sum8(const cpx *x, int k)
{
    cpx s[4], d[4];
    int n, i;
    for (n = 0; n < 4; n++) {
        s[n] = add(x[n], x[n + 4]);
        d[n] = sub(x[n], x[n + 4]);
    }
    if (k % 2 == 0) return sum4(s, k / 2);
    i = k % 4 == 1 ? -1 : 1;
    return addh(addi(d[0], d[2], i), addi(sub(d[1], d[3]), add(d[1], d[3]), i), k == 1 || k == 7 ? 1 : -1);
}

/* w^j for each N, forward */
static float factor[2][64][2];

static void execute(int N, int inv, const float *in, float *out)
{
    const int R = N / 8;
    cpx x[8], y[8][8], z[8];
    int n, j, k, m;

    for (n = 0; n < 8; n++) {
        for (j = 0; j < R; j++) {
            x[j].re = in[2 * (n + 8 * j) + inv];
            x[j].im = in[2 * (n + 8 * j) + !inv];
        }
        for (k = 0; k < R; k++) {
            y[n][k] = R == 4 ? sum4(x, k) : sum8(x, k);
            if (k) y[n][k] = times(y[n][k], factor[R == 8][n * k]);
        }
    }
    for (k = 0; k < R; k++) {
        for (n = 0; n < 8; n++) z[n] = y[n][k];
        for (m = 0; m < 8; m++) {
            const cpx t = sum8(z, m);
            out[2 * (k + R * m) + inv] = t.re;
            out[2 * (k + R * m) + !inv] = t.im;
        }
    }
}

static void forward(ffts_plan_t *p, const void *in, void *out) { execute((int) p->N, 0, in, out); }
static void inverse(ffts_plan_t *p, const void *in, void *out) { execute((int) p->N, 1, in, out); }

int ffts_small_init(ffts_plan_t *p, int sign)
{
    const int mode = fegetround();
    size_t j;
    if (p->N != 32 && p->N != 64) return 0;
    fesetround(FE_TONEAREST);
    for (j = 0; j < p->N; j++) {
        float *w = factor[p->N == 64][j];
        ffts_cexp_32f(j, p->N, w);
        w[1] = -w[1];
    }
    fesetround(mode);
    p->transform = sign < 0 ? forward : inverse;
    return 1;
}

int ffts_small_has_columns(const ffts_plan_t *p) { (void) p; return 0; }

/* never called */
void ffts_small_columns(const ffts_plan_t *p, const void *in, void *out, size_t w)
{
    (void) p; (void) in; (void) out; (void) w;
    abort();
}
