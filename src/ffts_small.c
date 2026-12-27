/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */

#include "ffts_small.h"

#include "ffts_internal.h"
#include "macros.h"

/* Complex transforms of 32 and 64 values for the AArch64 NEON build, decimation in frequency, N = R * 8 with R = 4 or 8:
 *
 * 1. The R values n, n + 8, n + 16, ... go through a transform of R points, whose output k is multiplied by w^(n*k),
 *    w = exp(-2*pi*i/N), for n = 0 ... 7. A vector holds the values of 4 neighbouring n.
 * 2. For each k the 8 products go through a transform of 8 points, whose output m is the output k + R*m of the whole one.
 *    A vector holds the values of 4 neighbouring k, so the vectors of step 1 are transposed between the steps.
 *
 * The inverse transform is the forward one with the real and the imaginary parts exchanged, in the input and in the
 * output. The loads and stores do this, so both directions have the same table.
 *
 * All of the input is read before the first write to the output. Neither has to be aligned.
 *
 * The columns of a matrix, for the 2-D transforms, go through the same two steps four at a time, in place or from one matrix
 * to another. A vector holds one value of each of the four columns, so nothing is transposed, and step 1 goes over the n one
 * by one, step 2 over the k. Every value of a column meets the same operations in the same order as in the transform of
 * that column alone, the products with w^0 among them, so the results are the same bits. */

/* With 0 these sizes go the way of the larger powers of two, through the kernels of src/neon64_static_*.S. */
#ifndef FFTS_SMALL_KERNELS
#define FFTS_SMALL_KERNELS 1
#endif

#if FFTS_SMALL_KERNELS && defined(HAVE_NEON) && defined(__aarch64__)

/* GCC keeps the short loops over the vectors, and with them the vectors in memory, unless it is told not to. Clang unrolls
 * them by itself. The loop over the two halves of step 1 for 64 points stays a loop, and so do those over the n and over
 * the k for four columns (FFTS_SMALL_LOOP): unrolling them would only make the code larger. For GCC "unroll 1" says so, but
 * not for a loop of two rounds, which it then unrolls. */
#if defined(__clang__)
#define FFTS_SMALL_UNROLL
#define FFTS_SMALL_KEEP _Pragma("clang loop unroll(disable)")
#define FFTS_SMALL_LOOP FFTS_SMALL_KEEP
#elif GCC_VERSION_AT_LEAST(8,0)
#define FFTS_SMALL_UNROLL _Pragma("GCC unroll 8")
#define FFTS_SMALL_KEEP
#define FFTS_SMALL_LOOP _Pragma("GCC unroll 1")
#else
#define FFTS_SMALL_UNROLL
#define FFTS_SMALL_KEEP
#define FFTS_SMALL_LOOP
#endif

/* four complex values */
typedef struct {
    V4SF re, im;
} ffts_small_cpx;

/* The factors w^(n*k): for n = 0 ... 3 and then for n = 4 ... 7, for each k = 1 ... R - 1, the 4 real and the 4 imaginary
 * parts. The kernels take the table from the plan (ee_ws): the compiler, if it knew the values, would load each vector
 * from an address of its own. */
static const FFTS_ALIGN(16) float ffts_small_ws32[2 * 3 * 8] = {
    1.0f, 0.980785280403230449f, 0.923879532511286756f, 0.831469612302545237f,
    -0.0f, -0.195090322016128268f, -0.382683432365089772f, -0.555570233019602225f,
    1.0f, 0.923879532511286756f, 0.707106781186547524f, 0.382683432365089772f,
    -0.0f, -0.382683432365089772f, -0.707106781186547524f, -0.923879532511286756f,
    1.0f, 0.831469612302545237f, 0.382683432365089772f, -0.195090322016128268f,
    -0.0f, -0.555570233019602225f, -0.923879532511286756f, -0.980785280403230449f,

    0.707106781186547524f, 0.555570233019602225f, 0.382683432365089772f, 0.195090322016128268f,
    -0.707106781186547524f, -0.831469612302545237f, -0.923879532511286756f, -0.980785280403230449f,
    0.0f, -0.382683432365089772f, -0.707106781186547524f, -0.923879532511286756f,
    -1.0f, -0.923879532511286756f, -0.707106781186547524f, -0.382683432365089772f,
    -0.707106781186547524f, -0.980785280403230449f, -0.923879532511286756f, -0.555570233019602225f,
    -0.707106781186547524f, -0.195090322016128268f, 0.382683432365089772f, 0.831469612302545237f
};
static const FFTS_ALIGN(16) float ffts_small_ws64[2 * 7 * 8] = {
    1.0f, 0.995184726672196886f, 0.980785280403230449f, 0.956940335732208865f,
    -0.0f, -0.098017140329560602f, -0.195090322016128268f, -0.290284677254462368f,
    1.0f, 0.980785280403230449f, 0.923879532511286756f, 0.831469612302545237f,
    -0.0f, -0.195090322016128268f, -0.382683432365089772f, -0.555570233019602225f,
    1.0f, 0.956940335732208865f, 0.831469612302545237f, 0.634393284163645498f,
    -0.0f, -0.290284677254462368f, -0.555570233019602225f, -0.773010453362736961f,
    1.0f, 0.923879532511286756f, 0.707106781186547524f, 0.382683432365089772f,
    -0.0f, -0.382683432365089772f, -0.707106781186547524f, -0.923879532511286756f,
    1.0f, 0.881921264348355030f, 0.555570233019602225f, 0.098017140329560602f,
    -0.0f, -0.471396736825997649f, -0.831469612302545237f, -0.995184726672196886f,
    1.0f, 0.831469612302545237f, 0.382683432365089772f, -0.195090322016128268f,
    -0.0f, -0.555570233019602225f, -0.923879532511286756f, -0.980785280403230449f,
    1.0f, 0.773010453362736961f, 0.195090322016128268f, -0.471396736825997649f,
    -0.0f, -0.634393284163645498f, -0.980785280403230449f, -0.881921264348355030f,

    0.923879532511286756f, 0.881921264348355030f, 0.831469612302545237f, 0.773010453362736961f,
    -0.382683432365089772f, -0.471396736825997649f, -0.555570233019602225f, -0.634393284163645498f,
    0.707106781186547524f, 0.555570233019602225f, 0.382683432365089772f, 0.195090322016128268f,
    -0.707106781186547524f, -0.831469612302545237f, -0.923879532511286756f, -0.980785280403230449f,
    0.382683432365089772f, 0.098017140329560602f, -0.195090322016128268f, -0.471396736825997649f,
    -0.923879532511286756f, -0.995184726672196886f, -0.980785280403230449f, -0.881921264348355030f,
    0.0f, -0.382683432365089772f, -0.707106781186547524f, -0.923879532511286756f,
    -1.0f, -0.923879532511286756f, -0.707106781186547524f, -0.382683432365089772f,
    -0.382683432365089772f, -0.773010453362736961f, -0.980785280403230449f, -0.956940335732208865f,
    -0.923879532511286756f, -0.634393284163645498f, -0.195090322016128268f, 0.290284677254462368f,
    -0.707106781186547524f, -0.980785280403230449f, -0.923879532511286756f, -0.555570233019602225f,
    -0.707106781186547524f, -0.195090322016128268f, 0.382683432365089772f, 0.831469612302545237f,
    -0.923879532511286756f, -0.956940335732208865f, -0.555570233019602225f, 0.098017140329560602f,
    -0.382683432365089772f, 0.290284677254462368f, 0.831469612302545237f, 0.995184726672196886f
};

/* four interleaved values, for the inverse transform with the parts exchanged */
static FFTS_ALWAYS_INLINE ffts_small_cpx
ffts_small_load(const float *p, int inv)
{
    V4SF2 t = V4SF2_LD(p);
    ffts_small_cpx z;

    z.re = t.val[inv];
    z.im = t.val[!inv];
    return z;
}

static FFTS_ALWAYS_INLINE void
ffts_small_store(float *p, ffts_small_cpx z, int inv)
{
    V4SF2 t;

    t.val[inv] = z.re;
    t.val[!inv] = z.im;
    V4SF2_ST(p, t);
}

static FFTS_ALWAYS_INLINE ffts_small_cpx
ffts_small_add(ffts_small_cpx a, ffts_small_cpx b)
{
    ffts_small_cpx z;

    z.re = V4SF_ADD(a.re, b.re);
    z.im = V4SF_ADD(a.im, b.im);
    return z;
}

static FFTS_ALWAYS_INLINE ffts_small_cpx
ffts_small_sub(ffts_small_cpx a, ffts_small_cpx b)
{
    ffts_small_cpx z;

    z.re = V4SF_SUB(a.re, b.re);
    z.im = V4SF_SUB(a.im, b.im);
    return z;
}

/* a + i*b */
static FFTS_ALWAYS_INLINE ffts_small_cpx
ffts_small_addi(ffts_small_cpx a, ffts_small_cpx b)
{
    ffts_small_cpx z;

    z.re = V4SF_SUB(a.re, b.im);
    z.im = V4SF_ADD(a.im, b.re);
    return z;
}

/* a - i*b */
static FFTS_ALWAYS_INLINE ffts_small_cpx
ffts_small_subi(ffts_small_cpx a, ffts_small_cpx b)
{
    ffts_small_cpx z;

    z.re = V4SF_ADD(a.re, b.im);
    z.im = V4SF_SUB(a.im, b.re);
    return z;
}

/* a + c*b for a real c. The fused operations are named, so that no result depends on the compiler */
static FFTS_ALWAYS_INLINE ffts_small_cpx
ffts_small_mla(ffts_small_cpx a, ffts_small_cpx b, V4SF c)
{
    ffts_small_cpx z;

    z.re = vfmaq_f32(a.re, b.re, c);
    z.im = vfmaq_f32(a.im, b.im, c);
    return z;
}

/* a - c*b */
static FFTS_ALWAYS_INLINE ffts_small_cpx
ffts_small_mls(ffts_small_cpx a, ffts_small_cpx b, V4SF c)
{
    ffts_small_cpx z;

    z.re = vfmsq_f32(a.re, b.re, c);
    z.im = vfmsq_f32(a.im, b.im, c);
    return z;
}

/* a times re + i*im */
static FFTS_ALWAYS_INLINE ffts_small_cpx
ffts_small_times(ffts_small_cpx a, V4SF re, V4SF im)
{
    ffts_small_cpx z;

    z.re = vfmsq_f32(V4SF_MUL(a.re, re), a.im, im);
    z.im = vfmaq_f32(V4SF_MUL(a.re, im), a.im, re);
    return z;
}

/* a times the factors at w */
static FFTS_ALWAYS_INLINE ffts_small_cpx
ffts_small_mul(ffts_small_cpx a, const float *w)
{
    V4SF re = V4SF_LD(w);
    V4SF im = V4SF_LD(w + 4);

    return ffts_small_times(a, re, im);
}

/* a times the one factor whose real part is at w */
static FFTS_ALWAYS_INLINE ffts_small_cpx
ffts_small_mul1(ffts_small_cpx a, const float *w)
{
    return ffts_small_times(a, vld1q_dup_f32(w), vld1q_dup_f32(w + 4));
}

/* the forward transform of 4 points */
static FFTS_ALWAYS_INLINE void
ffts_small_butterfly4(ffts_small_cpx *x)
{
    ffts_small_cpx a = ffts_small_add(x[0], x[2]);
    ffts_small_cpx b = ffts_small_sub(x[0], x[2]);
    ffts_small_cpx c = ffts_small_add(x[1], x[3]);
    ffts_small_cpx d = ffts_small_sub(x[1], x[3]);

    x[0] = ffts_small_add(a, c);
    x[1] = ffts_small_subi(b, d);
    x[2] = ffts_small_sub(a, c);
    x[3] = ffts_small_addi(b, d);
}

/* the forward transform of 8 points; the products with sqrt(1/2) are fused to the last sums */
static FFTS_ALWAYS_INLINE void
ffts_small_butterfly8(ffts_small_cpx *x)
{
    const V4SF h = vdupq_n_f32(0.707106781186547524f);

    /* sums and differences of the inputs n and n + 4 */
    ffts_small_cpx a0 = ffts_small_add(x[0], x[4]);
    ffts_small_cpx a4 = ffts_small_sub(x[0], x[4]);
    ffts_small_cpx a1 = ffts_small_add(x[1], x[5]);
    ffts_small_cpx a5 = ffts_small_sub(x[1], x[5]);
    ffts_small_cpx a2 = ffts_small_add(x[2], x[6]);
    ffts_small_cpx a6 = ffts_small_sub(x[2], x[6]);
    ffts_small_cpx a3 = ffts_small_add(x[3], x[7]);
    ffts_small_cpx a7 = ffts_small_sub(x[3], x[7]);

    /* for the even outputs, the transform of 4 points of the sums */
    ffts_small_cpx e0 = ffts_small_add(a0, a2);
    ffts_small_cpx e1 = ffts_small_sub(a0, a2);
    ffts_small_cpx e2 = ffts_small_add(a1, a3);
    ffts_small_cpx e3 = ffts_small_sub(a1, a3);

    /* for the odd ones */
    ffts_small_cpx b0 = ffts_small_subi(a4, a6);
    ffts_small_cpx b2 = ffts_small_addi(a4, a6);
    ffts_small_cpx p = ffts_small_sub(a5, a7);
    ffts_small_cpx q = ffts_small_add(a5, a7);
    ffts_small_cpx t = ffts_small_subi(p, q);
    ffts_small_cpx u = ffts_small_addi(p, q);

    x[0] = ffts_small_add(e0, e2);
    x[1] = ffts_small_mla(b0, t, h);
    x[2] = ffts_small_subi(e1, e3);
    x[3] = ffts_small_mls(b2, u, h);
    x[4] = ffts_small_sub(e0, e2);
    x[5] = ffts_small_mls(b0, t, h);
    x[6] = ffts_small_addi(e1, e3);
    x[7] = ffts_small_mla(b2, u, h);
}

static FFTS_ALWAYS_INLINE void
ffts_small_transpose4(V4SF *a, V4SF *b, V4SF *c, V4SF *d)
{
    float64x2_t s = vreinterpretq_f64_f32(vtrn1q_f32(*a, *b));
    float64x2_t t = vreinterpretq_f64_f32(vtrn2q_f32(*a, *b));
    float64x2_t u = vreinterpretq_f64_f32(vtrn1q_f32(*c, *d));
    float64x2_t v = vreinterpretq_f64_f32(vtrn2q_f32(*c, *d));

    *a = vreinterpretq_f32_f64(vtrn1q_f64(s, u));
    *b = vreinterpretq_f32_f64(vtrn1q_f64(t, v));
    *c = vreinterpretq_f32_f64(vtrn2q_f64(s, u));
    *d = vreinterpretq_f32_f64(vtrn2q_f64(t, v));
}

/* lane i of the vector j to lane j of the vector i */
static FFTS_ALWAYS_INLINE void
ffts_small_transpose(ffts_small_cpx *x)
{
    ffts_small_transpose4(&x[0].re, &x[1].re, &x[2].re, &x[3].re);
    ffts_small_transpose4(&x[0].im, &x[1].im, &x[2].im, &x[3].im);
}

/* R = 4, in registers */
static FFTS_ALWAYS_INLINE void
ffts_small_32(const float *in, float *out, const float *ws, int inv)
{
    ffts_small_cpx x[8];
    int g, k;

    FFTS_SMALL_UNROLL
    for (g = 0; g < 2; g++) {
        ffts_small_cpx *y = x + 4 * g;

        FFTS_SMALL_UNROLL
        for (k = 0; k < 4; k++)
            y[k] = ffts_small_load(in + 16 * k + 8 * g, inv);

        ffts_small_butterfly4(y);

        FFTS_SMALL_UNROLL
        for (k = 1; k < 4; k++)
            y[k] = ffts_small_mul(y[k], ws + 24 * g + 8 * (k - 1));

        ffts_small_transpose(y);
    }

    ffts_small_butterfly8(x);

    FFTS_SMALL_UNROLL
    for (k = 0; k < 8; k++)
        ffts_small_store(out + 8 * k, x[k], inv);
}

/* R = 8, through a buffer: first the 8 vectors of the outputs k = 0 ... 3, then those of k = 4 ... 7 */
static FFTS_ALWAYS_INLINE void
ffts_small_64(const float *in, float *out, const float *ws, int inv)
{
    FFTS_ALIGN(16) float buf[2 * 64];
    ffts_small_cpx x[8];
    int g, k;

    FFTS_SMALL_KEEP
    for (g = 0; g < 2; g++) {
        FFTS_SMALL_UNROLL
        for (k = 0; k < 8; k++)
            x[k] = ffts_small_load(in + 16 * k + 8 * g, inv);

        ffts_small_butterfly8(x);

        FFTS_SMALL_UNROLL
        for (k = 1; k < 8; k++)
            x[k] = ffts_small_mul(x[k], ws + 56 * g + 8 * (k - 1));

        ffts_small_transpose(x);
        ffts_small_transpose(x + 4);

        FFTS_SMALL_UNROLL
        for (k = 0; k < 4; k++) {
            float *b = buf + 32 * g + 8 * k;

            V4SF_ST(b, x[k].re);
            V4SF_ST(b + 4, x[k].im);
            V4SF_ST(b + 64, x[k + 4].re);
            V4SF_ST(b + 68, x[k + 4].im);
        }
    }

    for (g = 0; g < 2; g++) {
        FFTS_SMALL_UNROLL
        for (k = 0; k < 8; k++) {
            x[k].re = V4SF_LD(buf + 64 * g + 8 * k);
            x[k].im = V4SF_LD(buf + 64 * g + 8 * k + 4);
        }

        ffts_small_butterfly8(x);

        FFTS_SMALL_UNROLL
        for (k = 0; k < 8; k++)
            ffts_small_store(out + 16 * k + 8 * g, x[k], inv);
    }
}

/* Four columns of N = R * 8 values, whose rows are stride complex values apart. buf has room for them: first the 8 vectors of
 * the output k = 0 for every n, then those of k = 1, ... */
static FFTS_ALWAYS_INLINE void
ffts_small_four(int R, const float *in, float *out, size_t stride, const float *ws, float *buf, int inv)
{
    ffts_small_cpx x[8];
    int n, k;

    FFTS_SMALL_LOOP
    for (n = 0; n < 8; n++) {
        const float *w = ws + 8 * (R - 1) * (n / 4) + n % 4;

        FFTS_SMALL_UNROLL
        for (k = 0; k < R; k++)
            x[k] = ffts_small_load(in + 2 * stride * (8 * k + n), inv);

        if (R == 4)
            ffts_small_butterfly4(x);
        else
            ffts_small_butterfly8(x);

        FFTS_SMALL_UNROLL
        for (k = 1; k < R; k++)
            x[k] = ffts_small_mul1(x[k], w + 8 * (k - 1));

        FFTS_SMALL_UNROLL
        for (k = 0; k < R; k++) {
            V4SF_ST(buf + 64 * k + 8 * n, x[k].re);
            V4SF_ST(buf + 64 * k + 8 * n + 4, x[k].im);
        }
    }

    FFTS_SMALL_LOOP
    for (k = 0; k < R; k++) {
        FFTS_SMALL_UNROLL
        for (n = 0; n < 8; n++) {
            x[n].re = V4SF_LD(buf + 64 * k + 8 * n);
            x[n].im = V4SF_LD(buf + 64 * k + 8 * n + 4);
        }

        ffts_small_butterfly8(x);

        FFTS_SMALL_UNROLL
        for (n = 0; n < 8; n++)
            ffts_small_store(out + 2 * stride * (R * n + k), x[n], inv);
    }
}

typedef void (*ffts_small_four_t)(const float *in, float *out, size_t stride, const float *ws);

static void
ffts_small_four_forward32(const float *in, float *out, size_t stride, const float *ws)
{
    FFTS_ALIGN(16) float buf[4 * 2 * 32];

    ffts_small_four(4, in, out, stride, ws, buf, 0);
}

static void
ffts_small_four_backward32(const float *in, float *out, size_t stride, const float *ws)
{
    FFTS_ALIGN(16) float buf[4 * 2 * 32];

    ffts_small_four(4, in, out, stride, ws, buf, 1);
}

static void
ffts_small_four_forward64(const float *in, float *out, size_t stride, const float *ws)
{
    FFTS_ALIGN(16) float buf[4 * 2 * 64];

    ffts_small_four(8, in, out, stride, ws, buf, 0);
}

static void
ffts_small_four_backward64(const float *in, float *out, size_t stride, const float *ws)
{
    FFTS_ALIGN(16) float buf[4 * 2 * 64];

    ffts_small_four(8, in, out, stride, ws, buf, 1);
}

static void
ffts_small_forward32_32f(ffts_plan_t *p, const void *in, void *out)
{
    ffts_small_32((const float*) in, (float*) out, (const float*) p->ee_ws, 0);
}

static void
ffts_small_backward32_32f(ffts_plan_t *p, const void *in, void *out)
{
    ffts_small_32((const float*) in, (float*) out, (const float*) p->ee_ws, 1);
}

static void
ffts_small_forward64_32f(ffts_plan_t *p, const void *in, void *out)
{
    ffts_small_64((const float*) in, (float*) out, (const float*) p->ee_ws, 0);
}

static void
ffts_small_backward64_32f(ffts_plan_t *p, const void *in, void *out)
{
    ffts_small_64((const float*) in, (float*) out, (const float*) p->ee_ws, 1);
}

int
ffts_small_init(ffts_plan_t *p, int sign)
{
    if (p->N == 32) {
        p->ee_ws = (void*) ffts_small_ws32;
        p->transform = (sign < 0) ? ffts_small_forward32_32f : ffts_small_backward32_32f;
        return 1;
    }

    if (p->N == 64) {
        p->ee_ws = (void*) ffts_small_ws64;
        p->transform = (sign < 0) ? ffts_small_forward64_32f : ffts_small_backward64_32f;
        return 1;
    }

    return 0;
}

/* the transform p of one column for four at a time, NULL if there is none */
static ffts_small_four_t
ffts_small_four_of(const ffts_plan_t *p)
{
    if (p->transform == ffts_small_forward32_32f)
        return ffts_small_four_forward32;
    if (p->transform == ffts_small_backward32_32f)
        return ffts_small_four_backward32;
    if (p->transform == ffts_small_forward64_32f)
        return ffts_small_four_forward64;
    if (p->transform == ffts_small_backward64_32f)
        return ffts_small_four_backward64;

    return NULL;
}

int
ffts_small_has_columns(const ffts_plan_t *p)
{
    return ffts_small_four_of(p) != NULL;
}

void
ffts_small_columns(const ffts_plan_t *p, const void *in, void *out, size_t w)
{
    const ffts_small_four_t four = ffts_small_four_of(p);
    const float *din = (const float*) in;
    float *dout = (float*) out;
    const float *ws = (const float*) p->ee_ws;
    const size_t rest = w % 4;
    size_t i, j;

    for (i = 0; i + 4 <= w; i += 4)
        four(din + 2 * i, dout + 2 * i, w, ws);

    /* the last one, two or three beside columns of zeros, which stay in the buffer */
    if (rest) {
        FFTS_ALIGN(16) float buf[4 * 2 * 64] = { 0 };

        for (i = 0; i < rest; i++)
            for (j = 0; j < p->N; j++)
                vst1_f32(buf + 8 * j + 2 * i, vld1_f32(din + 2 * (w * j + w - rest + i)));

        four(buf, buf, 4, ws);

        for (i = 0; i < rest; i++)
            for (j = 0; j < p->N; j++)
                vst1_f32(dout + 2 * (w * j + w - rest + i), vld1_f32(buf + 8 * j + 2 * i));
    }
}

#else

int
ffts_small_init(ffts_plan_t *p, int sign)
{
    (void) p;
    (void) sign;
    return 0;
}

int
ffts_small_has_columns(const ffts_plan_t *p)
{
    (void) p;
    return 0;
}

void
ffts_small_columns(const ffts_plan_t *p, const void *in, void *out, size_t w)
{
    (void) p;
    (void) in;
    (void) out;
    (void) w;
}

#endif
