/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */

/*

This file is part of FFTS -- The Fastest Fourier Transform in the South

Copyright (c) 2012, Anthony M. Blake <amb@anthonix.com>
Copyright (c) 2012, The University of Waikato
Copyright (c) 2015, Jukka Ojanen <jukka.ojanen@kolumbus.fi>

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
* Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.
* Neither the name of the organization nor the
names of its contributors may be used to endorse or promote products
derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL ANTHONY M. BLAKE BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

*/

#include "ffts_real.h"
#include "ffts_internal.h"
#include "ffts_trig.h"

#include <string.h>

#ifdef HAVE_NEON
#include <arm_neon.h>
#elif HAVE_SSE
#include <xmmintrin.h>

/* check if have SSE3 intrinsics */
#ifdef HAVE_PMMINTRIN_H
#include <pmmintrin.h>
#elif HAVE_INTRIN_H
#include <intrin.h>
#else
/* avoid using negative zero as some configurations have problems with those */
static const FFTS_ALIGN(16) unsigned int sign_mask_even[4] = {
    0x80000000, 0, 0x80000000, 0
};
static const FFTS_ALIGN(16) unsigned int sign_mask_odd[4] = {
    0, 0x80000000, 0, 0x80000000
};
#endif
#endif

#if defined(HAVE_NEON) && defined(__aarch64__)
/* The real transforms of the AArch64 NEON build. The loops of the other builds, below, compute each output on its own,
 * from two table values. Here the outputs k and N/2 - k are computed together, from the same two inputs and one table
 * value, with fused multiply-adds. The sums are in another order, so the results differ in the last bits. */
#define FFTS_REAL_PAIRS

/* The pair loop: the post-processing of the forward transform and the pre-processing of the inverse one.
 *
 * M = N/2 and x is a sequence of M + 1 complex values. In the forward transform it is the complex transform of the
 * input, with element M a copy of element 0. In the inverse transform it is the input. For the pair (k, M - k), with
 * b = x[k], c = x[M - k] and w = exp(-2*pi*i/N):
 *   s = b + conj(c):  sr = br + cr, si = bi - ci         d = b - conj(c):  dr = br - cr, di = bi + ci
 *   forward: t = -(i/2) * w^k         out[k] = s/2 + t*d      out[M - k] = conj(s/2 - t*d)
 *   inverse: t = i * conj(w^k)        out[k] = s + t*d        out[M - k] = conj(s - t*d)
 * The inverse has no factor 1/2: its results are twice those of the forward formula turned around. It does not assume
 * that the imaginary parts of elements 0 and M are zero.
 *
 * In real numbers, with h = 1/2 (forward) or 1 (inverse):
 *   p = dr*tr - di*ti         q = di*tr + dr*ti
 *   out[k] = (h*sr + p, q + h*si)      out[M - k] = (h*sr - p, q - h*si)
 *
 * Fused: the second product of p (fmls) and of q (fmla), and, in the forward transform, h*si to q (fmla, fmls). Each of
 * them is a product and a sum with one rounding. The first products of p and q, and h*sr, are rounded (fmul).
 *
 * The loop is asm, not intrinsics: its text fixes what is fused and the operand order, so the results are the same with
 * every compiler. Under FPCR.DN = 0 an operation on several NaNs returns one of them by operand position.
 *
 * Lanes: one group is the pairs k ... k + 3; ld2 splits re and im. The mirrored elements M - k - 3 ... M - k are loaded
 * by one ld2 and reversed by rev64 (the lanes in each 64-bit half) and ext #8 (the halves). Their outputs are reversed
 * the same way before the store. The loop of two groups reads the table with ldp: it is stored split for that loop
 * (ffts_generate_table_real_pairs).
 *
 * Aliasing: the outputs k go to lo and the outputs M - k to hi. Each of lo and hi may be x or not overlap it at all. An
 * iteration writes only elements that it has read, and it reads all of them before its first store.
 *
 * Registers, first group (second group):
 *   v0, v1 (v20, v21)     b, then dr and di             v16, v17 (v28, v29)   out[k], v17 is q before
 *   v2, v3 (v22, v23)     c, then si in v2, p in v3     v18, v19 (v30, v31)   out[M - k]
 *   v4, v5 (v24, v25)     t                             v7                    1/2 in all lanes, forward only
 *   v6 (v26)              sr, then h*sr
 * Only caller-saved registers, v0-v7 and v16-v31, all of them clobbered. */

/* the instructions that depend on the direction */
#define FFTS_REAL_INIT_FWD "fmov  v7.4s, #0.5\n\t"
#define FFTS_REAL_INIT_INV ""
/* sr = h*sr */
#define FFTS_REAL_SR_FWD(T, SR) "fmul  " SR "." T ", " SR "." T ", v7." T "\n\t"
#define FFTS_REAL_SR_INV(T, SR) ""
/* the imaginary parts, in three steps: OK holds q and becomes q + h*si, OM becomes q - h*si */
#define FFTS_REAL_IM1_FWD(T, OK, OM, SI) "mov   " OM ".16b, " OK ".16b\n\t"
#define FFTS_REAL_IM2_FWD(T, OK, OM, SI) "fmla  " OK "." T ", " SI "." T ", v7." T "\n\t"
#define FFTS_REAL_IM3_FWD(T, OK, OM, SI) "fmls  " OM "." T ", " SI "." T ", v7." T "\n\t"
#define FFTS_REAL_IM1_INV(T, OK, OM, SI) "fsub  " OM "." T ", " OK "." T ", " SI "." T "\n\t"
#define FFTS_REAL_IM2_INV(T, OK, OM, SI) "fadd  " OK "." T ", " OK "." T ", " SI "." T "\n\t"
#define FFTS_REAL_IM3_INV(T, OK, OM, SI) ""

/* the second half of a reversal: ext #8 swaps the halves of four lanes; for two lanes rev64 was all */
#define FFTS_REAL_EXT_4s(V) "ext   " V ".16b, " V ".16b, " V ".16b, #8\n\t"
#define FFTS_REAL_EXT_2s(V) ""

/* One group. TT is the arrangement, 4s or 2s (N = 8), STEP the bytes of one ld2 or st2, DIR the direction, FWD or INV.
 * The ascending pointers step in the post-index form of ld2 and st2, the descending ones by a sub after the access. */
#define FFTS_REAL_ONE(TT, STEP, DIR) FFTS_REAL_ONE_(#TT, STEP, FFTS_REAL_EXT_##TT, DIR)
#define FFTS_REAL_ONE_(T, STEP, EXT, DIR) \
    "ld2   {v2." T ", v3." T "}, [%[xc]]\n\t"               /* c, lanes in ascending order */ \
    "sub   %[xc], %[xc], #" STEP "\n\t" \
    "ld2   {v0." T ", v1." T "}, [%[xb]], #" STEP "\n\t"    /* b */ \
    "ld2   {v4." T ", v5." T "}, [%[pt]], #" STEP "\n\t"    /* t */ \
    "rev64 v2." T ", v2." T "\n\t" \
    "rev64 v3." T ", v3." T "\n\t" \
    EXT("v2")                                               /* cr */ \
    EXT("v3")                                               /* ci */ \
    "fadd  v6." T ", v0." T ", v2." T "\n\t"                /* sr = br + cr */ \
    "fsub  v0." T ", v0." T ", v2." T "\n\t"                /* dr = br - cr */ \
    "fsub  v2." T ", v1." T ", v3." T "\n\t"                /* si = bi - ci */ \
    "fadd  v1." T ", v1." T ", v3." T "\n\t"                /* di = bi + ci */ \
    FFTS_REAL_SR_##DIR(T, "v6")                             /* h*sr */ \
    "fmul  v3." T ", v0." T ", v4." T "\n\t"                /* p = dr*tr */ \
    "fmul  v17." T ", v1." T ", v4." T "\n\t"               /* q = di*tr */ \
    "fmls  v3." T ", v1." T ", v5." T "\n\t"                /* p - di*ti */ \
    "fmla  v17." T ", v0." T ", v5." T "\n\t"               /* q + dr*ti */ \
    "fadd  v16." T ", v6." T ", v3." T "\n\t"               /* re out[k] = h*sr + p */ \
    "fsub  v18." T ", v6." T ", v3." T "\n\t"               /* re out[M - k] = h*sr - p */ \
    FFTS_REAL_IM1_##DIR(T, "v17", "v19", "v2")              /* im out[k] and im out[M - k] = q +- h*si */ \
    FFTS_REAL_IM2_##DIR(T, "v17", "v19", "v2") \
    "rev64 v18." T ", v18." T "\n\t" \
    FFTS_REAL_IM3_##DIR(T, "v17", "v19", "v2") \
    "st2   {v16." T ", v17." T "}, [%[po]], #" STEP "\n\t"  /* every load of the group is done */ \
    "rev64 v19." T ", v19." T "\n\t" \
    EXT("v18") \
    EXT("v19") \
    "sub   %[n], %[n], #1\n\t" \
    "st2   {v18." T ", v19." T "}, [%[pm]]\n\t" \
    "sub   %[pm], %[pm], #" STEP "\n\t"

/* Two groups of four lanes, k ... k + 3 (left) and k + 4 ... k + 7 (right), interleaved: the steps of a group depend on
 * each other, those of the two groups do not. The table is split, so ldp loads tr and ti. */
#define FFTS_REAL_TWO(DIR) \
    "ld2   {v2.4s, v3.4s}, [%[xc]]\n\t"          "sub   %[xc], %[xc], #32\n\t"                 /* c, left */ \
    "ld2   {v0.4s, v1.4s}, [%[xb]], #32\n\t"                                                   /* b, left */ \
    "ld2   {v22.4s, v23.4s}, [%[xc]]\n\t"        "sub   %[xc], %[xc], #32\n\t"                 /* c, right */ \
    "ld2   {v20.4s, v21.4s}, [%[xb]], #32\n\t"                                                 /* b, right */ \
    "ldp   q24, q25, [%[pt], #32]\n\t"           "ldp   q4, q5, [%[pt]], #64\n\t"              /* t, right and left */ \
    "rev64 v2.4s, v2.4s\n\t"                     "rev64 v22.4s, v22.4s\n\t"                    /* cr */ \
    "rev64 v3.4s, v3.4s\n\t"                     "rev64 v23.4s, v23.4s\n\t"                    /* ci */ \
    "ext   v2.16b, v2.16b, v2.16b, #8\n\t"       "ext   v22.16b, v22.16b, v22.16b, #8\n\t" \
    "ext   v3.16b, v3.16b, v3.16b, #8\n\t"       "ext   v23.16b, v23.16b, v23.16b, #8\n\t" \
    "sub   %[n], %[n], #1\n\t" \
    "fadd  v6.4s, v0.4s, v2.4s\n\t"              "fadd  v26.4s, v20.4s, v22.4s\n\t"            /* sr = br + cr */ \
    "fsub  v0.4s, v0.4s, v2.4s\n\t"              "fsub  v20.4s, v20.4s, v22.4s\n\t"            /* dr = br - cr */ \
    "fsub  v2.4s, v1.4s, v3.4s\n\t"              "fsub  v22.4s, v21.4s, v23.4s\n\t"            /* si = bi - ci */ \
    "fadd  v1.4s, v1.4s, v3.4s\n\t"              "fadd  v21.4s, v21.4s, v23.4s\n\t"            /* di = bi + ci */ \
    "fmul  v3.4s, v0.4s, v4.4s\n\t"              "fmul  v23.4s, v20.4s, v24.4s\n\t"            /* p = dr*tr */ \
    FFTS_REAL_SR_##DIR("4s", "v6")               FFTS_REAL_SR_##DIR("4s", "v26")               /* h*sr */ \
    "fmul  v17.4s, v1.4s, v4.4s\n\t"             "fmul  v29.4s, v21.4s, v24.4s\n\t"            /* q = di*tr */ \
    "fmls  v3.4s, v1.4s, v5.4s\n\t"              "fmls  v23.4s, v21.4s, v25.4s\n\t"            /* p - di*ti */ \
    "fmla  v17.4s, v0.4s, v5.4s\n\t"             "fmla  v29.4s, v20.4s, v25.4s\n\t"            /* q + dr*ti */ \
    "fadd  v16.4s, v6.4s, v3.4s\n\t"             "fadd  v28.4s, v26.4s, v23.4s\n\t"            /* re out[k] */ \
    "fsub  v18.4s, v6.4s, v3.4s\n\t"             "fsub  v30.4s, v26.4s, v23.4s\n\t"            /* re out[M - k] */ \
    /* im out[k] and im out[M - k] = q +- h*si */ \
    FFTS_REAL_IM1_##DIR("4s", "v17", "v19", "v2")   FFTS_REAL_IM1_##DIR("4s", "v29", "v31", "v22") \
    FFTS_REAL_IM2_##DIR("4s", "v17", "v19", "v2")   FFTS_REAL_IM2_##DIR("4s", "v29", "v31", "v22") \
    FFTS_REAL_IM3_##DIR("4s", "v17", "v19", "v2")   FFTS_REAL_IM3_##DIR("4s", "v29", "v31", "v22") \
    "rev64 v18.4s, v18.4s\n\t"                   "rev64 v30.4s, v30.4s\n\t" \
    "rev64 v19.4s, v19.4s\n\t"                   "rev64 v31.4s, v31.4s\n\t" \
    "ext   v18.16b, v18.16b, v18.16b, #8\n\t"    "ext   v30.16b, v30.16b, v30.16b, #8\n\t" \
    "ext   v19.16b, v19.16b, v19.16b, #8\n\t"    "ext   v31.16b, v31.16b, v31.16b, #8\n\t" \
    "st2   {v16.4s, v17.4s}, [%[po]], #32\n\t"                                                 /* loads are done */ \
    "st2   {v18.4s, v19.4s}, [%[pm]]\n\t"        "sub   %[pm], %[pm], #32\n\t" \
    "st2   {v28.4s, v29.4s}, [%[po]], #32\n\t" \
    "st2   {v30.4s, v31.4s}, [%[pm]]\n\t"        "sub   %[pm], %[pm], #32\n\t"

/* The whole loop, n > 0 iterations of BODY, is one asm statement, so v7 keeps its value from one iteration to the next.
 * BODY decrements n. */
#define FFTS_REAL_ASM(DIR, BODY) \
    __asm__ __volatile__ (FFTS_REAL_INIT_##DIR \
        ".p2align 4\n" \
        "1:\n\t" \
        BODY \
        "cbnz  %[n], 1b\n\t" \
        : [xb] "+r" (xb), [xc] "+r" (xc), [pt] "+r" (pt), [po] "+r" (po), [pm] "+r" (pm), [n] "+r" (n) \
        : \
        : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", \
          "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31")

/* lo[0 ... N/2 + 1] and hi[N/2 + 2 ... N + 1] from x[0 ... N + 1] and t[0 ... N/2 - 1]; nothing else is read or
 * written. lo and hi are the output, whole, in one buffer or in two. N is a power of two >= 4, as ffts_init_1d_real
 * requires. The pairs k = 0 ... N/4 - 1 are N/32 times two groups for N >= 32, one group for N = 16, one group of two
 * lanes for N = 8 and scalar C for N = 4, so there is no tail. */
static void
ffts_real_pairs_a64(float *lo, float *hi, const float *x, const float *t, size_t N, int inv)
{
    /* the element k = N/4, its own mirror: conj(x[k]), and twice that in the inverse transform */
    const float mr = x[N/2 + 0];
    const float mi = x[N/2 + 1];

    lo[N/2 + 0] = inv ?  2.0f * mr :  mr;
    lo[N/2 + 1] = inv ? -2.0f * mi : -mi;

    if (N == 4) {
        /* the pair k = 0, in the steps of the loop but with no fused operation. The compiler orders the operands here,
         * so it also chooses between two NaNs. */
        const float h  = inv ? 1.0f : 0.5f;
        const float sr = h * (x[0] + x[4]);
        const float si = h * (x[1] - x[5]);
        const float dr = x[0] - x[4];
        const float di = x[1] + x[5];
        const float p  = dr * t[0] - di * t[1];
        const float q  = di * t[0] + dr * t[1];

        lo[0] = sr + p;
        lo[1] = q + si;
        hi[4] = sr - p;
        hi[5] = q - si;
    } else {
        /* the first group: the elements 0 ... L - 1 and N/2 - L + 1 ... N/2, for L lanes */
        const size_t last = N - 2 * (N == 8 ? 1 : 3);
        const float *xb = x, *xc = x + last, *pt = t;
        float *po = lo, *pm = hi + last;
        size_t n = N == 8 ? 1 : N / 16;

        if (N == 8) {
            if (!inv) {
                FFTS_REAL_ASM(FWD, FFTS_REAL_ONE(2s, "16", FWD));
            } else {
                FFTS_REAL_ASM(INV, FFTS_REAL_ONE(2s, "16", INV));
            }
        } else if (n > 1) {
            /* the number of groups is a power of two: only N = 16 has an odd one */
            n /= 2;
            if (!inv) {
                FFTS_REAL_ASM(FWD, FFTS_REAL_TWO(FWD));
            } else {
                FFTS_REAL_ASM(INV, FFTS_REAL_TWO(INV));
            }
        } else {
            if (!inv) {
                FFTS_REAL_ASM(FWD, FFTS_REAL_ONE(4s, "32", FWD));
            } else {
                FFTS_REAL_ASM(INV, FFTS_REAL_ONE(4s, "32", INV));
            }
        }
    }
}

/* The table t of the pair loop, N/4 complex values. With a = 2*pi*k/N value k is
 *   forward (sign < 0): 0.5*(-sin(a), -cos(a))      inverse: (-sin(a), cos(a))
 * The cosine and sine table of N/4 entries has the same angles, as (cos(a), -sin(a)). They come from a recurrence in
 * double precision and are rounded once; the factor 0.5 is exact.
 *
 * For N >= 32 the table is split: of each four values first the four re, then the four im, so that the loop of two
 * groups loads them with ldp. For N <= 16 re and im take turns, for ld2 and the scalar code. */
static int
ffts_generate_table_real_pairs(float *t, size_t N, int sign)
{
    size_t k;

    if (ffts_generate_cosine_sine_pow2_32f((ffts_cpx_32f*) t, (int) (N / 4))) {
        return -1;
    }

    for (k = 0; k < N/4; k++) {
        const float c  = t[2*k + 0];
        const float ms = t[2*k + 1];

        t[2*k + 0] = sign < 0 ?  0.5f * ms : ms;
        t[2*k + 1] = sign < 0 ? -0.5f * c  : c;
    }

    for (k = 0; N >= 32 && k < N/2; k += 8) {
        float im[4];
        int j;

        for (j = 0; j < 4; j++) {
            im[j]    = t[k + 2*j + 1];
            t[k + j] = t[k + 2*j];
        }
        for (j = 0; j < 4; j++) {
            t[k + 4 + j] = im[j];
        }
    }

    return 0;
}
#endif

static void
ffts_free_1d_real(ffts_plan_t *p)
{
    if (p->B) {
        ffts_aligned_free(p->B);
    }

    if (p->A) {
        ffts_aligned_free(p->A);
    }

    if (p->buf) {
        ffts_aligned_free(p->buf);
    }

    if (p->plans[0]) {
        ffts_free(p->plans[0]);
    }

    free(p);
}

#ifdef FFTS_REAL_PAIRS
/* the longest forward transform that writes straight to the output */
#define FFTS_REAL_DIRECT_MAX 256

static void
ffts_execute_1d_real(ffts_plan_t *p, const void *input, void *output)
{
    const size_t N = p->N;
    float *out = (float*) output;
    float *z = p->buf;

    /* The complex transform goes to the buffer z. A short one goes straight to the output instead, and the pair loop
     * runs in place there; a longer one is slower that way when the output is not in the caches.
     *
     * The complex transform does not work in place for every size, so it may write to the output only if
     * input[0 ... N - 1] and output[0 ... N + 1] have no byte in common. */
    const uintptr_t in_begin  = (uintptr_t) input;
    const uintptr_t out_begin = (uintptr_t) output;

    if (N <= FFTS_REAL_DIRECT_MAX &&
        (in_begin + N * sizeof(float) <= out_begin || out_begin + (N + 2) * sizeof(float) <= in_begin)) {
        z = out;
    }

    p->plans[0]->transform(p->plans[0], input, z);

    z[N + 0] = z[0];
    z[N + 1] = z[1];

    /* The outputs up to the middle go to the output, those above it back to z, where their inputs were, and from there
     * to the output. So the output is written in one ascending stream. The pair loop makes the upper half in descending
     * order, and stores from both ends of an output that is not in the caches are slow. */
    ffts_real_pairs_a64(out, z, z, p->A, N, 0);
    if (z != out) {
        memcpy(out + N/2 + 2, z + N/2 + 2, N/2 * sizeof(float));
    }

    /* a zero for finite input already, but its sign depends on the input */
    out[N + 1] = 0.0f;
}

static void
ffts_execute_1d_real_inv(ffts_plan_t *p, const void *input, void *output)
{
    /* the input is only read; the complex transform is not in place, whatever the output overlaps */
    ffts_real_pairs_a64(p->buf, p->buf, (const float*) input, p->A, p->N, 1);

    p->plans[0]->transform(p->plans[0], p->buf, output);
}
#else
static void
ffts_execute_1d_real(ffts_plan_t *p, const void *input, void *output)
{
    float *const FFTS_RESTRICT out =
        (float *const FFTS_RESTRICT) output;
    float *const FFTS_RESTRICT buf =
        (float *const FFTS_RESTRICT) FFTS_ASSUME_ALIGNED_32(p->buf);
    const float *const FFTS_RESTRICT A =
        (const float *const FFTS_RESTRICT) FFTS_ASSUME_ALIGNED_32(p->A);
    const float *const FFTS_RESTRICT B =
        (const float *const FFTS_RESTRICT) FFTS_ASSUME_ALIGNED_32(p->B);
    const int N = (const int) p->N;
    int i;

#if defined(HAVE_NEON) && defined(__arm__)
    float *p_buf0 = buf;
    float *p_buf1 = buf + N - 2;
    float *p_out = out;
#endif

    /* we know this */
    FFTS_ASSUME(N/2 > 0);

    p->plans[0]->transform(p->plans[0], input, buf);

#ifndef HAVE_SSE
    buf[N + 0] = buf[0];
    buf[N + 1] = buf[1];
#endif

#if defined(HAVE_NEON) && defined(__arm__)
    for (i = 0; i < N; i += 4) {
        __asm__ __volatile__ (
            "vld1.32 {q8},  [%[pa]]!\n\t"
            "vld1.32 {q9},  [%[pb]]!\n\t"
            "vld1.32 {q10}, [%[buf0]]!\n\t"
            "vld1.32 {q11}, [%[buf1]]\n\t"
            "sub %[buf1], %[buf1], #16\n\t"

            "vdup.32 d26, d16[1]\n\t"
            "vdup.32 d27, d17[1]\n\t"
            "vdup.32 d24, d16[0]\n\t"
            "vdup.32 d25, d17[0]\n\t"

            "vdup.32 d30, d23[1]\n\t"
            "vdup.32 d31, d22[1]\n\t"
            "vdup.32 d28, d23[0]\n\t"
            "vdup.32 d29, d22[0]\n\t"

            "vmul.f32 q13, q13, q10\n\t"
            "vmul.f32 q15, q15, q9\n\t"
            "vmul.f32 q12, q12, q10\n\t"
            "vmul.f32 q14, q14, q9\n\t"
            "vrev64.f32 q13, q13\n\t"
            "vrev64.f32 q15, q15\n\t"

            "vtrn.32 d26, d27\n\t"
            "vtrn.32 d30, d31\n\t"
            "vneg.f32 d26, d26\n\t"
            "vneg.f32 d31, d31\n\t"
            "vtrn.32 d26, d27\n\t"
            "vtrn.32 d30, d31\n\t"

            "vadd.f32 q12, q12, q14\n\t"
            "vadd.f32 q13, q13, q15\n\t"
            "vadd.f32 q12, q12, q13\n\t"
            "vst1.32 {q12}, [%[pout]]!\n\t"
            : [buf0] "+r" (p_buf0), [buf1] "+r" (p_buf1), [pout] "+r" (p_out)
            : [pa] "r" (A), [pb] "r" (B) 
            : "memory", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15"
        );
    }
#elif HAVE_SSE3
    if (FFTS_UNLIKELY(N <= 8)) {
        __m128 t0 = _mm_load_ps(buf);
        __m128 t1 = _mm_load_ps(buf + N - 4);
        __m128 t2 = _mm_load_ps(A);
        __m128 t3 = _mm_load_ps(B);

        _mm_storeu_ps(out, _mm_add_ps(_mm_addsub_ps(
            _mm_mul_ps(t0, _mm_moveldup_ps(t2)),
            _mm_mul_ps(_mm_shuffle_ps(t0, t0, _MM_SHUFFLE(2,3,0,1)),
            _mm_movehdup_ps(t2))), _mm_addsub_ps(
            _mm_mul_ps(_mm_shuffle_ps(t0, t1, _MM_SHUFFLE(3,3,1,1)),
            _mm_shuffle_ps(t3, t3, _MM_SHUFFLE(2,3,0,1))),
            _mm_mul_ps(_mm_shuffle_ps(t0, t1, _MM_SHUFFLE(2,2,0,0)), t3))));

        if (N == 8) {
            t2 = _mm_load_ps(A + 4);
            t3 = _mm_load_ps(B + 4);

            _mm_storeu_ps(out + 4, _mm_add_ps(_mm_addsub_ps(
                _mm_mul_ps(t1, _mm_moveldup_ps(t2)),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_movehdup_ps(t2))), _mm_addsub_ps(
                _mm_mul_ps(_mm_shuffle_ps(t1, t0, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(t3, t3, _MM_SHUFFLE(2,3,0,1))),
                _mm_mul_ps(_mm_shuffle_ps(t1, t0, _MM_SHUFFLE(2,2,0,0)), t3))));
        }
    } else {
        __m128 t0 = _mm_load_ps(buf);

        for (i = 0; i < N; i += 16) {
            __m128 t1 = _mm_load_ps(buf + i);
            __m128 t2 = _mm_load_ps(buf + N - i - 4);
            __m128 t3 = _mm_load_ps(A + i);
            __m128 t4 = _mm_load_ps(B + i);

            _mm_storeu_ps(out + i, _mm_add_ps(_mm_addsub_ps(
                _mm_mul_ps(t1, _mm_moveldup_ps(t3)),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_movehdup_ps(t3))), _mm_addsub_ps(
                _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(t4, t4, _MM_SHUFFLE(2,3,0,1))),
                _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(2,2,0,0)), t4))));

            t0 = _mm_load_ps(buf + N - i - 8);
            t1 = _mm_load_ps(buf + i + 4);
            t3 = _mm_load_ps(A + i + 4);
            t4 = _mm_load_ps(B + i + 4);

            _mm_storeu_ps(out + i + 4, _mm_add_ps(_mm_addsub_ps(
                _mm_mul_ps(t1, _mm_moveldup_ps(t3)),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_movehdup_ps(t3))), _mm_addsub_ps(
                _mm_mul_ps(_mm_shuffle_ps(t2, t0, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(t4, t4, _MM_SHUFFLE(2,3,0,1))),
                _mm_mul_ps(_mm_shuffle_ps(t2, t0, _MM_SHUFFLE(2,2,0,0)), t4))));

            t1 = _mm_load_ps(buf + i + 8);
            t2 = _mm_load_ps(buf + N - i - 12);
            t3 = _mm_load_ps(A + i + 8);
            t4 = _mm_load_ps(B + i + 8);

            _mm_storeu_ps(out + i + 8, _mm_add_ps(_mm_addsub_ps(
                _mm_mul_ps(t1, _mm_moveldup_ps(t3)),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_movehdup_ps(t3))), _mm_addsub_ps(
                _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(t4, t4, _MM_SHUFFLE(2,3,0,1))),
                _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(2,2,0,0)), t4))));

            t0 = _mm_load_ps(buf + N - i - 16);
            t1 = _mm_load_ps(buf + i + 12);
            t3 = _mm_load_ps(A + i + 12);
            t4 = _mm_load_ps(B + i + 12);

            _mm_storeu_ps(out + i + 12, _mm_add_ps(_mm_addsub_ps(
                _mm_mul_ps(t1, _mm_moveldup_ps(t3)),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_movehdup_ps(t3))), _mm_addsub_ps(
                _mm_mul_ps(_mm_shuffle_ps(t2, t0, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(t4, t4, _MM_SHUFFLE(2,3,0,1))),
                _mm_mul_ps(_mm_shuffle_ps(t2, t0, _MM_SHUFFLE(2,2,0,0)), t4))));
        }
    }
#elif HAVE_SSE
    if (FFTS_UNLIKELY(N <= 8)) {
        __m128 c0 = _mm_load_ps((const float*) sign_mask_even);
        __m128 t0 = _mm_load_ps(buf);
        __m128 t1 = _mm_load_ps(buf + N - 4);
        __m128 t2 = _mm_load_ps(A);
        __m128 t3 = _mm_load_ps(B);

        _mm_storeu_ps(out, _mm_add_ps(_mm_add_ps(_mm_add_ps(
            _mm_mul_ps(t0, _mm_shuffle_ps(t2, t2, _MM_SHUFFLE(2,2,0,0))),
            _mm_mul_ps(_mm_shuffle_ps(t0, t0, _MM_SHUFFLE(2,3,0,1)),
            _mm_xor_ps(_mm_shuffle_ps(t2, t2, _MM_SHUFFLE(3,3,1,1)), c0))),
            _mm_mul_ps(_mm_shuffle_ps(t0, t1, _MM_SHUFFLE(2,2,0,0)), t3)),
            _mm_mul_ps(_mm_shuffle_ps(t0, t1, _MM_SHUFFLE(3,3,1,1)),
            _mm_shuffle_ps(_mm_xor_ps(t3, c0), _mm_xor_ps(t3, c0),
            _MM_SHUFFLE(2,3,0,1)))));

        if (N == 8) {
            t2 = _mm_load_ps(A + 4);
            t3 = _mm_load_ps(B + 4);

            _mm_storeu_ps(out + 4, _mm_add_ps(_mm_add_ps(_mm_add_ps(
                _mm_mul_ps(t1, _mm_shuffle_ps(t2, t2, _MM_SHUFFLE(2,2,0,0))),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_xor_ps(_mm_shuffle_ps(t2, t2, _MM_SHUFFLE(3,3,1,1)), c0))),
                _mm_mul_ps(_mm_shuffle_ps(t1, t0, _MM_SHUFFLE(2,2,0,0)), t3)),
                _mm_mul_ps(_mm_shuffle_ps(t1, t0, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(_mm_xor_ps(t3, c0), _mm_xor_ps(t3, c0),
                _MM_SHUFFLE(2,3,0,1)))));
        }
    } else {
        __m128 c0 = _mm_load_ps((const float*) sign_mask_even);
        __m128 t0 = _mm_load_ps(buf);

        for (i = 0; i < N; i += 16) {
            __m128 t1 = _mm_load_ps(buf + i);
            __m128 t2 = _mm_load_ps(buf + N - i - 4);
            __m128 t3 = _mm_load_ps(A + i);
            __m128 t4 = _mm_load_ps(B + i);

            _mm_storeu_ps(out + i, _mm_add_ps(_mm_add_ps(_mm_add_ps(
                _mm_mul_ps(t1, _mm_shuffle_ps(t3, t3, _MM_SHUFFLE(2,2,0,0))),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_xor_ps(_mm_shuffle_ps(t3, t3, _MM_SHUFFLE(3,3,1,1)), c0))),
                _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(2,2,0,0)), t4)),
                _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(_mm_xor_ps(t4, c0), _mm_xor_ps(t4, c0),
                _MM_SHUFFLE(2,3,0,1)))));

            t0 = _mm_load_ps(buf + N - i - 8);
            t1 = _mm_load_ps(buf + i + 4);
            t3 = _mm_load_ps(A + i + 4);
            t4 = _mm_load_ps(B + i + 4);

            _mm_storeu_ps(out + i + 4, _mm_add_ps(_mm_add_ps(_mm_add_ps(
                _mm_mul_ps(t1, _mm_shuffle_ps(t3, t3, _MM_SHUFFLE(2,2,0,0))),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_xor_ps(_mm_shuffle_ps(t3, t3, _MM_SHUFFLE(3,3,1,1)), c0))),
                _mm_mul_ps(_mm_shuffle_ps(t2, t0, _MM_SHUFFLE(2,2,0,0)), t4)),
                _mm_mul_ps(_mm_shuffle_ps(t2, t0, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(_mm_xor_ps(t4, c0), _mm_xor_ps(t4, c0),
                _MM_SHUFFLE(2,3,0,1)))));

            t1 = _mm_load_ps(buf + i + 8);
            t2 = _mm_load_ps(buf + N - i - 12);
            t3 = _mm_load_ps(A + i + 8);
            t4 = _mm_load_ps(B + i + 8);

            _mm_storeu_ps(out + i + 8, _mm_add_ps(_mm_add_ps(_mm_add_ps(
                _mm_mul_ps(t1, _mm_shuffle_ps(t3, t3, _MM_SHUFFLE(2,2,0,0))),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_xor_ps(_mm_shuffle_ps(t3, t3, _MM_SHUFFLE(3,3,1,1)), c0))),
                _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(2,2,0,0)), t4)),
                _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(_mm_xor_ps(t4, c0), _mm_xor_ps(t4, c0),
                _MM_SHUFFLE(2,3,0,1)))));

            t0 = _mm_load_ps(buf + N - i - 16);
            t1 = _mm_load_ps(buf + i + 12);
            t3 = _mm_load_ps(A + i + 12);
            t4 = _mm_load_ps(B + i + 12);

            _mm_storeu_ps(out + i + 12, _mm_add_ps(_mm_add_ps(_mm_add_ps(
                _mm_mul_ps(t1, _mm_shuffle_ps(t3, t3, _MM_SHUFFLE(2,2,0,0))),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_xor_ps(_mm_shuffle_ps(t3, t3, _MM_SHUFFLE(3,3,1,1)), c0))),
                _mm_mul_ps(_mm_shuffle_ps(t2, t0, _MM_SHUFFLE(2,2,0,0)), t4)),
                _mm_mul_ps(_mm_shuffle_ps(t2, t0, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(_mm_xor_ps(t4, c0), _mm_xor_ps(t4, c0),
                _MM_SHUFFLE(2,3,0,1)))));
        }
    }
#else
    for (i = 0; i < N/2; i++) {
        out[2*i + 0] =
            buf[    2*i + 0] * A[2*i + 0] - buf[    2*i + 1] * A[2*i + 1] +
            buf[N - 2*i + 0] * B[2*i + 0] + buf[N - 2*i + 1] * B[2*i + 1];
        out[2*i + 1] =
            buf[    2*i + 1] * A[2*i + 0] + buf[    2*i + 0] * A[2*i + 1] +
            buf[N - 2*i + 0] * B[2*i + 1] - buf[N - 2*i + 1] * B[2*i + 0];
    }
#endif

    out[N + 0] = buf[0] - buf[1];
    out[N + 1] = 0.0f;
}

static void
ffts_execute_1d_real_inv(ffts_plan_t *p, const void *input, void *output)
{
    float *const FFTS_RESTRICT in =
        (float *const FFTS_RESTRICT) input;
    float *const FFTS_RESTRICT buf =
        (float *const FFTS_RESTRICT) FFTS_ASSUME_ALIGNED_32(p->buf);
    const float *const FFTS_RESTRICT A =
        (const float *const FFTS_RESTRICT) FFTS_ASSUME_ALIGNED_32(p->A);
    const float *const FFTS_RESTRICT B =
        (const float *const FFTS_RESTRICT) FFTS_ASSUME_ALIGNED_32(p->B);
    const int N = (const int) p->N;
    int i;

#if defined(HAVE_NEON) && defined(__arm__)
    float *p_buf0 = in;
    float *p_buf1 = in + N - 2;
    float *p_out = buf;
#endif

    /* we know this */
    FFTS_ASSUME(N/2 > 0);

#if defined(HAVE_NEON) && defined(__arm__)
    for (i = 0; i < N/2; i += 2) {
        __asm__ __volatile__ (
            "vld1.32 {q8},  [%[pa]]!\n\t"
            "vld1.32 {q9},  [%[pb]]!\n\t"
            "vld1.32 {q10}, [%[buf0]]!\n\t"
            "vld1.32 {q11}, [%[buf1]]\n\t"
            "sub %[buf1], %[buf1], #16\n\t"

            "vdup.32 d26, d16[1]\n\t"
            "vdup.32 d27, d17[1]\n\t"
            "vdup.32 d24, d16[0]\n\t"
            "vdup.32 d25, d17[0]\n\t"

            "vdup.32 d30, d23[1]\n\t"
            "vdup.32 d31, d22[1]\n\t"
            "vdup.32 d28, d23[0]\n\t"
            "vdup.32 d29, d22[0]\n\t"

            "vmul.f32 q13, q13, q10\n\t"
            "vmul.f32 q15, q15, q9\n\t"
            "vmul.f32 q12, q12, q10\n\t"
            "vmul.f32 q14, q14, q9\n\t"
            "vrev64.f32 q13, q13\n\t"
            "vrev64.f32 q15, q15\n\t"

            "vtrn.32 d26, d27\n\t"
            "vtrn.32 d28, d29\n\t"
            "vneg.f32 d27, d27\n\t"
            "vneg.f32 d29, d29\n\t"
            "vtrn.32 d26, d27\n\t"
            "vtrn.32 d28, d29\n\t"

            "vadd.f32 q12, q12, q14\n\t"
            "vsub.f32 q13, q13, q15\n\t"
            "vadd.f32 q12, q12, q13\n\t"
            "vst1.32 {q12}, [%[pout]]!\n\t"
            : [buf0] "+r" (p_buf0), [buf1] "+r" (p_buf1), [pout] "+r" (p_out)
            : [pa] "r" (A), [pb] "r" (B)
            : "memory", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15"
        );
    }
#elif HAVE_SSE3
    if (FFTS_UNLIKELY(N <= 8)) {
        __m128 t0 = _mm_loadl_pi(_mm_setzero_ps(), (const __m64*) &in[N]);
        __m128 t1 = _mm_loadu_ps(in);
        __m128 t2 = _mm_loadu_ps(in + N - 4);
        __m128 t3 = _mm_load_ps(A);
        __m128 t4 = _mm_load_ps(B);

        _mm_store_ps(buf, _mm_sub_ps(_mm_addsub_ps(
            _mm_mul_ps(t1, _mm_moveldup_ps(t3)),
            _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
            _mm_movehdup_ps(t3))), _mm_addsub_ps(
            _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(3,3,1,1)),
            _mm_shuffle_ps(t4, t4, _MM_SHUFFLE(2,3,0,1))),
            _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(2,2,0,0)), t4))));

        if (N == 8) {
            t3 = _mm_load_ps(A + 4);
            t4 = _mm_load_ps(B + 4);

            _mm_store_ps(buf + 4, _mm_sub_ps(_mm_addsub_ps(
                _mm_mul_ps(t2, _mm_moveldup_ps(t3)),
                _mm_mul_ps(_mm_shuffle_ps(t2, t2, _MM_SHUFFLE(2,3,0,1)),
                _mm_movehdup_ps(t3))), _mm_addsub_ps(
                _mm_mul_ps(_mm_shuffle_ps(t2, t1, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(t4, t4, _MM_SHUFFLE(2,3,0,1))),
                _mm_mul_ps(_mm_shuffle_ps(t2, t1, _MM_SHUFFLE(2,2,0,0)), t4))));
        }
    } else {
        __m128 t0 = _mm_loadl_pi(_mm_setzero_ps(), (const __m64*) &in[N]);

        for (i = 0; i < N; i += 16) {
            __m128 t1 = _mm_loadu_ps(in + i);
            __m128 t2 = _mm_loadu_ps(in + N - i - 4);
            __m128 t3 = _mm_load_ps(A + i);
            __m128 t4 = _mm_load_ps(B + i);

            _mm_store_ps(buf + i, _mm_sub_ps(_mm_addsub_ps(
                _mm_mul_ps(t1, _mm_moveldup_ps(t3)),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_movehdup_ps(t3))), _mm_addsub_ps(
                _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(t4, t4, _MM_SHUFFLE(2,3,0,1))),
                _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(2,2,0,0)), t4))));

            t0 = _mm_loadu_ps(in + N - i - 8);
            t1 = _mm_loadu_ps(in + i + 4);
            t3 = _mm_load_ps(A + i + 4);
            t4 = _mm_load_ps(B + i + 4);

            _mm_store_ps(buf + i + 4, _mm_sub_ps(_mm_addsub_ps(
                _mm_mul_ps(t1, _mm_moveldup_ps(t3)),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_movehdup_ps(t3))), _mm_addsub_ps(
                _mm_mul_ps(_mm_shuffle_ps(t2, t0, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(t4, t4, _MM_SHUFFLE(2,3,0,1))),
                _mm_mul_ps(_mm_shuffle_ps(t2, t0, _MM_SHUFFLE(2,2,0,0)), t4))));

            t1 = _mm_loadu_ps(in + i + 8);
            t2 = _mm_loadu_ps(in + N - i - 12);
            t3 = _mm_load_ps(A + i + 8);
            t4 = _mm_load_ps(B + i + 8);

            _mm_store_ps(buf + i + 8, _mm_sub_ps(_mm_addsub_ps(
                _mm_mul_ps(t1, _mm_moveldup_ps(t3)),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_movehdup_ps(t3))), _mm_addsub_ps(
                _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(t4, t4, _MM_SHUFFLE(2,3,0,1))),
                _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(2,2,0,0)), t4))));

            t0 = _mm_loadu_ps(in + N - i - 16);
            t1 = _mm_loadu_ps(in + i + 12);
            t3 = _mm_load_ps(A + i + 12);
            t4 = _mm_load_ps(B + i + 12);

            _mm_store_ps(buf + i + 12, _mm_sub_ps(_mm_addsub_ps(
                _mm_mul_ps(t1, _mm_moveldup_ps(t3)),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_movehdup_ps(t3))), _mm_addsub_ps(
                _mm_mul_ps(_mm_shuffle_ps(t2, t0, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(t4, t4, _MM_SHUFFLE(2,3,0,1))),
                _mm_mul_ps(_mm_shuffle_ps(t2, t0, _MM_SHUFFLE(2,2,0,0)), t4))));
        }
    }
#elif HAVE_SSE
    if (FFTS_UNLIKELY(N <= 8)) {
        __m128 c0 = _mm_load_ps((const float*) sign_mask_odd);
        __m128 t0 = _mm_loadl_pi(_mm_setzero_ps(), (const __m64*) &in[N]);
        __m128 t1 = _mm_loadu_ps(in);
        __m128 t2 = _mm_loadu_ps(in + N - 4);
        __m128 t3 = _mm_load_ps(A);
        __m128 t4 = _mm_load_ps(B);

        _mm_store_ps(buf, _mm_add_ps(_mm_sub_ps(_mm_add_ps(
            _mm_mul_ps(t1, _mm_shuffle_ps(t3, t3, _MM_SHUFFLE(2,2,0,0))),
            _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
            _mm_xor_ps(_mm_shuffle_ps(t3, t3, _MM_SHUFFLE(3,3,1,1)), c0))),
            _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(3,3,1,1)),
            _mm_shuffle_ps(t4, t4, _MM_SHUFFLE(2,3,0,1)))),
            _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(2,2,0,0)),
            _mm_xor_ps(t4, c0))));

        if (N == 8) {
            t3 = _mm_load_ps(A + 4);
            t4 = _mm_load_ps(B + 4);

            _mm_store_ps(buf + 4, _mm_add_ps(_mm_sub_ps(_mm_add_ps(
                _mm_mul_ps(t2, _mm_shuffle_ps(t3, t3, _MM_SHUFFLE(2,2,0,0))),
                _mm_mul_ps(_mm_shuffle_ps(t2, t2, _MM_SHUFFLE(2,3,0,1)),
                _mm_xor_ps(_mm_shuffle_ps(t3, t3, _MM_SHUFFLE(3,3,1,1)), c0))),
                _mm_mul_ps(_mm_shuffle_ps(t2, t1, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(t4, t4, _MM_SHUFFLE(2,3,0,1)))),
                _mm_mul_ps(_mm_shuffle_ps(t2, t1, _MM_SHUFFLE(2,2,0,0)),
                _mm_xor_ps(t4, c0))));
        }
    } else {
        __m128 c0 = _mm_load_ps((const float*) sign_mask_odd);
        __m128 t0 = _mm_loadl_pi(_mm_setzero_ps(), (const __m64*) &in[N]);

        for (i = 0; i < N; i += 16) {
            __m128 t1 = _mm_loadu_ps(in + i);
            __m128 t2 = _mm_loadu_ps(in + N - i - 4);
            __m128 t3 = _mm_load_ps(A + i);
            __m128 t4 = _mm_load_ps(B + i);

            _mm_store_ps(buf + i, _mm_add_ps(_mm_sub_ps(_mm_add_ps(
                _mm_mul_ps(t1, _mm_shuffle_ps(t3, t3, _MM_SHUFFLE(2,2,0,0))),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_xor_ps(_mm_shuffle_ps(t3, t3, _MM_SHUFFLE(3,3,1,1)), c0))),
                _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(t4, t4, _MM_SHUFFLE(2,3,0,1)))),
                _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(2,2,0,0)),
                _mm_xor_ps(t4, c0))));

            t0 = _mm_loadu_ps(in + N - i - 8);
            t1 = _mm_loadu_ps(in + i + 4);
            t3 = _mm_load_ps(A + i + 4);
            t4 = _mm_load_ps(B + i + 4);

            _mm_store_ps(buf + i + 4, _mm_add_ps(_mm_sub_ps(_mm_add_ps(
                _mm_mul_ps(t1, _mm_shuffle_ps(t3, t3, _MM_SHUFFLE(2,2,0,0))),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_xor_ps(_mm_shuffle_ps(t3, t3, _MM_SHUFFLE(3,3,1,1)), c0))),
                _mm_mul_ps(_mm_shuffle_ps(t2, t0, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(t4, t4, _MM_SHUFFLE(2,3,0,1)))),
                _mm_mul_ps(_mm_shuffle_ps(t2, t0, _MM_SHUFFLE(2,2,0,0)),
                _mm_xor_ps(t4, c0))));

            t1 = _mm_loadu_ps(in + i + 8);
            t2 = _mm_loadu_ps(in + N - i - 12);
            t3 = _mm_load_ps(A + i + 8);
            t4 = _mm_load_ps(B + i + 8);

            _mm_store_ps(buf + i + 8, _mm_add_ps(_mm_sub_ps(_mm_add_ps(
                _mm_mul_ps(t1, _mm_shuffle_ps(t3, t3, _MM_SHUFFLE(2,2,0,0))),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_xor_ps(_mm_shuffle_ps(t3, t3, _MM_SHUFFLE(3,3,1,1)), c0))),
                _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(t4, t4, _MM_SHUFFLE(2,3,0,1)))),
                _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(2,2,0,0)),
                _mm_xor_ps(t4, c0))));

            t0 = _mm_loadu_ps(in + N - i - 16);
            t1 = _mm_loadu_ps(in + i + 12);
            t3 = _mm_load_ps(A + i + 12);
            t4 = _mm_load_ps(B + i + 12);

            _mm_store_ps(buf + i + 12, _mm_add_ps(_mm_sub_ps(_mm_add_ps(
                _mm_mul_ps(t1, _mm_shuffle_ps(t3, t3, _MM_SHUFFLE(2,2,0,0))),
                _mm_mul_ps(_mm_shuffle_ps(t1, t1, _MM_SHUFFLE(2,3,0,1)),
                _mm_xor_ps(_mm_shuffle_ps(t3, t3, _MM_SHUFFLE(3,3,1,1)), c0))),
                _mm_mul_ps(_mm_shuffle_ps(t2, t0, _MM_SHUFFLE(3,3,1,1)),
                _mm_shuffle_ps(t4, t4, _MM_SHUFFLE(2,3,0,1)))),
                _mm_mul_ps(_mm_shuffle_ps(t2, t0, _MM_SHUFFLE(2,2,0,0)),
                _mm_xor_ps(t4, c0))));
        }
    }
#else
    for (i = 0; i < N/2; i++) {
        buf[2*i + 0] =
            in[    2*i + 0] * A[2*i + 0] + in[    2*i + 1] * A[2*i + 1] +
            in[N - 2*i + 0] * B[2*i + 0] - in[N - 2*i + 1] * B[2*i + 1];
        buf[2*i + 1] =
            in[    2*i + 1] * A[2*i + 0] - in[    2*i + 0] * A[2*i + 1] -
            in[N - 2*i + 0] * B[2*i + 1] - in[N - 2*i + 1] * B[2*i + 0];
    }
#endif

    p->plans[0]->transform(p->plans[0], buf, output);
}
#endif

FFTS_API ffts_plan_t*
ffts_init_1d_real(size_t N, int sign)
{
    ffts_plan_t *p;

    /* the tables exist for powers of two only, and N/2 must be at least 2 */
    if (N < 4 || (N & (N - 1))) {
        LOG("real FFT size must be a power of two, 4 or greater");
        return NULL;
    }

    p = (ffts_plan_t*) calloc(1, sizeof(*p) + sizeof(*p->plans));
    if (!p) {
        return NULL;
    }

    if (sign < 0) {
        p->transform = &ffts_execute_1d_real;
    } else {
        p->transform = &ffts_execute_1d_real_inv;
    }

    p->destroy = &ffts_free_1d_real;
    p->N       = N;
    p->rank    = 1;
    p->plans   = (ffts_plan_t**) &p[1];

    p->plans[0] = ffts_init_1d(N/2, sign);
    if (!p->plans[0]) {
        goto cleanup;
    }

    p->buf = ffts_aligned_malloc(2 * ((N/2) + 1) * sizeof(float));
    if (!p->buf) {
        goto cleanup;
    }

#ifdef FFTS_REAL_PAIRS
    /* one table of N/4 complex values; p->B stays NULL */
    p->A = (float*) ffts_aligned_malloc((N/2) * sizeof(float));
    if (!p->A || ffts_generate_table_real_pairs(p->A, N, sign)) {
        goto cleanup;
    }
#else
    p->A = (float*) ffts_aligned_malloc(N * sizeof(float));
    if (!p->A) {
        goto cleanup;
    }

    p->B = (float*) ffts_aligned_malloc(N * sizeof(float));
    if (!p->B) {
        goto cleanup;
    }

#ifdef HAVE_SSE3
    ffts_generate_table_1d_real_32f(p, sign, 1);
#else
    ffts_generate_table_1d_real_32f(p, sign, 0);
#endif
#endif

    return p;

cleanup:
    ffts_free_1d_real(p);
    return NULL;
}