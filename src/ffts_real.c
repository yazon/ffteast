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
#include "ffts_static.h"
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
 * Groups: the pairs k ... k + 3 are one group, four lanes. A loop takes two groups at a time. The pairs that are left
 * after it are a group of 4, one of 2 and a single pair, each of them if needed. The operations and the order of their
 * operands are the same in all of them, so the result of a pair does not depend on the group it is in.
 *
 * Lanes in the loop of two groups: b and the outputs k have ld2 and st2, which split and join re and im. The mirrored
 * elements M - k - 3 ... M - k are loaded with ldp. One tbl of the two registers gives their re in reversed order,
 * another one their im. The outputs M - k are joined and reversed by two tbl and stored with stp. The table t is loaded
 * with ldp: it is stored split for this loop (ffts_generate_table_real_pairs).
 *
 * Split input, forward only: x may also be split into blocks, of each four elements first the four re, then the four im,
 * with no element M. The loop of two groups then loads b with ldp. The elements M - k - 3 ... M - k lie in two blocks:
 * the last three of the block e that begins with M - k - 4, and the first one, M - k, of the next block n. One tbl of e
 * and n gives the reversed re, another one the im. The block n was e of the group before, so it stays in registers; for
 * k = 0 it is the first block of x, because element M is element 0.
 *
 * Lanes in the other groups: ld2 and st2 load and store all elements, ldp and stp those of the single pair. The mirrored
 * elements and their outputs are reversed by rev64 (the lanes in each 64-bit half) and ext #8 (the halves).
 *
 * Aliasing: the outputs k go to lo and the outputs M - k to hi. Each of lo and hi may be x or not overlap it at all. An
 * iteration writes only places of x that it or an earlier one has read and that no later one reads, and all its loads
 * come before its first store. Split input has one exception: the outputs above M/2 go to places of the block that has
 * element M/2, and the output M/2 goes to that block too. So element M/2 is read before the loop and written after it.
 *
 * Registers of the loop of two groups, first group (second group):
 *   v0, v1 (v2, v3)       b, then dr and di, then out[M - k]
 *   v26, v27 (v28, v29)   c in reversed order, then si in v26, p in v27
 *   v16, v17 (v18, v19)   t, then out[M - k] joined and reversed
 *   v20, v21 (v23, v24)   out[k], v21 is q before
 *   v30 (v31)             sr, then h*sr
 *   v20-v23               before that c as it was loaded: v20, v21 (v22, v23)
 *   v20-v25               the same for split input: re of the blocks of the second group, the first group and n in v20,
 *                         v21, v22, their im in v23, v24, v25
 *   v4, v5, v6, v25       the lanes for tbl (ffts_real_lanes); v25 only if x is not split
 *   v7                    1/2 in all lanes, forward only
 * Registers of the other groups:
 *   v0, v1   b, then dr and di                 v7         1/2 in all lanes, forward only
 *   v2, v3   c, then si in v2, p in v3         v16, v17   out[k], v17 is q before
 *   v4, v5   t                                 v18, v19   out[M - k]
 *   v6       sr, then h*sr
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

/* What depends on the number of lanes L, 4, 2 or 1: the arrangement, the bytes of one load or store, and
 *   LD, ST   re and im of L values. A single pair is in lane 0 of two; ldp clears lane 1, so its operations are 0 +- 0
 *            and 0 * 0
 *   REV      the first half of a reversal: rev64 swaps the lanes in each 64-bit half
 *   EXT      the second half: ext #8 swaps the halves of four lanes; for two lanes rev64 was all */
#define FFTS_REAL_T_4 "4s"
#define FFTS_REAL_T_2 "2s"
#define FFTS_REAL_T_1 "2s"
#define FFTS_REAL_STEP_4 "32"
#define FFTS_REAL_STEP_2 "16"
#define FFTS_REAL_STEP_1 "8"
#define FFTS_REAL_LD_4(RE, IM) "ld2   {v" RE ".4s, v" IM ".4s}, "
#define FFTS_REAL_LD_2(RE, IM) "ld2   {v" RE ".2s, v" IM ".2s}, "
#define FFTS_REAL_LD_1(RE, IM) "ldp   s" RE ", s" IM ", "
#define FFTS_REAL_ST_4(RE, IM) "st2   {v" RE ".4s, v" IM ".4s}, "
#define FFTS_REAL_ST_2(RE, IM) "st2   {v" RE ".2s, v" IM ".2s}, "
#define FFTS_REAL_ST_1(RE, IM) "stp   s" RE ", s" IM ", "
#define FFTS_REAL_REV_4(V) "rev64 " V ".4s, " V ".4s\n\t"
#define FFTS_REAL_REV_2(V) "rev64 " V ".2s, " V ".2s\n\t"
#define FFTS_REAL_REV_1(V) ""
#define FFTS_REAL_EXT_4(V) "ext   " V ".16b, " V ".16b, " V ".16b, #8\n\t"
#define FFTS_REAL_EXT_2(V) ""
#define FFTS_REAL_EXT_1(V) ""

/* One group of L lanes. DIR is the direction, FWD or INV. The ascending pointers step in the post-index form of the
 * loads and stores, the descending ones by a sub after the access. */
#define FFTS_REAL_ONE(L, DIR) \
    FFTS_REAL_ONE_(FFTS_REAL_T_##L, FFTS_REAL_STEP_##L, FFTS_REAL_LD_##L, FFTS_REAL_ST_##L, FFTS_REAL_REV_##L, \
                   FFTS_REAL_EXT_##L, DIR)
#define FFTS_REAL_ONE_(T, STEP, LD, ST, REV, EXT, DIR) \
    LD("2", "3") "[%[xc]]\n\t"                              /* c, lanes in ascending order */ \
    "sub   %[xc], %[xc], #" STEP "\n\t" \
    LD("0", "1") "[%[xb]], #" STEP "\n\t"                   /* b */ \
    LD("4", "5") "[%[pt]], #" STEP "\n\t"                   /* t */ \
    REV("v2") \
    REV("v3") \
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
    REV("v18") \
    FFTS_REAL_IM3_##DIR(T, "v17", "v19", "v2") \
    ST("16", "17") "[%[po]], #" STEP "\n\t"                 /* every load of the group is done */ \
    REV("v19") \
    EXT("v18") \
    EXT("v19") \
    "sub   %[n], %[n], #1\n\t" \
    ST("18", "19") "[%[pm]]\n\t" \
    "sub   %[pm], %[pm], #" STEP "\n\t"

/* The lanes for tbl in the loop of two groups, each lane four bytes: a tbl of two registers takes the lanes 0 ... 3 of the
 * first one and 4 ... 7 of the second one. */
#define FFTS_REAL_LANE(I) 4*(I) + 0, 4*(I) + 1, 4*(I) + 2, 4*(I) + 3
#define FFTS_REAL_LANES(A, B, C, D) { FFTS_REAL_LANE(A), FFTS_REAL_LANE(B), FFTS_REAL_LANE(C), FFTS_REAL_LANE(D) }

static const FFTS_ALIGN(16) uint8_t ffts_real_lanes[5][16] = {
    /* v6 and v25, of four values with re and im in turns: re and im, both reversed */
    FFTS_REAL_LANES(6, 4, 2, 0),
    FFTS_REAL_LANES(7, 5, 3, 1),
    /* v4 and v5, of four re and four im: the values 3, 2 and 1, 0 with re and im in turns */
    FFTS_REAL_LANES(3, 7, 2, 6),
    FFTS_REAL_LANES(1, 5, 0, 4),
    /* v6 for split input, of the blocks e and n: the first value of n, then the values 3, 2, 1 of e */
    FFTS_REAL_LANES(4, 3, 2, 1)
};

/* The two forms of the input IN of the loop of two groups: ALT, re and im in turns, and SPLIT, blocks of four re and four
 * im. INIT loads the lanes for tbl and, for split input, the first block n; LOAD loads b and c of both groups. */
#define FFTS_REAL_INIT_ALT \
    "ldp   q6, q25, [%[lanes]]\n\t"              "ldp   q4, q5, [%[lanes], #32]\n\t"
#define FFTS_REAL_INIT_SPLIT \
    "ldr   q6, [%[lanes], #64]\n\t"              "ldp   q4, q5, [%[lanes], #32]\n\t" \
    "ldp   q22, q25, [%[xb]]\n\t"                                                              /* n of k = 0 */
#define FFTS_REAL_LOAD_ALT \
    "ldp   q20, q21, [%[xc]]\n\t"                "ldp   q22, q23, [%[xc], #-32]\n\t"           /* c, left and right */ \
    "sub   %[xc], %[xc], #64\n\t" \
    "ld2   {v0.4s, v1.4s}, [%[xb]], #32\n\t"     "ld2   {v2.4s, v3.4s}, [%[xb]], #32\n\t"      /* b */ \
    "tbl   v26.16b, {v20.16b, v21.16b}, v6.16b\n\t"    "tbl   v28.16b, {v22.16b, v23.16b}, v6.16b\n\t"    /* cr */ \
    "tbl   v27.16b, {v20.16b, v21.16b}, v25.16b\n\t"   "tbl   v29.16b, {v22.16b, v23.16b}, v25.16b\n\t"   /* ci */
#define FFTS_REAL_LOAD_SPLIT \
    "ldp   q21, q24, [%[xc]]\n\t"                "ldp   q20, q23, [%[xc], #-32]\n\t"           /* e, left and right */ \
    "sub   %[xc], %[xc], #64\n\t" \
    "ldp   q2, q3, [%[xb], #32]\n\t"             "ldp   q0, q1, [%[xb]], #64\n\t"              /* b, right and left */ \
    "tbl   v26.16b, {v21.16b, v22.16b}, v6.16b\n\t"    "tbl   v28.16b, {v20.16b, v21.16b}, v6.16b\n\t"    /* cr */ \
    "tbl   v27.16b, {v24.16b, v25.16b}, v6.16b\n\t"    "tbl   v29.16b, {v23.16b, v24.16b}, v6.16b\n\t"    /* ci */ \
    "mov   v22.16b, v20.16b\n\t"                 "mov   v25.16b, v23.16b\n\t"                  /* n of the next iteration */

/* Two groups of four lanes, k ... k + 3 (left) and k + 4 ... k + 7 (right), interleaved: the steps of a group depend on
 * each other, those of the two groups do not. The table is split, so ldp loads tr and ti. */
#define FFTS_REAL_TWO(IN, DIR) \
    FFTS_REAL_LOAD_##IN \
    "ldp   q18, q19, [%[pt], #32]\n\t"           "ldp   q16, q17, [%[pt]], #64\n\t"            /* t, right and left */ \
    "sub   %[n], %[n], #1\n\t" \
    "fadd  v30.4s, v0.4s, v26.4s\n\t"            "fadd  v31.4s, v2.4s, v28.4s\n\t"             /* sr = br + cr */ \
    "fsub  v0.4s, v0.4s, v26.4s\n\t"             "fsub  v2.4s, v2.4s, v28.4s\n\t"              /* dr = br - cr */ \
    "fsub  v26.4s, v1.4s, v27.4s\n\t"            "fsub  v28.4s, v3.4s, v29.4s\n\t"             /* si = bi - ci */ \
    "fadd  v1.4s, v1.4s, v27.4s\n\t"             "fadd  v3.4s, v3.4s, v29.4s\n\t"              /* di = bi + ci */ \
    "fmul  v27.4s, v0.4s, v16.4s\n\t"            "fmul  v29.4s, v2.4s, v18.4s\n\t"             /* p = dr*tr */ \
    FFTS_REAL_SR_##DIR("4s", "v30")              FFTS_REAL_SR_##DIR("4s", "v31")               /* h*sr */ \
    "fmul  v21.4s, v1.4s, v16.4s\n\t"            "fmul  v24.4s, v3.4s, v18.4s\n\t"             /* q = di*tr */ \
    "fmls  v27.4s, v1.4s, v17.4s\n\t"            "fmls  v29.4s, v3.4s, v19.4s\n\t"             /* p - di*ti */ \
    "fmla  v21.4s, v0.4s, v17.4s\n\t"            "fmla  v24.4s, v2.4s, v19.4s\n\t"             /* q + dr*ti */ \
    "fadd  v20.4s, v30.4s, v27.4s\n\t"           "fadd  v23.4s, v31.4s, v29.4s\n\t"            /* re out[k] */ \
    "fsub  v0.4s, v30.4s, v27.4s\n\t"            "fsub  v2.4s, v31.4s, v29.4s\n\t"             /* re out[M - k] */ \
    /* im out[k] and im out[M - k] = q +- h*si */ \
    FFTS_REAL_IM1_##DIR("4s", "v21", "v1", "v26")   FFTS_REAL_IM1_##DIR("4s", "v24", "v3", "v28") \
    FFTS_REAL_IM2_##DIR("4s", "v21", "v1", "v26")   FFTS_REAL_IM2_##DIR("4s", "v24", "v3", "v28") \
    FFTS_REAL_IM3_##DIR("4s", "v21", "v1", "v26")   FFTS_REAL_IM3_##DIR("4s", "v24", "v3", "v28") \
    "tbl   v16.16b, {v0.16b, v1.16b}, v4.16b\n\t"   "tbl   v18.16b, {v2.16b, v3.16b}, v4.16b\n\t" \
    "tbl   v17.16b, {v0.16b, v1.16b}, v5.16b\n\t"   "tbl   v19.16b, {v2.16b, v3.16b}, v5.16b\n\t" \
    "st2   {v20.4s, v21.4s}, [%[po]], #32\n\t"   "stp   q16, q17, [%[pm]]\n\t"                 /* loads are done */ \
    "st2   {v23.4s, v24.4s}, [%[po]], #32\n\t"   "stp   q18, q19, [%[pm], #-32]\n\t" \
    "sub   %[pm], %[pm], #64\n\t"

/* The whole loop, n > 0 iterations of BODY after INIT, is one asm statement, so the registers that INIT loads keep their
 * values and the next block of split input goes from one iteration to the next. BODY decrements n. INPUT is an input
 * operand or nothing. */
#define FFTS_REAL_ASM(INIT, BODY, INPUT) \
    __asm__ __volatile__ (INIT \
        ".p2align 4\n" \
        "1:\n\t" \
        BODY \
        "cbnz  %[n], 1b\n\t" \
        : [xb] "+r" (xb), [xc] "+r" (xc), [pt] "+r" (pt), [po] "+r" (po), [pm] "+r" (pm), [n] "+r" (n) \
        : INPUT \
        : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v20", "v21", "v22", \
          "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31")

/* the statements of the two loops */
#define FFTS_REAL_ASM_ONE(L, DIR) FFTS_REAL_ASM(FFTS_REAL_INIT_##DIR, FFTS_REAL_ONE(L, DIR), )
#define FFTS_REAL_ASM_TWO(IN, DIR) \
    FFTS_REAL_ASM(FFTS_REAL_INIT_##DIR FFTS_REAL_INIT_##IN, FFTS_REAL_TWO(IN, DIR), [lanes] "r" (ffts_real_lanes))

/* COUNT > 0 iterations of FFTS_REAL_ASM_TWO or FFTS_REAL_ASM_ONE from the pair k on; their first group has L lanes */
#define FFTS_REAL_RUN(COUNT, L, FWD_ASM, INV_ASM) \
    do { \
        const float *xb = x + 2 * k, *xc = x + 2 * (M - k - (L) + 1), *pt = t + 2 * k; \
        float *po = lo + 2 * k, *pm = hi + 2 * (M - k - (L) + 1); \
        size_t n = (COUNT); \
        if (!inv) { \
            FWD_ASM; \
        } else { \
            INV_ASM; \
        } \
    } while (0)

/* The pairs k = 0 ... FFTS_REAL_PAIR_COUNT(M) - 1, all with k < M - k. The first ones, a multiple of 8, are done by the
 * loop of two groups. */
#define FFTS_REAL_PAIR_COUNT(M) (((M) + 1) / 2)
#define FFTS_REAL_PAIR_SPLIT(M) (FFTS_REAL_PAIR_COUNT(M) & ~(size_t) 7)

/* The elements 0 ... M/2 of lo and M/2 + 1 ... M of hi, M/2 rounded down, from the elements 0 ... M of x and one value of
 * t for each pair; nothing else is read or written. lo and hi are the output, whole, in one buffer or in two. N is even
 * and at least 4, as ffts_init_1d_real requires. Inlined, so that each caller has the code of its direction only. */
static FFTS_ALWAYS_INLINE void
ffts_real_pairs_a64(float *lo, float *hi, const float *x, const float *t, size_t N, int inv)
{
    const size_t M = N/2;
    const size_t pairs = FFTS_REAL_PAIR_COUNT(M);
    size_t k = 0;

    if (M % 2 == 0) {
        /* the element k = M/2, its own mirror: conj(x[k]), and twice that in the inverse transform */
        const float mr = x[M + 0];
        const float mi = x[M + 1];

        lo[M + 0] = inv ?  2.0f * mr :  mr;
        lo[M + 1] = inv ? -2.0f * mi : -mi;
    }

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
        return;
    }

    if (FFTS_REAL_PAIR_SPLIT(M)) {
        FFTS_REAL_RUN(pairs / 8, 4, FFTS_REAL_ASM_TWO(ALT, FWD), FFTS_REAL_ASM_TWO(ALT, INV));
        k = FFTS_REAL_PAIR_SPLIT(M);
    }

    /* a power of two N >= 32 ends here */
    if (pairs % 8 == 0) {
        return;
    }

    if (pairs & 4) {
        FFTS_REAL_RUN(1, 4, FFTS_REAL_ASM_ONE(4, FWD), FFTS_REAL_ASM_ONE(4, INV));
        k += 4;
    }

    if (pairs & 2) {
        FFTS_REAL_RUN(1, 2, FFTS_REAL_ASM_ONE(2, FWD), FFTS_REAL_ASM_ONE(2, INV));
        k += 2;
    }

    if (pairs & 1) {
        FFTS_REAL_RUN(1, 1, FFTS_REAL_ASM_ONE(1, FWD), FFTS_REAL_ASM_ONE(1, INV));
    }
}

/* The same outputs of the forward transform for split input: z holds the elements 0 ... M - 1 in blocks of four, with no
 * element M. M is a multiple of 16, so the loop of two groups does all pairs. */
static FFTS_ALWAYS_INLINE void
ffts_real_pairs_a64_split(float *lo, float *hi, const float *z, const float *t, size_t N)
{
    const size_t M = N/2;
    const float *xb = z, *xc = z + 2 * (M - 4), *pt = t;
    float *po = lo, *pm = hi + 2 * (M - 3);
    size_t n = M/16;

    /* the element M/2, the first one of its block */
    const float mr = z[M + 0];
    const float mi = z[M + 4];

    FFTS_REAL_ASM_TWO(SPLIT, FWD);

    lo[M + 0] =  mr;
    lo[M + 1] = -mi;
}

/* The table t of the pair loop, one complex value for each pair. With a = 2*pi*k/N value k is
 *   forward (sign < 0): 0.5*(-sin(a), -cos(a))      inverse: (-sin(a), cos(a))
 * For a power of two N the cosine and sine table of N/4 entries has the same angles, as (cos(a), -sin(a)). They come
 * from a recurrence in double precision and are rounded once; the factor 0.5 is exact. For other N each angle is
 * computed on its own, also in double precision.
 *
 * The part for the loop of two groups is split: of each four values first the four re, then the four im, so that the loop
 * loads them with ldp. In the rest re and im take turns, for the other groups and the scalar code. */
static int
ffts_generate_table_real_pairs(float *t, size_t N, int sign)
{
    const size_t pairs = FFTS_REAL_PAIR_COUNT(N/2);
    size_t k;

    if (N & (N - 1)) {
        for (k = 0; k < pairs; k++) {
            if (ffts_cexp_32f(k, N, t + 2*k)) {
                return -1;
            }

            t[2*k + 1] = -t[2*k + 1];
        }
    } else if (ffts_generate_cosine_sine_pow2_32f((ffts_cpx_32f*) t, (int) (N / 4))) {
        return -1;
    }

    for (k = 0; k < pairs; k++) {
        const float c  = t[2*k + 0];
        const float ms = t[2*k + 1];

        t[2*k + 0] = sign < 0 ?  0.5f * ms : ms;
        t[2*k + 1] = sign < 0 ? -0.5f * c  : c;
    }

    for (k = 0; k < 2 * FFTS_REAL_PAIR_SPLIT(N/2); k += 8) {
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
    ffts_plan_t *const inner = p->plans[0];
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

    /* The outputs up to the middle go to the output, those above it back to z, where their inputs were, and from there
     * to the output. So the output is written in one ascending stream. The pair loop makes the upper half in descending
     * order, and stores from both ends of an output that is not in the caches are slow.
     *
     * The complex transform of a power of two N >= 256 can leave its result split. This saves its last pass the st2 and
     * the pair loop the ld2. N/2 is then at least 128, a multiple of 16. */
    if (inner->transform == ffts_static_transform_f_32f) {
        ffts_static_transform_f_split_32f(inner, input, z);
        ffts_real_pairs_a64_split(out, z, z, p->A, N);
    } else {
        inner->transform(inner, input, z);

        z[N + 0] = z[0];
        z[N + 1] = z[1];
        ffts_real_pairs_a64(out, z, z, p->A, N, 0);
    }

    if (z != out) {
        /* the elements above the middle; N/4 rounds down */
        const size_t first = 2 * (N/4 + 1);

        memcpy(out + first, z + first, (N + 2 - first) * sizeof(float));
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
#if !defined(HAVE_NEON) && HAVE_SSE
/* Two outputs of the loops below, k and k + 1, in the same operations: x has the elements k and k + 1, r the elements
 * M - k - 1 and M - k for M = N/2, a and b the values k and k + 1 of the tables A and B. */
static FFTS_INLINE __m128
ffts_real_two_sse(__m128 x, __m128 r, __m128 a, __m128 b, int inv)
{
    const __m128 xs = _mm_shuffle_ps(x, x, _MM_SHUFFLE(2,3,0,1));
    const __m128 rr = _mm_shuffle_ps(r, r, _MM_SHUFFLE(0,0,2,2));
    const __m128 ri = _mm_shuffle_ps(r, r, _MM_SHUFFLE(1,1,3,3));
#if HAVE_SSE3
    const __m128 s = _mm_addsub_ps(_mm_mul_ps(x, _mm_moveldup_ps(a)), _mm_mul_ps(xs, _mm_movehdup_ps(a)));
    const __m128 t = _mm_addsub_ps(_mm_mul_ps(ri, _mm_shuffle_ps(b, b, _MM_SHUFFLE(2,3,0,1))), _mm_mul_ps(rr, b));

    return inv ? _mm_sub_ps(s, t) : _mm_add_ps(s, t);
#else
    const __m128 c = _mm_load_ps((const float*) (inv ? sign_mask_odd : sign_mask_even));
    const __m128 s = _mm_add_ps(_mm_mul_ps(x, _mm_shuffle_ps(a, a, _MM_SHUFFLE(2,2,0,0))),
        _mm_mul_ps(xs, _mm_xor_ps(_mm_shuffle_ps(a, a, _MM_SHUFFLE(3,3,1,1)), c)));

    if (inv) {
        return _mm_add_ps(_mm_sub_ps(s, _mm_mul_ps(ri, _mm_shuffle_ps(b, b, _MM_SHUFFLE(2,3,0,1)))),
            _mm_mul_ps(rr, _mm_xor_ps(b, c)));
    }

    return _mm_add_ps(_mm_add_ps(s, _mm_mul_ps(rr, b)),
        _mm_mul_ps(ri, _mm_shuffle_ps(_mm_xor_ps(b, c), _mm_xor_ps(b, c), _MM_SHUFFLE(2,3,0,1))));
#endif
}

/* The outputs from i/2 on, which the loops of 8 leave if N is not a power of two; x has N/2 + 1 elements. */
static void
ffts_real_rest_sse(float *out, const float *x, const float *A, const float *B, int N, int i, int inv)
{
    for (; i < N; i += 4) {
        _mm_storeu_ps(out + i, ffts_real_two_sse(_mm_loadu_ps(x + i), _mm_loadu_ps(x + N - i - 2),
            _mm_load_ps(A + i), _mm_load_ps(B + i), inv));
    }
}
#endif

/* The tables A and B if N is not a power of two, N/2 + 1 complex values each. ffts_generate_table_1d_real_32f makes them
 * for powers of two. With a = 2*pi*k/N and h = 1/2 (sign < 0) or 1 value k is
 *   A: h*(1 - sin(a)), -h*cos(a)     B: h*(1 + sin(a)), h*cos(a)
 * where invert changes a sign as it does there: that of re B if sign < 0, else that of im A. */
static int
ffts_generate_tables_real(float *A, float *B, size_t N, int sign, int invert)
{
    const double h = sign < 0 ? 0.5 : 1.0;
    size_t k;

    /* the values k and N/2 - k: the same sine, the other sign of the cosine */
    for (k = 0; k <= N/4; k++) {
        float z[2], a0, a1, b0, b1;

        if (ffts_cexp_32f(k, N, z)) {
            return -1;
        }

        a0 = (float) (h * (1.0 - z[1]));
        b0 = (float) (h * (1.0 + z[1]));
        b1 = (float) (h * z[0]);
        a1 = (invert && sign >= 0) ? b1 : -b1;

        if (invert && sign < 0) {
            b0 = -b0;
        }

        A[2*k + 0] = a0;
        A[2*k + 1] = a1;
        B[2*k + 0] = b0;
        B[2*k + 1] = b1;

        A[N - 2*k + 0] = a0;
        A[N - 2*k + 1] = -a1;
        B[N - 2*k + 0] = b0;
        B[N - 2*k + 1] = -b1;
    }

    return 0;
}

/* The loops of the other builds take N outputs: 2 complex values at a time with NEON, 8 and then 2 with SSE. For odd N/2
 * the last step makes one more, the element N/2. The tables and p->buf have room for it, and in the forward transform
 * its place in the output is written again after the loop. */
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
    if (FFTS_UNLIKELY(N == 4 || N == 8)) {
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
        /* the loads below are aligned only if N is a multiple of 4 */
        const int end = (N & 2) ? 0 : N & ~15;
        __m128 t0 = _mm_load_ps(buf);

        for (i = 0; i < end; i += 16) {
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

        if (i < N) {
            buf[N + 0] = buf[0];
            buf[N + 1] = buf[1];
            ffts_real_rest_sse(out, buf, A, B, N, i, 0);
        }
    }
#elif HAVE_SSE
    if (FFTS_UNLIKELY(N == 4 || N == 8)) {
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
        /* the loads below are aligned only if N is a multiple of 4 */
        const int end = (N & 2) ? 0 : N & ~15;
        __m128 c0 = _mm_load_ps((const float*) sign_mask_even);
        __m128 t0 = _mm_load_ps(buf);

        for (i = 0; i < end; i += 16) {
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

        if (i < N) {
            buf[N + 0] = buf[0];
            buf[N + 1] = buf[1];
            ffts_real_rest_sse(out, buf, A, B, N, i, 0);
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

#if !defined(HAVE_NEON) && !HAVE_SSE3
    /* These loops leave a rounding error here, where finite input should give 0. For powers of two it stays, so that their
     * results do not change. */
    if (N & (N - 1)) {
        out[1] = 0.0f;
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
    if (FFTS_UNLIKELY(N == 4 || N == 8)) {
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

        for (i = 0; i + 16 <= N; i += 16) {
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

        if (i < N) {
            ffts_real_rest_sse(buf, in, A, B, N, i, 1);
        }
    }
#elif HAVE_SSE
    if (FFTS_UNLIKELY(N == 4 || N == 8)) {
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

        for (i = 0; i + 16 <= N; i += 16) {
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

        if (i < N) {
            ffts_real_rest_sse(buf, in, A, B, N, i, 1);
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
#ifndef FFTS_REAL_PAIRS
    size_t room;
    int invert = 0;
#endif

    /* the transform is a complex one of N/2 values, and N/2 must be at least 2; ffts_init_1d refuses a size that is too
     * large */
    if (N < 4 || (N & 1)) {
        LOG("real FFT size must be even, 4 or greater");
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
    /* one table, a complex value for each pair; p->B stays NULL */
    p->A = (float*) ffts_aligned_malloc(2 * FFTS_REAL_PAIR_COUNT(N/2) * sizeof(float));
    if (!p->A || ffts_generate_table_real_pairs(p->A, N, sign)) {
        goto cleanup;
    }
#else
    /* two tables of N/2 complex values, and of one more if N is not a power of two */
    room = (N & (N - 1)) ? N + 2 : N;

    p->A = (float*) ffts_aligned_malloc(room * sizeof(float));
    if (!p->A) {
        goto cleanup;
    }

    p->B = (float*) ffts_aligned_malloc(room * sizeof(float));
    if (!p->B) {
        goto cleanup;
    }

#ifdef HAVE_SSE3
    invert = 1;
#endif

    if ((N & (N - 1)) ? ffts_generate_tables_real(p->A, p->B, N, sign, invert) :
                        ffts_generate_table_1d_real_32f(p, sign, invert)) {
        goto cleanup;
    }
#endif

    return p;

cleanup:
    ffts_free_1d_real(p);
    return NULL;
}