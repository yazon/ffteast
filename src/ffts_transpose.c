/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */

/*

This file is part of FFTS -- The Fastest Fourier Transform in the South

Copyright (c) 2016, Jukka Ojanen <jukka.ojanen@kolumbus.fi>
Copyright (c) 2012, Anthony M. Blake <amb@anthonix.com>
Copyright (c) 2012, The University of Waikato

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

#include "ffts_transpose.h"
#include "ffts_internal.h"

#if defined(HAVE_NEON) && defined(__arm__)
#include "neon.h"
#include <arm_neon.h>
#elif HAVE_SSE2
#include <emmintrin.h>
#endif

#define TSIZE 8

#if defined(HAVE_NEON) && defined(__aarch64__)
/* The AArch64 AdvSIMD form of the transpose: out[i*out_stride + j] = in[j*in_stride + i] for 0 <= i < w and
 * 0 <= j < h, in 64-bit words (one complex float each), for any w, h >= 1, in_stride >= w and out_stride >= h. The
 * words between the rows are neither read nor written. Only moves: every output word is one load and one store of an
 * input word, so its bits are the input's, whatever the FPCR. No alignment is assumed: ldr q and stp q take any
 * address in normal memory while alignment checking is off, as Linux and Android run user code. in and out must not
 * overlap (no caller passes overlapping buffers).
 * The input rows j ... j + 7 go in blocks of two columns i, i + 1: eight ldr q, one per row, then an add steps p to
 * the next pair (on some cores faster than a post-index load of row 0), zip1 and zip2 .2d pair the lanes of rows 2r
 * and 2r + 1, and two stp q per output row write the words j ... j + 7 of output rows i and i + 1. The output rows
 * are out_stride words apart, so their pointers step by a register. One asm block per block, so every compiler emits
 * the same body; it uses only the caller-saved v0-v7 and v16-v23, all clobbered. The last column of an odd w and the
 * last h mod 8 rows are copied word by word. */
void
ffts_transpose_a64(const uint64_t *in, size_t in_stride, uint64_t *out, size_t out_stride, int w, int h)
{
    const size_t r1 = in_stride * 8, r2 = 2 * r1, r3 = 3 * r1, r4 = 4 * r1, r5 = 5 * r1, r6 = 6 * r1, r7 = 7 * r1;
    const size_t os = out_stride * 16;      /* two output rows, in bytes */
    const size_t np = (size_t) (w >> 1);    /* pairs of columns */
    int i, j, k;

    for (j = 0; j + 8 <= h; j += 8) {
        const uint64_t *p = in + j * in_stride;
        uint64_t *o0 = out + j, *o1 = out + out_stride + j;
        size_t c;
        for (c = np; c; c--) {
            __asm__ __volatile__ (
                "ldr  q0, [%[p]]\n\t"
                "ldr  q1, [%[p], %[r1]]\n\t"
                "ldr  q2, [%[p], %[r2]]\n\t"
                "ldr  q3, [%[p], %[r3]]\n\t"
                "ldr  q4, [%[p], %[r4]]\n\t"
                "ldr  q5, [%[p], %[r5]]\n\t"
                "ldr  q6, [%[p], %[r6]]\n\t"
                "ldr  q7, [%[p], %[r7]]\n\t"
                "add  %[p], %[p], #16\n\t"
                "zip1 v16.2d, v0.2d, v1.2d\n\t"
                "zip1 v17.2d, v2.2d, v3.2d\n\t"
                "zip1 v18.2d, v4.2d, v5.2d\n\t"
                "zip1 v19.2d, v6.2d, v7.2d\n\t"
                "zip2 v20.2d, v0.2d, v1.2d\n\t"
                "zip2 v21.2d, v2.2d, v3.2d\n\t"
                "zip2 v22.2d, v4.2d, v5.2d\n\t"
                "zip2 v23.2d, v6.2d, v7.2d\n\t"
                "stp  q16, q17, [%[o0]]\n\t"
                "stp  q18, q19, [%[o0], #32]\n\t"
                "stp  q20, q21, [%[o1]]\n\t"
                "stp  q22, q23, [%[o1], #32]\n\t"
                "add  %[o0], %[o0], %[os]\n\t"
                "add  %[o1], %[o1], %[os]\n\t"
                : [p] "+r" (p), [o0] "+r" (o0), [o1] "+r" (o1)
                : [r1] "r" (r1), [r2] "r" (r2), [r3] "r" (r3), [r4] "r" (r4), [r5] "r" (r5), [r6] "r" (r6),
                  [r7] "r" (r7), [os] "r" (os)
                : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
        }
        if (w & 1) {
            /* the last column of an odd w: here p = in + j*in_stride + w - 1 and o0 = out + (w - 1)*out_stride + j */
            for (k = 0; k < 8; k++) {
                o0[k] = p[k * in_stride];
            }
        }
    }

    /* the last h mod 8 input rows, every column */
    for (; j < h; j++) {
        const uint64_t *row = in + j * in_stride;
        for (i = 0; i < w; i++) {
            out[i * out_stride + j] = row[i];
        }
    }
}
#endif

#if !defined(HAVE_NEON) && defined(HAVE_SSE2)
/* moves blocks of 8 x 8 only: w and h must be multiples of 8. The buffers need no alignment. */
static void
ffts_transpose_sse2(uint64_t *in, uint64_t *out, int w, int h)
{
    uint64_t FFTS_ALIGN(64) tmp[TSIZE*TSIZE];
    int tx, ty;
    /* int x; */
    int y;
    int tw = w / TSIZE;
    int th = h / TSIZE;

    for (ty = 0; ty < th; ty++) {
        for (tx = 0; tx < tw; tx++) {
            uint64_t *ip0 = in + w*TSIZE*ty + tx * TSIZE;
            uint64_t *op0 = tmp; /* out + h*TSIZE*tx + ty*TSIZE; */

            /* copy/transpose to tmp */
            for (y = 0; y < TSIZE; y += 2) {
                /* for (x=0;x<TSIZE;x+=2) {
                   op[x*TSIZE] = ip[x];
                */
                __m128d q0 = _mm_loadu_pd((double*)(ip0 + 0*w));
                __m128d q1 = _mm_loadu_pd((double*)(ip0 + 1*w));
                __m128d q2 = _mm_loadu_pd((double*)(ip0 + 2*w));
                __m128d q3 = _mm_loadu_pd((double*)(ip0 + 3*w));
                __m128d q4 = _mm_loadu_pd((double*)(ip0 + 4*w));
                __m128d q5 = _mm_loadu_pd((double*)(ip0 + 5*w));
                __m128d q6 = _mm_loadu_pd((double*)(ip0 + 6*w));
                __m128d q7 = _mm_loadu_pd((double*)(ip0 + 7*w));

                __m128d t0 = _mm_shuffle_pd(q0, q1, _MM_SHUFFLE2(0, 0));
                __m128d t1 = _mm_shuffle_pd(q0, q1, _MM_SHUFFLE2(1, 1));
                __m128d t2 = _mm_shuffle_pd(q2, q3, _MM_SHUFFLE2(0, 0));
                __m128d t3 = _mm_shuffle_pd(q2, q3, _MM_SHUFFLE2(1, 1));
                __m128d t4 = _mm_shuffle_pd(q4, q5, _MM_SHUFFLE2(0, 0));
                __m128d t5 = _mm_shuffle_pd(q4, q5, _MM_SHUFFLE2(1, 1));
                __m128d t6 = _mm_shuffle_pd(q6, q7, _MM_SHUFFLE2(0, 0));
                __m128d t7 = _mm_shuffle_pd(q6, q7, _MM_SHUFFLE2(1, 1));

                ip0 += 2;
                /* _mm_store_pd((double *)(op0 + y*h + x), t0);
                   _mm_store_pd((double *)(op0 + y*h + x + h), t1);
                   */

                _mm_store_pd((double*)(op0 + 0        ), t0);
                _mm_store_pd((double*)(op0 + 0 + TSIZE), t1);
                _mm_store_pd((double*)(op0 + 2        ), t2);
                _mm_store_pd((double*)(op0 + 2 + TSIZE), t3);
                _mm_store_pd((double*)(op0 + 4        ), t4);
                _mm_store_pd((double*)(op0 + 4 + TSIZE), t5);
                _mm_store_pd((double*)(op0 + 6        ), t6);
                _mm_store_pd((double*)(op0 + 6 + TSIZE), t7);
                /* } */

                op0 += 2*TSIZE;
            }

            op0 = out + h*tx*TSIZE + ty*TSIZE;
            ip0 = tmp;
            for (y = 0; y < TSIZE; y += 1) {
                /* memcpy(op0, ip0, TSIZE * sizeof(*ip0)); */

                __m128d q0 = _mm_load_pd((double*)(ip0 + 0));
                __m128d q1 = _mm_load_pd((double*)(ip0 + 2));
                __m128d q2 = _mm_load_pd((double*)(ip0 + 4));
                __m128d q3 = _mm_load_pd((double*)(ip0 + 6));

                _mm_storeu_pd((double*)(op0 + 0), q0);
                _mm_storeu_pd((double*)(op0 + 2), q1);
                _mm_storeu_pd((double*)(op0 + 4), q2);
                _mm_storeu_pd((double*)(op0 + 6), q3);

                op0 += h;
                ip0 += TSIZE;
            }
        }
    }
}
#endif

void
ffts_transpose(uint64_t *in, uint64_t *out, int w, int h)
{
#if defined(HAVE_NEON) && defined(__arm__)
    /* the SIMD code moves blocks of 8 x 8 only; the code at the end takes the other shapes */
    if (!(w % 8) && !(h % 8)) {
        neon_transpose8(in, out, w, h);
        return;
    }
#elif !defined(HAVE_NEON) && defined(HAVE_SSE2)
    if (!(w % TSIZE) && !(h % TSIZE)) {
        ffts_transpose_sse2(in, out, w, h);
        return;
    }
#endif
#if defined(HAVE_NEON) && defined(__aarch64__)
    ffts_transpose_a64(in, w, out, h, w, h);
#else
    const int bw = 1;
    const int bh = 8;
    int i = 0, j = 0;

    for (; i <= h - bh; i += bh) {
        for (j = 0; j <= w - bw; j += bw) {
            uint64_t const *ib = &in[w*i + j];
            uint64_t *ob = &out[h*j + i];

            uint64_t s_0_0 = ib[0*w + 0];
            uint64_t s_1_0 = ib[1*w + 0];
            uint64_t s_2_0 = ib[2*w + 0];
            uint64_t s_3_0 = ib[3*w + 0];
            uint64_t s_4_0 = ib[4*w + 0];
            uint64_t s_5_0 = ib[5*w + 0];
            uint64_t s_6_0 = ib[6*w + 0];
            uint64_t s_7_0 = ib[7*w + 0];

            ob[0*h + 0] = s_0_0;
            ob[0*h + 1] = s_1_0;
            ob[0*h + 2] = s_2_0;
            ob[0*h + 3] = s_3_0;
            ob[0*h + 4] = s_4_0;
            ob[0*h + 5] = s_5_0;
            ob[0*h + 6] = s_6_0;
            ob[0*h + 7] = s_7_0;
        }
    }

    if (i < h) {
        int i1;

        for (i1 = 0; i1 < w; i1++) {
            for (j = i; j < h; j++) {
                out[i1*h + j] = in[j*w + i1];
            }
        }
    }

    if (j < w) {
        int j1;

        for (i = j; i < w; i++) {
            for (j1 = 0; j1 < h; j1++) {
                out[i*h + j1] = in[j1*w + i];
            }
        }
    }
#endif
}