/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */

/*

This file is part of FFTS -- The Fastest Fourier Transform in the South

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

#include "ffts_real_nd.h"
#include "ffts_real.h"
#include "ffts_internal.h"
#include "ffts_small.h"
#include "ffts_transpose.h"

#include <string.h>

static void
ffts_free_nd_real(ffts_plan_t *p)
{
    if (p->plans) {
        int i, j;

        /* two dimensions can share a plan: free it at its last place in the list. The sizes do not tell which plans are
         * shared, because the constructor changes them. */
        for (i = 0; i < p->rank; i++) {
            for (j = i + 1; j < p->rank; j++) {
                if (p->plans[i] == p->plans[j]) {
                    break;
                }
            }

            if (j == p->rank && p->plans[i]) {
                ffts_free(p->plans[i]);
            }
        }

        free(p->plans);
    }

    if (p->buf) {
        ffts_aligned_free(p->buf);
    }

    if (p->Ns) {
        free(p->Ns);
    }

    if (p->Ms) {
        free(p->Ms);
    }

    free(p);
}

static void
ffts_execute_nd_real(ffts_plan_t *p, const void *in, void *out)
{
    const size_t Ms0 = p->Ms[0];
    const size_t Ns0 = p->Ns[0];

    uint32_t *din = (uint32_t*) in;
    uint64_t *buf = p->buf;
    uint64_t *dout = (uint64_t*) out;

    ffts_plan_t *plan;
    int i;
    size_t j;

    plan = p->plans[0];
    for (j = 0; j < Ns0; j++) {
        plan->transform(plan, din + (j * Ms0), buf + (j * (Ms0 / 2 + 1)));
    }

    ffts_transpose(buf, dout, Ms0 / 2 + 1, Ns0);

    for (i = 1; i < p->rank; i++) {
        const size_t Ms = p->Ms[i];
        const size_t Ns = p->Ns[i];

        plan = p->plans[i];

        for (j = 0; j < Ns; j++) {
            plan->transform(plan, dout + (j * Ms), buf + (j * Ms));
        }

        ffts_transpose(buf, dout, Ms, Ns);
    }
}

static void
ffts_execute_nd_real_inv(ffts_plan_t *p, const void *in, void *out)
{
    const size_t Ms0 = p->Ms[0];
    const size_t Ms1 = p->Ms[1];
    const size_t Ns0 = p->Ns[0];
    const size_t Ns1 = p->Ns[1];

    uint64_t *din = (uint64_t*) in;
    uint64_t *buf = p->buf;
    uint64_t *buf2;
    float    *doutr = (float*) out;

    ffts_plan_t *plan;
    size_t vol;

    int i;
    size_t j;

    vol = p->Ns[0];
    for (i = 1; i < p->rank; i++) {
        vol *= p->Ns[i];
    }

    buf2 = buf + vol;

    ffts_transpose(din, buf, Ms0, Ns0);

    plan = p->plans[0];
    for (j = 0; j < Ms0; j++) {
        plan->transform(plan, buf + (j * Ns0), buf2 + (j * Ns0));
    }

    ffts_transpose(buf2, buf, Ns0, Ms0);

    plan = p->plans[1];
    for (j = 0; j < Ms1; j++) {
        plan->transform(plan, buf + (j * Ms0), &doutr[j * Ns1]);
    }
}

#if defined(HAVE_NEON) && defined(__aarch64__)
/* The forward transform with the columns in batches, as in ffts_execute_2d_columns of src/ffts_nd.c. The 1-D transforms
 * are the same and get the same inputs, so the results are the same bits. h rows of w real values have m = w/2 + 1
 * complex columns. The real output of the inverse transform has no room for its columns, so it is not done in batches. */
#define FFTS_REAL_ND_COLUMNS

/* the smallest h * m that is done this way */
#ifndef FFTS_REAL_ND_COLUMNS_MIN
#define FFTS_REAL_ND_COLUMNS_MIN ((size_t) 1 << 17)
#endif

/* the largest h / m that is done this way: long columns make large batches */
#ifndef FFTS_REAL_ND_COLUMNS_RATIO
#define FFTS_REAL_ND_COLUMNS_RATIO 8
#endif

/* columns in a batch; the last one can have fewer */
#define FFTS_REAL_ND_BATCH 8

/* The rows go straight to the output, and its columns through two small parts of p->buf. */
static void
ffts_execute_2d_real_columns(ffts_plan_t *p, const void *in, void *out)
{
    const size_t w = p->Ms[0];
    const size_t h = p->Ns[0];
    const size_t m = p->Ns[1];

    const float *din = (const float*) in;
    uint64_t *dout = (uint64_t*) out;

    ffts_plan_t *plan;
    size_t j;

    /* The rows may go to the output only if it has no byte in common with the input. ffts_execute_nd_real reads all of
     * the input before it writes to the output. */
    const uintptr_t in_begin  = (uintptr_t) in;
    const uintptr_t out_begin = (uintptr_t) out;

    if (in_begin + h * w * sizeof(float) > out_begin && out_begin + h * m * sizeof(uint64_t) > in_begin) {
        ffts_execute_nd_real(p, in, out);
        return;
    }

    plan = p->plans[0];
    for (j = 0; j < h; j++) {
        plan->transform(plan, din + (j * w), dout + (j * m));
    }

    ffts_nd_columns(p->plans[1], dout, m, h, FFTS_REAL_ND_BATCH, p->buf);
}

/* The transforms with columns of 32 or 64 values, which src/ffts_small.c does four at a time without a transpose, as in
 * ffts_execute_2d_four of src/ffts_nd.c, with the same bits as in the functions above. The largest number m of columns: */
#ifndef FFTS_REAL_ND_FOUR_MAX
#define FFTS_REAL_ND_FOUR_MAX ((size_t) 4097)
#endif

/* but from FFTS_REAL_ND_FOUR_FAR on no multiple of FFTS_REAL_ND_FOUR_STEP. The rows then lie so far apart, by a multiple of
 * a large power of two, that a column has few sets of the caches. */
#ifndef FFTS_REAL_ND_FOUR_FAR
#define FFTS_REAL_ND_FOUR_FAR ((size_t) 3072)
#endif
#ifndef FFTS_REAL_ND_FOUR_STEP
#define FFTS_REAL_ND_FOUR_STEP 512
#endif

static int
ffts_real_nd_use_four(size_t m)
{
    return m <= FFTS_REAL_ND_FOUR_MAX && (m < FFTS_REAL_ND_FOUR_FAR || m % FFTS_REAL_ND_FOUR_STEP);
}

/* The smallest number of columns for which overlapping buffers are transformed row by row, for the reason that
 * src/ffts_nd.c gives */
#ifndef FFTS_REAL_ND_FOUR_ROW_BY_ROW
#define FFTS_REAL_ND_FOUR_ROW_BY_ROW ((size_t) 512)
#endif

/* The rows go to the output, and then the columns are done there. If the output has a byte in common with the input, which
 * must be read first, the rows go to the buffer of the plan, all of them, and the columns from there to the output, but for
 * long rows and an output that does not begin before the input. These go one by one, the last one first, through the first
 * row of that buffer. The rows of the output are longer than those of the input, so each one then begins at or behind the
 * end of the input rows that are still to be read. If the output begins before the input, no order has this property for
 * every distance. */
static void
ffts_execute_2d_real_four(ffts_plan_t *p, const void *in, void *out)
{
    const size_t w = p->Ms[0];
    const size_t h = p->Ns[0];
    const size_t m = p->Ns[1];

    const size_t in_bytes  = h * w * sizeof(float);
    const size_t out_bytes = h * m * sizeof(uint64_t);

    const float *din = (const float*) in;
    uint64_t *rows = (uint64_t*) out;

    ffts_plan_t *plan = p->plans[0];
    size_t i;

    if ((uintptr_t) in + in_bytes > (uintptr_t) out && (uintptr_t) out + out_bytes > (uintptr_t) in) {
        if (m >= FFTS_REAL_ND_FOUR_ROW_BY_ROW && (uintptr_t) out >= (uintptr_t) in) {
            for (i = h; i-- > 0; ) {
                plan->transform(plan, din + (i * w), p->buf);
                memcpy(rows + (i * m), p->buf, m * sizeof(uint64_t));
            }

            ffts_small_columns(p->plans[1], out, out, m);
            return;
        }

        rows = p->buf;
    }

    for (i = 0; i < h; i++) {
        plan->transform(plan, din + (i * w), rows + (i * m));
    }

    ffts_small_columns(p->plans[1], rows, out, m);
}

/* The columns come first and go to the buffer of the plan. So the input is only read, and all of it before the first row
 * is written, whatever the two have in common. */
static void
ffts_execute_2d_real_four_inv(ffts_plan_t *p, const void *in, void *out)
{
    const size_t w = p->Ns[1];
    const size_t h = p->Ns[0];
    const size_t m = p->Ms[0];

    const uint64_t *rows = p->buf;
    float *dout = (float*) out;

    ffts_plan_t *plan = p->plans[1];
    size_t i;

    ffts_small_columns(p->plans[0], in, p->buf, m);

    for (i = 0; i < h; i++) {
        plan->transform(plan, rows + (i * m), dout + (i * w));
    }
}
#endif

FFTS_API ffts_plan_t*
ffts_init_nd_real(int rank, size_t *Ns, int sign)
{
    int i;
    size_t vol = 1;
    size_t bufsize;
    ffts_plan_t *p;

    /* the transforms below are right for rank 2 only: rank 3 and more write past the output buffer, and rank 1 reads
     * past Ms and Ns. A size of 0 would divide by zero. ffts_init_1d_real checks the last size. */
    if (rank != 2 || !Ns[0] || !Ns[1]) {
        LOG("real multi-dimensional FFTs must have rank 2 and sizes greater than 0");
        return NULL;
    }

    if (Ns[0] > FFTS_MAX_VOLUME / Ns[1]) {
        LOG("FFT size is too large");
        return NULL;
    }

    p = (ffts_plan_t*) calloc(1, sizeof(*p));
    if (!p) {
        return NULL;
    }

    if (sign < 0) {
        p->transform = &ffts_execute_nd_real;
    } else {
        p->transform = &ffts_execute_nd_real_inv;
    }

    p->destroy = &ffts_free_nd_real;
    p->rank    = rank;

    p->Ms = (size_t*) malloc(rank * sizeof(*p->Ms));
    if (!p->Ms) {
        goto cleanup;
    }

    p->Ns = (size_t*) malloc(rank * sizeof(*p->Ns));
    if (!p->Ns) {
        goto cleanup;
    }

    for (i = 0; i < rank; i++) {
        p->Ns[i] = Ns[i];
        vol *= Ns[i];
    }

    /* there is probably a prettier way of doing this, but it works.. */
    if (sign < 0) {
        bufsize = 2 * vol;
    } else {
        bufsize = 2 * (Ns[0] * ((vol / Ns[0]) / 2 + 1) + vol);
    }

    p->buf = ffts_aligned_malloc(bufsize * sizeof(float));
    if (!p->buf) {
        goto cleanup;
    }

    p->plans = (ffts_plan_t**) calloc(rank, sizeof(*p->plans));
    if (!p->plans) {
        goto cleanup;
    }

    for (i = 0; i < rank; i++) {
        int k;

        p->Ms[i] = vol / p->Ns[i];

        if (sign < 0) {
            if (!i) {
                p->plans[i] = ffts_init_1d_real(p->Ms[i], sign);
            } else {
                for (k = 1; k < i; k++) {
                    if (p->Ms[k] == p->Ms[i]) {
                        p->plans[i] = p->plans[k];
                        break;
                    }
                }

                if (!p->plans[i]) {
                    p->plans[i] = ffts_init_1d(p->Ms[i], sign);
                    p->Ns[i] = p->Ns[i] / 2 + 1;
                }
            }
        } else {
            if (i == rank - 1) {
                p->plans[i] = ffts_init_1d_real(p->Ns[i], sign);
            } else {
                for (k = 0; k < i; k++) {
                    if (p->Ns[k] == p->Ns[i]) {
                        p->plans[i] = p->plans[k];
                        break;
                    }
                }

                if (!p->plans[i]) {
                    p->plans[i] = ffts_init_1d(p->Ns[i], sign);
                    p->Ms[i] = p->Ms[i] / 2 + 1;
                }
            }
        }

        if (!p->plans[i]) {
            goto cleanup;
        }
    }

#ifdef FFTS_REAL_ND_COLUMNS
    if (sign < 0 && Ns[0] <= FFTS_REAL_ND_COLUMNS_RATIO * (Ns[1] / 2 + 1) &&
        ffts_nd_use_columns(Ns[1] / 2 + 1, Ns[0], FFTS_REAL_ND_BATCH, FFTS_REAL_ND_COLUMNS_MIN)) {
        p->transform = &ffts_execute_2d_real_columns;
    }

    /* the plan of the columns is the second one in the forward transform and the first one in the inverse */
    if (ffts_real_nd_use_four(Ns[1] / 2 + 1) && ffts_small_has_columns(p->plans[sign < 0])) {
        p->transform = (sign < 0) ? &ffts_execute_2d_real_four : &ffts_execute_2d_real_four_inv;
    }
#endif

    return p;

cleanup:
    ffts_free_nd_real(p);
    return NULL;
}

FFTS_API ffts_plan_t*
ffts_init_2d_real(size_t N1, size_t N2, int sign)
{
    size_t Ns[2];

    Ns[0] = N1;
    Ns[1] = N2;
    return ffts_init_nd_real(2, Ns, sign);
}
