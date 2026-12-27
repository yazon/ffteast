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

#include "ffts_nd.h"
#include "ffts_internal.h"
#include "ffts_small.h"
#include "ffts_transpose.h"

#include <string.h>

static void
ffts_free_nd(ffts_plan_t *p)
{
    if (p->plans) {
        int i, j;

        for (i = 0; i < p->rank; i++) {
            ffts_plan_t *plan = p->plans[i];

            if (plan) {
                for (j = 0; j < i; j++) {
                    if (p->Ns[i] == p->Ns[j]) {
                        plan = NULL;
                        break;
                    }
                }

                if (plan) {
                    ffts_free(plan);
                }
            }
        }

        free(p->plans);
    }

    if (p->Ns) {
        free(p->Ns);
    }

    if (p->Ms) {
        free(p->Ms);
    }

    if (p->buf) {
        ffts_aligned_free(p->buf);
    }

    free(p);
}

static void
ffts_execute_nd(ffts_plan_t *p, const void *in, void *out)
{
    uint64_t *din = (uint64_t*) in;
    uint64_t *buf = p->buf;
    uint64_t *dout = (uint64_t*) out;

    ffts_plan_t *plan;
    int i;
    size_t j;

    plan = p->plans[0];
    for (j = 0; j < p->Ms[0]; j++) {
        plan->transform(plan, din + (j * p->Ns[0]), buf + (j * p->Ns[0]));
    }

    ffts_transpose(buf, dout, p->Ns[0], p->Ms[0]);

    for (i = 1; i < p->rank; i++) {
        plan = p->plans[i];

        for (j = 0; j < p->Ms[i]; j++) {
            plan->transform(plan, dout + (j * p->Ns[i]), buf + (j * p->Ns[i]));
        }

        ffts_transpose(buf, dout, p->Ns[i], p->Ms[i]);
    }
}

#if defined(HAVE_NEON) && defined(__aarch64__)
/* A complex 2-D transform in batches of columns. The rows go straight to the output. Then the columns, a batch at a
 * time, go to a small buffer, one after the other, are transformed into a second small buffer and return to their
 * place. So the data pass through the caches twice, not four times as in ffts_execute_nd. The 1-D transforms are the
 * same and get the same inputs, so the results are the same bits. */
#define FFTS_ND_COLUMNS

/* The smallest product of the two sizes that is done this way if the rows are at least as long as the columns. For
 * longer columns it is eight times as much: their batches are large, and the smaller transforms do not gain. */
#ifndef FFTS_ND_COLUMNS_MIN
#define FFTS_ND_COLUMNS_MIN ((size_t) 1 << 14)
#endif

/* columns in a batch; the last one can have fewer */
#define FFTS_ND_BATCH 16

/* The two small buffers are parts of the buffer of the plan. All distances are in 64-bit words, and even, so that every
 * column keeps the alignment of the first one to 16 bytes.
 *
 * Between two columns of length h: not a power of two, because such columns would share the same sets of the caches. */
static FFTS_INLINE size_t
ffts_nd_column_stride(size_t h)
{
    return (h + 8 + 1) & ~(size_t) 1;
}

/* Between the two buffers: the first one, rounded up to 4 KiB, and 2112 bytes, so that a column and its transform do
 * not start in the same sets. */
static FFTS_INLINE size_t
ffts_nd_second_buffer(size_t h, size_t batch)
{
    return ((batch * ffts_nd_column_stride(h) + 511) & ~(size_t) 511) + 264;
}

/* w columns of length h: at least min values, and the two small buffers for batch columns fit into w * h words */
int
ffts_nd_use_columns(size_t w, size_t h, size_t batch, size_t min)
{
    return w * h >= min &&
        ffts_nd_second_buffer(h, batch) + batch * ffts_nd_column_stride(h) <= w * h;
}

/* The columns of data, h rows of w values, go through plan, batch columns at a time. buf1 has w * h words, aligned to
 * 16 bytes, for the two small buffers. */
void
ffts_nd_columns(ffts_plan_t *plan, uint64_t *data, size_t w, size_t h, size_t batch, uint64_t *buf1)
{
    const size_t stride = ffts_nd_column_stride(h);
    uint64_t *buf2 = buf1 + ffts_nd_second_buffer(h, batch);
    size_t i, j;

    for (i = 0; i < w; i += batch) {
        const size_t n = (w - i < batch) ? w - i : batch;

        ffts_transpose_a64(data + i, w, buf1, stride, n, h);

        for (j = 0; j < n; j++) {
            plan->transform(plan, buf1 + (j * stride), buf2 + (j * stride));
        }

        ffts_transpose_a64(buf2, stride, data + i, w, h, n);
    }
}

static void
ffts_execute_2d_columns(ffts_plan_t *p, const void *in, void *out)
{
    const size_t w = p->Ns[0];
    const size_t h = p->Ms[0];
    const size_t bytes = w * h * sizeof(uint64_t);

    const uint64_t *din = (const uint64_t*) in;
    uint64_t *dout = (uint64_t*) out;

    ffts_plan_t *plan;
    size_t j;

    /* The rows may go to the output only if it has no byte in common with the input. ffts_execute_nd reads all of the
     * input before it writes to the output. */
    const uintptr_t in_begin  = (uintptr_t) in;
    const uintptr_t out_begin = (uintptr_t) out;

    if (in_begin + bytes > out_begin && out_begin + bytes > in_begin) {
        ffts_execute_nd(p, in, out);
        return;
    }

    plan = p->plans[0];
    for (j = 0; j < h; j++) {
        plan->transform(plan, din + (j * w), dout + (j * w));
    }

    ffts_nd_columns(p->plans[1], dout, w, h, FFTS_ND_BATCH, p->buf);
}

/* Columns of 32 or 64 values are done in place, four at a time, by src/ffts_small.c if there are fewer than this. With
 * longer rows a column would lie in few sets of the caches where their length is a large power of two. */
#ifndef FFTS_ND_FOUR_LIMIT
#define FFTS_ND_FOUR_LIMIT ((size_t) 3072)
#endif

/* The smallest number of columns for which overlapping buffers are transformed row by row. With longer rows the columns
 * should not go from one matrix to another: the rows of both could lie in the same sets of the caches. */
#ifndef FFTS_ND_FOUR_ROW_BY_ROW
#define FFTS_ND_FOUR_ROW_BY_ROW ((size_t) 512)
#endif

/* A complex 2-D transform with such columns: the rows go to the output, and then the columns are done there. No transpose,
 * and the same bits as in ffts_execute_nd. If the output has a byte in common with the input, which must be read first,
 * short rows go to the buffer of the plan, all of them, and the columns from there to the output. A long row goes through
 * the first row of that buffer. The rows of the input and the output have the same length, so no row is written over one
 * that is still to be read if the first one comes first or, where the output begins after the input, the last one. */
static void
ffts_execute_2d_four(ffts_plan_t *p, const void *in, void *out)
{
    const size_t w = p->Ns[0];
    const size_t h = p->Ms[0];
    const size_t bytes = w * h * sizeof(uint64_t);

    const uint64_t *din = (const uint64_t*) in;
    uint64_t *rows = (uint64_t*) out;

    ffts_plan_t *plan = p->plans[0];
    size_t i;

    if ((uintptr_t) in + bytes > (uintptr_t) out && (uintptr_t) out + bytes > (uintptr_t) in) {
        if (w >= FFTS_ND_FOUR_ROW_BY_ROW) {
            for (i = 0; i < h; i++) {
                const size_t row = ((uintptr_t) out > (uintptr_t) in) ? h - 1 - i : i;

                plan->transform(plan, din + (row * w), p->buf);
                memcpy(rows + (row * w), p->buf, w * sizeof(uint64_t));
            }

            ffts_small_columns(p->plans[1], out, out, w);
            return;
        }

        rows = p->buf;
    }

    for (i = 0; i < h; i++) {
        plan->transform(plan, din + (i * w), rows + (i * w));
    }

    ffts_small_columns(p->plans[1], rows, out, w);
}
#endif

FFTS_API ffts_plan_t*
ffts_init_nd(int rank, size_t *Ns, int sign)
{
    ffts_plan_t *p;
    size_t vol = 1;
    int i, j;

    if (!Ns) {
        return NULL;
    }

    /* a size of 0 would divide by zero, and the product must not wrap around; ffts_init_1d refuses a size of 1 */
    for (i = 0; i < rank; i++) {
        if (!Ns[i] || vol > FFTS_MAX_VOLUME / Ns[i]) {
            return NULL;
        }

        vol *= Ns[i];
    }

    if (rank < 1) {
        return NULL;
    }

    if (rank == 1) {
         return ffts_init_1d(Ns[0], sign);
    }

    p = calloc(1, sizeof(*p));
    if (!p) {
        return NULL;
    }

    p->transform = &ffts_execute_nd;
    p->destroy   = &ffts_free_nd;
    p->rank      = rank;

    p->Ms = malloc(rank * sizeof(*p->Ms));
    if (!p->Ms) {
        goto cleanup;
    }

    p->Ns = malloc(rank * sizeof(*p->Ns));
    if (!p->Ns) {
        goto cleanup;
    }

    /* reverse the order */
    for (i = 0; i < rank; i++) {
        p->Ns[i] = Ns[rank - i - 1];
    }

    p->buf = ffts_aligned_malloc(2 * vol * sizeof(float));
    if (!p->buf) {
        goto cleanup;
    }

    p->plans = calloc(rank, sizeof(*p->plans));
    if (!p->plans) {
        goto cleanup;
    }

    for (i = 0; i < rank; i++) {
        p->Ms[i] = vol / p->Ns[i];

        for (j = 0; j < i; j++) {
            if (p->Ns[i] == p->Ns[j]) {
                p->plans[i] = p->plans[j];
                break;
            }
        }

        if (!p->plans[i]) {
            p->plans[i] = ffts_init_1d(p->Ns[i], sign);
            if (!p->plans[i]) {
                goto cleanup;
            }
        }
    }

#ifdef FFTS_ND_COLUMNS
    if (rank == 2 && ffts_nd_use_columns(p->Ns[0], p->Ms[0], FFTS_ND_BATCH,
                                         p->Ns[0] >= p->Ms[0] ? FFTS_ND_COLUMNS_MIN : 8 * FFTS_ND_COLUMNS_MIN)) {
        p->transform = &ffts_execute_2d_columns;
    }

    if (rank == 2 && p->Ns[0] < FFTS_ND_FOUR_LIMIT && ffts_small_has_columns(p->plans[1])) {
        p->transform = &ffts_execute_2d_four;
    }
#endif

    return p;

cleanup:
    ffts_free_nd(p);
    return NULL;
}

FFTS_API ffts_plan_t*
ffts_init_2d(size_t N1, size_t N2, int sign)
{
    size_t Ns[2];

    Ns[0] = N1; /* x */
    Ns[1] = N2; /* y */
    return ffts_init_nd(2, Ns, sign);
}
