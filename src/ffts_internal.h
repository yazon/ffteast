/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */

/*

This file is part of FFTS -- The Fastest Fourier Transform in the South

Copyright (c) 2015-2016, Jukka Ojanen <jukka.ojanen@kolumbus.fi>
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

#ifndef FFTS_INTERNAL_H
#define FFTS_INTERNAL_H

#ifdef AUTOTOOLS_BUILD
#include "config.h"
#endif

#include "ffts_attributes.h"
#include "types.h"

#ifdef HAVE_MALLOC_H
#include <malloc.h>
#endif

#ifdef HAVE_MM_ALLOC_H
#include <mm_malloc.h>
#ifndef HAVE__MM_MALLOC
#define HAVE__MM_MALLOC
#endif
#endif

#include <stddef.h>

#ifdef HAVE_STDINT_H
#include <stdint.h>
#endif

#ifdef HAVE_STDLIB_H
#include <stdlib.h>
#endif

#include <stdio.h>

/* Layout of the twiddle table p->ws:
 *   A: the NEON kernels, 32-bit ARM and AArch64
 *   B: portable C (V4SF macros) and SSE */
#if defined(HAVE_NEON) && (defined(__arm__) || defined(__aarch64__))
#define FFTS_LUT_LAYOUT_A 1
#else
#define FFTS_LUT_LAYOUT_B 1
#endif

#if defined(HAVE_DECL_ALIGNED_ALLOC) && !HAVE_DECL_ALIGNED_ALLOC
extern void *aligned_alloc(size_t, size_t);
#endif

#if defined(HAVE_DECL_MEMALIGN) && !HAVE_DECL_MEMALIGN
extern void *memalign(size_t, size_t);
#endif

#if defined(HAVE_DECL_POSIX_MEMALIGN) && !HAVE_DECL_POSIX_MEMALIGN
extern int posix_memalign(void **, size_t, size_t);
#endif

#if defined(HAVE_DECL_VALLOC) && !HAVE_DECL_VALLOC
extern void *valloc(size_t);
#endif

#ifdef _mm_malloc
#ifndef HAVE__MM_MALLOC
#define HAVE__MM_MALLOC
#endif
#endif

#ifdef ENABLE_LOG
#ifdef __ANDROID__
#include <android/log.h>
#define LOG(s) __android_log_print(ANDROID_LOG_ERROR, "FFTS", s)
#else
#define LOG(s) fprintf(stderr, s)
#endif
#else
#define LOG(s)
#endif

struct _ffts_plan_t;
typedef void (*transform_func_t)(struct _ffts_plan_t *p, const void *in, void *out);

/**
 * Contains all the Information need to perform FFT
 *
 *
 * DO NOT CHANGE THE ORDER OF MEMBERS
 * ASSEMBLY CODE USES HARD CODED OFFSETS TO REFERENCE
 * SOME OF THESE VARIABES!!
 */
struct _ffts_plan_t {

    /**
     *
     */
    ptrdiff_t *offsets;

    /**
     * Twiddle factors
     */
    void *ws;

    /**
     * ee - 2 size x  size8
     * oo - 2 x size4 in parallel
     * oe -
     */
    void  *oe_ws, *eo_ws, *ee_ws;

    /**
     * Pointer into an array of precomputed indexes for the input data array
     */
    ptrdiff_t *is;

    /**
     * Twiddle Factor Indexes
     */
    size_t *ws_is;

    /**
     * Size of the loops for the base cases
     */
    size_t i0, i1, n_luts;

    /**
     * Size fo the Transform
     */
    size_t N;
    void *lastlut;

    /**
     * Pointer to the function that will execute the FFT
     */
    transform_func_t transform;

    // multi-dimensional stuff:
    struct _ffts_plan_t **plans;
    int rank;
    size_t *Ns, *Ms;
    void *buf;

    void *transpose_buf;

    /**
     * Pointer to the destroy function
     * to clean up the plan after use
     * (differs for real and multi dimension transforms
     */
    void (*destroy)(struct _ffts_plan_t *);

    /**
     * Coefficiants for the real valued transforms
     */
    float *A, *B;
};

static FFTS_INLINE void*
ffts_aligned_malloc(size_t size)
{
    void *p;

    /* various ways to allocate aligned memory in order of preferance */
#if defined(HAVE_ALIGNED_ALLOC)
    /* The C standard wants a size that is a multiple of the alignment; bionic (API >= 28)
     * returns NULL otherwise. A size that the rounding would wrap around gets NULL. */
    p = (size > (size_t) -1 - 31) ? NULL : aligned_alloc(32, (size + 31) & ~(size_t) 31);
#elif defined(__ICC) || defined(__INTEL_COMPILER) || defined(HAVE__MM_MALLOC)
    p = (void*) _mm_malloc(size, 32);
#elif defined(HAVE_POSIX_MEMALIGN)
    if (posix_memalign(&p, 32, size))
        p = NULL;
#elif defined(HAVE_MEMALIGN)
    p = memalign(32, size);
#elif defined(_MSC_VER) || defined(WIN32)
    p = _aligned_malloc(size, 32);
#elif defined(HAVE_VALLOC)
    p = valloc(size);
#else
    p = malloc(size);
#endif

    return p;
}

static FFTS_INLINE
void ffts_aligned_free(void *p)
{
    /* order must match with ffts_aligned_malloc */
#if defined(HAVE_ALIGNED_ALLOC)
    free(p);
#elif defined(__ICC) || defined(__INTEL_COMPILER) || defined(HAVE__MM_MALLOC)
    _mm_free(p);
#elif defined(HAVE_POSIX_MEMALIGN) || defined(HAVE_MEMALIGN)
    free(p);
#elif defined(_MSC_VER) || defined(WIN32)
    _aligned_free(p);
#else
    /* valloc or malloc */
    free(p);
#endif
}

/* The largest size of one dimension, and twice the largest one of ffts_chirp_z_init. The tables take 24 bytes per point:
 * within this size no computation of an amount of memory wraps around. */
#define FFTS_MAX_N ((size_t) 1 << (sizeof(size_t) > 4 ? 28 : 26))

/* the largest product of the sizes of a multi-dimensional transform, for the same reason: its buffers take 20 bytes per
 * point at most */
#define FFTS_MAX_VOLUME ((size_t) -1 / 32)

#if defined(HAVE_NEON) && defined(__aarch64__)
/* the transpose of src/ffts_transpose.c with separate row strides, in 64-bit words */
void
ffts_transpose_a64(const uint64_t *in, size_t in_stride, uint64_t *out, size_t out_stride, int w, int h);

/* the columns of a 2-D transform in batches, src/ffts_nd.c: whether to do them this way, and the transforms */
int
ffts_nd_use_columns(size_t w, size_t h, size_t batch, size_t min);

void
ffts_nd_columns(struct _ffts_plan_t *plan, uint64_t *data, size_t w, size_t h, size_t batch, uint64_t *buf1);
#endif

#if GCC_VERSION_AT_LEAST(3,3)
#define ffts_ctzl __builtin_ctzl

static FFTS_INLINE size_t
ffts_next_power_of_2(size_t N)
{
    return (size_t) 1 << (8 * sizeof(long) - __builtin_clzl(N));
}
#elif defined(_MSC_VER)
#include <intrin.h>
#ifdef _M_X64
#pragma intrinsic(_BitScanForward64)
static FFTS_INLINE unsigned long
ffts_ctzl(size_t N)
{
    unsigned long count;
    _BitScanForward64((unsigned long*) &count, N);
    return count;
}

#pragma intrinsic(_BitScanReverse64)
static FFTS_INLINE size_t
ffts_next_power_of_2(size_t N)
{
    unsigned long log_2;
    _BitScanReverse64((unsigned long*)&log_2, N);
    return 1ULL << (log_2 + 1);
}
#else
#pragma intrinsic(_BitScanForward)
static FFTS_INLINE unsigned long
ffts_ctzl(size_t N)
{
    unsigned long count;
    _BitScanForward((unsigned long*) &count, N);
    return count;
}

#pragma intrinsic(_BitScanReverse)
static FFTS_INLINE size_t
ffts_next_power_of_2(size_t N)
{
    unsigned long log_2;
    _BitScanReverse((unsigned long*)&log_2, N);
    return 1 << (log_2 + 1);
}
#endif /* _WIN64 */
#endif /* _MSC_VER */

#endif /* FFTS_INTERNAL_H */
