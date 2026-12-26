/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */

/*
 * This file is part of FFTS -- The Fastest Fourier Transform in the South
 *
 * Copyright (c) 2013, Michael Zucchi <notzed@gmail.com>
 *
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above copyright
 *     notice, this list of conditions and the following disclaimer in the
 *     documentation and/or other materials provided with the distribution.
 *   * Neither the name of the organization nor the
 *     names of its contributors may be used to endorse or promote products
 *     derived from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL ANTHONY M. BLAKE BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
/* ffts_jni.c -- the native methods of java/src/nz/ac/waikato/ffts/FFTS.java.
 *
 * Java holds the number of a plan, never a pointer: every call looks the plan up in the table, so a closed or invented
 * number gives an exception. The Java class checks its parameters; the checks are repeated here, where a mistake would
 * write outside a buffer.
 *
 * Locks: table_lock guards the table, the user counts and the closed flags; the lock of a plan is held while it runs, so
 * plans run in parallel, each of them once at a time. A plan that is freed while it runs is destroyed by its last user. */

#include <jni.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ffts.h"

#define MAX_RANK 32

/* the largest size of one dimension (FFTS_MAX_N of src/ffts_internal.h) */
#define MAX_SIZE ((jlong) 1 << (sizeof(size_t) > 4 ? 28 : 26))

struct plan {
    jlong handle;
    jlong in_floats, out_floats;
    ffts_plan_t *fft;
    float *in, *out;            /* aligned copies of the caller's data */
    int users, closed;
    pthread_mutex_t lock;
    struct plan *next;
};

static pthread_mutex_t table_lock = PTHREAD_MUTEX_INITIALIZER;
static struct plan *table;
static jlong last_handle;

static void
throw_new(JNIEnv *env, const char *type, const char *message)
{
    jclass c;

    if ((*env)->ExceptionCheck(env)) {
        return;
    }

    c = (*env)->FindClass(env, type);
    if (c) {
        (*env)->ThrowNew(env, c, message);
        (*env)->DeleteLocalRef(env, c);
    }
}

#define ILLEGAL_ARGUMENT(env, message) throw_new(env, "java/lang/IllegalArgumentException", message)
#define OUT_OF_MEMORY(env) throw_new(env, "java/lang/OutOfMemoryError", "No memory for the transform plan")
#define CLOSED(env) throw_new(env, "java/lang/IllegalStateException", "The plan is closed")

static void
destroy(struct plan *p)
{
    ffts_free(p->fft);
    free(p->out);
    free(p->in);
    pthread_mutex_destroy(&p->lock);
    free(p);
}

/* Bluestein's algorithm needs a transform of up to four times the size, so that a size which uses it can be half as large.
 * The others are 2^a and 2^a * 3^b * 5^c with a >= 2 (ffts_mixed_supports of src/ffts_mixed.c). */
static int
too_large(jlong n)
{
    if (n <= MAX_SIZE / 2) {
        return 0;
    }

    if (n > MAX_SIZE || n % 4) {
        return 1;
    }

    while (n % 2 == 0) {
        n /= 2;
    }

    while (n % 3 == 0) {
        n /= 3;
    }

    while (n % 5 == 0) {
        n /= 5;
    }

    return n != 1;
}

static float*
aligned_floats(jlong n)
{
    void *p;

    if ((uint64_t) n > SIZE_MAX / sizeof(float) || posix_memalign(&p, 64, (size_t) n * sizeof(float))) {
        return NULL;
    }

    return (float*) p;
}

/* the plan of the sizes n[0], ..., n[rank - 1], in the table; 0 and an exception if there is none */
static jlong
create(JNIEnv *env, int real, int rank, const jint *n, jint sign)
{
    size_t sizes[MAX_RANK];
    jlong rows = 1, last;
    struct plan *p;
    int i;

    if (sign != FFTS_FORWARD && sign != FFTS_BACKWARD) {
        ILLEGAL_ARGUMENT(env, "The sign must be FORWARD or BACKWARD");
        return 0;
    }

    if (rank < 1 || rank > (real ? 2 : MAX_RANK)) {
        ILLEGAL_ARGUMENT(env, "This number of dimensions is not supported");
        return 0;
    }

    for (i = 0; i < rank; i++) {
        if (n[i] < 2) {
            ILLEGAL_ARGUMENT(env, "A size must be at least 2");
            return 0;
        }

        if (too_large(real && i == rank - 1 ? n[i] / 2 : n[i])) {
            ILLEGAL_ARGUMENT(env, "A size is larger than the library supports");
            return 0;
        }

        sizes[i] = (size_t) n[i];
        if (i < rank - 1) {
            rows *= n[i];
        }

        /* a Java array holds at most INT32_MAX floats; n[i] fits in 31 bits, so nothing wraps around */
        if (rows > INT32_MAX) {
            ILLEGAL_ARGUMENT(env, "The transform is too large for a Java array");
            return 0;
        }
    }

    last = n[rank - 1];
    if (real && (last < 4 || (last & (last - 1)))) {
        ILLEGAL_ARGUMENT(env, "The last size of a real transform must be a power of two, 4 or greater");
        return 0;
    }

    if (rows * (real ? last + 2 : 2 * last) > INT32_MAX) {
        ILLEGAL_ARGUMENT(env, "The transform is too large for a Java array");
        return 0;
    }

    p = (struct plan*) calloc(1, sizeof(*p));
    if (!p) {
        OUT_OF_MEMORY(env);
        return 0;
    }

    if (pthread_mutex_init(&p->lock, NULL)) {
        free(p);
        OUT_OF_MEMORY(env);
        return 0;
    }

    if (real) {
        p->in_floats = rows * (sign == FFTS_FORWARD ? last : last + 2);
        p->out_floats = rows * (sign == FFTS_FORWARD ? last + 2 : last);
        p->fft = rank == 1 ? ffts_init_1d_real(sizes[0], sign) : ffts_init_nd_real(rank, sizes, sign);
    } else {
        p->in_floats = p->out_floats = rows * 2 * last;
        p->fft = rank == 1 ? ffts_init_1d(sizes[0], sign) : ffts_init_nd(rank, sizes, sign);
    }

    if (p->fft) {
        p->in = aligned_floats(p->in_floats);
        p->out = aligned_floats(p->out_floats);
    }

    if (!p->fft || !p->in || !p->out) {
        destroy(p);
        OUT_OF_MEMORY(env);
        return 0;
    }

    pthread_mutex_lock(&table_lock);
    p->handle = ++last_handle;
    p->next = table;
    table = p;
    pthread_mutex_unlock(&table_lock);
    return p->handle;
}

static jlong
create_nd(JNIEnv *env, int real, jintArray sizes, jint sign)
{
    jint n[MAX_RANK];
    jsize rank;

    if (!sizes) {
        throw_new(env, "java/lang/NullPointerException", "The sizes are required");
        return 0;
    }

    rank = (*env)->GetArrayLength(env, sizes);
    if (rank < 1 || rank > MAX_RANK) {
        ILLEGAL_ARGUMENT(env, "This number of dimensions is not supported");
        return 0;
    }

    (*env)->GetIntArrayRegion(env, sizes, 0, rank, n);
    return (*env)->ExceptionCheck(env) ? 0 : create(env, real, rank, n, sign);
}

/* the plan with this number, locked for one transform; NULL and an exception if it is closed */
static struct plan*
acquire(JNIEnv *env, jlong handle)
{
    struct plan *p;

    pthread_mutex_lock(&table_lock);
    for (p = table; p && p->handle != handle; p = p->next) {
    }
    if (p) {
        p->users++;
    }
    pthread_mutex_unlock(&table_lock);

    if (!p) {
        CLOSED(env);
        return NULL;
    }

    pthread_mutex_lock(&p->lock);
    return p;
}

static void
release(struct plan *p)
{
    int last;

    pthread_mutex_unlock(&p->lock);
    pthread_mutex_lock(&table_lock);
    last = --p->users == 0 && p->closed;
    pthread_mutex_unlock(&table_lock);

    if (last) {
        destroy(p);
    }
}

JNIEXPORT jlong JNICALL
Java_nz_ac_waikato_ffts_FFTS_complex_11d(JNIEnv *env, jclass type, jint n, jint sign)
{
    (void) type;
    return create(env, 0, 1, &n, sign);
}

JNIEXPORT jlong JNICALL
Java_nz_ac_waikato_ffts_FFTS_complex_1nd(JNIEnv *env, jclass type, jintArray sizes, jint sign)
{
    (void) type;
    return create_nd(env, 0, sizes, sign);
}

JNIEXPORT jlong JNICALL
Java_nz_ac_waikato_ffts_FFTS_real_11d(JNIEnv *env, jclass type, jint n, jint sign)
{
    (void) type;
    return create(env, 1, 1, &n, sign);
}

JNIEXPORT jlong JNICALL
Java_nz_ac_waikato_ffts_FFTS_real_1nd(JNIEnv *env, jclass type, jintArray sizes, jint sign)
{
    (void) type;
    return create_nd(env, 1, sizes, sign);
}

static int
outside(jlong length, jlong offset, jlong count)
{
    return offset < 0 || offset > length || length - offset < count;
}

JNIEXPORT void JNICALL
Java_nz_ac_waikato_ffts_FFTS_execute__JJ_3FI_3FI(JNIEnv *env, jclass type, jlong handle, jlong size, jfloatArray src,
                                                 jint soff, jfloatArray dst, jint doff)
{
    struct plan *p;
    (void) type;

    p = acquire(env, handle);
    if (!p) {
        return;
    }

    if (!src || !dst) {
        throw_new(env, "java/lang/NullPointerException", "The input and the output array are required");
    } else if (size != p->in_floats || (*env)->IsSameObject(env, src, dst) ||
               outside((*env)->GetArrayLength(env, src), soff, p->in_floats) ||
               outside((*env)->GetArrayLength(env, dst), doff, p->out_floats)) {
        ILLEGAL_ARGUMENT(env, "The arrays do not fit the transform");
    } else {
        (*env)->GetFloatArrayRegion(env, src, soff, (jsize) p->in_floats, p->in);
        if (!(*env)->ExceptionCheck(env)) {
            ffts_execute(p->fft, p->in, p->out);
            (*env)->SetFloatArrayRegion(env, dst, doff, (jsize) p->out_floats, p->out);
        }
    }

    release(p);
}

JNIEXPORT void JNICALL
Java_nz_ac_waikato_ffts_FFTS_execute__JJLjava_nio_FloatBuffer_2ILjava_nio_FloatBuffer_2I(
    JNIEnv *env, jclass type, jlong handle, jlong size, jobject src, jint soff, jobject dst, jint doff)
{
    struct plan *p;
    float *in, *out;
    (void) type;

    p = acquire(env, handle);
    if (!p) {
        return;
    }

    in = src ? (float*) (*env)->GetDirectBufferAddress(env, src) : NULL;
    out = dst ? (float*) (*env)->GetDirectBufferAddress(env, dst) : NULL;
    if (!in || !out || size != p->in_floats ||
        outside((*env)->GetDirectBufferCapacity(env, src), soff, p->in_floats) ||
        outside((*env)->GetDirectBufferCapacity(env, dst), doff, p->out_floats)) {
        ILLEGAL_ARGUMENT(env, "The buffers do not fit the transform");
    } else {
        const size_t in_bytes = (size_t) p->in_floats * sizeof(float);
        const size_t out_bytes = (size_t) p->out_floats * sizeof(float);
        uintptr_t a, b;

        in += soff;
        out += doff;
        a = (uintptr_t) in;
        b = (uintptr_t) out;
        if (a < b + out_bytes && b < a + in_bytes) {
            ILLEGAL_ARGUMENT(env, "The input and the output buffer overlap");
        } else if ((a | b) % 16) {
            memcpy(p->in, in, in_bytes);
            ffts_execute(p->fft, p->in, p->out);
            memcpy(out, p->out, out_bytes);
        } else {
            ffts_execute(p->fft, in, out);
        }
    }

    release(p);
}

JNIEXPORT void JNICALL
Java_nz_ac_waikato_ffts_FFTS_free(JNIEnv *env, jclass type, jlong handle)
{
    struct plan **link, *p;
    int idle = 0;
    (void) type;

    pthread_mutex_lock(&table_lock);
    for (link = &table; *link && (*link)->handle != handle; link = &(*link)->next) {
    }
    p = *link;
    if (p) {
        *link = p->next;
        p->closed = 1;
        idle = p->users == 0;
    }
    pthread_mutex_unlock(&table_lock);

    if (!p) {
        CLOSED(env);
    } else if (idle) {
        destroy(p);
    }
}
