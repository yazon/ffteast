/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* alloc_hooks.c -- the native methods of java/test/FFTSTest.java that let an allocation fail. Test only: linked into a copy of
 * libffts_jni.so with ld --wrap on malloc, calloc, aligned_alloc, posix_memalign and free. */
#include <errno.h>
#include <jni.h>
#include <stdlib.h>

void *__real_malloc(size_t n);
void *__real_calloc(size_t n, size_t m);
void *__real_aligned_alloc(size_t a, size_t n);
int __real_posix_memalign(void **p, size_t a, size_t n);
void __real_free(void *p);

static long left = -1, live;

static int refuse(void)
{
    if (left < 0) return 0;
    if (left == 0) return 1;
    left--;
    return 0;
}

static void *keep(void *p) { if (p) __atomic_add_fetch(&live, 1, __ATOMIC_RELAXED); return p; }
void *__wrap_malloc(size_t n) { return refuse() ? NULL : keep(__real_malloc(n)); }
void *__wrap_calloc(size_t n, size_t m) { return refuse() ? NULL : keep(__real_calloc(n, m)); }
void *__wrap_aligned_alloc(size_t a, size_t n) { return refuse() ? NULL : keep(__real_aligned_alloc(a, n)); }
int __wrap_posix_memalign(void **p, size_t a, size_t n)
{
    int st = refuse() ? ENOMEM : __real_posix_memalign(p, a, n);
    if (!st) keep(*p);
    return st;
}
void __wrap_free(void *p) { if (p) __atomic_sub_fetch(&live, 1, __ATOMIC_RELAXED); __real_free(p); }

JNIEXPORT void JNICALL Java_FFTSTest_failAfter(JNIEnv *env, jclass c, jlong n) { (void) env; (void) c; left = (long) n; }
JNIEXPORT jlong JNICALL Java_FFTSTest_liveBlocks(JNIEnv *env, jclass c) { (void) env; (void) c; return live; }
