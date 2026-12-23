/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* portable.h -- included before every C file of the gate's sanitizer build (-include): an x86-64 build without the SSE
 * code, whose aligned loads stop on some buffers of the 2-D transforms. What is left is the C code that every target
 * shares. */
#undef HAVE_SSE
#undef HAVE_SSE2
#undef HAVE_SSE3
