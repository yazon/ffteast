/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* portable.h -- included before every C file of one of the gate's sanitizer builds (-include): an x86-64 build without the
 * SSE code. What is left is the C code that every target shares. */
#undef HAVE_SSE
#undef HAVE_SSE2
#undef HAVE_SSE3
