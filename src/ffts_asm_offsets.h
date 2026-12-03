/*

 SPDX-License-Identifier: BSD-3-Clause
 Copyright (c) 2025–2026 Wojciech Czaplejewicz

 Byte offsets of the plan fields (struct _ffts_plan_t, ffts_internal.h) that the static NEON kernels
 read through the plan pointer, in the DYNAMIC_DISABLED layout. This header is the single source of
 these numbers: the AArch64 kernels (.S, preprocessed) include it, and ffts_static.c checks every
 value with _Static_assert(offsetof(...)). Plain #defines only, so it is safe in C and in assembly.

 ARM32: src/neon_static.s is not preprocessed and keeps its literals; the ILP32 values below are
 the ones it hard-codes, and ffts_static.c checks them too.

*/

#ifndef FFTS_ASM_OFFSETS_H
#define FFTS_ASM_OFFSETS_H

#if defined(__aarch64__)                 /* LP64, DYNAMIC_DISABLED */
#define FFTS_PLAN_OFFSETS   0            /* ptrdiff_t *offsets (8-byte entries)  */
#define FFTS_PLAN_OE_WS    16            /* void *oe_ws                          */
#define FFTS_PLAN_EO_WS    24            /* void *eo_ws                          */
#define FFTS_PLAN_EE_WS    32            /* void *ee_ws                          */
#define FFTS_PLAN_I0       56            /* size_t i0                            */
#define FFTS_PLAN_I1       64            /* size_t i1                            */
#define FFTS_PLAN_N        80            /* size_t N                             */
#elif defined(__arm__)                   /* ILP32, DYNAMIC_DISABLED: src/neon_static.s literals */
#define FFTS_PLAN_OFFSETS   0
#define FFTS_PLAN_OE_WS     8
#define FFTS_PLAN_EO_WS    12
#define FFTS_PLAN_EE_WS    16
#define FFTS_PLAN_I0       28
#define FFTS_PLAN_I1       32
#define FFTS_PLAN_N        40
#endif

#endif /* FFTS_ASM_OFFSETS_H */
