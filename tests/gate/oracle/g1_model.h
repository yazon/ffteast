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

/* g1_model.h -- composed per-pass model of the NEON static driver.
 * Mirrors the `#if defined(HAVE_NEON) && defined(DYNAMIC_DISABLED)` branches of
 *   src/ffts_static.c:962-1001   ffts_static_rec_f_32f     @b22d839
 *   src/ffts_static.c:1038-1077  ffts_static_rec_i_32f     @b22d839
 *   src/ffts_static.c:1114-1163  ffts_static_transform_f_32f @b22d839
 *   src/ffts_static.c:1175-1224  ffts_static_transform_i_32f @b22d839
 * and drives a pluggable kernel table (ref.c model, real ARM32 asm, an AArch64 port under test ...). */
#ifndef G1_MODEL_H
#define G1_MODEL_H
#include <stddef.h>
#include "ffts.h"
#include "ffts_internal.h"
typedef struct g1_kernels {
  const char *name;
  void (*e)  (const ffts_plan_t *p, const float *in, float *out, int inv);
  void (*o)  (const ffts_plan_t *p, const float *in, float *out, int inv);
  void (*x4) (float *data, const float *ws, int inv);
  void (*x8) (float *data, size_t n, const float *ws, int inv);
  void (*x8t)(float *data, size_t n, const float *ws, int inv);
  /* optional: prints the provider's own verdict lines (for example its ABI canary) and returns the number of
   * violations it found; NULL if the provider has no checks of its own */
  long (*report)(void);
} g1_kernels;
/* the kernel call in progress, as the driver names it (mode, kind, transform, call index); set before every
 * kernel call, so that crash and canary reports can name the record */
#define G1_CURRENT_LEN 256
extern char g1_current[G1_CURRENT_LEN];
/* hook called AFTER every kernel call: kind (G1K_*), data pointer (out for e/o), n, ws (NULL for e/o) */
typedef void (*g1_hook)(void *ctx, int kind, float *data, size_t n, const float *ws);
/* p must carry: N, offsets, ee_ws/eo_ws/oe_ws, i0, i1 (read by e/o) and ws, ws_is (read by the driver).
 * ws/ws_is MUST be the ARM32 "layout A" tables (src/ffts.c:282-288,333-349@b22d839). */
void g1_transform(const ffts_plan_t *p, const float *in, float *out, int inv,
                  const g1_kernels *k, g1_hook hook, void *hctx);
#endif
