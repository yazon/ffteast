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

/* g1_model.c -- see g1_model.h. Line numbers in comments refer to src/ffts_static.c@b22d839. */
#include <assert.h>
#include "g1_model.h"
#include "g1v.h"
char g1_current[G1_CURRENT_LEN];
typedef struct { const ffts_plan_t *p; const g1_kernels *k; g1_hook hook; void *hctx; int inv; } run_t;
static void X4 (run_t *r, float *d, const float *ws)           { r->k->x4(d, ws, r->inv);     if (r->hook) r->hook(r->hctx, G1K_X4,  d, 16, ws); }
static void X8 (run_t *r, float *d, size_t n, const float *ws) { r->k->x8(d, n, ws, r->inv);  if (r->hook) r->hook(r->hctx, G1K_X8,  d, n,  ws); }
static void X8T(run_t *r, float *d, size_t n, const float *ws) { r->k->x8t(d, n, ws, r->inv); if (r->hook) r->hook(r->hctx, G1K_X8T, d, n,  ws); }

/* ffts_static_rec_{f,i}_32f, NEON branch (962-1001 / 1038-1077). data is a float*, N is complex points,
 * so "data + N1" with N1 = N/2 is a COMPLEX offset of N/4. */
static void rec(run_t *r, float *data, size_t N){
  const float *ws = (const float*) r->p->ws;
  const size_t *ws_is = r->p->ws_is;
  if (N > 128) {                                           /* 968-979 */
    const size_t N1 = N >> 1, N2 = N >> 2, N3 = N >> 3;
    rec(r, data          , N2);
    rec(r, data + N1     , N3);
    rec(r, data + N1 + N2, N3);
    rec(r, data + N      , N2);
    rec(r, data + N + N1 , N2);
    X8(r, data, N, ws + (ws_is[__builtin_ctzl(N) - 4] << 1));
  } else if (N == 128) {                                   /* 980-991 */
    const float *ws1 = ws + (ws_is[1] << 1);
    X8(r, data, 32, ws1);
    X4(r, data + 64, ws);
    X4(r, data + 96, ws);
    X8(r, data + 128, 32, ws1);
    X8(r, data + 192, 32, ws1);
    X8(r, data, 128, ws + (ws_is[3] << 1));
  } else if (N == 64) {                                    /* 992-997 */
    X4(r, data     , ws);
    X4(r, data + 64, ws);
    X4(r, data + 96, ws);
    X8(r, data, 64, ws + (ws_is[2] << 1));
  } else {                                                 /* 998-1000 */
    assert(N == 32);
    X8(r, data, 32, ws + (ws_is[1] << 1));
  }
}

/* ffts_static_transform_{f,i}_32f, NEON branch (1123-1163 / 1184-1224). Note the HARD-CODED ws+8/+32/+80
 * (= 2*ws_is[1..3] in layout A only) and that ONLY the outermost combine is x8_t. */
void g1_transform(const ffts_plan_t *p, const float *in, float *out, int inv,
                  const g1_kernels *k, g1_hook hook, void *hctx){
  run_t r = { p, k, hook, hctx, inv };
  const size_t N = p->N;
  const int N_log_2 = __builtin_ctzl(N);
  const float *ws = (const float*) p->ws;
  if (N_log_2 & 1) { k->o(p, in, out, inv); if (hook) hook(hctx, G1K_O, out, N, NULL); }   /* 1126-1127 */
  else             { k->e(p, in, out, inv); if (hook) hook(hctx, G1K_E, out, N, NULL); }   /* 1128-1129 */
  if (N > 128) {                                           /* 1132-1143 */
    const size_t N1 = N >> 1, N2 = N >> 2, N3 = N >> 3;
    rec(&r, out          , N2);
    rec(&r, out + N1     , N3);
    rec(&r, out + N1 + N2, N3);
    rec(&r, out + N      , N2);
    rec(&r, out + N + N1 , N2);
    X8T(&r, out, N, ws + (p->ws_is[N_log_2 - 4] << 1));
  } else if (N == 128) {                                   /* 1144-1153 */
    X8(&r, out, 32, ws + 8);
    X4(&r, out + 64, ws);
    X4(&r, out + 96, ws);
    X8(&r, out + 128, 32, ws + 8);
    X8(&r, out + 192, 32, ws + 8);
    X8T(&r, out, 128, ws + 80);
  } else if (N == 64) {                                    /* 1154-1159 */
    X4(&r, out     , ws);
    X4(&r, out + 64, ws);
    X4(&r, out + 96, ws);
    X8T(&r, out, 64, ws + 32);
  } else {                                                 /* 1160-1162 */
    assert(N == 32);
    X8T(&r, out, 32, ws + 8);
  }
}
