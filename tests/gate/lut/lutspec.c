/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* lutspec.c -- the gate's specification check of the twiddle-table layout A (stage S6): an intrinsics-free scalar
 * statement of layout A (the __arm__ && HAVE_NEON table loops of src/ffts.c@b22d839), compared word for word with
 * p->ws of real plans of the library, N = 2^5 ... 2^20, both signs. Also checks ws_is[i] == 6*2^i - 8 (i >= 1),
 * ws_is[0] == 0, and lastlut - ws == (6*2^L - 8) complex values.
 * usage: lutspec [<LGMIN>]     begins with N = 2^LGMIN, 5 by default: 7 for the library under test, whose plans for N = 32
 *                              and 64 have no tables (src/ffts_small.c)
 * Prints "layout-A scalar spec vs p->ws: <words> words compared, <n> mismatches"; exit 0 if there is none.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "ffts.h"
#include "ffts_internal.h"
#include "ffts_trig.h"
static uint32_t bits(float f){ uint32_t u; memcpy(&u, &f, 4); return u; }
int main(int argc, char **argv){
  long bad = 0, words = 0;
  for (int lg = argc > 1 ? atoi(argv[1]) : 5; lg <= 20; lg++) for (int sg = -1; sg <= 1; sg += 2) {
    size_t N = (size_t)1 << lg, leaf_N = 8, L = ffts_ctzl(N / leaf_N);
    size_t m = leaf_N << (L - 2);
    ffts_cpx_32f *tmp = malloc(m * sizeof *tmp);
    ffts_generate_cosine_sine_pow2_32f(tmp, (int)m);             /* tmp[k] = (cos, -sin)(2*pi*k/(4m)) */
    uint32_t flip = (sg < 0) ? 0u : 0x80000000u;                  /* the 'neg' mask of src/ffts.c */
    size_t cap = 6 * ((size_t)1 << L);
    uint32_t *spec = calloc(2 * cap, 4); size_t w = 0;            /* w counts floats */
    size_t n = 2 * leaf_N, stride = (size_t)1 << (L - 1);
    ffts_plan_t *p = ffts_init_1d(N, sg);
    for (size_t i = 0; i < L; i++) {
      if (p->ws_is[i] * 2 != w) { printf("ws_is mismatch N=%zu i=%zu\n", N, i); bad++; }
      if (i && p->ws_is[i] != 6 * ((size_t)1 << i) - 8) { printf("ws_is formula mismatch\n"); bad++; }
      if (!i) {                                                   /* lut0: n/4 = 4 complex, one split block */
        for (size_t k = 0; k < n / 4; k++) {
          spec[w + (k / 4) * 8 + (k % 4)]     = bits(tmp[k * stride][0]);
          spec[w + (k / 4) * 8 + 4 + (k % 4)] = bits(tmp[k * stride][1]) ^ flip;
        }
        w += 2 * (n / 4);
      } else {                                                    /* per 4 k-values: 24 floats [w0 re|im, w1 re|im, w2 re|im] */
        for (size_t j = 0; j < n / 8; j++) {
          size_t g = w + (j / 4) * 24, l = j % 4;
          size_t idx[3] = { 2 * j * stride, j * stride, (j + n / 8) * stride };
          for (int t = 0; t < 3; t++) {
            spec[g + 8 * t + l]     = bits(tmp[idx[t]][0]);
            spec[g + 8 * t + 4 + l] = bits(tmp[idx[t]][1]) ^ flip;
          }
        }
        w += 2 * 3 * (n / 8);
      }
      n *= 2; stride >>= 1;
    }
    size_t nb = (size_t)((char*)p->lastlut - (char*)p->ws);
    if (nb != w * 4 || w != 2 * (6 * ((size_t)1 << L) - 8)) { printf("size mismatch N=%zu nb=%zu w=%zu\n", N, nb, w); bad++; }
    for (size_t k = 0; k < w; k++) { words++; if (((uint32_t*)p->ws)[k] != spec[k]) bad++; }
    ffts_free(p); free(tmp); free(spec);
  }
  printf("layout-A scalar spec vs p->ws: %ld words compared, %ld mismatches\n", words, bad);
  return bad != 0;
}
