/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* g1_e2e.c -- ties the per-pass golden file to an END-TO-END library (e.g. the reference e3 = AArch64 generic C,
 * -ffp-contract=off): for each transform record, run ffts_init_1d(N, sign) + ffts_execute on the recorded input and
 * compare with the post-region of the LAST recorded call (always x8_t over the whole buffer, data_off 0, len 2N).
 * usage: g1_e2e golden.g1v [<N>]    leaves out the transforms of fewer than N points: 128 for the library under test,
 *                                   which does those of 32 and 64 without the kernels (src/ffts_small.c)              */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ffts.h"
#include "g1v.h"
int main(int argc, char **argv){
  setvbuf(stdout, NULL, _IONBF, 0);
  if (argc != 2 && argc != 3){ fprintf(stderr, "usage: %s golden.g1v [N]\n", argv[0]); return 1; }
  const uint32_t nmin = argc > 2 ? (uint32_t)atoi(argv[2]) : 0;
  FILE *f = fopen(argv[1], "rb"); if (!f || !g1v_read_header(f)){ fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
  g1_xform x; int bad = 0, n = 0;
  while (g1v_read(f, &x)){
    if (x.N < nmin){ g1v_free(&x); continue; }
    if (!x.ncalls){ fprintf(stderr, "transform N=%u sign=%+d has no calls\n", x.N, x.sign); return 1; }
    const g1_call *last = &x.calls[x.ncalls - 1];
    void *in, *out;
    if (posix_memalign(&in, 64, 8*(size_t)x.N) || posix_memalign(&out, 64, 8*(size_t)x.N)) abort();
    memcpy(in, x.in, 8*(size_t)x.N);
    ffts_plan_t *p = ffts_init_1d(x.N, x.sign);
    if (!p){ fprintf(stderr, "ffts_init_1d(%u, %d) failed\n", x.N, x.sign); return 1; }
    ffts_execute(p, in, out);
    int ok = last->kind == G1K_X8T && last->data_off == 0 && last->len == 2*x.N && !memcmp(out, last->post, 8*(size_t)x.N);
    long nb = 0; for (size_t i = 0; i < 2*(size_t)x.N; i++) nb += memcmp((float*)out + i, last->post + i, 4) != 0;
    printf("N=%-6u sign=%+d end-to-end vs last golden pass: %s (%ld words differ)\n", x.N, x.sign, ok ? "bit-identical" : "DIFFERENT", nb);
    bad += !ok; n++;
    ffts_free(p); free(in); free(out); g1v_free(&x);
  }
  printf("SUMMARY e2e: %d/%d transforms bit-identical\n", n - bad, n);
  return bad ? 5 : 0;
}
