/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* lutdump.c -- the gate's dump of every plan table that ffts_init_1d produces (stage S6), for N = 2^5 ... 2^LGMAX,
 * both signs. Everything that is an integer is widened to int64/uint64, so that ARM32 (ILP32) and AArch64 (LP64)
 * dumps compare byte for byte. Per plan record:
 *   u64 N, n_luts, nbytes(ws..lastlut), i0, i1
 *   ws bytes [ws, lastlut)
 *   u64 ws_is[n_luts]
 *   i64 offsets[N/8]
 *   i64 is[N]   (N entries; no assembly path reads them, dumped for completeness)
 *   f32 ee_ws[4], eo_ws[4], oe_ws[4]   (16 bytes each, as the kernels read them; zeros where the plan has none)
 * usage: lutdump <out-file> [<LGMIN> [peek]]
 *   LGMIN  begins with N = 2^LGMIN, 5 by default: 7 for the library under test, whose plans for N = 32 and 64 have no
 *          tables (src/ffts_small.c)
 *   peek   prints the first twiddles of N = 1024, forward, too
 * Exit status: 0, 1 if the file cannot be opened, 2 if a plan cannot be created.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "ffts.h"
#include "ffts_internal.h"
#ifndef LGMAX
#define LGMAX 20
#endif
int main(int argc, char **argv){
  FILE *f = fopen(argv[1], "wb");
  if (!f) return 1;
  for (int lg = argc > 2 ? atoi(argv[2]) : 5; lg <= LGMAX; lg++) for (int sg = -1; sg <= 1; sg += 2) {
    size_t N = (size_t)1 << lg;
    ffts_plan_t *p = ffts_init_1d(N, sg);
    if (!p) { fprintf(stderr, "init failed N=%zu\n", N); return 2; }
    uint64_t nb = (uint64_t)((char*)p->lastlut - (char*)p->ws);
    uint64_t hdr[5] = { N, p->n_luts, nb, p->i0, p->i1 };
    fwrite(hdr, 8, 5, f);
    fwrite(p->ws, 1, (size_t)nb, f);
    for (size_t k = 0; k < p->n_luts; k++) { uint64_t v = p->ws_is[k]; fwrite(&v, 8, 1, f); }
    for (size_t k = 0; k < N/8; k++) { int64_t v = p->offsets[k]; fwrite(&v, 8, 1, f); }
    for (size_t k = 0; k < N; k++)   { int64_t v = p->is[k];      fwrite(&v, 8, 1, f); }
    { static const float z[4] = {0, 0, 0, 0};   /* ee/eo/oe_ws are NULL without HAVE_NEON (src/ffts.c) */
      fwrite(p->ee_ws ? p->ee_ws : z, 4, 4, f); fwrite(p->eo_ws ? p->eo_ws : z, 4, 4, f);
      fwrite(p->oe_ws ? p->oe_ws : z, 4, 4, f); }
    if (argc > 3 && lg == 10 && sg == -1) {   /* human-readable peek: first 3 LUTs, N=1024 forward */
      const float *w = (const float*)p->ws;
      printf("N=1024 sign=-1 n_luts=%zu nbytes=%llu ws_is:", p->n_luts, (unsigned long long)nb);
      for (size_t k = 0; k < p->n_luts; k++) printf(" %zu", p->ws_is[k]);
      printf("\n ws[0..31]:");
      for (int k = 0; k < 32; k++) printf("%s% .4f", (k % 8) ? " " : "\n   ", w[k]);
      printf("\n");
    }
    ffts_free(p);
  }
  fclose(f); return 0;
}
