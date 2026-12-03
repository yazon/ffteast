/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* g1_gen.c -- ARM32 generator of per-pass golden vectors.
 * Links the UNMODIFIED upstream library (b22d839, HAVE_NEON + DYNAMIC_DISABLED, real src/neon_static.s) with
 *   -Wl,--wrap=neon_static_{e,o,x4,x8,x8_t}_{f,i}
 * so every call that src/ffts_static.c makes to an asm kernel lands in a __wrap_ function here, which
 * snapshots the buffer, calls the real kernel (__real_...), checks the WRITE footprint, and records
 * (kind, inv, data_off, n, ws_off, pre-region, post-region).
 * Built with -DNOWRAP it only runs ffts_execute (control: wrapping must not change the final output).
 * usage: g1_gen <lg_min> <lg_max> <golden.g1v|-> <final.bin> <manifest.txt|-> [footprint_max_lg=16]
 *        (the O(calls*N) write-footprint check is skipped for lg > footprint_max_lg)                        */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "ffts.h"
#include "ffts_internal.h"
#include "g1v.h"

static uint32_t rs;
static float frand(void){ rs = rs*1664525u + 1013904223u; return ((rs>>8) * (1.0f/16777216.0f)) * 2.0f - 1.0f; }
static float *amalloc(size_t n){ void *p; if (posix_memalign(&p, 64, n*sizeof(float) + 64)) abort(); return p; }

#ifndef NOWRAP
static ffts_plan_t *g_p; static const float *g_in; static float *g_out; static size_t g_N;
static float *g_snap, *g_pre; static int g_inv;
static unsigned char *g_blob; static size_t g_blob_len, g_blob_cap; static uint32_t g_ncalls;
static FILE *g_man; static long g_fp_violations, g_leaf_sentinel;
static uint32_t c_kind, c_doff, c_n, c_wsoff, c_len; static int g_fp_on = 1;
static void put(const void *p, size_t n){
  if (g_blob_len + n > g_blob_cap){ g_blob_cap = (g_blob_len + n)*2; g_blob = realloc(g_blob, g_blob_cap); if (!g_blob) abort(); }
  memcpy(g_blob + g_blob_len, p, n); g_blob_len += n;
}
static void begin(uint32_t kind, int inv, float *data, size_t n, const float *ws){
  if (inv != g_inv){ fprintf(stderr, "direction mismatch\n"); exit(3); }
  c_kind = kind; c_n = (uint32_t)n;
  c_doff = (uint32_t)(data - g_out);
  c_wsoff = ws ? (uint32_t)(ws - (const float*)g_p->ws) : G1_NO_WS;
  c_len = kind == G1K_X4 ? 32u : (kind >= G1K_X8 ? (uint32_t)(2*n) : (uint32_t)(2*g_N));
  if ((size_t)c_doff + c_len > 2*g_N){ fprintf(stderr, "region outside buffer\n"); exit(3); }
  if (g_fp_on) memcpy(g_snap, g_out, 2*g_N*sizeof(float));
  memcpy(g_pre, data, c_len*sizeof(float));
}
static void end(void){
  /* write-footprint check: nothing outside [doff, doff+len) may change */
  if (g_fp_on) for (size_t i = 0; i < 2*g_N; i++)
    if ((i < c_doff || i >= (size_t)c_doff + c_len) && memcmp(&g_snap[i], &g_out[i], 4)) g_fp_violations++;
  if (c_kind <= G1K_O){ uint32_t w; for (size_t i = 0; i < 2*g_N; i++){ memcpy(&w, &g_out[i], 4); if (w == 0xEEEEEEEEu) g_leaf_sentinel++; } }
  uint32_t m[6] = { c_kind, (uint32_t)g_inv, c_doff, c_n, c_wsoff, c_len };
  put(m, sizeof m);
  if (c_kind >= G1K_X4) put(g_pre, 4*(size_t)c_len);
  put(g_out + c_doff, 4*(size_t)c_len);
  if (g_man) fprintf(g_man, "  #%-4u %-4s data_off=%-6u n=%-6u ws_off=%-6d len=%-6u fnv64(post)=%016llx\n",
                     g_ncalls, g1_kind_name[c_kind], c_doff, c_n, c_wsoff == G1_NO_WS ? -1 : (int)c_wsoff, c_len,
                     (unsigned long long)g1_fnv64(g_out + c_doff, 4*(size_t)c_len));
  g_ncalls++;
}
#define LEAF_WRAP(K, KIND, INV) \
  void __real_neon_static_##K(ffts_plan_t*, const void*, void*); \
  void __wrap_neon_static_##K(ffts_plan_t *p, const void *in, void *out){ \
    if (p != g_p || in != g_in || out != g_out){ fprintf(stderr, "unexpected leaf args\n"); exit(3);} \
    begin(KIND, INV, (float*)out, g_N, NULL); __real_neon_static_##K(p, in, out); end(); }
#define X4_WRAP(K, INV) \
  void __real_neon_static_##K(float*, const float*); \
  void __wrap_neon_static_##K(float *d, const float *ws){ begin(G1K_X4, INV, d, 16, ws); __real_neon_static_##K(d, ws); end(); }
#define X8_WRAP(K, KIND, INV) \
  void __real_neon_static_##K(float*, size_t, const float*); \
  void __wrap_neon_static_##K(float *d, size_t n, const float *ws){ begin(KIND, INV, d, n, ws); __real_neon_static_##K(d, n, ws); end(); }
LEAF_WRAP(e_f, G1K_E, 0) LEAF_WRAP(e_i, G1K_E, 1) LEAF_WRAP(o_f, G1K_O, 0) LEAF_WRAP(o_i, G1K_O, 1)
X4_WRAP(x4_f, 0) X4_WRAP(x4_i, 1)
X8_WRAP(x8_f, G1K_X8, 0) X8_WRAP(x8_i, G1K_X8, 1) X8_WRAP(x8_t_f, G1K_X8T, 0) X8_WRAP(x8_t_i, G1K_X8T, 1)
#endif

int main(int argc, char **argv){
  setvbuf(stdout, NULL, _IONBF, 0);
  if (argc < 6 || argc > 7){ fprintf(stderr, "usage: %s lg_min lg_max golden.g1v|- final.bin manifest.txt|- [footprint_max_lg]\n", argv[0]); return 1; }
  int lgmin = atoi(argv[1]), lgmax = atoi(argv[2]), fpmax = argc > 6 ? atoi(argv[6]) : 16;
  FILE *fg = strcmp(argv[3], "-") ? fopen(argv[3], "wb") : NULL;
  FILE *ff = fopen(argv[4], "wb");
  if ((strcmp(argv[3], "-") && !fg) || !ff){ fprintf(stderr, "cannot open the output files\n"); return 1; }
#ifndef NOWRAP
  g_man = strcmp(argv[5], "-") ? fopen(argv[5], "w") : NULL;
  if (strcmp(argv[5], "-") && !g_man){ fprintf(stderr, "cannot open %s\n", argv[5]); return 1; }
#endif
  if (fg) g1v_write_header(fg);
  long sentinel_left = 0;
  for (int lg = lgmin; lg <= lgmax; lg++) for (int sgi = 0; sgi < 2; sgi++) {
    const int sign = sgi ? 1 : -1; const size_t N = (size_t)1 << lg;
    const uint32_t seed = 1000u*(uint32_t)lg + (uint32_t)sgi + 1u;
    ffts_plan_t *p = ffts_init_1d(N, sign);
    if (!p){ fprintf(stderr, "plan failed\n"); return 3; }
    float *in = amalloc(2*N), *out = amalloc(2*N);
    rs = seed; for (size_t i = 0; i < 2*N; i++) in[i] = frand();
    memset(out, 0xEE, 2*N*sizeof(float));             /* sentinel: the leaf pass must overwrite all 2N floats */
#ifndef NOWRAP
    g_p = p; g_in = in; g_out = out; g_N = N; g_inv = sgi; g_ncalls = 0; g_blob_len = 0; g_fp_on = lg <= fpmax;
    g_snap = amalloc(2*N); g_pre = amalloc(2*N);
    if (g_man) fprintf(g_man, "N=%zu sign=%+d seed=%u i0=%zu i1=%zu n_luts=%zu ws_len=%ld ws_is=", N, sign, seed,
                       p->i0, p->i1, p->n_luts, (long)((float*)p->lastlut - (float*)p->ws));
    if (g_man){ for (size_t i = 0; i < p->n_luts; i++) fprintf(g_man, "%s%zu", i ? "," : "", p->ws_is[i]); fprintf(g_man, "\n"); }
#endif
    ffts_execute(p, in, out);
    { uint32_t s; for (size_t i = 0; i < 2*N; i++){ memcpy(&s, &out[i], 4); if (s == 0xEEEEEEEEu) sentinel_left++; } }
    fwrite(out, 4, 2*N, ff);
#ifndef NOWRAP
    if (fg){
      uint32_t ws_len = (uint32_t)((float*)p->lastlut - (float*)p->ws);
      uint32_t h[7] = { (uint32_t)N, (uint32_t)sign, seed, (uint32_t)p->i0, (uint32_t)p->i1, (uint32_t)p->n_luts, ws_len };
      fwrite(h, 4, 7, fg);
      fwrite(p->ws, 4, ws_len, fg);
      for (size_t i = 0; i < p->n_luts; i++){ uint32_t v = (uint32_t)p->ws_is[i]; fwrite(&v, 4, 1, fg); }
      for (size_t i = 0; i < N/8; i++){ int32_t v = (int32_t)p->offsets[i]; fwrite(&v, 4, 1, fg); }
      fwrite(p->ee_ws, 4, 4, fg); fwrite(p->eo_ws, 4, 4, fg); fwrite(p->oe_ws, 4, 4, fg);
      fwrite(in, 4, 2*N, fg);
      fwrite(&g_ncalls, 4, 1, fg);
      fwrite(g_blob, 1, g_blob_len, fg);
    }
    printf("N=%-6zu sign=%+d calls=%-5u footprint_check=%s footprint_violations=%ld leaf_unwritten_words=%ld\n", N, sign, g_ncalls, g_fp_on ? "on" : "off", g_fp_violations, g_leaf_sentinel);
    free(g_snap); free(g_pre);
#else
    printf("N=%-6zu sign=%+d (NOWRAP)\n", N, sign);
#endif
    free(in); free(out); ffts_free(p);
  }
  printf("sentinel words left after transforms: %ld\n", sentinel_left);
  int werr = (fg && fclose(fg)) | (fclose(ff) != 0);
#ifndef NOWRAP
  werr |= g_man && fclose(g_man);
  if (werr){ fprintf(stderr, "write error\n"); return 1; }
  return (g_fp_violations || g_leaf_sentinel) ? 4 : 0;
#else
  return werr ? 1 : 0;
#endif
}
