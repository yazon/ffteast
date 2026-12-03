/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* g1v.c -- reader/writer helpers for the G1V format (see g1v.h) */
#include <stdlib.h>
#include <string.h>
#include "g1v.h"
const char *const g1_kind_name[5] = { "e", "o", "x4", "x8", "x8_t" };
static void rd(FILE *f, void *p, size_t n){ if (n && fread(p, 1, n, f) != n){ fprintf(stderr, "g1v: truncated file\n"); exit(2);} }
static void *xm(size_t n){ void *p = malloc(n ? n : 1); if (!p) abort(); return p; }
int g1v_read_header(FILE *f){
  char m[8]; uint32_t v[2];
  if (fread(m,1,8,f) != 8 || memcmp(m,"FFTSG1V1",8)) return 0;
  rd(f, v, 8); return v[0] == 1;
}
void g1v_write_header(FILE *f){ uint32_t v[2] = {1,0}; fwrite("FFTSG1V1",1,8,f); fwrite(v,4,2,f); }
int g1v_read(FILE *f, g1_xform *x){
  uint32_t h[7];
  size_t got = fread(h, 1, sizeof h, f);
  if (got == 0) return 0;
  if (got != sizeof h){ fprintf(stderr, "g1v: truncated header\n"); exit(2); }
  x->N = h[0]; x->sign = (int32_t)h[1]; x->seed = h[2]; x->i0 = h[3]; x->i1 = h[4]; x->n_luts = h[5]; x->ws_len = h[6];
  x->ws = xm(4*(size_t)x->ws_len); rd(f, x->ws, 4*(size_t)x->ws_len);
  x->ws_is = xm(4*(size_t)x->n_luts); rd(f, x->ws_is, 4*(size_t)x->n_luts);
  x->offsets = xm(4*(size_t)(x->N/8)); rd(f, x->offsets, 4*(size_t)(x->N/8));
  rd(f, x->ee_ws, 16); rd(f, x->eo_ws, 16); rd(f, x->oe_ws, 16);
  x->in = xm(8*(size_t)x->N); rd(f, x->in, 8*(size_t)x->N);
  rd(f, &x->ncalls, 4);
  x->calls = xm(sizeof(g1_call)*x->ncalls);
  for (uint32_t i = 0; i < x->ncalls; i++){
    g1_call *c = &x->calls[i]; uint32_t m[6]; rd(f, m, sizeof m);
    c->kind = m[0]; c->inv = m[1]; c->data_off = m[2]; c->n = m[3]; c->ws_off = m[4]; c->len = m[5];
    c->pre = NULL;
    if (c->kind >= G1K_X4){ c->pre = xm(4*(size_t)c->len); rd(f, c->pre, 4*(size_t)c->len); }
    c->post = xm(4*(size_t)c->len); rd(f, c->post, 4*(size_t)c->len);
  }
  return 1;
}
void g1v_free(g1_xform *x){
  for (uint32_t i = 0; i < x->ncalls; i++){ free(x->calls[i].pre); free(x->calls[i].post); }
  free(x->calls); free(x->ws); free(x->ws_is); free(x->offsets); free(x->in);
  memset(x, 0, sizeof *x);
}
uint64_t g1_fnv64(const void *p, size_t n){
  const unsigned char *b = p; uint64_t h = 0xcbf29ce484222325ull;
  for (size_t i = 0; i < n; i++){ h ^= b[i]; h *= 0x100000001b3ull; }
  return h;
}
