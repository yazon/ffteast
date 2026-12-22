/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* g1_rerec.c -- records a golden file again with the C model of the kernels (provider ref: ref.c) in place of the ARM32
 * kernels: the same transforms, plans, tables, inputs and calls, in the same G1V format (g1v.h).
 * Every transform of the golden file is run through the composed model (g1_model.c, the ffts_static.c schedule) from its
 * recorded input; at every call the metadata must be the recorded ones, and the region before (x4, x8, x8_t) and after
 * the call is written to the new file.
 *   built with -DREF_FUSED (ref.c is then the model of the fused x kernels): the references of the committed kernels,
 *       which the ARM32 golden vectors cannot be. The leaves are the same in both forms, so e and o must give the
 *       recorded words.
 *   built without it: the control. The new file must equal the golden file byte for byte.
 * usage: g1_rerec golden.g1v out.g1v
 * Prints "SUMMARY rerec: <t> transforms, <c> calls; as recorded: e a/b  o a/b  x4 a/b  x8 a/b  x8_t a/b; <d> of <w> words
 * differ". exit: 0 written; 4 written, but an e or o call differs from the record; 3 a call that is not the recorded one
 * (nothing useful was written); 1 usage error, unreadable golden file or write error; 2 truncated golden file. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "g1v.h"
#include "g1_model.h"

extern const g1_kernels KUT_REF;
static FILE *F;                              /* the new file */
static const g1_xform *X;                    /* the recorded transform, */
static const ffts_plan_t *P;                 /* its plan, */
static float *OUT;                           /* its output buffer */
static uint32_t NC;                          /* and the number of its calls made so far */
static size_t same[5], total[5], dwords, words;

static void put(const void *p, size_t n){ if (n && fwrite(p, 1, n, F) != n){ perror("g1_rerec: write error"); exit(1); } }
static const g1_call *begin(uint32_t kind, int inv, const float *data, size_t n, const float *ws){
  const uint32_t m[6] = { kind, (uint32_t)inv, (uint32_t)(data - OUT), (uint32_t)n,
                          ws ? (uint32_t)(ws - (const float *)P->ws) : G1_NO_WS,
                          kind == G1K_X4 ? 32u : (uint32_t)(kind >= G1K_X8 ? 2*n : 2*P->N) };
  const g1_call *c = NC < X->ncalls ? &X->calls[NC] : NULL;
  if (!c || c->kind != m[0] || c->inv != m[1] || c->data_off != m[2] || c->n != m[3] || c->ws_off != m[4] || c->len != m[5]){
    fprintf(stderr, "g1_rerec: N=%u sign=%d: call #%u (%s) is not the recorded one\n", X->N, (int)X->sign, NC, g1_kind_name[kind]);
    exit(3);
  }
  put(m, sizeof m);
  if (kind >= G1K_X4) put(data, 4*(size_t)c->len);
  return c;
}
static void end(const g1_call *c){
  const float *post = OUT + c->data_off; size_t d = 0;
  put(post, 4*(size_t)c->len);
  for (uint32_t i = 0; i < c->len; i++) d += memcmp(post + i, c->post + i, 4) != 0;
  total[c->kind]++; same[c->kind] += d == 0; dwords += d; words += c->len; NC++;
}
static void e(const ffts_plan_t *p, const float *in, float *out, int inv){ const g1_call *c = begin(G1K_E, inv, out, p->N, NULL); KUT_REF.e(p, in, out, inv); end(c); }
static void o(const ffts_plan_t *p, const float *in, float *out, int inv){ const g1_call *c = begin(G1K_O, inv, out, p->N, NULL); KUT_REF.o(p, in, out, inv); end(c); }
static void x4(float *d, const float *ws, int inv){ const g1_call *c = begin(G1K_X4, inv, d, 16, ws); KUT_REF.x4(d, ws, inv); end(c); }
static void x8(float *d, size_t n, const float *ws, int inv){ const g1_call *c = begin(G1K_X8, inv, d, n, ws); KUT_REF.x8(d, n, ws, inv); end(c); }
static void x8t(float *d, size_t n, const float *ws, int inv){ const g1_call *c = begin(G1K_X8T, inv, d, n, ws); KUT_REF.x8t(d, n, ws, inv); end(c); }
static const g1_kernels REC = { "rerec", e, o, x4, x8, x8t, NULL };

static void *xm(size_t n){ void *p = NULL; if (posix_memalign(&p, 64, n ? n : 64)){ fprintf(stderr, "g1_rerec: out of memory\n"); exit(2); } return p; }

int main(int argc, char **argv){
  if (argc != 3 || !strcmp(argv[1], argv[2])){ fprintf(stderr, "usage: g1_rerec golden.g1v out.g1v\n"); return 1; }
  FILE *g = fopen(argv[1], "rb");
  if (!g || !g1v_read_header(g)){ fprintf(stderr, "g1_rerec: %s is not a golden file\n", argv[1]); return 1; }
  if (!(F = fopen(argv[2], "wb"))){ fprintf(stderr, "g1_rerec: cannot write %s\n", argv[2]); return 1; }
  g1v_write_header(F);
  size_t nt = 0, nc = 0;
  for (g1_xform x; g1v_read(g, &x); g1v_free(&x)){
    ffts_plan_t p;
    memset(&p, 0, sizeof p);
    ptrdiff_t *offs = xm(sizeof(ptrdiff_t)*(x.N/8)); for (uint32_t i = 0; i < x.N/8; i++) offs[i] = x.offsets[i];
    size_t *is = xm(sizeof(size_t)*x.n_luts); for (uint32_t i = 0; i < x.n_luts; i++) is[i] = x.ws_is[i];
    p.N = x.N; p.offsets = offs; p.ws = x.ws; p.ws_is = is; p.ee_ws = x.ee_ws; p.eo_ws = x.eo_ws; p.oe_ws = x.oe_ws;
    p.i0 = x.i0; p.i1 = x.i1; p.i2 = x.i1; p.n_luts = x.n_luts; p.lastlut = x.ws + x.ws_len;
    X = &x; P = &p; NC = 0; OUT = xm(8*(size_t)x.N);
    memset(OUT, 0xEE, 8*(size_t)x.N);
    const uint32_t h[7] = { x.N, (uint32_t)x.sign, x.seed, x.i0, x.i1, x.n_luts, x.ws_len };
    put(h, sizeof h); put(x.ws, 4*(size_t)x.ws_len); put(x.ws_is, 4*(size_t)x.n_luts); put(x.offsets, 4*(size_t)(x.N/8));
    put(x.ee_ws, 16); put(x.eo_ws, 16); put(x.oe_ws, 16); put(x.in, 8*(size_t)x.N); put(&x.ncalls, 4);
    g1_transform(&p, x.in, OUT, x.sign > 0, &REC, NULL, NULL);
    if (NC != x.ncalls){ fprintf(stderr, "g1_rerec: N=%u sign=%d: %u calls, %u recorded\n", x.N, (int)x.sign, NC, x.ncalls); return 3; }
    nt++; nc += NC;
    free(OUT); free(offs); free(is);
  }
  fclose(g);
  if (ferror(F) | (fclose(F) != 0)){ perror("g1_rerec: write error"); return 1; }
  printf("SUMMARY rerec: %zu transforms, %zu calls; as recorded: ", nt, nc);
  for (int k = 0; k < 5; k++) printf("%s%s %zu/%zu", k ? "  " : "", g1_kind_name[k], same[k], total[k]);
  printf("; %zu of %zu words differ\n", dwords, words);
  return same[G1K_E] != total[G1K_E] || same[G1K_O] != total[G1K_O] ? 4 : 0;
}
