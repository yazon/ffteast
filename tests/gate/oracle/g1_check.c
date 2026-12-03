/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* g1_check.c -- per-pass oracle checker.
 * Reads a G1V golden file (g1v.h) and checks kernels-under-test against it, bit-exactly:
 *   iso   : every recorded call is replayed IN ISOLATION: fresh 64-byte-aligned buffers holding only the
 *           recorded pre-region (or the transform input for e/o) and only the ws slice the kernel may read
 *           (x4: 8 floats, x8/x8_t: 24 per 32 points), each surrounded by 64-float quiet-NaN guard zones.
 *           Pass = post-region bit-identical AND all guards untouched. Localises a wrong kernel.
 *   chain : the composed model (g1_model.c = the ffts_static.c schedule) is run from the transform input with
 *           the kernels-under-test; after EVERY call the call metadata (kind, data_off, n, ws_off) and the
 *           touched region are compared with the next record. Localises the first wrong pass.
 * usage: g1_check [-k e=P,o=P,x4=P,x8=P,x8t=P] [-m iso|chain|both] [-v] golden.g1v
 *        P = ref (ref.c) | asm32 (real ARM32 neon_static_*, ARM32 build only)
 *          | wip64 (2025 neon64_static_*, AArch64 build with -DKUT_WIP64 only)                                 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "g1v.h"
#include "g1_model.h"

extern const g1_kernels KUT_REF;
#ifdef KUT_ASM32
extern const g1_kernels KUT_ASM32_K;
#endif
#ifdef KUT_WIP64
extern const g1_kernels KUT_WIP64_K;
#endif
static const g1_kernels *provider(const char *name){
  if (!strcmp(name, "ref")) return &KUT_REF;
#ifdef KUT_ASM32
  if (!strcmp(name, "asm32")) return &KUT_ASM32_K;
#endif
#ifdef KUT_WIP64
  if (!strcmp(name, "wip64")) return &KUT_WIP64_K;
#endif
  fprintf(stderr, "unknown/unavailable kernel provider '%s'\n", name); exit(1);
}

#define GUARD 64
static const uint32_t GUARD_BITS = 0x7FC0DEADu, POISON_BITS = 0x7FC0BEEFu;
typedef struct { float *base, *p; size_t n; } gbuf;
static gbuf galloc(size_t n, uint32_t fill){
  gbuf g; void *v; if (posix_memalign(&v, 64, (n + 2*GUARD)*sizeof(float))) abort();
  g.base = v; g.p = g.base + GUARD; g.n = n;
  for (size_t i = 0; i < n + 2*GUARD; i++) memcpy(&g.base[i], &GUARD_BITS, 4);
  for (size_t i = 0; i < n; i++) memcpy(&g.p[i], &fill, 4);
  return g;
}
static int gintact(const gbuf *g){
  for (size_t i = 0; i < GUARD; i++){ if (memcmp(&g->base[i], &GUARD_BITS, 4) || memcmp(&g->p[g->n + i], &GUARD_BITS, 4)) return 0; }
  return 1;
}
static gbuf gcopy(const float *src, size_t n){ gbuf g = galloc(n, POISON_BITS); memcpy(g.p, src, n*sizeof(float)); return g; }
static int same(const float *a, const float *b, size_t n){ return memcmp(a, b, n*sizeof(float)) == 0; }
static long nbad(const float *a, const float *b, size_t n){ long k = 0; for (size_t i = 0; i < n; i++) k += memcmp(a+i, b+i, 4) != 0; return k; }
static long firstbad(const float *a, const float *b, size_t n){ for (size_t i = 0; i < n; i++) if (memcmp(a+i, b+i, 4)) return (long)i; return -1; }

typedef struct {               /* a plan rebuilt from the golden record; LP64: offsets widened to ptrdiff_t */
  ffts_plan_t pl; ptrdiff_t *offs; size_t *ws_is; gbuf ws, ee, eo, oe;
} rplan;
static void rplan_make(rplan *r, const g1_xform *x){
  memset(r, 0, sizeof *r);
  r->offs = malloc(sizeof(ptrdiff_t)*(x->N/8)); for (uint32_t i = 0; i < x->N/8; i++) r->offs[i] = x->offsets[i];
  r->ws_is = malloc(sizeof(size_t)*(x->n_luts + 1)); for (uint32_t i = 0; i < x->n_luts; i++) r->ws_is[i] = x->ws_is[i];
  r->ws = gcopy(x->ws, x->ws_len); r->ee = gcopy(x->ee_ws, 4); r->eo = gcopy(x->eo_ws, 4); r->oe = gcopy(x->oe_ws, 4);
  r->pl.N = x->N; r->pl.offsets = r->offs; r->pl.ws = r->ws.p; r->pl.ws_is = r->ws_is;
  r->pl.ee_ws = r->ee.p; r->pl.eo_ws = r->eo.p; r->pl.oe_ws = r->oe.p;
  r->pl.i0 = x->i0; r->pl.i1 = x->i1; r->pl.i2 = x->i1; r->pl.n_luts = x->n_luts; r->pl.lastlut = r->ws.p + x->ws_len;
}
static int rplan_intact(const rplan *r){ return gintact(&r->ws) && gintact(&r->ee) && gintact(&r->eo) && gintact(&r->oe); }
static void rplan_free(rplan *r){ free(r->offs); free(r->ws_is); free(r->ws.base); free(r->ee.base); free(r->eo.base); free(r->oe.base); }

static const g1_kernels *K[5];   /* per-kind provider */
static int verbose;
static long iso_pass[5], iso_tot[5], chain_pass, chain_tot; static unsigned long long bytes_cmp;

static int iso_one(const g1_xform *x, const g1_call *c, rplan *rp){
  int inv = (int)c->inv, ok;
  if (c->kind <= G1K_O){
    gbuf in = gcopy(x->in, 2*(size_t)x->N), out = galloc(2*(size_t)x->N, POISON_BITS);
    if (c->kind == G1K_E) K[0]->e(&rp->pl, in.p, out.p, inv); else K[1]->o(&rp->pl, in.p, out.p, inv);
    ok = same(out.p, c->post, c->len) && gintact(&in) && gintact(&out) && same(in.p, x->in, 2*(size_t)x->N) && rplan_intact(rp);
    if (!ok && verbose) printf("    iso %s: %ld/%u words differ, first @%ld, guards %d/%d\n", g1_kind_name[c->kind],
                                nbad(out.p, c->post, c->len), c->len, firstbad(out.p, c->post, c->len), gintact(&in), gintact(&out));
    free(in.base); free(out.base);
  } else {
    uint32_t need = g1_ws_need(c->kind, c->n);
    if ((size_t)c->ws_off + need > x->ws_len){ fprintf(stderr, "ws slice beyond table\n"); exit(3); }
    gbuf d = gcopy(c->pre, c->len), w = gcopy(x->ws + c->ws_off, need);
    if (c->kind == G1K_X4) K[2]->x4(d.p, w.p, inv);
    else if (c->kind == G1K_X8) K[3]->x8(d.p, c->n, w.p, inv);
    else K[4]->x8t(d.p, c->n, w.p, inv);
    ok = same(d.p, c->post, c->len) && gintact(&d) && gintact(&w) && same(w.p, x->ws + c->ws_off, need);
    if (!ok && verbose) printf("    iso %s data_off=%u n=%u: %ld/%u words differ, first @%ld, guards %d/%d\n",
                                g1_kind_name[c->kind], c->data_off, c->n, nbad(d.p, c->post, c->len), c->len,
                                firstbad(d.p, c->post, c->len), gintact(&d), gintact(&w));
    free(d.base); free(w.base);
  }
  bytes_cmp += 4ull*c->len;
  return ok;
}

typedef struct { const g1_xform *x; const rplan *rp; float *out; uint32_t idx; long first_fail; long nfail; uint32_t first_kind, first_off; } chain_ctx;
static void chain_hook(void *vc, int kind, float *data, size_t n, const float *ws){
  chain_ctx *cc = vc; const g1_xform *x = cc->x;
  int ok = cc->idx < x->ncalls;
  if (ok){
    const g1_call *c = &x->calls[cc->idx];
    uint32_t doff = (uint32_t)(data - cc->out), wsoff = ws ? (uint32_t)(ws - cc->rp->ws.p) : G1_NO_WS;
    ok = c->kind == (uint32_t)kind && c->data_off == doff && c->n == (uint32_t)n && c->ws_off == wsoff
         && same(cc->out + doff, c->post, c->len);
    bytes_cmp += 4ull*c->len;
    if (!ok && cc->first_fail < 0 && verbose)
      printf("    chain: first divergence at call #%u (%s data_off=%u n=%u ws_off=%u): meta %s, %ld/%u words differ\n",
              cc->idx, g1_kind_name[c->kind], c->data_off, c->n, c->ws_off,
              (c->kind == (uint32_t)kind && c->data_off == doff && c->n == (uint32_t)n && c->ws_off == wsoff) ? "ok" : "DIFFERS",
              nbad(cc->out + doff, c->post, c->len), c->len);
    if (!ok && cc->first_fail < 0){ cc->first_kind = c->kind; cc->first_off = c->data_off; }
  }
  if (!ok){ if (cc->first_fail < 0) cc->first_fail = cc->idx; cc->nfail++; }
  cc->idx++;
}

int main(int argc, char **argv){
  const char *mode = "both", *kspec = "e=ref,o=ref,x4=ref,x8=ref,x8t=ref";
  int a = 1;
  for (; a < argc && argv[a][0] == '-'; a++){
    if (!strcmp(argv[a], "-k")) kspec = argv[++a];
    else if (!strcmp(argv[a], "-m")) mode = argv[++a];
    else if (!strcmp(argv[a], "-v")) verbose = 1;
  }
  if (a >= argc){ fprintf(stderr, "usage: %s [-k spec] [-m iso|chain|both] [-v] golden.g1v\n", argv[0]); return 1; }
  { char buf[256]; strncpy(buf, kspec, sizeof buf - 1); buf[255] = 0;
    for (int i = 0; i < 5; i++) K[i] = &KUT_REF;
    for (char *t = strtok(buf, ","); t; t = strtok(NULL, ",")){
      char *eq = strchr(t, '='); if (!eq) continue; *eq = 0;
      const g1_kernels *pk = provider(eq + 1);
      if (!strcmp(t, "e")) K[0] = pk; else if (!strcmp(t, "o")) K[1] = pk; else if (!strcmp(t, "x4")) K[2] = pk;
      else if (!strcmp(t, "x8")) K[3] = pk; else if (!strcmp(t, "x8t")) K[4] = pk;
    } }
  g1_kernels mix = { "mix", K[0]->e, K[1]->o, K[2]->x4, K[3]->x8, K[4]->x8t };
  int do_iso = strcmp(mode, "chain") != 0, do_chain = strcmp(mode, "iso") != 0;
  FILE *f = fopen(argv[a], "rb"); if (!f || !g1v_read_header(f)){ fprintf(stderr, "cannot read %s\n", argv[a]); return 1; }
  printf("kernels: e=%s o=%s x4=%s x8=%s x8_t=%s  sizeof(ptrdiff_t)=%zu\n", K[0]->name, K[1]->name, K[2]->name, K[3]->name, K[4]->name, sizeof(ptrdiff_t));
  g1_xform x; int allok = 1;
  while (g1v_read(f, &x)){
    rplan rp; rplan_make(&rp, &x);
    long ip = 0, it = 0; char chain_s[96] = "-";
    if (do_iso) for (uint32_t i = 0; i < x.ncalls; i++){
      const g1_call *c = &x.calls[i]; int ok = iso_one(&x, c, &rp);
      iso_tot[c->kind]++; iso_pass[c->kind] += ok; it++; ip += ok; if (!ok) allok = 0;
    }
    if (do_chain){
      gbuf in = gcopy(x.in, 2*(size_t)x.N), out = galloc(2*(size_t)x.N, POISON_BITS);
      chain_ctx cc = { &x, &rp, out.p, 0, -1, 0, 0, 0 };
      g1_transform(&rp.pl, in.p, out.p, x.sign > 0, &mix, chain_hook, &cc);
      int ok = cc.first_fail < 0 && cc.idx == x.ncalls && gintact(&in) && gintact(&out) && rplan_intact(&rp);
      if (ok) snprintf(chain_s, sizeof chain_s, "ok (%u calls)", cc.idx);
      else if (cc.first_fail >= 0) snprintf(chain_s, sizeof chain_s, "FAIL first@#%ld(%s off=%u) failing=%ld/%u", cc.first_fail, g1_kind_name[cc.first_kind], cc.first_off, cc.nfail, x.ncalls);
      else snprintf(chain_s, sizeof chain_s, "FAIL calls=%u/%u or guard", cc.idx, x.ncalls);
      chain_tot++; chain_pass += ok; if (!ok) allok = 0;
      free(in.base); free(out.base);
    }
    printf("N=%-6u sign=%+d calls=%-5u iso=%ld/%ld chain=%s\n", x.N, x.sign, x.ncalls, ip, it, chain_s);
    rplan_free(&rp); g1v_free(&x);
  }
  printf("SUMMARY iso: e %ld/%ld  o %ld/%ld  x4 %ld/%ld  x8 %ld/%ld  x8_t %ld/%ld | chain %ld/%ld transforms | %llu bytes compared | %s\n",
         iso_pass[0], iso_tot[0], iso_pass[1], iso_tot[1], iso_pass[2], iso_tot[2], iso_pass[3], iso_tot[3], iso_pass[4], iso_tot[4],
         chain_pass, chain_tot, bytes_cmp, allok ? "ALL BIT-EXACT" : "MISMATCHES");
  return allok ? 0 : 5;
}
