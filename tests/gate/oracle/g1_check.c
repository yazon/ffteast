/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* g1_check.c -- per-pass oracle checker.
 * Reads a G1V golden file (g1v.h) and checks kernels-under-test against it, bit-exactly:
 *   iso   : every recorded call is replayed IN ISOLATION, twice. Its buffers (the recorded pre-region and only the
 *           ws slice the kernel may read, x4: 8 floats, x8/x8_t: 24 per 32 points; for e/o the transform input, the
 *           output buffer, offsets[] and the three leaf tables) sit flush against an inaccessible (PROT_NONE) page,
 *           first below them, then above them; the other side of each buffer is a 64-float quiet-NaN guard zone.
 *           A read or write past either end of a buffer therefore faults or hits a guard.
 *           Pass = post-region bit-identical AND all guards untouched AND the inputs unchanged, in both placements.
 *           Localises a wrong kernel.
 *   chain : the composed model (g1_model.c = the ffts_static.c schedule) is run from the transform input with
 *           the kernels-under-test; after EVERY call the call metadata (kind, data_off, n, ws_off) and the
 *           touched region are compared with the next record, and nothing outside the region may have changed:
 *           during each call the pages of the output buffer that lie wholly outside the region are read-only,
 *           and the rest of the buffer outside the region is compared with a shadow copy. The input, the twiddle
 *           table, offsets[] and the leaf tables are read-only throughout. Localises the first wrong pass, and an
 *           out-of-region write at the call that makes it.
 * Output is unbuffered. Before every kernel call one line "calling <mode> <kind> N=.. sign=.. call=#.. ..." names
 * the record; a fatal signal prints "CRASH: signal <n> ..." with the record of the call in progress.
 * usage: g1_check [-k K=P[,K=P...]] [-m iso|chain|both] [-v] golden.g1v
 *        K = e | o | x4 | x8 | x8t; P = ref (ref.c) | port (the AArch64 kernels, in a build with -DKUT_PORT).
 *        A kind that is not named uses ref. An unknown kind, provider, mode or option is fatal (exit 1).
 * exit:  0 every call bit-exact and no provider violation; 5 a mismatch or a provider violation (for example the
 *        canary of the port provider); 1 usage error, unknown name or unreadable file; 3 ws slice beyond the table;
 *        2 truncated file or a failed memory mapping.                                                          */
#include <errno.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <sys/mman.h>
#include <unistd.h>
#include "g1v.h"
#include "g1_model.h"

extern const g1_kernels KUT_REF;
#ifdef KUT_PORT
extern const g1_kernels KUT_PORT_K;
#endif
static const g1_kernels *provider(const char *name){
  if (!strcmp(name, "ref")) return &KUT_REF;
#ifdef KUT_PORT
  if (!strcmp(name, "port")) return &KUT_PORT_K;
#endif
  fprintf(stderr, "unknown/unavailable kernel provider '%s'\n", name); exit(1);
}
static void usage(const char *fmt, ...){
  va_list ap; va_start(ap, fmt); fputs("g1_check: ", stderr); vfprintf(stderr, fmt, ap); va_end(ap);
  fputs("\nusage: g1_check [-k K=P[,K=P...]] [-m iso|chain|both] [-v] golden.g1v   (K = e|o|x4|x8|x8t, P = ref|port)\n", stderr);
  exit(1);
}

/* ---- the record of the call in progress, and crash reports ---------------------------------------------------- */
static volatile sig_atomic_t in_call;
static void put_s(const char *s){
  size_t n = strlen(s);
  while (n){ ssize_t w = write(1, s, n); if (w <= 0) return; s += w; n -= (size_t)w; }
}
static void on_signal(int sig){              /* async-signal-safe: write(2), signal(2), raise(3) only */
  char num[12]; int i = (int)sizeof num - 1; unsigned v = (unsigned)sig;
  num[i] = 0;
  do { num[--i] = (char)('0' + v % 10); v /= 10; } while (v && i > 0);
  put_s("CRASH: signal "); put_s(num + i);
  put_s(in_call ? " in the kernel call " : " outside a kernel call, after the call ");
  put_s(g1_current[0] ? g1_current : "(none)");
  put_s("\n");
  signal(sig, SIG_DFL);
  raise(sig);
}
static void crash_reports(void){
  static char alt[1 << 16];                  /* the handler runs on its own stack: a kernel may have broken SP */
  stack_t ss; memset(&ss, 0, sizeof ss); ss.ss_sp = alt; ss.ss_size = sizeof alt;
  if (sigaltstack(&ss, NULL)) { perror("sigaltstack"); exit(2); }
  const int sigs[] = { SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP, SIGABRT, SIGTERM, SIGINT, SIGALRM };
  for (size_t i = 0; i < sizeof sigs / sizeof sigs[0]; i++){
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_signal; sa.sa_flags = SA_ONSTACK; sigemptyset(&sa.sa_mask);
    if (sigaction(sigs[i], &sa, NULL)) { perror("sigaction"); exit(2); }
  }
}
static void name_call(const char *fmt, ...){  /* sets g1_current and prints the "calling" line */
  va_list ap; va_start(ap, fmt); vsnprintf(g1_current, sizeof g1_current, fmt, ap); va_end(ap);
  printf("calling %s\n", g1_current);
}

/* ---- memory: page-aligned mappings, guards ------------------------------------------------------------------ */
#define GUARD 64                             /* guard zone, in 4-byte words */
static const uint32_t GUARD_BITS = 0x7FC0DEADu, POISON_BITS = 0x7FC0BEEFu;
static size_t PG;
static size_t pgup(size_t n){ return (n + PG - 1) / PG * PG; }
static void *xmap(size_t n){
  void *m = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (m == MAP_FAILED){ fprintf(stderr, "mmap of %zu bytes failed: %s\n", n, strerror(errno)); exit(2); }
  return m;
}
static void xprot(void *p, size_t n, int prot){
  if (n && mprotect(p, n, prot)){ fprintf(stderr, "mprotect failed: %s\n", strerror(errno)); exit(2); }
}
static void *xmalloc(size_t n){ void *p = malloc(n ? n : 1); if (!p){ fprintf(stderr, "out of memory\n"); exit(2); } return p; }
static void fill32(void *p, size_t nw, uint32_t v){ unsigned char *b = p; for (size_t i = 0; i < nw; i++) memcpy(b + 4*i, &v, 4); }
static int is32(const void *p, size_t nw, uint32_t v){
  const unsigned char *b = p; for (size_t i = 0; i < nw; i++) if (memcmp(b + 4*i, &v, 4)) return 0; return 1;
}

/* gbuf: n words between two guard zones, in a page-aligned mapping of its own (chain mode, rebuilt plan) */
typedef struct { float *base, *p; size_t n, maplen; } gbuf;
static gbuf galloc(size_t n, uint32_t fill){
  gbuf g; g.n = n; g.maplen = pgup((n + 2*GUARD)*4); g.base = xmap(g.maplen); g.p = g.base + GUARD;
  fill32(g.base, GUARD, GUARD_BITS); fill32(g.p, n, fill); fill32(g.p + n, GUARD, GUARD_BITS);
  return g;
}
static gbuf gcopy(const void *src, size_t n){ gbuf g = galloc(n, POISON_BITS); memcpy(g.p, src, 4*n); return g; }
static int gintact(const gbuf *g){ return is32(g->base, GUARD, GUARD_BITS) && is32(g->p + g->n, GUARD, GUARD_BITS); }
static void gprot(gbuf *g, int prot){ xprot(g->base, g->maplen, prot); }
static void gfree(gbuf *g){ munmap(g->base, g->maplen); }

/* arena (iso mode): [PROT_NONE page][rw bytes][PROT_NONE page]; place() puts a buffer flush against one of the two
 * inaccessible pages and a guard zone on its other side */
typedef struct { unsigned char *map; size_t rw; } arena;
typedef struct { unsigned char *p, *g; size_t n; } pbuf;    /* payload of n bytes, guard zone of GUARD words */
enum { BELOW = 0, ABOVE = 1 };
static const char *const place_name[2] = { "below", "above" };
static pbuf place(arena *a, const void *src, size_t n, uint32_t fill, int where){
  size_t need = n + 4*GUARD;
  if (a->rw < need){
    if (a->map) munmap(a->map, a->rw + 2*PG);
    a->rw = pgup(need); a->map = xmap(a->rw + 2*PG);
    xprot(a->map, PG, PROT_NONE); xprot(a->map + PG + a->rw, PG, PROT_NONE);
  }
  unsigned char *rw = a->map + PG; pbuf b; b.n = n;
  if (where == BELOW){ b.p = rw; b.g = rw + n; } else { b.p = rw + a->rw - n; b.g = b.p - 4*GUARD; }
  fill32(b.g, GUARD, GUARD_BITS);
  if (src) memcpy(b.p, src, n); else fill32(b.p, n/4, fill);
  return b;
}
static int pintact(const pbuf *b){ return is32(b->g, GUARD, GUARD_BITS); }
enum { A_IN, A_OUT, A_OFFS, A_EE, A_EO, A_OE, A_DATA, A_WS, A_N };
static arena AR[A_N];

static long nbad(const void *a, const void *b, size_t nw){
  const unsigned char *x = a, *y = b; long k = 0; for (size_t i = 0; i < nw; i++) k += memcmp(x + 4*i, y + 4*i, 4) != 0; return k;
}
static long firstbad(const void *a, const void *b, size_t nw){
  const unsigned char *x = a, *y = b; for (size_t i = 0; i < nw; i++) if (memcmp(x + 4*i, y + 4*i, 4)) return (long)i; return -1;
}

/* ---- the plan rebuilt from the golden record; LP64: offsets widened to ptrdiff_t; every table read-only ------- */
typedef struct { ffts_plan_t pl; size_t *ws_is; gbuf offs, ws, ee, eo, oe; } rplan;
static void rplan_make(rplan *r, const g1_xform *x){
  memset(r, 0, sizeof *r);
  ptrdiff_t *o = xmalloc(sizeof(ptrdiff_t)*(x->N/8)); for (uint32_t i = 0; i < x->N/8; i++) o[i] = x->offsets[i];
  r->offs = gcopy(o, sizeof(ptrdiff_t)/4*(x->N/8)); free(o);
  r->ws_is = xmalloc(sizeof(size_t)*(x->n_luts + 1)); for (uint32_t i = 0; i < x->n_luts; i++) r->ws_is[i] = x->ws_is[i];
  r->ws = gcopy(x->ws, x->ws_len); r->ee = gcopy(x->ee_ws, 4); r->eo = gcopy(x->eo_ws, 4); r->oe = gcopy(x->oe_ws, 4);
  r->pl.N = x->N; r->pl.offsets = (ptrdiff_t *) r->offs.p; r->pl.ws = r->ws.p; r->pl.ws_is = r->ws_is;
  r->pl.ee_ws = r->ee.p; r->pl.eo_ws = r->eo.p; r->pl.oe_ws = r->oe.p;
  r->pl.i0 = x->i0; r->pl.i1 = x->i1; r->pl.i2 = x->i1; r->pl.n_luts = x->n_luts; r->pl.lastlut = r->ws.p + x->ws_len;
  gprot(&r->offs, PROT_READ); gprot(&r->ws, PROT_READ); gprot(&r->ee, PROT_READ); gprot(&r->eo, PROT_READ); gprot(&r->oe, PROT_READ);
}
static int rplan_intact(const rplan *r){
  return gintact(&r->offs) && gintact(&r->ws) && gintact(&r->ee) && gintact(&r->eo) && gintact(&r->oe);
}
static void rplan_free(rplan *r){ gfree(&r->offs); free(r->ws_is); gfree(&r->ws); gfree(&r->ee); gfree(&r->eo); gfree(&r->oe); }

static const g1_kernels *K[5];   /* per-kind provider */
static int verbose;
static long iso_pass[5], iso_tot[5], chain_pass, chain_tot; static unsigned long long bytes_cmp;

/* ---- iso ------------------------------------------------------------------------------------------------------ */
static int iso_one(const g1_xform *x, uint32_t ci, const g1_call *c){
  int inv = (int)c->inv, ok = 1;
  for (int where = BELOW; where <= ABOVE; where++){
    int okp;
    if (c->kind <= G1K_O){
      const size_t nb = 8*(size_t)x->N, ob = sizeof(ptrdiff_t)*(x->N/8);
      ptrdiff_t *o = xmalloc(ob); for (uint32_t i = 0; i < x->N/8; i++) o[i] = x->offsets[i];
      pbuf in = place(&AR[A_IN], x->in, nb, 0, where), out = place(&AR[A_OUT], NULL, nb, POISON_BITS, where);
      pbuf of = place(&AR[A_OFFS], o, ob, 0, where);
      pbuf ee = place(&AR[A_EE], x->ee_ws, 16, 0, where), eo = place(&AR[A_EO], x->eo_ws, 16, 0, where);
      pbuf oe = place(&AR[A_OE], x->oe_ws, 16, 0, where);
      ffts_plan_t pl; memset(&pl, 0, sizeof pl);
      pl.N = x->N; pl.offsets = (ptrdiff_t *) of.p; pl.ee_ws = ee.p; pl.eo_ws = eo.p; pl.oe_ws = oe.p;
      pl.i0 = x->i0; pl.i1 = x->i1; pl.i2 = x->i1; pl.n_luts = x->n_luts;
      name_call("iso %s N=%u sign=%+d call=#%u place=%s", g1_kind_name[c->kind], x->N, x->sign, ci, place_name[where]);
      in_call = 1;
      if (c->kind == G1K_E) K[0]->e(&pl, (const float *) in.p, (float *) out.p, inv);
      else K[1]->o(&pl, (const float *) in.p, (float *) out.p, inv);
      in_call = 0;
      int data = !memcmp(out.p, c->post, 4*(size_t)c->len);
      int ins = !memcmp(in.p, x->in, nb) && !memcmp(of.p, o, ob) && !memcmp(ee.p, x->ee_ws, 16)
                && !memcmp(eo.p, x->eo_ws, 16) && !memcmp(oe.p, x->oe_ws, 16);
      int grd = pintact(&in) && pintact(&out) && pintact(&of) && pintact(&ee) && pintact(&eo) && pintact(&oe);
      okp = data && ins && grd;
      if (!okp && verbose) printf("    iso %s place=%s: %ld/%u words differ, first @%ld, inputs %s, guards %s\n",
                                  g1_kind_name[c->kind], place_name[where], nbad(out.p, c->post, c->len), c->len,
                                  firstbad(out.p, c->post, c->len), ins ? "unchanged" : "CHANGED", grd ? "intact" : "HIT");
      free(o);
    } else {
      uint32_t need = g1_ws_need(c->kind, c->n);
      if ((size_t)c->ws_off + need > x->ws_len){ fprintf(stderr, "ws slice beyond table\n"); exit(3); }
      pbuf d = place(&AR[A_DATA], c->pre, 4*(size_t)c->len, 0, where), w = place(&AR[A_WS], x->ws + c->ws_off, 4*(size_t)need, 0, where);
      name_call("iso %s N=%u sign=%+d call=#%u place=%s data_off=%u n=%u", g1_kind_name[c->kind], x->N, x->sign, ci,
                place_name[where], c->data_off, c->n);
      in_call = 1;
      if (c->kind == G1K_X4) K[2]->x4((float *) d.p, (const float *) w.p, inv);
      else if (c->kind == G1K_X8) K[3]->x8((float *) d.p, c->n, (const float *) w.p, inv);
      else K[4]->x8t((float *) d.p, c->n, (const float *) w.p, inv);
      in_call = 0;
      int data = !memcmp(d.p, c->post, 4*(size_t)c->len), ins = !memcmp(w.p, x->ws + c->ws_off, 4*(size_t)need);
      int grd = pintact(&d) && pintact(&w);
      okp = data && ins && grd;
      if (!okp && verbose) printf("    iso %s data_off=%u n=%u place=%s: %ld/%u words differ, first @%ld, ws slice %s, guards %s\n",
                                  g1_kind_name[c->kind], c->data_off, c->n, place_name[where],
                                  nbad(d.p, c->post, c->len), c->len, firstbad(d.p, c->post, c->len),
                                  ins ? "unchanged" : "CHANGED", grd ? "intact" : "HIT");
    }
    ok &= okp;
  }
  bytes_cmp += 4ull*c->len;
  return ok;
}

/* ---- chain ---------------------------------------------------------------------------------------------------- */
typedef struct {
  const g1_xform *x; const rplan *rp; gbuf *out; float *shadow;
  uint32_t idx; long first_fail; long nfail; uint32_t first_kind, first_off;
  size_t r0, r1; long oor;                   /* region of the call in progress (words of out's mapping), words changed outside it */
} chain_ctx;
static chain_ctx *CC;
/* before a call: every page of out's mapping that lies wholly outside the region becomes read-only */
static void chain_pre(int kind, float *data, size_t n){
  chain_ctx *cc = CC; gbuf *o = cc->out;
  const size_t tot = o->maplen/4;
  ptrdiff_t d = data - o->base;
  size_t r0 = d < 0 ? 0 : (size_t)d, r1 = r0 + (kind == G1K_X4 ? 32 : 2*n);
  if (r0 > tot) r0 = tot;
  if (r1 > tot) r1 = tot;
  cc->r0 = r0; cc->r1 = r1;
  size_t lo = r0*4/PG*PG, hi = pgup(r1*4);  /* bytes: [0, lo) and [hi, maplen) are protected */
  xprot(o->base, lo, PROT_READ);
  if (hi < o->maplen) xprot((unsigned char *) o->base + hi, o->maplen - hi, PROT_READ);
  name_call("chain %s N=%u sign=%+d call=#%u data_off=%ld n=%zu", g1_kind_name[kind], cc->x->N, cc->x->sign, cc->idx,
            (long) (data - o->p), n);
  in_call = 1;
}
/* after a call: the words outside the region that were not protected must equal the shadow copy */
static void chain_post(void){
  chain_ctx *cc = CC; gbuf *o = cc->out;
  in_call = 0;
  xprot(o->base, o->maplen, PROT_READ | PROT_WRITE);
  const size_t tot = o->maplen/4, lo = cc->r0*4/PG*PG/4, hi = pgup(cc->r1*4)/4;
  cc->oor = nbad(o->base + lo, cc->shadow + lo, cc->r0 - lo) + nbad(o->base + cc->r1, cc->shadow + cc->r1, (hi < tot ? hi : tot) - cc->r1);
  memcpy(cc->shadow + cc->r0, o->base + cc->r0, 4*(cc->r1 - cc->r0));
}
static void ce(const ffts_plan_t *p, const float *in, float *out, int inv){ chain_pre(G1K_E, out, p->N); K[0]->e(p, in, out, inv); chain_post(); }
static void co(const ffts_plan_t *p, const float *in, float *out, int inv){ chain_pre(G1K_O, out, p->N); K[1]->o(p, in, out, inv); chain_post(); }
static void cx4(float *d, const float *ws, int inv){ chain_pre(G1K_X4, d, 16); K[2]->x4(d, ws, inv); chain_post(); }
static void cx8(float *d, size_t n, const float *ws, int inv){ chain_pre(G1K_X8, d, n); K[3]->x8(d, n, ws, inv); chain_post(); }
static void cx8t(float *d, size_t n, const float *ws, int inv){ chain_pre(G1K_X8T, d, n); K[4]->x8t(d, n, ws, inv); chain_post(); }

static void chain_hook(void *vc, int kind, float *data, size_t n, const float *ws){
  chain_ctx *cc = vc; const g1_xform *x = cc->x;
  int ok = cc->idx < x->ncalls;
  if (ok){
    const g1_call *c = &x->calls[cc->idx];
    uint32_t doff = (uint32_t)(data - cc->out->p), wsoff = ws ? (uint32_t)(ws - (const float *) cc->rp->pl.ws) : G1_NO_WS;
    int meta = c->kind == (uint32_t)kind && c->data_off == doff && c->n == (uint32_t)n && c->ws_off == wsoff;
    ok = meta && !memcmp(cc->out->p + doff, c->post, 4*(size_t)c->len) && cc->oor == 0;
    bytes_cmp += 4ull*c->len;
    if (!ok && cc->first_fail < 0 && verbose)
      printf("    chain: first divergence at call #%u (%s data_off=%u n=%u ws_off=%u): meta %s, %ld/%u words differ, %ld words changed outside the region\n",
              cc->idx, g1_kind_name[c->kind], c->data_off, c->n, c->ws_off, meta ? "ok" : "DIFFERS",
              meta ? nbad(cc->out->p + doff, c->post, c->len) : -1L, c->len, cc->oor);
    if (!ok && cc->first_fail < 0){ cc->first_kind = c->kind; cc->first_off = c->data_off; }
  }
  if (!ok){ if (cc->first_fail < 0) cc->first_fail = cc->idx; cc->nfail++; }
  cc->idx++;
}

int main(int argc, char **argv){
  setvbuf(stdout, NULL, _IONBF, 0); setvbuf(stderr, NULL, _IONBF, 0);
  PG = (size_t) sysconf(_SC_PAGESIZE);
  const char *mode = "both", *kspec = NULL;
  int a = 1;
  for (; a < argc && argv[a][0] == '-'; a++){
    if (!strcmp(argv[a], "-k") && a + 1 < argc) kspec = argv[++a];
    else if (!strcmp(argv[a], "-m") && a + 1 < argc) mode = argv[++a];
    else if (!strcmp(argv[a], "-v")) verbose = 1;
    else usage("unknown option or missing argument: '%s'", argv[a]);
  }
  if (a != argc - 1) usage("expected exactly one golden file");
  if (strcmp(mode, "iso") && strcmp(mode, "chain") && strcmp(mode, "both")) usage("unknown mode '%s'", mode);
  for (int i = 0; i < 5; i++) K[i] = &KUT_REF;
  if (kspec){
    static const char *const keys[5] = { "e", "o", "x4", "x8", "x8t" };
    int seen[5] = { 0 };
    char *buf = xmalloc(strlen(kspec) + 1), *t = buf;
    strcpy(buf, kspec);
    for (;;){
      char *end = strchr(t, ','), *eq;
      if (end) *end = 0;
      eq = strchr(t, '=');
      if (!eq || eq == t || !eq[1]) usage("bad -k entry '%s': expected kind=provider", t);
      *eq = 0;
      int k = -1; for (int i = 0; i < 5; i++) if (!strcmp(t, keys[i])) k = i;
      if (k < 0) usage("unknown kind '%s' in -k (kinds: e o x4 x8 x8t)", t);
      if (seen[k]++) usage("kind '%s' named twice in -k", t);
      K[k] = provider(eq + 1);
      if (!end) break;
      t = end + 1;
    }
    free(buf);
  }
  g1_kernels mix = { "mix", ce, co, cx4, cx8, cx8t, NULL };
  int do_iso = strcmp(mode, "chain") != 0, do_chain = strcmp(mode, "iso") != 0;
  FILE *f = fopen(argv[a], "rb"); if (!f || !g1v_read_header(f)){ fprintf(stderr, "cannot read %s\n", argv[a]); return 1; }
  crash_reports();
  printf("kernels: e=%s o=%s x4=%s x8=%s x8_t=%s  sizeof(ptrdiff_t)=%zu\n", K[0]->name, K[1]->name, K[2]->name, K[3]->name, K[4]->name, sizeof(ptrdiff_t));
  printf("mode %s; page size %zu; iso: every buffer flush against an inaccessible page, below and then above\n", mode, PG);
  g1_xform x; int allok = 1;
  while (g1v_read(f, &x)){
    rplan rp; rplan_make(&rp, &x);
    long ip = 0, it = 0; char chain_s[96] = "-";
    if (do_iso) for (uint32_t i = 0; i < x.ncalls; i++){
      const g1_call *c = &x.calls[i]; int ok = iso_one(&x, i, c);
      iso_tot[c->kind]++; iso_pass[c->kind] += ok; it++; ip += ok; if (!ok) allok = 0;
    }
    if (do_chain){
      gbuf in = gcopy(x.in, 2*(size_t)x.N), out = galloc(2*(size_t)x.N, POISON_BITS);
      gprot(&in, PROT_READ);
      float *shadow = xmalloc(out.maplen); memcpy(shadow, out.base, out.maplen);
      chain_ctx cc; memset(&cc, 0, sizeof cc);
      cc.x = &x; cc.rp = &rp; cc.out = &out; cc.shadow = shadow; cc.first_fail = -1;
      CC = &cc;
      g1_transform(&rp.pl, in.p, out.p, x.sign > 0, &mix, chain_hook, &cc);
      CC = NULL;
      int ok = cc.first_fail < 0 && cc.idx == x.ncalls && gintact(&in) && gintact(&out) && rplan_intact(&rp)
               && !memcmp(in.p, x.in, 8*(size_t)x.N);
      if (ok) snprintf(chain_s, sizeof chain_s, "ok (%u calls)", cc.idx);
      else if (cc.first_fail >= 0) snprintf(chain_s, sizeof chain_s, "FAIL first@#%ld(%s off=%u) failing=%ld/%u", cc.first_fail, g1_kind_name[cc.first_kind], cc.first_off, cc.nfail, x.ncalls);
      else snprintf(chain_s, sizeof chain_s, "FAIL calls=%u/%u or guard", cc.idx, x.ncalls);
      chain_tot++; chain_pass += ok; if (!ok) allok = 0;
      free(shadow); gfree(&in); gfree(&out);
    }
    printf("N=%-6u sign=%+d calls=%-5u iso=%ld/%ld chain=%s\n", x.N, x.sign, x.ncalls, ip, it, chain_s);
    rplan_free(&rp); g1v_free(&x);
  }
  g1_current[0] = 0;
  long viol = 0;
  for (int i = 0; i < 5; i++){            /* each provider's own report, once */
    int dup = 0; for (int j = 0; j < i; j++) dup |= K[j] == K[i];
    if (!dup && K[i]->report) viol += K[i]->report();
  }
  printf("SUMMARY iso: e %ld/%ld  o %ld/%ld  x4 %ld/%ld  x8 %ld/%ld  x8_t %ld/%ld | chain %ld/%ld transforms | %llu bytes compared | %ld provider violations | %s\n",
         iso_pass[0], iso_tot[0], iso_pass[1], iso_tot[1], iso_pass[2], iso_tot[2], iso_pass[3], iso_tot[3], iso_pass[4], iso_tot[4],
         chain_pass, chain_tot, bytes_cmp, viol, !allok ? "MISMATCHES" : viol ? "VIOLATIONS" : "ALL BIT-EXACT");
  return allok && !viol ? 0 : 5;
}
