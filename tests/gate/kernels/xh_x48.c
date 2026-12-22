/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* xh_x48.c -- union harness of the kernel gate (stage S4) for the AArch64 neon_static_x4 / _x8 / _x8_t
 * (tools/neon64/gen_x48.py). Data and conventions follow xh_e.c (the e/o union harness), adapted to the combine kernels.
 *
 * One source, two targets, connected by a dump file:
 *   ARM32   (qemu-arm, -marm), linked against the reference a32 (b22d839, NEON static assembly): runs the UNMODIFIED
 *           neon_static_{x4,x8,x8_t}_{f,i} (src/neon_static.s@b22d839) and writes, to the dump file, its arguments,
 *           the layout-A twiddle tables of a real ffts_init_1d(2^maxlg) plan (both directions) and then every output
 *           word of every configuration. Status goes to stderr.
 *   AArch64 (qemu-aarch64 -cpu cortex-a53): reads the dump, runs the kernels under test neon_static_{x4,x8,x8_t}_{f,i}
 *           twice per configuration through the oracle's canary trampoline (oracle/canary64.S; two memory layouts,
 *           different register garbage) plus ref_static_x4 / ref_static_x8 (oracle/ref.c), and compares every word
 *           with ARM32 bit for bit.
 *
 * Configurations: kernel x {f, i} x 8 input patterns x 4 twiddle sets x size
 *   sizes:     x4 (16 complex) with R repetitions (different data); x8 n = 2^5 .. 2^maxlg8; x8_t n = 2^5 .. 2^maxlg
 *   twiddles:  T0 real layout-A slice the driver passes (x4: ws[0,8); x8/x8_t of size n: ws + 2*ws_is[log2 n - 4],
 *              3n/4 floats) from the ARM32 plan; T1 random per-lane fp-safe; T2 random per-lane |w| in [0.5, 2);
 *              T3 random per-lane exact values {+-0, +-0.5, +-1, +-2} (exact products: signed-zero sensitive)
 *   inputs:    P0 wide normal +-20 binades + +-0, P1 P0 + exact cross-region cancellations, P2 specials, P3 narrow
 *              [0.5, 2), P4 sparse +-0/+-1/+-2, P5 dense fp-safe with +-copies, P6 sparse specials, P7 narrow + cancel.
 *              "Region" = the 8 eighths of an x8/x8_t node, or the 4 split blocks of x4.
 *   memory:    L0: data and ws each END exactly at a PROT_NONE page, 256-byte red zone in front of data;
 *              L1: each STARTS right after a PROT_NONE page, red zone behind data. ws must be unchanged.
 *              The ARM32 side runs with data 64-byte aligned (its :128 loads fault otherwise); the AArch64 side puts
 *              data at the base offset given: 64 (64-byte aligned), or 16 or 4 bytes after a 64-byte boundary, which
 *              moves it 64 - offset (L0) or offset (L1) bytes away from its PROT_NONE page. Every other byte of each
 *              buffer's mapping (red zones, gaps) is 0xA5 and must stay so.
 *   ABI:       x18-x29 and d8-d15 seeded and checked, SP and FPCR checked; additionally the high halves of v8-v15
 *              must be unchanged, and for x4 all of v24-v31 (register image: no callee-saved register, and x4, which
 *              keeps the 1:1 image, writes only v0-v7 and v16-v23).
 *              x3-x16 and v0-v31 hold garbage that differs between the two runs (outputs must not depend on it).
 *   FPCR (A64): the default mode (gate stage S4) runs the FP-safe patterns under FPCR = 0 and P2/P6 under FZ|DN (A32
 *              NEON always uses StandardFPCR). The special-value mode s5 (gate stage S5) runs the checks fzdn, dn0 and
 *              rm of xh_o.c on every configuration of its patterns (every x4 repetition included): P2/P6 under FZ|DN
 *              against ARM32 and ref.c, P2/P6 under FPCR = 0 against ref.c after NaN canonicalisation (and layout
 *              against layout bit for bit), P4/P5/P7 under RMode = RM against ref.c; the FPCR it set must be in force at
 *              every kernel call and after every ref.c call. -DXH_PLANT_FPCR0 and -DXH_PLANT_RAW build the gate's
 *              negative controls, as in xh_o.c.
 *   the fused form (gen_x48.py --form fused): this file and ref.c compiled with -DREF_FUSED. The words of ARM32 cannot be
 *              the reference then. In every configuration the output of the fused model, ref.c run under the FPCR that A32
 *              NEON always uses (FZ|DN, round to nearest), takes the place of ARM32's words, and everything else stays:
 *              "ARM32" in the lines below then names those words. An extra SUMMARY line counts the configurations in
 *              which they differ from the dump, per kernel; a model that is not fused gives 0 there.
 * The kernels work in place, so a word they leave unwritten keeps its input and shows as a difference to ARM32.
 * usage: ARM32 xh_x48 <dump-out> [maxlg_x8=17] [maxlg_x8t=18] [x4_reps=64]
 *        AArch64 xh_x48 <dump-in> [base offset 64|16|4 [s5]]   (default 64; the other arguments come from the dump;
 *        s5: the special-value mode)
 * Exit status (AArch64): 0 every configuration passed (every check in the mode s5), 1 a configuration failed, 2-4 a usage
 * error or a missing, short or inconsistent dump, 139 a fault.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#include "ffts.h"
#include "ffts_internal.h"

#define NPAT 8
#define NTW 4
#define RZ 256

/* ---------------- deterministic integer-only generators ---------------- */
static uint32_t rs;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static uint32_t w_wide(void)
{
    uint32_t r = rnd(), sign = (rnd() & 1u) << 31, man = rnd() & 0x7fffffu;
    if (r % 16 == 0) return 0;
    if (r % 16 == 1) return 0x80000000u;
    return sign | ((127u - 20u + rnd() % 41u) << 23) | man;
}
static uint32_t w_special_a(void)
{
    uint32_t r = rnd(), sign = (rnd() & 1u) << 31, man = rnd() & 0x7fffffu, m;
    switch (r % 14) {
    case 0: return 0;
    case 1: return 0x80000000u;
    case 2: case 3: return sign | (man ? man : 1u);
    case 4: return sign | 0x7f800000u;
    case 5: return sign | 0x7fc00000u | man;
    case 6: m = man & 0x3fffffu; return sign | 0x7f800000u | (m ? m : 1u);
    case 7: return sign | ((1u + rnd() % 3u) << 23) | man;
    case 8: return sign | ((250u + rnd() % 4u) << 23) | man;
    default: return sign | ((127u - 20u + rnd() % 41u) << 23) | man;
    }
}
static uint32_t w_narrow(void) { return ((rnd() & 1u) << 31) | ((126u + (rnd() & 1u)) << 23) | (rnd() & 0x7fffffu); }
static uint32_t w_fpsafe(void)
{
    uint32_t k = rnd() & 15;
    if (k == 0) return 0u;
    if (k == 1) return 0x80000000u;
    if (k == 2) { static const uint32_t I[9] = { 0xc0800000u, 0xc0400000u, 0xc0000000u, 0xbf800000u, 0, 0x3f800000u,
                                                 0x40000000u, 0x40400000u, 0x40800000u }; return I[rnd() % 9]; }
    return (rnd() & 0x807fffffu) | ((118u + rnd() % 16) << 23);
}
static uint32_t w_sparse(void)
{
    uint32_t k = rnd() & 7;
    if (k < 3) return 0u;
    if (k < 6) return 0x80000000u;
    return ((k == 6) ? 0x3f800000u : 0x40000000u) ^ ((rnd() & 1) << 31);
}
static uint32_t w_special_b(void)
{
    uint32_t k = rnd() & 63, sg = (rnd() & 1) << 31;
    if (k == 0) return sg | (rnd() & 0x007fffffu);
    if (k == 1) return sg | 0x7f800000u;
    if (k == 2) return sg | 0x7f800000u | ((rnd() & 0x007fffffu) | 1u);
    if (k == 3) return sg | ((250u + rnd() % 5) << 23) | (rnd() & 0x007fffffu);
    if (k >= 4 && k < 16) return sg | ((1u + rnd() % 3) << 23) | (rnd() & 0x007fffffu);
    return w_fpsafe();
}
static uint32_t w_exact(void)
{
    static const uint32_t E[8] = { 0, 0x80000000u, 0x3f000000u, 0xbf000000u, 0x3f800000u, 0xbf800000u, 0x40000000u, 0xc0000000u };
    return E[rnd() & 7];
}
/* nw words, nreg regions of equal size */
static void fill(uint32_t *w, size_t nw, size_t nreg, int pat)
{
    size_t S = nw / nreg;
    for (size_t i = 0; i < nw; i++)
        switch (pat) {
        case 0: case 1: w[i] = w_wide(); break;
        case 2: w[i] = w_special_a(); break;
        case 3: case 7: w[i] = w_narrow(); break;
        case 4: w[i] = w_sparse(); break;
        case 5: w[i] = (i > 0 && (rnd() & 7) == 0) ? w[rnd() % i] ^ ((rnd() & 1) << 31) : w_fpsafe(); break;
        default: w[i] = w_special_b(); break;
        }
    if (pat == 1 || pat == 7)
        for (size_t k = 1; k < nreg; k++)
            for (size_t i = 0; i < S; i++)
                if (rnd() % 3 == 0) { size_t j = rnd() % k; w[k * S + i] = w[j * S + i] ^ ((rnd() & 1u) << 31); }
}
static void fill_tw(uint32_t *w, size_t nw, const uint32_t *real, int tw)
{
    for (size_t i = 0; i < nw; i++) w[i] = tw == 0 ? real[i] : tw == 1 ? w_fpsafe() : tw == 2 ? w_narrow() : w_exact();
}

/* ---------------- guarded memory ---------------- */
typedef struct { unsigned char *map, *lo, *hi, *p; size_t total, bytes; const char *name; } gbuf;
static gbuf G_ALL[16]; static int nG;
static size_t PG;
/* layout 0: [extra][bytes][gap] | PROT_NONE ; layout 1: PROT_NONE | [gap][bytes][extra]. mis = 0: no gap (the buffer
 * is flush with the PROT_NONE page); mis = 16 or 4: the buffer starts mis bytes after a 64-byte boundary (bytes must be
 * a multiple of 64), gap = 64 - mis (L0) or mis (L1). Every byte of the mapping outside the buffer is 0xA5. */
static void *galloc(size_t bytes, size_t extra, int layout, size_t mis, const char *name)
{
    size_t gap = mis == 0 ? 0 : layout == 0 ? 64 - mis : mis;
    size_t total = ((bytes + extra + gap + PG - 1) / PG) * PG + PG;
    unsigned char *b = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (b == MAP_FAILED || nG == 16) { perror("mmap"); exit(9); }
    gbuf *g = &G_ALL[nG++];
    g->map = b; g->total = total; g->bytes = bytes; g->name = name;
    if (layout == 0) { if (mprotect(b + total - PG, PG, PROT_NONE)) exit(9); g->lo = b; g->hi = b + total - PG; g->p = g->hi - gap - bytes; }
    else             { if (mprotect(b, PG, PROT_NONE)) exit(9); g->lo = b + PG; g->hi = b + total; g->p = g->lo + gap; }
    if (mis && (bytes % 64 || ((uintptr_t) g->p & 63) != mis)) { printf("galloc: %s not at the base offset\n", name); exit(9); }
    memset(g->lo, 0xa5, (size_t) (g->hi - g->lo));
    return g->p;
}
/* the bytes of the mappings outside their buffers that are no longer 0xA5 (red zones, gaps); restores them */
static size_t gcheck(void)
{
    size_t n = 0;
    for (int i = 0; i < nG; i++) {
        gbuf *g = &G_ALL[i];
        for (unsigned char *c = g->lo; c < g->p; c++) if (*c != 0xa5) { n++; *c = 0xa5; }
        for (unsigned char *c = g->p + g->bytes; c < g->hi; c++) if (*c != 0xa5) { n++; *c = 0xa5; }
    }
    return n;
}
static void gfree_all(void) { for (int i = 0; i < nG; i++) munmap(G_ALL[i].map, G_ALL[i].total); nG = 0; }
static char CUR[160];
static void on_segv(int sig, siginfo_t *si, void *uc)
{
    (void) sig; (void) uc;
    char buf[400]; const char *what = "unmapped";
    unsigned char *a = (unsigned char *) si->si_addr;
    for (int i = 0; i < nG; i++)
        if (a >= G_ALL[i].map && a < G_ALL[i].map + G_ALL[i].total) { what = G_ALL[i].name; break; }
    int n = snprintf(buf, sizeof buf, "SIGSEGV at %p region=%s during: %s\n", (void *) a, what, CUR);
    if (n > 0) { ssize_t w = write(1, buf, (size_t) n); (void) w; }
    _exit(139);
}

static const char *KN[3] = { "x4", "x8", "x8_t" };
typedef void (*fx4)(float *, const float *);
typedef void (*fx8)(float *, size_t, const float *);

/* the kernels: on ARM32 the reference, on AArch64 the kernels under test */
extern void neon_static_x4_f(float *, const float *);           extern void neon_static_x4_i(float *, const float *);
extern void neon_static_x8_f(float *, size_t, const float *);   extern void neon_static_x8_i(float *, size_t, const float *);
extern void neon_static_x8_t_f(float *, size_t, const float *); extern void neon_static_x8_t_i(float *, size_t, const float *);
static void *KF[3][2] = { { (void *) neon_static_x4_f, (void *) neon_static_x4_i },
                          { (void *) neon_static_x8_f, (void *) neon_static_x8_i },
                          { (void *) neon_static_x8_t_f, (void *) neon_static_x8_t_i } };
#define XH_MAGIC 0x58314858u                /* "XH1X": the dump of this harness */
static FILE *DF;                            /* the dump file */

#ifdef __aarch64__
#include "ref.h"
/* oracle/canary64.S: st[3..16] -> x3..x16, st[18..29] -> x18..x29, st[32..95] -> v0..v31 (lo, hi) before the call;
 * after it st[100+r] = x(18+r) r = 0..11, st[132..195] = v0..v31 (lo, hi), st[196] = SP delta, st[197]/[198] FPCR
 * before/after (the trampoline restores FPCR after the call) */
extern void g1_canary_call(void *fn, const void *a0, const void *a1, const void *a2, uint64_t *st);
static inline void set_fpcr(uint64_t v) { __asm__ volatile("msr fpcr, %0" :: "r"(v)); }
static inline uint64_t get_fpcr(void) { uint64_t v; __asm__ volatile("mrs %0, fpcr" : "=r"(v)); return v; }
static uint64_t sm;
static uint64_t r64(void) { sm += 0x9e3779b97f4a7c15ull; uint64_t z = sm; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
                            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static uint64_t fpcr_in;                  /* FPCR at the last kernel call, as the canary trampoline read it */
/* bit 0-11 x18-x29, 12-19 d8-d15 (low halves), 20 SP, 21 FPCR  [ABI];  22 v8-v15 high halves, 23 v24-v31 (only with
 * x4 != 0: x8 and x8_t use them) [image] */
static unsigned run_canary(void *fn, const void *a0, const void *a1, const void *a2, uint64_t seed, int x4)
{
    uint64_t st[200];
    sm = seed;
    for (int i = 0; i < 96; i++) st[i] = r64();
    for (int i = 32; i < 96; i++) {
        uint64_t k = r64() & 3;
        if (k == 0) st[i] = 0x7fa000017fa00001ull ^ (r64() & 0x003fffff003fffffull);
        else if (k == 1) st[i] = 0xff800000ff800000ull;
    }
    for (int r = 18; r <= 29; r++) st[r] = 0xc0de000000000000ull | ((uint64_t) r << 40) | (seed & 0xffffffffu);
    for (int k = 8; k <= 15; k++) st[32 + 2 * k] = 0xd00d000000000000ull | ((uint64_t) k << 40) | (seed & 0xffffffffu);
    g1_canary_call(fn, a0, a1, a2, st);
    fpcr_in = st[197];
    unsigned bad = 0;
    for (int r = 0; r < 12; r++) if (st[100 + r] != st[18 + r]) bad |= 1u << r;
    for (int k = 8; k < 16; k++) {
        if (st[132 + 2 * k] != st[32 + 2 * k]) bad |= 1u << (12 + k - 8);
        if (st[133 + 2 * k] != st[33 + 2 * k]) bad |= 1u << 22;
    }
    for (int k = 24; x4 && k < 32; k++) if (st[132 + 2 * k] != st[32 + 2 * k] || st[133 + 2 * k] != st[33 + 2 * k]) bad |= 1u << 23;
    if (st[196] != 0) bad |= 1u << 20;
    if (st[197] != st[198]) bad |= 1u << 21;
    return bad;
}
#define ISNAN(w) (((w) & 0x7f800000u) == 0x7f800000u && ((w) & 0x7fffffu))
/* the checks of a configuration, their FPCR values, the NaN canonicalisation and the totals of the mode s5: as in
 * xh_o.c */
enum { CK_S4, CK_FZDN, CK_DN0, CK_RM, NCK };
static const char *const CK_NAME[NCK] = { "s4", "fzdn", "dn0", "rm" };
#ifdef XH_PLANT_FPCR0
static const uint64_t CK_FPCR[NCK] = { 0, 0, 0, 0x00800000u };            /* negative control: fzdn under FPCR = 0 */
#else
static const uint64_t CK_FPCR[NCK] = { 0, 0x03000000u, 0, 0x00800000u };
#endif
#ifdef XH_PLANT_RAW
static uint32_t canon(uint32_t w) { return w; }                          /* negative control: no canonicalisation */
#else
static uint32_t canon(uint32_t w) { return ISNAN(w) ? 0x7fc00000u : w; }
#endif
typedef struct { size_t cfg, runs, words, fails, dw, db, anan, aoth, acfg, dref, canw, canc, lay, nan; } ckstat;
static ckstat CS[3][NCK];                   /* per kernel x4, x8, x8_t */
/* t += s, field by field (every field is a size_t) */
static void ck_add(ckstat *t, const ckstat *s)
{
    size_t *a = (size_t *) t; const size_t *b = (const size_t *) s;
    for (size_t i = 0; i < sizeof *t / sizeof(size_t); i++) a[i] += b[i];
}
static void ck_print(const char *who, int c, size_t off, const ckstat *s)
{
    printf("SUMMARY %-6s S5 %s: base offset %zu B, FPCR %08llx, %zu configs, %zu kernel runs, %zu words, vs ref.c %zu differing "
           "(canonicalised %zu in %zu configs), layouts %zu differing, vs ARM32 %zu differing (%zu bits; layout 0: both NaN %zu, "
           "other %zu, in %zu configs), NaN in both %zu, failing configs %zu\n", who, CK_NAME[c], off, (unsigned long long) CK_FPCR[c],
           s->cfg, s->runs, s->words, s->dref, s->canw, s->canc, s->lay, s->dw, s->db, s->anan, s->aoth, s->acfg, s->nan, s->fails);
}
static void xread(void *p, size_t sz, size_t n)
{
    if (fread(p, sz, n, DF) != n) { printf("the dump of the ARM32 side ended early (%s)\n", CUR); exit(4); }
}
#endif

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);     /* every finished line is out before a fault ends the process */
    if (argc < 2) { printf("usage: xh_x48 <dump file> [maxlg_x8 maxlg_x8t x4_reps (ARM32 side) | base offset 64|16|4 [s5] (AArch64 side)]\n"); return 2; }
    uint32_t args[4];
#ifdef __aarch64__
    size_t off = argc > 2 ? (size_t) atoi(argv[2]) : 64, mis = off % 64;
    if (off != 64 && off != 16 && off != 4) { printf("xh_x48: the base offset must be 64, 16 or 4\n"); return 2; }
    int s5 = argc > 3 && strcmp(argv[3], "s5") == 0;
    if (argc > 4 || (argc > 3 && !s5)) { printf("xh_x48: the only mode is s5\n"); return 2; }
    DF = fopen(argv[1], "rb");
    if (!DF) { printf("%s missing\n", argv[1]); return 2; }
    xread(args, 4, 4);
    if (args[0] != XH_MAGIC) { printf("%s: not a dump of xh_x48\n", argv[1]); return 4; }
#else
    size_t mis = 0;                                    /* ARM32: data 64-byte aligned */
    args[0] = XH_MAGIC;
    args[1] = (uint32_t) (argc > 2 ? atoi(argv[2]) : 17); args[2] = (uint32_t) (argc > 3 ? atoi(argv[3]) : 18);
    args[3] = (uint32_t) (argc > 4 ? atoi(argv[4]) : 64);
    DF = fopen(argv[1], "wb");
    if (!DF) { fprintf(stderr, "cannot write %s\n", argv[1]); return 2; }
    fwrite(args, 4, 4, DF);
#endif
    int maxlg8 = (int) args[1], maxlgt = (int) args[2], reps = (int) args[3];
    int maxlg = maxlgt > maxlg8 ? maxlgt : maxlg8;
    if (maxlg < 5) maxlg = 5;
    PG = (size_t) sysconf(_SC_PAGESIZE);
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_sigaction = on_segv; sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL); sigaction(SIGBUS, &sa, NULL);
    /* layout-A twiddle tables of a real plan, both directions */
    uint32_t *tab[2]; uint32_t tlen[2], nl[2], *wsis[2];
#ifndef __aarch64__
    for (int inv = 0; inv < 2; inv++) {
        ffts_plan_t *p = ffts_init_1d((size_t) 1 << maxlg, inv ? 1 : -1);
        if (!p) { fprintf(stderr, "plan failed\n"); return 3; }
        tlen[inv] = (uint32_t) ((const float *) p->lastlut - (const float *) p->ws); nl[inv] = (uint32_t) p->n_luts;
        tab[inv] = malloc(4 * tlen[inv]); memcpy(tab[inv], p->ws, 4 * tlen[inv]);
        wsis[inv] = malloc(4 * nl[inv]); for (uint32_t i = 0; i < nl[inv]; i++) wsis[inv][i] = (uint32_t) p->ws_is[i];
        fwrite(&tlen[inv], 4, 1, DF); fwrite(&nl[inv], 4, 1, DF); fwrite(wsis[inv], 4, nl[inv], DF);
        fwrite(tab[inv], 4, tlen[inv], DF);
        ffts_free(p);
    }
    size_t a32_bad = 0, a32_cfg = 0;
#else
    for (int inv = 0; inv < 2; inv++) {
        xread(&tlen[inv], 4, 1); xread(&nl[inv], 4, 1);
        wsis[inv] = malloc(4 * nl[inv]); xread(wsis[inv], 4, nl[inv]);
        tab[inv] = malloc(4 * tlen[inv]); xread(tab[inv], 4, tlen[inv]);
    }
    printf("layout-A tables from the ARM32 plan N=2^%d: fwd %u floats, inv %u floats, n_luts %u, ws_is = %u %u %u %u %u ...\n",
           maxlg, tlen[0], tlen[1], nl[0], wsis[0][0], wsis[0][1], wsis[0][2], wsis[0][3], wsis[0][4]);
    size_t cfg[3] = { 0 }, fails[3] = { 0 }, words[3] = { 0 }, dw[3] = { 0 }, db[3] = { 0 }, refd[3] = { 0 }, runs[3] = { 0 };
    size_t abi[3] = { 0 }, img[3] = { 0 }, mem_bad[3] = { 0 }, sum_m0 = 0, sum_nan = 0;
    int printed[3] = { 0 }, printed5[3][NCK] = { { 0 } };
#ifdef REF_FUSED
    size_t nform[3] = { 0 }, fdiff[3] = { 0 };         /* configurations, and those where the model differs from the dump */
#endif
#endif
    for (int k = 0; k < 3; k++) {
        int lo = k == 0 ? 4 : 5, hi = k == 0 ? 4 : k == 1 ? maxlg8 : maxlgt;
        for (int lg = lo; lg <= hi; lg++) for (int inv = 0; inv <= 1; inv++) {
            size_t n = (size_t) 1 << lg, nw = k == 0 ? 32 : 2 * n, ntw = k == 0 ? 8 : 3 * n / 4;
            size_t nreg = k == 0 ? 4 : 8, woff = k == 0 ? 0 : 2 * (size_t) wsis[inv][lg - 4];
            if (woff + ntw > tlen[inv]) { printf("ws slice beyond the table\n"); return 3; }
            uint32_t *d[2], *w[2];
            for (int L = 0; L < 2; L++) {
                d[L] = galloc(4 * nw, RZ, L, mis, L ? "data_L1_start" : "data_L0_end");
                w[L] = galloc(4 * ntw, 0, L, 0, L ? "ws_L1_start" : "ws_L0_end");
            }
            uint32_t *in = malloc(4 * nw), *wc = malloc(4 * ntw), *o32 = malloc(4 * nw);
#ifdef __aarch64__
            uint32_t *ref = malloc(4 * nw);
            size_t s_cfg = 0, s_fail = 0, s_dw = 0, s_db = 0;
            ckstat z[NCK];                             /* the mode s5: this size and direction */
            memset(z, 0, sizeof z);
#endif
            for (int pat = 0; pat < NPAT; pat++) for (int tw = 0; tw < NTW; tw++) for (int rep = 0; rep < (k == 0 ? reps : 1); rep++) {
                rs = 0x2545f491u ^ (uint32_t) (lg * 0x9e3779b1u) ^ (uint32_t) (inv * 977) ^ (uint32_t) (pat * 7717) ^
                     (uint32_t) (tw * 104729) ^ (uint32_t) (k * 0x51ed27u) ^ (uint32_t) (rep * 0x632be5abu);
                fill(in, nw, nreg, pat);
                fill_tw(wc, ntw, tab[inv] + woff, tw);
                int special = pat == 2 || pat == 6;
                snprintf(CUR, sizeof CUR, "%s n=%zu %s P%d T%d rep %d", KN[k], k == 0 ? (size_t) 16 : n, inv ? "inv" : "fwd", pat, tw, rep);
#ifndef __aarch64__
                (void) special;                        /* A32 NEON always runs under StandardFPCR */
                for (int L = 0; L < 2; L++) {
                    memcpy(d[L], in, 4 * nw); memcpy(w[L], wc, 4 * ntw);
                    unsigned char *rz = L == 0 ? (unsigned char *) d[L] - RZ : (unsigned char *) (d[L] + nw);
                    memset(rz, 0xa5, RZ);
                    if (k == 0) ((fx4) KF[k][inv])((float *) d[L], (const float *) w[L]);
                    else ((fx8) KF[k][inv])((float *) d[L], n, (const float *) w[L]);
                    size_t rzb = 0; for (int i = 0; i < RZ; i++) rzb += rz[i] != 0xa5;
                    size_t pd = gcheck();
                    a32_bad += rzb != 0 || pd != 0 || memcmp(w[L], wc, 4 * ntw) != 0;
                }
                a32_bad += memcmp(d[0], d[1], 4 * nw) != 0;
                a32_cfg++;
                fwrite(d[0], 4, nw, DF);
#else
                xread(o32, 4, nw);
#ifdef REF_FUSED
                memcpy(ref, in, 4 * nw);               /* the reference of the fused form, in the place of ARM32's words */
                set_fpcr(0x03000000u);
                if (k == 0) ref_static_x4((float *) ref, (const float *) wc, inv); else ref_static_x8((float *) ref, n, (const float *) wc, inv, k == 2);
                set_fpcr(0);
                nform[k]++; fdiff[k] += memcmp(ref, o32, 4 * nw) != 0;
                memcpy(o32, ref, 4 * nw);
#endif
                int ck[2], nck = 0;                    /* the checks of this configuration */
                if (!s5) ck[nck++] = special ? CK_FZDN : CK_S4;
                else if (special) { ck[nck++] = CK_FZDN; ck[nck++] = CK_DN0; }
                else if (pat == 4 || pat == 5 || pat == 7) ck[nck++] = CK_RM;
                for (int c = 0; c < nck; c++) {
                    uint64_t fpcr = CK_FPCR[ck[c]];
                    if (s5) snprintf(CUR, sizeof CUR, "%s %s n=%zu %s P%d T%d rep %d", CK_NAME[ck[c]], KN[k], k == 0 ? (size_t) 16 : n,
                                     inv ? "inv" : "fwd", pat, tw, rep);
                    size_t cd = 0, cb = 0, cd0 = 0, cb0 = 0, rzb = 0, wsb = 0, pad = 0; unsigned can = 0, fpbad = 0;
                    for (int L = 0; L < 2; L++) {
                        memcpy(d[L], in, 4 * nw); memcpy(w[L], wc, 4 * ntw);
                        unsigned char *rz = L == 0 ? (unsigned char *) d[L] - RZ : (unsigned char *) (d[L] + nw);
                        memset(rz, 0xa5, RZ);
                        set_fpcr(fpcr);
                        can |= run_canary(KF[k][inv], d[L], k == 0 ? (const void *) w[L] : (const void *) n, k == 0 ? (const void *) 0x5eed : w[L],
                                          0x10000u * (uint64_t) cfg[k] + 0x1000u * (uint64_t) c + 0x100u * (uint64_t) k + 17u * (uint64_t) L + 1u, k == 0);
                        fpbad |= fpcr_in != fpcr;
                        set_fpcr(0);
                        for (size_t i = 0; i < nw; i++) if (d[L][i] != o32[i]) { cd++; cb += (size_t) __builtin_popcount(d[L][i] ^ o32[i]); }
                        if (L == 0) { cd0 = cd; cb0 = cb; }
                        for (int i = 0; i < RZ; i++) rzb += rz[i] != 0xa5;
                        pad += gcheck();
                        wsb += memcmp(w[L], wc, 4 * ntw) != 0;
                        words[k] += nw; runs[k]++;
                    }
                    memcpy(ref, in, 4 * nw);
                    set_fpcr(fpcr);
                    if (k == 0) ref_static_x4((float *) ref, (const float *) wc, inv); else ref_static_x8((float *) ref, n, (const float *) wc, inv, k == 2);
                    fpbad |= get_fpcr() != fpcr;
                    set_fpcr(0);
                    int bad = rzb || pad || wsb || can;
                    if (!s5) {                         /* stage S4: against ARM32 and ref.c */
                        size_t rd = 0; for (size_t i = 0; i < nw; i++) { rd += ref[i] != o32[i]; sum_m0 += o32[i] == 0x80000000u; sum_nan += ISNAN(o32[i]); }
                        bad |= cd || rd;
                        fails[k] += bad; dw[k] += cd; db[k] += cb; refd[k] += rd != 0;
                        abi[k] += (can & 0x3fffffu) != 0; img[k] += (can & 0xc00000u) != 0; mem_bad[k] += rzb || pad || wsb;
                        s_cfg++; s_fail += bad; s_dw += cd; s_db += cb;
                        if (bad && printed[k] < 8) {   /* the first 8 failing configs of each kernel */
                            printed[k]++;
                            printf("  FAIL %s FPCR=%08llx: words differing %zu (%zu bits), ref.c %zu, red zone %zu, pad %zu, ws changed %zu, canary %06x\n",
                                   CUR, (unsigned long long) fpcr, cd, cb, rd, rzb, pad, wsb, can);
                        }
                        continue;
                    }
                    /* stage S5, as in xh_o.c */
                    ckstat *s = &z[ck[c]];
                    size_t dr = 0, cw = 0, lay = 0, an = 0, ao = 0, nb = 0;
                    for (int L = 0; L < 2; L++)
                        for (size_t i = 0; i < nw; i++) {
                            uint32_t x = d[L][i], r = ref[i];
                            if (ck[c] == CK_DN0 ? canon(x) != canon(r) : x != r) dr++;
                            else if (x != r) cw++;      /* dn0: equal only after canonicalisation */
                        }
                    for (size_t i = 0; i < nw; i++) {
                        lay += d[0][i] != d[1][i]; nb += ISNAN(d[0][i]) && ISNAN(ref[i]);
                        if (d[0][i] != o32[i]) { if (ISNAN(d[0][i]) && ISNAN(o32[i])) an++; else ao++; }
                    }
                    bad |= dr || lay || fpbad;
                    if (ck[c] == CK_FZDN) bad |= cd != 0;
                    s->cfg++; s->runs += 2; s->words += 2 * nw; s->fails += bad; s->dw += cd; s->db += cb; s->anan += an; s->aoth += ao;
                    s->acfg += cd0 != 0; s->dref += dr; s->canw += cw; s->canc += cw != 0; s->lay += lay; s->nan += nb;
                    if (bad && printed5[k][ck[c]] < 8) {   /* the first 8 failing configs of each kernel and check */
                        printed5[k][ck[c]]++;
                        printf("  FAIL %s FPCR=%08llx: vs ref.c %zu (canonicalised %zu), layouts %zu, vs ARM32 L0 %zu (%zu bits; both NaN %zu, "
                               "other %zu), red zone %zu, pad %zu, ws changed %zu, canary %06x, FPCR %s\n", CUR, (unsigned long long) fpcr,
                               dr, cw, lay, cd0, cb0, an, ao, rzb, pad, wsb, can, fpbad ? "LOST" : "ok");
                    }
                }
                cfg[k]++;
#endif
            }
#ifdef __aarch64__
            if (!s5)
                printf("%-4s n=%-7zu %s: %3zu configs, %zu runs, words differing %zu (%zu bits), failing configs %zu\n",
                       KN[k], k == 0 ? (size_t) 16 : n, inv ? "inv" : "fwd", s_cfg, 2 * s_cfg, s_dw, s_db, s_fail);
            for (int c = CK_FZDN; s5 && c < NCK; c++) {
                printf("%-4s %-4s n=%-7zu %s: %4zu configs, %zu runs, vs ref.c %zu differing (canonicalised %zu in %zu configs), "
                       "layouts %zu, vs ARM32 %zu (both NaN %zu, other %zu, in %zu configs), failing configs %zu\n", CK_NAME[c], KN[k],
                       k == 0 ? (size_t) 16 : n, inv ? "inv" : "fwd", z[c].cfg, z[c].runs, z[c].dref, z[c].canw, z[c].canc, z[c].lay,
                       z[c].dw, z[c].anan, z[c].aoth, z[c].acfg, z[c].fails);
                ck_add(&CS[k][c], &z[c]);
            }
            free(ref);
#endif
            free(in); free(wc); free(o32);
            gfree_all();
        }
    }
#ifndef __aarch64__
    if (fclose(DF)) { fprintf(stderr, "cannot write %s\n", argv[1]); return 2; }
    fprintf(stderr, "xh_x48 ARM32: reference written for %zu configs (2 layouts each); configs with red-zone or gap "
            "writes, ws changes or layout-dependent output: %zu\n", a32_cfg, a32_bad);
    return a32_bad != 0;
#else
    { int extra = fgetc(DF); if (extra != EOF) { printf("the dump of the ARM32 side has trailing data\n"); return 4; } }
    fclose(DF);
#ifdef REF_FUSED
    printf("SUMMARY fused form: the model differs from ARM32 in x4 %zu of %zu, x8 %zu of %zu, x8_t %zu of %zu configs\n",
           fdiff[0], nform[0], fdiff[1], nform[1], fdiff[2], nform[2]);
#endif
    if (s5) {
        size_t sf = 0;
        for (int c = CK_FZDN; c < NCK; c++) {
            ckstat t;
            memset(&t, 0, sizeof t);
            for (int k = 0; k < 3; k++) { ck_print(KN[k], c, off, &CS[k][c]); ck_add(&t, &CS[k][c]); }
            ck_print("xh_x48", c, off, &t);
            sf += t.fails;
        }
        return sf != 0;
    }
    size_t T = 0, F = 0, R = 0, Wd = 0, DW = 0, DB = 0;
    for (int k = 0; k < 3; k++) {
        printf("SUMMARY %-4s: %zu configs, %zu kernel runs, %zu words compared with ARM32 (+ ref.c), differing words %zu, "
               "differing bits %zu, configs with ref.c != ARM32 %zu, ABI/FPCR canary %zu, image (v8-v15 high, x4 v24-v31) %zu, "
               "red zone/gap/ws %zu, failing configs %zu\n", KN[k], cfg[k], runs[k], words[k], dw[k], db[k], refd[k], abi[k], img[k],
               mem_bad[k], fails[k]);
        T += cfg[k]; F += fails[k]; R += runs[k]; Wd += words[k]; DW += dw[k]; DB += db[k];
    }
    printf("SUMMARY xh_x48: base offset %zu B, %zu configs (x4 %zu, x8 %zu, x8_t %zu), %zu kernel runs, %zu words compared with "
           "ARM32 (+ ref.c), differing words %zu, differing bits %zu, -0 words %zu, NaN words %zu, failing configs %zu\n",
           off, T, cfg[0], cfg[1], cfg[2], R, Wd, DW, DB, sum_m0, sum_nan, F);
    return F != 0;
#endif
}
