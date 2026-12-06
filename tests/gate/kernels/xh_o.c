/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* xh_o.c -- union harness of the kernel gate (stage S4) for the AArch64 neon_static_o (tools/neon64/gen_dsplit.py
 * --func o).
 *
 * One source, two targets:
 *   ARM32   (qemu-arm, -marm), linked against the reference a32 (b22d839, NEON static assembly): runs the UNMODIFIED
 *           neon_static_o_{f,i} (src/neon_static.s) with in and out 64-byte aligned (its :128 loads fault otherwise)
 *           and writes, to the dump file, the plan data of every size and direction (offsets[], i0, i1, the real ee_ws
 *           and oe_ws) and every output word.
 *   AArch64 (qemu-aarch64 -cpu cortex-a53): reads the dump, runs the kernel under test neon_static_o_{f,i} twice per
 *           configuration through the oracle's canary trampoline (oracle/canary64.S; two memory layouts, different
 *           garbage in every caller-saved register) with in and out at the base offset given, plus ref_static_o
 *           (oracle/ref.c), and compares every word with the ARM32 words bit for bit (words and differing bits are
 *           counted). Base offset 64: in and out 64-byte aligned, as on ARM32; 16 or 4: that many bytes after a 64-byte
 *           boundary. It links no FFTS library: its plan layout is the work tree's (ffts_internal.h), checked against
 *           the offsets the kernels load (ffts_asm_offsets.h).
 *   usage: ARM32 xh_o <dump-out> [maxlg]   (default 17)
 *          AArch64 xh_o <dump-in> [base offset 64|16|4 [s5]]   (default 64; s5: the special-value mode, below)
 *
 * Union of both earlier input sets plus new stressors:
 *   plans:    real ffts_init_1d plans of the ARM32 side (offsets, i0, i1, N), N = 2^5 .. 2^maxlg (odd log2), f and i.
 *             They already hold the loop counts a synthetic plan would add for o: i0 = i1 + 1 != i1 at every N, and
 *             i1 = 0 (the skip of both i1 loops) at N = 32.
 *             The parity grid G, after the real plans and independent of maxlg: every (i0, i1) in {1..5} x {0..4},
 *             f and i, on a synthetic plan of N = 16*(i0 + 1 + 2*i1) = 32..224 (not a power of two: the kernels use
 *             N only as the stream stride) whose offsets[] are a pseudo-random permutation of the N/8 64-byte blocks
 *             of out (grid_offsets), so every out word is still written exactly once; T0 are the real twiddles of the
 *             2^5 plan of the direction. Real plans have odd i0 and even i1, so the kernel paths of the other
 *             parities (an odd i1, the four-leaf kernels' two-leaf tails of OO and EE2) run only here.
 *             The kernel gets a COPY of the plan: every byte is 0xA5 (n_luts, i2 and every other unused field) except
 *             N, offsets, ee_ws, oe_ws, i0, i1 and the pointers o must not read: ws, is, ws_is and lastlut point to a
 *             PROT_NONE page, and eo_ws to its own guarded twiddles whose contents differ from oe_ws (in a real plan
 *             both are one pointer), so that a kernel that loads eo_ws instead of oe_ws gives a different output.
 *             The copy must be unchanged after the call;
 *   twiddles: T0 real w_data values, T1 random per-lane fp-safe, T2 random per-lane |w| in [0.5, 2);
 *   inputs:   P0 wide normal + +-0, P1 P0 + exact cross-stream cancellations,
 *             P2 specials, P3 narrow [0.5, 2), P4 sparse +-0/+-1/+-2,
 *             P5 dense fp-safe with +-copies, P6 sparse specials, P7 narrow + cross-stream cancellations;
 *   memory:   layout L0: in, out, offsets[], ee_ws, oe_ws and the eo_ws twiddles each END exactly at a PROT_NONE page
 *             (an over-read faults), out has a 256-byte red zone in front; layout L1: each STARTS right after a
 *             PROT_NONE page, out has the red zone behind. At base offset 16 or 4, in and out lie 64 - offset (L0) or
 *             offset (L1) bytes away from their PROT_NONE page. Every other byte of each buffer's mapping (red zones,
 *             gaps) is 0xA5 and must stay so; every out word must be written; in, offsets[], twiddles and the plan
 *             copy must be unchanged;
 *   ABI:      x18-x29, d8-d15 seeded and checked, SP and FPCR checked; caller-saved x3-x16, v0-v31 filled with
 *             garbage that differs between the two calls (the output must not depend on it).
 * FPCR (A64 only; A32 NEON always uses StandardFPCR: DN and FZ set, round to nearest, A32 shared_pseudocode.txt:430):
 * the default mode (gate stage S4) runs the FP-safe patterns under FPCR = 0 and P2/P6 under FZ|DN. The special-value
 * mode s5 (gate stage S5) runs, in the same two layouts and through the same canary, only these checks:
 *   fzdn  P2/P6 under FPCR = FZ|DN: bit-identical to ARM32 and to ref.c under FZ|DN;
 *   dn0   P2/P6 under FPCR = 0 (subnormals neither flushed on input nor on output, A64 shared_pseudocode.txt:5440,5368;
 *         NaN operands propagated instead of the default NaN, :5332): identical to ref.c under FPCR = 0 after NaN
 *         canonicalisation (every NaN, of any sign and payload, becomes one pattern; ref.c performs the same operations
 *         but does not keep the kernel's NaN operand order, so its NaN payloads may differ), and the two layouts
 *         bit-identical to each other;
 *   rm    P4/P5/P7 under FPCR.RMode = RM (round towards minus infinity, :5384,5212): bit-identical to ref.c under RM;
 * each with the FPCR it set in force at every kernel call (as the canary read it) and after every ref.c call. The words
 * that differ from ARM32 under dn0 and rm are counted: they show that the mode took effect.
 * Test-only builds for the gate's negative controls: -DXH_PLANT_FPCR0 runs the fzdn check under FPCR = 0;
 * -DXH_PLANT_RAW compares the dn0 check without NaN canonicalisation.
 * A SIGSEGV handler names the configuration and the region that was hit before exiting with status 139.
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

static const int LG[] = { 5, 7, 9, 11, 13, 15, 17 };
#define NLG ((int)(sizeof LG / sizeof LG[0]))
#define NGRID 25                          /* the parity grid: (i0, i1) = (1 + g / 5, g % 5), g < NGRID */
#define NPAT 8
#define NTW 3
#define SENT 0x7fc0deadu
#define RZ 256

/* ---------------- deterministic integer-only generators ---------------- */
static uint32_t rs;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static uint32_t w_wide(void)            /* pattern 0 */
{
    uint32_t r = rnd(), sign = (rnd() & 1u) << 31, man = rnd() & 0x7fffffu;
    if (r % 16 == 0) return 0;
    if (r % 16 == 1) return 0x80000000u;
    return sign | ((127u - 20u + rnd() % 41u) << 23) | man;
}
static uint32_t w_special_a(void)       /* pattern 2 */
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
static uint32_t w_fpsafe(void)          /* fp_safe: |x| in [2^-9, 2^7), +-0, small integers */
{
    uint32_t k = rnd() & 15;
    if (k == 0) return 0u;
    if (k == 1) return 0x80000000u;
    if (k == 2) { static const uint32_t I[9] = { 0xc0800000u, 0xc0400000u, 0xc0000000u, 0xbf800000u, 0, 0x3f800000u,
                                                 0x40000000u, 0x40400000u, 0x40800000u }; return I[rnd() % 9]; }
    return (rnd() & 0x807fffffu) | ((118u + rnd() % 16) << 23);
}
static uint32_t w_sparse(void)          /* sparse */
{
    uint32_t k = rnd() & 7;
    if (k < 3) return 0u;
    if (k < 6) return 0x80000000u;
    return ((k == 6) ? 0x3f800000u : 0x40000000u) ^ ((rnd() & 1) << 31);
}
static uint32_t w_special_b(void)       /* sparse special */
{
    uint32_t k = rnd() & 63, sg = (rnd() & 1) << 31;
    if (k == 0) return sg | (rnd() & 0x007fffffu);
    if (k == 1) return sg | 0x7f800000u;
    if (k == 2) return sg | 0x7f800000u | ((rnd() & 0x007fffffu) | 1u);
    if (k == 3) return sg | ((250u + rnd() % 5) << 23) | (rnd() & 0x007fffffu);
    if (k >= 4 && k < 16) return sg | ((1u + rnd() % 3) << 23) | (rnd() & 0x007fffffu);
    return w_fpsafe();
}
static void fill(uint32_t *w, size_t N, int pat)
{
    size_t n = 2 * N, S = N / 4;                     /* floats per input stream (8 streams) */
    for (size_t i = 0; i < n; i++)
        switch (pat) {
        case 0: case 1: w[i] = w_wide(); break;
        case 2: w[i] = w_special_a(); break;
        case 3: case 7: w[i] = w_narrow(); break;
        case 4: w[i] = w_sparse(); break;
        case 5: w[i] = (i > 0 && (rnd() & 7) == 0) ? w[rnd() % i] ^ ((rnd() & 1) << 31) : w_fpsafe(); break;
        default: w[i] = w_special_b(); break;
        }
    if (pat == 1 || pat == 7)                        /* stream k element := +-(stream j element), j < k */
        for (size_t k = 1; k < 8; k++)
            for (size_t i = 0; i < S; i++)
                if (rnd() % 3 == 0) { size_t j = rnd() % k; w[k * S + i] = w[j * S + i] ^ ((rnd() & 1u) << 31); }
}
static void fill_tw(uint32_t *ee, uint32_t *oe, const uint32_t *real_ee, const uint32_t *real_oe, int tw)
{
    for (int i = 0; i < 4; i++) {
        ee[i] = tw == 0 ? real_ee[i] : tw == 1 ? w_fpsafe() : w_narrow();
        oe[i] = tw == 0 ? real_oe[i] : tw == 1 ? w_fpsafe() : w_narrow();
    }
}

/* the offsets[] of the parity grid's plan g: a permutation of the no = N/8 64-byte blocks of out (in floats: 0, 16,
 * ..., 2N - 16), shuffled by the generator above (Fisher-Yates), the same on both sides */
static void grid_offsets(ptrdiff_t *o, size_t no, int g, int inv)
{
    rs = 0x6b43a9b5u ^ (uint32_t) (g * 0x9e3779b1u) ^ (uint32_t) (inv * 977);
    for (size_t k = 0; k < no; k++) o[k] = (ptrdiff_t) (16 * k);
    for (size_t k = no - 1; k > 0; k--) { size_t j = rnd() % (k + 1); ptrdiff_t t = o[k]; o[k] = o[j]; o[j] = t; }
}

/* the eo_ws twiddles of the kernel's plan: 1.5, -0.75, 1.25, -1.75, unlike any oe_ws the harness gives */
static const uint32_t DECOY[4] = { 0x3fc00000u, 0xbf400000u, 0x3fa00000u, 0xbfe00000u };

/* ---------------- guarded memory ---------------- */
typedef struct { unsigned char *map, *lo, *hi, *p; size_t total, bytes; const char *name; } gbuf;
static gbuf G_ALL[64]; static int nG;
static size_t PG;
/* layout 0: [extra][bytes][gap] | PROT_NONE ; layout 1: PROT_NONE | [gap][bytes][extra]. mis = 0: no gap (the buffer
 * is flush with the PROT_NONE page); mis = 16 or 4: the buffer starts mis bytes after a 64-byte boundary (bytes must be
 * a multiple of 64), gap = 64 - mis (L0) or mis (L1). Every byte of the mapping outside the buffer is 0xA5. */
static void *galloc(size_t bytes, size_t extra, int layout, size_t mis, const char *name)
{
    size_t gap = mis == 0 ? 0 : layout == 0 ? 64 - mis : mis;
    size_t total = ((bytes + extra + gap + PG - 1) / PG) * PG + PG;
    unsigned char *b = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (b == MAP_FAILED || nG == 64) { perror("mmap"); exit(9); }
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
static unsigned char *NOPAGE;             /* PROT_NONE: target of the plan pointers o must not read */
static char CUR[160];                     /* current configuration, for the SIGSEGV report */
static void on_segv(int sig, siginfo_t *si, void *uc)
{
    (void) sig; (void) uc;
    char buf[400]; const char *what = "unmapped";
    unsigned char *a = (unsigned char *) si->si_addr;
    if (a >= NOPAGE && a < NOPAGE + PG) what = "plan_poison_page";   /* ws, is, ws_is or lastlut dereferenced */
    for (int i = 0; i < nG; i++)
        if (a >= G_ALL[i].map && a < G_ALL[i].map + G_ALL[i].total) { what = G_ALL[i].name; break; }
    int n = snprintf(buf, sizeof buf, "SIGSEGV at %p region=%s during: %s\n", (void *) a, what, CUR);
    if (n > 0) { ssize_t w = write(1, buf, (size_t) n); (void) w; }
    _exit(139);
}

#define XH_MAGIC 0x4f314858u                /* "XH1O": the dump of this harness */
#ifdef __aarch64__
#include <stddef.h>
#include "ref.h"
#include "ffts_asm_offsets.h"
_Static_assert(offsetof(ffts_plan_t, offsets) == FFTS_PLAN_OFFSETS, "plan offset: offsets");
_Static_assert(offsetof(ffts_plan_t, oe_ws) == FFTS_PLAN_OE_WS, "plan offset: oe_ws");
_Static_assert(offsetof(ffts_plan_t, eo_ws) == FFTS_PLAN_EO_WS, "plan offset: eo_ws");
_Static_assert(offsetof(ffts_plan_t, ee_ws) == FFTS_PLAN_EE_WS, "plan offset: ee_ws");
_Static_assert(offsetof(ffts_plan_t, i0) == FFTS_PLAN_I0, "plan offset: i0");
_Static_assert(offsetof(ffts_plan_t, i1) == FFTS_PLAN_I1, "plan offset: i1");
_Static_assert(offsetof(ffts_plan_t, N) == FFTS_PLAN_N, "plan offset: N");
typedef void (*kfn)(ffts_plan_t *, const void *, void *);
extern void neon_static_o_f(ffts_plan_t *, const void *, void *);
extern void neon_static_o_i(ffts_plan_t *, const void *, void *);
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
/* returns a bit mask of ABI violations; 0 = clean */
static unsigned run_canary(kfn fn, ffts_plan_t *p, const void *in, void *out, uint64_t seed)
{
    uint64_t st[200];
    sm = seed;
    for (int i = 0; i < 96; i++) st[i] = r64();
    for (int i = 0; i < 96; i++) if (i >= 32) {                    /* vector garbage: mostly sNaN/qNaN/Inf patterns */
        uint64_t k = r64() & 3;
        if (k == 0) st[i] = 0x7fa000017fa00001ull ^ (r64() & 0x003fffff003fffffull);
        else if (k == 1) st[i] = 0xff800000ff800000ull;
    }
    for (int r = 18; r <= 29; r++) st[r] = 0xc0de000000000000ull | ((uint64_t) r << 40) | (seed & 0xffffffffu);
    for (int k = 8; k <= 15; k++) st[32 + 2 * k] = 0xd00d000000000000ull | ((uint64_t) k << 40) | (seed & 0xffffffffu);
    g1_canary_call((void *) fn, p, in, out, st);
    fpcr_in = st[197];
    unsigned bad = 0;
    for (int r = 0; r < 12; r++) if (st[100 + r] != st[18 + r]) bad |= 1u << r;           /* x18..x29 */
    for (int k = 0; k < 8; k++) if (st[132 + 2 * (8 + k)] != st[32 + 2 * (8 + k)]) bad |= 1u << (12 + k);   /* d8..d15 */
    if (st[196] != 0) bad |= 1u << 20;                                                     /* SP */
    if (st[197] != st[198]) bad |= 1u << 21;                                               /* FPCR */
    return bad;
}
#define ISNAN(w) (((w) & 0x7f800000u) == 0x7f800000u && ((w) & 0x7fffffu))
static size_t ndiff(const uint32_t *a, const uint32_t *b, size_t n) { size_t c = 0; for (size_t i = 0; i < n; i++) c += a[i] != b[i]; return c; }
/* the checks of a configuration: s4 (FP-safe patterns, FPCR = 0) and fzdn (P2/P6) in the default mode; fzdn, dn0 and rm
 * in the mode s5 (see the top of this file). FPCR bits as in StandardFPCR: DN 25, FZ 24, RMode 23:22 (0b10 = RM). */
enum { CK_S4, CK_FZDN, CK_DN0, CK_RM, NCK };
static const char *const CK_NAME[NCK] = { "s4", "fzdn", "dn0", "rm" };
#ifdef XH_PLANT_FPCR0
static const uint64_t CK_FPCR[NCK] = { 0, 0, 0, 0x00800000u };            /* negative control: fzdn under FPCR = 0 */
#else
static const uint64_t CK_FPCR[NCK] = { 0, 0x03000000u, 0, 0x00800000u };
#endif
/* NaN canonicalisation (dn0): every NaN becomes the default NaN pattern, every other word stays */
#ifdef XH_PLANT_RAW
static uint32_t canon(uint32_t w) { return w; }                          /* negative control: no canonicalisation */
#else
static uint32_t canon(uint32_t w) { return ISNAN(w) ? 0x7fc00000u : w; }
#endif
/* the totals of one check of the mode s5: configurations, kernel runs, words, failing configurations; words and bits that
 * differ from ARM32 (both layouts), and of layout 0's such words those that are NaN on both sides and the others, and
 * the configurations with any; words that differ from ref.c (after canonicalisation in dn0), words that are equal only
 * after canonicalisation and their configurations; words that differ between the layouts; words that are NaN in the
 * kernel's (layout 0) and in ref.c's output */
typedef struct { size_t cfg, runs, words, fails, dw, db, anan, aoth, acfg, dref, canw, canc, lay, nan; } ckstat;
static ckstat CS[NCK];
#else
extern void neon_static_o_f(ffts_plan_t *, const void *, void *);
extern void neon_static_o_i(ffts_plan_t *, const void *, void *);
#endif

/* the plan data of one size and direction, as the ARM32 side writes it to the dump */
typedef struct { uint32_t magic, lg, inv, i0, i1, no; } plan_hdr;

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);     /* every finished line is out before a fault ends the process */
    if (argc < 2) { printf("usage: xh_o <dump file> [maxlg (ARM32 side) | base offset 64|16|4 [s5] (AArch64 side)]\n"); return 2; }
    PG = (size_t) sysconf(_SC_PAGESIZE);
    NOPAGE = mmap(NULL, PG, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (NOPAGE == MAP_FAILED) { perror("mmap"); return 9; }
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_sigaction = on_segv; sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL); sigaction(SIGBUS, &sa, NULL);
#ifdef __aarch64__
    size_t off = argc > 2 ? (size_t) atoi(argv[2]) : 64, mis = off % 64;
    if (off != 64 && off != 16 && off != 4) { printf("xh_o: the base offset must be 64, 16 or 4\n"); return 2; }
    int s5 = argc > 3 && strcmp(argv[3], "s5") == 0;
    if (argc > 4 || (argc > 3 && !s5)) { printf("xh_o: the only mode is s5\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { printf("%s missing\n", argv[1]); return 2; }
    uint32_t hdr[2];
    if (fread(hdr, 4, 2, f) != 2 || hdr[0] != XH_MAGIC) { printf("%s: not a dump of xh_o\n", argv[1]); return 4; }
    int maxlg = (int) hdr[1];
    size_t fails = 0, configs = 0, words = 0, bits = 0, dwords = 0, runs = 0;
    size_t sum_minus0 = 0, sum_nan = 0, grid_cfg = 0;
#else
    size_t mis = 0;                                    /* ARM32: in and out 64-byte aligned */
    int maxlg = argc > 2 ? atoi(argv[2]) : 17;
    FILE *f = fopen(argv[1], "wb");
    if (!f) return 2;
    { uint32_t hdr[2] = { XH_MAGIC, (uint32_t) maxlg }; fwrite(hdr, 4, 2, f); }
    size_t a32_bad = 0, a32_cfg = 0;
#endif
    /* the plans: the real plans (a < NLG, up to maxlg), then the parity grid (a = NLG + g), each forward and inverse */
    for (int a = 0; a < NLG + NGRID; a++) for (int inv = 0; inv <= 1; inv++) {
        int grid = a >= NLG, g = a - NLG, lg = grid ? 0 : LG[a];
        if (!grid && lg > maxlg) continue;
        size_t gi0 = grid ? 1 + (size_t) g / 5 : 0, gi1 = grid ? (size_t) g % 5 : 0;
        size_t N = grid ? 16 * (gi0 + 1 + 2 * gi1) : (size_t) 1 << lg, nw = 2 * N, no = N / 8;
        uint32_t real_ee[4], real_oe[4];
        ptrdiff_t *offs0 = malloc(no * sizeof(ptrdiff_t));    /* the plan's offsets[] */
        plan_hdr h;
#ifdef __aarch64__
        int32_t *o32 = malloc(4 * no);
        if (fread(&h, sizeof h, 1, f) != 1 || fread(o32, 4, no, f) != no || fread(real_ee, 4, 4, f) != 4 ||
            fread(real_oe, 4, 4, f) != 4) { printf("%s short\n", argv[1]); return 4; }
        if (h.magic != XH_MAGIC || h.lg != (uint32_t) lg || h.inv != (uint32_t) inv || h.no != no ||
            (grid && (h.i0 != gi0 || h.i1 != gi1))) {
            printf("%s: unexpected plan record\n", argv[1]); return 4;
        }
        for (size_t i = 0; i < no; i++) offs0[i] = o32[i];
        free(o32);
        if (grid) {                                    /* the writer's permutation is the checker's */
            ptrdiff_t *gp = malloc(no * sizeof(ptrdiff_t));
            grid_offsets(gp, no, g, inv);
            if (memcmp(gp, offs0, no * sizeof(ptrdiff_t))) { printf("%s: unexpected grid offsets[]\n", argv[1]); return 4; }
            free(gp);
        }
#else
        ffts_plan_t *p = ffts_init_1d(grid ? (size_t) 1 << LG[0] : N, inv ? 1 : -1);
        if (!p) return 3;
        memcpy(real_ee, p->ee_ws, 16); memcpy(real_oe, p->oe_ws, 16);
        if (grid) grid_offsets(offs0, no, g, inv); else memcpy(offs0, p->offsets, no * sizeof(ptrdiff_t));
        h.magic = XH_MAGIC; h.lg = (uint32_t) lg; h.inv = (uint32_t) inv; h.i0 = (uint32_t) (grid ? gi0 : p->i0);
        h.i1 = (uint32_t) (grid ? gi1 : p->i1); h.no = (uint32_t) no;
        fwrite(&h, sizeof h, 1, f);
        for (size_t i = 0; i < no; i++) { int32_t v = (int32_t) offs0[i]; fwrite(&v, 4, 1, f); }
        fwrite(real_ee, 4, 4, f); fwrite(real_oe, 4, 4, f);
        ffts_free(p);
#endif
        if (h.i0 < 1 || 16 * ((size_t) h.i0 + 1 + 2 * (size_t) h.i1) != N) { printf("unexpected plan counts\n"); return 3; }
        const char *vt = grid ? "G " : "";             /* the grid's lines carry G after the direction */
        uint32_t *in[2], *out[2], *ee[2], *oe[2], *eo[2]; ptrdiff_t *offs[2];
        for (int L = 0; L < 2; L++) {
            in[L] = galloc(4 * nw, 0, L, mis, L ? "in_L1_start" : "in_L0_end");
            out[L] = galloc(4 * nw, RZ, L, mis, L ? "out_L1_start" : "out_L0_end");
            offs[L] = galloc(no * sizeof(ptrdiff_t), 0, L, 0, L ? "offsets_L1_start" : "offsets_L0_end");
            ee[L] = galloc(16, 0, L, 0, L ? "ee_ws_L1_start" : "ee_ws_L0_end");
            oe[L] = galloc(16, 0, L, 0, L ? "oe_ws_L1_start" : "oe_ws_L0_end");
            eo[L] = galloc(16, 0, L, 0, L ? "eo_ws_L1_start" : "eo_ws_L0_end");
            memcpy(offs[L], offs0, no * sizeof(ptrdiff_t));
            memcpy(eo[L], DECOY, 16);
        }
        ffts_plan_t q[2], q_copy[2];                   /* the kernel's plan: only offsets, oe_ws, ee_ws, i0, i1, N valid */
        for (int L = 0; L < 2; L++) {
            memset(&q[L], 0xa5, sizeof q[L]);
            q[L].N = N; q[L].offsets = offs[L]; q[L].ee_ws = ee[L]; q[L].oe_ws = oe[L]; q[L].i0 = h.i0; q[L].i1 = h.i1;
            q[L].eo_ws = eo[L]; q[L].ws = NOPAGE; q[L].is = (ptrdiff_t *) NOPAGE; q[L].ws_is = (size_t *) NOPAGE;
            q[L].lastlut = NOPAGE;
            memcpy(&q_copy[L], &q[L], sizeof q[L]);
        }
        uint32_t *in_copy = malloc(4 * nw);
#ifdef __aarch64__
        uint32_t *a32 = malloc(4 * nw), *ref = malloc(4 * nw), *o[2];
        for (int k = 0; k < 2; k++) o[k] = malloc(4 * nw);
#endif
        for (int pat = 0; pat < NPAT; pat++) for (int tw = 0; tw < NTW; tw++) {
            rs = 0x2545f491u ^ (uint32_t) (lg * 0x9e3779b1u) ^ (uint32_t) (inv * 977) ^ (uint32_t) (pat * 7717) ^ (uint32_t) (tw * 104729) ^
                 (grid ? (uint32_t) (g + 1) * 0x2c1b3c6du : 0u);
            fill(in[0], N, pat);
            fill_tw(ee[0], oe[0], real_ee, real_oe, tw);
            memcpy(in[1], in[0], 4 * nw); memcpy(in_copy, in[0], 4 * nw);
            memcpy(ee[1], ee[0], 16); memcpy(oe[1], oe[0], 16);
            uint32_t ee_c[4], oe_c[4];
            memcpy(ee_c, ee[0], 16); memcpy(oe_c, oe[0], 16);
            int special = pat == 2 || pat == 6;
            snprintf(CUR, sizeof CUR, "N=%zu %s %sP%d T%d i0=%u i1=%u", N, inv ? "inv" : "fwd", vt, pat, tw, h.i0, h.i1);
#ifdef __aarch64__
            if (fread(a32, 4, nw, f) != nw) { printf("%s short\n", argv[1]); return 4; }
            kfn K = inv ? neon_static_o_i : neon_static_o_f;
            int ck[2], nck = 0;                        /* the checks of this configuration */
            if (!s5) ck[nck++] = special ? CK_FZDN : CK_S4;
            else if (special) { ck[nck++] = CK_FZDN; ck[nck++] = CK_DN0; }
            else if (pat == 4 || pat == 5 || pat == 7) ck[nck++] = CK_RM;
            for (int c = 0; c < nck; c++) {
                uint64_t fpcr = CK_FPCR[ck[c]];
                if (s5) snprintf(CUR, sizeof CUR, "%s N=%zu %s %sP%d T%d i0=%u i1=%u", CK_NAME[ck[c]], N, inv ? "inv" : "fwd", vt, pat, tw, h.i0, h.i1);
                size_t d[2], db[2], unw[2], rzbad[2], pad[2], dref, nminus0 = 0, nnan = 0;
                unsigned canary[2], memchg[2], fpbad = 0;
                for (int k = 0; k < 2; k++) {          /* k = memory layout */
                    for (size_t i = 0; i < nw; i++) out[k][i] = SENT;
                    unsigned char *rz = k == 0 ? (unsigned char *) out[k] - RZ : (unsigned char *) (out[k] + nw);
                    memset(rz, 0xa5, RZ);
                    set_fpcr(fpcr);
                    canary[k] = run_canary(K, &q[k], in[k], out[k], 0x1000u * (uint64_t) configs + 0x100u * (uint64_t) c + 17u * (uint64_t) k + 1u);
                    fpbad |= fpcr_in != fpcr;
                    set_fpcr(0);
                    memcpy(o[k], out[k], 4 * nw);
                    d[k] = 0; db[k] = 0;
                    for (size_t i = 0; i < nw; i++) if (o[k][i] != a32[i]) { d[k]++; db[k] += (size_t) __builtin_popcount(o[k][i] ^ a32[i]); }
                    unw[k] = 0; for (size_t i = 0; i < nw; i++) unw[k] += o[k][i] == SENT;
                    rzbad[k] = 0; for (int i = 0; i < RZ; i++) rzbad[k] += rz[i] != 0xa5;
                    pad[k] = gcheck();
                    memchg[k] = (memcmp(in[k], in_copy, 4 * nw) != 0) | (memcmp(offs[k], offs0, no * sizeof(ptrdiff_t)) != 0) << 1 |
                                (memcmp(ee[k], ee_c, 16) != 0 || memcmp(oe[k], oe_c, 16) != 0 || memcmp(eo[k], DECOY, 16) != 0) << 2 |
                                (memcmp(&q[k], &q_copy[k], sizeof q[k]) != 0) << 3;
                    words += nw; bits += db[k]; dwords += d[k]; runs++;
                }
                set_fpcr(fpcr); ref_static_o(&q[0], in[0], ref, inv); fpbad |= get_fpcr() != fpcr; set_fpcr(0);
                for (size_t i = 0; i < nw; i++) { nminus0 += a32[i] == 0x80000000u; nnan += ISNAN(a32[i]); }
                int bad = 0;
                for (int k = 0; k < 2; k++) bad |= unw[k] || rzbad[k] || pad[k] || canary[k] || memchg[k];
                if (!s5) {                             /* stage S4: against ARM32 and ref.c */
                    dref = ndiff(ref, a32, nw);
                    bad |= dref != 0 || d[0] || d[1];
                    fails += bad; sum_minus0 += nminus0; sum_nan += nnan; grid_cfg += grid;
                    printf("N=%-7zu %s %sP%d T%d FPCR=%08llx i0=%-5u i1=%-5u | L0 diff=%zu (%zu bits) L1 diff=%zu (%zu bits) ref diff=%zu | "
                           "unwritten %zu/%zu redzone %zu/%zu pad %zu/%zu | canary %x/%x mem %x/%x | -0 %zu NaN %zu %s\n",
                           N, inv ? "inv" : "fwd", vt, pat, tw, (unsigned long long) fpcr, h.i0, h.i1, d[0], db[0], d[1], db[1], dref,
                           unw[0], unw[1], rzbad[0], rzbad[1], pad[0], pad[1], canary[0], canary[1], memchg[0], memchg[1], nminus0,
                           nnan, bad ? "FAIL" : "ok");
                    continue;
                }
                /* stage S5: fzdn against ARM32 and ref.c bit for bit; dn0 against ref.c after canonicalisation, the two
                   layouts bit for bit; rm against ref.c bit for bit */
                ckstat *s = &CS[ck[c]];
                size_t dr[2] = { 0, 0 }, cw = 0, lay = 0, an = 0, ao = 0, nb = 0;
                for (int k = 0; k < 2; k++)
                    for (size_t i = 0; i < nw; i++) {
                        uint32_t x = o[k][i], r = ref[i];
                        if (ck[c] == CK_DN0 ? canon(x) != canon(r) : x != r) dr[k]++;
                        else if (x != r) cw++;          /* dn0: equal only after canonicalisation */
                    }
                for (size_t i = 0; i < nw; i++) {
                    lay += o[0][i] != o[1][i]; nb += ISNAN(o[0][i]) && ISNAN(ref[i]);
                    if (o[0][i] != a32[i]) { if (ISNAN(o[0][i]) && ISNAN(a32[i])) an++; else ao++; }
                }
                bad |= dr[0] || dr[1] || lay || fpbad;
                if (ck[c] == CK_FZDN) bad |= d[0] || d[1];
                s->cfg++; s->runs += 2; s->words += 2 * nw; s->fails += bad; s->dw += d[0] + d[1]; s->db += db[0] + db[1];
                s->anan += an; s->aoth += ao; s->acfg += d[0] != 0; s->dref += dr[0] + dr[1]; s->canw += cw; s->canc += cw != 0;
                s->lay += lay; s->nan += nb;
                printf("%-4s N=%-7zu %s %sP%d T%d FPCR=%08llx i0=%-5u i1=%-5u | vs ref.c L0 %zu L1 %zu (canonicalised %zu) layouts %zu | "
                       "vs ARM32 L0 %zu (%zu bits; both NaN %zu, other %zu) L1 %zu | unwritten %zu/%zu redzone %zu/%zu pad %zu/%zu | "
                       "canary %x/%x FPCR %s mem %x/%x | NaN in both %zu %s\n",
                       CK_NAME[ck[c]], N, inv ? "inv" : "fwd", vt, pat, tw, (unsigned long long) fpcr, h.i0, h.i1, dr[0], dr[1], cw, lay,
                       d[0], db[0], an, ao, d[1], unw[0], unw[1], rzbad[0], rzbad[1], pad[0], pad[1], canary[0], canary[1],
                       fpbad ? "LOST" : "ok", memchg[0], memchg[1], nb, bad ? "FAIL" : "ok");
            }
            configs++;
#else
            (void) special;                            /* A32 NEON always runs under StandardFPCR */
            for (int L = 0; L < 2; L++) {
                for (size_t i = 0; i < nw; i++) out[L][i] = SENT;
                unsigned char *rz = L == 0 ? (unsigned char *) out[L] - RZ : (unsigned char *) (out[L] + nw);
                memset(rz, 0xa5, RZ);
                if (inv) neon_static_o_i(&q[L], in[L], out[L]); else neon_static_o_f(&q[L], in[L], out[L]);
                size_t unw = 0, rzb = 0;
                for (size_t i = 0; i < nw; i++) unw += out[L][i] == SENT;
                for (int i = 0; i < RZ; i++) rzb += rz[i] != 0xa5;
                int chg = memcmp(in[L], in_copy, 4 * nw) || memcmp(offs[L], offs0, no * sizeof(ptrdiff_t)) ||
                          memcmp(ee[L], ee_c, 16) || memcmp(oe[L], oe_c, 16) || memcmp(eo[L], DECOY, 16) ||
                          memcmp(&q[L], &q_copy[L], sizeof q[L]);
                size_t pd = gcheck();
                a32_bad += unw || rzb || pd || chg;
            }
            a32_bad += memcmp(out[0], out[1], 4 * nw) != 0;
            a32_cfg++;
            fwrite(out[0], 4, nw, f);
#endif
        }
#ifdef __aarch64__
        free(a32); free(ref); for (int k = 0; k < 2; k++) free(o[k]);
#endif
        gfree_all(); free(in_copy); free(offs0);
    }
#ifdef __aarch64__
    if (fgetc(f) != EOF) { printf("%s has trailing data\n", argv[1]); return 4; }
#endif
    fclose(f);
#ifdef __aarch64__
    if (s5) {
        size_t sf = 0;
        for (int c = CK_FZDN; c < NCK; c++) {
            ckstat *s = &CS[c];
            printf("SUMMARY xh_o S5 %s: base offset %zu B, FPCR %08llx, %zu configs, %zu kernel runs, %zu words, vs ref.c %zu differing "
                   "(canonicalised %zu in %zu configs), layouts %zu differing, vs ARM32 %zu differing (%zu bits; layout 0: both NaN %zu, "
                   "other %zu, in %zu configs), NaN in both %zu, failing configs %zu\n", CK_NAME[c], off, (unsigned long long) CK_FPCR[c],
                   s->cfg, s->runs, s->words, s->dref, s->canw, s->canc, s->lay, s->dw, s->db, s->anan, s->aoth, s->acfg, s->nan, s->fails);
            sf += s->fails;
        }
        return sf != 0;
    }
    printf("SUMMARY xh_o: base offset %zu B, %zu configs (real %zu, G parity grid %zu), %zu kernel runs, %zu words compared with "
           "ARM32 (+ ref.c), differing words %zu, differing bits %zu, -0 words %zu, NaN words %zu, failing configs %zu\n",
           off, configs, configs - grid_cfg, grid_cfg, runs, words, dwords, bits, sum_minus0, sum_nan, fails);
    return fails != 0;
#else
    printf("xh_o ARM32: reference written for %zu configs (2 layouts each); configs with unwritten words, red-zone or "
           "gap writes, input/plan changes, or layout-dependent output: %zu\n", a32_cfg, a32_bad);
    return a32_bad != 0;
#endif
}
