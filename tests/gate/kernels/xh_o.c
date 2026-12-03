/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* xh_o.c -- union harness of the kernel gate (stage S4) for the AArch64 neon_static_o (tools/neon64/gen_dsplit.py
 * --func o).
 *
 * One source, two targets:
 *   ARM32   (qemu-arm, -marm), linked against the reference a32 (b22d839, NEON static assembly): runs the UNMODIFIED
 *           neon_static_o_{f,i} (src/neon_static.s) and writes, to the dump file, the plan data of every size and
 *           direction (offsets[], i0, i1, the real ee_ws and oe_ws) and every output word.
 *   AArch64 (qemu-aarch64 -cpu cortex-a53): reads the dump, runs the kernel under test neon_static_o_{f,i} twice per
 *           configuration through the oracle's canary trampoline (oracle/canary64.S) with different garbage in every
 *           caller-saved register, plus ref_static_o (oracle/ref.c), and compares all of them with the ARM32 words bit
 *           for bit. It links no FFTS library: its plan layout is the work tree's (ffts_internal.h), checked against
 *           the offsets the kernels load (ffts_asm_offsets.h).
 *   usage: ARM32 xh_o <dump-out> [maxlg]   (default 17)      AArch64 xh_o <dump-in>
 *
 * Union of both earlier input sets plus new stressors:
 *   plans:    real ffts_init_1d plans of the ARM32 side (offsets, i0, i1, N), N = 2^5 .. 2^maxlg (odd log2), f and i;
 *             the kernel gets a COPY of the plan in which every field the o-function must not read (ws, eo_ws, is,
 *             ws_is, lastlut) is poisoned and every other byte is 0xA5; the copy must be unchanged after the call;
 *   twiddles: T0 real w_data values, T1 random per-lane fp-safe, T2 random per-lane |w| in [0.5, 2);
 *   inputs:   P0 wide normal + +-0, P1 P0 + exact cross-stream cancellations,
 *             P2 specials, P3 narrow [0.5, 2), P4 sparse +-0/+-1/+-2,
 *             P5 dense fp-safe with +-copies, P6 sparse specials, P7 narrow + cross-stream cancellations;
 *   memory:   in, offsets[], ee_ws and oe_ws each end exactly at a PROT_NONE page (an over-read faults);
 *             out ends at a PROT_NONE page and has a 256-byte red zone in front; every out word must be written;
 *             in, offsets[], twiddles and the plan copy must be unchanged;
 *   ABI:      x18-x29, d8-d15 seeded and checked, SP and FPCR checked; caller-saved x3-x16, v0-v31 filled with
 *             garbage that differs between the two calls (the output must not depend on it).
 * FPCR (A64 only; A32 NEON always uses StandardFPCR): 0 for FP-safe patterns, FZ|DN for P2/P6.
 * Info runs (A64 only, not compared with A32): P2/P6 under FPCR = 0 and P4/P5/P7 under FPCR.RMode = RM: the kernel
 * and ref.c must agree with each other if they perform the same IEEE operations in the same operand order.
 * Exit status (AArch64): 0 every configuration passed, 1 a configuration failed, 2-4 a missing, short or inconsistent
 * dump.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <sys/mman.h>
#include <unistd.h>
#include "ffts.h"
#include "ffts_internal.h"

static const int LG[] = { 5, 7, 9, 11, 13, 15, 17 };
#define NLG ((int)(sizeof LG / sizeof LG[0]))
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

/* ---------------- guarded memory: buffer ends exactly at a PROT_NONE page ---------------- */
static void *galloc(size_t bytes, size_t front)
{
    size_t pg = (size_t) sysconf(_SC_PAGESIZE), total = ((bytes + front + pg - 1) / pg) * pg + pg;
    unsigned char *b = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (b == MAP_FAILED || mprotect(b + total - pg, pg, PROT_NONE)) { perror("galloc"); exit(9); }
    return b + total - pg - bytes;
}
static void gfree(void *p, size_t bytes, size_t front)
{
    size_t pg = (size_t) sysconf(_SC_PAGESIZE), total = ((bytes + front + pg - 1) / pg) * pg + pg;
    munmap((unsigned char *) p + bytes + pg - total, total);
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
static uint64_t sm;
static uint64_t r64(void) { sm += 0x9e3779b97f4a7c15ull; uint64_t z = sm; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
                            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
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
    unsigned bad = 0;
    for (int r = 0; r < 12; r++) if (st[100 + r] != st[18 + r]) bad |= 1u << r;           /* x18..x29 */
    for (int k = 0; k < 8; k++) if (st[132 + 2 * (8 + k)] != st[32 + 2 * (8 + k)]) bad |= 1u << (12 + k);   /* d8..d15 */
    if (st[196] != 0) bad |= 1u << 20;                                                     /* SP */
    if (st[197] != st[198]) bad |= 1u << 21;                                               /* FPCR */
    return bad;
}
#define ISNAN(w) (((w) & 0x7f800000u) == 0x7f800000u && ((w) & 0x7fffffu))
static size_t ndiff(const uint32_t *a, const uint32_t *b, size_t n) { size_t c = 0; for (size_t i = 0; i < n; i++) c += a[i] != b[i]; return c; }
#else
extern void neon_static_o_f(ffts_plan_t *, const void *, void *);
extern void neon_static_o_i(ffts_plan_t *, const void *, void *);
#endif

/* the plan data of one size and direction, as the ARM32 side writes it to the dump */
typedef struct { uint32_t magic, lg, inv, i0, i1, no; } plan_hdr;

int main(int argc, char **argv)
{
    if (argc < 2) { printf("usage: xh_o <dump file> [maxlg (ARM32 side)]\n"); return 2; }
#ifdef __aarch64__
    FILE *f = fopen(argv[1], "rb");
    if (!f) { printf("%s missing\n", argv[1]); return 2; }
    uint32_t hdr[2];
    if (fread(hdr, 4, 2, f) != 2 || hdr[0] != XH_MAGIC) { printf("%s: not a dump of xh_o\n", argv[1]); return 4; }
    int maxlg = (int) hdr[1];
    size_t fails = 0, configs = 0, words = 0, runs = 0, info_cfg = 0, info_ds_ref = 0, info_ref_nonnan = 0;
    size_t sum_minus0 = 0, sum_nan = 0;
#else
    int maxlg = argc > 2 ? atoi(argv[2]) : 17;
    FILE *f = fopen(argv[1], "wb");
    if (!f) return 2;
    { uint32_t hdr[2] = { XH_MAGIC, (uint32_t) maxlg }; fwrite(hdr, 4, 2, f); }
    size_t a32_bad = 0;
#endif
    static const uint32_t poison[16] __attribute__((aligned(64))) = {
        0x7fa0bee0u, 0x7fa0bee1u, 0x7fa0bee2u, 0x7fa0bee3u, 0x7fa0bee4u, 0x7fa0bee5u, 0x7fa0bee6u, 0x7fa0bee7u,
        0x7fa0bee8u, 0x7fa0bee9u, 0x7fa0beeau, 0x7fa0beebu, 0x7fa0beecu, 0x7fa0beedu, 0x7fa0beeeu, 0x7fa0beefu };
    for (int a = 0; a < NLG && LG[a] <= maxlg; a++) for (int inv = 0; inv <= 1; inv++) {
        int lg = LG[a]; size_t N = (size_t) 1 << lg, nw = 2 * N, no = N / 8;
        uint32_t real_ee[4], real_oe[4];
        ptrdiff_t *offs0 = malloc(no * sizeof(ptrdiff_t));    /* the plan's offsets[] */
        plan_hdr h;
#ifdef __aarch64__
        int32_t *o32 = malloc(4 * no);
        if (fread(&h, sizeof h, 1, f) != 1 || fread(o32, 4, no, f) != no || fread(real_ee, 4, 4, f) != 4 ||
            fread(real_oe, 4, 4, f) != 4) { printf("%s short\n", argv[1]); return 4; }
        if (h.magic != XH_MAGIC || h.lg != (uint32_t) lg || h.inv != (uint32_t) inv || h.no != no) {
            printf("%s: unexpected plan record\n", argv[1]); return 4;
        }
        for (size_t i = 0; i < no; i++) offs0[i] = o32[i];
        free(o32);
#else
        ffts_plan_t *p = ffts_init_1d(N, inv ? 1 : -1);
        if (!p) return 3;
        memcpy(real_ee, p->ee_ws, 16); memcpy(real_oe, p->oe_ws, 16);
        memcpy(offs0, p->offsets, no * sizeof(ptrdiff_t));
        h.magic = XH_MAGIC; h.lg = (uint32_t) lg; h.inv = (uint32_t) inv; h.i0 = (uint32_t) p->i0; h.i1 = (uint32_t) p->i1;
        h.no = (uint32_t) no;
        fwrite(&h, sizeof h, 1, f);
        for (size_t i = 0; i < no; i++) { int32_t v = (int32_t) offs0[i]; fwrite(&v, 4, 1, f); }
        fwrite(real_ee, 4, 4, f); fwrite(real_oe, 4, 4, f);
        ffts_free(p);
#endif
        uint32_t *in = galloc(4 * nw, 0), *out = galloc(4 * nw, RZ), *in_copy = malloc(4 * nw);
        ptrdiff_t *offs = galloc(no * sizeof(ptrdiff_t), 0);
        uint32_t *ee = galloc(16, 0), *oe = galloc(16, 0);
        memcpy(offs, offs0, no * sizeof(ptrdiff_t));
        ffts_plan_t q;                                 /* the kernel's plan: only offsets, oe_ws, ee_ws, i0, i1, N valid */
        memset(&q, 0xa5, sizeof q);
        q.N = N; q.offsets = offs; q.ee_ws = ee; q.oe_ws = oe; q.i0 = h.i0; q.i1 = h.i1;
        q.ws = (void *) poison; q.eo_ws = (void *) poison; q.is = (ptrdiff_t *) poison; q.ws_is = (size_t *) poison;
        q.lastlut = (void *) poison; q.n_luts = (size_t) 0x5a5a5a5au;
        ffts_plan_t q_copy;
        memcpy(&q_copy, &q, sizeof q);
#ifdef __aarch64__
        uint32_t *a32 = malloc(4 * nw), *ref = malloc(4 * nw), *o[2];
        for (int k = 0; k < 2; k++) o[k] = malloc(4 * nw);
#endif
        for (int pat = 0; pat < NPAT; pat++) for (int tw = 0; tw < NTW; tw++) {
            rs = 0x2545f491u ^ (uint32_t) (lg * 0x9e3779b1u) ^ (uint32_t) (inv * 977) ^ (uint32_t) (pat * 7717) ^ (uint32_t) (tw * 104729);
            fill(in, N, pat);
            fill_tw(ee, oe, real_ee, real_oe, tw);
            memcpy(in_copy, in, 4 * nw);
            uint32_t ee_c[4], oe_c[4];
            memcpy(ee_c, ee, 16); memcpy(oe_c, oe, 16);
            int special = pat == 2 || pat == 6;
#ifdef __aarch64__
            if (fread(a32, 4, nw, f) != nw) { printf("%s short\n", argv[1]); return 4; }
            kfn K = inv ? neon_static_o_i : neon_static_o_f;
            uint64_t fpcr = special ? 0x03000000u : 0;
            size_t d[2], unw[2], rzbad[2], dref, nminus0 = 0, nnan = 0;
            unsigned canary[2], memchg[2];
            for (int k = 0; k < 2; k++) {
                for (size_t i = 0; i < nw; i++) out[i] = SENT;
                memset((unsigned char *) out - RZ, 0xa5, RZ);
                set_fpcr(fpcr);
                canary[k] = run_canary(K, &q, in, out, 0x1000u * (uint64_t) configs + 17u * (uint64_t) k + 1u);
                set_fpcr(0);
                memcpy(o[k], out, 4 * nw);
                d[k] = ndiff(o[k], a32, nw);
                unw[k] = 0; for (size_t i = 0; i < nw; i++) unw[k] += o[k][i] == SENT;
                rzbad[k] = 0; for (int i = 0; i < RZ; i++) rzbad[k] += ((unsigned char *) out - RZ)[i] != 0xa5;
                memchg[k] = (memcmp(in, in_copy, 4 * nw) != 0) | (memcmp(offs, offs0, no * sizeof(ptrdiff_t)) != 0) << 1 |
                            (memcmp(ee, ee_c, 16) != 0 || memcmp(oe, oe_c, 16) != 0) << 2 | (memcmp(&q, &q_copy, sizeof q) != 0) << 3;
                runs++;
            }
            set_fpcr(fpcr); ref_static_o(&q, in, ref, inv); set_fpcr(0);
            dref = ndiff(ref, a32, nw);
            size_t ds_rep = ndiff(o[0], o[1], nw);
            for (size_t i = 0; i < nw; i++) { nminus0 += a32[i] == 0x80000000u; nnan += (a32[i] & 0x7f800000u) == 0x7f800000u && (a32[i] & 0x7fffffu); }
            int bad = dref || ds_rep;
            for (int k = 0; k < 2; k++) bad |= d[k] || unw[k] || rzbad[k] || canary[k] || memchg[k];
            fails += bad; configs++; words += nw; sum_minus0 += nminus0; sum_nan += nnan;
            printf("N=%-7zu %s P%d T%d FPCR=%08llx i0=%-5zu i1=%-5zu | diff=%zu/%zu ref diff=%zu | "
                   "garbage-dep %zu | unwritten %zu/%zu redzone %zu/%zu | canary %x/%x mem %x/%x | -0 %zu NaN %zu %s\n",
                   N, inv ? "inv" : "fwd", pat, tw, (unsigned long long) fpcr, q.i0, q.i1, d[0], d[1], dref,
                   ds_rep, unw[0], unw[1], rzbad[0], rzbad[1], canary[0], canary[1], memchg[0], memchg[1], nminus0, nnan,
                   bad ? "FAIL" : "ok");
            /* info runs: same op, same operand order => identical under any FPCR */
            uint64_t info_fpcr = special ? 0 : (pat == 4 || pat == 5 || pat == 7) ? 0x00800000u : (uint64_t) -1;
            if (info_fpcr != (uint64_t) -1) {
                set_fpcr(info_fpcr); run_canary(K, &q, in, o[0], 7); set_fpcr(0);
                set_fpcr(info_fpcr); ref_static_o(&q, in, ref, inv); set_fpcr(0);
                size_t dr = ndiff(o[0], ref, nw), da = ndiff(o[0], a32, nw), drn = 0;
                for (size_t i = 0; i < nw; i++) drn += o[0][i] != ref[i] && !(ISNAN(o[0][i]) && ISNAN(ref[i]));
                info_cfg++; info_ds_ref += dr != 0; info_ref_nonnan += drn;
                printf("  info FPCR=%08llx: kernel vs ref.c %zu (not both NaN: %zu), kernel vs ARM32 %zu (expected > 0 only for specials/RM)\n",
                       (unsigned long long) info_fpcr, dr, drn, da);
            }
#else
            (void) special;                            /* A32 NEON always runs under StandardFPCR */
            for (size_t i = 0; i < nw; i++) out[i] = SENT;
            memset((unsigned char *) out - RZ, 0xa5, RZ);
            if (inv) neon_static_o_i(&q, in, out); else neon_static_o_f(&q, in, out);
            size_t unw = 0, rz = 0;
            for (size_t i = 0; i < nw; i++) unw += out[i] == SENT;
            for (int i = 0; i < RZ; i++) rz += ((unsigned char *) out - RZ)[i] != 0xa5;
            int chg = memcmp(in, in_copy, 4 * nw) || memcmp(offs, offs0, no * sizeof(ptrdiff_t)) || memcmp(ee, ee_c, 16) ||
                      memcmp(oe, oe_c, 16) || memcmp(&q, &q_copy, sizeof q);
            a32_bad += unw || rz || chg;
            fwrite(out, 4, nw, f);
#endif
        }
#ifdef __aarch64__
        free(a32); free(ref); for (int k = 0; k < 2; k++) free(o[k]);
#endif
        gfree(in, 4 * nw, 0); gfree(out, 4 * nw, RZ); gfree(offs, no * sizeof(ptrdiff_t), 0); gfree(ee, 16, 0); gfree(oe, 16, 0);
        free(in_copy); free(offs0);
    }
#ifdef __aarch64__
    if (fgetc(f) != EOF) { printf("%s has trailing data\n", argv[1]); return 4; }
#endif
    fclose(f);
#ifdef __aarch64__
    printf("SUMMARY xh_o: %zu configs, %zu output words per kernel run, %zu kernel runs compared with ARM32 (+ ref.c), "
           "-0 words %zu, NaN words %zu, failing configs %zu\n", configs, words, runs, sum_minus0, sum_nan, fails);
    printf("SUMMARY info: %zu runs (specials under FPCR=0, P4/P5/P7 under RMode=RM): kernel != ref.c in %zu (words where not both NaN: %zu)\n",
           info_cfg, info_ds_ref, info_ref_nonnan);
    return fails != 0;
#else
    printf("xh_o ARM32: reference written; configs with unwritten words / red-zone or input/plan changes: %zu\n", a32_bad);
    return a32_bad != 0;
#endif
}
