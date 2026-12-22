/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* symmetry.c -- the exact symmetries of the transforms (gate stages S6 and S8), through the public API.
 *
 * An FFT whose passes treat a value and its conjugate alike keeps these identities of the DFT exactly, not only up to
 * the rounding error. Which of them hold depends on the arithmetic of the twiddle products: a fused multiply-add rounds
 * one of the two products of a sum and not the other. F is the forward or the inverse transform, unnormalised:
 *     real    x real                    -> X[N-k] = conj X[k]            (k = 0 and N/2: the imaginary part is 0)
 *     imag    x imaginary               -> X[N-k] = -conj X[k]           (k = 0 and N/2: the real part is 0)
 *     herm    x[N-n] = conj x[n]        -> every X[k] is real
 *     conj    F^-1(conj x) = conj F(x)     (forward and inverse exchanged in the other direction)
 *     neg     F(-x) = -F(x)
 *     real2   2-D, x real               -> X[N1-j][N2-k] = conj X[j][k]
 *     rot     F(i x) = i F(x)              (holds in the plain form of the kernels, not in the fused one)
 * Complex 1-D, N = 2^5 ... 2^16, three random inputs per size, both directions; complex 2-D, five shapes from 32 x 32 to
 * 256 x 256, both directions. Inputs are uniform in [-1, 1) from a generator with a fixed seed. Words are compared as
 * numbers: +0 equals -0, and a NaN equals nothing.
 *
 * usage: symmetry [-f 0|rm]     -f rm sets RMode = RM (round toward minus infinity) in the FPCR before the first plan
 *                               (AArch64 only; the gate's control for "neg", which every symmetric rounding keeps)
 * Prints one line per identity, "SYM <name> violations=<v> of <n>", n = the pairs or words compared, then
 *     END symmetry identities=7
 * Exit status: 0 the run is complete, whatever it found; 2 usage, no memory or no plan. The gate judges the lines. */
#include <ffts.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { REAL, IMAG, HERM, CONJ, NEG, REAL2, ROT, NID };
static const char *const NAME[NID] = { "real", "imag", "herm", "conj", "neg", "real2", "rot" };
static unsigned long bad[NID], total[NID];
static void hold(int id, int ok) { total[id]++; bad[id] += !ok; }

static uint32_t rs = 0x9e3779b9u;
static float uni(void)
{
    rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5;
    return (float) ((int32_t) (rs >> 8) - (1 << 23)) / (float) (1 << 23);
}
static void die(const char *what) { fprintf(stderr, "symmetry: %s\n", what); exit(2); }
static float *cbuf(size_t n)                 /* n complex values */
{
    void *p = NULL;
    if (posix_memalign(&p, 64, 8 * n)) die("no memory");
    return p;
}
static void run(ffts_plan_t *p, const float *in, float *out)
{
    if (!p) die("no plan");
    ffts_execute(p, in, out);
}

static void check_1d(size_t N)
{
    float *a = cbuf(N), *b = cbuf(N), *c = cbuf(N), *d = cbuf(N);
    ffts_plan_t *plan[2] = { ffts_init_1d(N, -1), ffts_init_1d(N, 1) };
    for (int rep = 0; rep < 3; rep++) for (int s = 0; s < 2; s++) {
        size_t i, k;
        for (i = 0; i < N; i++) { a[2*i] = uni(); a[2*i + 1] = 0.0f; }
        run(plan[s], a, b);
        for (k = 0; k <= N/2; k++) { size_t m = (N - k) % N; hold(REAL, b[2*m] == b[2*k] && b[2*m + 1] == -b[2*k + 1]); }
        for (i = 0; i < N; i++) { a[2*i] = 0.0f; a[2*i + 1] = uni(); }
        run(plan[s], a, b);
        for (k = 0; k <= N/2; k++) { size_t m = (N - k) % N; hold(IMAG, b[2*m] == -b[2*k] && b[2*m + 1] == b[2*k + 1]); }
        for (k = 1; k < N/2; k++) {
            a[2*k] = a[2*(N - k)] = uni();
            a[2*k + 1] = uni(); a[2*(N - k) + 1] = -a[2*k + 1];
        }
        a[0] = uni(); a[1] = 0.0f; a[N] = uni(); a[N + 1] = 0.0f;
        run(plan[s], a, b);
        for (i = 0; i < N; i++) hold(HERM, b[2*i + 1] == 0.0f);
        for (i = 0; i < 2*N; i++) a[i] = uni();
        run(plan[s], a, b);
        for (i = 0; i < N; i++) { c[2*i] = a[2*i]; c[2*i + 1] = -a[2*i + 1]; }
        run(plan[!s], c, d);
        for (i = 0; i < N; i++) hold(CONJ, d[2*i] == b[2*i] && d[2*i + 1] == -b[2*i + 1]);
        for (i = 0; i < 2*N; i++) c[i] = -a[i];
        run(plan[s], c, d);
        for (i = 0; i < 2*N; i++) hold(NEG, d[i] == -b[i]);
        for (i = 0; i < N; i++) { c[2*i] = -a[2*i + 1]; c[2*i + 1] = a[2*i]; }
        run(plan[s], c, d);
        for (i = 0; i < N; i++) hold(ROT, d[2*i] == -b[2*i + 1] && d[2*i + 1] == b[2*i]);
    }
    ffts_free(plan[0]); ffts_free(plan[1]);
    free(a); free(b); free(c); free(d);
}

static void check_2d(size_t N1, size_t N2)
{
    float *a = cbuf(N1 * N2), *b = cbuf(N1 * N2);
    for (int s = -1; s <= 1; s += 2) {
        ffts_plan_t *p = ffts_init_2d(N1, N2, s);
        for (size_t i = 0; i < N1 * N2; i++) { a[2*i] = uni(); a[2*i + 1] = 0.0f; }
        run(p, a, b);
        for (size_t j = 0; j < N1; j++) for (size_t k = 0; k < N2; k++) {
            const float *u = b + 2*(j*N2 + k), *w = b + 2*(((N1 - j) % N1)*N2 + (N2 - k) % N2);
            hold(REAL2, w[0] == u[0] && w[1] == -u[1]);
        }
        ffts_free(p);
    }
    free(a); free(b);
}

int main(int argc, char **argv)
{
    static const size_t shape[][2] = { {32, 32}, {64, 32}, {32, 128}, {128, 128}, {256, 256} };
    if (argc == 3 && !strcmp(argv[1], "-f") && (!strcmp(argv[2], "0") || !strcmp(argv[2], "rm"))) {
#ifdef __aarch64__
        uint64_t fpcr = argv[2][0] == 'r' ? 0x00800000u : 0;       /* RMode, bits 23:22: 0b10 = toward minus infinity */
        __asm__ __volatile__("msr fpcr, %0\n\tisb" : : "r" (fpcr));
#else
        die("-f needs AArch64");
#endif
    } else if (argc != 1) {
        fprintf(stderr, "usage: symmetry [-f 0|rm]\n");
        return 2;
    }
    for (size_t N = 32; N <= 65536; N *= 2) check_1d(N);
    for (size_t i = 0; i < sizeof shape / sizeof shape[0]; i++) check_2d(shape[i][0], shape[i][1]);
    for (int id = 0; id < NID; id++) printf("SYM %-5s violations=%lu of %lu\n", NAME[id], bad[id], total[id]);
    printf("END symmetry identities=%d\n", NID);
    return 0;
}
