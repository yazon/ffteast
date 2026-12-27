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
 *     ends    x real                    -> Im X[0] = Im X[N/2] = 0       (the part of real that src/ffts_small.c keeps)
 *     swap    F^-1(x') = F(x)'             (' exchanges the real and the imaginary part: conj and rot together, and the way
 *                                           in which src/ffts_small.c does the inverse transform)
 * Complex 1-D, N = 2^5 ... 2^16, three random inputs per size (64 for N <= 64), both directions; complex 2-D, eight shapes
 * from 32 x 32 to 256 x 256, both directions. Inputs are uniform in [-1, 1) from a generator with a fixed seed. Words are
 * compared as numbers: +0 equals -0, and a NaN equals nothing.
 *
 * Where an identity does not hold exactly, the difference of its two sides is still that of two results of the same
 * accuracy. So for each identity and size the program also takes the RMS of the difference relative to the RMS of the
 * output, in units of the numeric bound of e2e/ffts_hash.c, 2^-24 * (1 + 0.15 * log2 N), N = N1 * N2 in 2-D: rms=. Two
 * results within the bound differ by 2 at most; if their errors are as good as independent, by sqrt(2) times the error of
 * one, which is 0.6 to 0.7 of the bound at 32 and 64. A side that is wrong gives a value far above 1.
 *
 * usage: symmetry [-f 0|rm] [-n <N>]
 *     -f rm   sets RMode = RM (round toward minus infinity) in the FPCR before the first plan (AArch64 only; the gate's
 *             control for "neg", which every symmetric rounding keeps)
 *     -n <N>  counts the transforms with a dimension smaller than N on lines of their own, SMALL in the place of SYM
 * Prints one line per identity, "SYM <name> violations=<v> of <n> rms=<largest>", n = the pairs or words compared, the
 * same with SMALL if -n is given, then
 *     END symmetry identities=9
 * Exit status: 0 the run is complete, whatever it found; 2 usage, no memory or no plan. The gate judges the lines. */
#include <ffts.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { REAL, IMAG, HERM, CONJ, NEG, REAL2, ROT, ENDS, SWAP, NID };
static const char *const NAME[NID] = { "real", "imag", "herm", "conj", "neg", "real2", "rot", "ends", "swap" };
/* [0] the transforms with a dimension below the limit of -n, [1] the others */
static unsigned long bad[2][NID], total[2][NID];
static double worst[2][NID];
static size_t limit;
/* of the transforms of one size: the squares of the differences, and of the output */
static double diff[NID], power[NID];

/* the complex value at a must be br + i*bi */
static void hold(int large, int id, const float *a, float br, float bi)
{
    const double dr = (double) a[0] - br, di = (double) a[1] - bi;
    total[large][id]++;
    bad[large][id] += !(a[0] == br && a[1] == bi);
    diff[id] += dr * dr + di * di;
    power[id] += (double) br * br + (double) bi * bi;
}
/* the word a must be b; p is the share of the output that it stands for */
static void word(int large, int id, float a, float b, double p)
{
    total[large][id]++;
    bad[large][id] += !(a == b);
    diff[id] += ((double) a - b) * ((double) a - b);
    power[id] += p;
}
static void done(int large, double points)
{
    int id;
    for (id = 0; id < NID; id++) {
        const double r = power[id] > 0 ? sqrt(diff[id] / power[id]) * 16777216.0 / (1 + 0.15 * log2(points)) : 0;
        if (!(r <= worst[large][id])) worst[large][id] = r;      /* a NaN stays */
        diff[id] = power[id] = 0;
    }
}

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
    const int large = N >= limit, reps = N <= 64 ? 64 : 3;
    for (int rep = 0; rep < reps; rep++) for (int s = 0; s < 2; s++) {
        size_t i, k;
        double p;
        for (i = 0; i < N; i++) { a[2*i] = uni(); a[2*i + 1] = 0.0f; }
        run(plan[s], a, b);
        for (k = 0; k <= N/2; k++) { size_t m = (N - k) % N; hold(large, REAL, b + 2*m, b[2*k], -b[2*k + 1]); }
        for (p = 0, i = 0; i < 2*N; i++) p += (double) b[i] * b[i] / (2 * (double) N);
        word(large, ENDS, b[1], 0.0f, p); word(large, ENDS, b[N + 1], 0.0f, p);
        for (i = 0; i < N; i++) { a[2*i] = 0.0f; a[2*i + 1] = uni(); }
        run(plan[s], a, b);
        for (k = 0; k <= N/2; k++) { size_t m = (N - k) % N; hold(large, IMAG, b + 2*m, -b[2*k], b[2*k + 1]); }
        for (k = 1; k < N/2; k++) {
            a[2*k] = a[2*(N - k)] = uni();
            a[2*k + 1] = uni(); a[2*(N - k) + 1] = -a[2*k + 1];
        }
        a[0] = uni(); a[1] = 0.0f; a[N] = uni(); a[N + 1] = 0.0f;
        run(plan[s], a, b);
        for (i = 0; i < N; i++) word(large, HERM, b[2*i + 1], 0.0f, (double) b[2*i] * b[2*i]);
        for (i = 0; i < 2*N; i++) a[i] = uni();
        run(plan[s], a, b);
        for (i = 0; i < N; i++) { c[2*i] = a[2*i]; c[2*i + 1] = -a[2*i + 1]; }
        run(plan[!s], c, d);
        for (i = 0; i < N; i++) hold(large, CONJ, d + 2*i, b[2*i], -b[2*i + 1]);
        for (i = 0; i < N; i++) { c[2*i] = a[2*i + 1]; c[2*i + 1] = a[2*i]; }
        run(plan[!s], c, d);
        for (i = 0; i < N; i++) hold(large, SWAP, d + 2*i, b[2*i + 1], b[2*i]);
        for (i = 0; i < 2*N; i++) c[i] = -a[i];
        run(plan[s], c, d);
        for (i = 0; i < 2*N; i++) word(large, NEG, d[i], -b[i], (double) b[i] * b[i]);
        for (i = 0; i < N; i++) { c[2*i] = -a[2*i + 1]; c[2*i + 1] = a[2*i]; }
        run(plan[s], c, d);
        for (i = 0; i < N; i++) hold(large, ROT, d + 2*i, -b[2*i + 1], b[2*i]);
    }
    done(large, (double) N);
    ffts_free(plan[0]); ffts_free(plan[1]);
    free(a); free(b); free(c); free(d);
}

static void check_2d(size_t N1, size_t N2)
{
    float *a = cbuf(N1 * N2), *b = cbuf(N1 * N2);
    const int large = N1 >= limit && N2 >= limit;
    for (int s = -1; s <= 1; s += 2) {
        ffts_plan_t *p = ffts_init_2d(N1, N2, s);
        for (size_t i = 0; i < N1 * N2; i++) { a[2*i] = uni(); a[2*i + 1] = 0.0f; }
        run(p, a, b);
        for (size_t j = 0; j < N1; j++) for (size_t k = 0; k < N2; k++) {
            const float *u = b + 2*(j*N2 + k), *w = b + 2*(((N1 - j) % N1)*N2 + (N2 - k) % N2);
            hold(large, REAL2, w, u[0], -u[1]);
        }
        ffts_free(p);
    }
    done(large, (double) (N1 * N2));
    free(a); free(b);
}

static int usage(void)
{
    fprintf(stderr, "usage: symmetry [-f 0|rm] [-n <N>]\n");
    return 2;
}

int main(int argc, char **argv)
{
    static const size_t shape[][2] = { {32, 32}, {64, 32}, {32, 128}, {64, 64}, {128, 128}, {128, 256}, {256, 128}, {256, 256} };
    int a;
    for (a = 1; a < argc; a += 2) {
        if (a + 1 == argc) return usage();
        if (!strcmp(argv[a], "-n") && atoi(argv[a + 1]) > 0) {
            limit = (size_t) atoi(argv[a + 1]);
        } else if (!strcmp(argv[a], "-f") && (!strcmp(argv[a + 1], "0") || !strcmp(argv[a + 1], "rm"))) {
#ifdef __aarch64__
            uint64_t fpcr = argv[a + 1][0] == 'r' ? 0x00800000u : 0;    /* RMode, bits 23:22: 0b10 = toward minus infinity */
            __asm__ __volatile__("msr fpcr, %0\n\tisb" : : "r" (fpcr));
#else
            die("-f needs AArch64");
#endif
        } else {
            return usage();
        }
    }
    for (size_t N = 32; N <= 65536; N *= 2) check_1d(N);
    for (size_t i = 0; i < sizeof shape / sizeof shape[0]; i++) check_2d(shape[i][0], shape[i][1]);
    for (int large = limit == 0; large < 2; large++) for (int id = 0; id < NID; id++)
        printf("%s %-5s violations=%lu of %lu rms=%.3f\n", large ? "SYM" : "SMALL", NAME[id], bad[large][id], total[large][id], worst[large][id]);
    printf("END symmetry identities=%d\n", NID);
    return 0;
}
