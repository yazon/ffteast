/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* c2d_dft.c -- complex 2-D transforms of every shape N1, N2 = 2...24, both signs, against a double-precision DFT, through
 * the public API. The shapes of ffts_hash.c are multiples of 8, where a transpose that moves whole blocks only is right.
 *
 * One line per transform: 2d <N1>x<N2> <sign> chk=<C|D|->: D the relative RMS error is not below 1e-6 (an output word
 * that nobody wrote is a NaN), C the program was stopped by SIGSEGV or SIGBUS, "-" none. The last line is "END c2d_dft
 * lines=<n> flagged=<n>"; the exit status is 0 whenever the program reaches it, so the caller judges the flags.
 */
#include <math.h>
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include "ffts.h"

#define M 24

static sigjmp_buf stopped;
static double x[2 * M * M], y[2 * M * M], z[2 * M * M], c[M], s[M];

static void on_signal(int sig) { siglongjmp(stopped, sig); }

/* the DFT of n points of a, step apart, into b */
static void dft(const double *a, double *b, int n, int step, int sign)
{
    int j, k;
    for (k = 0; k < n; k++) {
        c[k] = cos(2 * 3.14159265358979323846 * k / n);
        s[k] = sign * sin(2 * 3.14159265358979323846 * k / n);
    }
    for (k = 0; k < n; k++) {
        double re = 0, im = 0;
        for (j = 0; j < n; j++) {
            const double *w = a + 2 * j * step;
            int t = k * j % n;
            re += w[0] * c[t] - w[1] * s[t];
            im += w[0] * s[t] + w[1] * c[t];
        }
        b[2 * k * step] = re;
        b[2 * k * step + 1] = im;
    }
}

int main(void)
{
    static float in[2 * M * M] __attribute__((aligned(64))), out[2 * M * M] __attribute__((aligned(64)));
    static int n1, n2, sign;
    static long lines, flagged;
    unsigned r = 1;
    int i;

    signal(SIGSEGV, on_signal);
    signal(SIGBUS, on_signal);
    for (n1 = 2; n1 <= M; n1++) {
        for (n2 = 2; n2 <= M; n2++) {
            for (sign = -1; sign <= 1; sign += 2) {
                ffts_plan_t *p = ffts_init_2d(n1, n2, sign);
                const char *chk = "-";
                double e = 0, m = 0;
                if (!p) return 2;
                for (i = 0; i < 2 * n1 * n2; i++) {
                    r = r * 1103515245u + 12345u;
                    x[i] = in[i] = (float) ((r >> 16) & 1023) / 512.0f - 1.0f;
                    out[i] = NAN;
                }
                for (i = 0; i < n1; i++) dft(x + 2 * i * n2, y + 2 * i * n2, n2, 1, sign);
                for (i = 0; i < n2; i++) dft(y + 2 * i, z + 2 * i, n1, n2, sign);
                if (sigsetjmp(stopped, 1)) {
                    chk = "C";
                } else {
                    ffts_execute(p, in, out);
                    for (i = 0; i < 2 * n1 * n2; i++) {
                        e += (out[i] - z[i]) * (out[i] - z[i]);
                        m += z[i] * z[i];
                    }
                    if (!(sqrt(e / m) < 1e-6)) chk = "D";
                }
                ffts_free(p);
                lines++;
                flagged += *chk != '-';
                printf("2d %dx%d %d chk=%s\n", n1, n2, sign, chk);
            }
        }
    }
    printf("END c2d_dft lines=%ld flagged=%ld\n", lines, flagged);
    return 0;
}
