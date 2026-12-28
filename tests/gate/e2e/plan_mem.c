/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* plan_mem.c -- makes, runs and frees one plan of every kind and of many sizes, for a build with the address and leak
 * sanitizers: they report every access outside an object, tables included, and every block that ffts_free leaves.
 *
 * Both signs of
 *   1d       N = 1...300, the powers of two up to 65536, and twelve sizes 2^a * 3^b * 5^c on both sides of 2048, eight of
 *            them with a < 2: up to there src/ffts_mixed.c does its passes part by part; and three of Bluestein's
 *            algorithm, whose transforms inside have such passes too if src/ffts_mixed.c is built with them;
 *   2d       N1, N2 = 1...33;
 *   1d_real  N = 4...300, even, and the powers of two up to 65536;
 *   2d_real  N1 = 2...65, N2 = 4...34, even, and 64: N1 = N2 and N1 = N2/2 + 1 are among them.
 * A complex size of 1 has no plan, so a constructor must return NULL for it. The input and output buffers have exactly
 * the size that the transform needs.
 *
 * One line per call: <constructor> <sizes> <sign> want=<plan|null> got=<plan|null> chk=<X|->: X got differs from want; such
 * a plan is freed and not run. The last line is "END plan_mem lines=<n> flagged=<n>"; the exit status is 0 when the
 * program reaches it and the sanitizers have nothing to report.
 */
#include <stdio.h>
#include <stdlib.h>
#include "ffts.h"

static long lines, flagged;

static void one(const char *name, size_t a, size_t b, int sign, int want, ffts_plan_t *p, size_t nin, size_t nout)
{
    int ok = !p == !want;
    lines++;
    flagged += !ok;
    printf("%s %zux%zu %d want=%s got=%s chk=%s\n", name, a, b, sign, want ? "plan" : "null", p ? "plan" : "null", ok ? "-" : "X");
    if (p && ok) {
        float *in = NULL, *out = NULL;
        size_t i;
        if (posix_memalign((void **) &in, 64, nin * sizeof *in) || posix_memalign((void **) &out, 64, nout * sizeof *out)) {
            fprintf(stderr, "plan_mem: out of memory\n");
            exit(2);
        }
        for (i = 0; i < nin; i++) in[i] = (float) (i % 7) - 3.0f;
        ffts_execute(p, in, out);
        free(in);
        free(out);
    }
    if (p) ffts_free(p);
}

int main(void)
{
    static const size_t passes[] = { 1920, 2160, 3000, 26244, 2025, 2187, 2250, 3125, 4374, 5625, 6561, 6750, 641, 1025, 1153 };
    size_t a, b;
    int s;

    for (s = -1; s <= 1; s += 2) {
        for (a = 1; a <= 65536; a = a < 300 ? a + 1 : a == 300 ? 512 : 2 * a) {
            one("1d", a, 1, s, a > 1, ffts_init_1d(a, s), 2 * a, 2 * a);
        }
        for (b = 0; b < sizeof passes / sizeof *passes; b++) {
            a = passes[b];
            one("1d", a, 1, s, 1, ffts_init_1d(a, s), 2 * a, 2 * a);
        }
        for (a = 1; a <= 33; a++) {
            for (b = 1; b <= 33; b++) one("2d", a, b, s, a > 1 && b > 1, ffts_init_2d(a, b, s), 2 * a * b, 2 * a * b);
        }
        for (a = 4; a <= 65536; a = a < 300 ? a + 2 : a == 300 ? 512 : 2 * a) {
            one("1d_real", a, 1, s, 1, ffts_init_1d_real(a, s), s < 0 ? a : a + 2, s < 0 ? a + 2 : a);
        }
        for (a = 2; a <= 65; a++) {
            for (b = 4; b <= 64; b = b < 34 ? b + 2 : b + 30) {
                one("2d_real", a, b, s, 1, ffts_init_2d_real(a, b, s), s < 0 ? a * b : a * (b + 2), s < 0 ? a * (b + 2) : a * b);
            }
        }
    }
    printf("END plan_mem lines=%ld flagged=%ld\n", lines, flagged);
    return 0;
}
