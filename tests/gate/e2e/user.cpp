/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* user.cpp -- a C++ program that uses ffts.h: the transform of a shifted impulse, of a size that is a power of two and of
 * one that is not. Exit status: 0 if every output value has the magnitude 1, else 1. */
#include <cmath>
#include <cstdio>
#include <ffts.h>

int main()
{
    alignas(64) static float in[2 * 1024], out[2 * 1024];
    const size_t sizes[] = { 1024, 1000 };

    in[2] = 1.0f;
    for (size_t n : sizes) {
        ffts_plan_t *p = ffts_init_1d(n, FFTS_FORWARD);
        if (!p) return 1;
        ffts_execute(p, in, out);
        ffts_free(p);
        for (size_t i = 0; i < n; i++) {
            if (!(std::fabs(std::hypot(out[2 * i], out[2 * i + 1]) - 1.0f) < 1e-5f)) return 1;
        }
    }
    std::puts("user: ok");
    return 0;
}
