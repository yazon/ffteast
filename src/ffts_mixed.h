/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */

#ifndef FFTS_MIXED_H
#define FFTS_MIXED_H

#if defined (_MSC_VER) && (_MSC_VER >= 1020)
#pragma once
#endif

#include "ffts.h"

/* whether ffts_mixed_init makes a plan for N: 2^a * 3^b * 5^c with b + c >= 1 */
int
ffts_mixed_supports(size_t N);

ffts_plan_t*
ffts_mixed_init(size_t N, int sign);

/* the length of the transforms inside Bluestein's algorithm for N > 2 values: the next power of two from 2*N-1 on or, in the
 * AArch64 NEON build, the shortest one from 2*N-2 on of the powers of two and some lengths of ffts_mixed_init */
size_t
ffts_mixed_chirp_size(size_t N);

#endif /* FFTS_MIXED_H */
