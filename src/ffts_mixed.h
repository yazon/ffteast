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

/* the length of the transforms inside Bluestein's algorithm that have to hold n values, n odd and not 1: the next power of
 * two or, in the AArch64 NEON build, a shorter one that ffts_mixed_init makes a plan for */
size_t
ffts_mixed_chirp_size(size_t n);

#endif /* FFTS_MIXED_H */
