/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */

#ifndef FFTS_SMALL_H
#define FFTS_SMALL_H

#if defined (_MSC_VER) && (_MSC_VER >= 1020)
#pragma once
#endif

#include "ffts.h"
#include "ffts_internal.h"

/* Only in the AArch64 NEON build. Completes the plan of a complex transform of p->N values if src/ffts_small.c has it, for
 * N = 32 and 64, and returns 1, else 0. The plan gets its transform and in ee_ws a constant table that all plans share, but
 * no offsets, ws and is. */
int
ffts_small_init(ffts_plan_t *p, int sign);

#endif /* FFTS_SMALL_H */
