/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* kut_ref.c -- kernel provider "ref": ref.c, the bit-exact C model of src/neon_static.s */
#include "g1_model.h"
#include "ref.h"
static void e (const ffts_plan_t *p, const float *in, float *out, int inv){ ref_static_e(p, in, out, inv); }
static void o (const ffts_plan_t *p, const float *in, float *out, int inv){ ref_static_o(p, in, out, inv); }
static void x4(float *d, const float *ws, int inv){ ref_static_x4(d, ws, inv); }
static void x8(float *d, size_t n, const float *ws, int inv){ ref_static_x8(d, n, ws, inv, 0); }
static void x8t(float *d, size_t n, const float *ws, int inv){ ref_static_x8(d, n, ws, inv, 1); }
const g1_kernels KUT_REF = { "ref", e, o, x4, x8, x8t, NULL };
