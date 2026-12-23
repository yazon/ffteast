/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* ref_kernels.c -- test scaffolding of the gate; never part of the library.
 *
 * C stand-ins for the ten AArch64 static kernels: each function has the C signature of src/neon.h and forwards to the
 * C model of the kernels, oracle/ref.c, which the kernel oracle (stage S3) checks bit for bit against upstream's ARM32
 * kernels. The gate links this file and oracle/ref.c into an AArch64 build of the library in place of the
 * assembly kernels, through the CMake cache variable FFTS_A64_NEON_SOURCES (with -DENABLE_NEON=ON), so that
 * everything around the kernels is tested end to end on its own: the source wiring, the driver schedule of
 * src/ffts_static.c, the plan, the twiddle-table layout A and the allocator. CMake compiles it with the library's
 * flags, -ffp-contract=off included, which the bit-exact model needs. These are ordinary C functions: they say
 * nothing about the ABI, the register use or the speed of the assembly kernels.
 * With -DREF_FUSED in the C flags, oracle/ref.c is the model of the fused form of the x kernels, the committed one;
 * together with the real loops of patches/model.patch the library is then the C model of the library under test, the
 * end-to-end reference that it must equal bit for bit.
 */
#include "neon.h"
#include "../oracle/ref.h"

void neon_static_e_f(ffts_plan_t *p, const void *in, void *out)    { ref_static_e(p, in, out, 0); }
void neon_static_e_i(ffts_plan_t *p, const void *in, void *out)    { ref_static_e(p, in, out, 1); }
void neon_static_o_f(ffts_plan_t *p, const void *in, void *out)    { ref_static_o(p, in, out, 0); }
void neon_static_o_i(ffts_plan_t *p, const void *in, void *out)    { ref_static_o(p, in, out, 1); }
void neon_static_x4_f(float *data, const float *ws)                { ref_static_x4(data, ws, 0); }
void neon_static_x4_i(float *data, const float *ws)                { ref_static_x4(data, ws, 1); }
void neon_static_x8_f(float *data, size_t n, const float *ws)      { ref_static_x8(data, n, ws, 0, 0); }
void neon_static_x8_i(float *data, size_t n, const float *ws)      { ref_static_x8(data, n, ws, 1, 0); }
void neon_static_x8_t_f(float *data, size_t n, const float *ws)    { ref_static_x8(data, n, ws, 0, 1); }
void neon_static_x8_t_i(float *data, size_t n, const float *ws)    { ref_static_x8(data, n, ws, 1, 1); }
