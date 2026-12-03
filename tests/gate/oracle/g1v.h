/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* g1v.h -- "G1V" per-pass golden-vector file format of the kernel oracle.
 *
 * One file = a sequence of TRANSFORM records until EOF, after an 16-byte file header.
 * All fields little-endian; u32/i32 = 4 bytes, f32 = IEEE binary32 bit pattern.
 *
 *   FILE      : char magic[8] = "FFTSG1V1" ; u32 version = 1 ; u32 reserved = 0 ; TRANSFORM*
 *   TRANSFORM : u32 N ; i32 sign (-1 fwd, +1 inv) ; u32 seed ;
 *               u32 i0 ; u32 i1 ; u32 n_luts ; u32 ws_len ;
 *               f32 ws[ws_len]          -- the ARM32 layout-A LUT [p->ws, p->lastlut)
 *               u32 ws_is[n_luts]       -- p->ws_is (complex units, as stored)
 *               i32 offsets[N/8]        -- p->offsets (float offsets into out; ptrdiff_t on the target)
 *               f32 ee_ws[4] ; f32 eo_ws[4] ; f32 oe_ws[4]
 *               f32 in[2N]              -- interleaved complex input of the transform
 *               u32 ncalls ; CALL[ncalls]
 *   CALL      : u32 kind (0=e 1=o 2=x4 3=x8 4=x8_t) ; u32 inv (0=_f 1=_i) ;
 *               u32 data_off (floats from out; e/o: 0) ; u32 n (size arg, complex; x4: 16; e/o: N) ;
 *               u32 ws_off (floats from p->ws; e/o: 0xFFFFFFFF) ; u32 len (floats touched: e/o 2N, x4 32, x8 2n) ;
 *               f32 pre[len]  -- ONLY for x4/x8/x8_t: out[data_off .. data_off+len) before the call
 *               f32 post[len] -- out[data_off .. data_off+len) after the call
 * Calls are in the exact order in which src/ffts_static.c@b22d839 issued them (recorded with ld --wrap
 * around the real ARM32 neon_static_* asm).                                                              */
#ifndef G1V_H
#define G1V_H
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
enum { G1K_E = 0, G1K_O = 1, G1K_X4 = 2, G1K_X8 = 3, G1K_X8T = 4 };
#define G1_NO_WS 0xFFFFFFFFu
extern const char *const g1_kind_name[5];
typedef struct {
  uint32_t kind, inv, data_off, n, ws_off, len;
  float *pre, *post;            /* pre == NULL for e/o */
} g1_call;
typedef struct {
  uint32_t N; int32_t sign; uint32_t seed;
  uint32_t i0, i1, n_luts, ws_len;
  float *ws; uint32_t *ws_is; int32_t *offsets;
  float ee_ws[4], eo_ws[4], oe_ws[4];
  float *in;
  uint32_t ncalls; g1_call *calls;
} g1_xform;
int  g1v_read_header(FILE *f);              /* 1 ok, 0 bad */
int  g1v_read(FILE *f, g1_xform *x);        /* 1 ok, 0 EOF; aborts on a truncated file */
void g1v_free(g1_xform *x);
void g1v_write_header(FILE *f);
uint64_t g1_fnv64(const void *p, size_t nbytes);
/* floats the kernel reads from ws (from ref.c: x4 reads ws[0..8), x8/x8_t read 24 floats per 32 points) */
static inline uint32_t g1_ws_need(uint32_t kind, uint32_t n){ return kind == G1K_X4 ? 8u : (kind >= G1K_X8 ? 24u*(n/32u) : 0u); }
#endif
