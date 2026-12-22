/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */

/*

This file is part of FFTS -- The Fastest Fourier Transform in the South

Copyright (c) 2016, Jukka Ojanen <jukka.ojanen@kolumbus.fi>
Copyright (c) 2012, Anthony M. Blake <amb@anthonix.com>
Copyright (c) 2012, The University of Waikato 

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
* Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.
* Neither the name of the organization nor the
names of its contributors may be used to endorse or promote products
derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL ANTHONY M. BLAKE BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

*/

/* ref.c -- bit-exact C model of src/neon_static.s @ b22d839.
 * Every expression mirrors the exact operand order of the asm so that, with
 * -ffp-contract=off, results are bit-identical (verified by harness.c).
 * Data layout conventions:
 *   input of e/o : interleaved complex  in[2n]=re, in[2n+1]=im
 *   "split block": 8 floats = 4 complex: [re0 re1 re2 re3 im0 im1 im2 im3]
 * PM(a,b): forward a-b, inverse a+b.     MP(a,b): forward a+b, inverse a-b.
 * With -DREF_FUSED, ref_static_x4 and ref_static_x8 (and nothing else) are the bit-exact model of the fused form of
 * the x kernels (tools/neon64/gen_x48.py --form fused) instead of src/neon_static.s; see x_mul below.  */
#include <stddef.h>
#include <stdint.h>
#ifdef REF_FUSED
#include <math.h>
#endif
#include "ref.h"

typedef struct { float re, im; } cpx;
#define PM(a,b) (inv ? (a)+(b) : (a)-(b))
#define MP(a,b) (inv ? (a)-(b) : (a)+(b))
static inline cpx add(cpx a, cpx b){ cpx r={a.re+b.re, a.im+b.im}; return r; }
static inline cpx sub(cpx a, cpx b){ cpx r={a.re-b.re, a.im-b.im}; return r; }
/* a*(w0 + i*w1), asm order:  re = re*w0 - im*w1 ; im = im*w0 + re*w1 */
static inline cpx tw_mul (cpx a, float w0, float w1){ cpx r; r.re = a.re*w0 - a.im*w1; r.im = a.im*w0 + a.re*w1; return r; }
/* a*conj(w0 + i*w1), asm order: re = im*w1 + re*w0 ; im = im*w0 - re*w1 */
static inline cpx tw_mulc(cpx a, float w0, float w1){ cpx r; r.re = a.im*w1 + a.re*w0; r.im = a.im*w0 - a.re*w1; return r; }
/* The twiddle products of x4 and x8, x = x_mul(..), y = x_mulc(..), and the sums that read them, x_add(x,y) and
 * x_sub(x,y). By default those of the leaves. REF_FUSED: of the two products of a sum, the one with the REAL part of
 * the data is rounded and the one with the imaginary part is fused (one rounding, fmaf; fmaf(-n,m,a) is FMLS):
 *   x.re = fl(a.re*w0) - a.im*w1    x.im = fl(a.re*w1) + a.im*w0
 *   y.re = fl(a.re*w0) + a.im*w1    y.im = fl(a.re*w1) - a.im*w0 = MINUS the imaginary part of a*conj(w)
 * so x_add and x_sub take y.im with the opposite sign. Writing y.im as a.im*w0 - fl(a.re*w1) instead would give the
 * other sign to an exact zero, and another value when the rounding mode is not symmetric (RM, RP). */
#ifdef REF_FUSED
static inline cpx x_mul (cpx a, float w0, float w1){ cpx r; r.re = fmaf(-a.im, w1, a.re*w0); r.im = fmaf( a.im, w0, a.re*w1); return r; }
static inline cpx x_mulc(cpx a, float w0, float w1){ cpx r; r.re = fmaf( a.im, w1, a.re*w0); r.im = fmaf(-a.im, w0, a.re*w1); return r; }
static inline cpx x_add(cpx x, cpx y){ cpx r={x.re+y.re, x.im-y.im}; return r; }
static inline cpx x_sub(cpx x, cpx y){ cpx r={x.re-y.re, x.im+y.im}; return r; }
#else
#define x_mul  tw_mul
#define x_mulc tw_mulc
#define x_add  add
#define x_sub  sub
#endif
static inline cpx ldc(const float *p){ cpx r={p[0],p[1]}; return r; }
static void st_split4(float *d, cpx a, cpx b, cpx c, cpx e){
  d[0]=a.re; d[1]=b.re; d[2]=c.re; d[3]=e.re; d[4]=a.im; d[5]=b.im; d[6]=c.im; d[7]=e.im; }
static void st_leaf8(float *d, const cpx Y[8]){ st_split4(d, Y[0],Y[1],Y[2],Y[3]); st_split4(d+8, Y[4],Y[5],Y[6],Y[7]); }

/* ---- EE leaf: natural-order DFT8 of X[0..7]  (loop "1:" and, with rotated X, loop "3:"/"4:") */
static void leaf_ee(const cpx X[8], cpx Y[8], float w0, float w1, int inv){
  cpx A = sub(X[1],X[5]), B = sub(X[7],X[3]), S73 = add(X[7],X[3]);
  cpx TA = tw_mul(A,w0,w1), TB = tw_mulc(B,w0,w1);
  cpx C = sub(X[2],X[6]), D = sub(X[0],X[4]);
  cpx S15 = add(X[1],X[5]), S26 = add(X[2],X[6]), S04 = add(X[0],X[4]);
  cpx q7 = sub(S15,S73), q9 = sub(S04,S26), q13 = sub(TA,TB), q5 = add(TA,TB);
  cpx q10 = add(S15,S73), q11 = add(S04,S26);
  cpx P, Q;                          /* fwd: P = D - iC (q14), Q = D + iC (q15) */
  P.re = MP(D.re, C.im); P.im = PM(D.im, C.re);
  Q.re = PM(D.re, C.im); Q.im = MP(D.im, C.re);
  Y[0] = add(q11,q10);
  Y[1] = add(P,q5);
  Y[2].re = MP(q9.re, q7.im); Y[2].im = PM(q9.im, q7.re);
  Y[3].re = MP(Q.re, q13.im); Y[3].im = PM(Q.im, q13.re);
  Y[4] = sub(q11,q10);
  Y[5] = sub(P,q5);
  Y[6].re = PM(q9.re, q7.im); Y[6].im = MP(q9.im, q7.re);
  Y[7].re = PM(Q.re, q13.im); Y[7].im = MP(Q.im, q13.re);
}
/* ---- OO leaf: two DFT4s: Y0..3 = DFT4(X0,X2,X4,X6), Y4..7 = DFT4(X7,X1,X3,X5) */
static void leaf_oo(const cpx X[8], cpx Y[8], int inv){
  cpx S26 = add(X[2],X[6]), C = sub(X[2],X[6]), D = sub(X[0],X[4]), S04 = add(X[0],X[4]);
  Y[2] = sub(S04,S26);
  Y[3].im = MP(D.im, C.re); Y[1].im = PM(D.im, C.re);
  Y[3].re = PM(D.re, C.im); Y[1].re = MP(D.re, C.im);
  Y[0] = add(S04,S26);
  cpx S15 = add(X[1],X[5]), S73 = add(X[7],X[3]), D15 = sub(X[1],X[5]), D73 = sub(X[7],X[3]);
  Y[6] = sub(S73,S15);
  Y[4] = add(S73,S15);
  Y[7].im = MP(D73.im, D15.re); Y[5].im = PM(D73.im, D15.re);
  Y[7].re = PM(D73.re, D15.im); Y[5].re = MP(D73.re, D15.im);
}
static void gather(const float *const x[8], int lane, const int map[8], cpx X[8]){
  for (int s=0;s<8;s++) X[s] = ldc(x[map[s]] + 2*lane);
}
static const int MAP_ID[8]  = {0,1,2,3,4,5,6,7};
static const int MAP_ROT[8] = {7,0,1,2,3,4,5,6};   /* slot s reads region (s+7)%8 */

/* ---- EO block (neon_static_e, lines 165-261): lane A = EE (via element trick), lane B = OO */
static void blk_eo(const float *const x[8], float *outA, float *outB, const float *eo, int inv){
  cpx Y[8], Yb[8]; cpx XA[8], XB[8];
  gather(x,0,MAP_ID,XA); gather(x,1,MAP_ID,XB);
  /* lane B: DFT4 pair, op order of lines 166-226 (same trees as leaf_oo) */
  leaf_oo(XB, Yb, inv);
  st_leaf8(outB, Yb);
  /* lane A */
  const cpx *X = XA;
  cpx D = sub(X[0],X[4]), S04 = add(X[0],X[4]), C = sub(X[2],X[6]), S26 = add(X[2],X[6]);
  cpx Z[4];
  Z[0] = add(S04,S26);
  Z[1].im = PM(D.im, C.re); Z[3].im = MP(D.im, C.re);
  Z[2] = sub(S04,S26);
  Z[1].re = MP(D.re, C.im); Z[3].re = PM(D.re, C.im);
  cpx V73[2] = { add(X[7],X[3]), sub(X[7],X[3]) };   /* element0 = S73, element1 = D73 */
  cpx V15[2] = { add(X[1],X[5]), sub(X[1],X[5]) };
  for (int e=0;e<2;e++){
    float w0 = eo[e], w1 = eo[2+e];
    cpx T73 = tw_mulc(V73[e], w0, w1), T15 = tw_mul(V15[e], w0, w1);
    cpx s = add(T15,T73), d = sub(T15,T73);
    Y[e]   = add(Z[e], s);
    Y[4+e] = sub(Z[e], s);
    Y[2+e].re = MP(Z[2+e].re, d.im); Y[2+e].im = PM(Z[2+e].im, d.re);
    Y[6+e].re = PM(Z[2+e].re, d.im); Y[6+e].im = MP(Z[2+e].im, d.re);
  }
  st_leaf8(outA, Y);
}
/* ---- OE block (neon_static_o, lines 616-718): lane A = OO, lane B = EE on rotated input */
static void blk_oe(const float *const x[8], float *outA, float *outB, const float *oe, int inv){
  cpx XA[8], XB[8], Y[8];
  gather(x,0,MAP_ID,XA); gather(x,1,MAP_ID,XB);
  cpx G[2] = { XA[2], XB[6] }, H[2] = { XA[6], XB[2] };   /* the vld1+vorr+vtrn.32-d "blend" */
  cpx Zo[2][4]; cpx Zp[2][4]; cpx Dd[2], S04[2], q8[2], q10[2];
  for (int L=0; L<2; L++){
    const cpx *X = L ? XB : XA;
    cpx D = sub(X[0],X[4]); S04[L] = add(X[0],X[4]); Dd[L] = D;
    q8[L] = sub(G[L],H[L]); q10[L] = add(G[L],H[L]);
    Zo[L][0] = add(S04[L], q10[L]);
    Zo[L][1].im = PM(D.im, q8[L].re); Zo[L][3].im = MP(D.im, q8[L].re);
    Zo[L][2] = sub(S04[L], q10[L]);
    Zo[L][1].re = MP(D.re, q8[L].im); Zo[L][3].re = PM(D.re, q8[L].im);
    cpx S15 = add(X[1],X[5]), D15 = sub(X[1],X[5]), D73 = sub(X[7],X[3]), S73 = add(X[7],X[3]);
    Zp[L][0] = add(S73,S15);
    Zp[L][1].im = PM(D73.im, D15.re); Zp[L][3].im = MP(D73.im, D15.re);
    Zp[L][2] = sub(S73,S15);
    Zp[L][1].re = MP(D73.re, D15.im); Zp[L][3].re = PM(D73.re, D15.im);
  }
  st_split4(outA,   Zo[0][0],Zo[0][1],Zo[0][2],Zo[0][3]);
  st_split4(outA+8, Zp[0][0],Zp[0][1],Zp[0][2],Zp[0][3]);
  /* lane B: elements (S04,D04) * w and (S62,D62) * conj(w) with lane-B G=X6,H=X2 */
  cpx V04[2] = { S04[1], Dd[1] }, V62[2] = { q10[1], q8[1] };
  for (int e=0;e<2;e++){
    float w0 = oe[e], w1 = oe[2+e];
    cpx T04 = tw_mul(V04[e], w0, w1), T62 = tw_mulc(V62[e], w0, w1);
    cpx s = add(T04,T62), d = sub(T04,T62);
    Y[e]   = add(Zp[1][e], s);
    Y[4+e] = sub(Zp[1][e], s);
    Y[2+e].re = MP(Zp[1][2+e].re, d.im); Y[2+e].im = PM(Zp[1][2+e].im, d.re);
    Y[6+e].re = PM(Zp[1][2+e].re, d.im); Y[6+e].im = MP(Zp[1][2+e].im, d.re);
  }
  st_leaf8(outB, Y);
}

static void run_leaves(const ffts_plan_t *p, const float *in, float *out, int inv, int odd){
  const size_t N = p->N;
  const ptrdiff_t *os = p->offsets;              /* asm: ldr r3,[r12],#4 (32-bit entries) */
  const float *ee = (const float*)p->ee_ws;
  const float *eo = (const float*)(odd ? p->oe_ws : p->eo_ws);
  const float *x[8];
  for (int k=0;k<8;k++) x[k] = in + 2*k*(N/8);   /* asm: r1,r7,r5,r10,r4,r8,r6,r9 */
  cpx X[8], Y[8];
  #define ADV() do{ os += 2; for(int k=0;k<8;k++) x[k] += 4; }while(0)
  size_t it = p->i0;
  do {                                            /* loop "1:" (do-while: needs i0 >= 1) */
    for (int L=0; L<2; L++){ gather(x,L,MAP_ID,X); leaf_ee(X,Y,ee[L],ee[2+L],inv); st_leaf8(out+os[L],Y); }
    ADV();
  } while (--it);
  if (!odd){
    blk_eo(x, out+os[0], out+os[1], eo, inv); ADV();
    if (p->i1 == 0) return;
    for (it = p->i1; it; --it){ for (int L=0;L<2;L++){ gather(x,L,MAP_ID,X); leaf_oo(X,Y,inv); st_leaf8(out+os[L],Y);} ADV(); }
    for (it = p->i1; it; --it){ for (int L=0;L<2;L++){ gather(x,L,MAP_ROT,X); leaf_ee(X,Y,ee[L],ee[2+L],inv); st_leaf8(out+os[L],Y);} ADV(); }
  } else {
    for (it = p->i1; it; --it){ for (int L=0;L<2;L++){ gather(x,L,MAP_ID,X); leaf_oo(X,Y,inv); st_leaf8(out+os[L],Y);} ADV(); }
    blk_oe(x, out+os[0], out+os[1], eo, inv); ADV();
    for (it = p->i1; it; --it){ for (int L=0;L<2;L++){ gather(x,L,MAP_ROT,X); leaf_ee(X,Y,ee[L],ee[2+L],inv); st_leaf8(out+os[L],Y);} ADV(); }
  }
}
void ref_static_e(const ffts_plan_t *p, const void *in, void *out, int inv){ run_leaves(p,(const float*)in,(float*)out,inv,0); }
void ref_static_o(const ffts_plan_t *p, const void *in, void *out, int inv){ run_leaves(p,(const float*)in,(float*)out,inv,1); }

/* ---- x4: one 16-point conjugate-pair split-radix combine on 4 split blocks (32 floats) */
void ref_static_x4(float *data, const float *ws, int inv){
  float o[32];
  for (int j=0;j<4;j++){
    float wr = ws[j], wi = ws[4+j];
    cpx z0={data[j],data[4+j]}, z1={data[8+j],data[12+j]}, z2={data[16+j],data[20+j]}, z3={data[24+j],data[28+j]};
    cpx a = x_mul(z2,wr,wi), b = x_mulc(z3,wr,wi);
    cpx s = x_add(a,b), d = x_sub(a,b);
    cpx y0 = add(z0,s), y2 = sub(z0,s), y1, y3;
    y1.re = MP(z1.re, d.im); y1.im = PM(z1.im, d.re);
    y3.re = PM(z1.re, d.im); y3.im = MP(z1.im, d.re);
    o[j]=y0.re; o[4+j]=y0.im; o[8+j]=y1.re; o[12+j]=y1.im; o[16+j]=y2.re; o[20+j]=y2.im; o[24+j]=y3.re; o[28+j]=y3.im;
  }
  for (int i=0;i<32;i++) data[i]=o[i];
}
/* ---- x8 / x8_t: two fused split-radix levels over 8 regions of N/8 complex each.
 *      N = complex size of this sub-transform, data in split blocks.
 *      transposed_out=1 (x8_t): final stores re-interleave to [re im re im ...] (vst2). */
void ref_static_x8(float *data, size_t N, const float *ws, int inv, int transposed_out){
  float *r[8]; for (int m=0;m<8;m++) r[m] = data + m*(N/4);
  for (size_t it = 0; it < N/32; it++){
    float o[8][8];
    for (int j=0;j<4;j++){
      float wr1=ws[j], wi1=ws[4+j], wr2=ws[8+j], wi2=ws[12+j], wr3=ws[16+j], wi3=ws[20+j];
      cpx z[8]; for (int m=0;m<8;m++){ z[m].re = r[m][j]; z[m].im = r[m][4+j]; }
      cpx a = x_mul(z[2],wr1,wi1), b = x_mulc(z[3],wr1,wi1);
      cpx dab = x_sub(a,b), sab = x_add(a,b);
      cpx v1, v3;
      v1.re = MP(z[1].re, dab.im); v1.im = PM(z[1].im, dab.re);
      v3.re = PM(z[1].re, dab.im); v3.im = MP(z[1].im, dab.re);
      cpx c = x_mul(z[4],wr2,wi2), d = x_mulc(z[6],wr2,wi2);
      cpx u0 = add(z[0],sab), u2 = sub(z[0],sab);
      cpx scd = x_add(c,d), dcd = x_sub(c,d);
      cpx y0 = add(u0,scd), y4 = sub(u0,scd), y2, y6;
      y2.re = MP(u2.re, dcd.im); y2.im = PM(u2.im, dcd.re);
      y6.re = PM(u2.re, dcd.im); y6.im = MP(u2.im, dcd.re);
      cpx e = x_mul(z[5],wr3,wi3), f = x_mulc(z[7],wr3,wi3);
      cpx sef = x_add(e,f), def = x_sub(e,f);
      cpx y1 = add(v1,sef), y5 = sub(v1,sef), y3, y7;
      y3.re = MP(v3.re, def.im); y3.im = PM(v3.im, def.re);
      y7.re = PM(v3.re, def.im); y7.im = MP(v3.im, def.re);
      cpx y[8] = {y0,y1,y2,y3,y4,y5,y6,y7};
      for (int m=0;m<8;m++){
        if (!transposed_out){ o[m][j] = y[m].re; o[m][4+j] = y[m].im; }
        else               { o[m][2*j] = y[m].re; o[m][2*j+1] = y[m].im; }
      }
    }
    for (int m=0;m<8;m++){ for (int i=0;i<8;i++) r[m][i] = o[m][i]; r[m] += 8; }
    ws += 24;
  }
}
