// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2025–2026 Wojciech Czaplejewicz
//
// canary64.S -- ABI and FPCR canary trampoline of the oracle's port provider (kut_port.c) and of the union harnesses
// (stage S4, tests/gate/kernels/).
//   void g1_canary_call(void *fn, a0, a1, a2, uint64_t *st)  calls fn(a0, a1, a2) with a fully seeded register file
//   in:  st[3..16]  -> x3..x16 (caller-saved garbage; x3 is overwritten by a2), st[18..29] -> x18..x29 (x18 and the
//        callee-saved canaries), st[32..95] -> v0..v31 (lo, hi: garbage everywhere, canaries in v8-v15)
//   out: st[100..111] = x18..x29 after the call, st[132..195] = v0..v31 after the call (lo, hi),
//        st[196] = SP after - SP before, st[197] / st[198] = FPCR before / after the call
// FPCR is restored to its value before the call, so that a kernel that changes it is blamed for its own call only.
// x17 carries fn; the trampoline's own callee-saved state is preserved; st and SP are kept in .bss, so nothing the
// callee does to a general register is needed to find them again.
	.arch armv8-a
	.text
	.p2align 4
	.global g1_canary_call
	.type g1_canary_call, %function
g1_canary_call:
	sub	sp, sp, #176
	stp	x19, x20, [sp, #0]
	stp	x21, x22, [sp, #16]
	stp	x23, x24, [sp, #32]
	stp	x25, x26, [sp, #48]
	stp	x27, x28, [sp, #64]
	stp	x29, x30, [sp, #80]
	stp	d8, d9, [sp, #96]
	stp	d10, d11, [sp, #112]
	stp	d12, d13, [sp, #128]
	stp	d14, d15, [sp, #144]
	str	x18, [sp, #160]
	adrp	x9, g1c_st
	str	x4, [x9, :lo12:g1c_st]
	adrp	x9, g1c_sp
	mov	x10, sp
	str	x10, [x9, :lo12:g1c_sp]
	mrs	x10, fpcr
	str	x10, [x4, #1576]		// st[197]
	add	x10, x4, #256			// st[32]
	ld1	{v0.2d, v1.2d, v2.2d, v3.2d}, [x10], #64
	ld1	{v4.2d, v5.2d, v6.2d, v7.2d}, [x10], #64
	ld1	{v8.2d, v9.2d, v10.2d, v11.2d}, [x10], #64
	ld1	{v12.2d, v13.2d, v14.2d, v15.2d}, [x10], #64
	ld1	{v16.2d, v17.2d, v18.2d, v19.2d}, [x10], #64
	ld1	{v20.2d, v21.2d, v22.2d, v23.2d}, [x10], #64
	ld1	{v24.2d, v25.2d, v26.2d, v27.2d}, [x10], #64
	ld1	{v28.2d, v29.2d, v30.2d, v31.2d}, [x10], #64
	mov	x17, x0
	mov	x0, x1
	mov	x1, x2
	mov	x2, x3
	ldr	x3, [x4, #24]
	ldp	x5, x6, [x4, #40]
	ldp	x7, x8, [x4, #56]
	ldp	x9, x10, [x4, #72]
	ldp	x11, x12, [x4, #88]
	ldp	x13, x14, [x4, #104]
	ldp	x15, x16, [x4, #120]
	ldp	x18, x19, [x4, #144]
	ldp	x20, x21, [x4, #160]
	ldp	x22, x23, [x4, #176]
	ldp	x24, x25, [x4, #192]
	ldp	x26, x27, [x4, #208]
	ldp	x28, x29, [x4, #224]
	ldr	x4, [x4, #32]
	blr	x17
	adrp	x9, g1c_st
	ldr	x9, [x9, :lo12:g1c_st]
	add	x10, x9, #800			// st[100]
	stp	x18, x19, [x10, #0]
	stp	x20, x21, [x10, #16]
	stp	x22, x23, [x10, #32]
	stp	x24, x25, [x10, #48]
	stp	x26, x27, [x10, #64]
	stp	x28, x29, [x10, #80]
	add	x10, x9, #1056			// st[132]
	st1	{v0.2d, v1.2d, v2.2d, v3.2d}, [x10], #64
	st1	{v4.2d, v5.2d, v6.2d, v7.2d}, [x10], #64
	st1	{v8.2d, v9.2d, v10.2d, v11.2d}, [x10], #64
	st1	{v12.2d, v13.2d, v14.2d, v15.2d}, [x10], #64
	st1	{v16.2d, v17.2d, v18.2d, v19.2d}, [x10], #64
	st1	{v20.2d, v21.2d, v22.2d, v23.2d}, [x10], #64
	st1	{v24.2d, v25.2d, v26.2d, v27.2d}, [x10], #64
	st1	{v28.2d, v29.2d, v30.2d, v31.2d}, [x10], #64
	adrp	x11, g1c_sp
	ldr	x11, [x11, :lo12:g1c_sp]
	mov	x10, sp
	sub	x10, x10, x11			// SP delta (0 if the callee restored SP)
	str	x10, [x9, #1568]		// st[196]
	mov	sp, x11
	mrs	x10, fpcr
	str	x10, [x9, #1584]		// st[198]
	ldr	x10, [x9, #1576]		// st[197]
	msr	fpcr, x10			// FPCR as before the call
	ldr	x18, [sp, #160]
	ldp	d14, d15, [sp, #144]
	ldp	d12, d13, [sp, #128]
	ldp	d10, d11, [sp, #112]
	ldp	d8, d9, [sp, #96]
	ldp	x29, x30, [sp, #80]
	ldp	x27, x28, [sp, #64]
	ldp	x25, x26, [sp, #48]
	ldp	x23, x24, [sp, #32]
	ldp	x21, x22, [sp, #16]
	ldp	x19, x20, [sp, #0]
	add	sp, sp, #176
	ret
	.size g1_canary_call, .-g1_canary_call
	.bss
	.p2align 3
g1c_st:	.skip 8
g1c_sp:	.skip 8
	.section .note.GNU-stack,"",%progbits
