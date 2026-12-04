// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2025–2026 Wojciech Czaplejewicz
//
// bti_nolp.S -- the negative control of the gate's BTI enforcement runs (stage S7), with bti_probe.c.
// nolp() has no BTI landing pad, but the object carries the GNU property note BTI|PAC, so a program linked from it
// with -mbranch-protection=standard is marked BTI, and an indirect call (BLR) to nolp() must fault with SIGILL where
// BTI is enforced (qemu-aarch64 -cpu max).
	.text
	.p2align 4
	.global nolp
	.type nolp, %function
nolp:
	mov w0, #42
	ret
	.size nolp, .-nolp
	.pushsection .note.gnu.property, "a"
	.p2align 3
	.long 4, 16, 5
	.asciz "GNU"
	.long 0xc0000000, 4, 3, 0
	.popsection
	.section .note.GNU-stack, "", %progbits
