/*

 SPDX-License-Identifier: BSD-3-Clause
 Copyright (c) 2025–2026 Wojciech Czaplejewicz

 Common header of the AArch64 kernel sources (.S files, run through the C preprocessor).
 ELF only (Linux, Android): function symbols with type and size, a non-executable stack note and,
 when the compiler builds with branch protection, BTI landing pads and the GNU property note.

*/

#ifndef FFTS_NEON64_ASM_H
#define FFTS_NEON64_ASM_H

#include "ffts_asm_offsets.h"

/* -mbranch-protection=bti|standard defines __ARM_FEATURE_BTI_DEFAULT = 1: every function entry then
 * needs a landing pad. "hint #34" is BTI c; cores without FEAT_BTI (Armv8.0) execute it as a NOP. */
#if defined(__ARM_FEATURE_BTI_DEFAULT) && __ARM_FEATURE_BTI_DEFAULT == 1
#define FFTS_A64_BTI_C       hint #34
#define FFTS_A64_FEATURE_BTI 1
#else
#define FFTS_A64_BTI_C
#define FFTS_A64_FEATURE_BTI 0
#endif

/* -mbranch-protection=pac-ret|standard defines __ARM_FEATURE_PAC_DEFAULT. The kernels are leaf
 * functions that never save x30, so they need no signing; the note only marks them compatible. */
#if defined(__ARM_FEATURE_PAC_DEFAULT) && __ARM_FEATURE_PAC_DEFAULT != 0
#define FFTS_A64_FEATURE_PAC 2
#else
#define FFTS_A64_FEATURE_PAC 0
#endif

	.macro ffts_a64_func name
	.text
	.p2align 4
	.global \name
	.hidden \name
	.type \name, %function
\name:
	FFTS_A64_BTI_C
	.endm

	.macro ffts_a64_endfunc name
	.size \name, . - \name
	.endm

	/* the stack is never executable */
	.pushsection .note.GNU-stack, "", %progbits
	.popsection

#if FFTS_A64_FEATURE_BTI || FFTS_A64_FEATURE_PAC
	/* NT_GNU_PROPERTY_TYPE_0 with GNU_PROPERTY_AARCH64_FEATURE_1_AND: the linker keeps the BTI/PAC
	 * marking of the output only if every input object carries it. */
	.pushsection .note.gnu.property, "a"
	.p2align 3
	.long 4
	.long 16
	.long 5
	.asciz "GNU"
	.long 0xc0000000
	.long 4
	.long (FFTS_A64_FEATURE_BTI | FFTS_A64_FEATURE_PAC)
	.long 0
	.popsection
#endif

#endif /* FFTS_NEON64_ASM_H */
