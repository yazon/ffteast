/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025-2026 Wojciech Czaplejewicz
 */

/*
 *  This file is part of FFTS -- The Fastest Fourier Transform in the South
 *
 * Copyright (c) 2013, Michael Zucchi <notzed@gmail.com>
 *
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above copyright
 *     notice, this list of conditions and the following disclaimer in the
 *     documentation and/or other materials provided with the distribution.
 *   * Neither the name of the organization nor the
 *     names of its contributors may be used to endorse or promote products
 *     derived from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL ANTHONY M. BLAKE BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
package nz.ac.waikato.ffts;

import java.nio.ByteOrder;
import java.nio.FloatBuffer;

/**
 * A plan for a fast Fourier transform in single precision.
 *
 * <p>Complex data is stored as interleaved (real, imaginary) pairs of floats, data of more than one dimension in row-major
 * order. A real transform of a last size N uses N floats on the real side and N/2 + 1 complex values, N + 2 floats, on
 * the complex side; {@link #inputLength()} and {@link #outputLength()} give the lengths of a plan in floats. No transform
 * is normalised: a forward and a backward one give the input times the product of the sizes.
 *
 * <p>A complex size of one dimension can be as large as 2^28 if it is 2^a, or 2^a * 3^b * 5^c with a of at least 2, and as
 * large as 2^27 if it is not; in a 32-bit process the limits are 2^26 and 2^25. The last size of a real transform must be
 * even and can be twice as large as a complex size can be: half of it must be within the limits.
 *
 * <p>A plan holds memory outside the Java heap until {@link #close()} or {@link #free()}; the garbage collector does not
 * release it.
 *
 * <p>Threads: a plan runs one transform at a time, further calls on the same plan wait. Different plans run in parallel.
 */
public final class FFTS implements AutoCloseable {
    /** The sign of a forward transform. */
    public static final int FORWARD = -1;
    /** The sign of a backward transform. */
    public static final int BACKWARD = 1;

    /* The number of the plan in the native table, 0 when closed; never a pointer. Guarded by this. */
    private long p;
    private final int inputLength;
    private final int outputLength;

    private FFTS(int inputLength, int outputLength) {
        this.inputLength = inputLength;
        this.outputLength = outputLength;
    }

    /**
     * A complex transform of N points; any N of at least 2, up to the largest size.
     *
     * @param sign {@link #FORWARD} or {@link #BACKWARD}
     * @param N the size
     * @return the plan
     * @throws IllegalArgumentException if a parameter is not supported
     * @throws OutOfMemoryError if the memory for the plan is missing
     */
    public static FFTS complex(int sign, int N) {
        int length = complexLength(sign, N);
        FFTS plan = new FFTS(length, length);
        return plan.open(complex_1d(N, sign));
    }

    /**
     * A complex transform of N1 rows of N2 points; any sizes of at least 2. See {@link #complex(int, int)}.
     */
    public static FFTS complex(int sign, int N1, int N2) {
        return complex(sign, new int[] {N1, N2});
    }

    /**
     * A complex transform of one or more dimensions, the last of which is contiguous. See {@link #complex(int, int)}.
     */
    public static FFTS complex(int sign, int... Ns) {
        int[] sizes = Ns.clone();
        int length = complexLength(sign, sizes);
        FFTS plan = new FFTS(length, length);
        return plan.open(complex_nd(sizes, sign));
    }

    /**
     * A real transform of N points; any even N of at least 4. Forward: N floats to N + 2; backward: N + 2 to N.
     *
     * @param sign {@link #FORWARD} or {@link #BACKWARD}
     * @param N the size
     * @return the plan
     * @throws IllegalArgumentException if a parameter is not supported
     * @throws OutOfMemoryError if the memory for the plan is missing
     */
    public static FFTS real(int sign, int N) {
        return real(sign, new int[] {N});
    }

    /**
     * A real transform of N1 rows of N2 points; any N1 of at least 2 and any even N2 of at least 4. The real side has
     * N1 * N2 floats, the complex side N1 * (N2 + 2). See {@link #real(int, int)}.
     */
    public static FFTS real(int sign, int N1, int N2) {
        return real(sign, new int[] {N1, N2});
    }

    /**
     * A real transform of one or two dimensions. See {@link #real(int, int)} and {@link #real(int, int, int)}.
     */
    public static FFTS real(int sign, int... Ns) {
        int[] sizes = Ns.clone();
        checkSign(sign);
        if (sizes.length < 1 || sizes.length > 2) {
            throw new IllegalArgumentException("A real transform has one or two dimensions, not " + sizes.length);
        }
        int last = sizes[sizes.length - 1];
        int rows = sizes.length == 2 ? sizes[0] : 1;
        if (last < 4 || last % 2 != 0) {
            throw new IllegalArgumentException("The last size of a real transform must be even, 4 or greater: " + last);
        }
        if (sizes.length == 2 && rows < 2) {
            throw new IllegalArgumentException("A size must be at least 2: " + rows);
        }
        int complexSide = length((long) rows, (long) last + 2);
        int realSide = rows * last;
        FFTS plan = sign == FORWARD ? new FFTS(realSide, complexSide) : new FFTS(complexSide, realSide);
        return plan.open(sizes.length == 1 ? real_1d(last, sign) : real_nd(sizes, sign));
    }

    /** The number of floats that a transform reads. */
    public int inputLength() {
        return inputLength;
    }

    /** The number of floats that a transform writes. */
    public int outputLength() {
        return outputLength;
    }

    /**
     * Transforms src into dst, two different arrays, from their first elements on. See
     * {@link #execute(float[], int, float[], int)}.
     */
    public void execute(float[] src, float[] dst) {
        execute(src, 0, dst, 0);
    }

    /**
     * Transforms {@link #inputLength()} floats of src from soff on into {@link #outputLength()} floats of dst from doff on.
     * No other element of dst and none of src changes.
     *
     * @throws NullPointerException if an array is null
     * @throws IllegalArgumentException if src and dst are the same array, an offset is negative or an array too short
     * @throws IllegalStateException if the plan is closed
     */
    public synchronized void execute(float[] src, int soff, float[] dst, int doff) {
        checkOpen();
        if (src == null || dst == null) {
            throw new NullPointerException("The input and the output array are required");
        }
        if (src == dst) {
            throw new IllegalArgumentException("The input and the output must be different arrays");
        }
        checkRange("input", src.length, soff, inputLength);
        checkRange("output", dst.length, doff, outputLength);
        execute(p, inputLength, src, soff, dst, doff);
    }

    /**
     * Transforms {@link #inputLength()} floats from the position of src on into {@link #outputLength()} floats from the
     * position of dst on, without a copy when both start at an address that is a multiple of 16. The positions stay. The
     * memory of the buffers must stay valid until the call returns.
     *
     * @throws NullPointerException if a buffer is null
     * @throws IllegalArgumentException if a buffer is not direct, not in native byte order or too short, dst is read-only, or
     *         the two overlap
     * @throws IllegalStateException if the plan is closed
     */
    public synchronized void execute(FloatBuffer src, FloatBuffer dst) {
        checkOpen();
        if (src == null || dst == null) {
            throw new NullPointerException("The input and the output buffer are required");
        }
        if (!src.isDirect() || !dst.isDirect() || src.order() != ByteOrder.nativeOrder() || dst.order() != ByteOrder.nativeOrder()) {
            throw new IllegalArgumentException("The buffers must be direct and in native byte order");
        }
        if (dst.isReadOnly()) {
            throw new IllegalArgumentException("The output buffer is read-only");
        }
        checkRange("input", src.limit(), src.position(), inputLength);
        checkRange("output", dst.limit(), dst.position(), outputLength);
        // a buffer whose memory was released throws here; the native code could not tell
        src.get(src.position());
        dst.get(dst.position());
        execute(p, inputLength, src, src.position(), dst, dst.position());
    }

    /** Releases the memory of the plan. Further calls do nothing. */
    public synchronized void free() {
        if (p != 0) {
            long handle = p;
            p = 0;
            free(handle);
        }
    }

    /** The same as {@link #free()}. */
    @Override
    public void close() {
        free();
    }

    private synchronized FFTS open(long handle) {
        if (handle == 0) {
            throw new OutOfMemoryError("No memory for the transform plan");
        }
        p = handle;
        return this;
    }

    private void checkOpen() {
        if (p == 0) {
            throw new IllegalStateException("The plan is closed");
        }
    }

    private static void checkSign(int sign) {
        if (sign != FORWARD && sign != BACKWARD) {
            throw new IllegalArgumentException("The sign must be FORWARD or BACKWARD: " + sign);
        }
    }

    private static void checkRange(String what, int length, int offset, int count) {
        if (offset < 0 || offset > length || length - offset < count) {
            throw new IllegalArgumentException("The " + what + " needs " + count + " floats from offset " + offset
                    + ", and has " + length);
        }
    }

    private static int complexLength(int sign, int... sizes) {
        checkSign(sign);
        if (sizes.length < 1) {
            throw new IllegalArgumentException("A transform has at least one dimension");
        }
        long floats = 2;
        for (int size : sizes) {
            if (size < 2) {
                throw new IllegalArgumentException("A size must be at least 2: " + size);
            }
            floats = length(floats, size);
        }
        return (int) floats;
    }

    private static int length(long a, long b) {
        if (a * b > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("The transform is too large for a Java array");
        }
        return (int) (a * b);
    }

    static {
        System.loadLibrary("ffts_jni");
    }

    private static native long complex_1d(int N, int sign);

    private static native long complex_nd(int[] Ns, int sign);

    private static native long real_1d(int N, int sign);

    private static native long real_nd(int[] Ns, int sign);

    private static native void execute(long p, long size, float[] src, int soff, float[] dst, int doff);

    private static native void execute(long p, long size, FloatBuffer src, int soff, FloatBuffer dst, int doff);

    private static native void free(long p);
}
