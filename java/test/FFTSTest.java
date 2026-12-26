/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025-2026 Wojciech Czaplejewicz
 */

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.atomic.AtomicReference;
import nz.ac.waikato.ffts.FFTS;

/**
 * The contract of the Java class: results against a double-precision transform, every documented exception, offsets, buffers,
 * threads and closed plans. Prints one line per part and "END FFTSTest checks=n"; the exit status is 0 if all hold.
 *
 * <p>With the argument "faults" it uses the hooks of java/test/alloc_hooks.c and lets every allocation fail in turn.
 */
public final class FFTSTest {
    private static long checks;

    private interface Call {
        void run();
    }

    private static native void failAfter(long allocations);

    private static native long liveBlocks();

    private static void check(boolean ok, String what) {
        checks++;
        if (!ok) {
            throw new AssertionError(what);
        }
    }

    private static void expect(Class<? extends Throwable> type, String what, Call call) {
        Throwable t = null;
        try {
            call.run();
        } catch (Throwable e) {
            t = e;
        }
        check(t != null && t.getClass() == type, what + ": " + t + ", not " + type.getSimpleName());
    }

    /* the transform of the interleaved x along one dimension, by definition; n points, step apart */
    private static void dft(double[] x, int from, int n, int step, int sign) {
        double[] y = new double[2 * n];
        double[] c = new double[n];
        double[] s = new double[n];
        for (int k = 0; k < n; k++) {
            c[k] = Math.cos(2 * Math.PI * k / n);
            s[k] = sign * Math.sin(2 * Math.PI * k / n);
        }
        for (int k = 0; k < n; k++) {
            for (int j = 0; j < n; j++) {
                int t = (int) ((long) k * j % n);
                double re = x[2 * (from + j * step)];
                double im = x[2 * (from + j * step) + 1];
                y[2 * k] += re * c[t] - im * s[t];
                y[2 * k + 1] += re * s[t] + im * c[t];
            }
        }
        for (int k = 0; k < n; k++) {
            x[2 * (from + k * step)] = y[2 * k];
            x[2 * (from + k * step) + 1] = y[2 * k + 1];
        }
    }

    private static double[] full(double[] x, int sign, int... sizes) {
        int total = x.length / 2;
        int step = total;
        double[] y = x.clone();
        for (int size : sizes) {
            step /= size;
            for (int i = 0; i < total; i++) {
                if (i / step % size == 0) {
                    dft(y, i, size, step, sign);
                }
            }
        }
        return y;
    }

    private static double error(float[] a, int from, double[] b) {
        double e = 0;
        double m = 0;
        for (int i = 0; i < b.length; i++) {
            double d = a[from + i] - b[i];
            e += d * d;
            m += b[i] * b[i];
        }
        return Math.sqrt(e / m);
    }

    private static float[] noise(int n, long seed) {
        Random r = new Random(seed);
        float[] x = new float[n];
        for (int i = 0; i < n; i++) {
            x[i] = r.nextFloat() * 2 - 1;
        }
        return x;
    }

    private static double[] wide(float[] x) {
        double[] y = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            y[i] = x[i];
        }
        return y;
    }

    private static void complexResults() {
        int[][] shapes = {{2}, {3}, {4}, {8}, {16}, {32}, {90}, {100}, {512}, {1000}, {1001}, {1920}, {2048}, {2, 2}, {3, 5}, {8, 8},
            {9, 8}, {16, 32}, {31, 33}, {64, 10}, {20, 45}, {2, 3, 4}, {8, 4, 8}, {3, 5, 12}, {7}, {15}, {98}, {2250}, {7, 22},
            {3, 7, 12}};
        for (int[] shape : shapes) {
            for (int sign = -1; sign <= 1; sign += 2) {
                FFTS plan = shape.length == 1 ? FFTS.complex(sign, shape[0])
                        : shape.length == 2 ? FFTS.complex(sign, shape[0], shape[1]) : FFTS.complex(sign, shape);
                float[] in = noise(plan.inputLength(), shape[0]);
                float[] out = new float[plan.outputLength()];
                check(in.length == out.length, "complex lengths");
                plan.execute(in, out);
                double e = error(out, 0, full(wide(in), sign, shape));
                check(e < 1e-6, "complex " + java.util.Arrays.toString(shape) + " " + sign + ": error " + e);
                plan.close();
            }
        }
    }

    private static void largeSizes() {
        for (int n = 4096; n <= 1 << 17; n *= 2) {
            float[] in = noise(2 * n, n);
            float[] mid = new float[2 * n];
            float[] out = new float[2 * n];
            try (FFTS forward = FFTS.complex(FFTS.FORWARD, n); FFTS backward = FFTS.complex(FFTS.BACKWARD, n)) {
                forward.execute(in, mid);
                backward.execute(mid, out);
            }
            double[] want = wide(in);
            for (int i = 0; i < want.length; i++) {
                want[i] *= n;
            }
            check(error(out, 0, want) < 1e-6, "round trip " + n);
        }
    }

    private static void realResults() {
        int[][] shapes = {{1, 4}, {1, 8}, {1, 16}, {1, 64}, {1, 1024}, {2, 4}, {3, 8}, {5, 16}, {8, 8}, {33, 64}, {64, 64},
            {1, 6}, {1, 12}, {1, 90}, {1, 100}, {1, 502}, {1, 1000}, {1, 1920}, {2, 6}, {3, 10}, {5, 12}, {9, 14}, {12, 96}, {33, 100},
            {1, 14}, {1, 98}, {7, 22}, {33, 98}};
        for (int[] shape : shapes) {
            int rows = shape[0];
            int n = shape[1];
            FFTS forward = rows == 1 ? FFTS.real(FFTS.FORWARD, n) : FFTS.real(FFTS.FORWARD, rows, n);
            FFTS backward = rows == 1 ? FFTS.real(FFTS.BACKWARD, n) : FFTS.real(FFTS.BACKWARD, new int[] {rows, n});
            check(forward.inputLength() == rows * n && forward.outputLength() == rows * (n + 2), "real forward lengths");
            check(backward.inputLength() == rows * (n + 2) && backward.outputLength() == rows * n, "real backward lengths");
            float[] in = noise(rows * n, rows + n);
            float[] mid = new float[rows * (n + 2)];
            float[] out = new float[rows * n];
            forward.execute(in, mid);
            double[] x = new double[2 * rows * n];
            for (int i = 0; i < in.length; i++) {
                x[2 * i] = in[i];
            }
            double[] y = full(x, -1, rows, n);
            double[] want = new double[mid.length];
            for (int r = 0; r < rows; r++) {
                System.arraycopy(y, 2 * r * n, want, r * (n + 2), n + 2);
            }
            check(error(mid, 0, want) < 1e-6, "real forward " + rows + "x" + n + ": error " + error(mid, 0, want));
            backward.execute(mid, out);
            double[] back = wide(in);
            for (int i = 0; i < back.length; i++) {
                back[i] *= rows * n;
            }
            check(error(out, 0, back) < 1e-6, "real backward " + rows + "x" + n + ": error " + error(out, 0, back));
            forward.close();
            backward.close();
        }
    }

    private static void arguments() {
        int[] bad = {Integer.MIN_VALUE, -2, 0, 1};
        for (int n : bad) {
            expect(IllegalArgumentException.class, "complex " + n, () -> FFTS.complex(-1, n));
            expect(IllegalArgumentException.class, "complex 8x" + n, () -> FFTS.complex(-1, 8, n));
            expect(IllegalArgumentException.class, "complex " + n + "x8", () -> FFTS.complex(-1, n, 8));
            expect(IllegalArgumentException.class, "real " + n, () -> FFTS.real(-1, n));
            expect(IllegalArgumentException.class, "real " + n + "x8", () -> FFTS.real(-1, n, 8));
        }
        for (int n : new int[] {2, 3, 5, 9, 1001}) {
            expect(IllegalArgumentException.class, "real " + n, () -> FFTS.real(-1, n));
            expect(IllegalArgumentException.class, "real 8x" + n, () -> FFTS.real(1, 8, n));
        }
        for (int sign : new int[] {-2, 0, 2}) {
            expect(IllegalArgumentException.class, "complex sign", () -> FFTS.complex(sign, 8));
            expect(IllegalArgumentException.class, "real sign", () -> FFTS.real(sign, 8));
        }
        expect(IllegalArgumentException.class, "no dimension", () -> FFTS.complex(-1, new int[0]));
        expect(IllegalArgumentException.class, "real rank 3", () -> FFTS.real(-1, new int[] {8, 8, 8}));
        expect(IllegalArgumentException.class, "too large", () -> FFTS.complex(-1, 1 << 30));
        expect(IllegalArgumentException.class, "too large 2-D", () -> FFTS.complex(-1, 1 << 20, 1 << 20));
        expect(IllegalArgumentException.class, "too large real", () -> FFTS.real(-1, 1 << 20, 1 << 20));
        expect(IllegalArgumentException.class, "2^29", () -> FFTS.complex(-1, 1 << 29));
        expect(IllegalArgumentException.class, "2^27 + 1", () -> FFTS.complex(1, (1 << 27) + 1));
        expect(IllegalArgumentException.class, "2^29 rows", () -> FFTS.complex(1, 1 << 29, 2));
        expect(IllegalArgumentException.class, "real 2^30", () -> FFTS.real(1, 1 << 30));
        expect(NullPointerException.class, "null sizes", () -> FFTS.complex(-1, (int[]) null));
    }

    private static void arrays() {
        FFTS plan = FFTS.complex(FFTS.FORWARD, 64);
        float[] in = noise(128, 1);
        float[] out = new float[128];
        float[] keep = in.clone();
        plan.execute(in, out);
        check(java.util.Arrays.equals(in, keep), "the input changed");
        float[] in2 = noise(128 + 9, 2);
        System.arraycopy(in, 0, in2, 5, 128);
        float[] out2 = new float[128 + 11];
        java.util.Arrays.fill(out2, 42f);
        plan.execute(in2, 5, out2, 7);
        for (int i = 0; i < out2.length; i++) {
            check(out2[i] == (i < 7 || i >= 135 ? 42f : out[i - 7]), "offsets: element " + i);
        }
        expect(IllegalArgumentException.class, "same array", () -> plan.execute(in, in));
        expect(IllegalArgumentException.class, "short input", () -> plan.execute(new float[127], out));
        expect(IllegalArgumentException.class, "short output", () -> plan.execute(in, new float[127]));
        expect(IllegalArgumentException.class, "input offset", () -> plan.execute(in, 1, out, 0));
        expect(IllegalArgumentException.class, "output offset", () -> plan.execute(in, 0, out, 1));
        expect(IllegalArgumentException.class, "negative offset", () -> plan.execute(in, -1, out, 0));
        expect(IllegalArgumentException.class, "huge offset", () -> plan.execute(in, Integer.MAX_VALUE, out, 0));
        expect(NullPointerException.class, "null input", () -> plan.execute(null, out));
        expect(NullPointerException.class, "null output", () -> plan.execute(in, null));
        plan.close();
        plan.close();
        plan.free();
        expect(IllegalStateException.class, "closed", () -> plan.execute(in, out));
    }

    private static FloatBuffer direct(int floats) {
        return ByteBuffer.allocateDirect(4 * floats).order(ByteOrder.nativeOrder()).asFloatBuffer();
    }

    private static void buffers() {
        FFTS plan = FFTS.real(FFTS.FORWARD, 256);
        float[] in = noise(256, 3);
        float[] want = new float[258];
        plan.execute(in, want);
        for (int from = 0; from < 5; from++) {
            FloatBuffer src = direct(300);
            FloatBuffer dst = direct(300);
            src.position(from);
            src.put(in);
            src.position(from);
            dst.position(2 * from);
            plan.execute(src, dst);
            check(src.position() == from && dst.position() == 2 * from, "the positions moved");
            for (int i = 0; i < 258; i++) {
                check(dst.get(2 * from + i) == want[i], "buffer element " + i + " from " + from);
            }
        }
        FloatBuffer src = direct(256);
        FloatBuffer dst = direct(258);
        FloatBuffer both = direct(600);
        expect(IllegalArgumentException.class, "heap buffer", () -> plan.execute(FloatBuffer.wrap(in), dst));
        expect(IllegalArgumentException.class, "short buffer", () -> plan.execute(direct(255), dst));
        expect(IllegalArgumentException.class, "short output buffer", () -> plan.execute(src, direct(257)));
        expect(IllegalArgumentException.class, "read-only output", () -> plan.execute(src, dst.asReadOnlyBuffer()));
        expect(IllegalArgumentException.class, "same buffer", () -> plan.execute(both, both));
        expect(NullPointerException.class, "null buffer", () -> plan.execute((FloatBuffer) null, dst));
        expect(IllegalArgumentException.class, "byte order",
            () -> plan.execute(ByteBuffer.allocateDirect(1024).order(ByteOrder.nativeOrder() == ByteOrder.BIG_ENDIAN
                ? ByteOrder.LITTLE_ENDIAN : ByteOrder.BIG_ENDIAN).asFloatBuffer(), dst));
        FloatBuffer second = both.duplicate();
        second.position(255);
        expect(IllegalArgumentException.class, "overlap", () -> plan.execute(both, second));
        second.position(256);
        plan.execute(both, second);
        plan.close();
        expect(IllegalStateException.class, "closed", () -> plan.execute(src, dst));
    }

    private static void threads() throws InterruptedException {
        FFTS shared = FFTS.complex(FFTS.FORWARD, 1024);
        float[] in = noise(2048, 4);
        float[] want = new float[2048];
        shared.execute(in, want);
        AtomicReference<Throwable> failure = new AtomicReference<>();
        List<Thread> all = new ArrayList<>();
        for (int t = 0; t < 8; t++) {
            Thread thread = new Thread(() -> {
                try {
                    float[] out = new float[2048];
                    for (int i = 0; i < 200; i++) {
                        shared.execute(in, out);
                        if (!java.util.Arrays.equals(out, want)) {
                            throw new AssertionError("shared plan");
                        }
                        try (FFTS own = FFTS.complex(FFTS.FORWARD, 1024)) {
                            own.execute(in, out);
                        }
                        if (!java.util.Arrays.equals(out, want)) {
                            throw new AssertionError("own plan");
                        }
                    }
                } catch (Throwable e) {
                    failure.compareAndSet(null, e);
                }
            });
            all.add(thread);
            thread.start();
        }
        for (Thread thread : all) {
            thread.join();
        }
        check(failure.get() == null, "threads: " + failure.get());
        Thread runner = new Thread(() -> {
            try {
                float[] out = new float[2048];
                while (true) {
                    shared.execute(in, out);
                }
            } catch (IllegalStateException e) {
                // closed by the other thread
            } catch (Throwable e) {
                failure.compareAndSet(null, e);
            }
        });
        runner.start();
        Thread.sleep(20);
        shared.close();
        runner.join();
        check(failure.get() == null, "close while running: " + failure.get());
    }

    private static void faults() {
        for (int kind = 0; kind < 6; kind++) {
            long before = liveBlocks();
            for (long k = 0; ; k++) {
                FFTS plan = null;
                boolean missing = false;
                failAfter(k);
                try {
                    plan = kind == 0 ? FFTS.complex(-1, 1024) : kind == 1 ? FFTS.complex(1, 98)
                            : kind == 2 ? FFTS.complex(-1, 16, 32) : kind == 3 ? FFTS.real(1, 8, 64)
                            : kind == 4 ? FFTS.complex(1, 100) : FFTS.complex(1, 90);
                } catch (OutOfMemoryError e) {
                    missing = true;
                } finally {
                    failAfter(-1);
                }
                if (missing) {
                    check(liveBlocks() == before, "a block left, kind " + kind + ", allocation " + k);
                    continue;
                }
                plan.execute(new float[plan.inputLength()], new float[plan.outputLength()]);
                plan.close();
                check(liveBlocks() == before, "a block left by close, kind " + kind);
                check(k > 3, "no allocation failed, kind " + kind);
                break;
            }
        }
        /* of the sizes above 2^27 only 2^a * 3^b * 5^c get as far as the memory */
        failAfter(2);
        expect(OutOfMemoryError.class, "3 * 2^26", () -> FFTS.complex(-1, 3 << 26));
        failAfter(2);
        expect(OutOfMemoryError.class, "5^12", () -> FFTS.complex(-1, 244140625));
        failAfter(2);
        expect(OutOfMemoryError.class, "2 * 3^17", () -> FFTS.complex(-1, 2 * 129140163));
        failAfter(2);
        expect(IllegalArgumentException.class, "2^27 + 4", () -> FFTS.complex(-1, (1 << 27) + 4));
        failAfter(-1);
    }

    public static void main(String[] args) throws Exception {
        complexResults();
        System.out.println("complex results: ok");
        largeSizes();
        System.out.println("round trips to 131072: ok");
        realResults();
        System.out.println("real results: ok");
        arguments();
        System.out.println("arguments: ok");
        arrays();
        System.out.println("arrays: ok");
        buffers();
        System.out.println("buffers: ok");
        threads();
        System.out.println("threads: ok");
        if (args.length > 0 && args[0].equals("faults")) {
            faults();
            System.out.println("allocation faults: ok");
        }
        System.out.println("END FFTSTest checks=" + checks);
    }
}
