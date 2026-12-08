import io.github.h2sxxa.crema.engine.NoiseNative;

import java.util.ArrayList;
import java.util.List;
import java.util.SplittableRandom;

public final class NoiseBenchmark {
    private static final float[] GRAD_X = {1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, 0, -1, 0};
    private static final float[] GRAD_Y = {1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1};
    private static final float[] GRAD_Z = {0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 0, 1, 0, -1};
    private static final double WRAP_ROUND_OFF = 33_554_432.0;
    private static final double WRAP_HALF = 16_777_216.0;
    private static final int SIZE_X = 16;
    private static final int SIZE_Y = 384;
    private static final int SIZE_Z = 16;

    private NoiseBenchmark() {
    }

    public static void run(BenchHarness harness) {
        benchPerlinVolume(harness, 0.015, "PerlinNoise Low-Freq  (scale=0.015)");
        benchPerlinVolume(harness, 0.5, "PerlinNoise High-Freq (scale=0.500)");
    }

    private static void benchPerlinVolume(BenchHarness harness, double scale, String label) {
        SplittableRandom random = harness.random("noise." + scale);
        List<Case> cases = new ArrayList<>(harness.cases());
        for (int caseIndex = 0; caseIndex < harness.cases(); caseIndex++) {
            byte[] perms = shuffledPermutation(random);
            int[] p512 = new int[512];
            for (int i = 0; i < 512; i++) {
                p512[i] = perms[i & 255] & 255;
            }
            double originX = (random.nextDouble() - 0.5) * 2048.0;
            double originY = (random.nextDouble() - 0.5) * 2048.0;
            double originZ = (random.nextDouble() - 0.5) * 2048.0;
            Case testCase = new Case(perms, p512,
                    new float[SIZE_X * SIZE_Y * SIZE_Z],
                    new float[SIZE_X * SIZE_Y * SIZE_Z],
                    originX, originY, originZ);

            javaPerlinVolume(testCase.p512, testCase.javaOut,
                    SIZE_X, SIZE_Y, SIZE_Z, scale, scale,
                    testCase.originX, testCase.originY, testCase.originZ);
            NoiseNative.add_perlin_to_volume_raw(
                    testCase.perms,
                    testCase.originX, testCase.originY, testCase.originZ,
                    testCase.rustOut,
                    SIZE_X, SIZE_Y, SIZE_Z, 0, 0, 0, 1, 1, 1,
                    scale, scale, 1.0f);
            for (int i = 0; i < testCase.javaOut.length; i++) {
                float error = Math.abs(testCase.javaOut[i] - testCase.rustOut[i]);
                BenchHarness.check(error <= 1e-4f,
                        "Perlin mismatch at case=" + caseIndex + ", index=" + i
                                + ": Java=" + testCase.javaOut[i]
                                + ", Rust=" + testCase.rustOut[i]);
            }
            cases.add(testCase);
        }

        BenchHarness.Cursor javaCursor = BenchHarness.cursor(cases.size());
        BenchHarness.Cursor rustCursor = BenchHarness.cursor(cases.size());
        harness.measure(
                label + String.format(", %d cases", cases.size()),
                () -> {
                    Case testCase = cases.get(javaCursor.next());
                    javaPerlinVolume(testCase.p512, testCase.javaOut,
                            SIZE_X, SIZE_Y, SIZE_Z, scale, scale,
                            testCase.originX, testCase.originY, testCase.originZ);
                    return Float.floatToIntBits(testCase.javaOut[0]);
                },
                () -> {
                    Case testCase = cases.get(rustCursor.next());
                    NoiseNative.add_perlin_to_volume_raw(
                            testCase.perms,
                            testCase.originX, testCase.originY, testCase.originZ,
                            testCase.rustOut,
                            SIZE_X, SIZE_Y, SIZE_Z, 0, 0, 0, 1, 1, 1,
                            scale, scale, 1.0f);
                    return Float.floatToIntBits(testCase.rustOut[0]);
                });
    }

    private static byte[] shuffledPermutation(SplittableRandom random) {
        byte[] perms = new byte[256];
        for (int i = 0; i < 256; i++) {
            perms[i] = (byte) i;
        }
        for (int i = 255; i > 0; i--) {
            int j = random.nextInt(i + 1);
            byte tmp = perms[i];
            perms[i] = perms[j];
            perms[j] = tmp;
        }
        return perms;
    }

    private static void javaPerlinVolume(
            int[] p, float[] out, int sizeX, int sizeY, int sizeZ,
            double xzScale, double yScale, double originX, double originY, double originZ) {
        for (int iz = 0; iz < sizeZ; iz++) {
            double wz = wrap(originZ + iz * xzScale);
            int zi = ((int) Math.floor(wz)) & 255;
            float zf = (float) (wz - Math.floor(wz));
            float w = fade(zf);
            for (int ix = 0; ix < sizeX; ix++) {
                double wx = wrap(originX + ix * xzScale);
                int xi = ((int) Math.floor(wx)) & 255;
                float xf = (float) (wx - Math.floor(wx));
                float u = fade(xf);
                int base = (iz * sizeX + ix) * sizeY;
                int px0 = p[xi];
                int px1 = p[xi + 1];
                int lastYi = Integer.MIN_VALUE;
                int h000 = 0;
                int h100 = 0;
                int h010 = 0;
                int h110 = 0;
                int h001 = 0;
                int h101 = 0;
                int h011 = 0;
                int h111 = 0;
                for (int iy = 0; iy < sizeY; iy++) {
                    double wy = wrap(originY + iy * yScale);
                    int yi = ((int) Math.floor(wy)) & 255;
                    float yf = (float) (wy - Math.floor(wy));
                    if (yi != lastYi) {
                        lastYi = yi;
                        int a = px0 + yi;
                        int b = px1 + yi;
                        int aa = p[a] + zi;
                        int ab = p[a + 1] + zi;
                        int ba = p[b] + zi;
                        int bb = p[b + 1] + zi;
                        h000 = p[aa];
                        h100 = p[ba];
                        h010 = p[ab];
                        h110 = p[bb];
                        h001 = p[aa + 1];
                        h101 = p[ba + 1];
                        h011 = p[ab + 1];
                        h111 = p[bb + 1];
                    }
                    float v = fade(yf);
                    float g000 = grad(h000, xf, yf, zf);
                    float g100 = grad(h100, xf - 1.0f, yf, zf);
                    float g010 = grad(h010, xf, yf - 1.0f, zf);
                    float g110 = grad(h110, xf - 1.0f, yf - 1.0f, zf);
                    float g001 = grad(h001, xf, yf, zf - 1.0f);
                    float g101 = grad(h101, xf - 1.0f, yf, zf - 1.0f);
                    float g011 = grad(h011, xf, yf - 1.0f, zf - 1.0f);
                    float g111 = grad(h111, xf - 1.0f, yf - 1.0f, zf - 1.0f);
                    float x00 = g000 + u * (g100 - g000);
                    float x10 = g010 + u * (g110 - g010);
                    float y0 = x00 + v * (x10 - x00);
                    float x01 = g001 + u * (g101 - g001);
                    float x11 = g011 + u * (g111 - g011);
                    float y1 = x01 + v * (x11 - x01);
                    out[base + iy] += y0 + w * (y1 - y0);
                }
            }
        }
    }

    private static float grad(int hash, float x, float y, float z) {
        int index = hash & 15;
        return GRAD_X[index] * x + GRAD_Y[index] * y + GRAD_Z[index] * z;
    }

    private static float fade(float value) {
        return value * value * value * (value * (value * 6.0f - 15.0f) + 10.0f);
    }

    private static double wrap(double value) {
        if (value >= -WRAP_HALF && value < WRAP_HALF) {
            return value;
        }
        return value - Math.floor(value / WRAP_ROUND_OFF + 0.5) * WRAP_ROUND_OFF;
    }

    private static final class Case {
        final byte[] perms;
        final int[] p512;
        final float[] javaOut;
        final float[] rustOut;
        final double originX;
        final double originY;
        final double originZ;

        Case(byte[] perms, int[] p512, float[] javaOut, float[] rustOut,
             double originX, double originY, double originZ) {
            this.perms = perms;
            this.p512 = p512;
            this.javaOut = javaOut;
            this.rustOut = rustOut;
            this.originX = originX;
            this.originY = originY;
            this.originZ = originZ;
        }
    }
}
