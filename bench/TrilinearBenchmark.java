import io.github.h2sxxa.crema.engine.NoiseNative;

import java.util.ArrayList;
import java.util.List;
import java.util.SplittableRandom;

public final class TrilinearBenchmark {
    private static final int COARSE_X = 5;
    private static final int COARSE_Y = 49;
    private static final int COARSE_Z = 5;
    private static final int DST_X = 16;
    private static final int DST_Y = 384;
    private static final int DST_Z = 16;
    private static final int CELL_XZ = 4;
    private static final int CELL_Y = 8;

    private TrilinearBenchmark() {
    }

    public static void run(BenchHarness harness) {
        SplittableRandom random = harness.random("trilinear");
        List<Case> cases = new ArrayList<>(harness.cases());
        for (int caseIndex = 0; caseIndex < harness.cases(); caseIndex++) {
            float[] coarse = new float[COARSE_X * COARSE_Y * COARSE_Z];
            for (int i = 0; i < coarse.length; i++) {
                coarse[i] = random.nextFloat() * 2.0f - 1.0f;
            }
            Case testCase = new Case(coarse,
                    new float[DST_X * DST_Y * DST_Z],
                    new float[DST_X * DST_Y * DST_Z]);
            javaTrilinear(testCase.coarse, COARSE_X, COARSE_Y, COARSE_Z,
                    testCase.javaOut, DST_X, DST_Y, DST_Z, CELL_XZ, CELL_Y);
            NoiseNative.trilinear_interpolate_raw(
                    testCase.coarse, COARSE_X, COARSE_Y, COARSE_Z, 0, 0, 0,
                    testCase.rustOut, DST_X, DST_Y, DST_Z, 0, 0, 0, CELL_XZ, CELL_Y);
            for (int i = 0; i < testCase.javaOut.length; i++) {
                float error = Math.abs(testCase.javaOut[i] - testCase.rustOut[i]);
                BenchHarness.check(error <= 1e-5f,
                        "Trilinear mismatch at case=" + caseIndex + ", index=" + i);
            }
            cases.add(testCase);
        }

        BenchHarness.Cursor javaCursor = BenchHarness.cursor(cases.size());
        BenchHarness.Cursor rustCursor = BenchHarness.cursor(cases.size());
        harness.measure(
                String.format("Trilinear Interp (5x49x5 -> 16x384x16, %d cases)", cases.size()),
                () -> {
                    Case testCase = cases.get(javaCursor.next());
                    javaTrilinear(testCase.coarse, COARSE_X, COARSE_Y, COARSE_Z,
                            testCase.javaOut, DST_X, DST_Y, DST_Z, CELL_XZ, CELL_Y);
                    return Float.floatToIntBits(testCase.javaOut[0]);
                },
                () -> {
                    Case testCase = cases.get(rustCursor.next());
                    NoiseNative.trilinear_interpolate_raw(
                            testCase.coarse, COARSE_X, COARSE_Y, COARSE_Z, 0, 0, 0,
                            testCase.rustOut, DST_X, DST_Y, DST_Z, 0, 0, 0, CELL_XZ, CELL_Y);
                    return Float.floatToIntBits(testCase.rustOut[0]);
                });
    }

    private static void javaTrilinear(
            float[] coarse, int coarseX, int coarseY, int coarseZ,
            float[] dst, int dstX, int dstY, int dstZ, int cellXz, int cellY) {
        float invXz = 1.0f / cellXz;
        float invY = 1.0f / cellY;
        for (int iz = 0; iz < dstZ; iz++) {
            int cz0 = iz / cellXz;
            int cz1 = Math.min(cz0 + 1, coarseZ - 1);
            float fz = (iz % cellXz) * invXz;
            for (int ix = 0; ix < dstX; ix++) {
                int cx0 = ix / cellXz;
                int cx1 = Math.min(cx0 + 1, coarseX - 1);
                float fx = (ix % cellXz) * invXz;
                int b00 = (cz0 * coarseX + cx0) * coarseY;
                int b10 = (cz0 * coarseX + cx1) * coarseY;
                int b01 = (cz1 * coarseX + cx0) * coarseY;
                int b11 = (cz1 * coarseX + cx1) * coarseY;
                int dstBase = (iz * dstX + ix) * dstY;
                for (int iy = 0; iy < dstY; iy++) {
                    int cy0 = iy / cellY;
                    int cy1 = Math.min(cy0 + 1, coarseY - 1);
                    float fy = (iy % cellY) * invY;
                    float x00 = coarse[b00 + cy0] + fx * (coarse[b10 + cy0] - coarse[b00 + cy0]);
                    float x10 = coarse[b01 + cy0] + fx * (coarse[b11 + cy0] - coarse[b01 + cy0]);
                    float y0 = x00 + fz * (x10 - x00);
                    float x01 = coarse[b00 + cy1] + fx * (coarse[b10 + cy1] - coarse[b00 + cy1]);
                    float x11 = coarse[b01 + cy1] + fx * (coarse[b11 + cy1] - coarse[b01 + cy1]);
                    float y1 = x01 + fz * (x11 - x01);
                    dst[dstBase + iy] = y0 + fy * (y1 - y0);
                }
            }
        }
    }

    private static final class Case {
        final float[] coarse;
        final float[] javaOut;
        final float[] rustOut;

        Case(float[] coarse, float[] javaOut, float[] rustOut) {
            this.coarse = coarse;
            this.javaOut = javaOut;
            this.rustOut = rustOut;
        }
    }
}
