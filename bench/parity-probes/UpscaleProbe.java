import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.core.CremaNative;
import io.github.h2sxxa.crema.engine.NoiseNative;

import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import net.minecraft.world.level.levelgen.densityfunction.DensityBuffer;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;
import net.minecraft.world.level.levelgen.densityfunction.op.upscale.PolymorphicUpscaler;
import net.minecraft.world.level.levelgen.densityfunction.op.upscale.UpscaleFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.upscale.Upscaler;

/**
 * Headless parity probe for MC 26.4 {@code Upscaler#doUpscale} and the native
 * {@code NoiseNative#upscale_volume_raw} implementation.
 */
public final class UpscaleProbe {
    private static final Method PLAN_UPSAMPLE;

    static {
        try {
            PLAN_UPSAMPLE = Class.forName(
                            "net.minecraft.world.level.levelgen.densityfunction.op.upscale.UpscaleFunction$Axis")
                    .getDeclaredMethod("planUpsample", int.class, int.class, int.class);
            PLAN_UPSAMPLE.setAccessible(true);
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    public static void main(String[] args) throws Exception {
        long seed = 20261219L;
        for (String arg : args) {
            if (arg.startsWith("--seed=")) {
                seed = Long.parseLong(arg.substring("--seed=".length()));
            }
        }
        bootstrap();

        List<Case> cases = new ArrayList<>();
        UpscaleFunction.Mode[] modes = UpscaleFunction.Mode.values();
        for (UpscaleFunction.Mode modeX : modes) {
            for (UpscaleFunction.Mode modeY : modes) {
                for (UpscaleFunction.Mode modeZ : modes) {
                    cases.add(new Case(
                            "step1-" + modeX + "-" + modeY + "-" + modeZ,
                            modeX, modeY, modeZ,
                            2, 3, 4,
                            -5, 7, -3,
                            13, 9, 11,
                            1, 1, 1));
                }
            }
        }
        int[][] cells = {
                {1, 1, 1},
                {3, 2, 5},
                {8, 4, 6},
                {16, 8, 12},
                {64, 3, 7},
        };
        for (int[] cell : cells) {
            for (int modeX = 0; modeX < modes.length; modeX++) {
                UpscaleFunction.Mode modeY = modes[(modeX + 1) % modes.length];
                UpscaleFunction.Mode modeZ = modes[(modeX + 2) % modes.length];
                cases.add(new Case(
                        "edge-" + cell[0] + "-" + cell[1] + "-" + cell[2] + "-" + modeX,
                        modes[modeX], modeY, modeZ,
                        cell[0], cell[1], cell[2],
                        3, -9, 5,
                        17, 15, 19,
                        1, 1, 1));
            }
        }
        cases.add(new Case(
                "step-cell-aligned",
                UpscaleFunction.Mode.INTERPOLATE_CUBIC,
                UpscaleFunction.Mode.B_SPLINE_CUBIC,
                UpscaleFunction.Mode.INTERPOLATE_COSINE,
                4, 4, 4,
                0, 0, 0,
                12, 8, 16,
                4, 4, 4));
        cases.add(new Case(
                "nearest-aligned",
                UpscaleFunction.Mode.NEAREST_NEIGHBOR,
                UpscaleFunction.Mode.NEAREST_NEIGHBOR,
                UpscaleFunction.Mode.NEAREST_NEIGHBOR,
                4, 8, 4,
                0, 0, 0,
                12, 16, 12,
                1, 1, 1));

        Random random = new Random(seed);
        int failures = 0;
        float maxDiffAll = 0.0f;
        long checkedValues = 0;
        for (Case testCase : cases) {
            DensityBuffer input = DensityBuffer.createUnpooled(
                    testCase.inputVolume().size());
            float[] inputValues = input.asArrayUnsafe();
            for (int i = 0; i < inputValues.length; i++) {
                inputValues[i] = (random.nextFloat() - 0.5f) * 4.0f;
            }

            DensityBuffer vanilla = DensityBuffer.createUnpooled(
                    testCase.outputVolume().size());
            DensityBuffer nativeOut = DensityBuffer.createUnpooled(
                    testCase.outputVolume().size());

            PolymorphicUpscaler upscaler = new PolymorphicUpscaler(
                    new Upscaler.Parameters(
                            testCase.planX.mode(),
                            testCase.planY.mode(),
                            testCase.planZ.mode(),
                            testCase.planX.cellSize(),
                            testCase.planY.cellSize(),
                            testCase.planZ.cellSize()));
            upscaler.doUpscale(
                    testCase.planX, testCase.planY, testCase.planZ,
                    vanilla, testCase.outputVolume(),
                    input, testCase.inputVolume());

            boolean ok = NoiseNative.upscale_volume_raw(
                    inputValues,
                    nativeOut.asArrayUnsafe(),
                    testCase.inputVolume().sizeX(),
                    testCase.inputVolume().sizeY(),
                    testCase.inputVolume().sizeZ(),
                    testCase.outputVolume().sizeX(),
                    testCase.outputVolume().sizeY(),
                    testCase.outputVolume().sizeZ(),
                    testCase.planX.mode().ordinal(),
                    testCase.planX.cellOutputCount(),
                    testCase.planX.minCellOutput(),
                    testCase.planX.cellSize(),
                    testCase.planY.mode().ordinal(),
                    testCase.planY.cellOutputCount(),
                    testCase.planY.minCellOutput(),
                    testCase.planY.cellSize(),
                    testCase.planZ.mode().ordinal(),
                    testCase.planZ.cellOutputCount(),
                    testCase.planZ.minCellOutput(),
                    testCase.planZ.cellSize());
            if (!ok) {
                System.out.printf("%s: native rejected plan%n", testCase.name);
                failures++;
                continue;
            }

            float[] expected = vanilla.asArrayUnsafe();
            float[] actual = nativeOut.asArrayUnsafe();
            int mismatches = 0;
            float maxDiff = 0.0f;
            int worst = -1;
            for (int i = 0; i < expected.length; i++) {
                float diff = Math.abs(expected[i] - actual[i]);
                if (Float.isNaN(diff) || diff > maxDiff) {
                    maxDiff = diff;
                }
                if (Float.isNaN(diff) || diff > Math.max(1.0e-5f, Math.abs(expected[i]) * 1.0e-5f)) {
                    mismatches++;
                    if (worst < 0) {
                        worst = i;
                    }
                }
            }
            checkedValues += expected.length;
            maxDiffAll = Math.max(maxDiffAll, maxDiff);
            if (mismatches != 0) {
                failures += mismatches;
                int expectedZeros = 0;
                int actualZeros = 0;
                for (int i = 0; i < expected.length; i++) {
                    if (expected[i] == 0.0f) {
                        expectedZeros++;
                    }
                    if (actual[i] == 0.0f) {
                        actualZeros++;
                    }
                }
                System.out.printf(
                        "%s: mismatches=%d maxDiff=%.3e first=%d java=%.9g native=%.9g "
                                + "zeros=(%d,%d) plans=(%s,%s,%s) input=%dx%dx%d output=%dx%dx%d%n",
                        testCase.name, mismatches, maxDiff, worst,
                        expected[worst], actual[worst],
                        expectedZeros, actualZeros,
                        testCase.planX, testCase.planY, testCase.planZ,
                        testCase.inputVolume().sizeX(),
                        testCase.inputVolume().sizeY(),
                        testCase.inputVolume().sizeZ(),
                        testCase.outputVolume().sizeX(),
                        testCase.outputVolume().sizeY(),
                        testCase.outputVolume().sizeZ());
            }
        }
        System.out.printf(
                "upscale parity: cases=%d values=%d mismatches=%d maxDiff=%.3e%n",
                cases.size(), checkedValues, failures, maxDiffAll);
        if (failures != 0) {
            throw new IllegalStateException("upscale parity mismatches: " + failures);
        }
    }

    private static void bootstrap() {
        CremaNative.on_loader_init("neoforge");
        CremaConfig.set_master_enabled(true);
        CremaConfig.set_noise_enabled(true);
        CremaConfig.set_trace_enabled(Boolean.getBoolean("crema.trace"));
    }

    private static final class Case {
        final String name;
        final Upscaler.AxisPlan planX;
        final Upscaler.AxisPlan planY;
        final Upscaler.AxisPlan planZ;
        final DensityVolume inputVolume;
        final DensityVolume outputVolume;

        Case(
                String name,
                UpscaleFunction.Mode modeX,
                UpscaleFunction.Mode modeY,
                UpscaleFunction.Mode modeZ,
                int cellX,
                int cellY,
                int cellZ,
                int minX,
                int minY,
                int minZ,
                int sizeX,
                int sizeY,
                int sizeZ,
                int stepX,
                int stepY,
                int stepZ) {
            this.name = name;
            this.planX = plan(new UpscaleFunction.Axis(modeX, cellX), minX, sizeX, stepX);
            this.planY = plan(new UpscaleFunction.Axis(modeY, cellY), minY, sizeY, stepY);
            this.planZ = plan(new UpscaleFunction.Axis(modeZ, cellZ), minZ, sizeZ, stepZ);
            this.inputVolume = new DensityVolume(
                    planX.cellSampleCount(),
                    planY.cellSampleCount(),
                    planZ.cellSampleCount(),
                    planX.cellSampleMinBlock(),
                    planY.cellSampleMinBlock(),
                    planZ.cellSampleMinBlock(),
                    planX.cellSampleStep(),
                    planY.cellSampleStep(),
                    planZ.cellSampleStep());
            this.outputVolume = new DensityVolume(
                    sizeX, sizeY, sizeZ,
                    minX, minY, minZ,
                    stepX, stepY, stepZ);
        }

        private static Upscaler.AxisPlan plan(
                UpscaleFunction.Axis axis, int minBlock, int size, int stepBlock) {
            try {
                Upscaler.AxisPlan plan = (Upscaler.AxisPlan) PLAN_UPSAMPLE.invoke(
                        axis, minBlock, size, stepBlock);
                if (plan == null) {
                    throw new IllegalArgumentException(
                            "Invalid probe plan: min=" + minBlock
                                    + " size=" + size + " step=" + stepBlock
                                    + " axis=" + axis);
                }
                return plan;
            } catch (ReflectiveOperationException e) {
                throw new IllegalStateException(e);
            }
        }

        DensityVolume inputVolume() {
            return inputVolume;
        }

        DensityVolume outputVolume() {
            return outputVolume;
        }
    }
}
