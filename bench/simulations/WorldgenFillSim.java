import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.core.CremaNative;
import io.github.h2sxxa.crema.engine.NoiseNative;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import net.minecraft.SharedConstants;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.Beardifier;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.blending.Blender;
import net.minecraft.world.level.levelgen.densityfunction.DensityBuffer;
import net.minecraft.world.level.levelgen.densityfunction.DensitySampler;
import net.minecraft.world.level.levelgen.densityfunction.DensitySamplerSet;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;

/**
 * Headless {@code doFill} classification simulation.
 *
 * <p>Both arms sample the real Overworld {@code finalDensity} for a fresh
 * {@code NoiseChunk}, then classify every voxel. The Java arm calls
 * {@code Aquifer#computeSubstance} per block, matching vanilla. The native arm
 * converts the density buffer in place through
 * {@code NoiseNative#aquifer_compute_substance_batch} and replays the codes.
 *
 * <p>Block writes and heightmap updates are excluded because the native JVM
 * replay performs exactly the same writes as vanilla; including them would add
 * an identical cost to both arms. The reported delta is therefore the
 * density + aquifer-classification portion of {@code doFill}, not full CPS.
 */
public final class WorldgenFillSim {
    private static final int SIZE_X = 16;
    private static final int SIZE_Z = 16;
    private static final Field BUFFER_VALUES;
    private static final Method CREATE_FLUID_PICKER;

    static {
        try {
            BUFFER_VALUES = DensityBuffer.class.getDeclaredField("values");
            BUFFER_VALUES.setAccessible(true);
            CREATE_FLUID_PICKER = NoiseBasedChunkGenerator.class
                    .getDeclaredMethod("createFluidPicker", NoiseGeneratorSettings.class);
            CREATE_FLUID_PICKER.setAccessible(true);
        } catch (ReflectiveOperationException error) {
            throw new ExceptionInInitializerError(error);
        }
    }

    private WorldgenFillSim() {
    }

    public static void main(String[] args) throws Exception {
        Options options = Options.parse(args);
        bootstrap();

        HolderLookup.Provider lookup = VanillaRegistries.createWorldLookup();
        NoiseGeneratorSettings settings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState randomState = RandomState.create(
                lookup.lookupOrThrow(Registries.NOISE), options.seed, settings);
        Aquifer.FluidPicker fluidPicker =
                (Aquifer.FluidPicker) CREATE_FLUID_PICKER.invoke(null, settings);

        System.out.printf(
                "seed=%d chunks=%dx%d rounds=%d warmup=%d density=%s%n",
                options.seed, options.chunks, options.chunks, options.rounds,
                options.warmup, options.density);

        if (options.verify) {
            verifyParity(randomState, settings, fluidPicker, options.density);
        }

        for (int i = 0; i < options.warmup; i++) {
            measureRound(randomState, settings, fluidPicker, options, -(i + 1));
        }
        double[] javaDensity = new double[options.rounds];
        double[] javaClassify = new double[options.rounds];
        double[] nativeDensity = new double[options.rounds];
        double[] nativeClassify = new double[options.rounds];
        for (int round = 0; round < options.rounds; round++) {
            Measurement measurement =
                    measureRound(randomState, settings, fluidPicker, options, round);
            javaDensity[round] = measurement.javaDensityMs;
            javaClassify[round] = measurement.javaClassifyMs;
            nativeDensity[round] = measurement.nativeDensityMs;
            nativeClassify[round] = measurement.nativeClassifyMs;
        }

        System.out.printf(
                "Java:   density %.3f ms/chunk  classify %.3f ms/chunk  total %.3f ms/chunk%n",
                median(javaDensity), median(javaClassify), median(sum(javaDensity, javaClassify)));
        System.out.printf(
                "Native: density %.3f ms/chunk  classify %.3f ms/chunk  total %.3f ms/chunk%n",
                median(nativeDensity), median(nativeClassify),
                median(sum(nativeDensity, nativeClassify)));
        double javaTotal = median(javaDensity) + median(javaClassify);
        double nativeTotal = median(nativeDensity) + median(nativeClassify);
        System.out.printf("doFill classification speedup: %.3fx%n", javaTotal / nativeTotal);
    }

    private static void verifyParity(
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            DensityMode density) throws Exception {
        List<Chunk> chunks = createChunks(
                randomState, settings, fluidPicker, 1, 0);
        long checked = 0;
        long mismatches = 0;
        float maxDensityDiff = 0.0f;
        for (Chunk chunk : chunks) {
            if (density == DensityMode.REAL) {
                chunk.sampleJava();
                chunk.sampleNative();
            } else {
                chunk.fillDensity(density.value);
            }
            maxDensityDiff = Math.max(maxDensityDiff, chunk.maxDensityDiff());
            if (!chunk.batchNative()) {
                throw new IllegalStateException("native aquifer batch fallback");
            }
            int index = 0;
            for (int iz = 0; iz < SIZE_Z; iz++) {
                int z = chunk.volume.minBlockZ() + iz;
                for (int ix = 0; ix < SIZE_X; ix++) {
                    int x = chunk.volume.minBlockX() + ix;
                    for (int iy = 0; iy < chunk.volume.sizeY(); iy++) {
                        int y = chunk.volume.minBlockY() + iy;
                        int expected = chunk.javaCode(x, y, z, chunk.javaValues[index]);
                        int actual = (int) chunk.nativeValues[index];
                        if (expected != actual) {
                            if (mismatches < 10) {
                                System.out.printf(
                                        "mismatch pos=(%d,%d,%d) density=%.6f expected=%d actual=%d%n",
                                        x, y, z, chunk.javaValues[index], expected, actual);
                            }
                            mismatches++;
                        }
                        checked++;
                        index++;
                    }
                }
            }
        }
        System.out.printf(
                "parity: checked=%d mismatches=%d maxDensityDiff=%.3e%n",
                checked, mismatches, maxDensityDiff);
        if (mismatches != 0 || maxDensityDiff > 1e-4f) {
            throw new IllegalStateException("doFill classification parity mismatch");
        }
    }

    private static Measurement measureRound(
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            Options options,
            int round) throws Exception {
        List<Chunk> javaChunks = createChunks(
                randomState, settings, fluidPicker, options.chunks, round);
        long javaDensityNanos = 0;
        long javaClassifyNanos = 0;
        for (Chunk chunk : javaChunks) {
            long start = System.nanoTime();
            if (options.density == DensityMode.REAL) {
                chunk.sampleJava();
            } else {
                chunk.fillDensity(options.density.value);
            }
            long split = System.nanoTime();
            chunk.classifyJava();
            long end = System.nanoTime();
            javaDensityNanos += split - start;
            javaClassifyNanos += end - split;
        }

        List<Chunk> nativeChunks = createChunks(
                randomState, settings, fluidPicker, options.chunks, round);
        long nativeDensityNanos = 0;
        long nativeClassifyNanos = 0;
        for (Chunk chunk : nativeChunks) {
            long start = System.nanoTime();
            if (options.density == DensityMode.REAL) {
                chunk.sampleNative();
            } else {
                chunk.fillDensity(options.density.value);
            }
            long split = System.nanoTime();
            if (!chunk.batchNative()) {
                throw new IllegalStateException("native aquifer batch fallback");
            }
            chunk.replayCodes();
            long end = System.nanoTime();
            nativeDensityNanos += split - start;
            nativeClassifyNanos += end - split;
        }

        int chunkCount = javaChunks.size();
        return new Measurement(
                javaDensityNanos / 1_000_000.0 / chunkCount,
                javaClassifyNanos / 1_000_000.0 / chunkCount,
                nativeDensityNanos / 1_000_000.0 / chunkCount,
                nativeClassifyNanos / 1_000_000.0 / chunkCount);
    }

    private static List<Chunk> createChunks(
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            int count,
            int round) throws Exception {
        List<Chunk> chunks = new ArrayList<>(count * count);
        int half = count / 2;
        int origin = round * (count + 1);
        for (int cz = -half + origin; cz < count - half + origin; cz++) {
            for (int cx = -half + origin; cx < count - half + origin; cx++) {
                chunks.add(Chunk.create(randomState, settings, fluidPicker, cx, cz));
            }
        }
        return chunks;
    }

    private static double median(double[] values) {
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        return sorted[sorted.length / 2];
    }

    private static double[] sum(double[] left, double[] right) {
        double[] values = new double[left.length];
        for (int i = 0; i < left.length; i++) {
            values[i] = left[i] + right[i];
        }
        return values;
    }

    private static void bootstrap() throws Exception {
        ClassLoader loader = WorldgenFillSim.class.getClassLoader();
        Class.forName("net.minecraft.SharedConstants", true, loader)
                .getMethod("tryDetectVersion")
                .invoke(null);
        Class.forName("net.minecraft.server.Bootstrap", true, loader)
                .getMethod("bootStrap")
                .invoke(null);
        CremaNative.on_loader_init("neoforge");
        CremaConfig.set_master_enabled(true);
        CremaConfig.set_noise_enabled(true);
        CremaConfig.set_trace_enabled(Boolean.getBoolean("crema.trace"));
        Class.forName("io.github.h2sxxa.crema.engine.NativeAquiferFill");
    }

    private static final class Measurement {
        final double javaDensityMs;
        final double javaClassifyMs;
        final double nativeDensityMs;
        final double nativeClassifyMs;

        Measurement(
                double javaDensityMs,
                double javaClassifyMs,
                double nativeDensityMs,
                double nativeClassifyMs) {
            this.javaDensityMs = javaDensityMs;
            this.javaClassifyMs = javaClassifyMs;
            this.nativeDensityMs = nativeDensityMs;
            this.nativeClassifyMs = nativeClassifyMs;
        }
    }

    private static final class Chunk {
        final DensityVolume volume;
        final DensityBuffer javaBuffer;
        final DensityBuffer nativeBuffer;
        final float[] javaValues;
        final float[] nativeValues;
        final DensitySampler.Bound bound;
        final NoiseChunk noiseChunk;
        final Aquifer aquifer;
        final int nativeSlot;
        final boolean boundNative;
        long sink;

        private Chunk(
                DensityVolume volume,
                DensityBuffer javaBuffer,
                DensityBuffer nativeBuffer,
                float[] javaValues,
                float[] nativeValues,
                DensitySampler.Bound bound,
                NoiseChunk noiseChunk,
                Aquifer aquifer,
                int nativeSlot,
                boolean boundNative) {
            this.volume = volume;
            this.javaBuffer = javaBuffer;
            this.nativeBuffer = nativeBuffer;
            this.javaValues = javaValues;
            this.nativeValues = nativeValues;
            this.bound = bound;
            this.noiseChunk = noiseChunk;
            this.aquifer = aquifer;
            this.nativeSlot = nativeSlot;
            this.boundNative = boundNative;
        }

        static Chunk create(
                RandomState randomState,
                NoiseGeneratorSettings settings,
                Aquifer.FluidPicker fluidPicker,
                int chunkX,
                int chunkZ) throws Exception {
            NoiseSettings noiseSettings = settings.noiseSettings();
            ChunkPos pos = new ChunkPos(chunkX, chunkZ);
            DensityVolume volume = new DensityVolume(
                    SIZE_X, noiseSettings.height(), SIZE_Z,
                    pos.getMinBlockX(), noiseSettings.minY(), pos.getMinBlockZ());
            NoiseChunk noiseChunk = new NoiseChunk(
                    randomState, Beardifier.EMPTY, settings, fluidPicker,
                    Blender.empty(), volume);
            DensitySamplerSet samplers = noiseChunk.cachingSamplers();
            DensitySampler.Bound bound =
                    samplers.get(settings.noiseRouter().finalDensity());
            int size = volume.size();
            DensityBuffer javaBuffer = DensityBuffer.createUnpooled(size);
            DensityBuffer nativeBuffer = DensityBuffer.createUnpooled(size);
            float[] javaValues = (float[]) BUFFER_VALUES.get(javaBuffer);
            float[] nativeValues = (float[]) BUFFER_VALUES.get(nativeBuffer);
            int nativeSlot = NoiseNative.register_density_dag_object(
                    bound.sampler(), volume.sizeX(), volume.sizeY(), volume.sizeZ());
            boolean boundNative = nativeSlot == -3;
            if (nativeSlot < 0 && !boundNative) {
                throw new IllegalStateException(
                        "native finalDensity DAG rejected (slot=" + nativeSlot + ")");
            }
            return new Chunk(
                    volume, javaBuffer, nativeBuffer, javaValues, nativeValues,
                    bound, noiseChunk, noiseChunk.aquifer(), nativeSlot, boundNative);
        }

        void sampleJava() {
            bound.sampleVolume(javaBuffer, volume);
            sink += Float.floatToIntBits(javaValues[0]);
        }

        void fillDensity(float value) {
            Arrays.fill(javaValues, value);
            Arrays.fill(nativeValues, value);
        }

        void sampleNative() {
            boolean ok;
            if (boundNative) {
                ok = NoiseNative.eval_bound_density_dag_args(
                        bound, System.identityHashCode(bound), nativeValues,
                        volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                        volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                        volume.stepBlockX(), volume.stepBlockY(), volume.stepBlockZ());
            } else {
                ok = NoiseNative.eval_density_dag_raw(
                        nativeSlot, nativeValues,
                        volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                        volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                        volume.stepBlockX(), volume.stepBlockY(), volume.stepBlockZ());
            }
            if (!ok) {
                throw new IllegalStateException("native finalDensity evaluation failed");
            }
            sink += Float.floatToIntBits(nativeValues[0]);
        }

        float maxDensityDiff() {
            float maxDiff = 0.0f;
            for (int i = 0; i < javaValues.length; i++) {
                maxDiff = Math.max(maxDiff, Math.abs(javaValues[i] - nativeValues[i]));
            }
            return maxDiff;
        }

        void classifyJava() {
            int index = 0;
            for (int iz = 0; iz < SIZE_Z; iz++) {
                int z = volume.minBlockZ() + iz;
                for (int ix = 0; ix < SIZE_X; ix++) {
                    int x = volume.minBlockX() + ix;
                    for (int iy = 0; iy < volume.sizeY(); iy++) {
                        int y = volume.minBlockY() + iy;
                        sink = sink * 31 + javaCode(x, y, z, javaValues[index]);
                        index++;
                    }
                }
            }
        }

        int javaCode(int x, int y, int z, double density) {
            BlockState state = aquifer.computeSubstance(x, y, z, density);
            boolean schedule = aquifer.shouldScheduleFluidUpdate();
            int code = codeOf(state);
            if (code >= 0 && schedule && state != null
                    && !state.getFluidState().isEmpty()) {
                code |= 4;
            }
            return code;
        }

        boolean batchNative() {
            int result = NoiseNative.aquifer_compute_substance_batch(
                    aquifer,
                    volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                    volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                    nativeValues);
            return result == 0;
        }

        void replayCodes() {
            for (int i = 0; i < nativeValues.length; i++) {
                sink += (int) nativeValues[i];
            }
        }
    }

    private static int codeOf(BlockState state) {
        if (state == null) {
            return 0;
        }
        if (state == Blocks.AIR.defaultBlockState()) {
            return 1;
        }
        if (state == Blocks.WATER.defaultBlockState()) {
            return 2;
        }
        if (state == Blocks.LAVA.defaultBlockState()) {
            return 3;
        }
        return -1;
    }

    private static final class Options {
        long seed = 20261212L;
        int chunks = 4;
        int rounds = 5;
        int warmup = 3;
        DensityMode density = DensityMode.REAL;
        boolean verify = true;

        static Options parse(String[] args) {
            Options options = new Options();
            for (String arg : args) {
                if (arg.startsWith("--seed=")) {
                    options.seed = Long.parseLong(arg.substring("--seed=".length()));
                } else if (arg.startsWith("--chunks=")) {
                    options.chunks = Integer.parseInt(arg.substring("--chunks=".length()));
                } else if (arg.startsWith("--rounds=")) {
                    options.rounds = Integer.parseInt(arg.substring("--rounds=".length()));
                } else if (arg.startsWith("--warmup=")) {
                    options.warmup = Integer.parseInt(arg.substring("--warmup=".length()));
                } else if (arg.startsWith("--density=")) {
                    options.density = DensityMode.parse(arg.substring("--density=".length()));
                } else if (arg.equals("--no-verify")) {
                    options.verify = false;
                } else {
                    throw new IllegalArgumentException("Unknown option: " + arg);
                }
            }
            if (options.chunks < 1 || options.rounds < 1 || options.warmup < 0) {
                throw new IllegalArgumentException(
                        "chunks/rounds must be >= 1 and warmup >= 0");
            }
            return options;
        }
    }

    private enum DensityMode {
        REAL(Float.NaN),
        SOLID(1.0f),
        AIR(-1.0f);

        final float value;

        DensityMode(float value) {
            this.value = value;
        }

        static DensityMode parse(String value) {
            return switch (value) {
                case "real" -> REAL;
                case "solid" -> SOLID;
                case "air" -> AIR;
                default -> throw new IllegalArgumentException(
                        "Unknown density mode: " + value);
            };
        }
    }
}
