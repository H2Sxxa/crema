import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.core.CremaNative;
import io.github.h2sxxa.crema.engine.NoiseNative;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import net.minecraft.core.HolderGetter;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.Beardifier;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.blending.Blender;
import net.minecraft.world.level.levelgen.densityfunction.DensityBuffer;
import net.minecraft.world.level.levelgen.densityfunction.DensitySampler;
import net.minecraft.world.level.levelgen.densityfunction.DensitySamplerSet;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;
import net.minecraft.world.level.levelgen.structure.BoundingBox;
import net.minecraft.world.level.levelgen.structure.TerrainAdjustment;
import net.minecraft.world.level.levelgen.structure.pools.JigsawJunction;
import net.minecraft.world.level.levelgen.structure.pools.StructureTemplatePool;
import net.minecraft.world.level.levelgen.synth.NormalNoise;

/**
 * Headless replay of the real Overworld {@code finalDensity} call pattern.
 *
 * <p>{@link WorldgenSim} samples one full chunk volume. Real generation also
 * evaluates many narrow {@code 1 x height x 1} columns through the same
 * {@link DensitySampler.Bound}, for heightmaps and surface work. That pattern
 * exposes per-volume guard, bridge, and preparation costs that a single full
 * volume hides. This simulation verifies every column against Java before
 * timing, then reports column-only and full-volume-plus-column latency.
 *
 * <p>Run with:
 * <pre>
 * java --enable-native-access=ALL-UNNAMED \
 *   -cp "target/bench;target/crema-universal.jar;$(cat target/bench/mc_classpath.txt)" \
 *   WorldgenColumnsSim --seed=20261212 --chunks=4 --columns=8 --rounds=5 --beardifier=probe
 * </pre>
 */
public final class WorldgenColumnsSim {
    private static final Field BUFFER_VALUES;
    private static final Method CREATE_FLUID_PICKER;

    static {
        try {
            BUFFER_VALUES = DensityBuffer.class.getDeclaredField("values");
            BUFFER_VALUES.setAccessible(true);
            CREATE_FLUID_PICKER = NoiseGeneratorSettings.class
                    .getClassLoader()
                    .loadClass("net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator")
                    .getDeclaredMethod("createFluidPicker", NoiseGeneratorSettings.class);
            CREATE_FLUID_PICKER.setAccessible(true);
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    private WorldgenColumnsSim() {
    }

    public static void main(String[] args) throws Exception {
        Options options = Options.parse(args);
        bootstrap();

        HolderLookup.Provider lookup = VanillaRegistries.createWorldLookup();
        HolderGetter<NormalNoise> noises = lookup.lookupOrThrow(Registries.NOISE);
        NoiseGeneratorSettings settings = lookup
                .lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD)
                .value();
        RandomState randomState = RandomState.create(noises, options.seed, settings);
        Aquifer.FluidPicker fluidPicker =
                (Aquifer.FluidPicker) CREATE_FLUID_PICKER.invoke(null, settings);

        System.out.printf(
                "seed=%d chunks=%dx%d columns=%dx%d rounds=%d warmup=%d beardifier=%s%n",
                options.seed, options.chunks, options.chunks,
                options.columns, options.columns, options.rounds, options.warmup,
                options.beardifier);

        int mismatches = verify(
                randomState, settings, fluidPicker, options.chunks,
                options.columns, options.beardifier);
        if (mismatches != 0) {
            throw new IllegalStateException("column parity mismatches: " + mismatches);
        }
        System.out.printf(
                "parity: %d chunks x %d columns, %d mismatches%n",
                options.chunks * options.chunks,
                options.columns * options.columns, mismatches);

        if (options.verifyTimed) {
            int timedMismatches = 0;
            int timedChunks = 0;
            for (int round = -options.warmup; round < options.rounds; round++) {
                for (int set = 0; set < 2; set++) {
                    for (Case test : createCases(
                            randomState, settings, fluidPicker, options.chunks,
                            options.columns, options.beardifier, round, set)) {
                        timedMismatches += test.verifyFull();
                        for (int index = 0; index < test.columnVolumes.size(); index++) {
                            timedMismatches += test.verifyColumn(index);
                        }
                    }
                    timedChunks += options.chunks * options.chunks;
                }
            }
            System.out.printf(
                    "timed-coordinate parity: %d chunks, %d mismatches%n",
                    timedChunks, timedMismatches);
            if (timedMismatches != 0) {
                throw new IllegalStateException(
                        "timed-coordinate parity mismatches: " + timedMismatches);
            }
            return;
        }

        for (int i = 0; i < options.warmup; i++) {
            runRound(randomState, settings, fluidPicker, options, -(i + 1));
        }

        double[] javaColumns = new double[options.rounds];
        double[] nativeColumns = new double[options.rounds];
        double[] javaWithFull = new double[options.rounds];
        double[] nativeWithFull = new double[options.rounds];
        for (int round = 0; round < options.rounds; round++) {
            double[] result = runRound(
                    randomState, settings, fluidPicker, options, options.warmup + round);
            javaColumns[round] = result[0];
            nativeColumns[round] = result[1];
            javaWithFull[round] = result[2];
            nativeWithFull[round] = result[3];
        }

        int chunkCount = options.chunks * options.chunks;
        Stats javaColumnStats = Stats.of(javaColumns, chunkCount);
        Stats nativeColumnStats = Stats.of(nativeColumns, chunkCount);
        Stats javaFullStats = Stats.of(javaWithFull, chunkCount);
        Stats nativeFullStats = Stats.of(nativeWithFull, chunkCount);
        System.out.printf(
                "columns Java:   median %.3f ms/chunk  p95 %.3f%n",
                javaColumnStats.medianMs, javaColumnStats.p95Ms);
        System.out.printf(
                "columns Native: median %.3f ms/chunk  p95 %.3f  speedup %.3fx%n",
                nativeColumnStats.medianMs, nativeColumnStats.p95Ms,
                javaColumnStats.medianMs / nativeColumnStats.medianMs);
        System.out.printf(
                "full+columns Java:   median %.3f ms/chunk  p95 %.3f%n",
                javaFullStats.medianMs, javaFullStats.p95Ms);
        System.out.printf(
                "full+columns Native: median %.3f ms/chunk  p95 %.3f  speedup %.3fx%n",
                nativeFullStats.medianMs, nativeFullStats.p95Ms,
                javaFullStats.medianMs / nativeFullStats.medianMs);
    }

    private static int verify(
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            int chunks,
            int columns,
            BeardifierMode beardifierMode) throws Exception {
        int mismatches = 0;
        for (Case test : createCases(
                randomState, settings, fluidPicker, chunks, columns, beardifierMode, 0, 0)) {
            mismatches += test.verifyFull();
            for (int index = 0; index < test.columnVolumes.size(); index++) {
                mismatches += test.verifyColumn(index);
            }
        }
        return mismatches;
    }

    private static double[] runRound(
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            Options options,
            int round) throws Exception {
        List<Case> columnCases = createCases(
                randomState, settings, fluidPicker, options.chunks, options.columns,
                options.beardifier, round, 0);
        List<Case> fullCases = createCases(
                randomState, settings, fluidPicker, options.chunks, options.columns,
                options.beardifier, round, 1);
        double javaColumns = 0.0;
        double nativeColumns = 0.0;
        double javaWithFull = 0.0;
        double nativeWithFull = 0.0;
        for (int i = 0; i < columnCases.size(); i++) {
            Case test = columnCases.get(i);
            if ((i & 1) == 0) {
                javaColumns += test.timeColumns(false);
                nativeColumns += test.timeColumns(true);
            } else {
                nativeColumns += test.timeColumns(true);
                javaColumns += test.timeColumns(false);
            }
        }
        for (int i = 0; i < fullCases.size(); i++) {
            Case test = fullCases.get(i);
            if ((i & 1) == 0) {
                javaWithFull += test.timeFullAndColumns(false);
                nativeWithFull += test.timeFullAndColumns(true);
            } else {
                nativeWithFull += test.timeFullAndColumns(true);
                javaWithFull += test.timeFullAndColumns(false);
            }
        }
        return new double[] {javaColumns, nativeColumns, javaWithFull, nativeWithFull};
    }

    private static List<Case> createCases(
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            int chunks,
            int columns,
            BeardifierMode beardifierMode,
            int round,
            int set) throws Exception {
        List<Case> cases = new ArrayList<>();
        int half = chunks / 2;
        int origin = (round * 2 + set) * (chunks + 1);
        for (int cz = -half + origin; cz < chunks - half + origin; cz++) {
            for (int cx = -half + origin; cx < chunks - half + origin; cx++) {
                cases.add(Case.create(
                        randomState, settings, fluidPicker, cx, cz, columns, beardifierMode));
            }
        }
        return cases;
    }

    private static void bootstrap() throws Exception {
        ClassLoader loader = WorldgenColumnsSim.class.getClassLoader();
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
    }

    private enum BeardifierMode {
        EMPTY,
        PROBE
    }

    private static final class Case {
        final int chunkX;
        final int chunkZ;
        final DensityVolume volume;
        final DensitySampler.Bound bound;
        final DensityBuffer javaFullBuffer;
        final DensityBuffer nativeFullBuffer;
        final float[] javaFullValues;
        final float[] nativeFullValues;
        final DensityBuffer javaColumnBuffer;
        final DensityBuffer nativeColumnBuffer;
        final float[] javaColumnValues;
        final float[] nativeColumnValues;
        final List<DensityVolume> columnVolumes;
        long sink;

        private Case(
                int chunkX,
                int chunkZ,
                DensityVolume volume,
                DensitySampler.Bound bound,
                DensityBuffer javaFullBuffer,
                DensityBuffer nativeFullBuffer,
                float[] javaFullValues,
                float[] nativeFullValues,
                DensityBuffer javaColumnBuffer,
                DensityBuffer nativeColumnBuffer,
                float[] javaColumnValues,
                float[] nativeColumnValues,
                List<DensityVolume> columnVolumes) {
            this.chunkX = chunkX;
            this.chunkZ = chunkZ;
            this.volume = volume;
            this.bound = bound;
            this.javaFullBuffer = javaFullBuffer;
            this.nativeFullBuffer = nativeFullBuffer;
            this.javaFullValues = javaFullValues;
            this.nativeFullValues = nativeFullValues;
            this.javaColumnBuffer = javaColumnBuffer;
            this.nativeColumnBuffer = nativeColumnBuffer;
            this.javaColumnValues = javaColumnValues;
            this.nativeColumnValues = nativeColumnValues;
            this.columnVolumes = columnVolumes;
        }

        static Case create(
                RandomState randomState,
                NoiseGeneratorSettings settings,
                Aquifer.FluidPicker fluidPicker,
                int chunkX,
                int chunkZ,
                int columns,
                BeardifierMode beardifierMode) throws Exception {
            NoiseSettings noiseSettings = settings.noiseSettings();
            int minX = new ChunkPos(chunkX, chunkZ).getMinBlockX();
            int minZ = new ChunkPos(chunkX, chunkZ).getMinBlockZ();
            DensityVolume volume = new DensityVolume(
                    16, noiseSettings.height(), 16,
                    minX, noiseSettings.minY(), minZ);
            NoiseChunk noiseChunk = new NoiseChunk(
                    randomState,
                    beardifierMode == BeardifierMode.EMPTY
                            ? Beardifier.EMPTY
                            : probeBeardifier(volume),
                    settings, fluidPicker, Blender.empty(), volume);
            DensitySamplerSet samplers = noiseChunk.cachingSamplers();
            DensitySampler.Bound bound = samplers.get(settings.noiseRouter().finalDensity());

            DensityBuffer javaFullBuffer = DensityBuffer.createUnpooled(volume.size());
            DensityBuffer nativeFullBuffer = DensityBuffer.createUnpooled(volume.size());
            int columnSize = noiseSettings.height();
            DensityBuffer javaColumnBuffer = DensityBuffer.createUnpooled(columnSize);
            DensityBuffer nativeColumnBuffer = DensityBuffer.createUnpooled(columnSize);

            List<DensityVolume> columnVolumes = new ArrayList<>(columns * columns);
            int step = Math.max(1, 16 / columns);
            for (int z = 0; z < columns; z++) {
                for (int x = 0; x < columns; x++) {
                    columnVolumes.add(new DensityVolume(
                            1, columnSize, 1,
                            minX + x * step, noiseSettings.minY(), minZ + z * step));
                }
            }
            return new Case(
                    chunkX, chunkZ, volume, bound,
                    javaFullBuffer, nativeFullBuffer,
                    (float[]) BUFFER_VALUES.get(javaFullBuffer),
                    (float[]) BUFFER_VALUES.get(nativeFullBuffer),
                    javaColumnBuffer, nativeColumnBuffer,
                    (float[]) BUFFER_VALUES.get(javaColumnBuffer),
                    (float[]) BUFFER_VALUES.get(nativeColumnBuffer),
                    columnVolumes);
        }

        int verifyFull() {
            sampleFull(false);
            sampleFull();
            return verify(volume, javaFullValues, nativeFullValues);
        }

        int verifyColumn(int index) {
            DensityVolume column = columnVolumes.get(index);
            sampleColumn(column, false);
            sampleColumn(column, true);
            return verify(column, javaColumnValues, nativeColumnValues);
        }

        private int verify(DensityVolume shape, float[] javaValues, float[] nativeValues) {
            int failures = 0;
            for (int i = 0; i < javaValues.length; i++) {
                if (Math.abs(javaValues[i] - nativeValues[i]) > 1e-4f) {
                    failures++;
                }
            }
            if (failures != 0) {
                System.out.printf(
                        "chunk %d,%d shape %dx%dx%d: %d mismatches%n",
                        chunkX, chunkZ, shape.sizeX(), shape.sizeY(), shape.sizeZ(), failures);
            }
            return failures;
        }

        void sampleFull() {
            sampleFull(true);
        }

        void sampleFull(boolean nativeMode) {
            if (nativeMode) {
                boolean ok = NoiseNative.eval_bound_density_dag_args(
                        bound, System.identityHashCode(bound), nativeFullValues,
                        volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                        volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                        volume.stepBlockX(), volume.stepBlockY(), volume.stepBlockZ());
                if (!ok) {
                    throw new IllegalStateException("full native volume failed");
                }
                sink += Float.floatToIntBits(nativeFullValues[0]);
            } else {
                bound.sampleVolume(javaFullBuffer, volume);
                sink += Float.floatToIntBits(javaFullValues[0]);
            }
        }

        double timeColumns(boolean nativeMode) {
            long start = System.nanoTime();
            for (DensityVolume column : columnVolumes) {
                sampleColumn(column, nativeMode);
            }
            return (System.nanoTime() - start) / 1_000_000.0;
        }

        double timeFullAndColumns(boolean nativeMode) {
            long start = System.nanoTime();
            sampleFull(nativeMode);
            for (DensityVolume column : columnVolumes) {
                sampleColumn(column, nativeMode);
            }
            return (System.nanoTime() - start) / 1_000_000.0;
        }

        private void sampleColumn(DensityVolume column, boolean nativeMode) {
            if (nativeMode) {
                boolean ok = NoiseNative.eval_bound_density_dag_args(
                        bound, System.identityHashCode(bound), nativeColumnValues,
                        column.sizeX(), column.sizeY(), column.sizeZ(),
                        column.minBlockX(), column.minBlockY(), column.minBlockZ(),
                        column.stepBlockX(), column.stepBlockY(), column.stepBlockZ());
                if (!ok) {
                    throw new IllegalStateException("column native volume failed");
                }
                sink += Float.floatToIntBits(nativeColumnValues[0]);
            } else {
                bound.sampleVolume(javaColumnBuffer, column);
                sink += Float.floatToIntBits(javaColumnValues[0]);
            }
        }
    }

    private static Beardifier probeBeardifier(DensityVolume volume) {
        int minX = volume.minBlockX();
        int minY = volume.minBlockY();
        int minZ = volume.minBlockZ();
        int maxX = volume.maxBlockX();
        int maxY = volume.maxBlockY();
        int maxZ = volume.maxBlockZ();
        List<Beardifier.Rigid> pieces = List.of(
                new Beardifier.Rigid(
                        new BoundingBox(minX - 2, minY, minZ - 2, maxX + 2, maxY + 20, maxZ + 2),
                        TerrainAdjustment.BURY, 1),
                new Beardifier.Rigid(
                        new BoundingBox(minX + 1, minY + 8, minZ + 1, maxX - 1, maxY - 8, maxZ - 1),
                        TerrainAdjustment.BEARD_THIN, 0),
                new Beardifier.Rigid(
                        new BoundingBox(minX + 3, minY + 16, minZ + 3, maxX - 3, maxY - 16, maxZ - 3),
                        TerrainAdjustment.BEARD_BOX, -1));
        List<JigsawJunction> junctions = List.of(
                new JigsawJunction(
                        minX + 4, minY + 20, minZ + 4, 0,
                        StructureTemplatePool.Projection.RIGID),
                new JigsawJunction(
                        maxX - 4, minY + 40, maxZ - 4, 0,
                        StructureTemplatePool.Projection.TERRAIN_MATCHING));
        BoundingBox affected = new BoundingBox(
                minX - 30, minY, minZ - 30, maxX + 30, maxY + 30, maxZ + 30);
        return new Beardifier(pieces, junctions, affected);
    }

    private static final class Stats {
        final double medianMs;
        final double p95Ms;

        private Stats(double medianMs, double p95Ms) {
            this.medianMs = medianMs;
            this.p95Ms = p95Ms;
        }

        static Stats of(double[] perChunk, int chunkCount) {
            double[] values = new double[perChunk.length];
            for (int i = 0; i < perChunk.length; i++) {
                values[i] = perChunk[i] / chunkCount;
            }
            Arrays.sort(values);
            int n = values.length;
            double median = (n & 1) == 0
                    ? (values[n / 2 - 1] + values[n / 2]) * 0.5
                    : values[n / 2];
            int p95Index = Math.min(n - 1, (int) Math.ceil(n * 0.95) - 1);
            return new Stats(median, values[p95Index]);
        }
    }

    private static final class Options {
        long seed = 20261212L;
        int chunks = 4;
        int columns = 8;
        int rounds = 5;
        int warmup = 2;
        BeardifierMode beardifier = BeardifierMode.PROBE;
        boolean verifyTimed;

        static Options parse(String[] args) {
            Options options = new Options();
            for (String arg : args) {
                if (arg.startsWith("--seed=")) {
                    options.seed = Long.parseLong(arg.substring("--seed=".length()));
                } else if (arg.startsWith("--chunks=")) {
                    options.chunks = Integer.parseInt(arg.substring("--chunks=".length()));
                } else if (arg.startsWith("--columns=")) {
                    options.columns = Integer.parseInt(arg.substring("--columns=".length()));
                } else if (arg.startsWith("--rounds=")) {
                    options.rounds = Integer.parseInt(arg.substring("--rounds=".length()));
                } else if (arg.startsWith("--warmup=")) {
                    options.warmup = Integer.parseInt(arg.substring("--warmup=".length()));
                } else if (arg.startsWith("--beardifier=")) {
                    options.beardifier = BeardifierMode.valueOf(
                            arg.substring("--beardifier=".length())
                                    .toUpperCase(java.util.Locale.ROOT));
                } else if (arg.equals("--verify-rounds")) {
                    options.verifyTimed = true;
                } else {
                    throw new IllegalArgumentException("unknown argument: " + arg);
                }
            }
            return options;
        }
    }
}
