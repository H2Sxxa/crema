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
import net.minecraft.world.level.levelgen.synth.NormalNoise;
import net.minecraft.world.level.levelgen.structure.BoundingBox;
import net.minecraft.world.level.levelgen.structure.TerrainAdjustment;
import net.minecraft.world.level.levelgen.structure.pools.JigsawJunction;
import net.minecraft.world.level.levelgen.structure.pools.StructureTemplatePool;

/**
 * Headless replay of the per-XZ heightmap density query.
 *
 * <p>Vanilla {@code NoiseBasedChunkGenerator#iterateNoiseColumn} constructs a
 * fresh {@link NoiseChunk} for a {@code 1 x height x 1} volume and samples one
 * column. That is a different fixed-cost profile from sampling many columns
 * through one already-registered {@link DensitySampler.Bound}. This harness
 * verifies every column against Java before timing and reports per-chunk cost
 * for both a fresh chunk per column and a shared chunk.
 *
 * <p>Run with:
 * <pre>
 * java --enable-native-access=ALL-UNNAMED \
 *   -cp "target/bench;target/crema-universal.jar;$(cat target/bench/mc_classpath.txt)" \
 *   WorldgenHeightmapSim --seed=20261212 --chunks=4 --rounds=5 --warmup=2 --verify-timed
 * </pre>
 *
 * <p>The default {@code --beardifier=null} matches vanilla's
 * {@code iterateNoiseColumn}, which passes a null Beardifier to {@link NoiseChunk}.
 * {@code --beardifier=empty} and {@code --beardifier=probe} exercise the
 * singleton-empty and non-empty context-guard paths instead.
 */
public final class WorldgenHeightmapSim {
    private static final Field BUFFER_VALUES;
    private static final Method CREATE_FLUID_PICKER;
    private static final List<SlotEntry> NATIVE_SLOTS = new ArrayList<>();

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

    private WorldgenHeightmapSim() {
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
                "seed=%d chunks=%dx%d columns=%dx%d rounds=%d warmup=%d fresh=%s beardifier=%s height=%d e2e=%s%n",
                options.seed, options.chunks, options.chunks,
                options.columns, options.columns, options.rounds, options.warmup,
                options.freshChunks, options.beardifier, options.height,
                options.endToEnd);

        int mismatches = verify(
                randomState, settings, fluidPicker, options, 0);
        if (mismatches != 0) {
            throw new IllegalStateException("heightmap parity mismatches: " + mismatches);
        }
        System.out.printf(
                "parity: %d chunks x %d columns, %d mismatches%n",
                options.chunks * options.chunks,
                options.columns * options.columns, mismatches);

        if (options.verifyTimed) {
            int timedMismatches = 0;
            int timedChunks = 0;
            for (int round = -options.warmup; round < options.rounds; round++) {
                timedMismatches += verify(
                        randomState, settings, fluidPicker, options, round);
                timedChunks += options.chunks * options.chunks;
            }
            if (timedMismatches != 0) {
                throw new IllegalStateException(
                        "timed heightmap parity mismatches: " + timedMismatches);
            }
            System.out.printf(
                    "timed parity: %d chunks x %d columns, %d mismatches%n",
                    timedChunks, options.columns * options.columns, timedMismatches);
            return;
        }

        for (int i = 0; i < options.warmup; i++) {
            runRound(randomState, settings, fluidPicker, options, -(i + 1));
        }

        double[] javaPerChunk = new double[options.rounds];
        double[] nativePerChunk = new double[options.rounds];
        double[][] javaParts = new double[4][options.rounds];
        double[][] nativeParts = new double[4][options.rounds];
        for (int round = 0; round < options.rounds; round++) {
            double[] result = runRound(
                    randomState, settings, fluidPicker, options, options.warmup + round);
            javaPerChunk[round] = result[0];
            nativePerChunk[round] = result[1];
            if (options.endToEnd) {
                for (int part = 0; part < 4; part++) {
                    javaParts[part][round] = result[2 + part];
                    nativeParts[part][round] = result[6 + part];
                }
            }
        }

        int chunkCount = options.chunks * options.chunks;
        Stats javaStats = Stats.of(javaPerChunk, chunkCount);
        Stats nativeStats = Stats.of(nativePerChunk, chunkCount);
        System.out.printf(
                "heightmap Java:   median %.3f ms/chunk  p95 %.3f%n",
                javaStats.medianMs, javaStats.p95Ms);
        System.out.printf(
                "heightmap Native: median %.3f ms/chunk  p95 %.3f  speedup %.3fx%n",
                nativeStats.medianMs, nativeStats.p95Ms,
                javaStats.medianMs / nativeStats.medianMs);
        if (options.endToEnd) {
            String[] names = {"construct", "bound", "sample", "close"};
            for (int part = 0; part < 4; part++) {
                Stats javaPart = Stats.of(javaParts[part], chunkCount);
                Stats nativePart = Stats.of(nativeParts[part], chunkCount);
                System.out.printf(
                        "  %-15s Java %.3f ms/chunk  Native %.3f ms/chunk%n",
                        names[part], javaPart.medianMs, nativePart.medianMs);
            }
        }
    }

    private static int verify(
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            Options options,
            int round) throws Exception {
        int mismatches = 0;
        List<Chunk> chunks = createChunks(
                randomState, settings, fluidPicker, options, round);
        try {
            for (Chunk chunk : chunks) {
                for (Column column : chunk.columns) {
                    mismatches += compare(
                            column, column.sampleJava(), column.sampleNative());
                }
            }
        } finally {
            for (Chunk chunk : chunks) {
                chunk.close();
            }
        }
        return mismatches;
    }

    private static int compare(Column column, float[] javaValues, float[] nativeValues) {
        int failures = 0;
        for (int i = 0; i < javaValues.length; i++) {
            if (Math.abs(javaValues[i] - nativeValues[i]) > 1e-4f) {
                failures++;
            }
        }
        if (failures != 0) {
            System.out.printf(
                    "column %d,%d: %d mismatches%n",
                    column.x, column.z, failures);
        }
        return failures;
    }

    private static double[] runRound(
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            Options options,
            int round) throws Exception {
        List<Chunk> chunks = createChunks(
                randomState, settings, fluidPicker, options, round);
        double javaTotal = 0.0;
        double nativeTotal = 0.0;
        double[] javaParts = new double[4];
        double[] nativeParts = new double[4];
        for (Chunk chunk : chunks) {
            for (int i = 0; i < chunk.columns.size(); i++) {
                Column column = chunk.columns.get(i);
                if ((i & 1) == 0) {
                    javaTotal += addTiming(javaParts, column.timeJava());
                    nativeTotal += addTiming(nativeParts, column.timeNative());
                } else {
                    nativeTotal += addTiming(nativeParts, column.timeNative());
                    javaTotal += addTiming(javaParts, column.timeJava());
                }
            }
        }
        for (Chunk chunk : chunks) {
            chunk.close();
        }
        return new double[] {
                javaTotal, nativeTotal,
                javaParts[0], javaParts[1], javaParts[2], javaParts[3],
                nativeParts[0], nativeParts[1], nativeParts[2], nativeParts[3]};
    }

    private static double addTiming(double[] parts, double[] timing) {
        parts[0] += timing[0];
        parts[1] += timing[1];
        parts[2] += timing[2];
        parts[3] += timing[3];
        return timing[0] + timing[1] + timing[2] + timing[3];
    }

    private static List<Chunk> createChunks(
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            Options options,
            int round) throws Exception {
        List<Chunk> chunks = new ArrayList<>();
        int half = options.chunks / 2;
        int origin = round * (options.chunks + 1);
        for (int cz = -half + origin; cz < options.chunks - half + origin; cz++) {
            for (int cx = -half + origin; cx < options.chunks - half + origin; cx++) {
                chunks.add(Chunk.create(
                        randomState, settings, fluidPicker, cx, cz, options));
            }
        }
        return chunks;
    }

    private static void bootstrap() throws Exception {
        ClassLoader loader = WorldgenHeightmapSim.class.getClassLoader();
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

    private static final class Chunk {
        final int chunkX;
        final int chunkZ;
        final List<Column> columns;
        final NoiseChunk sharedChunk;

        private Chunk(int chunkX, int chunkZ, List<Column> columns, NoiseChunk sharedChunk) {
            this.chunkX = chunkX;
            this.chunkZ = chunkZ;
            this.columns = columns;
            this.sharedChunk = sharedChunk;
        }

        void close() {
            for (Column column : columns) {
                column.close();
            }
            if (sharedChunk != null) {
                sharedChunk.close();
            }
        }

        static Chunk create(
                RandomState randomState,
                NoiseGeneratorSettings settings,
                Aquifer.FluidPicker fluidPicker,
                int chunkX,
                int chunkZ,
                Options options) throws Exception {
            NoiseSettings noiseSettings = settings.noiseSettings();
            int minX = new ChunkPos(chunkX, chunkZ).getMinBlockX();
            int minZ = new ChunkPos(chunkX, chunkZ).getMinBlockZ();
            int height = options.height > 0 ? options.height : noiseSettings.height();
            int step = Math.max(1, 16 / options.columns);
            Beardifier beardifier = options.beardifier.create(
                    new DensityVolume(
                            16, height, 16, minX, noiseSettings.minY(), minZ));
            DensitySampler.Bound sharedBound = null;
            NoiseChunk sharedChunk = null;
            if (!options.endToEnd && !options.freshChunks) {
                DensityVolume sharedVolume = new DensityVolume(
                        16, height, 16, minX, noiseSettings.minY(), minZ);
                sharedChunk = new NoiseChunk(
                        randomState, beardifier, settings, fluidPicker,
                        Blender.empty(), sharedVolume);
                sharedBound = sharedChunk.cachingSamplers()
                        .get(settings.noiseRouter().finalDensity());
            }
            EndToEndContext endToEnd = options.endToEnd
                    ? new EndToEndContext(randomState, settings, fluidPicker, beardifier)
                    : null;
            List<Column> columns = new ArrayList<>(options.columns * options.columns);
            for (int z = 0; z < options.columns; z++) {
                for (int x = 0; x < options.columns; x++) {
                    int blockX = minX + x * step;
                    int blockZ = minZ + z * step;
                    DensityVolume volume = new DensityVolume(
                            1, height, 1, blockX, noiseSettings.minY(), blockZ);
                    DensitySampler.Bound bound = sharedBound;
                    NoiseChunk keepAlive = null;
                    if (!options.endToEnd && bound == null) {
                        keepAlive = new NoiseChunk(
                                randomState, beardifier, settings, fluidPicker,
                                Blender.empty(), volume);
                        DensitySamplerSet samplers = keepAlive.cachingSamplers();
                        bound = samplers.get(settings.noiseRouter().finalDensity());
                    }
                    columns.add(Column.create(
                            blockX, blockZ, volume, bound, endToEnd, keepAlive));
                }
            }
            return new Chunk(chunkX, chunkZ, columns, sharedChunk);
        }
    }

    private static final class EndToEndContext {
        final RandomState randomState;
        final NoiseGeneratorSettings settings;
        final Aquifer.FluidPicker fluidPicker;
        final Beardifier beardifier;

        private EndToEndContext(
                RandomState randomState,
                NoiseGeneratorSettings settings,
                Aquifer.FluidPicker fluidPicker,
                Beardifier beardifier) {
            this.randomState = randomState;
            this.settings = settings;
            this.fluidPicker = fluidPicker;
            this.beardifier = beardifier;
        }

        NoiseChunk open(DensityVolume volume) {
            return new NoiseChunk(
                    randomState, beardifier, settings, fluidPicker,
                    Blender.empty(), volume);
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

    private enum BeardifierMode {
        NULL,
        EMPTY,
        PROBE;

        Beardifier create(DensityVolume volume) {
            return switch (this) {
                case NULL -> null;
                case EMPTY -> Beardifier.EMPTY;
                case PROBE -> probeBeardifier(volume);
            };
        }
    }

    private static final class SlotEntry {
        final DensitySampler sampler;
        final int slot;
        final boolean boundNative;

        private SlotEntry(DensitySampler sampler, int slot) {
            this.sampler = sampler;
            this.slot = slot;
            this.boundNative = slot == -3;
        }
    }

    private static SlotEntry slotFor(DensitySampler sampler, DensityVolume volume) {
        synchronized (NATIVE_SLOTS) {
            for (SlotEntry entry : NATIVE_SLOTS) {
                if (entry.sampler == sampler) {
                    return entry;
                }
            }
            int slot = NoiseNative.register_density_dag_object(
                    sampler, volume.sizeX(), volume.sizeY(), volume.sizeZ());
            SlotEntry entry = new SlotEntry(sampler, slot);
            NATIVE_SLOTS.add(entry);
            return entry;
        }
    }

    private static SlotEntry slotForChecked(DensitySampler sampler, DensityVolume volume) {
        SlotEntry entry = slotFor(sampler, volume);
        if (entry.slot < 0 && !entry.boundNative) {
            throw new IllegalStateException(
                    "native DAG unavailable for heightmap sampler: " + entry.slot);
        }
        return entry;
    }

    private static final class Column {
        final int x;
        final int z;
        final DensityVolume volume;
        final DensitySampler.Bound bound;
        final EndToEndContext endToEnd;
        final NoiseChunk keepAlive;
        final DensityBuffer javaBuffer;
        final DensityBuffer nativeBuffer;
        final float[] javaValues;
        final float[] nativeValues;
        SlotEntry slot;
        long sink;

        private Column(
                int x,
                int z,
                DensityVolume volume,
                DensitySampler.Bound bound,
                EndToEndContext endToEnd,
                NoiseChunk keepAlive,
                SlotEntry slot,
                DensityBuffer javaBuffer,
                DensityBuffer nativeBuffer,
                float[] javaValues,
                float[] nativeValues) {
            this.x = x;
            this.z = z;
            this.volume = volume;
            this.bound = bound;
            this.endToEnd = endToEnd;
            this.keepAlive = keepAlive;
            this.slot = slot;
            this.javaBuffer = javaBuffer;
            this.nativeBuffer = nativeBuffer;
            this.javaValues = javaValues;
            this.nativeValues = nativeValues;
        }

        static Column create(
                int x,
                int z,
                DensityVolume volume,
                DensitySampler.Bound bound,
                EndToEndContext endToEnd,
                NoiseChunk keepAlive) throws Exception {
            DensityBuffer javaBuffer = DensityBuffer.createUnpooled(volume.size());
            DensityBuffer nativeBuffer = DensityBuffer.createUnpooled(volume.size());
            float[] javaValues = (float[]) BUFFER_VALUES.get(javaBuffer);
            float[] nativeValues = (float[]) BUFFER_VALUES.get(nativeBuffer);
            SlotEntry slot = bound == null ? null : slotForChecked(bound.sampler(), volume);
            return new Column(
                    x, z, volume, bound, endToEnd, keepAlive, slot,
                    javaBuffer, nativeBuffer, javaValues, nativeValues);
        }

        void close() {
            if (keepAlive != null) {
                keepAlive.close();
            }
        }

        float[] sampleJava() {
            if (endToEnd == null) {
                bound.sampleVolume(javaBuffer, volume);
            } else {
                NoiseChunk chunk = endToEnd.open(volume);
                try {
                    boundOf(chunk).sampleVolume(javaBuffer, volume);
                } finally {
                    chunk.close();
                }
            }
            sink += Float.floatToIntBits(javaValues[0]);
            return javaValues;
        }

        float[] sampleNative() {
            NoiseChunk chunk = null;
            try {
                DensitySampler.Bound active = bound;
                if (endToEnd != null) {
                    chunk = endToEnd.open(volume);
                    active = boundOf(chunk);
                }
                evalNative(active);
            } finally {
                if (chunk != null) {
                    chunk.close();
                }
            }
            sink += Float.floatToIntBits(nativeValues[0]);
            return nativeValues;
        }

        double[] timeJava() {
            if (endToEnd != null) {
                long start = System.nanoTime();
                NoiseChunk chunk = endToEnd.open(volume);
                long constructed = System.nanoTime();
                DensitySampler.Bound active = boundOf(chunk);
                long bounded = System.nanoTime();
                active.sampleVolume(javaBuffer, volume);
                long sampled = System.nanoTime();
                chunk.close();
                long closed = System.nanoTime();
                sink += Float.floatToIntBits(javaValues[0]);
                return new double[] {
                        millis(start, constructed),
                        millis(constructed, bounded),
                        millis(bounded, sampled),
                        millis(sampled, closed)};
            }
            long start = System.nanoTime();
            bound.sampleVolume(javaBuffer, volume);
            long elapsed = System.nanoTime() - start;
            sink += Float.floatToIntBits(javaValues[0]);
            return new double[] {0.0, 0.0, elapsed / 1_000_000.0, 0.0};
        }

        double[] timeNative() {
            if (endToEnd != null) {
                long start = System.nanoTime();
                NoiseChunk chunk = endToEnd.open(volume);
                long constructed = System.nanoTime();
                DensitySampler.Bound active = boundOf(chunk);
                long bounded = System.nanoTime();
                evalNative(active);
                long sampled = System.nanoTime();
                chunk.close();
                long closed = System.nanoTime();
                sink += Float.floatToIntBits(nativeValues[0]);
                return new double[] {
                        millis(start, constructed),
                        millis(constructed, bounded),
                        millis(bounded, sampled),
                        millis(sampled, closed)};
            }
            long start = System.nanoTime();
            evalNative(bound);
            long elapsed = System.nanoTime() - start;
            sink += Float.floatToIntBits(nativeValues[0]);
            return new double[] {0.0, 0.0, elapsed / 1_000_000.0, 0.0};
        }

        private DensitySampler.Bound boundOf(NoiseChunk chunk) {
            return chunk.cachingSamplers()
                    .get(endToEnd.settings.noiseRouter().finalDensity());
        }

        private void evalNative(DensitySampler.Bound active) {
            if (slot == null) {
                slot = slotForChecked(active.sampler(), volume);
            }
            boolean ok;
            if (slot.boundNative) {
                ok = NoiseNative.eval_bound_density_dag_args(
                        active, System.identityHashCode(active), nativeValues,
                        volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                        volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                        volume.stepBlockX(), volume.stepBlockY(), volume.stepBlockZ());
            } else {
                ok = NoiseNative.eval_density_dag_raw(
                        slot.slot, nativeValues,
                        volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                        volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                        volume.stepBlockX(), volume.stepBlockY(), volume.stepBlockZ());
            }
            if (!ok) {
                throw new IllegalStateException("heightmap native eval failed");
            }
        }

        private static double millis(long from, long to) {
            return (to - from) / 1_000_000.0;
        }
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
        int columns = 16;
        int rounds = 5;
        int warmup = 2;
        int height = 0;
        boolean freshChunks = true;
        boolean endToEnd;
        boolean verifyTimed;
        BeardifierMode beardifier = BeardifierMode.NULL;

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
                } else if (arg.startsWith("--height=")) {
                    options.height = Integer.parseInt(arg.substring("--height=".length()));
                } else if (arg.startsWith("--beardifier=")) {
                    options.beardifier = BeardifierMode.valueOf(
                            arg.substring("--beardifier=".length()).toUpperCase(java.util.Locale.ROOT));
                } else if (arg.equals("--shared-chunks")) {
                    options.freshChunks = false;
                } else if (arg.equals("--end-to-end")) {
                    options.endToEnd = true;
                } else if (arg.equals("--verify-timed")) {
                    options.verifyTimed = true;
                } else {
                    throw new IllegalArgumentException("unknown argument: " + arg);
                }
            }
            return options;
        }
    }
}
