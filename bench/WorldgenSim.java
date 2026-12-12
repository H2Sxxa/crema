import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.core.CremaNative;
import io.github.h2sxxa.crema.engine.NoiseNative;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;

import net.minecraft.core.Holder;
import net.minecraft.core.HolderGetter;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.levelgen.Beardifier;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.blending.Blender;
import net.minecraft.world.level.levelgen.densityfunction.DensityFunction;
import net.minecraft.world.level.levelgen.densityfunction.DensityBuffer;
import net.minecraft.world.level.levelgen.densityfunction.DensitySampler;
import net.minecraft.world.level.levelgen.densityfunction.DensitySamplerSet;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;
import net.minecraft.world.level.levelgen.synth.NormalNoise;

/**
 * Deterministic headless replay of the real Overworld {@code finalDensity} DAG.
 *
 * <p>Unlike a synthetic DAG benchmark, this drives Minecraft's own
 * {@link VanillaRegistries}, {@link RandomState}, {@link NoiseChunk}, and
 * {@link DensitySampler} classes, so the measured graph is exactly the graph
 * the server evaluates. It compares the vanilla Java sampler with Crema's
 * native DAG on identical volumes and verifies the outputs before timing.
 *
 * <p>Run with:
 * <pre>
 * java --enable-native-access=ALL-UNNAMED \
 *   -cp "target/bench;target/crema-universal.jar;$(cat target/bench/mc_classpath.txt)" \
 *   WorldgenSim --seed=20261212 --chunks=8 --rounds=3
 * </pre>
 */
public final class WorldgenSim {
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

    private WorldgenSim() {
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
                "seed=%d chunks=%dx%d rounds=%d warmup=%d mode=%s%n",
                options.seed, options.chunks, options.chunks, options.rounds,
                options.warmup, options.mode);
        if (Boolean.getBoolean("crema.dump")) {
            System.out.println("finalDensity=" + settings.noiseRouter().finalDensity());
        }
        if (options.diagnose) {
            diagnose(
                    lookup.lookupOrThrow(Registries.DENSITY_FUNCTION),
                    randomState, settings, fluidPicker, options.dumpName);
            return;
        }

        int mismatches = 0;
        boolean nativeAvailable = options.mode != Mode.JAVA;
        List<Chunk> chunks = createChunks(
                randomState, settings, fluidPicker, options.chunks, nativeAvailable);
        for (Chunk chunk : chunks) {
            if (nativeAvailable) {
                nativeAvailable &= chunk.nativeSlot >= 0 || chunk.nativeSlot == -3;
            }
        }
        if (!nativeAvailable) {
            System.out.println("native DAG unavailable for the real overworld sampler; Java only");
        }

        for (Chunk chunk : chunks) {
            chunk.sampleJava();
            if (nativeAvailable) {
                chunk.sampleNative();
                mismatches += chunk.verify();
            }
        }
        if (nativeAvailable && mismatches != 0) {
            throw new IllegalStateException("real DAG parity mismatches: " + mismatches);
        }
        System.out.println("parity: " + chunks.size() + " chunks, " + mismatches + " mismatches");

        for (int i = 0; i < options.warmup; i++) {
            List<Chunk> fresh = createChunks(
                    randomState, settings, fluidPicker, options.chunks, nativeAvailable);
            for (Chunk chunk : fresh) {
                chunk.sampleJava();
                if (nativeAvailable) {
                    chunk.sampleNative();
                }
            }
        }

        double[] javaPerChunk = new double[chunks.size()];
        double[] nativePerChunk = new double[chunks.size()];
        for (int round = 0; round < options.rounds; round++) {
            List<Chunk> fresh = createChunks(
                    randomState, settings, fluidPicker, options.chunks, nativeAvailable);
            for (int i = 0; i < fresh.size(); i++) {
                Chunk chunk = fresh.get(i);
                javaPerChunk[i] += chunk.timeJava();
                if (nativeAvailable) {
                    nativePerChunk[i] += chunk.timeNative();
                }
            }
        }

        Stats javaStats = Stats.of(javaPerChunk, options.rounds);
        System.out.printf(
                "finalDensity Java:  median %.3f ms/chunk  p95 %.3f  min %.3f  max %.3f%n",
                javaStats.medianMs, javaStats.p95Ms, javaStats.minMs, javaStats.maxMs);
        if (nativeAvailable) {
            Stats nativeStats = Stats.of(nativePerChunk, options.rounds);
            System.out.printf(
                    "finalDensity Native: median %.3f ms/chunk  p95 %.3f  min %.3f  max %.3f%n",
                    nativeStats.medianMs, nativeStats.p95Ms, nativeStats.minMs, nativeStats.maxMs);
            System.out.printf("speedup: %.3fx%n", javaStats.medianMs / nativeStats.medianMs);
        }
        System.out.println("hash=" + chunks.get(0).hash());
    }

    private static List<Chunk> createChunks(
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            int count,
            boolean withNative) throws Exception {
        List<Chunk> chunks = new ArrayList<>();
        int half = count / 2;
        for (int cz = -half; cz < count - half; cz++) {
            for (int cx = -half; cx < count - half; cx++) {
                Chunk chunk = Chunk.create(randomState, settings, fluidPicker, cx, cz);
                if (withNative) {
                    chunk.registerNative();
                }
                chunks.add(chunk);
            }
        }
        return chunks;
    }

    private static void diagnose(
            HolderLookup.RegistryLookup<DensityFunction> densityLookup,
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            String dumpName) throws Exception {
        Chunk chunk = Chunk.create(randomState, settings, fluidPicker, 0, 0);
        DensityVolume volume = chunk.volume;
        int size = volume.size();
        int failures = 0;
        List<Holder.Reference<DensityFunction>> holders = densityLookup.listElements()
                .sorted(Comparator.comparing(holder -> holder.key().identifier().toString()))
                .toList();
        System.out.printf("diagnose: %d registry density functions%n", holders.size());
        for (Holder.Reference<DensityFunction> holder : holders) {
            String name = holder.key().identifier().toString();
            if (dumpName != null && name.contains(dumpName)) {
                System.out.println(name + " = " + holder.value());
            }
            DensitySampler.Bound bound;
            try {
                bound = chunk.samplers.get(holder.value());
            } catch (Throwable t) {
                System.out.printf("%-48s sampler unavailable: %s%n", name, t);
                continue;
            }
            int slot = NoiseNative.register_density_dag_object(
                    bound.sampler(), volume.sizeX(), volume.sizeY(), volume.sizeZ());
            if (slot < 0 && slot != -3) {
                System.out.printf("%-48s native rejected (slot=%d)%n", name, slot);
                continue;
            }
            DensityBuffer javaBuffer = DensityBuffer.createUnpooled(size);
            DensityBuffer nativeBuffer = DensityBuffer.createUnpooled(size);
            float[] javaValues = (float[]) BUFFER_VALUES.get(javaBuffer);
            float[] nativeValues = (float[]) BUFFER_VALUES.get(nativeBuffer);
            bound.sampleVolume(javaBuffer, volume);
            boolean ok = slot == -3
                    ? NoiseNative.eval_bound_density_dag_object(bound, nativeBuffer, volume)
                    : NoiseNative.eval_density_dag_raw(
                            slot, nativeValues,
                            volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                            volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                            volume.stepBlockX(), volume.stepBlockY(), volume.stepBlockZ());
            if (!ok) {
                System.out.printf("%-48s native eval failed%n", name);
                continue;
            }
            float maxDiff = 0.0f;
            int over1e4 = 0;
            int signMismatch = 0;
            for (int i = 0; i < size; i++) {
                float diff = Math.abs(javaValues[i] - nativeValues[i]);
                if (diff > 1e-4f) {
                    over1e4++;
                }
                if ((javaValues[i] > 0.0f) != (nativeValues[i] > 0.0f)) {
                    signMismatch++;
                }
                maxDiff = Math.max(maxDiff, diff);
            }
            if (over1e4 != 0) {
                failures++;
            }
            System.out.printf(
                    "%-48s %-8s over1e-4=%-6d sign=%-5d maxDiff=%.3e guard=%s%n",
                    name, over1e4 == 0 ? "ok" : "MISMATCH", over1e4, signMismatch,
                    maxDiff, slot == -3);
        }
        System.out.printf("diagnose: %d mismatched density functions%n", failures);
    }

    private static void bootstrap() throws Exception {
        ClassLoader loader = WorldgenSim.class.getClassLoader();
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

    private enum Mode {
        JAVA,
        NATIVE,
        BOTH
    }

    private static final class Options {
        long seed = 20261212L;
        int chunks = 8;
        int rounds = 3;
        int warmup = 3;
        Mode mode = Mode.BOTH;
        boolean diagnose;
        String dumpName;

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
                } else if (arg.startsWith("--mode=")) {
                    options.mode = Mode.valueOf(
                            arg.substring("--mode=".length()).toUpperCase(java.util.Locale.ROOT));
                } else if (arg.equals("--diagnose")) {
                    options.diagnose = true;
                } else if (arg.startsWith("--dump-name=")) {
                    options.dumpName = arg.substring("--dump-name=".length());
                } else {
                    throw new IllegalArgumentException("Unknown option: " + arg);
                }
            }
            if (options.chunks < 1 || options.rounds < 1 || options.warmup < 0) {
                throw new IllegalArgumentException("chunks/rounds must be >= 1 and warmup >= 0");
            }
            return options;
        }
    }

    private static final class Chunk {
        final int chunkX;
        final int chunkZ;
        final DensityVolume volume;
        final DensityBuffer javaBuffer;
        final DensityBuffer nativeBuffer;
        final float[] javaValues;
        final float[] nativeValues;
        final DensitySampler.Bound bound;
        final DensitySamplerSet samplers;
        int nativeSlot = -1;
        long sink;
        boolean boundNative;

        private Chunk(
                int chunkX, int chunkZ, DensityVolume volume,
                DensityBuffer javaBuffer, DensityBuffer nativeBuffer,
                float[] javaValues, float[] nativeValues,
                DensitySampler.Bound bound, DensitySamplerSet samplers) {
            this.chunkX = chunkX;
            this.chunkZ = chunkZ;
            this.volume = volume;
            this.javaBuffer = javaBuffer;
            this.nativeBuffer = nativeBuffer;
            this.javaValues = javaValues;
            this.nativeValues = nativeValues;
            this.bound = bound;
            this.samplers = samplers;
        }

        static Chunk create(
                RandomState randomState, NoiseGeneratorSettings settings,
                Aquifer.FluidPicker fluidPicker, int chunkX, int chunkZ) throws Exception {
            NoiseSettings noiseSettings = settings.noiseSettings();
            DensityVolume volume = new DensityVolume(
                    16, noiseSettings.height(), 16,
                    new ChunkPos(chunkX, chunkZ).getMinBlockX(),
                    noiseSettings.minY(),
                    new ChunkPos(chunkX, chunkZ).getMinBlockZ());
            NoiseChunk noiseChunk = new NoiseChunk(
                    randomState, Beardifier.EMPTY, settings, fluidPicker,
                    Blender.empty(), volume);
            DensitySamplerSet samplers = noiseChunk.cachingSamplers();
            DensitySampler.Bound bound = samplers.get(settings.noiseRouter().finalDensity());

            int size = volume.size();
            DensityBuffer javaBuffer = DensityBuffer.createUnpooled(size);
            DensityBuffer nativeBuffer = DensityBuffer.createUnpooled(size);
            return new Chunk(
                    chunkX, chunkZ, volume, javaBuffer, nativeBuffer,
                    (float[]) BUFFER_VALUES.get(javaBuffer),
                    (float[]) BUFFER_VALUES.get(nativeBuffer),
                    bound, samplers);
        }

        void registerNative() {
            nativeSlot = NoiseNative.register_density_dag_object(
                    bound.sampler(), volume.sizeX(), volume.sizeY(), volume.sizeZ());
            boundNative = nativeSlot == -3;
            if (nativeSlot < 0 && !boundNative) {
                System.out.printf(
                        "chunk %d,%d: native DAG rejected (slot=%d)%n",
                        chunkX, chunkZ, nativeSlot);
            }
        }

        void sampleJava() {
            bound.sampleVolume(javaBuffer, volume);
            sink += Float.floatToIntBits(javaValues[0]);
        }

        void sampleNative() {
            if (boundNative) {
                if (!NoiseNative.eval_bound_density_dag_object(bound, nativeBuffer, volume)) {
                    throw new IllegalStateException("eval_bound_density_dag_object failed");
                }
                sink += Float.floatToIntBits(nativeValues[0]);
                return;
            }
            if (!NoiseNative.eval_density_dag_raw(
                    nativeSlot, nativeValues,
                    volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                    volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                    volume.stepBlockX(), volume.stepBlockY(), volume.stepBlockZ())) {
                throw new IllegalStateException("eval_density_dag_raw failed");
            }
            sink += Float.floatToIntBits(nativeValues[0]);
        }

        int verify() {
            float maxAbsolute = 0.0f;
            int first = -1;
            int over1e4 = 0;
            int over1e3 = 0;
            int over1e2 = 0;
            int signMismatch = 0;
            int minY = Integer.MAX_VALUE;
            int maxY = Integer.MIN_VALUE;
            for (int i = 0; i < javaValues.length; i++) {
                float difference = Math.abs(javaValues[i] - nativeValues[i]);
                if ((javaValues[i] > 0.0f) != (nativeValues[i] > 0.0f)) {
                    signMismatch++;
                }
                if (difference > 1e-4f) {
                    over1e4++;
                    int y = volume.minBlockY() + i % volume.sizeY();
                    minY = Math.min(minY, y);
                    maxY = Math.max(maxY, y);
                }
                if (difference > 1e-3f) {
                    over1e3++;
                }
                if (difference > 1e-2f) {
                    over1e2++;
                }
                if (difference > maxAbsolute) {
                    maxAbsolute = difference;
                    first = i;
                }
            }
            if (over1e4 != 0) {
                System.out.printf(
                        "chunk %d,%d: diff>1e-4=%d diff>1e-3=%d diff>1e-2=%d sign=%d y=%d..%d%n",
                        chunkX, chunkZ, over1e4, over1e3, over1e2, signMismatch, minY, maxY);
            }
            if (maxAbsolute > 1e-4f) {
                System.out.printf(
                        "chunk %d,%d: maxDiff=%.3e at %d (java=%s native=%s)%n",
                        chunkX, chunkZ, maxAbsolute, first,
                        first < 0 ? "-" : javaValues[first],
                        first < 0 ? "-" : nativeValues[first]);
                return 1;
            }
            return 0;
        }

        double timeJava() {
            long start = System.nanoTime();
            bound.sampleVolume(javaBuffer, volume);
            long elapsed = System.nanoTime() - start;
            sink += Float.floatToIntBits(javaValues[0]);
            return elapsed / 1_000_000.0;
        }

        double timeNative() {
            long start = System.nanoTime();
            boolean ok;
            if (boundNative) {
                ok = NoiseNative.eval_bound_density_dag_object(bound, nativeBuffer, volume);
            } else {
                ok = NoiseNative.eval_density_dag_raw(
                        nativeSlot, nativeValues,
                        volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                        volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                        volume.stepBlockX(), volume.stepBlockY(), volume.stepBlockZ());
            }
            long elapsed = System.nanoTime() - start;
            if (!ok) {
                throw new IllegalStateException("eval_density_dag_raw failed");
            }
            sink += Float.floatToIntBits(nativeValues[0]);
            return elapsed / 1_000_000.0;
        }

        long hash() {
            long hash = 0xcbf29ce484222325L;
            for (float value : javaValues) {
                hash ^= Float.floatToRawIntBits(value);
                hash *= 0x100000001b3L;
            }
            return hash ^ sink;
        }
    }

    private static final class Stats {
        final double medianMs;
        final double p95Ms;
        final double minMs;
        final double maxMs;

        private Stats(double medianMs, double p95Ms, double minMs, double maxMs) {
            this.medianMs = medianMs;
            this.p95Ms = p95Ms;
            this.minMs = minMs;
            this.maxMs = maxMs;
        }

        static Stats of(double[] totals, int rounds) {
            double[] values = new double[totals.length];
            for (int i = 0; i < totals.length; i++) {
                values[i] = totals[i] / rounds;
            }
            Arrays.sort(values);
            int n = values.length;
            double median = (n & 1) == 0
                    ? (values[n / 2 - 1] + values[n / 2]) * 0.5
                    : values[n / 2];
            int p95Index = Math.min(n - 1, (int) Math.ceil(n * 0.95) - 1);
            return new Stats(median, values[p95Index], values[0], values[n - 1]);
        }
    }
}
