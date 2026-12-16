import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.core.CremaNative;
import io.github.h2sxxa.crema.engine.BiomeQuartCache;
import io.github.h2sxxa.crema.engine.JvmAquiferFill;
import io.github.h2sxxa.crema.engine.NoiseNative;
import io.github.h2sxxa.crema.engine.SurfaceRuleNative;

import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.Arrays;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.Iterator;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;

import com.mojang.serialization.MapCodec;
import net.minecraft.SharedConstants;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.IdMap;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.LevelHeightAccessor;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeManager;
import net.minecraft.world.level.biome.BiomeResolver;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.biome.Biomes;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSourceParameterLists;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.PalettedContainerFactory;
import net.minecraft.world.level.chunk.ProtoChunk;
import net.minecraft.world.level.chunk.Strategy;
import net.minecraft.world.level.chunk.UpgradeData;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.Beardifier;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.WorldGenerationContext;
import net.minecraft.world.level.levelgen.blending.Blender;
import net.minecraft.world.level.levelgen.densityfunction.DensityBuffer;
import net.minecraft.world.level.levelgen.densityfunction.DensityFunction;
import net.minecraft.world.level.levelgen.densityfunction.DensitySampler;
import net.minecraft.world.level.levelgen.densityfunction.DensitySamplerSet;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;
import net.minecraft.world.level.levelgen.densityfunction.SamplerContext;
import net.minecraft.world.level.levelgen.material.rule.MaterialRule;
import net.minecraft.world.level.levelgen.material.MaterialRuleContext;
import net.minecraft.world.level.levelgen.material.rule.RuleEvaluator;

/**
 * Headless replay of the real {@code TERRAIN} stage:
 * {@code createNoiseChunk -> doFill -> buildSurface -> generateCarvers}.
 *
 * <p>The Java arm invokes Minecraft's private stage methods directly. The
 * native arm uses Crema's density DAG, aquifer batch, and JVM fill, while
 * surface and carver stages still run through Minecraft. Both arms use the
 * same chunk coordinates and seed, and optionally compare every block state.
 */
public final class TerrainBench {
    private static long pointNativeHits;
    private static long pointFallbacks;
    private static long volumeNativeHits;
    private static long volumeFallbacks;
    private static long biomePointCalls;
    private static long productionBiomeCalls;
    private static long pointBiomeCalls;
    private static long zoomPrepared;
    private static long zoomPrepareNanos;
    private static long zoomHits;
    private static long zoomFallbacks;
    private static boolean surfaceEvaluatorEnabled =
            !Boolean.getBoolean("terrain.noSurfaceEvaluator");
    private static final int SIZE_X = 16;
    private static final int SIZE_Z = 16;
    private static final Field BUFFER_VALUES;
    private static final Method CREATE_FLUID_PICKER;
    private static final Method DO_FILL;
    private static final Method BUILD_SURFACE;
    private static final Method GENERATE_CARVERS;
    private static final Constructor<?> CREMA_POINT_RESOLVER;

    static {
        try {
            BUFFER_VALUES = DensityBuffer.class.getDeclaredField("values");
            BUFFER_VALUES.setAccessible(true);
            CREATE_FLUID_PICKER = NoiseBasedChunkGenerator.class
                    .getDeclaredMethod("createFluidPicker", NoiseGeneratorSettings.class);
            CREATE_FLUID_PICKER.setAccessible(true);
            DO_FILL = NoiseBasedChunkGenerator.class.getDeclaredMethod(
                    "doFill", NoiseChunk.class, ChunkAccess.class);
            DO_FILL.setAccessible(true);
            BUILD_SURFACE = NoiseBasedChunkGenerator.class.getDeclaredMethod(
                    "buildSurface",
                    ChunkAccess.class,
                    NoiseChunk.class,
                    RandomState.class,
                    BiomeManager.class,
                    Set.class,
                    MaterialRule.class);
            BUILD_SURFACE.setAccessible(true);
            GENERATE_CARVERS = NoiseBasedChunkGenerator.class.getDeclaredMethod(
                    "generateCarvers",
                    ChunkAccess.class,
                    Blender.class,
                    NoiseChunk.class,
                    RandomState.class,
                    BiomeManager.class,
                    net.minecraft.server.level.WorldGenRegion.class,
                    MaterialRule.class);
            GENERATE_CARVERS.setAccessible(true);
            Constructor<?> resolver = null;
            try {
                Class<?> resolverClass =
                        Class.forName("io.github.h2sxxa.crema.engine.CremaPointBiomeResolver");
                resolver = resolverClass.getConstructor(
                        MultiNoiseBiomeSource.class, Climate.Sampler.class);
            } catch (ReflectiveOperationException ignored) {
                resolver = null;
            }
            CREMA_POINT_RESOLVER = resolver;
        } catch (ReflectiveOperationException error) {
            throw new ExceptionInInitializerError(error);
        }
    }

    private TerrainBench() {
    }

    public static void main(String[] args) throws Exception {
        Options options = Options.parse(args);
        bootstrap();

        HolderLookup.Provider lookup = VanillaRegistries.createWorldLookup();
        Holder<NoiseGeneratorSettings> settingsHolder = lookup
                .lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD);
        NoiseGeneratorSettings settings = settingsHolder.value();
        RandomState randomState = RandomState.create(
                lookup.lookupOrThrow(Registries.NOISE), options.seed, settings);
        Aquifer.FluidPicker fluidPicker =
                (Aquifer.FluidPicker) CREATE_FLUID_PICKER.invoke(null, settings);

        Holder<Biome> plains = lookup.lookupOrThrow(Registries.BIOME)
                .getOrThrow(Biomes.PLAINS);
        PalettedContainerFactory factory = createFactory(plains);
        MultiNoiseBiomeSource delegateSource = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));
        MaterialRule materialRule = settings.materialRule().value();

        if (Boolean.getBoolean("terrain.biomeProbe")) {
            runBiomeProbe(delegateSource, randomState);
            return;
        }

        System.out.printf(
                "seed=%d chunks=%dx%d rounds=%d warmup=%d verify=%s%n",
                options.seed, options.chunks, options.chunks,
                options.rounds, options.warmup, options.verify);

        if (options.verify) {
            verifyParity(
                    options, randomState, settings, fluidPicker, factory, delegateSource,
                    materialRule, plains);
        }
        if (Boolean.getBoolean("terrain.compareSurface")) {
            compareSurfaceEvaluator(
                    options, randomState, settings, fluidPicker, factory, delegateSource,
                    materialRule);
            return;
        }

        for (int i = 0; i < options.warmup; i++) {
            if (!options.onlyNative) {
                runRound(
                        options, randomState, settings, fluidPicker, factory, delegateSource,
                        materialRule, -(i + 1), false);
            }
            if (!options.onlyJava) {
                runRound(
                        options, randomState, settings, fluidPicker, factory, delegateSource,
                        materialRule, -(i + 1), true);
            }
        }

        double[][] javaStages = new double[5][options.rounds];
        double[][] nativeStages = new double[5][options.rounds];
        for (int round = 0; round < options.rounds; round++) {
            if (!options.onlyNative) {
                double[] javaTimes = runRound(
                        options, randomState, settings, fluidPicker, factory, delegateSource,
                        materialRule, round, false);
                for (int stage = 0; stage < 5; stage++) {
                    javaStages[stage][round] = javaTimes[stage];
                }
            }
            if (!options.onlyJava) {
                double[] nativeTimes = runRound(
                        options, randomState, settings, fluidPicker, factory, delegateSource,
                        materialRule, round, true);
                for (int stage = 0; stage < 5; stage++) {
                    nativeStages[stage][round] = nativeTimes[stage];
                }
            }
        }

        String[] names = {
                "createNoiseChunk", "doFill", "buildSurface", "generateCarvers", "total"
        };
        System.out.printf("%-18s %12s %12s %10s%n", "stage", "java ms/chunk", "native ms/chunk", "speedup");
        for (int stage = 0; stage < names.length; stage++) {
            if (options.onlyNative) {
                System.out.printf(
                        "%-18s %12s %12.4f%n",
                        names[stage], "-", median(nativeStages[stage]));
            } else if (options.onlyJava) {
                System.out.printf(
                        "%-18s %12.4f %12s%n",
                        names[stage], median(javaStages[stage]), "-");
            } else {
                double javaMedian = median(javaStages[stage]);
                double nativeMedian = median(nativeStages[stage]);
                System.out.printf(
                        "%-18s %12.4f %12.4f %9.3fx%n",
                        names[stage], javaMedian, nativeMedian, javaMedian / nativeMedian);
            }
        }
        System.out.printf(
                "native density: point hits=%d fallbacks=%d, volume hits=%d fallbacks=%d%n",
                pointNativeHits, pointFallbacks, volumeNativeHits, volumeFallbacks);
        System.out.printf("biome point calls=%d%n", biomePointCalls);
        System.out.printf(
                "surface biome calls=%d point=%d%n", productionBiomeCalls, pointBiomeCalls);
        System.out.printf(
                "biome zoom: prepared=%d prepareMs=%.4f hits=%d fallbacks=%d%n",
                zoomPrepared,
                zoomPrepared == 0 ? 0.0 : zoomPrepareNanos / 1_000_000.0 / zoomPrepared,
                zoomHits, zoomFallbacks);
    }

    private static void verifyParity(
            Options options,
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            PalettedContainerFactory factory,
            MultiNoiseBiomeSource delegateSource,
            MaterialRule materialRule,
            Holder<Biome> plains) throws Exception {
        int origin = options.warmup + options.rounds + 17;
        int mismatches = 0;
        for (int index = 0; index < options.verifyChunks; index++) {
            int chunkX = index * 3 + origin;
            int chunkZ = index * 5 - origin;
            ProtoChunk javaChunk = newChunk(factory, chunkX, chunkZ, settings);
            ProtoChunk nativeChunk = newChunk(factory, chunkX, chunkZ, settings);
            runJavaArm(
                    javaChunk, randomState, settings, fluidPicker, delegateSource,
                    materialRule, false, null);
            runNativeArm(
                    nativeChunk, randomState, settings, fluidPicker, delegateSource,
                    materialRule, null, null);
            mismatches += compareChunks(javaChunk, nativeChunk, chunkX, chunkZ, settings);
        }
        System.out.printf("parity: %d chunks, %d mismatches%n", options.verifyChunks, mismatches);
        if (mismatches != 0) {
            throw new IllegalStateException("TERRAIN parity mismatch: " + mismatches);
        }
    }

    private static void runBiomeProbe(
            MultiNoiseBiomeSource source,
            RandomState randomState) throws Exception {
        Climate.Sampler sampler =
                randomState.createClimateSampler(SamplerContext.EMPTY_UNCACHED);
        BiomeResolver vanilla = source.createResolver(sampler);
        BiomeResolver crema = CREMA_POINT_RESOLVER == null
                ? null
                : (BiomeResolver) CREMA_POINT_RESOLVER.newInstance(source, sampler);
        int warmup = 2000;
        int iterations = 200000;
        for (int i = 0; i < warmup; i++) {
            int x = (i & 63) * 4;
            int z = ((i >> 6) & 63) * 4;
            vanilla.getNoiseBiome(x, 16, z);
            if (crema != null) {
                crema.getNoiseBiome(x, 16, z);
            }
        }
        long vanillaStart = System.nanoTime();
        long vanillaSink = 0;
        for (int i = 0; i < iterations; i++) {
            int x = (i & 63) * 4;
            int z = ((i >> 6) & 63) * 4;
            vanillaSink += System.identityHashCode(vanilla.getNoiseBiome(x, 16, z));
        }
        long vanillaEnd = System.nanoTime();
        System.out.printf(
                "biome point vanilla: %.1f ns/call (sink=%d)%n",
                (vanillaEnd - vanillaStart) / (double) iterations, vanillaSink);
        if (crema == null) {
            return;
        }
        long cremaStart = System.nanoTime();
        long cremaSink = 0;
        for (int i = 0; i < iterations; i++) {
            int x = (i & 63) * 4;
            int z = ((i >> 6) & 63) * 4;
            cremaSink += System.identityHashCode(crema.getNoiseBiome(x, 16, z));
        }
        long cremaEnd = System.nanoTime();
        System.out.printf(
                "biome point crema:   %.1f ns/call (sink=%d)%n",
                (cremaEnd - cremaStart) / (double) iterations, cremaSink);
    }

    private static double[] runRound(
            Options options,
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            PalettedContainerFactory factory,
            MultiNoiseBiomeSource delegateSource,
            MaterialRule materialRule,
            int round,
            boolean nativeMode) throws Exception {
        int half = options.chunks / 2;
        int origin = round * (options.chunks + 1);
        double[] totals = new double[5];
        int count = 0;
        DensityBuffer nativeBuffer = nativeMode
                ? DensityBuffer.createUnpooled(SIZE_X * settings.noiseSettings().height() * SIZE_Z)
                : null;
        for (int cz = -half + origin; cz < options.chunks - half + origin; cz++) {
            for (int cx = -half + origin; cx < options.chunks - half + origin; cx++) {
                ProtoChunk chunk = newChunk(factory, cx, cz, settings);
                double[] times = nativeMode
                        ? runNativeArm(
                                chunk, randomState, settings, fluidPicker, delegateSource,
                                materialRule, nativeBuffer, null)
                        : runJavaArm(
                                chunk, randomState, settings, fluidPicker, delegateSource,
                                materialRule, false, null);
                for (int stage = 0; stage < 5; stage++) {
                    totals[stage] += times[stage];
                }
                count++;
            }
        }
        for (int stage = 0; stage < 5; stage++) {
            totals[stage] /= count;
        }
        return totals;
    }

    private static void compareSurfaceEvaluator(
            Options options,
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            PalettedContainerFactory factory,
            MultiNoiseBiomeSource delegateSource,
            MaterialRule materialRule) throws Exception {
        for (int i = 0; i < options.warmup; i++) {
            surfaceEvaluatorEnabled = true;
            runRound(
                    options, randomState, settings, fluidPicker, factory, delegateSource,
                    materialRule, -(i + 1), true);
            surfaceEvaluatorEnabled = false;
            runRound(
                    options, randomState, settings, fluidPicker, factory, delegateSource,
                    materialRule, -(i + 1), true);
        }
        double[] on = new double[options.rounds];
        double[] off = new double[options.rounds];
        for (int round = 0; round < options.rounds; round++) {
            if ((round & 1) == 0) {
                surfaceEvaluatorEnabled = true;
                on[round] = runRound(
                        options, randomState, settings, fluidPicker, factory, delegateSource,
                        materialRule, round, true)[2];
                surfaceEvaluatorEnabled = false;
                off[round] = runRound(
                        options, randomState, settings, fluidPicker, factory, delegateSource,
                        materialRule, round, true)[2];
            } else {
                surfaceEvaluatorEnabled = false;
                off[round] = runRound(
                        options, randomState, settings, fluidPicker, factory, delegateSource,
                        materialRule, round, true)[2];
                surfaceEvaluatorEnabled = true;
                on[round] = runRound(
                        options, randomState, settings, fluidPicker, factory, delegateSource,
                        materialRule, round, true)[2];
            }
        }
        surfaceEvaluatorEnabled = true;
        double onMedian = median(on);
        double offMedian = median(off);
        double[] ratios = new double[options.rounds];
        double[] diffs = new double[options.rounds];
        for (int round = 0; round < options.rounds; round++) {
            ratios[round] = off[round] / on[round];
            diffs[round] = off[round] - on[round];
        }
        System.out.printf(
                "surface evaluator: on=%.4f ms off=%.4f ms speedup=%.3fx "
                        + "pairedSpeedup=%.3fx pairedDelta=%.4f ms%n",
                onMedian, offMedian, offMedian / onMedian,
                median(ratios), median(diffs));
    }

    private static double[] runJavaArm(
            ProtoChunk chunk,
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            MultiNoiseBiomeSource delegateSource,
            MaterialRule materialRule,
            boolean nativeBiome,
            DensityBuffer ignored) throws Exception {
        return runArm(
                chunk, randomState, settings, fluidPicker, delegateSource,
                materialRule, nativeBiome, false, null);
    }

    private static double[] runNativeArm(
            ProtoChunk chunk,
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            MultiNoiseBiomeSource delegateSource,
            MaterialRule materialRule,
            DensityBuffer nativeBuffer,
            Object ignored) throws Exception {
        DensityBuffer buffer = nativeBuffer != null
                ? nativeBuffer
                : DensityBuffer.createUnpooled(
                        SIZE_X * settings.noiseSettings().height() * SIZE_Z);
        return runArm(
                chunk, randomState, settings, fluidPicker, delegateSource,
                materialRule, true, true, buffer);
    }

    private static double[] runArm(
            ProtoChunk chunk,
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            MultiNoiseBiomeSource delegateSource,
            MaterialRule materialRule,
            boolean nativeBiome,
            boolean nativeFill,
            DensityBuffer nativeBuffer) throws Exception {
        NoiseSettings noiseSettings = settings.noiseSettings();
        ChunkPos pos = chunk.getPos();
        DensityVolume volume = new DensityVolume(
                SIZE_X, noiseSettings.height(), SIZE_Z,
                pos.getMinBlockX(), noiseSettings.minY(), pos.getMinBlockZ());
        BiomeSource biomeSource = new WrappedBiomeSource(delegateSource, nativeBiome);
        NoiseBasedChunkGenerator generator =
                new NoiseBasedChunkGenerator(biomeSource, holderOf(settings));
        BiomeResolver resolver;
        if (nativeBiome && CREMA_POINT_RESOLVER != null) {
            Climate.Sampler sampler =
                    randomState.createClimateSampler(SamplerContext.EMPTY_UNCACHED);
            resolver = new CountingPointBiomeResolver(delegateSource, sampler);
        } else {
            resolver = biomeSource.createUncachedResolver(randomState);
        }
        BiomeManager biomeManager = createBiomeManagerForProbe(
                resolver, randomState.seed());
        Set<Holder<Biome>> possibleBiomes = biomeSource.possibleBiomes();
        MaterialRule effectiveMaterialRule = nativeFill && surfaceEvaluatorEnabled
                ? new CremaCompiledRule(materialRule)
                : materialRule;

        double[] times = new double[5];
        long totalStart = System.nanoTime();

        long start = System.nanoTime();
        NoiseChunk noiseChunk = nativeFill
                ? new CremaNoiseChunk(
                        randomState, Beardifier.EMPTY, settings, fluidPicker,
                        Blender.empty(), volume)
                : new NoiseChunk(
                        randomState, Beardifier.EMPTY, settings, fluidPicker,
                        Blender.empty(), volume);
        long split = System.nanoTime();
        times[0] = (split - start) / 1_000_000.0;

        start = System.nanoTime();
        if (nativeFill) {
            nativeDoFill(
                    ((CremaNoiseChunk) noiseChunk).originalSamplers(),
                    noiseChunk, chunk, settings, volume, nativeBuffer);
        } else {
            DO_FILL.invoke(generator, noiseChunk, chunk);
        }
        split = System.nanoTime();
        times[1] = (split - start) / 1_000_000.0;

        start = System.nanoTime();
        BUILD_SURFACE.invoke(
                generator, chunk, noiseChunk, randomState, biomeManager,
                possibleBiomes, effectiveMaterialRule);
        split = System.nanoTime();
        times[2] = (split - start) / 1_000_000.0;

        start = System.nanoTime();
        GENERATE_CARVERS.invoke(
                generator, chunk, Blender.empty(), noiseChunk, randomState,
                biomeManager, null, effectiveMaterialRule);
        split = System.nanoTime();
        times[3] = (split - start) / 1_000_000.0;

        noiseChunk.close();
        long end = System.nanoTime();
        times[4] = (end - totalStart) / 1_000_000.0;
        return times;
    }

    private static void nativeDoFill(
            DensitySamplerSet samplers,
            NoiseChunk noiseChunk,
            ProtoChunk chunk,
            NoiseGeneratorSettings settings,
            DensityVolume volume,
            DensityBuffer buffer) throws Exception {
        DensitySampler.Bound bound =
                samplers.get(settings.noiseRouter().finalDensity());
        float[] values = (float[]) BUFFER_VALUES.get(buffer);
        int slot = NoiseNative.register_density_dag_object(
                bound.sampler(), volume.sizeX(), volume.sizeY(), volume.sizeZ());
        boolean boundNative = slot == -3;
        boolean evaluated;
        if (boundNative) {
            evaluated = NoiseNative.eval_bound_density_dag_args(
                    bound, System.identityHashCode(bound), values,
                    volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                    volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                    volume.stepBlockX(), volume.stepBlockY(), volume.stepBlockZ());
        } else {
            evaluated = NoiseNative.eval_density_dag_raw(
                    slot, values,
                    volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                    volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                    volume.stepBlockX(), volume.stepBlockY(), volume.stepBlockZ());
        }
        if (!evaluated) {
            throw new IllegalStateException("native finalDensity evaluation failed");
        }
        int classified = NoiseNative.aquifer_compute_substance_batch(
                noiseChunk.aquifer(),
                volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                volume.sizeX(), volume.sizeY(), volume.sizeZ(), values);
        if (classified != 0) {
            throw new IllegalStateException("native aquifer batch failed");
        }
        if (!JvmAquiferFill.fill(
                chunk, values,
                volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                settings.defaultBlock())) {
            throw new IllegalStateException("JvmAquiferFill.fill failed");
        }
    }

    private static int compareChunks(
            ProtoChunk expected,
            ProtoChunk actual,
            int chunkX,
            int chunkZ,
            NoiseGeneratorSettings settings) {
        int mismatches = 0;
        int minY = settings.noiseSettings().minY();
        int height = settings.noiseSettings().height();
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        int minX = chunkX * 16;
        int minZ = chunkZ * 16;
        for (int y = minY; y < minY + height; y++) {
            for (int z = minZ; z < minZ + SIZE_Z; z++) {
                for (int x = minX; x < minX + SIZE_X; x++) {
                    pos.set(x, y, z);
                    if (expected.getBlockState(pos) != actual.getBlockState(pos)) {
                        mismatches++;
                    }
                }
            }
        }
        return mismatches;
    }

    private static Holder<NoiseGeneratorSettings> holderOf(NoiseGeneratorSettings settings) {
        return Holder.direct(settings);
    }

    private static BiomeManager createBiomeManagerForProbe(
            BiomeResolver resolver, long seed) {
        String mode = System.getProperty("terrain.biomeMode", "normal");
        long zoomSeed = BiomeManager.obfuscateSeed(seed);
        if (resolver instanceof io.github.h2sxxa.crema.engine.CremaPointBiomeResolver) {
            if ("normal".equals(mode)) {
                return new ZoomBiomeManager(resolver, zoomSeed);
            }
            if ("quart".equals(mode)) {
                return new QuartBiomeManager(new QuartRedirectResolver(resolver), zoomSeed);
            }
            if ("quantized".equals(mode) || "fixed".equals(mode)) {
                return new ProbeBiomeManager(
                        new QuartRedirectResolver(resolver), zoomSeed, mode);
            }
        }
        return new BiomeManager(resolver, zoomSeed);
    }

    private static final class ZoomBiomeManager extends BiomeManager {
        private final BiomeResolver resolver;
        private final long zoomSeed;
        private BiomeQuartCache cache;

        private ZoomBiomeManager(BiomeResolver resolver, long zoomSeed) {
            super(resolver, zoomSeed);
            this.resolver = resolver;
            this.zoomSeed = zoomSeed;
        }

        @SuppressWarnings("unchecked")
        @Override
        public Holder<Biome> getBiome(int x, int y, int z) {
            if (cache == null) {
                cache = (BiomeQuartCache) BiomeQuartCache.create();
            }
            if (cache.needs_prepare()) {
                long prepareStart = System.nanoTime();
                cache.prepare_region(
                        resolver, zoomSeed, x >> 4, z >> 4, -32, 6, 128, 6);
                zoomPrepareNanos += System.nanoTime() - prepareStart;
                zoomPrepared++;
            }
            Holder<Biome> zoomed = (Holder<Biome>) cache.resolve_zoomed(x, y, z);
            if (zoomed != null) {
                zoomHits++;
                return zoomed;
            }
            zoomFallbacks++;
            return super.getBiome(x, y, z);
        }
    }

    private static final class QuartBiomeManager extends BiomeManager {
        private final QuartRedirectResolver redirect;
        private final long zoomSeed;

        private QuartBiomeManager(QuartRedirectResolver redirect, long zoomSeed) {
            super(redirect, zoomSeed);
            this.redirect = redirect;
            this.zoomSeed = zoomSeed;
        }

        @Override
        public Holder<Biome> getBiome(int x, int y, int z) {
            if (redirect.cache == null) {
                redirect.cache = (BiomeQuartCache) BiomeQuartCache.create();
                long prepareStart = System.nanoTime();
                redirect.cache.prepare_region(
                        redirect.delegate, zoomSeed, x >> 4, z >> 4, -32, 6, 128, 6);
                zoomPrepareNanos += System.nanoTime() - prepareStart;
                zoomPrepared++;
            }
            return super.getBiome(x, y, z);
        }
    }

    private static final class ProbeBiomeManager extends BiomeManager {
        private final QuartRedirectResolver redirect;
        private final long zoomSeed;
        private final String mode;
        private Holder<Biome> fixed;

        private ProbeBiomeManager(QuartRedirectResolver redirect, long zoomSeed, String mode) {
            super(redirect, zoomSeed);
            this.redirect = redirect;
            this.zoomSeed = zoomSeed;
            this.mode = mode;
        }

        @SuppressWarnings("unchecked")
        @Override
        public Holder<Biome> getBiome(int x, int y, int z) {
            if (redirect.cache == null) {
                redirect.cache = (BiomeQuartCache) BiomeQuartCache.create();
                redirect.cache.prepare_region(
                        redirect.delegate, zoomSeed,
                        x >> 4, z >> 4, -32, 6, 128, 6);
                zoomPrepared++;
            }
            if ("quantized".equals(mode)) {
                return (Holder<Biome>) redirect.cache.resolve(
                        redirect.delegate, (x - 2) >> 2, (y - 2) >> 2, (z - 2) >> 2);
            }
            if (fixed == null) {
                fixed = redirect.delegate.getNoiseBiome(0, 0, 0);
            }
            return fixed;
        }
    }

    private static final class WrappedBiomeSource extends BiomeSource {
        private final MultiNoiseBiomeSource delegate;
        private final boolean nativeBiome;

        private WrappedBiomeSource(MultiNoiseBiomeSource delegate, boolean nativeBiome) {
            this.delegate = delegate;
            this.nativeBiome = nativeBiome;
        }

        @Override
        protected MapCodec<? extends BiomeSource> codec() {
            return null;
        }

        @Override
        protected Stream<Holder<Biome>> collectPossibleBiomes() {
            return delegate.possibleBiomes().stream();
        }

        @Override
        public BiomeResolver createResolver(Climate.Sampler sampler) {
            BiomeResolver resolver;
            if (nativeBiome && CREMA_POINT_RESOLVER != null) {
                try {
                    resolver = (BiomeResolver) CREMA_POINT_RESOLVER.newInstance(delegate, sampler);
                } catch (ReflectiveOperationException error) {
                    throw new IllegalStateException("Crema point biome resolver failed", error);
                }
                return resolver;
            } else {
                resolver = delegate.createResolver(sampler);
            }
            return new CountingBiomeResolver(resolver);
        }
    }

    private static final class QuartRedirectResolver implements BiomeResolver {
        private final BiomeResolver delegate;
        private BiomeQuartCache cache;

        private QuartRedirectResolver(BiomeResolver delegate) {
            this.delegate = delegate;
        }

        @SuppressWarnings("unchecked")
        @Override
        public Holder<Biome> getNoiseBiome(int x, int y, int z) {
            productionBiomeCalls++;
            return (Holder<Biome>) cache.resolve(delegate, x, y, z);
        }
    }

    private static final class CountingPointBiomeResolver
            extends io.github.h2sxxa.crema.engine.CremaPointBiomeResolver {
        private CountingPointBiomeResolver(MultiNoiseBiomeSource source, Climate.Sampler sampler) {
            super(source, sampler);
        }

        @Override
        public Holder<Biome> getNoiseBiome(int x, int y, int z) {
            pointBiomeCalls++;
            return super.getNoiseBiome(x, y, z);
        }
    }

    private static final class CremaCompiledRule implements MaterialRule {
        private final MaterialRule delegate;

        private CremaCompiledRule(MaterialRule delegate) {
            this.delegate = delegate;
        }

        @Override
        public RuleEvaluator compile(MaterialRuleContext context) {
            Object compiled = SurfaceRuleNative.compile_surface_rule_object(delegate, context);
            if (compiled != null) {
                return (RuleEvaluator) compiled;
            }
            return delegate.compile(context);
        }

        @Override
        public MapCodec<? extends MaterialRule> codec() {
            return delegate.codec();
        }
    }

    private static final class CountingBiomeResolver implements BiomeResolver {
        private final BiomeResolver delegate;

        private CountingBiomeResolver(BiomeResolver delegate) {
            this.delegate = delegate;
        }

        @Override
        public Holder<Biome> getNoiseBiome(int x, int y, int z) {
            biomePointCalls++;
            return delegate.getNoiseBiome(x, y, z);
        }
    }

    private static final class CremaNoiseChunk extends NoiseChunk {
        private final DensitySamplerSet originalSamplers;
        private final DensitySamplerSet nativeSamplers;

        private CremaNoiseChunk(
                RandomState randomState,
                Beardifier beardifier,
                NoiseGeneratorSettings settings,
                Aquifer.FluidPicker fluidPicker,
                Blender blender,
                DensityVolume volume) {
            super(randomState, beardifier, settings, fluidPicker, blender, volume);
            this.originalSamplers = super.cachingSamplers();
            this.nativeSamplers = new NativeDensitySamplerSet(this.originalSamplers);
        }

        private DensitySamplerSet originalSamplers() {
            return originalSamplers;
        }

        @Override
        public DensitySamplerSet cachingSamplers() {
            return nativeSamplers;
        }
    }

    private static final class NativeDensitySamplerSet implements DensitySamplerSet {
        private final DensitySamplerSet delegate;
        private final Map<DensitySampler.Bound, DensitySampler.Bound> wrapped =
                new IdentityHashMap<>();

        private NativeDensitySamplerSet(DensitySamplerSet delegate) {
            this.delegate = delegate;
        }

        @Override
        public DensitySampler.Bound get(DensityFunction function) {
            DensitySampler.Bound original = delegate.get(function);
            if (original == null) {
                return null;
            }
            return wrapped.computeIfAbsent(
                    original,
                    bound -> new DensitySampler.Bound(
                            new NativeDensitySampler(bound), bound.context()));
        }
    }

    private static final class NativeDensitySampler implements DensitySampler {
        private final DensitySampler.Bound original;
        private int slot = -2;
        private boolean boundNative;

        private NativeDensitySampler(DensitySampler.Bound original) {
            this.original = original;
        }

        @Override
        public void sampleVolume(
                SamplerContext context,
                DensityBuffer buffer,
                DensityVolume volume) {
            float[] values;
            try {
                values = (float[]) BUFFER_VALUES.get(buffer);
            } catch (IllegalAccessException error) {
                throw new IllegalStateException(error);
            }
            if (slot == -2) {
                slot = NoiseNative.register_density_dag_object(
                        original.sampler(),
                        volume.sizeX(), volume.sizeY(), volume.sizeZ());
                boundNative = slot == -3;
            }
            boolean ok;
            if (boundNative) {
                ok = NoiseNative.eval_bound_density_dag_args(
                        original, System.identityHashCode(original), values,
                        volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                        volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                        volume.stepBlockX(), volume.stepBlockY(), volume.stepBlockZ());
            } else if (slot >= 0) {
                ok = NoiseNative.eval_density_dag_raw(
                        slot, values,
                        volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                        volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                        volume.stepBlockX(), volume.stepBlockY(), volume.stepBlockZ());
            } else {
                ok = false;
            }
            if (!ok) {
                volumeFallbacks++;
                original.sampler().sampleVolume(context, buffer, volume);
            } else {
                volumeNativeHits++;
            }
        }

        @Override
        public float sampleValue(SamplerContext context, int x, int y, int z) {
            float value = NoiseNative.eval_density_sampler_point(
                    original.sampler(), context, x, y, z);
            if (Float.isNaN(value)) {
                pointFallbacks++;
                return original.sampler().sampleValue(context, x, y, z);
            }
            pointNativeHits++;
            return value;
        }
    }

    private static PalettedContainerFactory createFactory(Holder<Biome> plains) {
        Strategy<BlockState> blockStrategy =
                Strategy.createForBlockStates(Block.BLOCK_STATE_REGISTRY);
        IdMap<Holder<Biome>> biomeIds = new IdMap<>() {
            @Override
            public int getId(Holder<Biome> value) {
                return 0;
            }

            @Override
            public Holder<Biome> byId(int id) {
                return id == 0 ? plains : null;
            }

            @Override
            public int size() {
                return 1;
            }

            @Override
            public Iterator<Holder<Biome>> iterator() {
                return Collections.singletonList(plains).iterator();
            }
        };
        Strategy<Holder<Biome>> biomeStrategy = Strategy.createForBiomes(biomeIds);
        return new PalettedContainerFactory(
                blockStrategy,
                Blocks.AIR.defaultBlockState(),
                null,
                biomeStrategy,
                plains,
                null);
    }

    private static ProtoChunk newChunk(
            PalettedContainerFactory factory,
            int chunkX,
            int chunkZ,
            NoiseGeneratorSettings settings) {
        return new ProtoChunk(
                new ChunkPos(chunkX, chunkZ),
                UpgradeData.EMPTY,
                LevelHeightAccessor.create(
                        settings.noiseSettings().minY(),
                        settings.noiseSettings().height()),
                factory,
                null);
    }

    private static double median(double[] values) {
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        int middle = sorted.length / 2;
        return (sorted.length & 1) == 0
                ? (sorted[middle - 1] + sorted[middle]) * 0.5
                : sorted[middle];
    }

    private static void bootstrap() throws Exception {
        ClassLoader loader = TerrainBench.class.getClassLoader();
        Class.forName("net.minecraft.SharedConstants", true, loader)
                .getMethod("tryDetectVersion")
                .invoke(null);
        Class.forName("net.minecraft.server.Bootstrap", true, loader)
                .getMethod("bootStrap")
                .invoke(null);
        CremaNative.on_loader_init("neoforge");
        CremaConfig.set_master_enabled(true);
        CremaConfig.set_noise_enabled(true);
        CremaConfig.set_biome_enabled(true);
        CremaConfig.set_trace_enabled(Boolean.getBoolean("crema.trace"));
        Class.forName("io.github.h2sxxa.crema.engine.JvmAquiferFill");
    }

    private static final class Options {
        long seed = 20261212L;
        int chunks = 4;
        int rounds = 5;
        int warmup = 2;
        int verifyChunks = 2;
        boolean verify = true;
        boolean onlyJava;
        boolean onlyNative;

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
                } else if (arg.startsWith("--verify-chunks=")) {
                    options.verifyChunks =
                            Integer.parseInt(arg.substring("--verify-chunks=".length()));
                } else if (arg.equals("--no-verify")) {
                    options.verify = false;
                } else if (arg.equals("--only=java")) {
                    options.onlyJava = true;
                } else if (arg.equals("--only=native")) {
                    options.onlyNative = true;
                } else {
                    throw new IllegalArgumentException("Unknown option: " + arg);
                }
            }
            if (options.chunks < 1 || options.rounds < 1 || options.warmup < 0
                    || options.verifyChunks < 0) {
                throw new IllegalArgumentException(
                        "chunks/rounds must be >= 1, warmup/verify-chunks >= 0");
            }
            if (options.onlyJava && options.onlyNative) {
                throw new IllegalArgumentException("--only cannot select both arms");
            }
            return options;
        }
    }
}
