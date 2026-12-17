import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.engine.JvmCarverFill;

import java.lang.reflect.Method;
import java.util.Arrays;
import java.util.Collections;
import java.util.Iterator;
import java.util.function.Function;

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
import net.minecraft.world.level.biome.Biomes;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSourceParameterLists;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.CarvingMask;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.LevelChunkSection;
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
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;
import net.minecraft.world.level.levelgen.material.rule.MaterialRule;

/**
 * Targeted A/B benchmark for {@code NoiseBasedChunkGenerator#applyCarvingMask}.
 */
public final class CarverBench {
    private static final int SIZE_X = 16;
    private static final int SIZE_Z = 16;
    private static final Method CREATE_FLUID_PICKER;
    private static final Method APPLY_CARVING_MASK;

    static {
        try {
            CREATE_FLUID_PICKER = NoiseBasedChunkGenerator.class.getDeclaredMethod(
                    "createFluidPicker", NoiseGeneratorSettings.class);
            CREATE_FLUID_PICKER.setAccessible(true);
            APPLY_CARVING_MASK = NoiseBasedChunkGenerator.class.getDeclaredMethod(
                    "applyCarvingMask",
                    ChunkAccess.class,
                    CarvingMask.class,
                    RandomState.class,
                    MaterialRule.class,
                    WorldGenerationContext.class,
                    NoiseChunk.class,
                    Function.class,
                    CarvingMask.Filter.class);
            APPLY_CARVING_MASK.setAccessible(true);
        } catch (ReflectiveOperationException error) {
            throw new ExceptionInInitializerError(error);
        }
    }

    private CarverBench() {
    }

    public static void main(String[] args) throws Exception {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        CremaConfig.set_master_enabled(true);
        CremaConfig.set_noise_enabled(true);
        CremaConfig.set_trace_enabled(Boolean.getBoolean("crema.trace"));

        int warmup = Integer.getInteger("carver.warmup", 20);
        int rounds = Integer.getInteger("carver.rounds", 40);
        int columns = Math.max(1, Math.min(SIZE_X, Integer.getInteger("carver.columns", 4)));
        int stride = Math.max(1, Integer.getInteger("carver.stride", 3));
        long seed = Long.getLong("carver.seed", 0x5EEDC0DEL);

        HolderLookup.Provider lookup = VanillaRegistries.createWorldLookup();
        Holder<NoiseGeneratorSettings> settingsHolder = lookup
                .lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD);
        NoiseGeneratorSettings settings = settingsHolder.value();
        RandomState randomState = RandomState.create(
                lookup.lookupOrThrow(Registries.NOISE), seed, settings);
        Aquifer.FluidPicker fluidPicker =
                (Aquifer.FluidPicker) CREATE_FLUID_PICKER.invoke(null, settings);
        Holder<Biome> plains = lookup.lookupOrThrow(Registries.BIOME).getOrThrow(Biomes.PLAINS);
        PalettedContainerFactory factory = createFactory(plains);
        MultiNoiseBiomeSource biomeSource = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));
        NoiseBasedChunkGenerator generator =
                new NoiseBasedChunkGenerator(biomeSource, settingsHolder);
        MaterialRule materialRule = settings.materialRule().value();
        Function<BlockPos, Holder<Biome>> biomeFunction = pos -> plains;
        NoiseSettings noiseSettings = settings.noiseSettings();
        int minY = noiseSettings.minY();
        int height = noiseSettings.height();
        CarvingMask mask = buildMask(minY, minY + height - 1, columns, stride);

        for (int i = 0; i < warmup; i++) {
            runOnce(
                    factory, generator, randomState, settings, fluidPicker,
                    materialRule, biomeFunction, mask, i & 1);
        }

        double[] vanillaMs = new double[rounds];
        double[] cremaMs = new double[rounds];
        for (int round = 0; round < rounds; round++) {
            long[] times = runOnce(
                    factory, generator, randomState, settings, fluidPicker,
                    materialRule, biomeFunction, mask, round & 1);
            vanillaMs[round] = times[0] / 1_000_000.0;
            cremaMs[round] = times[1] / 1_000_000.0;
        }
        double vanilla = median(vanillaMs);
        double crema = median(cremaMs);
        System.out.printf(
                "applyCarvingMask: vanilla=%.4f ms crema=%.4f ms speedup=%.3fx%n",
                vanilla, crema, vanilla / crema);
    }

    private static long[] runOnce(
            PalettedContainerFactory factory,
            NoiseBasedChunkGenerator generator,
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            MaterialRule materialRule,
            Function<BlockPos, Holder<Biome>> biomeFunction,
            CarvingMask mask,
            int order) throws Exception {
        NoiseSettings noiseSettings = settings.noiseSettings();
        int minY = noiseSettings.minY();
        int height = noiseSettings.height();
        int chunkX = 3;
        int chunkZ = -5;
        int minX = chunkX * 16;
        int minZ = chunkZ * 16;

        ProtoChunk vanilla = newChunk(factory, chunkX, chunkZ, minY, height);
        ProtoChunk crema = newChunk(factory, chunkX, chunkZ, minY, height);
        seedBlocks(vanilla, minX, minY, minZ);
        seedBlocks(crema, minX, minY, minZ);
        NoiseChunk vanillaNoise = new NoiseChunk(
                randomState, Beardifier.EMPTY, settings, fluidPicker,
                Blender.empty(), new DensityVolume(SIZE_X, height, SIZE_Z, minX, minY, minZ));
        NoiseChunk cremaNoise = new NoiseChunk(
                randomState, Beardifier.EMPTY, settings, fluidPicker,
                Blender.empty(), new DensityVolume(SIZE_X, height, SIZE_Z, minX, minY, minZ));
        WorldGenerationContext vanillaContext = new WorldGenerationContext(generator, vanilla);
        WorldGenerationContext cremaContext = new WorldGenerationContext(generator, crema);

        long vanillaTime = 0;
        long cremaTime = 0;
        if (order == 0) {
            vanillaTime = timeVanilla(
                    generator, vanilla, mask, randomState, materialRule,
                    vanillaContext, vanillaNoise, biomeFunction);
            cremaTime = timeCrema(
                    crema, mask, randomState, materialRule,
                    cremaContext, cremaNoise, biomeFunction);
        } else {
            cremaTime = timeCrema(
                    crema, mask, randomState, materialRule,
                    cremaContext, cremaNoise, biomeFunction);
            vanillaTime = timeVanilla(
                    generator, vanilla, mask, randomState, materialRule,
                    vanillaContext, vanillaNoise, biomeFunction);
        }
        vanillaNoise.close();
        cremaNoise.close();
        return new long[] {vanillaTime, cremaTime};
    }

    private static long timeVanilla(
            NoiseBasedChunkGenerator generator,
            ProtoChunk chunk,
            CarvingMask mask,
            RandomState randomState,
            MaterialRule materialRule,
            WorldGenerationContext context,
            NoiseChunk noiseChunk,
            Function<BlockPos, Holder<Biome>> biomeFunction) throws Exception {
        long start = System.nanoTime();
        APPLY_CARVING_MASK.invoke(
                generator, chunk, mask, randomState, materialRule,
                context, noiseChunk, biomeFunction, null);
        return System.nanoTime() - start;
    }

    private static long timeCrema(
            ProtoChunk chunk,
            CarvingMask mask,
            RandomState randomState,
            MaterialRule materialRule,
            WorldGenerationContext context,
            NoiseChunk noiseChunk,
            Function<BlockPos, Holder<Biome>> biomeFunction) {
        long start = System.nanoTime();
        if (!JvmCarverFill.apply(
                chunk, mask, randomState, materialRule, context,
                noiseChunk, biomeFunction, null)) {
            throw new AssertionError("JvmCarverFill.apply returned false");
        }
        return System.nanoTime() - start;
    }

    private static CarvingMask buildMask(int minY, int maxY, int columns, int stride) {
        CarvingMask mask = new CarvingMask(minY, maxY);
        for (int x = 0; x < columns; x++) {
            for (int z = 0; z < columns; z++) {
                for (int y = minY; y <= maxY; y += stride) {
                    mask.carve(x, y, z);
                }
            }
        }
        for (int y = 0; y < 3; y++) {
            mask.carve(3, minY + 150 - y, 4);
            mask.carve(4, minY + 150 - y, 4);
        }
        mask.carve(2, minY + 100, 2);
        return mask;
    }

    private static void seedBlocks(ProtoChunk chunk, int minX, int minY, int minZ) {
        BlockState grass = Blocks.GRASS_BLOCK.defaultBlockState();
        BlockState mycelium = Blocks.MYCELIUM.defaultBlockState();
        BlockState dirt = Blocks.DIRT.defaultBlockState();
        BlockState stone = Blocks.STONE.defaultBlockState();
        BlockState bedrock = Blocks.BEDROCK.defaultBlockState();
        int y = minY + 150;
        setBlock(chunk, minX + 3, y, minZ + 4, grass);
        setBlock(chunk, minX + 3, y - 1, minZ + 4, stone);
        setBlock(chunk, minX + 3, y - 2, minZ + 4, stone);
        setBlock(chunk, minX + 3, y - 3, minZ + 4, dirt);
        setBlock(chunk, minX + 4, y, minZ + 4, mycelium);
        setBlock(chunk, minX + 4, y - 1, minZ + 4, stone);
        setBlock(chunk, minX + 4, y - 2, minZ + 4, stone);
        setBlock(chunk, minX + 4, y - 3, minZ + 4, dirt);
        setBlock(chunk, minX + 2, minY + 100, minZ + 2, bedrock);
    }

    private static ProtoChunk newChunk(
            PalettedContainerFactory factory,
            int chunkX,
            int chunkZ,
            int minY,
            int height) {
        return new ProtoChunk(
                new ChunkPos(chunkX, chunkZ),
                UpgradeData.EMPTY,
                LevelHeightAccessor.create(minY, height),
                factory,
                null);
    }

    private static void setBlock(
            ProtoChunk chunk,
            int x,
            int y,
            int z,
            BlockState state) {
        LevelChunkSection section = chunk.getSection(chunk.getSectionIndex(y));
        section.setBlockState(x & 15, y & 15, z & 15, state, false);
    }

    private static double median(double[] values) {
        double[] copy = values.clone();
        Arrays.sort(copy);
        return copy[copy.length / 2];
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
}
