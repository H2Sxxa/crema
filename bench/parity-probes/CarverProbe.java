import io.github.h2sxxa.crema.engine.JvmCarverFill;
import io.github.h2sxxa.crema.core.CremaConfig;

import java.lang.reflect.Method;
import java.util.Collections;
import java.util.Iterator;
import java.util.function.Function;

import com.mojang.serialization.MapCodec;
import it.unimi.dsi.fastutil.shorts.ShortList;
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
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.WorldGenerationContext;
import net.minecraft.world.level.levelgen.blending.Blender;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;
import net.minecraft.world.level.levelgen.material.MaterialRuleContext;
import net.minecraft.world.level.levelgen.material.rule.MaterialRule;
import net.minecraft.world.level.levelgen.material.rule.RuleEvaluator;

/**
 * Headless parity probe for {@code JvmCarverFill#apply}.
 *
 * <p>Builds two identical chunks and the same carved voxels, invokes
 * Minecraft's private {@code NoiseBasedChunkGenerator#applyCarvingMask} on
 * one, and invokes Crema's JVM helper on the other. The probe checks block
 * states, heightmaps, and post-processing marks, including local filter
 * coordinates and the column-wide grass/mycelium state.
 */
public final class CarverProbe {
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

    private CarverProbe() {
    }

    public static void main(String[] args) throws Exception {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        CremaConfig.set_master_enabled(true);
        CremaConfig.set_noise_enabled(true);
        CremaConfig.set_trace_enabled(Boolean.getBoolean("crema.trace"));

        HolderLookup.Provider lookup = VanillaRegistries.createWorldLookup();
        Holder<NoiseGeneratorSettings> settingsHolder = lookup
                .lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD);
        NoiseGeneratorSettings settings = settingsHolder.value();
        RandomState randomState = RandomState.create(
                lookup.lookupOrThrow(Registries.NOISE), 0x5EEDC0DEL, settings);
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
        MaterialRule fixedRule = new FixedMaterialRule();
        Function<BlockPos, Holder<Biome>> biomeFunction = pos -> plains;

        int mismatches = 0;
        mismatches += runCase(
                "unfiltered", factory, generator, randomState, settings, fluidPicker,
                materialRule, biomeFunction, 3, -5, null);
        mismatches += runCase(
                "local-filter", factory, generator, randomState, settings, fluidPicker,
                fixedRule, biomeFunction, -4, 7,
                (x, y, z) -> x < 5 && z < 5 && (y & 1) == 0);

        System.out.println("total mismatches=" + mismatches);
        if (mismatches != 0) {
            throw new AssertionError("JvmCarverFill parity mismatch: " + mismatches);
        }
    }

    private static int runCase(
            String name,
            PalettedContainerFactory factory,
            NoiseBasedChunkGenerator generator,
            RandomState randomState,
            NoiseGeneratorSettings settings,
            Aquifer.FluidPicker fluidPicker,
            MaterialRule materialRule,
            Function<BlockPos, Holder<Biome>> biomeFunction,
            int chunkX,
            int chunkZ,
            CarvingMask.Filter filter) throws Exception {
        NoiseSettings noiseSettings = settings.noiseSettings();
        int minY = noiseSettings.minY();
        int height = noiseSettings.height();
        int minX = chunkX * 16;
        int minZ = chunkZ * 16;

        ProtoChunk vanilla = newChunk(factory, chunkX, chunkZ, minY, height);
        ProtoChunk crema = newChunk(factory, chunkX, chunkZ, minY, height);
        seedBlocks(vanilla, minX, minY, minZ);
        seedBlocks(crema, minX, minY, minZ);
        CarvingMask vanillaMask = buildMask(minY, minY + height - 1, minY);
        CarvingMask cremaMask = buildMask(minY, minY + height - 1, minY);

        DensityVolume vanillaVolume = new DensityVolume(
                SIZE_X, height, SIZE_Z, minX, minY, minZ);
        DensityVolume cremaVolume = new DensityVolume(
                SIZE_X, height, SIZE_Z, minX, minY, minZ);
        NoiseChunk vanillaNoise = new NoiseChunk(
                randomState, Beardifier.EMPTY, settings, fluidPicker,
                Blender.empty(), vanillaVolume);
        NoiseChunk cremaNoise = new NoiseChunk(
                randomState, Beardifier.EMPTY, settings, fluidPicker,
                Blender.empty(), cremaVolume);

        WorldGenerationContext vanillaContext = new WorldGenerationContext(generator, vanilla);
        WorldGenerationContext cremaContext = new WorldGenerationContext(generator, crema);
        APPLY_CARVING_MASK.invoke(
                generator,
                vanilla,
                vanillaMask,
                randomState,
                materialRule,
                vanillaContext,
                vanillaNoise,
                biomeFunction,
                filter);
        boolean applied = JvmCarverFill.apply(
                crema,
                cremaMask,
                randomState,
                materialRule,
                cremaContext,
                cremaNoise,
                biomeFunction,
                filter);
        if (!applied) {
            throw new AssertionError(name + ": JvmCarverFill.apply returned false");
        }

        int mismatches = compareChunks(
                name, vanilla, crema, chunkX, chunkZ, minY, height);
        System.out.printf(
                "%s: blocks=%d postMarks=%d mismatches=%d%n",
                name,
                SIZE_X * SIZE_Z * height,
                countPostMarks(vanilla),
                mismatches);
        vanillaNoise.close();
        cremaNoise.close();
        return mismatches;
    }

    private static CarvingMask buildMask(int minY, int maxY, int baseY) {
        CarvingMask mask = new CarvingMask(minY, maxY);
        for (int x = 0; x < 4; x++) {
            for (int z = 0; z < 4; z++) {
                for (int y = minY; y <= maxY; y += 3) {
                    mask.carve(x, y, z);
                }
            }
        }
        for (int y = 0; y < 3; y++) {
            mask.carve(3, baseY + 150 - y, 4);
        }
        for (int y = 0; y < 3; y++) {
            mask.carve(4, baseY + 150 - y, 4);
        }
        mask.carve(2, baseY + 100, 2);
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

    private static int compareChunks(
            String name,
            ProtoChunk vanilla,
            ProtoChunk crema,
            int chunkX,
            int chunkZ,
            int minY,
            int height) {
        int mismatches = 0;
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        int minX = chunkX * 16;
        int minZ = chunkZ * 16;
        for (int y = minY; y < minY + height; y++) {
            for (int z = minZ; z < minZ + SIZE_Z; z++) {
                for (int x = minX; x < minX + SIZE_X; x++) {
                    pos.set(x, y, z);
                    BlockState expected = vanilla.getBlockState(pos);
                    BlockState actual = crema.getBlockState(pos);
                    if (expected != actual) {
                        if (mismatches < 5) {
                            System.out.printf(
                                    "%s block mismatch at (%d,%d,%d): expected=%s actual=%s%n",
                                    name, x, y, z, expected, actual);
                        }
                        mismatches++;
                    }
                }
            }
        }

        for (Heightmap.Types type : new Heightmap.Types[] {
                Heightmap.Types.OCEAN_FLOOR_WG,
                Heightmap.Types.WORLD_SURFACE_WG
        }) {
            Heightmap expected = vanilla.getOrCreateHeightmapUnprimed(type);
            Heightmap actual = crema.getOrCreateHeightmapUnprimed(type);
            for (int z = minZ; z < minZ + SIZE_Z; z++) {
                for (int x = minX; x < minX + SIZE_X; x++) {
                    int localX = x - minX;
                    int localZ = z - minZ;
                    int expectedY = expected.getFirstAvailable(localX, localZ);
                    int actualY = actual.getFirstAvailable(localX, localZ);
                    if (expectedY != actualY) {
                        if (mismatches < 5) {
                            System.out.printf(
                                    "%s heightmap %s mismatch at (%d,%d): expected=%d actual=%d%n",
                                    name, type, x, z, expectedY, actualY);
                        }
                        mismatches++;
                    }
                }
            }
        }

        ShortList[] expectedPost = vanilla.getPostProcessing();
        ShortList[] actualPost = crema.getPostProcessing();
        if (expectedPost.length != actualPost.length) {
            System.out.printf(
                    "%s post-processing section count mismatch: expected=%d actual=%d%n",
                    name, expectedPost.length, actualPost.length);
            mismatches++;
        } else {
            for (int section = 0; section < expectedPost.length; section++) {
                ShortList expected = expectedPost[section];
                ShortList actual = actualPost[section];
                int expectedSize = expected == null ? 0 : expected.size();
                int actualSize = actual == null ? 0 : actual.size();
                if (expectedSize != actualSize) {
                    System.out.printf(
                            "%s post-processing size mismatch in section %d: expected=%d actual=%d%n",
                            name, section, expectedSize, actualSize);
                    mismatches++;
                    continue;
                }
                for (int i = 0; i < expectedSize; i++) {
                    if (expected.getShort(i) != actual.getShort(i)) {
                        if (mismatches < 5) {
                            System.out.printf(
                                    "%s post-processing mismatch in section %d at %d%n",
                                    name, section, i);
                        }
                        mismatches++;
                    }
                }
            }
        }
        return mismatches;
    }

    private static int countPostMarks(ProtoChunk chunk) {
        int count = 0;
        for (ShortList list : chunk.getPostProcessing()) {
            if (list != null) {
                count += list.size();
            }
        }
        return count;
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

    private static final class FixedMaterialRule implements MaterialRule {
        private static final RuleEvaluator EVALUATOR =
                (x, y, z) -> Blocks.DIAMOND_BLOCK.defaultBlockState();

        @Override
        public RuleEvaluator compile(MaterialRuleContext context) {
            return EVALUATOR;
        }

        @Override
        public MapCodec<? extends MaterialRule> codec() {
            return null;
        }
    }
}
