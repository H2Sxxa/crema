import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.core.CremaNative;
import io.github.h2sxxa.crema.engine.JvmAquiferFill;

import java.util.Collections;
import java.util.Iterator;
import java.util.Random;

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
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.PalettedContainerFactory;
import net.minecraft.world.level.chunk.ProtoChunk;
import net.minecraft.world.level.chunk.Strategy;
import net.minecraft.world.level.chunk.UpgradeData;
import net.minecraft.world.level.levelgen.Heightmap;

/**
 * Headless parity probe for {@code JvmAquiferFill#fill}.
 *
 * <p>Builds two identical {@link ProtoChunk}s, runs a vanilla-equivalent
 * {@code doFill} write loop on one and {@code JvmAquiferFill.fill} on the
 * other, then compares every block state, both heightmaps, and the
 * post-processing marks.
 */
public final class AquiferFillProbe {
    private static final int SIZE_X = 16;
    private static final int SIZE_Z = 16;

    private AquiferFillProbe() {
    }

    public static void main(String[] args) throws Exception {
        CremaNative.on_loader_init("neoforge");
        CremaConfig.set_master_enabled(true);
        CremaConfig.set_noise_enabled(true);
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();

        HolderLookup.Provider lookup = VanillaRegistries.createWorldLookup();
        Holder<Biome> plains = lookup.lookupOrThrow(Registries.BIOME).getOrThrow(Biomes.PLAINS);
        PalettedContainerFactory factory = createFactory(plains);

        System.out.printf(
                "opaque water: ocean=%s surface=%s%n",
                Heightmap.Types.OCEAN_FLOOR_WG.isOpaque().test(Blocks.WATER.defaultBlockState()),
                Heightmap.Types.WORLD_SURFACE_WG.isOpaque().test(Blocks.WATER.defaultBlockState()));

        int totalMismatches = 0;
        totalMismatches += runCase(
                "random-stone", factory, 3, -2, -64, 384, Blocks.STONE.defaultBlockState(), 1L, 0);
        totalMismatches += runCase(
                "primed-water", factory, -4, 5, -64, 384, Blocks.WATER.defaultBlockState(), 2L, 0);
        totalMismatches += runCase(
                "default-air", factory, 0, 0, 0, 256, Blocks.AIR.defaultBlockState(), 3L, 0);
        totalMismatches += runCase(
                "default-cave-air", factory, 1, 1, -32, 320,
                Blocks.CAVE_AIR.defaultBlockState(), 4L, 0);
        totalMismatches += runCase(
                "preseed-heightmap-scan", factory, -2, 3, -64, 384,
                Blocks.STONE.defaultBlockState(), 5L, 1);

        System.out.println("total mismatches=" + totalMismatches);
        if (totalMismatches != 0) {
            throw new AssertionError("JvmAquiferFill parity mismatch: " + totalMismatches);
        }
    }

    private static int runCase(
            String name,
            PalettedContainerFactory factory,
            int chunkX,
            int chunkZ,
            int minY,
            int height,
            BlockState defaultBlock,
            long seed,
            int scenario) {
        int minX = chunkX * 16;
        int minZ = chunkZ * 16;
        ProtoChunk vanilla = newChunk(factory, chunkX, chunkZ, minY, height);
        ProtoChunk crema = newChunk(factory, chunkX, chunkZ, minY, height);

        preseed(vanilla, minX, minY, minZ, height, seed);
        preseed(crema, minX, minY, minZ, height, seed);
        primeHeightmaps(vanilla, minY, height);
        primeHeightmaps(crema, minY, height);

        float[] codes = buildCodes(new Random(seed * 0x9E3779B97F4A7C15L), minY, height);
        if (scenario == 1) {
            applyHeightmapScanScenario(codes, minY, height);
        }
        vanillaFill(vanilla, codes, minX, minY, minZ, defaultBlock);
        boolean filled = JvmAquiferFill.fill(
                crema, codes, minX, minY, minZ, SIZE_X, height, SIZE_Z, defaultBlock);
        if (!filled) {
            throw new AssertionError(name + ": JvmAquiferFill.fill returned false");
        }

        int mismatches = 0;
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        int checkedBlocks = 0;
        for (int y = minY; y < minY + height; y++) {
            for (int z = minZ; z < minZ + SIZE_Z; z++) {
                for (int x = minX; x < minX + SIZE_X; x++) {
                    pos.set(x, y, z);
                    BlockState expected = vanilla.getBlockState(pos);
                    BlockState actual = crema.getBlockState(pos);
                    checkedBlocks++;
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

        Heightmap oceanVanilla =
                vanilla.getOrCreateHeightmapUnprimed(Heightmap.Types.OCEAN_FLOOR_WG);
        Heightmap oceanCrema =
                crema.getOrCreateHeightmapUnprimed(Heightmap.Types.OCEAN_FLOOR_WG);
        Heightmap surfaceVanilla =
                vanilla.getOrCreateHeightmapUnprimed(Heightmap.Types.WORLD_SURFACE_WG);
        Heightmap surfaceCrema =
                crema.getOrCreateHeightmapUnprimed(Heightmap.Types.WORLD_SURFACE_WG);
        for (int z = minZ; z < minZ + SIZE_Z; z++) {
            for (int x = minX; x < minX + SIZE_X; x++) {
                int localX = x - minX;
                int localZ = z - minZ;
                int expectedOcean = oceanVanilla.getFirstAvailable(localX, localZ);
                int actualOcean = oceanCrema.getFirstAvailable(localX, localZ);
                if (expectedOcean != actualOcean) {
                    if (mismatches < 5) {
                        System.out.printf(
                                "%s ocean height mismatch at (%d,%d): expected=%d actual=%d%n",
                                name, x, z, expectedOcean, actualOcean);
                    }
                    mismatches++;
                }
                int expectedSurface = surfaceVanilla.getFirstAvailable(localX, localZ);
                int actualSurface = surfaceCrema.getFirstAvailable(localX, localZ);
                if (expectedSurface != actualSurface) {
                    if (mismatches < 5) {
                        System.out.printf(
                                "%s surface height mismatch at (%d,%d): expected=%d actual=%d%n",
                                name, x, z, expectedSurface, actualSurface);
                    }
                    mismatches++;
                }
            }
        }

        ShortList[] expectedPost = vanilla.getPostProcessing();
        ShortList[] actualPost = crema.getPostProcessing();
        int marks = 0;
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
                marks += expectedSize;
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
                                    "%s post-processing mismatch in section %d at %d: "
                                            + "expected=%d actual=%d%n",
                                    name, section, i,
                                    expected.getShort(i), actual.getShort(i));
                        }
                        mismatches++;
                    }
                }
            }
        }

        System.out.printf(
                "%s: blocks=%d marks=%d mismatches=%d%n",
                name, checkedBlocks, marks, mismatches);
        return mismatches;
    }

    private static void applyHeightmapScanScenario(
            float[] codes,
            int minY,
            int sizeY) {
        int ix = 2;
        int iz = 2;
        int base = minY + Math.min(120, sizeY - 2);
        int baseIndex = (iz * SIZE_X + ix) * sizeY;
        for (int iy = 0; iy < sizeY; iy++) {
            int y = minY + iy;
            int code;
            if (y > base) {
                code = 1;
            } else if (y == base) {
                code = 2;
            } else {
                code = 0;
            }
            codes[baseIndex + iy] = code;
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
            int minY,
            int height) {
        return new ProtoChunk(
                new ChunkPos(chunkX, chunkZ),
                UpgradeData.EMPTY,
                LevelHeightAccessor.create(minY, height),
                factory,
                null);
    }

    private static void preseed(
            ProtoChunk chunk,
            int minX,
            int minY,
            int minZ,
            int height,
            long seed) {
        Random random = new Random(seed ^ 0x5DEECE66DL);
        BlockState stone = Blocks.STONE.defaultBlockState();
        BlockState water = Blocks.WATER.defaultBlockState();
        for (int iz = 0; iz < SIZE_Z; iz++) {
            for (int ix = 0; ix < SIZE_X; ix++) {
                int x = minX + ix;
                int z = minZ + iz;
                for (int y = minY; y < minY + Math.min(96, height); y += 11) {
                    if (random.nextInt(5) == 0) {
                        setBlock(chunk, x, y, z, stone);
                    }
                }
            }
        }
        setBlock(chunk, minX, minY + 40, minZ, stone);
        setBlock(chunk, minX, minY + 10, minZ, stone);
        setBlock(chunk, minX + 2, minY + 20, minZ, water);
    }

    private static void primeHeightmaps(
            ProtoChunk chunk,
            int minY,
            int height) {
        Heightmap ocean = chunk.getOrCreateHeightmapUnprimed(Heightmap.Types.OCEAN_FLOOR_WG);
        Heightmap surface = chunk.getOrCreateHeightmapUnprimed(Heightmap.Types.WORLD_SURFACE_WG);
        BlockState stone = Blocks.STONE.defaultBlockState();
        int base = minY + Math.min(120, height - 2);
        for (int iz = 0; iz < SIZE_Z; iz++) {
            for (int ix = 0; ix < SIZE_X; ix++) {
                if (((ix + iz) & 1) == 0) {
                    ocean.update(ix, base, iz, stone);
                    surface.update(ix, base, iz, stone);
                }
            }
        }
        int top = minY + height - 1;
        ocean.update(0, top - 1, 0, stone);
        ocean.update(1, top - 1, 0, stone);
    }

    private static float[] buildCodes(Random random, int minY, int sizeY) {
        float[] codes = new float[SIZE_X * sizeY * SIZE_Z];
        for (int iz = 0; iz < SIZE_Z; iz++) {
            for (int ix = 0; ix < SIZE_X; ix++) {
                int base = (iz * SIZE_X + ix) * sizeY;
                for (int iy = 0; iy < sizeY; iy++) {
                    int roll = random.nextInt(100);
                    int kind;
                    if (roll < 48) {
                        kind = 0;
                    } else if (roll < 80) {
                        kind = 1;
                    } else if (roll < 95) {
                        kind = 2;
                    } else {
                        kind = 3;
                    }
                    int code = kind | (random.nextBoolean() ? 4 : 0);
                    codes[base + iy] = code;
                }
            }
        }

        int top = minY + sizeY - 1;
        clearColumn(codes, 0, 0, sizeY);
        setCode(codes, 0, 0, top - 1, minY, sizeY, 2 | 4);
        setCode(codes, 0, 0, minY + 30, minY, sizeY, 2 | 4);

        clearColumn(codes, 1, 0, sizeY);
        setCode(codes, 1, 0, top - 1, minY, sizeY, 3 | 4);

        clearColumn(codes, 2, 0, sizeY);
        setCode(codes, 2, 0, top, minY, sizeY, 2);
        setCode(codes, 2, 0, top - 1, minY, sizeY, 0 | 4);

        clearColumn(codes, 3, 0, sizeY);
        for (int y = minY + 5; y < minY + sizeY; y += 17) {
            setCode(codes, 3, 0, y, minY, sizeY, 0 | 4);
        }
        return codes;
    }

    private static void clearColumn(float[] codes, int ix, int iz, int sizeY) {
        int base = (iz * SIZE_X + ix) * sizeY;
        for (int iy = 0; iy < sizeY; iy++) {
            codes[base + iy] = 1;
        }
    }

    private static void setCode(
            float[] codes,
            int ix,
            int iz,
            int y,
            int minY,
            int sizeY,
            int code) {
        int iy = y - minY;
        if (iy < 0 || iy >= sizeY) {
            throw new IllegalArgumentException(
                    "y=" + y + " outside [" + minY + "," + (minY + sizeY) + ")");
        }
        int base = (iz * SIZE_X + ix) * sizeY;
        codes[base + iy] = code;
    }

    private static void vanillaFill(
            ProtoChunk chunk,
            float[] codes,
            int minX,
            int minY,
            int minZ,
            BlockState defaultBlock) {
        Heightmap ocean = chunk.getOrCreateHeightmapUnprimed(Heightmap.Types.OCEAN_FLOOR_WG);
        Heightmap surface = chunk.getOrCreateHeightmapUnprimed(Heightmap.Types.WORLD_SURFACE_WG);
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState water = Blocks.WATER.defaultBlockState();
        BlockState lava = Blocks.LAVA.defaultBlockState();
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        int sizeY = chunk.getHeight();
        for (int iz = 0; iz < SIZE_Z; iz++) {
            int z = minZ + iz;
            for (int ix = 0; ix < SIZE_X; ix++) {
                int x = minX + ix;
                int base = (iz * SIZE_X + ix) * sizeY;
                for (int iy = sizeY - 1; iy >= 0; iy--) {
                    int y = minY + iy;
                    int code = (int) codes[base + iy];
                    int kind = code & 3;
                    BlockState state = defaultBlock;
                    if (kind == 1) {
                        state = air;
                    } else if (kind == 2) {
                        state = water;
                    } else if (kind == 3) {
                        state = lava;
                    }
                    if (state == air) {
                        continue;
                    }
                    LevelChunkSection section = chunk.getSection(chunk.getSectionIndex(y));
                    section.setBlockState(x & 15, y & 15, z & 15, state, false);
                    ocean.update(ix, y, iz, state);
                    surface.update(ix, y, iz, state);
                    if ((code & 4) != 0 && !state.getFluidState().isEmpty()) {
                        pos.set(x, y, z);
                        chunk.markPosForPostProcessing(pos);
                    }
                }
            }
        }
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
}
