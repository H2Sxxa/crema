import java.lang.reflect.Method;
import java.util.Collections;
import java.util.Iterator;
import java.util.Set;

import net.minecraft.core.Holder;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.IdMap;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.util.context.ContextMap;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.LevelHeightAccessor;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.Biomes;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.CarvingMask;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.PalettedContainerFactory;
import net.minecraft.world.level.chunk.ProtoChunk;
import net.minecraft.world.level.chunk.Strategy;
import net.minecraft.world.level.chunk.UpgradeData;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.Beardifier;
import net.minecraft.world.level.levelgen.ChunkTerrainBuilder;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;
import net.minecraft.world.level.levelgen.densityfunction.DensitySamplerSet;

/**
 * Parity probe for the Minecraft 26.4 {@code ChunkTerrainBuilder} path.
 *
 * <p>It exercises the real {@code NoiseChunk#prepareColumn} and
 * {@code ChunkTerrainBuilder#fillChunk} implementation. The stable checksum
 * can be compared between the vanilla JAR and a Crema-patched JAR.
 */
public final class ChunkTerrainBuilder264Probe {
    private static final Method CREATE_FLUID_PICKER;

    static {
        try {
            CREATE_FLUID_PICKER = NoiseBasedChunkGenerator.class
                    .getDeclaredMethod("createFluidPicker", NoiseGeneratorSettings.class);
            CREATE_FLUID_PICKER.setAccessible(true);
        } catch (ReflectiveOperationException error) {
            throw new ExceptionInInitializerError(error);
        }
    }

    private ChunkTerrainBuilder264Probe() {
    }

    public static void main(String[] args) throws Exception {
        long seed = 20261219L;
        int chunks = 4;
        int rounds = 1;
        int warmup = 0;
        boolean carve = false;
        boolean crema = false;
        for (String arg : args) {
            if (arg.startsWith("--seed=")) {
                seed = Long.parseLong(arg.substring("--seed=".length()));
            } else if (arg.startsWith("--chunks=")) {
                chunks = Integer.parseInt(arg.substring("--chunks=".length()));
            } else if (arg.startsWith("--rounds=")) {
                rounds = Integer.parseInt(arg.substring("--rounds=".length()));
            } else if (arg.startsWith("--warmup=")) {
                warmup = Integer.parseInt(arg.substring("--warmup=".length()));
            } else if (arg.equals("--carve")) {
                carve = true;
            } else if (arg.equals("--crema")) {
                crema = true;
            }
        }
        bootstrap();
        if (crema) {
            bootstrapCrema();
        }

        HolderLookup.Provider lookup = VanillaRegistries.createWorldLookup();
        Holder<NoiseGeneratorSettings> settingsHolder = lookup
                .lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD);
        NoiseGeneratorSettings settings = settingsHolder.value();
        RandomState randomState = RandomState.createForTesting(
                lookup.lookupOrThrow(Registries.NOISE), seed, settings);
        Aquifer.FluidPicker fluidPicker =
                (Aquifer.FluidPicker) CREATE_FLUID_PICKER.invoke(null, settings);
        ContextMap context = ContextMap.builder()
                .set(Beardifier.CONTEXT_KEY, Beardifier.EMPTY)
                .build();
        Holder<Biome> plains = lookup.lookupOrThrow(Registries.BIOME)
                .getOrThrow(Biomes.PLAINS);
        PalettedContainerFactory factory = createFactory(plains);

        int height = settings.noiseSettings().height();
        int minY = settings.noiseSettings().minY();
        long checksum = 0;
        long nonAir = 0;
        long postProcessing = 0;
        long fillNanos = 0;
        for (int round = -warmup; round < rounds; round++) {
            for (int chunkIndex = 0; chunkIndex < chunks; chunkIndex++) {
                int chunkX = chunkIndex % 4;
                int chunkZ = chunkIndex / 4;
                DensityVolume volume = new DensityVolume(
                        16, height, 16,
                        chunkX * 16, minY, chunkZ * 16,
                        1, 1, 1);
                NoiseChunk noiseChunk = new NoiseChunk(
                        randomState,
                        volume,
                        context,
                        settings.noiseRouter().finalDensity(),
                        settings.aquifers().orElse(null),
                        fluidPicker);
                ProtoChunk chunk = new ProtoChunk(
                        new ChunkPos(chunkX, chunkZ),
                        UpgradeData.EMPTY,
                        LevelHeightAccessor.create(minY, height),
                        factory,
                        null);
                chunk.fillNoiseBiomesFromNoise(factory, (x, y, z) -> plains);
                chunk.setPersistedStatus(ChunkStatus.BIOMES);
                DensitySamplerSet samplers = noiseChunk.cachingSamplers();
                ChunkTerrainBuilder builder = new ChunkTerrainBuilder(
                        randomState,
                        samplers,
                        noiseChunk.volumeWithBlocks(),
                        settings.materialRule().value(),
                        chunk,
                        Set.of(plains));
                CarvingMask mask = carve ? denseMask(minY, height) : null;
                long start = System.nanoTime();
                builder.fillChunk(chunk, noiseChunk, mask);
                fillNanos += System.nanoTime() - start;
                if (round >= 0) {
                    long chunkHash = chunkChecksum(chunk);
                    checksum ^= chunkHash + 0x9e3779b97f4a7c15L + (checksum << 6) + (checksum >>> 2);
                    nonAir += nonAirCount(chunk);
                    postProcessing += postProcessingCount(chunk);
                }
                noiseChunk.close();
            }
        }

        System.out.printf(
                "chunk terrain 26.4 seed=%d chunks=%d rounds=%d checksum=%016x "
                        + "nonAir=%d post=%d fillMs=%.3f%n",
                seed, chunks, rounds, checksum, nonAir, postProcessing,
                fillNanos / 1_000_000.0);
    }

    private static long chunkChecksum(ChunkAccess chunk) {
        long checksum = 0xcbf29ce484222325L;
        for (LevelChunkSection section : chunk.getSections()) {
            for (int y = 0; y < 16; y++) {
                for (int z = 0; z < 16; z++) {
                    for (int x = 0; x < 16; x++) {
                        BlockState state = section.getBlockState(x, y, z);
                        int id = Block.BLOCK_STATE_REGISTRY.getId(state);
                        checksum ^= id;
                        checksum *= 0x100000001b3L;
                    }
                }
            }
        }
        return checksum;
    }

    private static long nonAirCount(ChunkAccess chunk) {
        long count = 0;
        for (LevelChunkSection section : chunk.getSections()) {
            for (int y = 0; y < 16; y++) {
                for (int z = 0; z < 16; z++) {
                    for (int x = 0; x < 16; x++) {
                        if (!section.getBlockState(x, y, z).isAir()) {
                            count++;
                        }
                    }
                }
            }
        }
        return count;
    }

    private static long postProcessingCount(ChunkAccess chunk) {
        long count = 0;
        for (var list : chunk.getPostProcessing()) {
            if (list != null) {
                count += list.size();
            }
        }
        return count;
    }

    private static CarvingMask denseMask(int minY, int height) {
        CarvingMask mask = new CarvingMask(minY, minY + height - 1);
        int top = Math.min(height, 128);
        for (int y = 0; y < top; y += 3) {
            for (int z = 0; z < 16; z += 2) {
                for (int x = 0; x < 16; x += 2) {
                    mask.carve(x, minY + y, z);
                }
            }
        }
        return mask;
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
        Strategy<Holder<Biome>> noiseBiomeStrategy =
                Strategy.createForNoiseBiomes(biomeIds);
        Strategy<Holder<Biome>> biomeStrategy = Strategy.createForBiomes(biomeIds);
        return new PalettedContainerFactory(
                blockStrategy,
                Blocks.AIR.defaultBlockState(),
                null,
                plains,
                noiseBiomeStrategy,
                null,
                biomeStrategy,
                null);
    }

    private static void bootstrap() throws Exception {
        ClassLoader loader = ChunkTerrainBuilder264Probe.class.getClassLoader();
        Class.forName("net.minecraft.SharedConstants", true, loader)
                .getMethod("tryDetectVersion")
                .invoke(null);
        Class.forName("net.minecraft.server.Bootstrap", true, loader)
                .getMethod("bootStrap")
                .invoke(null);
    }

    private static void bootstrapCrema() throws Exception {
        Class<?> nativeClass = Class.forName("io.github.h2sxxa.crema.core.CremaNative");
        nativeClass.getMethod("on_loader_init", String.class).invoke(null, "neoforge");
        Class<?> configClass = Class.forName("io.github.h2sxxa.crema.core.CremaConfig");
        configClass.getMethod("set_master_enabled", boolean.class).invoke(null, true);
        configClass.getMethod("set_noise_enabled", boolean.class).invoke(null, true);
        configClass.getMethod("set_trace_enabled", boolean.class)
                .invoke(null, Boolean.getBoolean("crema.trace"));
    }
}
