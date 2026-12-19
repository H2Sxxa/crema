import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.core.CremaNative;
import io.github.h2sxxa.crema.engine.BiomeNative;

import java.util.Random;

import net.minecraft.core.Holder;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeManager;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSourceParameterLists;
import net.minecraft.world.level.biome.NoiseBiomeResolver;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.densityfunction.SamplerContext;

/**
 * Parity probe for MC 26.4's split {@code NoiseBiomeResolver} API.
 *
 * <p>Validates the point resolver, coarse chunk resolver, and the zoomed
 * {@code BiomeManager} selection against the vanilla implementations.
 */
public final class BiomeResolver264Probe {
    private BiomeResolver264Probe() {
    }

    public static void main(String[] args) throws Exception {
        long seed = 20261219L;
        int chunks = 12;
        int randomSamples = 3000;
        for (String arg : args) {
            if (arg.startsWith("--seed=")) {
                seed = Long.parseLong(arg.substring("--seed=".length()));
            } else if (arg.startsWith("--chunks=")) {
                chunks = Integer.parseInt(arg.substring("--chunks=".length()));
            } else if (arg.startsWith("--random=")) {
                randomSamples = Integer.parseInt(arg.substring("--random=".length()));
            }
        }
        bootstrap();

        HolderLookup.Provider lookup = VanillaRegistries.createWorldLookup();
        Holder<NoiseGeneratorSettings> settings = lookup
                .lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD);
        RandomState randomState = RandomState.createForTesting(
                lookup.lookupOrThrow(Registries.NOISE), seed, settings.value());
        MultiNoiseBiomeSource source = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        long queries = 0;
        long mismatches = 0;
        long pointMismatches = 0;
        long chunkMismatches = 0;
        long zoomMismatches = 0;
        long randomMismatches = 0;
        int[] ys = {0, 4, -4, 16};
        for (int chunk = 0; chunk < chunks; chunk++) {
            Climate.Sampler sampler =
                    randomState.createClimateSampler(SamplerContext.EMPTY_UNCACHED);
            NoiseBiomeResolver vanilla = source.createResolver(sampler);
            NoiseBiomeResolver crema = createCremaPointResolver(source, sampler);
            int cx = chunk % 4;
            int cz = chunk / 4;
            for (int y : ys) {
                for (int dx = -8; dx <= 8; dx++) {
                    for (int dz = -8; dz <= 8; dz++) {
                        int x = (cx + dx) * 4;
                        int z = (cz + dz) * 4;
                        Holder<Biome> expected = vanilla.getNoiseBiome(x, y, z);
                        Holder<Biome> actual = crema.getNoiseBiome(x, y, z);
                        queries++;
                        if (expected != actual) {
                            mismatches++;
                            pointMismatches++;
                            if (pointMismatches <= 3) {
                                System.out.printf(
                                        "point mismatch x=%d y=%d z=%d expected=%s actual=%s%n",
                                        x, y, z, expected, actual);
                            }
                        }
                    }
                }
            }
        }

        int[][] regions = {
                {-4, -2, 3, 4, 5, 3},
                {0, 0, 0, 1, 1, 1},
                {7, -4, -6, 3, 8, 4},
        };
        for (int[] region : regions) {
            Climate.Sampler sampler =
                    randomState.createClimateSampler(SamplerContext.EMPTY_UNCACHED);
            NoiseBiomeResolver vanilla = source.createResolverForChunk(
                    sampler, region[0], region[1], region[2],
                    region[3], region[4], region[5]);
            NoiseBiomeResolver crema = createCremaChunkResolver(
                    source, sampler, region[0], region[1], region[2],
                    region[3], region[4], region[5]);
            for (int y = region[1]; y < region[1] + region[4]; y++) {
                for (int x = region[0]; x < region[0] + region[3]; x++) {
                    for (int z = region[2]; z < region[2] + region[5]; z++) {
                        Holder<Biome> expected = vanilla.getNoiseBiome(x, y, z);
                        Holder<Biome> actual = crema.getNoiseBiome(x, y, z);
                        queries++;
                        if (expected != actual) {
                            mismatches++;
                            chunkMismatches++;
                            if (chunkMismatches <= 3) {
                                System.out.printf(
                                        "chunk mismatch x=%d y=%d z=%d expected=%s actual=%s%n",
                                        x, y, z, expected, actual);
                            }
                        }
                    }
                }
            }
        }

        for (int chunk = 0; chunk < chunks; chunk++) {
            Climate.Sampler sampler =
                    randomState.createClimateSampler(SamplerContext.EMPTY_UNCACHED);
            BiomeManager vanilla = new BiomeManager(source.createResolver(sampler), seed);
            BiomeManager crema = new BiomeManager(createCremaPointResolver(source, sampler), seed);
            int cx = chunk % 4;
            int cz = chunk / 4;
            for (int dy = -8; dy <= 32; dy += 8) {
                for (int dx = -48; dx <= 48; dx += 5) {
                    for (int dz = -48; dz <= 48; dz += 5) {
                        int x = cx * 16 + dx;
                        int y = dy;
                        int z = cz * 16 + dz;
                        Holder<Biome> expected = vanilla.getBiome(x, y, z);
                        Holder<Biome> actual = crema.getBiome(x, y, z);
                        queries++;
                        if (expected != actual) {
                            mismatches++;
                            zoomMismatches++;
                            if (zoomMismatches <= 3) {
                                System.out.printf(
                                        "zoom mismatch x=%d y=%d z=%d expected=%s actual=%s%n",
                                        x, y, z, expected, actual);
                            }
                        }
                    }
                }
            }
        }

        Climate.Sampler randomSampler =
                randomState.createClimateSampler(SamplerContext.EMPTY_UNCACHED);
        NoiseBiomeResolver randomVanilla = source.createResolver(randomSampler);
        NoiseBiomeResolver randomCrema = createCremaPointResolver(source, randomSampler);
        Random random = new Random(seed);
        for (int i = 0; i < randomSamples; i++) {
            int x = (random.nextInt(400) - 200) * 4;
            int z = (random.nextInt(400) - 200) * 4;
            int y = random.nextInt(33) - 16;
            Holder<Biome> expected = randomVanilla.getNoiseBiome(x, y, z);
            Holder<Biome> actual = randomCrema.getNoiseBiome(x, y, z);
            queries++;
            if (expected != actual) {
                mismatches++;
                randomMismatches++;
                if (randomMismatches <= 3) {
                    System.out.printf(
                            "random mismatch x=%d y=%d z=%d expected=%s actual=%s%n",
                            x, y, z, expected, actual);
                }
            }
        }

        System.out.printf(
                "biome resolver 26.4 seed=%d chunks=%d queries=%d mismatches=%d "
                        + "(point=%d chunk=%d zoom=%d random=%d)%n",
                seed, chunks, queries, mismatches,
                pointMismatches, chunkMismatches, zoomMismatches, randomMismatches);
        if (mismatches != 0) {
            throw new IllegalStateException("biome resolver 26.4 parity mismatches: " + mismatches);
        }
    }

    private static void bootstrap() throws Exception {
        ClassLoader loader = BiomeResolver264Probe.class.getClassLoader();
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
    }

    private static NoiseBiomeResolver createCremaPointResolver(
            MultiNoiseBiomeSource source, Climate.Sampler sampler) {
        Object resolver = BiomeNative.create_point_biome_resolver_object(source, sampler);
        if (!(resolver instanceof NoiseBiomeResolver noiseBiomeResolver)) {
            throw new IllegalStateException("Crema 26.4 point biome resolver unavailable");
        }
        return noiseBiomeResolver;
    }

    private static NoiseBiomeResolver createCremaChunkResolver(
            MultiNoiseBiomeSource source,
            Climate.Sampler sampler,
            int minX,
            int minY,
            int minZ,
            int sizeX,
            int sizeY,
            int sizeZ) {
        Object resolver = BiomeNative.create_chunk_biome_resolver_object(
                source, sampler, minX, minY, minZ, sizeX, sizeY, sizeZ);
        if (!(resolver instanceof NoiseBiomeResolver noiseBiomeResolver)) {
            throw new IllegalStateException("Crema 26.4 chunk biome resolver unavailable");
        }
        return noiseBiomeResolver;
    }
}
