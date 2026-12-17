import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.core.CremaNative;
import io.github.h2sxxa.crema.engine.BiomeNative;

import java.util.Random;

import net.minecraft.core.Holder;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeResolver;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSourceParameterLists;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.densityfunction.SamplerContext;

/**
 * Parity probe for {@code CremaPointBiomeResolver}.
 *
 * <p>Each simulated chunk creates a fresh {@code Climate.Sampler} wrapper and
 * resolver, matching {@code BiomeSource#createUncachedResolver} inside
 * {@code generateCarvers}. Overlapping 17x17 chunk neighborhoods exercise the
 * stable plan key and cross-chunk palette cache; a randomized tail exercises
 * direct-mapped eviction.
 */
public final class BiomeResolverProbe {
    private BiomeResolverProbe() {
    }

    public static void main(String[] args) throws Exception {
        long seed = 20261212L;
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
        RandomState randomState = RandomState.create(
                lookup.lookupOrThrow(Registries.NOISE), seed, settings.value());
        MultiNoiseBiomeSource source = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));

        long queries = 0;
        long mismatches = 0;
        int[] ys = {0, 4, -4, 16};
        for (int chunk = 0; chunk < chunks; chunk++) {
            Climate.Sampler sampler =
                    randomState.createClimateSampler(SamplerContext.EMPTY_UNCACHED);
            BiomeResolver vanilla = source.createResolver(sampler);
            BiomeResolver crema = createCremaResolver(source, sampler);
            int cx = chunk % 4;
            int cz = chunk / 4;
            for (int y : ys) {
                for (int dx = -8; dx <= 8; dx++) {
                    for (int dz = -8; dz <= 8; dz++) {
                        Holder<Biome> expected = vanilla.getNoiseBiome(
                                (cx + dx) * 4, y, (cz + dz) * 4);
                        Holder<Biome> actual = crema.getNoiseBiome(
                                (cx + dx) * 4, y, (cz + dz) * 4);
                        queries++;
                        if (expected != actual) {
                            mismatches++;
                        }
                    }
                }
            }
        }

        Climate.Sampler randomSampler =
                randomState.createClimateSampler(SamplerContext.EMPTY_UNCACHED);
        BiomeResolver randomVanilla = source.createResolver(randomSampler);
        BiomeResolver randomCrema = createCremaResolver(source, randomSampler);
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
            }
        }

        System.out.printf(
                "biome resolver seed=%d chunks=%d queries=%d mismatches=%d%n",
                seed, chunks, queries, mismatches);
        if (mismatches != 0) {
            throw new IllegalStateException("biome resolver parity mismatches: " + mismatches);
        }
    }

    private static void bootstrap() throws Exception {
        ClassLoader loader = BiomeResolverProbe.class.getClassLoader();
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

    private static BiomeResolver createCremaResolver(
            MultiNoiseBiomeSource source, Climate.Sampler sampler) {
        Object resolver = BiomeNative.create_point_biome_resolver_object(source, sampler);
        if (!(resolver instanceof BiomeResolver biomeResolver)) {
            throw new IllegalStateException("Crema point biome resolver unavailable");
        }
        return biomeResolver;
    }
}
