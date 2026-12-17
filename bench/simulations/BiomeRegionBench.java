import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.core.CremaNative;
import io.github.h2sxxa.crema.engine.BiomeNative;
import io.github.h2sxxa.crema.engine.BiomeQuartCache;

import net.minecraft.core.Holder;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.world.level.biome.BiomeManager;
import net.minecraft.world.level.biome.BiomeResolver;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.biome.MultiNoiseBiomeSourceParameterLists;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.densityfunction.SamplerContext;

/** Measures dense biome-region construction versus reuse by prepared plan and bounds. */
public final class BiomeRegionBench {
    private BiomeRegionBench() {
    }

    public static void main(String[] args) throws Exception {
        bootstrap();
        HolderLookup.Provider lookup = VanillaRegistries.createWorldLookup();
        Holder<NoiseGeneratorSettings> settings = lookup
                .lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD);
        long seed = 20261212L;
        RandomState randomState = RandomState.create(
                lookup.lookupOrThrow(Registries.NOISE), seed, settings.value());
        MultiNoiseBiomeSource source = MultiNoiseBiomeSource.createFromPreset(
                lookup.lookupOrThrow(Registries.MULTI_NOISE_BIOME_SOURCE_PARAMETER_LIST)
                        .getOrThrow(MultiNoiseBiomeSourceParameterLists.OVERWORLD));
        Climate.Sampler sampler =
                randomState.createClimateSampler(SamplerContext.EMPTY_UNCACHED);
        BiomeResolver resolver = (BiomeResolver)
                BiomeNative.create_point_biome_resolver_object(source, sampler);
        BiomeQuartCache cache = (BiomeQuartCache) BiomeQuartCache.create();
        long zoomSeed = BiomeManager.obfuscateSeed(seed);

        for (int i = 0; i < 20; i++) {
            cache.prepare_region(resolver, zoomSeed, i * 64, 0, -32, 6, 128, 6);
        }
        long missStart = System.nanoTime();
        for (int i = 0; i < 200; i++) {
            cache.prepare_region(resolver, zoomSeed, i * 64, 0, -32, 6, 128, 6);
        }
        long missEnd = System.nanoTime();
        cache.prepare_region(resolver, zoomSeed, 9999, 0, -32, 6, 128, 6);
        long hitStart = System.nanoTime();
        for (int i = 0; i < 2000; i++) {
            cache.prepare_region(resolver, zoomSeed, 9999, 0, -32, 6, 128, 6);
        }
        long hitEnd = System.nanoTime();
        double missMs = (missEnd - missStart) / 1_000_000.0 / 200;
        double hitMs = (hitEnd - hitStart) / 1_000_000.0 / 2000;
        System.out.printf(
                "region prepare: miss=%.4f ms hit=%.4f ms speedup=%.1fx%n",
                missMs, hitMs, missMs / hitMs);
    }

    private static void bootstrap() throws Exception {
        ClassLoader loader = BiomeRegionBench.class.getClassLoader();
        Class.forName("net.minecraft.SharedConstants", true, loader)
                .getMethod("tryDetectVersion").invoke(null);
        Class.forName("net.minecraft.server.Bootstrap", true, loader)
                .getMethod("bootStrap").invoke(null);
        CremaNative.on_loader_init("neoforge");
        CremaConfig.set_master_enabled(true);
        CremaConfig.set_noise_enabled(true);
        CremaConfig.set_biome_enabled(true);
        CremaConfig.set_trace_enabled(false);
    }
}
