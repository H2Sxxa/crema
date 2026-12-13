import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.core.CremaNative;
import io.github.h2sxxa.crema.engine.NoiseNative;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import net.minecraft.core.HolderLookup;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.Beardifier;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseRouter;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.blending.Blender;
import net.minecraft.world.level.levelgen.densityfunction.DensityFunction;
import net.minecraft.world.level.levelgen.densityfunction.DensitySampler;
import net.minecraft.world.level.levelgen.densityfunction.DensitySamplerSet;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;

/**
 * Parity probe for the pointwise {@code DensitySampler#sampleValue} native path
 * used by aquifer noise, surface level and material-rule density queries.
 */
public final class PointSampleProbe {
    private static final Method CREATE_FLUID_PICKER;

    static {
        try {
            CREATE_FLUID_PICKER = NoiseGeneratorSettings.class
                    .getClassLoader()
                    .loadClass("net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator")
                    .getDeclaredMethod("createFluidPicker", NoiseGeneratorSettings.class);
            CREATE_FLUID_PICKER.setAccessible(true);
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    public static void main(String[] args) throws Exception {
        long seed = 20261212L;
        int samples = 512;
        for (String arg : args) {
            if (arg.startsWith("--seed=")) {
                seed = Long.parseLong(arg.substring("--seed=".length()));
            } else if (arg.startsWith("--samples=")) {
                samples = Integer.parseInt(arg.substring("--samples=".length()));
            }
        }
        bootstrap();

        HolderLookup.Provider lookup = VanillaRegistries.createWorldLookup();
        NoiseGeneratorSettings settings = lookup
                .lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD)
                .value();
        RandomState randomState = RandomState.create(
                lookup.lookupOrThrow(Registries.NOISE), seed, settings);
        Aquifer.FluidPicker fluidPicker =
                (Aquifer.FluidPicker) CREATE_FLUID_PICKER.invoke(null, settings);
        DensityVolume rawVolume = new DensityVolume(
                16, settings.noiseSettings().height(), 16, 0, settings.noiseSettings().minY(), 0);
        NoiseChunk noiseChunk = new NoiseChunk(
                randomState, Beardifier.EMPTY, settings, fluidPicker,
                Blender.empty(), rawVolume);
        DensitySamplerSet samplers = noiseChunk.cachingSamplers();
        NoiseRouter router = settings.noiseRouter();

        List<Case> cases = new ArrayList<>();
        cases.add(new Case("temperature", samplers.get(router.temperature())));
        cases.add(new Case("vegetation", samplers.get(router.vegetation())));
        cases.add(new Case("continents", samplers.get(router.continents())));
        cases.add(new Case("erosion", samplers.get(router.erosion())));
        cases.add(new Case("depth", samplers.get(router.depth())));
        cases.add(new Case("ridges", samplers.get(router.ridges())));
        cases.add(new Case("chunkSurfaceLevel", samplers.get(router.chunkSurfaceLevel())));
        addAquiferBounds(noiseChunk.aquifer(), cases);

        Random random = new Random(seed);
        int failures = 0;
        for (Case testCase : cases) {
            int evaluated = 0;
            int fallbacks = 0;
            int mismatches = 0;
            float maxDiff = 0.0f;
            float worstJava = 0.0f;
            float worstNative = 0.0f;
            float firstJava = 0.0f;
            float firstNative = 0.0f;
            float minJava = Float.POSITIVE_INFINITY;
            float maxJava = Float.NEGATIVE_INFINITY;
            int worstX = 0;
            int worstY = 0;
            int worstZ = 0;
            for (int i = 0; i < samples; i++) {
                int x = random.nextInt(64) - 32;
                int z = random.nextInt(64) - 32;
                int y = random.nextInt(384) - 64;
                float javaValue = testCase.bound.sampleValue(x, y, z);
                float nativeValue = NoiseNative.eval_density_sampler_point(
                        testCase.bound.sampler(), testCase.bound.context(), x, y, z);
                if (Float.isNaN(nativeValue)) {
                    fallbacks++;
                    continue;
                }
                if (evaluated == 0) {
                    firstJava = javaValue;
                    firstNative = nativeValue;
                }
                evaluated++;
                minJava = Math.min(minJava, javaValue);
                maxJava = Math.max(maxJava, javaValue);
                float diff = Math.abs(javaValue - nativeValue);
                if (diff > maxDiff || Float.isNaN(diff)) {
                    maxDiff = diff;
                    worstJava = javaValue;
                    worstNative = nativeValue;
                    worstX = x;
                    worstY = y;
                    worstZ = z;
                }
                boolean mismatch = Float.isNaN(javaValue)
                        ? !Float.isNaN(nativeValue)
                        : diff > Math.max(1.0e-5f, Math.abs(javaValue) * 1.0e-5f);
                if (mismatch) {
                    mismatches++;
                }
            }
            failures += mismatches;
            System.out.printf(
                    "%-20s evaluated=%4d fallback=%3d mismatch=%3d maxDiff=%.3e "
                            + "range=[%.4g,%.4g] first=(%.9g,%.9g) "
                            + "worst=(%d,%d,%d) java=%.9g native=%.9g%n",
                    testCase.name, evaluated, fallbacks, mismatches, maxDiff,
                    minJava, maxJava, firstJava, firstNative,
                    worstX, worstY, worstZ, worstJava, worstNative);
        }
        if (failures != 0) {
            throw new IllegalStateException("point sample parity mismatches: " + failures);
        }
    }

    private static void addAquiferBounds(Aquifer aquifer, List<Case> cases) throws Exception {
        String[] fields = {
            "barrierNoise",
            "fluidLevelFloodednessNoise",
            "fluidLevelSpreadNoise",
            "lavaNoise",
            "exclusion",
            "surfaceLevel",
        };
        for (String name : fields) {
            Field field = aquifer.getClass().getDeclaredField(name);
            field.setAccessible(true);
            Object value = field.get(aquifer);
            if (value instanceof DensitySampler.Bound bound) {
                cases.add(new Case("aquifer." + name, bound));
            }
        }
    }

    private static void bootstrap() throws Exception {
        ClassLoader loader = PointSampleProbe.class.getClassLoader();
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

    private static final class Case {
        final String name;
        final DensitySampler.Bound bound;

        Case(String name, DensitySampler.Bound bound) {
            this.name = name;
            this.bound = bound;
        }
    }
}
