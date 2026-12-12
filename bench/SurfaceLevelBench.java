import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.core.CremaNative;
import io.github.h2sxxa.crema.engine.NoiseNative;

import java.lang.reflect.Field;
import java.lang.reflect.Method;

import net.minecraft.core.HolderLookup;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.Beardifier;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.blending.Blender;
import net.minecraft.world.level.levelgen.densityfunction.DensityBuffer;
import net.minecraft.world.level.levelgen.densityfunction.DensitySampler;
import net.minecraft.world.level.levelgen.densityfunction.DensitySamplerSet;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;
import net.minecraft.world.level.levelgen.synth.NormalNoise;

/**
 * Headless parity and latency check for the real {@code chunk_surface_level}
 * sampler, which drives {@code FindTopSurface} during material evaluation.
 */
public final class SurfaceLevelBench {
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

    public static void main(String[] args) throws Exception {
        long seed = 20261212L;
        int chunks = 4;
        int rounds = 7;
        int warmup = 20;
        int size = 16;
        for (String arg : args) {
            if (arg.startsWith("--seed=")) {
                seed = Long.parseLong(arg.substring("--seed=".length()));
            } else if (arg.startsWith("--chunks=")) {
                chunks = Integer.parseInt(arg.substring("--chunks=".length()));
            } else if (arg.startsWith("--rounds=")) {
                rounds = Integer.parseInt(arg.substring("--rounds=".length()));
            } else if (arg.startsWith("--warmup=")) {
                warmup = Integer.parseInt(arg.substring("--warmup=".length()));
            } else if (arg.startsWith("--size=")) {
                size = Integer.parseInt(arg.substring("--size=".length()));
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
        NoiseSettings noiseSettings = settings.noiseSettings();

        DensityVolume rawVolume = new DensityVolume(
                16, noiseSettings.height(), 16, 0, noiseSettings.minY(), 0);
        NoiseChunk noiseChunk = new NoiseChunk(
                randomState, Beardifier.EMPTY, settings, fluidPicker,
                Blender.empty(), rawVolume);
        DensitySamplerSet samplers = noiseChunk.cachingSamplers();
        DensitySampler.Bound bound = samplers.get(settings.noiseRouter().chunkSurfaceLevel());

        DensityVolume volume = new DensityVolume(size, 1, size, 0, 0, 0);
        DensityBuffer javaBuffer = DensityBuffer.createUnpooled(volume.size());
        DensityBuffer nativeBuffer = DensityBuffer.createUnpooled(volume.size());
        float[] javaValues = (float[]) BUFFER_VALUES.get(javaBuffer);
        float[] nativeValues = (float[]) BUFFER_VALUES.get(nativeBuffer);

        int slot = NoiseNative.register_density_dag_object(
                bound.sampler(), volume.sizeX(), volume.sizeY(), volume.sizeZ());
        boolean boundNative = slot == -3;
        if (slot < 0 && !boundNative) {
            throw new IllegalStateException("native DAG rejected: " + slot);
        }

        bound.sampleVolume(javaBuffer, volume);
        boolean ok = boundNative
                ? NoiseNative.eval_bound_density_dag_object(bound, nativeBuffer, volume)
                : NoiseNative.eval_density_dag_raw(
                        slot, nativeValues,
                        volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                        volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                        volume.stepBlockX(), volume.stepBlockY(), volume.stepBlockZ());
        if (!ok) {
            throw new IllegalStateException("native evaluation failed");
        }
        float maxDiff = 0.0f;
        for (int i = 0; i < javaValues.length; i++) {
            maxDiff = Math.max(maxDiff, Math.abs(javaValues[i] - nativeValues[i]));
        }
        System.out.printf("parity: size=%d maxDiff=%.3e boundNative=%s%n",
                javaValues.length, maxDiff, boundNative);
        if (maxDiff > 1e-4f) {
            throw new IllegalStateException("parity mismatch");
        }

        long sink = 0;
        for (int i = 0; i < warmup; i++) {
            bound.sampleVolume(javaBuffer, volume);
            sink += Float.floatToIntBits(javaValues[0]);
            if (boundNative) {
                NoiseNative.eval_bound_density_dag_object(bound, nativeBuffer, volume);
            } else {
                NoiseNative.eval_density_dag_raw(
                        slot, nativeValues,
                        volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                        volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                        volume.stepBlockX(), volume.stepBlockY(), volume.stepBlockZ());
            }
            sink += Float.floatToIntBits(nativeValues[0]);
        }

        double[] javaTimes = new double[rounds];
        double[] nativeTimes = new double[rounds];
        for (int round = 0; round < rounds; round++) {
            for (int chunk = 0; chunk < chunks; chunk++) {
                long start = System.nanoTime();
                bound.sampleVolume(javaBuffer, volume);
                javaTimes[round] += (System.nanoTime() - start) / 1_000_000.0;
                sink += Float.floatToIntBits(javaValues[0]);

                start = System.nanoTime();
                if (boundNative) {
                    NoiseNative.eval_bound_density_dag_object(bound, nativeBuffer, volume);
                } else {
                    NoiseNative.eval_density_dag_raw(
                            slot, nativeValues,
                            volume.sizeX(), volume.sizeY(), volume.sizeZ(),
                            volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                            volume.stepBlockX(), volume.stepBlockY(), volume.stepBlockZ());
                }
                nativeTimes[round] += (System.nanoTime() - start) / 1_000_000.0;
                sink += Float.floatToIntBits(nativeValues[0]);
            }
        }
        java.util.Arrays.sort(javaTimes);
        java.util.Arrays.sort(nativeTimes);
        double javaMedian = javaTimes[rounds / 2] / chunks;
        double nativeMedian = nativeTimes[rounds / 2] / chunks;
        System.out.printf(
                "chunk_surface_level: java %.4f ms  native %.4f ms  speedup %.3fx  (sink=%d)%n",
                javaMedian, nativeMedian, javaMedian / nativeMedian, sink);
    }

    private static void bootstrap() throws Exception {
        ClassLoader loader = SurfaceLevelBench.class.getClassLoader();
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
}
