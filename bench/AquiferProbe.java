import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.core.CremaNative;
import io.github.h2sxxa.crema.engine.NoiseNative;
import java.lang.reflect.Method;
import net.minecraft.SharedConstants;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.blending.Blender;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;

public final class AquiferProbe {
    private static final int SIZE_X = 16;
    private static final int SIZE_Z = 16;

    public static void main(String[] args) throws Exception {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        CremaNative.on_loader_init("neoforge");
        CremaConfig.set_master_enabled(true);
        CremaConfig.set_noise_enabled(true);
        CremaConfig.set_trace_enabled(true);

        Class.forName("io.github.h2sxxa.crema.engine.NativeAquiferFill");

        HolderLookup.Provider lookup = VanillaRegistries.createWorldLookup();
        NoiseGeneratorSettings settings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS)
                .getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        RandomState randomState = RandomState.create(
                lookup.lookupOrThrow(Registries.NOISE), 12345L, settings);
        Method pickerFactory = NoiseBasedChunkGenerator.class
                .getDeclaredMethod("createFluidPicker", NoiseGeneratorSettings.class);
        pickerFactory.setAccessible(true);
        Aquifer.FluidPicker picker = (Aquifer.FluidPicker) pickerFactory.invoke(null, settings);
        NoiseSettings noiseSettings = settings.noiseSettings();

        int checked = 0;
        int mismatches = 0;
        int fallbacks = 0;
        int[] histogram = new int[8];
        for (int chunkX = -2; chunkX <= 2; chunkX++) {
            for (int chunkZ = -2; chunkZ <= 2; chunkZ++) {
                int minX = chunkX * 16;
                int minY = noiseSettings.minY();
                int minZ = chunkZ * 16;
                int height = noiseSettings.height();
                DensityVolume volume = new DensityVolume(SIZE_X, height, SIZE_Z, minX, minY, minZ);
                NoiseChunk chunk = new NoiseChunk(randomState, null, settings, picker,
                        Blender.empty(), volume);
                Aquifer aquifer = chunk.aquifer();

                int count = SIZE_X * height * SIZE_Z;
                float[] densities = new float[count];
                int index = 0;
                for (int iz = 0; iz < SIZE_Z; iz++) {
                    int z = minZ + iz;
                    for (int ix = 0; ix < SIZE_X; ix++) {
                        int x = minX + ix;
                        for (int iy = 0; iy < height; iy++) {
                            int y = minY + iy;
                            double density = (y - 63) * 0.011
                                    + Math.sin(x * 0.11 + z * 0.07 + y * 0.03) * 0.45
                                    - 0.25;
                            if (((x * 31 + z * 17 + y) & 255) == 0) {
                                density = 0.0;
                            }
                            densities[index++] = (float) density;
                        }
                    }
                }

                float[] codes = densities.clone();
                int result = NoiseNative.aquifer_compute_substance_batch(
                        aquifer, minX, minY, minZ, SIZE_X, height, SIZE_Z, codes);
                if (result != 0) {
                    System.out.println("batch fallback chunk=(" + chunkX + "," + chunkZ
                            + ") result=" + result);
                    fallbacks++;
                    chunk.close();
                    continue;
                }

                index = 0;
                for (int iz = 0; iz < SIZE_Z; iz++) {
                    int z = minZ + iz;
                    for (int ix = 0; ix < SIZE_X; ix++) {
                        int x = minX + ix;
                        for (int iy = 0; iy < height; iy++) {
                            int y = minY + iy;
                            double density = densities[index];
                            BlockState state = aquifer.computeSubstance(x, y, z, density);
                            boolean schedule = aquifer.shouldScheduleFluidUpdate();
                            int expected = codeOf(state);
                            if (expected >= 0 && schedule && state != null
                                    && !state.getFluidState().isEmpty()) {
                                expected |= 4;
                            }
                            int got = (int) codes[index];
                            if (expected >= 0) {
                                histogram[got & 3]++;
                            }
                            checked++;
                            if (expected != got) {
                                if (mismatches < 10) {
                                    System.out.println("mismatch chunk=(" + chunkX + "," + chunkZ
                                            + ") pos=(" + x + "," + y + "," + z + ") density="
                                            + density + " expected=" + expected + " got=" + got
                                            + " state=" + state);
                                }
                                mismatches++;
                            }
                            index++;
                        }
                    }
                }
                chunk.close();
            }
        }
        System.out.println("checked=" + checked + " mismatches=" + mismatches
                + " fallbacks=" + fallbacks
                + " null=" + histogram[0] + " air=" + histogram[1]
                + " water=" + histogram[2] + " lava=" + histogram[3]);
        if (mismatches != 0 || fallbacks != 0) {
            System.exit(1);
        }
    }

    private static int codeOf(BlockState state) {
        if (state == null) {
            return 0;
        }
        if (state == Blocks.AIR.defaultBlockState()) {
            return 1;
        }
        if (state == Blocks.WATER.defaultBlockState()) {
            return 2;
        }
        if (state == Blocks.LAVA.defaultBlockState()) {
            return 3;
        }
        return -1;
    }
}
