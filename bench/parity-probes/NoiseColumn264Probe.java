import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.core.CremaNative;
import io.github.h2sxxa.crema.engine.NoiseNative;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.List;

import net.minecraft.core.Holder;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.util.context.ContextMap;
import net.minecraft.world.level.levelgen.Aquifer;
import net.minecraft.world.level.levelgen.Beardifier;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseColumn;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.densityfunction.DensityBuffer;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;

/**
 * Parity probe for the Minecraft 26.4 {@code NoiseChunk} column pipeline.
 *
 * <p>When the 26.4 Mixin is present, this also exercises
 * {@code NoiseNative#prepare_column_264} against the vanilla
 * {@code NoiseChunk#prepareColumn} result. Without the Mixin the probe still
 * verifies the static {@code findColumnMaxY} fast path.
 */
public final class NoiseColumn264Probe {
    private static final Field COLUMN_MAX_YS;
    private static final Field DENSITY_BUFFER;
    private static final Method CREATE_FLUID_PICKER;

    static {
        try {
            COLUMN_MAX_YS = NoiseChunk.class.getDeclaredField("columnMaxYs");
            COLUMN_MAX_YS.setAccessible(true);
            DENSITY_BUFFER = NoiseChunk.class.getDeclaredField("densityBuffer");
            DENSITY_BUFFER.setAccessible(true);
            CREATE_FLUID_PICKER = NoiseBasedChunkGenerator.class
                    .getDeclaredMethod("createFluidPicker", NoiseGeneratorSettings.class);
            CREATE_FLUID_PICKER.setAccessible(true);
        } catch (ReflectiveOperationException error) {
            throw new ExceptionInInitializerError(error);
        }
    }

    private NoiseColumn264Probe() {
    }

    public static void main(String[] args) throws Exception {
        long seed = 20261219L;
        int chunks = 4;
        for (String arg : args) {
            if (arg.startsWith("--seed=")) {
                seed = Long.parseLong(arg.substring("--seed=".length()));
            } else if (arg.startsWith("--chunks=")) {
                chunks = Integer.parseInt(arg.substring("--chunks=".length()));
            }
        }
        bootstrap();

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

        int height = settings.noiseSettings().height();
        int minY = settings.noiseSettings().minY();
        boolean hasApplyColumn = hasApplyColumn();
        List<DensityVolume> volumes = new ArrayList<>();
        for (int chunk = 0; chunk < chunks; chunk++) {
            int cx = chunk % 4;
            int cz = chunk / 4;
            volumes.add(new DensityVolume(
                    16, height, 16,
                    cx * 16, minY, cz * 16,
                    1, 1, 1));
        }
        volumes.add(new DensityVolume(5, 7, 11, -12, -16, 20, 1, 1, 1));
        volumes.add(new DensityVolume(1, 1, 1, -5, -7, -3, 1, 1, 1));
        volumes.add(new DensityVolume(1, 1, 1, 0, 200, 0, 1, 1, 1));
        volumes.add(new DensityVolume(3, 5, 2, -7, -11, -13, 1, 1, 1));

        long columns = 0;
        long emptyColumns = 0;
        long maxYMismatches = 0;
        long prepareChecked = 0;
        long prepareMismatches = 0;

        for (DensityVolume volume : volumes) {
            NoiseChunk noiseChunk = new NoiseChunk(
                    randomState,
                    volume,
                    context,
                    settings.noiseRouter().finalDensity(),
                    settings.aquifers().orElse(null),
                    fluidPicker);
            int[] maxYs = (int[]) COLUMN_MAX_YS.get(noiseChunk);
            DensityBuffer densityBuffer =
                    (DensityBuffer) DENSITY_BUFFER.get(noiseChunk);
            Aquifer aquifer = noiseChunk.aquifer();
            int sizeX = volume.sizeX();
            int sizeZ = volume.sizeZ();
            int sizeY = volume.sizeY();

            for (int z = 0; z < sizeZ; z++) {
                for (int x = 0; x < sizeX; x++) {
                    int top = maxYs[x + z * sizeX];
                    if (top < 0) {
                        emptyColumns++;
                    }
                    int actualTop = NoiseNative.find_column_max_y_264(
                            aquifer, volume, densityBuffer, x, z);
                    columns++;
                    if (actualTop != top) {
                        if (maxYMismatches < 3) {
                            System.out.printf(
                                    "findColumnMaxY mismatch min=(%d,%d,%d) x=%d z=%d vanilla=%d native=%d%n",
                                    volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                                    x, z, top, actualTop);
                        }
                        maxYMismatches++;
                    }

                    if (hasApplyColumn) {
                        prepareChecked++;
                        NoiseColumn vanillaColumn = noiseChunk.prepareColumn(x, z);
                        NoiseColumn nativeColumn = new NoiseColumn(minY, sizeY);
                        int xp = Math.min(x + 1, sizeX - 1);
                        int xm = Math.max(x - 1, 0);
                        int zp = Math.min(z + 1, sizeZ - 1);
                        int zm = Math.max(z - 1, 0);
                        int gradientX =
                                maxYs[xp + z * sizeX] - maxYs[xm + z * sizeX];
                        int gradientZ =
                                maxYs[x + zp * sizeX] - maxYs[x + zm * sizeX];
                        int result = NoiseNative.prepare_column_264(
                                aquifer, volume, densityBuffer, nativeColumn,
                                x, z, top, gradientX, gradientZ);
                        if (result != 0) {
                            throw new IllegalStateException(
                                    "prepare_column_264 fell back: " + result);
                        }
                        if (!sameColumn(vanillaColumn, nativeColumn)) {
                            if (prepareMismatches < 3) {
                                System.out.printf(
                                        "prepareColumn mismatch min=(%d,%d,%d) x=%d z=%d%n",
                                        volume.minBlockX(), volume.minBlockY(), volume.minBlockZ(),
                                        x, z);
                            }
                            prepareMismatches++;
                        }
                    }
                }
            }
            NoiseNative.remove_aquifer_sampler_264(aquifer);
            noiseChunk.close();
        }

        System.out.printf(
                "noise column 26.4 seed=%d chunks=%d columns=%d "
                        + "empty=%d findColumnMaxY=%d prepareChecked=%d prepareColumn=%d%n",
                seed, chunks, columns, emptyColumns, maxYMismatches,
                prepareChecked, prepareMismatches);
        if (maxYMismatches != 0 || prepareMismatches != 0) {
            throw new IllegalStateException("noise column 26.4 parity mismatch");
        }
    }

    private static boolean hasApplyColumn() {
        try {
            NoiseColumn.class.getDeclaredMethod(
                    "crema$applyColumn",
                    int[].class, int.class, int.class, int.class, int.class);
            return true;
        } catch (NoSuchMethodException ignored) {
            return false;
        }
    }

    private static boolean sameColumn(NoiseColumn expected, NoiseColumn actual) {
        if (expected.topIndexY() != actual.topIndexY()
                || expected.surfaceGradientX() != actual.surfaceGradientX()
                || expected.surfaceGradientZ() != actual.surfaceGradientZ()) {
            return false;
        }
        int sizeY = expected.sizeY();
        for (int i = 0; i < sizeY; i++) {
            if (expected.getBlockForIndex(i) != actual.getBlockForIndex(i)) {
                return false;
            }
            if (expected.scheduleFluidUpdateForIndex(i)
                    != actual.scheduleFluidUpdateForIndex(i)) {
                return false;
            }
        }
        return true;
    }

    private static void bootstrap() throws Exception {
        ClassLoader loader = NoiseColumn264Probe.class.getClassLoader();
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
