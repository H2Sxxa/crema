import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.core.CremaNative;
import io.github.h2sxxa.crema.engine.WorldgenNative;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import net.minecraft.world.level.levelgen.Beardifier;
import net.minecraft.world.level.levelgen.densityfunction.DensityBuffer;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;
import net.minecraft.world.level.levelgen.structure.BoundingBox;
import net.minecraft.world.level.levelgen.structure.TerrainAdjustment;
import net.minecraft.world.level.levelgen.structure.pools.JigsawJunction;
import net.minecraft.world.level.levelgen.structure.pools.StructureTemplatePool;

/**
 * Verifies the native {@code Beardifier#sampleVolume} path against a
 * per-voxel Java reference and measures the isolated kernel speedup.
 *
 * <p>Run with:
 * <pre>
 * java --enable-native-access=ALL-UNNAMED -cp "target/bench;target/crema-universal.jar;..." BeardifierProbe
 * </pre>
 */
public final class BeardifierProbe {
    private static final Method SAMPLE_VALUE_UNCHECKED;
    private static final Field AFFECTED_BOX;
    private static volatile long sink;

    static {
        try {
            SAMPLE_VALUE_UNCHECKED = Beardifier.class.getDeclaredMethod(
                    "sampleValueUnchecked", int.class, int.class, int.class);
            SAMPLE_VALUE_UNCHECKED.setAccessible(true);
            AFFECTED_BOX = Beardifier.class.getDeclaredField("affectedBox");
            AFFECTED_BOX.setAccessible(true);
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    private BeardifierProbe() {
    }

    public static void main(String[] args) throws Exception {
        ClassLoader loader = BeardifierProbe.class.getClassLoader();
        Class.forName("net.minecraft.SharedConstants", true, loader)
                .getMethod("tryDetectVersion")
                .invoke(null);
        Class.forName("net.minecraft.server.Bootstrap", true, loader)
                .getMethod("bootStrap")
                .invoke(null);

        CremaNative.on_loader_init("neoforge");
        CremaConfig.set_master_enabled(true);
        CremaConfig.set_noise_enabled(true);

        List<Case> cases = List.of(
                fullVolume(),
                clippedVolume(),
                steppedVolume(),
                new Case("empty", Beardifier.EMPTY,
                        new DensityVolume(16, 32, 16, 0, -16, 0, 1, 1, 1)),
                new Case("outside", beardifier(
                                new DensityVolume(16, 64, 16, 0, -32, 0, 1, 1, 1),
                                false, true),
                        new DensityVolume(16, 64, 16, 0, -32, 0, 1, 1, 1)));

        int mismatches = 0;
        for (Case testCase : cases) {
            mismatches += verify(testCase);
        }
        if (mismatches != 0) {
            throw new IllegalStateException("Beardifier parity mismatches: " + mismatches);
        }
        System.out.println("Beardifier parity: " + cases.size() + " cases, 0 mismatches");

        Case benchmark = fullVolume();
        double javaMicros = benchmarkJava(benchmark.beardifier, benchmark.volume);
        double nativeMicros = benchmarkNative(benchmark.beardifier, benchmark.volume);
        System.out.printf("Beardifier sampleVolume 16x384x16: Java %.1f us, native %.1f us, %.2fx%n",
                javaMicros, nativeMicros, javaMicros / nativeMicros);
        System.out.println("sink=" + sink);
    }

    private static int verify(Case testCase) throws Exception {
        DensityBuffer reference = DensityBuffer.createUnpooled(testCase.volume.size());
        DensityBuffer actual = DensityBuffer.createUnpooled(testCase.volume.size());
        reference(testCase.beardifier, reference, testCase.volume);
        if (!WorldgenNative.sample_beardifier_volume_object(
                testCase.beardifier, actual, testCase.volume)) {
            throw new IllegalStateException(testCase.name + ": native path declined");
        }
        int mismatches = 0;
        for (int index = 0; index < testCase.volume.size(); index++) {
            int expected = Float.floatToRawIntBits(reference.get(index));
            int observed = Float.floatToRawIntBits(actual.get(index));
            if (expected != observed) {
                if (mismatches == 0) {
                    System.out.printf("%s: first mismatch index=%d expected=%08x observed=%08x%n",
                            testCase.name, index, expected, observed);
                }
                mismatches++;
            }
        }
        System.out.println(testCase.name + ": " + (mismatches == 0 ? "ok" : mismatches + " mismatches"));
        return mismatches;
    }

    private static void reference(
            Beardifier beardifier, DensityBuffer buffer, DensityVolume volume) throws Exception {
        buffer.fill(0.0f);
        BoundingBox affected = (BoundingBox) AFFECTED_BOX.get(beardifier);
        if (affected == null || !volume.intersects(affected)) {
            return;
        }
        int minXi = Math.floorDiv(
                Math.max(0, affected.minX() - volume.minBlockX()), volume.stepBlockX());
        int minYi = Math.floorDiv(
                Math.max(0, affected.minY() - volume.minBlockY()), volume.stepBlockY());
        int minZi = Math.floorDiv(
                Math.max(0, affected.minZ() - volume.minBlockZ()), volume.stepBlockZ());
        int maxXi = Math.min(
                volume.sizeX() - 1,
                Math.floorDiv(affected.maxX() - volume.minBlockX(), volume.stepBlockX()));
        int maxYi = Math.min(
                volume.sizeY() - 1,
                Math.floorDiv(affected.maxY() - volume.minBlockY(), volume.stepBlockY()));
        int maxZi = Math.min(
                volume.sizeZ() - 1,
                Math.floorDiv(affected.maxZ() - volume.minBlockZ(), volume.stepBlockZ()));
        for (int zi = minZi; zi <= maxZi; zi++) {
            int z = volume.blockZ(zi);
            for (int xi = minXi; xi <= maxXi; xi++) {
                int x = volume.blockX(xi);
                for (int yi = minYi; yi <= maxYi; yi++) {
                    int y = volume.blockY(yi);
                    float value = (float) SAMPLE_VALUE_UNCHECKED.invoke(beardifier, x, y, z);
                    buffer.set(volume.indexUnchecked(xi, yi, zi), value);
                }
            }
        }
    }

    private static Case fullVolume() {
        DensityVolume volume = new DensityVolume(16, 384, 16, 0, -64, 0, 1, 1, 1);
        return new Case("full", beardifier(volume, true, false), volume);
    }

    private static Case clippedVolume() {
        DensityVolume volume = new DensityVolume(16, 64, 16, 0, -32, 0, 1, 1, 1);
        return new Case("clipped", beardifier(volume, false, false), volume);
    }

    private static Case steppedVolume() {
        DensityVolume volume = new DensityVolume(8, 16, 8, -12, -16, -12, 2, 4, 3);
        return new Case("stepped", beardifier(volume, true, false), volume);
    }

    private static Beardifier beardifier(
            DensityVolume volume, boolean coverAll, boolean outside) {
        int minX = volume.minBlockX();
        int minY = volume.minBlockY();
        int minZ = volume.minBlockZ();
        int maxX = volume.maxBlockX();
        int maxY = volume.maxBlockY();
        int maxZ = volume.maxBlockZ();

        List<Beardifier.Rigid> pieces = new ArrayList<>();
        pieces.add(new Beardifier.Rigid(
                new BoundingBox(minX - 2, minY, minZ - 2, maxX + 2, maxY + 20, maxZ + 2),
                TerrainAdjustment.BURY, 1));
        pieces.add(new Beardifier.Rigid(
                new BoundingBox(minX + 1, minY + 8, minZ + 1, maxX - 1, maxY - 8, maxZ - 1),
                TerrainAdjustment.BEARD_THIN, 0));
        pieces.add(new Beardifier.Rigid(
                new BoundingBox(minX + 3, minY + 16, minZ + 3, maxX - 3, maxY - 16, maxZ - 3),
                TerrainAdjustment.BEARD_BOX, -1));
        pieces.add(new Beardifier.Rigid(
                new BoundingBox(minX + 5, minY + 24, minZ + 5, maxX - 5, maxY - 24, maxZ - 5),
                TerrainAdjustment.ENCAPSULATE, 2));
        pieces.add(new Beardifier.Rigid(
                new BoundingBox(minX, minY, minZ, maxX, maxY, maxZ),
                TerrainAdjustment.NONE, 0));

        List<JigsawJunction> junctions = List.of(
                new JigsawJunction(
                        minX + 4, minY + 20, minZ + 4, 0,
                        StructureTemplatePool.Projection.RIGID),
                new JigsawJunction(
                        maxX - 4, minY + 40, maxZ - 4, 0,
                        StructureTemplatePool.Projection.TERRAIN_MATCHING));

        BoundingBox affected;
        if (outside) {
            affected = new BoundingBox(10_000, 10_000, 10_000, 10_010, 10_010, 10_010);
        } else if (coverAll) {
            affected = new BoundingBox(
                    minX - 30, minY - 30, minZ - 30, maxX + 30, maxY + 30, maxZ + 30);
        } else {
            affected = new BoundingBox(
                    minX + 2, minY + 3, minZ + 2, maxX - 2, maxY - 3, maxZ - 2);
        }
        return new Beardifier(pieces, junctions, affected);
    }

    private static double benchmarkJava(Beardifier beardifier, DensityVolume volume) {
        DensityBuffer buffer = DensityBuffer.createUnpooled(volume.size());
        for (int i = 0; i < 20; i++) {
            beardifier.sampleVolume(null, buffer, volume);
        }
        sink += Float.floatToRawIntBits(buffer.get(volume.size() / 2));
        double[] samples = new double[7];
        for (int round = 0; round < samples.length; round++) {
            long start = System.nanoTime();
            for (int i = 0; i < 50; i++) {
                beardifier.sampleVolume(null, buffer, volume);
            }
            samples[round] = (System.nanoTime() - start) / 50_000.0;
        }
        sink += Float.floatToRawIntBits(buffer.get(volume.size() / 2));
        Arrays.sort(samples);
        return samples[samples.length / 2];
    }

    private static double benchmarkNative(Beardifier beardifier, DensityVolume volume) {
        DensityBuffer buffer = DensityBuffer.createUnpooled(volume.size());
        for (int i = 0; i < 20; i++) {
            WorldgenNative.sample_beardifier_volume_object(beardifier, buffer, volume);
        }
        sink += Float.floatToRawIntBits(buffer.get(volume.size() / 2));
        double[] samples = new double[7];
        for (int round = 0; round < samples.length; round++) {
            long start = System.nanoTime();
            for (int i = 0; i < 50; i++) {
                WorldgenNative.sample_beardifier_volume_object(beardifier, buffer, volume);
            }
            samples[round] = (System.nanoTime() - start) / 50_000.0;
        }
        sink += Float.floatToRawIntBits(buffer.get(volume.size() / 2));
        Arrays.sort(samples);
        return samples[samples.length / 2];
    }

    private record Case(String name, Beardifier beardifier, DensityVolume volume) {
    }
}
