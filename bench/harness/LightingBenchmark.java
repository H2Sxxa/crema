import io.github.h2sxxa.crema.engine.LightingNative;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.SplittableRandom;

public final class LightingBenchmark {
    private static final int ENTRIES = 4096;
    private static final int QUEUE_CAPACITY = ENTRIES * 16;

    private LightingBenchmark() {
    }

    public static void run(BenchHarness harness) {
        benchLightRelaxation(harness, false, "Section Light Open  (4k vox)");
        benchLightRelaxation(harness, true, "Section Light Cave  (4k vox)");
    }

    private static void benchLightRelaxation(
            BenchHarness harness, boolean caveWalls, String label) {
        SplittableRandom random = harness.random("lighting." + caveWalls);
        List<Case> cases = new ArrayList<>(harness.cases());
        for (int caseIndex = 0; caseIndex < harness.cases(); caseIndex++) {
            byte[] opacity = new byte[ENTRIES];
            Arrays.fill(opacity, (byte) 1);
            if (caveWalls) {
                makeCave(random, opacity);
            }
            byte[] emission = new byte[ENTRIES];
            int sources = 1 + random.nextInt(4);
            for (int source = 0; source < sources; source++) {
                int index;
                do {
                    index = random.nextInt(ENTRIES);
                } while ((opacity[index] & 0xFF) > 1);
                emission[index] = (byte) (14 + random.nextInt(2));
            }
            Case testCase = new Case(opacity, emission,
                    new byte[2048], new byte[2048], new int[QUEUE_CAPACITY]);

            javaLightBfs(testCase.opacity, testCase.emission, testCase.javaData, testCase.queue);
            LightingNative.propagate_section_light_raw(
                    testCase.opacity, testCase.emission, testCase.rustData);
            BenchHarness.check(Arrays.equals(testCase.javaData, testCase.rustData),
                    "Light relaxation mismatch vs Java BFS, case=" + caseIndex
                            + ", cave=" + caveWalls);
            cases.add(testCase);
        }

        BenchHarness.Cursor javaCursor = BenchHarness.cursor(cases.size());
        BenchHarness.Cursor rustCursor = BenchHarness.cursor(cases.size());
        harness.measure(
                label + String.format(", %d cases", cases.size()),
                () -> {
                    Case testCase = cases.get(javaCursor.next());
                    Arrays.fill(testCase.javaData, (byte) 0);
                    javaLightBfs(testCase.opacity, testCase.emission,
                            testCase.javaData, testCase.queue);
                    return testCase.javaData[0];
                },
                () -> {
                    Case testCase = cases.get(rustCursor.next());
                    Arrays.fill(testCase.rustData, (byte) 0);
                    return LightingNative.propagate_section_light_raw(
                            testCase.opacity, testCase.emission, testCase.rustData);
                });
    }

    private static void makeCave(SplittableRandom random, byte[] opacity) {
        int tunnels = 2 + random.nextInt(3);
        int[] centerX = new int[tunnels];
        int[] centerY = new int[tunnels];
        int[] centerZ = new int[tunnels];
        int[] radiusSquared = new int[tunnels];
        for (int i = 0; i < tunnels; i++) {
            centerX[i] = 3 + random.nextInt(10);
            centerY[i] = 3 + random.nextInt(10);
            centerZ[i] = 3 + random.nextInt(10);
            int radius = 3 + random.nextInt(4);
            radiusSquared[i] = radius * radius;
        }

        for (int y = 0; y < 16; y++) {
            for (int z = 0; z < 16; z++) {
                for (int x = 0; x < 16; x++) {
                    boolean open = false;
                    for (int tunnel = 0; tunnel < tunnels; tunnel++) {
                        int dx = x - centerX[tunnel];
                        int dy = y - centerY[tunnel];
                        int dz = z - centerZ[tunnel];
                        if (dx * dx + dy * dy + dz * dz <= radiusSquared[tunnel]) {
                            open = true;
                            break;
                        }
                    }
                    if (!open) {
                        opacity[(y << 8) | (z << 4) | x] = 15;
                    }
                }
            }
        }
    }

    private static void javaLightBfs(byte[] opacity, byte[] emission, byte[] data, int[] queue) {
        int head = 0;
        int tail = 0;
        for (int i = 0; i < ENTRIES; i++) {
            int emitted = emission[i] & 0xFF;
            if (emitted > 0) {
                setNibble(data, i, emitted);
                queue[tail++] = i;
            }
        }
        while (head < tail) {
            int index = queue[head++];
            int level = getNibble(data, index);
            if (level <= 1) {
                continue;
            }
            int x = index & 15;
            int z = (index >> 4) & 15;
            int y = index >> 8;
            if (x > 0) {
                tail = relax(index - 1, level, opacity, data, queue, tail);
            }
            if (x < 15) {
                tail = relax(index + 1, level, opacity, data, queue, tail);
            }
            if (z > 0) {
                tail = relax(index - 16, level, opacity, data, queue, tail);
            }
            if (z < 15) {
                tail = relax(index + 16, level, opacity, data, queue, tail);
            }
            if (y > 0) {
                tail = relax(index - 256, level, opacity, data, queue, tail);
            }
            if (y < 15) {
                tail = relax(index + 256, level, opacity, data, queue, tail);
            }
        }
    }

    private static int relax(
            int index, int level, byte[] opacity, byte[] data, int[] queue, int tail) {
        int nextLevel = level - (opacity[index] & 0xFF);
        if (nextLevel > getNibble(data, index)) {
            setNibble(data, index, nextLevel);
            queue[tail++] = index;
        }
        return tail;
    }

    private static int getNibble(byte[] data, int index) {
        int value = data[index >> 1] & 0xFF;
        return (index & 1) == 0 ? value & 0xF : value >>> 4;
    }

    private static void setNibble(byte[] data, int index, int value) {
        int old = data[index >> 1] & 0xFF;
        data[index >> 1] = (byte) ((index & 1) == 0
                ? (old & 0xF0) | (value & 0xF)
                : (old & 0x0F) | ((value & 0xF) << 4));
    }

    private static final class Case {
        final byte[] opacity;
        final byte[] emission;
        final byte[] javaData;
        final byte[] rustData;
        final int[] queue;

        Case(byte[] opacity, byte[] emission, byte[] javaData, byte[] rustData, int[] queue) {
            this.opacity = opacity;
            this.emission = emission;
            this.javaData = javaData;
            this.rustData = rustData;
            this.queue = queue;
        }
    }
}
