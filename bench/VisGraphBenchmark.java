import io.github.h2sxxa.crema.engine.MeshingNative;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.SplittableRandom;

public final class VisGraphBenchmark {
    private static final int ENTRIES = 4096;
    private static final long ALL_VIS_BITS = (1L << 36) - 1L;

    private VisGraphBenchmark() {
    }

    public static void run(BenchHarness harness) {
        SplittableRandom random = harness.random("visgraph");
        List<Case> cases = new ArrayList<>(harness.cases());
        for (int caseIndex = 0; caseIndex < harness.cases(); caseIndex++) {
            long[] words = new long[64];
            int opaqueCount = makeCaveSection(random, words);
            int emptyCount = ENTRIES - opaqueCount;
            Case testCase = new Case(words, emptyCount, new long[64], new int[ENTRIES]);

            long javaBits = javaResolveVisGraph(
                    testCase.words, testCase.emptyCount, testCase.scratchVisited, testCase.scratchQueue);
            long rustBits = MeshingNative.resolve_vis_graph_raw(testCase.words, testCase.emptyCount);
            BenchHarness.check(javaBits == rustBits,
                    "VisGraph mismatch at case=" + caseIndex
                            + ": Java=0x" + Long.toHexString(javaBits)
                            + ", Rust=0x" + Long.toHexString(rustBits));
            cases.add(testCase);
        }

        BenchHarness.Cursor javaCursor = BenchHarness.cursor(cases.size());
        BenchHarness.Cursor rustCursor = BenchHarness.cursor(cases.size());
        harness.measure(
                String.format("VisGraph BFS (16x16x16 cave, %d cases)", cases.size()),
                () -> {
                    Case testCase = cases.get(javaCursor.next());
                    return javaResolveVisGraph(
                            testCase.words, testCase.emptyCount,
                            testCase.scratchVisited, testCase.scratchQueue);
                },
                () -> {
                    Case testCase = cases.get(rustCursor.next());
                    return MeshingNative.resolve_vis_graph_raw(testCase.words, testCase.emptyCount);
                });
    }

    private static int makeCaveSection(SplittableRandom random, long[] words) {
        int tunnels = 2 + random.nextInt(3);
        int[] cx = new int[tunnels];
        int[] cy = new int[tunnels];
        int[] cz = new int[tunnels];
        int[] r2 = new int[tunnels];
        for (int i = 0; i < tunnels; i++) {
            cx[i] = 2 + random.nextInt(12);
            cy[i] = 2 + random.nextInt(12);
            cz[i] = 2 + random.nextInt(12);
            int r = 3 + random.nextInt(4);
            r2[i] = r * r;
        }
        int opaque = 0;
        for (int y = 0; y < 16; y++) {
            for (int z = 0; z < 16; z++) {
                for (int x = 0; x < 16; x++) {
                    boolean open = false;
                    for (int t = 0; t < tunnels; t++) {
                        int dx = x - cx[t];
                        int dy = y - cy[t];
                        int dz = z - cz[t];
                        if (dx * dx + dy * dy + dz * dz <= r2[t]) {
                            open = true;
                            break;
                        }
                    }
                    if (!open) {
                        int idx = (y << 8) | (z << 4) | x;
                        words[idx >>> 6] |= 1L << (idx & 63);
                        opaque++;
                    }
                }
            }
        }
        return opaque;
    }

    private static long javaResolveVisGraph(
            long[] opaqueWords, int emptyCount, long[] visited, int[] queue) {
        if (ENTRIES - emptyCount < 256) {
            return ALL_VIS_BITS;
        }
        if (emptyCount <= 0) {
            return 0L;
        }
        System.arraycopy(opaqueWords, 0, visited, 0, 64);
        long visBits = 0L;

        for (int y = 0; y < 16; y++) {
            boolean yEdge = (y == 0 || y == 15);
            int yBase = y << 8;
            for (int z = 0; z < 16; z++) {
                boolean yzEdge = yEdge || (z == 0 || z == 15);
                int yzBase = yBase | (z << 4);
                int xStep = yzEdge ? 1 : 15;
                for (int x = 0; x < 16; x += xStep) {
                    int startIdx = yzBase | x;
                    if ((visited[startIdx >>> 6] & (1L << (startIdx & 63))) != 0L) {
                        continue;
                    }
                    visited[startIdx >>> 6] |= 1L << (startIdx & 63);
                    queue[0] = startIdx;
                    int head = 0;
                    int tail = 1;
                    int facesMask = 0;

                    while (head < tail) {
                        int cur = queue[head++];
                        int cx = cur & 15;
                        int cz = (cur >>> 4) & 15;
                        int cy = cur >>> 8;

                        if (cy == 0) {
                            facesMask |= 1;
                        } else {
                            tail = enqueueIfOpen(cur - 256, visited, queue, tail);
                        }
                        if (cy == 15) {
                            facesMask |= 2;
                        } else {
                            tail = enqueueIfOpen(cur + 256, visited, queue, tail);
                        }
                        if (cz == 0) {
                            facesMask |= 4;
                        } else {
                            tail = enqueueIfOpen(cur - 16, visited, queue, tail);
                        }
                        if (cz == 15) {
                            facesMask |= 8;
                        } else {
                            tail = enqueueIfOpen(cur + 16, visited, queue, tail);
                        }
                        if (cx == 0) {
                            facesMask |= 16;
                        } else {
                            tail = enqueueIfOpen(cur - 1, visited, queue, tail);
                        }
                        if (cx == 15) {
                            facesMask |= 32;
                        } else {
                            tail = enqueueIfOpen(cur + 1, visited, queue, tail);
                        }
                    }

                    if (facesMask != 0) {
                        for (int m1 = facesMask; m1 != 0; m1 &= m1 - 1) {
                            int d1 = Integer.numberOfTrailingZeros(m1);
                            for (int m2 = facesMask; m2 != 0; m2 &= m2 - 1) {
                                int d2 = Integer.numberOfTrailingZeros(m2);
                                visBits |= 1L << (d1 + d2 * 6);
                            }
                        }
                        if (visBits == ALL_VIS_BITS) {
                            return ALL_VIS_BITS;
                        }
                    }
                }
            }
        }
        return visBits;
    }

    private static int enqueueIfOpen(int idx, long[] visited, int[] queue, int tail) {
        int word = idx >>> 6;
        long bit = 1L << (idx & 63);
        if ((visited[word] & bit) == 0L) {
            visited[word] |= bit;
            queue[tail++] = idx;
        }
        return tail;
    }

    private static final class Case {
        final long[] words;
        final int emptyCount;
        final long[] scratchVisited;
        final int[] scratchQueue;

        Case(long[] words, int emptyCount, long[] scratchVisited, int[] scratchQueue) {
            this.words = words;
            this.emptyCount = emptyCount;
            this.scratchVisited = scratchVisited;
            this.scratchQueue = scratchQueue;
        }
    }
}
