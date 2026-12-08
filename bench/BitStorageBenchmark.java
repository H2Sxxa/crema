import io.github.h2sxxa.crema.engine.BitStorageNative;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.SplittableRandom;

public final class BitStorageBenchmark {
    private static final int ENTRIES = 4096;
    private static final int[] BIT_WIDTHS = {4, 5, 6, 8};

    private BitStorageBenchmark() {
    }

    public static void run(BenchHarness harness) {
        SplittableRandom random = harness.random("bitstorage");
        List<Case> cases = new ArrayList<>(harness.cases());
        for (int i = 0; i < harness.cases(); i++) {
            int bits = BIT_WIDTHS[random.nextInt(BIT_WIDTHS.length)];
            int perWord = 64 / bits;
            int words = (ENTRIES + perWord - 1) / perWord;
            long[] packed = new long[words];
            for (int word = 0; word < words; word++) {
                packed[word] = random.nextLong();
            }

            Case testCase = new Case(bits, packed, new int[ENTRIES], new int[ENTRIES]);
            javaUnpack(testCase.packed, testCase.bits, ENTRIES, testCase.javaOut);
            BitStorageNative.unpack_bit_storage_raw(
                    testCase.packed, testCase.bits, ENTRIES, testCase.rustOut);
            BenchHarness.check(Arrays.equals(testCase.javaOut, testCase.rustOut),
                    "BitStorage unpack mismatch, case=" + i + ", bits=" + bits);
            cases.add(testCase);
        }

        BenchHarness.Cursor javaCursor = BenchHarness.cursor(cases.size());
        BenchHarness.Cursor rustCursor = BenchHarness.cursor(cases.size());
        harness.measure(
                String.format("BitStorage Unpack (4,096, %d random cases)", cases.size()),
                () -> {
                    Case testCase = cases.get(javaCursor.next());
                    javaUnpack(testCase.packed, testCase.bits, ENTRIES, testCase.javaOut);
                    return testCase.javaOut[0];
                },
                () -> {
                    Case testCase = cases.get(rustCursor.next());
                    BitStorageNative.unpack_bit_storage_raw(
                            testCase.packed, testCase.bits, ENTRIES, testCase.rustOut);
                    return testCase.rustOut[0];
                });
    }

    private static void javaUnpack(long[] data, int bits, int size, int[] out) {
        int perWord = 64 / bits;
        long mask = (1L << bits) - 1L;
        int index = 0;
        for (long word : data) {
            long w = word;
            for (int k = 0; k < perWord && index < size; k++) {
                out[index++] = (int) (w & mask);
                w >>>= bits;
            }
        }
    }

    private static final class Case {
        final int bits;
        final long[] packed;
        final int[] javaOut;
        final int[] rustOut;

        Case(int bits, long[] packed, int[] javaOut, int[] rustOut) {
            this.bits = bits;
            this.packed = packed;
            this.javaOut = javaOut;
            this.rustOut = rustOut;
        }
    }
}
