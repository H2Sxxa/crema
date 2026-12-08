import io.github.h2sxxa.crema.engine.CompressionNative;

import java.io.ByteArrayOutputStream;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.SplittableRandom;
import java.util.zip.Deflater;
import java.util.zip.Inflater;

public final class CompressionBenchmark {
    private static final int[] BIT_WIDTHS = {4, 5, 6, 8};

    private CompressionBenchmark() {
    }

    public static void run(BenchHarness harness) {
        benchZlibDirectEncode(harness);
        benchZlibDirectDecode(harness);
    }

    private static void benchZlibDirectEncode(BenchHarness harness) {
        SplittableRandom random = harness.random("compression.encode");
        List<EncodeCase> cases = new ArrayList<>(harness.cases());
        try (Arena arena = Arena.ofConfined()) {
            for (int caseIndex = 0; caseIndex < harness.cases(); caseIndex++) {
                byte[] payload = makeChunkPayload(random);
                int capacity = payload.length + 1024;
                MemorySegment inSegment = arena.allocate(payload.length);
                MemorySegment javaOutSegment = arena.allocate(capacity);
                MemorySegment rustOutSegment = arena.allocate(capacity);
                MemorySegment.copy(
                        payload, 0, inSegment, ValueLayout.JAVA_BYTE, 0, payload.length);
                EncodeCase testCase = new EncodeCase(
                        payload.length, capacity,
                        inSegment, javaOutSegment, rustOutSegment);

                Deflater deflater = new Deflater(Deflater.BEST_SPEED);
                try {
                    int javaLength = javaDeflateDirect(deflater, testCase);
                    BenchHarness.check(javaLength > 0,
                            "Java deflate produced no output, case=" + caseIndex);
                    verifyRoundTrip(
                            javaOutSegment.asSlice(0, javaLength).toArray(ValueLayout.JAVA_BYTE),
                            payload, "Java case=" + caseIndex);
                } finally {
                    deflater.end();
                }

                int rustLength = CompressionNative.compress_netty_direct_raw(
                        testCase.inAddress, payload.length, testCase.rustOutAddress, capacity);
                BenchHarness.check(rustLength > 0,
                        "Rust deflate produced no output, case=" + caseIndex);
                verifyRoundTrip(
                        rustOutSegment.asSlice(0, rustLength).toArray(ValueLayout.JAVA_BYTE),
                        payload, "Rust case=" + caseIndex);
                cases.add(testCase);
            }

            Deflater deflater = new Deflater(Deflater.BEST_SPEED);
            try {
                BenchHarness.Cursor javaCursor = BenchHarness.cursor(cases.size());
                BenchHarness.Cursor rustCursor = BenchHarness.cursor(cases.size());
                double averageKiB = cases.stream()
                        .mapToInt(testCase -> testCase.payloadLength)
                        .average()
                        .orElse(0.0) / 1024.0;
                harness.measure(
                        String.format("Netty Zlib Deflate (%.1f KiB avg, %d cases)",
                                averageKiB, cases.size()),
                        () -> {
                            EncodeCase testCase = cases.get(javaCursor.next());
                            return javaDeflateDirect(deflater, testCase);
                        },
                        () -> {
                            EncodeCase testCase = cases.get(rustCursor.next());
                            return CompressionNative.compress_netty_direct_raw(
                                    testCase.inAddress, testCase.payloadLength,
                                    testCase.rustOutAddress, testCase.capacity);
                        });
            } finally {
                deflater.end();
            }
        }
    }

    private static void benchZlibDirectDecode(BenchHarness harness) {
        SplittableRandom random = harness.random("compression.decode");
        List<DecodeCase> cases = new ArrayList<>(harness.cases());
        try (Arena arena = Arena.ofConfined()) {
            for (int caseIndex = 0; caseIndex < harness.cases(); caseIndex++) {
                byte[] payload = makeChunkPayload(random);
                byte[] compressed = compressWithJava(payload);
                MemorySegment inSegment = arena.allocate(compressed.length);
                MemorySegment javaOutSegment = arena.allocate(payload.length);
                MemorySegment rustOutSegment = arena.allocate(payload.length);
                MemorySegment.copy(
                        compressed, 0, inSegment, ValueLayout.JAVA_BYTE, 0, compressed.length);
                DecodeCase testCase = new DecodeCase(
                        compressed.length, payload.length,
                        inSegment, javaOutSegment, rustOutSegment);

                int rustWritten = CompressionNative.decompress_netty_direct_raw(
                        testCase.inAddress, compressed.length,
                        testCase.rustOutAddress, payload.length);
                BenchHarness.check(rustWritten == payload.length,
                        "Rust inflate length mismatch, case=" + caseIndex
                                + ": expected " + payload.length + ", got " + rustWritten);
                BenchHarness.check(Arrays.equals(
                                payload, rustOutSegment.toArray(ValueLayout.JAVA_BYTE)),
                        "Rust inflate payload mismatch, case=" + caseIndex);

                Inflater inflater = new Inflater();
                try {
                    int javaWritten = javaInflateDirect(inflater, testCase);
                    BenchHarness.check(javaWritten == payload.length,
                            "Java inflate length mismatch, case=" + caseIndex);
                    BenchHarness.check(Arrays.equals(
                                    payload, javaOutSegment.toArray(ValueLayout.JAVA_BYTE)),
                            "Java inflate payload mismatch, case=" + caseIndex);
                } finally {
                    inflater.end();
                }
                cases.add(testCase);
            }

            Inflater inflater = new Inflater();
            try {
                BenchHarness.Cursor javaCursor = BenchHarness.cursor(cases.size());
                BenchHarness.Cursor rustCursor = BenchHarness.cursor(cases.size());
                double averageCompressedKiB = cases.stream()
                        .mapToInt(testCase -> testCase.compressedLength)
                        .average()
                        .orElse(0.0) / 1024.0;
                double averagePayloadKiB = cases.stream()
                        .mapToInt(testCase -> testCase.payloadLength)
                        .average()
                        .orElse(0.0) / 1024.0;
                harness.measure(
                        String.format("Netty Zlib Inflate (%.1f -> %.1f KiB, %d cases)",
                                averageCompressedKiB, averagePayloadKiB, cases.size()),
                        () -> {
                            DecodeCase testCase = cases.get(javaCursor.next());
                            return javaInflateDirect(inflater, testCase);
                        },
                        () -> {
                            DecodeCase testCase = cases.get(rustCursor.next());
                            return CompressionNative.decompress_netty_direct_raw(
                                    testCase.inAddress, testCase.compressedLength,
                                    testCase.rustOutAddress, testCase.payloadLength);
                        });
            } finally {
                inflater.end();
            }
        }
    }

    private static byte[] compressWithJava(byte[] payload) {
        Deflater deflater = new Deflater(Deflater.BEST_SPEED);
        try {
            deflater.setInput(payload);
            deflater.finish();
            byte[] tmp = new byte[payload.length + 1024];
            int length = deflater.deflate(tmp);
            BenchHarness.check(length > 0, "Java deflate seed produced no output");
            return Arrays.copyOf(tmp, length);
        } finally {
            deflater.end();
        }
    }

    private static void verifyRoundTrip(byte[] compressed, byte[] expected, String implementation) {
        try {
            Inflater inflater = new Inflater();
            int[] cursor = {0};
            int expectedLength = readVarInt(compressed, cursor);
            inflater.setInput(compressed, cursor[0], compressed.length - cursor[0]);
            byte[] out = new byte[expectedLength];
            int written = inflater.inflate(out);
            inflater.end();
            BenchHarness.check(written == expectedLength,
                    implementation + " deflate roundtrip length mismatch: expected "
                            + expectedLength + ", got " + written);
            BenchHarness.check(Arrays.equals(expected, out),
                    implementation + " deflate roundtrip payload mismatch");
        } catch (Exception e) {
            throw new IllegalStateException(implementation + " deflate roundtrip failed", e);
        }
    }

    private static int javaDeflateDirect(Deflater deflater, EncodeCase testCase) {
        deflater.reset();
        ByteBuffer in = testCase.inBuffer;
        ByteBuffer out = testCase.javaOutBuffer;
        in.clear();
        out.clear();
        int prefix = writeVarInt(out, testCase.payloadLength);
        deflater.setInput(in);
        deflater.finish();
        return prefix + deflater.deflate(out);
    }

    private static int javaInflateDirect(Inflater inflater, DecodeCase testCase) {
        try {
            inflater.reset();
            ByteBuffer in = testCase.inBuffer;
            ByteBuffer out = testCase.javaOutBuffer;
            in.clear();
            out.clear();
            inflater.setInput(in);
            return inflater.inflate(out);
        } catch (java.util.zip.DataFormatException e) {
            throw new IllegalStateException("Java inflate failed", e);
        }
    }

    private static int writeVarInt(ByteBuffer target, int value) {
        int written = 0;
        while ((value & ~0x7F) != 0) {
            target.put((byte) ((value & 0x7F) | 0x80));
            value >>>= 7;
            written++;
        }
        target.put((byte) value);
        return written + 1;
    }

    private static int readVarInt(byte[] source, int[] cursor) {
        int value = 0;
        int shift = 0;
        while (cursor[0] < source.length) {
            int b = source[cursor[0]++] & 0xFF;
            value |= (b & 0x7F) << shift;
            if ((b & 0x80) == 0) {
                return value;
            }
            shift += 7;
            BenchHarness.check(shift < 35, "VarInt is too long");
        }
        throw new IllegalStateException("Truncated VarInt");
    }

    private static byte[] makeChunkPayload(SplittableRandom random) {
        ByteArrayOutputStream out = new ByteArrayOutputStream(49_152);
        int headerLength = 512 + random.nextInt(257);
        for (int i = 0; i < headerLength; i++) {
            out.write(random.nextInt(256));
        }

        int surface = 58 + random.nextInt(12);
        int caveX = 4 + random.nextInt(8);
        int caveY = 5 + random.nextInt(6);
        int caveZ = 4 + random.nextInt(8);
        int caveRadius = 10 + random.nextInt(16);
        int airStart = 9 + random.nextInt(4);

        for (int section = 0; section < 24; section++) {
            if (section >= airStart) {
                out.write(random.nextInt(2));
                out.write(0);
                out.write(0);
                out.write(0);
                out.write(0);
                out.write(1);
                out.write(0);
                continue;
            }
            int bits = BIT_WIDTHS[random.nextInt(BIT_WIDTHS.length)];
            int perWord = 64 / bits;
            int words = (4096 + perWord - 1) / perWord;
            int[] blocks = new int[4096];
            for (int y = 0; y < 16; y++) {
                int worldY = (section - 4) * 16 + y;
                for (int z = 0; z < 16; z++) {
                    for (int x = 0; x < 16; x++) {
                        int index = (y << 8) | (z << 4) | x;
                        if (worldY <= -60 && random.nextInt(6) == 0) {
                            blocks[index] = 1;
                        } else if (worldY < 0) {
                            int r = random.nextInt(32);
                            blocks[index] = r == 0 ? 3 : (r == 1 ? 4 : 2);
                        } else if (worldY < surface) {
                            int dx = x - caveX;
                            int dy = y - caveY;
                            int dz = z - caveZ;
                            boolean cave = dx * dx + dy * dy + dz * dz
                                    < caveRadius * caveRadius;
                            if (cave) {
                                blocks[index] = 0;
                            } else {
                                int r = random.nextInt(24);
                                blocks[index] = r < 2 ? 5 + r : 2;
                            }
                        } else if (worldY == surface) {
                            blocks[index] = 8;
                        } else if (worldY == surface + 1) {
                            blocks[index] = random.nextBoolean() ? 9 : 10;
                        } else if (worldY < surface + 6
                                && x == 5 + random.nextInt(2)
                                && z == 5 + random.nextInt(2)) {
                            blocks[index] = 11;
                        } else {
                            blocks[index] = 0;
                        }
                    }
                }
            }

            out.write(0x10);
            out.write(0x00);
            out.write(bits);
            out.write(16);
            for (int p = 0; p < 16; p++) {
                out.write(random.nextInt(16));
            }
            for (int w = 0; w < words; w++) {
                long word = 0L;
                for (int k = 0; k < perWord; k++) {
                    int index = w * perWord + k;
                    if (index < 4096) {
                        word |= ((long) blocks[index]) << (k * bits);
                    }
                }
                for (int b = 56; b >= 0; b -= 8) {
                    out.write((int) (word >>> b));
                }
            }
            int paletteSize = 1 + random.nextInt(6);
            out.write(paletteSize);
            for (int p = 0; p < paletteSize; p++) {
                out.write(random.nextInt(256));
            }
            for (int b = 0; b < 16; b++) {
                out.write(random.nextInt(2) == 0 ? 0 : random.nextInt(256));
            }
        }

        for (int section = 0; section < 8; section++) {
            for (int i = 0; i < 2048; i++) {
                if (random.nextInt(10) < 7) {
                    out.write(0);
                } else if (random.nextBoolean()) {
                    out.write(0xFF);
                } else {
                    out.write(random.nextInt(256));
                }
            }
        }
        return out.toByteArray();
    }

    private static final class EncodeCase {
        final int payloadLength;
        final int capacity;
        final ByteBuffer inBuffer;
        final ByteBuffer javaOutBuffer;
        final long inAddress;
        final long rustOutAddress;

        EncodeCase(int payloadLength, int capacity,
                   MemorySegment inSegment, MemorySegment javaOutSegment, MemorySegment rustOutSegment) {
            this.payloadLength = payloadLength;
            this.capacity = capacity;
            this.inBuffer = inSegment.asByteBuffer();
            this.javaOutBuffer = javaOutSegment.asByteBuffer();
            this.inAddress = inSegment.address();
            this.rustOutAddress = rustOutSegment.address();
        }
    }

    private static final class DecodeCase {
        final int compressedLength;
        final int payloadLength;
        final ByteBuffer inBuffer;
        final ByteBuffer javaOutBuffer;
        final long inAddress;
        final long rustOutAddress;

        DecodeCase(int compressedLength, int payloadLength,
                   MemorySegment inSegment, MemorySegment javaOutSegment, MemorySegment rustOutSegment) {
            this.compressedLength = compressedLength;
            this.payloadLength = payloadLength;
            this.inBuffer = inSegment.asByteBuffer();
            this.javaOutBuffer = javaOutSegment.asByteBuffer();
            this.inAddress = inSegment.address();
            this.rustOutAddress = rustOutSegment.address();
        }
    }
}
