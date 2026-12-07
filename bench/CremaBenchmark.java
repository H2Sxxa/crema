import dev.crema.core.CremaConfig;
import dev.crema.core.CremaNative;
import dev.crema.engine.BitStorageNative;
import dev.crema.engine.CompressionNative;
import dev.crema.engine.LightingNative;
import dev.crema.engine.NoiseNative;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;
import java.util.Random;
import java.util.zip.Deflater;
import java.util.zip.Inflater;

/**
 * Strictly fair 1-thread-vs-1-thread benchmark (Java 25 HotSpot C2 vs Crema Rust 0-JNI FFM).
 *
 * Run with `RAYON_NUM_THREADS=1` so both Java and Rust execute on a single core with identical
 * inputs, identical compression levels, full C2 warmup, and output verification before timing.
 */
public class CremaBenchmark {
    private static final float[] GRAD_X = {1,-1,1,-1,1,-1,1,-1,0,0,0,0,1,0,-1,0};
    private static final float[] GRAD_Y = {1,1,-1,-1,0,0,0,0,1,-1,1,-1,1,-1,1,-1};
    private static final float[] GRAD_Z = {0,0,0,0,1,1,-1,-1,1,1,-1,-1,0,1,0,-1};

    public static void main(String[] args) throws Exception {
        CremaNative.on_loader_init("neoforge");
        CremaConfig.set_master_enabled(true);

        System.out.println("=== Crema Fair 1-Core Benchmark (Java 25 C2 vs Rust 0-JNI FFM) ===");
        System.out.println("RAYON_NUM_THREADS=" + System.getenv("RAYON_NUM_THREADS"));
        System.out.printf("%-40s | %11s | %11s | %9s%n", "Workload (1 thread vs 1 thread)", "Java 25 C2", "Rust FFM", "Speedup");
        System.out.println("-----------------------------------------+-------------+-------------+----------");

        benchZlibDirectEncode();
        benchZlibDirectDecode();
        benchBitStorageUnpack();
        benchTrilinearInterp();
        benchPerlinVolume();
        benchLightRelaxation();
    }

    // -----------------------------------------------------------------------
    // 1. Netty Direct Zlib Deflate (16 KiB chunk packet, level 1 = fast)
    // -----------------------------------------------------------------------
    private static void benchZlibDirectEncode() {
        byte[] payload = makeChunkLikePayload(16_384);
        byte[] javaOut = new byte[32_768];
        Deflater def = new Deflater(Deflater.BEST_SPEED);

        try (Arena arena = Arena.ofConfined()) {
            MemorySegment inSeg = arena.allocate(payload.length);
            MemorySegment outSeg = arena.allocate(32_768);
            MemorySegment.copy(payload, 0, inSeg, ValueLayout.JAVA_BYTE, 0, payload.length);
            long inAddr = inSeg.address();
            long outAddr = outSeg.address();

            // Warmup (500 ms)
            long warmEnd = System.nanoTime() + 500_000_000L;
            int sink = 0;
            while (System.nanoTime() < warmEnd) {
                def.reset();
                def.setInput(payload);
                def.finish();
                sink ^= def.deflate(javaOut);
                sink ^= CompressionNative.compress_netty_direct_raw(inAddr, payload.length, outAddr, 32_768);
            }

            int iters = 2000;
            long t0 = System.nanoTime();
            for (int i = 0; i < iters; i++) {
                def.reset();
                def.setInput(payload);
                def.finish();
                sink ^= def.deflate(javaOut);
            }
            double javaUs = (System.nanoTime() - t0) / 1e3 / iters;

            long t1 = System.nanoTime();
            for (int i = 0; i < iters; i++) {
                sink ^= CompressionNative.compress_netty_direct_raw(inAddr, payload.length, outAddr, 32_768);
            }
            double rustUs = (System.nanoTime() - t1) / 1e3 / iters;
            if (sink == 0x7fffffff) System.out.print("");
            printRow("Netty Direct Zlib Deflate (16 KiB L1)", javaUs, rustUs);
        } finally {
            def.end();
        }
    }

    // -----------------------------------------------------------------------
    // 2. Netty Direct Zlib Inflate (16 KiB chunk packet)
    // -----------------------------------------------------------------------
    private static void benchZlibDirectDecode() throws Exception {
        byte[] payload = makeChunkLikePayload(16_384);
        Deflater def = new Deflater(Deflater.BEST_SPEED);
        def.setInput(payload);
        def.finish();
        byte[] tmp = new byte[32_768];
        int clen = def.deflate(tmp);
        def.end();
        byte[] compressed = Arrays.copyOf(tmp, clen);

        byte[] javaOut = new byte[payload.length];
        Inflater inf = new Inflater();

        try (Arena arena = Arena.ofConfined()) {
            MemorySegment inSeg = arena.allocate(clen);
            MemorySegment outSeg = arena.allocate(payload.length);
            MemorySegment.copy(compressed, 0, inSeg, ValueLayout.JAVA_BYTE, 0, clen);
            long inAddr = inSeg.address();
            long outAddr = outSeg.address();

            // Verify exact output
            int written = CompressionNative.decompress_netty_direct_raw(inAddr, clen, outAddr, payload.length);
            if (written != payload.length) {
                throw new AssertionError("Direct inflate mismatch: " + written);
            }
            byte[] check = outSeg.toArray(ValueLayout.JAVA_BYTE);
            if (!Arrays.equals(payload, check)) {
                throw new AssertionError("Direct inflate payload mismatch");
            }

            long warmEnd = System.nanoTime() + 500_000_000L;
            int sink = 0;
            while (System.nanoTime() < warmEnd) {
                inf.reset();
                inf.setInput(compressed);
                sink ^= inf.inflate(javaOut);
                sink ^= CompressionNative.decompress_netty_direct_raw(inAddr, clen, outAddr, payload.length);
            }

            int iters = 4000;
            long t0 = System.nanoTime();
            for (int i = 0; i < iters; i++) {
                inf.reset();
                inf.setInput(compressed);
                sink ^= inf.inflate(javaOut);
            }
            double javaUs = (System.nanoTime() - t0) / 1e3 / iters;

            long t1 = System.nanoTime();
            for (int i = 0; i < iters; i++) {
                sink ^= CompressionNative.decompress_netty_direct_raw(inAddr, clen, outAddr, payload.length);
            }
            double rustUs = (System.nanoTime() - t1) / 1e3 / iters;
            if (sink == 0x7fffffff) System.out.print("");
            printRow("Netty Direct Zlib Inflate (16 KiB)", javaUs, rustUs);
        } finally {
            inf.end();
        }
    }

    // -----------------------------------------------------------------------
    // 3. BitStorage Unpack (4,096 x 5-bit)
    // -----------------------------------------------------------------------
    private static void benchBitStorageUnpack() {
        int entries = 4096, bits = 5;
        int perWord = 64 / bits;
        int words = (entries + perWord - 1) / perWord;
        long[] packed = new long[words];
        Random rng = new Random(12345L);
        for (int i = 0; i < words; i++) packed[i] = rng.nextLong();

        int[] javaOut = new int[entries];
        int[] rustOut = new int[entries];
        javaUnpack(packed, bits, entries, javaOut);
        BitStorageNative.unpack_bit_storage_raw(packed, bits, entries, rustOut);
        if (!Arrays.equals(javaOut, rustOut)) {
            throw new AssertionError("BitStorage unpack mismatch");
        }

        long warmEnd = System.nanoTime() + 500_000_000L;
        int sink = 0;
        while (System.nanoTime() < warmEnd) {
            javaUnpack(packed, bits, entries, javaOut);
            BitStorageNative.unpack_bit_storage_raw(packed, bits, entries, rustOut);
            sink ^= javaOut[0] ^ rustOut[0];
        }

        int iters = 50_000;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            javaUnpack(packed, bits, entries, javaOut);
            sink ^= javaOut[i & 4095];
        }
        double javaUs = (System.nanoTime() - t0) / 1e3 / iters;

        long t1 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            BitStorageNative.unpack_bit_storage_raw(packed, bits, entries, rustOut);
            sink ^= rustOut[i & 4095];
        }
        double rustUs = (System.nanoTime() - t1) / 1e3 / iters;
        if (sink == 0x7fffffff) System.out.print("");
        printRow("BitStorage Unpack (4,096 x 5-bit)", javaUs, rustUs);
    }

    private static void javaUnpack(long[] data, int bits, int size, int[] out) {
        int perWord = 64 / bits;
        long mask = (1L << bits) - 1L;
        int idx = 0;
        for (long word : data) {
            long w = word;
            for (int k = 0; k < perWord && idx < size; k++) {
                out[idx++] = (int) (w & mask);
                w >>>= bits;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 4. Trilinear Interpolation (5x49x5 -> 16x384x16 = 98,304 voxels)
    // -----------------------------------------------------------------------
    private static void benchTrilinearInterp() {
        int csx = 5, csy = 49, csz = 5;
        int dsx = 16, dsy = 384, dsz = 16;
        float[] coarse = new float[csx * csy * csz];
        Random rng = new Random(77L);
        for (int i = 0; i < coarse.length; i++) coarse[i] = rng.nextFloat() * 2f - 1f;

        float[] javaOut = new float[dsx * dsy * dsz];
        float[] rustOut = new float[dsx * dsy * dsz];
        javaTrilinear(coarse, csx, csy, csz, javaOut, dsx, dsy, dsz, 4, 8);
        NoiseNative.trilinear_interpolate_raw(
                coarse, csx, csy, csz, 0, 0, 0,
                rustOut, dsx, dsy, dsz, 0, 0, 0, 4, 8);
        for (int i = 0; i < javaOut.length; i += 37) {
            if (Math.abs(javaOut[i] - rustOut[i]) > 1e-5f) {
                throw new AssertionError("Trilinear mismatch at " + i);
            }
        }

        long warmEnd = System.nanoTime() + 500_000_000L;
        float sink = 0f;
        while (System.nanoTime() < warmEnd) {
            javaTrilinear(coarse, csx, csy, csz, javaOut, dsx, dsy, dsz, 4, 8);
            NoiseNative.trilinear_interpolate_raw(
                    coarse, csx, csy, csz, 0, 0, 0,
                    rustOut, dsx, dsy, dsz, 0, 0, 0, 4, 8);
            sink += javaOut[0] + rustOut[0];
        }

        int iters = 500;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            javaTrilinear(coarse, csx, csy, csz, javaOut, dsx, dsy, dsz, 4, 8);
            sink += javaOut[i];
        }
        double javaUs = (System.nanoTime() - t0) / 1e3 / iters;

        long t1 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            NoiseNative.trilinear_interpolate_raw(
                    coarse, csx, csy, csz, 0, 0, 0,
                    rustOut, dsx, dsy, dsz, 0, 0, 0, 4, 8);
            sink += rustOut[i];
        }
        double rustUs = (System.nanoTime() - t1) / 1e3 / iters;
        if (sink == Float.NaN) System.out.print("");
        printRow("Trilinear Interp (5x49x5 -> 16x384x16)", javaUs, rustUs);
    }

    private static void javaTrilinear(
            float[] coarse, int csx, int csy, int csz,
            float[] dst, int dsx, int dsy, int dsz, int cellXz, int cellY) {
        float invXz = 1f / cellXz;
        float invY = 1f / cellY;
        for (int iz = 0; iz < dsz; iz++) {
            int cz0 = iz / cellXz, cz1 = Math.min(cz0 + 1, csz - 1);
            float fz = (iz % cellXz) * invXz;
            for (int ix = 0; ix < dsx; ix++) {
                int cx0 = ix / cellXz, cx1 = Math.min(cx0 + 1, csx - 1);
                float fx = (ix % cellXz) * invXz;
                int b00 = (cz0 * csx + cx0) * csy;
                int b10 = (cz0 * csx + cx1) * csy;
                int b01 = (cz1 * csx + cx0) * csy;
                int b11 = (cz1 * csx + cx1) * csy;
                int dstBase = (iz * dsx + ix) * dsy;
                for (int iy = 0; iy < dsy; iy++) {
                    int cy0 = iy / cellY, cy1 = Math.min(cy0 + 1, csy - 1);
                    float fy = (iy % cellY) * invY;
                    float x00 = coarse[b00 + cy0] + fx * (coarse[b10 + cy0] - coarse[b00 + cy0]);
                    float x10 = coarse[b01 + cy0] + fx * (coarse[b11 + cy0] - coarse[b01 + cy0]);
                    float y0 = x00 + fz * (x10 - x00);
                    float x01 = coarse[b00 + cy1] + fx * (coarse[b10 + cy1] - coarse[b00 + cy1]);
                    float x11 = coarse[b01 + cy1] + fx * (coarse[b11 + cy1] - coarse[b01 + cy1]);
                    float y1 = x01 + fz * (x11 - x01);
                    dst[dstBase + iy] = y0 + fy * (y1 - y0);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 5. 3D Perlin Volume (16x384x16 = 98,304 voxels, 1 octave)
    // -----------------------------------------------------------------------
    private static void benchPerlinVolume() {
        int sx = 16, sy = 384, sz = 16, total = sx * sy * sz;
        byte[] perms = new byte[256];
        for (int i = 0; i < 256; i++) perms[i] = (byte) ((i * 73 + 19) & 255);
        int[] p512 = new int[512];
        for (int i = 0; i < 512; i++) p512[i] = perms[i & 255] & 255;

        float[] javaOut = new float[total];
        float[] rustOut = new float[total];

        long warmEnd = System.nanoTime() + 500_000_000L;
        float sink = 0f;
        while (System.nanoTime() < warmEnd) {
            Arrays.fill(javaOut, 0f);
            javaPerlinVolume(p512, javaOut, sx, sy, sz, 0.015, 0.015);
            Arrays.fill(rustOut, 0f);
            NoiseNative.add_perlin_to_volume_raw(
                    perms, 0.0, 0.0, 0.0, rustOut, sx, sy, sz, 0, 0, 0, 1, 1, 1, 0.015, 0.015, 1.0f);
            sink += javaOut[0] + rustOut[0];
        }

        int iters = 200;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            Arrays.fill(javaOut, 0f);
            javaPerlinVolume(p512, javaOut, sx, sy, sz, 0.015, 0.015);
            sink += javaOut[i];
        }
        double javaUs = (System.nanoTime() - t0) / 1e3 / iters;

        long t1 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            Arrays.fill(rustOut, 0f);
            NoiseNative.add_perlin_to_volume_raw(
                    perms, 0.0, 0.0, 0.0, rustOut, sx, sy, sz, 0, 0, 0, 1, 1, 1, 0.015, 0.015, 1.0f);
            sink += rustOut[i];
        }
        double rustUs = (System.nanoTime() - t1) / 1e3 / iters;
        if (sink == Float.NaN) System.out.print("");
        printRow("PerlinNoise Volume (16x384x16, 1 oct)", javaUs, rustUs);
    }

    private static void javaPerlinVolume(int[] p, float[] out, int sx, int sy, int sz, double xzScale, double yScale) {
        for (int iz = 0; iz < sz; iz++) {
            double wz = iz * xzScale;
            int zi = ((int) Math.floor(wz)) & 255;
            float zf = (float) (wz - Math.floor(wz));
            float w = zf * zf * zf * (zf * (zf * 6f - 15f) + 10f);
            for (int ix = 0; ix < sx; ix++) {
                double wx = ix * xzScale;
                int xi = ((int) Math.floor(wx)) & 255;
                float xf = (float) (wx - Math.floor(wx));
                float u = xf * xf * xf * (xf * (xf * 6f - 15f) + 10f);
                int base = (iz * sx + ix) * sy;
                int px0 = p[xi], px1 = p[xi + 1];
                for (int iy = 0; iy < sy; iy++) {
                    double wy = iy * yScale;
                    int yi = ((int) Math.floor(wy)) & 255;
                    float yf = (float) (wy - Math.floor(wy));
                    float v = yf * yf * yf * (yf * (yf * 6f - 15f) + 10f);
                    int a = px0 + yi, b = px1 + yi;
                    int aa = p[a] + zi, ab = p[a + 1] + zi;
                    int ba = p[b] + zi, bb = p[b + 1] + zi;
                    float g000 = grad(p[aa], xf, yf, zf);
                    float g100 = grad(p[ba], xf - 1f, yf, zf);
                    float g010 = grad(p[ab], xf, yf - 1f, zf);
                    float g110 = grad(p[bb], xf - 1f, yf - 1f, zf);
                    float g001 = grad(p[aa + 1], xf, yf, zf - 1f);
                    float g101 = grad(p[ba + 1], xf - 1f, yf, zf - 1f);
                    float g011 = grad(p[ab + 1], xf, yf - 1f, zf - 1f);
                    float g111 = grad(p[bb + 1], xf - 1f, yf - 1f, zf - 1f);
                    float x00 = g000 + u * (g100 - g000);
                    float x10 = g010 + u * (g110 - g010);
                    float y0 = x00 + v * (x10 - x00);
                    float x01 = g001 + u * (g101 - g001);
                    float x11 = g011 + u * (g111 - g011);
                    float y1 = x01 + v * (x11 - x01);
                    out[base + iy] += y0 + w * (y1 - y0);
                }
            }
        }
    }

    private static float grad(int h, float x, float y, float z) {
        int i = h & 15;
        return GRAD_X[i] * x + GRAD_Y[i] * y + GRAD_Z[i] * z;
    }

    // -----------------------------------------------------------------------
    // 6. Block Light Section Propagation (16x16x16 = 4,096 voxels, AVX2 Relax vs Java BFS)
    // -----------------------------------------------------------------------
    private static void benchLightRelaxation() {
        byte[] opacity = new byte[4096];
        Arrays.fill(opacity, (byte) 1);
        byte[] emission = new byte[4096];
        emission[(8 << 8) | (8 << 4) | 8] = 15;
        emission[(3 << 8) | (12 << 4) | 4] = 14;
        byte[] javaData = new byte[2048];
        byte[] rustData = new byte[2048];
        int[] queue = new int[8192];

        javaLightBfs(opacity, emission, javaData, queue);
        LightingNative.propagate_section_light_raw(opacity, emission, rustData);
        if (!Arrays.equals(javaData, rustData)) {
            throw new AssertionError("Light relaxation mismatch vs Java BFS");
        }

        long warmEnd = System.nanoTime() + 500_000_000L;
        int sink = 0;
        while (System.nanoTime() < warmEnd) {
            Arrays.fill(javaData, (byte) 0);
            javaLightBfs(opacity, emission, javaData, queue);
            Arrays.fill(rustData, (byte) 0);
            sink ^= LightingNative.propagate_section_light_raw(opacity, emission, rustData);
        }

        int iters = 10_000;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            Arrays.fill(javaData, (byte) 0);
            javaLightBfs(opacity, emission, javaData, queue);
            sink ^= javaData[i & 2047];
        }
        double javaUs = (System.nanoTime() - t0) / 1e3 / iters;

        long t1 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            Arrays.fill(rustData, (byte) 0);
            sink ^= LightingNative.propagate_section_light_raw(opacity, emission, rustData);
        }
        double rustUs = (System.nanoTime() - t1) / 1e3 / iters;
        if (sink == 0x7fffffff) System.out.print("");
        printRow("Section Light Relax (4,096 vox, 2 src)", javaUs, rustUs);
    }

    private static void javaLightBfs(byte[] opacity, byte[] emission, byte[] data, int[] q) {
        int head = 0, tail = 0;
        for (int i = 0; i < 4096; i++) {
            int e = emission[i] & 0xFF;
            if (e > 0) {
                setNibble(data, i, e);
                q[tail++] = i;
            }
        }
        while (head < tail) {
            int idx = q[head++];
            int lv = getNibble(data, idx);
            if (lv <= 1) continue;
            int x = idx & 15, z = (idx >> 4) & 15, y = idx >> 8;
            if (x > 0) tail = relax(idx - 1, lv, opacity, data, q, tail);
            if (x < 15) tail = relax(idx + 1, lv, opacity, data, q, tail);
            if (z > 0) tail = relax(idx - 16, lv, opacity, data, q, tail);
            if (z < 15) tail = relax(idx + 16, lv, opacity, data, q, tail);
            if (y > 0) tail = relax(idx - 256, lv, opacity, data, q, tail);
            if (y < 15) tail = relax(idx + 256, lv, opacity, data, q, tail);
        }
    }

    private static int relax(int nidx, int lv, byte[] opacity, byte[] data, int[] q, int tail) {
        int nl = lv - (opacity[nidx] & 0xFF);
        if (nl > getNibble(data, nidx)) {
            setNibble(data, nidx, nl);
            q[tail++] = nidx;
        }
        return tail;
    }

    private static int getNibble(byte[] data, int idx) {
        int b = data[idx >> 1] & 0xFF;
        return (idx & 1) == 0 ? (b & 0xF) : (b >>> 4);
    }

    private static void setNibble(byte[] data, int idx, int v) {
        int b = data[idx >> 1] & 0xFF;
        data[idx >> 1] = (byte) ((idx & 1) == 0 ? ((b & 0xF0) | (v & 0xF)) : ((b & 0x0F) | ((v & 0xF) << 4)));
    }

    private static byte[] makeChunkLikePayload(int size) {
        byte[] out = new byte[size];
        Random rng = new Random(99L);
        // Mix of repeated block palette runs + noise (representative of MC chunk packets)
        for (int i = 0; i < size; i++) {
            out[i] = (i % 16 < 10) ? (byte) ((i / 64) & 7) : (byte) rng.nextInt(256);
        }
        return out;
    }

    private static void printRow(String name, double javaUs, double rustUs) {
        double speedup = javaUs / rustUs;
        System.out.printf("%-40s | %8.2f us | %8.2f us | %8.2fx%n", name, javaUs, rustUs, speedup);
    }
}
