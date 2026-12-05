import dev.crema.config.CremaConfigProxyHandler;
import dev.crema.core.CremaConfig;
import dev.crema.core.CremaNative;
import dev.crema.core.CremaStats;
import dev.crema.engine.BitStorageNative;
import dev.crema.engine.CollisionNative;
import dev.crema.engine.CompressionNative;
import dev.crema.engine.LightingNative;
import dev.crema.engine.MeshingNative;
import dev.crema.engine.NoiseNative;
import dev.crema.core.CremaTransformer;

import java.io.InputStream;
import java.lang.reflect.Proxy;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.Random;
import java.util.zip.Deflater;
import java.util.zip.Inflater;

/**
 * End-to-end JDK 17 (HotSpot C2 JIT) vs Crema Rust Native benchmark.
 * Includes full JNI + DirectByteBuffer crossing overhead on the Rust side.
 */
public class CremaBenchmark {
    private static final double[] GRAD_X = {1,-1,1,-1,1,-1,1,-1,0,0,0,0,1,0,-1,0};
    private static final double[] GRAD_Y = {1,1,-1,-1,0,0,0,0,1,-1,1,-1,1,-1,1,-1};
    private static final double[] GRAD_Z = {0,0,0,0,1,1,-1,-1,1,1,-1,-1,0,1,0,-1};

    public static void main(String[] args) throws Exception {
        // Boot Crema (auto-extracts bundled crema.dll from JAR, loads config/crema.toml)
        CremaNative.on_loader_init("fabric");

        // Verify modular runtime toggles, dynamic Mixin gating, version profile & i18n resources
        verifyModularToggles();
        verifyVersionProfile();
        verifyPackedArrayMixinHook();
        verifyConfigProxyAndI18n();

        System.out.println("\n=== Crema Modular Native Engine Benchmark (JDK 17 HotSpot C2 vs Rust) ===");
        System.out.printf("%-34s | %11s | %11s | %10s%n", "Subsystem Workload", "Java (ms)", "Rust (ms)", "Speedup");
        System.out.println("-----------------------------------+-------------+-------------+-----------");

        benchNoise();
        benchLighting();
        benchCollision();
        benchCompression();
        benchBitStorage();
        benchMeshing();
    }

    private static void verifyModularToggles() {
        CremaConfig.set_noise_enabled(false);
        ByteBuffer dummy = ByteBuffer.allocateDirect(64).order(ByteOrder.nativeOrder());
        int disabledRet = NoiseNative.fill_chunk_noise(dummy, 1L, 1, 0, 0, 0, 0.1, 0.1, 0.1, 2, 2, 2);
        if (disabledRet != -1) {
            throw new AssertionError("Expected -1 when noise module disabled, got " + disabledRet);
        }
        if (CremaTransformer.should_apply_mixin("net.minecraft.world.level.levelgen.synth.ImprovedNoise", "dev.crema.mixin.noise.NoiseMixin")) {
            throw new AssertionError("Expected dynamic Mixin gate to reject disabled noise mixin");
        }
        CremaConfig.set_noise_enabled(true);
        if (!CremaTransformer.should_apply_mixin("net.minecraft.world.level.levelgen.synth.ImprovedNoise", "dev.crema.mixin.noise.NoiseMixin")) {
            throw new AssertionError("Expected dynamic Mixin gate to allow enabled noise mixin");
        }
        System.out.println("[verify] Modular off-heap config toggles & dynamic Mixin gating OK");
    }

    private static void verifyVersionProfile() {
        String ver = CremaNative.detected_mc_version();
        String profile = CremaNative.active_version_profile();
        if ("26.x".equals(profile)) {
            if (!CremaTransformer.is_target_class("net.minecraft.world.level.levelgen.synth.ImprovedNoise")) {
                throw new AssertionError("Expected ImprovedNoise targeted in 26.x profile");
            }
            if (!CremaTransformer.should_apply_mixin("net.minecraft.world.level.levelgen.synth.PerlinNoise", "dev.crema.mixin.mc26.NoiseMixin")) {
                throw new AssertionError("Expected mc26.NoiseMixin allowed in 26.x");
            }
            if (CremaTransformer.should_apply_mixin("net.minecraft.client.gui.Gui", "dev.crema.mixin.mojmap121.HudOverlayMixin")) {
                throw new AssertionError("Expected mojmap121.HudOverlayMixin blocked in 26.x");
            }
            if (CremaTransformer.should_apply_mixin("net.minecraft.class_3508", "dev.crema.mixin.intermediary.BitStorageMixin")) {
                throw new AssertionError("Expected intermediary.BitStorageMixin blocked in 26.x");
            }
            CremaConfig.set_noise_enabled(false);
            if (CremaTransformer.is_target_class("net.minecraft.world.level.levelgen.synth.ImprovedNoise")) {
                throw new AssertionError("Expected ImprovedNoise untargeted when noise disabled");
            }
            CremaConfig.set_noise_enabled(true);
        }
        System.out.println("[verify] Version profile active: mc=" + ver + " profile=" + profile + " OK");
    }

    private static final class FakePackedIntegerArray {
        private final long[] field_15631;
        private final int field_15632;
        private final int field_15633;

        FakePackedIntegerArray(long[] data, int bits, int size) {
            this.field_15631 = data;
            this.field_15632 = bits;
            this.field_15633 = size;
        }
    }

    private static void verifyPackedArrayMixinHook() {
        int entries = 4096;
        int bits = 6;
        int perWord = 64 / bits;
        int words = (entries + perWord - 1) / perWord;
        long[] data = new long[words];
        Random rng = new Random(1211L);
        for (int i = 0; i < words; i++) data[i] = rng.nextLong();

        FakePackedIntegerArray fake = new FakePackedIntegerArray(data, bits, entries);
        int[] expected = new int[entries];
        javaUnpackBitStorage(data, bits, entries, expected);

        int[] actual = new int[entries];
        long beforeCalls = CremaStats.bitstorage_calls();
        boolean handled = BitStorageNative.unpack_packed_array_object(fake, actual);
        if (!handled) {
            throw new AssertionError("Expected unpack_packed_array_object to return true");
        }
        for (int i = 0; i < entries; i++) {
            if (expected[i] != actual[i]) {
                throw new AssertionError("PackedArray Mixin hook mismatch at " + i);
            }
        }
        if (CremaStats.bitstorage_calls() != beforeCalls + 1) {
            throw new AssertionError("Expected CremaStats.bitstorage_calls to increment");
        }
        System.out.println("[verify] Real PackedIntegerArray Mixin hook + CremaStats ("
                + CremaStats.bitstorage_calls() + " calls, "
                + CremaStats.bitstorage_entries() + " blocks) OK");
    }

    private static void verifyConfigProxyAndI18n() throws Exception {
        Runnable proxy = (Runnable) Proxy.newProxyInstance(
                CremaBenchmark.class.getClassLoader(),
                new Class<?>[]{Runnable.class},
                new CremaConfigProxyHandler()
        );
        if (!"CremaUniversalConfigFactory".equals(proxy.toString())) {
            throw new AssertionError("Unexpected proxy toString: " + proxy);
        }

        for (String lang : new String[]{"/assets/crema/lang/en_us.json", "/assets/crema/lang/zh_cn.json"}) {
            try (InputStream is = CremaNative.class.getResourceAsStream(lang)) {
                if (is == null) {
                    throw new AssertionError("Missing i18n resource in JAR: " + lang);
                }
                String content = new String(is.readAllBytes());
                if (!content.contains("crema.config.title") || !content.contains("crema.config.stats")) {
                    throw new AssertionError("Incomplete i18n resource: " + lang);
                }
            }
        }
        System.out.println("[verify] Config Proxy + Minecraft i18n (en_us / zh_cn) OK");
    }

    // -----------------------------------------------------------------------
    // 1. 3D Multi-Octave Terrain Noise (16x16x384 = 98,304 samples, 8 octaves)
    // -----------------------------------------------------------------------
    private static void benchNoise() {
        int sx = 16, sy = 384, sz = 16;
        int total = sx * sy * sz;
        int octaves = 8;
        long seed = 42L;

        int[][] perms = new int[octaves][512];
        for (int o = 0; o < octaves; o++) {
            perms[o] = buildPerm(seed + o * 0x517CC1B7L);
        }
        double[] javaOut = new double[total];
        ByteBuffer rustBuf = ByteBuffer.allocateDirect(total * 8).order(ByteOrder.nativeOrder());

        // Warmup
        for (int i = 0; i < 3; i++) {
            javaFillNoise(javaOut, perms, 0.0, 0.0, 0.0, 0.015, 0.015, 0.015, sx, sy, sz);
            NoiseNative.fill_chunk_noise(rustBuf, seed, octaves, 0.0, 0.0, 0.0, 0.015, 0.015, 0.015, sx, sy, sz);
        }

        // Verify numerical equivalence on sample points
        DoubleBuffer rustDoubles = rustBuf.asDoubleBuffer();
        double maxErr = 0.0;
        for (int i = 0; i < total; i += 97) {
            maxErr = Math.max(maxErr, Math.abs(javaOut[i] - rustDoubles.get(i)));
        }
        if (maxErr > 1e-11) {
            throw new AssertionError("Noise mismatch maxErr=" + maxErr);
        }

        int iters = 10;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            javaFillNoise(javaOut, perms, i * 16.0, 0.0, 0.0, 0.015, 0.015, 0.015, sx, sy, sz);
        }
        double javaMs = (System.nanoTime() - t0) / 1e6 / iters;

        long t1 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            NoiseNative.fill_chunk_noise(rustBuf, seed, octaves, i * 16.0, 0.0, 0.0, 0.015, 0.015, 0.015, sx, sy, sz);
        }
        double rustMs = (System.nanoTime() - t1) / 1e6 / iters;

        printRow("1. 3D Noise (98k x 8 octaves)", javaMs, rustMs);
    }

    private static int[] buildPerm(long seed) {
        int[] p = new int[256];
        for (int i = 0; i < 256; i++) p[i] = i;
        long state = seed;
        for (int i = 255; i >= 1; i--) {
            state += 0x9E3779B97F4A7C15L;
            long z = state;
            z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
            z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
            z ^= (z >>> 31);
            int j = (int) (Long.remainderUnsigned(z, i + 1));
            int tmp = p[i]; p[i] = p[j]; p[j] = tmp;
        }
        int[] out = new int[512];
        System.arraycopy(p, 0, out, 0, 256);
        System.arraycopy(p, 0, out, 256, 256);
        return out;
    }

    private static double perlin(int[] p, double x, double y, double z) {
        double xfFloor = Math.floor(x), yfFloor = Math.floor(y), zfFloor = Math.floor(z);
        int xi = ((int) xfFloor) & 255, yi = ((int) yfFloor) & 255, zi = ((int) zfFloor) & 255;
        double xf = x - xfFloor, yf = y - yfFloor, zf = z - zfFloor;
        double u = xf * xf * xf * (xf * (xf * 6 - 15) + 10);
        double v = yf * yf * yf * (yf * (yf * 6 - 15) + 10);
        double w = zf * zf * zf * (zf * (zf * 6 - 15) + 10);
        int a = p[xi] + yi, aa = p[a] + zi, ab = p[a + 1] + zi;
        int b = p[xi + 1] + yi, ba = p[b] + zi, bb = p[b + 1] + zi;
        double x1 = lerp(u, grad(p[aa], xf, yf, zf), grad(p[ba], xf - 1, yf, zf));
        double x2 = lerp(u, grad(p[ab], xf, yf - 1, zf), grad(p[bb], xf - 1, yf - 1, zf));
        double y1 = lerp(v, x1, x2);
        double x3 = lerp(u, grad(p[aa + 1], xf, yf, zf - 1), grad(p[ba + 1], xf - 1, yf, zf - 1));
        double x4 = lerp(u, grad(p[ab + 1], xf, yf - 1, zf - 1), grad(p[bb + 1], xf - 1, yf - 1, zf - 1));
        double y2 = lerp(v, x3, x4);
        return lerp(w, y1, y2);
    }

    private static double grad(int h, double x, double y, double z) {
        int idx = h & 15;
        return GRAD_X[idx] * x + GRAD_Y[idx] * y + GRAD_Z[idx] * z;
    }

    private static double lerp(double t, double a, double b) {
        return a + t * (b - a);
    }

    private static void javaFillNoise(double[] out, int[][] perms, double ox, double oy, double oz,
                                      double sx, double sy, double sz, int nx, int ny, int nz) {
        int idx = 0;
        for (int iy = 0; iy < ny; iy++) {
            double wy = oy + iy * sy;
            for (int iz = 0; iz < nz; iz++) {
                double wz = oz + iz * sz;
                for (int ix = 0; ix < nx; ix++) {
                    double wx = ox + ix * sx;
                    double sum = 0.0, amp = 1.0, freq = 1.0;
                    for (int[] perm : perms) {
                        sum += perlin(perm, wx * freq, wy * freq, wz * freq) * amp;
                        amp *= 0.5;
                        freq *= 2.0;
                    }
                    out[idx++] = sum;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. Chunk Lighting BFS (16x384x16 chunk, vanilla-style BlockPos + HashMap)
    // -----------------------------------------------------------------------
    private static final class BlockPos {
        final int x, y, z;
        BlockPos(int x, int y, int z) { this.x = x; this.y = y; this.z = z; }
        @Override public int hashCode() { return (y + z * 31) * 31 + x; }
        @Override public boolean equals(Object o) {
            if (!(o instanceof BlockPos p)) return false;
            return x == p.x && y == p.y && z == p.z;
        }
    }

    private static void benchLighting() {
        int height = 384;
        int total = 16 * 16 * height;
        byte[] opacityArr = new byte[total];
        byte[] seedLight = new byte[total];
        Random rng = new Random(12345L);
        for (int i = 0; i < total; i++) {
            opacityArr[i] = (rng.nextInt(100) < 25) ? (byte) 15 : (byte) 0;
        }
        // Place 64 torches / glowstone emitters throughout the chunk column
        for (int t = 0; t < 64; t++) {
            int x = rng.nextInt(16), y = rng.nextInt(height), z = rng.nextInt(16);
            int idx = (y << 8) | (z << 4) | x;
            opacityArr[idx] = 0;
            seedLight[idx] = 15;
        }

        ByteBuffer opacityBuf = ByteBuffer.allocateDirect(total).order(ByteOrder.nativeOrder());
        opacityBuf.put(opacityArr);
        ByteBuffer lightBuf = ByteBuffer.allocateDirect(total).order(ByteOrder.nativeOrder());

        // Warmup
        int javaUpdates = 0, rustUpdates = 0;
        for (int i = 0; i < 3; i++) {
            javaUpdates = javaLightBfsVanillaStyle(opacityArr, seedLight, height);
            lightBuf.clear();
            lightBuf.put(seedLight);
            rustUpdates = LightingNative.propagate_chunk_light(opacityBuf, lightBuf, height);
        }
        if (javaUpdates != rustUpdates) {
            throw new AssertionError("Lighting mismatch java=" + javaUpdates + " rust=" + rustUpdates);
        }

        int iters = 15;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            javaLightBfsVanillaStyle(opacityArr, seedLight, height);
        }
        double javaMs = (System.nanoTime() - t0) / 1e6 / iters;

        long t1 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            lightBuf.clear();
            lightBuf.put(seedLight);
            LightingNative.propagate_chunk_light(opacityBuf, lightBuf, height);
        }
        double rustMs = (System.nanoTime() - t1) / 1e6 / iters;

        printRow("2. Chunk Light BFS (16x384x16)", javaMs, rustMs);
    }

    private static int javaLightBfsVanillaStyle(byte[] opacity, byte[] seedLight, int height) {
        HashMap<BlockPos, Integer> lightMap = new HashMap<>(16384);
        ArrayDeque<BlockPos> queue = new ArrayDeque<>(4096);
        int total = 256 * height;
        for (int idx = 0; idx < total; idx++) {
            int lv = seedLight[idx] & 0xFF;
            if (lv > 0) {
                BlockPos pos = new BlockPos(idx & 15, idx >> 8, (idx >> 4) & 15);
                lightMap.put(pos, lv);
                if (lv > 1) queue.add(pos);
            }
        }
        int updates = 0;
        int[][] dirs = {{-1,0,0},{1,0,0},{0,0,-1},{0,0,1},{0,-1,0},{0,1,0}};
        while (!queue.isEmpty()) {
            BlockPos p = queue.poll();
            int cur = lightMap.getOrDefault(p, 0);
            if (cur <= 1) continue;
            for (int[] d : dirs) {
                int nx = p.x + d[0], ny = p.y + d[1], nz = p.z + d[2];
                if (nx < 0 || nx > 15 || nz < 0 || nz > 15 || ny < 0 || ny >= height) continue;
                int nIdx = (ny << 8) | (nz << 4) | nx;
                int atten = Math.max(1, opacity[nIdx] & 0xFF);
                if (cur > atten) {
                    int next = cur - atten;
                    BlockPos np = new BlockPos(nx, ny, nz);
                    if (next > lightMap.getOrDefault(np, 0)) {
                        lightMap.put(np, next);
                        updates++;
                        if (next > 1) queue.add(np);
                    }
                }
            }
        }
        return updates;
    }

    // -----------------------------------------------------------------------
    // 3. Batch Entity AABB Collision (4,000 entities)
    // -----------------------------------------------------------------------
    private static final class Aabb {
        final double minX, minY, minZ, maxX, maxY, maxZ;
        Aabb(double x0, double y0, double z0, double x1, double y1, double z1) {
            minX = x0; minY = y0; minZ = z0; maxX = x1; maxY = y1; maxZ = z1;
        }
        boolean intersects(Aabb o) {
            return minX < o.maxX && maxX > o.minX && minY < o.maxY && maxY > o.minY && minZ < o.maxZ && maxZ > o.minZ;
        }
    }

    private static void benchCollision() {
        int count = 4000;
        Random rng = new Random(99L);
        Aabb[] boxes = new Aabb[count];
        ByteBuffer aabbBuf = ByteBuffer.allocateDirect(count * 6 * 8).order(ByteOrder.nativeOrder());
        DoubleBuffer db = aabbBuf.asDoubleBuffer();
        for (int i = 0; i < count; i++) {
            double x = rng.nextDouble() * 64.0;
            double y = rng.nextDouble() * 16.0;
            double z = rng.nextDouble() * 64.0;
            double w = 0.6, h = 1.8;
            boxes[i] = new Aabb(x, y, z, x + w, y + h, z + w);
            db.put(x).put(y).put(z).put(x + w).put(y + h).put(z + w);
        }
        ByteBuffer pairsBuf = ByteBuffer.allocateDirect(count * 16 * 8).order(ByteOrder.nativeOrder());

        // Warmup + correctness check
        int javaPairs = 0, rustPairs = 0;
        for (int i = 0; i < 3; i++) {
            javaPairs = javaCollideBrute(boxes);
            rustPairs = CollisionNative.batch_aabb_collisions(aabbBuf, count, 2.0, pairsBuf);
        }
        if (javaPairs != rustPairs) {
            throw new AssertionError("Collision mismatch java=" + javaPairs + " rust=" + rustPairs);
        }

        int iters = 15;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            javaCollideBrute(boxes);
        }
        double javaMs = (System.nanoTime() - t0) / 1e6 / iters;

        long t1 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            CollisionNative.batch_aabb_collisions(aabbBuf, count, 2.0, pairsBuf);
        }
        double rustMs = (System.nanoTime() - t1) / 1e6 / iters;

        printRow("3. Entity Collision (4k AABBs)", javaMs, rustMs);
    }

    private static int javaCollideBrute(Aabb[] boxes) {
        int pairs = 0;
        for (int i = 0; i < boxes.length; i++) {
            Aabb bi = boxes[i];
            for (int j = i + 1; j < boxes.length; j++) {
                if (bi.intersects(boxes[j])) pairs++;
            }
        }
        return pairs;
    }

    // -----------------------------------------------------------------------
    // 4. Chunk/Network Zlib Compression + Decompression (256 KiB payload)
    // -----------------------------------------------------------------------
    private static void benchCompression() throws Exception {
        int size = 256 * 1024;
        byte[] raw = new byte[size];
        // Realistic chunk-like data: repetitive block IDs + small entropy variations
        for (int i = 0; i < size; i++) {
            raw[i] = (byte) ((i / 17) % 19 == 0 ? (i * 31) & 0xFF : (i / 64) & 0x0F);
        }
        byte[] jComp = new byte[size + 1024];
        byte[] jDecomp = new byte[size];

        ByteBuffer inBuf = ByteBuffer.allocateDirect(size).order(ByteOrder.nativeOrder());
        inBuf.put(raw);
        ByteBuffer compBuf = ByteBuffer.allocateDirect(size + 1024).order(ByteOrder.nativeOrder());
        ByteBuffer decompBuf = ByteBuffer.allocateDirect(size).order(ByteOrder.nativeOrder());

        // Warmup & verify roundtrip
        for (int i = 0; i < 5; i++) {
            int jl = javaZlibRoundtrip(raw, jComp, jDecomp);
            int rl = CompressionNative.compress_zlib_direct(inBuf, size, compBuf, 6);
            int rd = CompressionNative.decompress_zlib_direct(compBuf, rl, decompBuf);
            if (jl != size || rd != size) {
                throw new AssertionError("Zlib roundtrip mismatch jl=" + jl + " rd=" + rd);
            }
        }

        int iters = 30;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            javaZlibRoundtrip(raw, jComp, jDecomp);
        }
        double javaMs = (System.nanoTime() - t0) / 1e6 / iters;

        long t1 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            int rl = CompressionNative.compress_zlib_direct(inBuf, size, compBuf, 6);
            CompressionNative.decompress_zlib_direct(compBuf, rl, decompBuf);
        }
        double rustMs = (System.nanoTime() - t1) / 1e6 / iters;

        printRow("4. Zlib Comp+Decomp (256 KiB)", javaMs, rustMs);
    }

    private static int javaZlibRoundtrip(byte[] raw, byte[] comp, byte[] decomp) throws Exception {
        Deflater def = new Deflater(6);
        def.setInput(raw);
        def.finish();
        int compLen = def.deflate(comp);
        def.end();

        Inflater inf = new Inflater();
        inf.setInput(comp, 0, compLen);
        int decompLen = inf.inflate(decomp);
        inf.end();
        return decompLen;
    }

    // -----------------------------------------------------------------------
    // 5. SimpleBitStorage Unpack (24 sections x 4096 blocks = 98,304, 6-bit)
    // -----------------------------------------------------------------------
    private static void benchBitStorage() {
        int entries = 24 * 4096;
        int bits = 6;
        int perWord = 64 / bits; // 10
        int words = (entries + perWord - 1) / perWord;

        long[] packed = new long[words];
        Random rng = new Random(777L);
        for (int i = 0; i < words; i++) packed[i] = rng.nextLong();

        int[] javaOut = new int[entries];
        ByteBuffer inBuf = ByteBuffer.allocateDirect(words * 8).order(ByteOrder.nativeOrder());
        LongBuffer lb = inBuf.asLongBuffer();
        lb.put(packed);
        ByteBuffer outBuf = ByteBuffer.allocateDirect(entries * 4).order(ByteOrder.nativeOrder());

        // Warmup & verify
        for (int i = 0; i < 20; i++) {
            javaUnpackBitStorage(packed, bits, entries, javaOut);
            BitStorageNative.unpack_direct(inBuf, words, bits, entries, outBuf);
        }
        IntBuffer rustInts = outBuf.asIntBuffer();
        for (int i = 0; i < entries; i++) {
            if (javaOut[i] != rustInts.get(i)) {
                throw new AssertionError("BitStorage mismatch at " + i);
            }
        }

        int iters = 500;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            javaUnpackBitStorage(packed, bits, entries, javaOut);
        }
        double javaMs = (System.nanoTime() - t0) / 1e6 / iters;

        long t1 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            BitStorageNative.unpack_direct(inBuf, words, bits, entries, outBuf);
        }
        double rustMs = (System.nanoTime() - t1) / 1e6 / iters;

        printRow("5. BitStorage Unpack (98k, 6-bit)", javaMs, rustMs);
    }

    private static void javaUnpackBitStorage(long[] words, int bits, int count, int[] out) {
        int perWord = 64 / bits;
        long mask = (1L << bits) - 1L;
        for (int i = 0; i < count; i++) {
            int wordIdx = i / perWord;
            int bitOff = (i - wordIdx * perWord) * bits;
            out[i] = (int) ((words[wordIdx] >>> bitOff) & mask);
        }
    }

    // -----------------------------------------------------------------------
    // 6. Vulkan/OpenGL Chunk Section Meshing (16x16x16 face culling + packing)
    // -----------------------------------------------------------------------
    private static void benchMeshing() {
        int dim = 18;
        int vol = dim * dim * dim;
        byte[] padded = new byte[vol];
        Random rng = new Random(2026L);
        for (int y = 0; y < dim; y++) {
            for (int z = 0; z < dim; z++) {
                for (int x = 0; x < dim; x++) {
                    // Cave-like swiss-cheese terrain (~45% solid)
                    padded[(y * dim + z) * dim + x] = (rng.nextInt(100) < 45) ? (byte) (1 + rng.nextInt(64)) : 0;
                }
            }
        }

        ByteBuffer inBuf = ByteBuffer.allocateDirect(vol).order(ByteOrder.nativeOrder());
        inBuf.put(padded);
        ByteBuffer outBuf = ByteBuffer.allocateDirect(24576 * 8).order(ByteOrder.nativeOrder());
        long[] javaQuads = new long[24576];

        // Warmup & verify
        int javaCount = 0, rustCount = 0;
        for (int i = 0; i < 20; i++) {
            javaCount = javaMeshVanillaStyle(padded, javaQuads);
            rustCount = MeshingNative.mesh_section_direct(inBuf, outBuf);
        }
        if (javaCount != rustCount) {
            throw new AssertionError("Meshing mismatch java=" + javaCount + " rust=" + rustCount);
        }

        int iters = 500;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            javaMeshVanillaStyle(padded, javaQuads);
        }
        double javaMs = (System.nanoTime() - t0) / 1e6 / iters;

        long t1 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            MeshingNative.mesh_section_direct(inBuf, outBuf);
        }
        double rustMs = (System.nanoTime() - t1) / 1e6 / iters;

        printRow("6. Chunk Meshing (16x16x16 Vulkan)", javaMs, rustMs);
    }

    private static int javaMeshVanillaStyle(byte[] padded, long[] outQuads) {
        int dim = 18;
        int count = 0;
        int[][] dirs = {{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
        for (int y = 1; y <= 16; y++) {
            for (int z = 1; z <= 16; z++) {
                for (int x = 1; x <= 16; x++) {
                    int mat = padded[(y * dim + z) * dim + x] & 0xFF;
                    if (mat == 0) continue;
                    BlockPos pos = new BlockPos(x - 1, y - 1, z - 1);
                    for (int f = 0; f < 6; f++) {
                        int nx = x + dirs[f][0], ny = y + dirs[f][1], nz = z + dirs[f][2];
                        if (padded[(ny * dim + nz) * dim + nx] == 0) {
                            long q = (pos.x & 0x1F)
                                    | ((pos.y & 0x1F) << 5)
                                    | ((pos.z & 0x1F) << 10)
                                    | ((f & 0x7) << 15)
                                    | ((mat & 0xFF) << 18);
                            if (count < outQuads.length) outQuads[count] = q;
                            count++;
                        }
                    }
                }
            }
        }
        return count;
    }

    private static void printRow(String name, double javaMs, double rustMs) {
        double speedup = javaMs / Math.max(rustMs, 1e-6);
        System.out.printf("%-34s | %8.3f ms | %8.3f ms | %8.2fx%n", name, javaMs, rustMs, speedup);
    }
}
