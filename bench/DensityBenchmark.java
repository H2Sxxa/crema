import io.github.h2sxxa.crema.engine.NoiseNative;

import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.lang.reflect.Field;
import java.lang.reflect.InvocationHandler;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.lang.reflect.Proxy;
import java.util.SplittableRandom;

public final class DensityBenchmark {
    private static final String DENSITY_FUNCTION =
            "net.minecraft.world.level.levelgen.densityfunction.DensityFunction";

    private DensityBenchmark() {
    }

    public static void run(BenchHarness harness) {
        if (!minecraftAvailable()) {
            BenchHarness.printSkip("density",
                    "Minecraft 26.3 classes are not on the classpath; add the client jar and libraries");
            return;
        }
        try {
            runInternal(harness);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("Density benchmark failed", e);
        }
    }

    private static boolean minecraftAvailable() {
        try {
            Class.forName("net.minecraft.world.level.levelgen.densityfunction.DensityVolume",
                    false, DensityBenchmark.class.getClassLoader());
            return true;
        } catch (ClassNotFoundException | LinkageError e) {
            return false;
        }
    }

    private static void runInternal(BenchHarness harness) throws ReflectiveOperationException {
        ClassLoader loader = DensityBenchmark.class.getClassLoader();
        Class.forName("net.minecraft.SharedConstants", true, loader)
                .getMethod("tryDetectVersion")
                .invoke(null);
        Class.forName("net.minecraft.server.Bootstrap", true, loader)
                .getMethod("bootStrap")
                .invoke(null);

        SplittableRandom random = harness.random("density");
        Classes classes = new Classes(loader);
        Object df3d = buildDag(classes, random, false, false);
        Object dfScalar = buildDag(classes, random, false, false);
        Object df2d = buildDag(classes, random, true, false);
        Object dfHigh = buildDag(classes, random, false, true);

        int originX = random.nextInt(33) * 16 - 256;
        int originZ = random.nextInt(33) * 16 - 256;
        int scalarOriginY = -64 + random.nextInt(9) * 8;

        new Dag(classes, "Density DAG 3D (16x384x16, JIT, random)",
                df3d, 16, 384, 16, originX, -64, originZ)
                .verifyAndMeasure(harness);
        new Dag(classes, "Density DAG 3D (16x49x16, scalar, random)",
                dfScalar, 16, 49, 16, originX, scalarOriginY, originZ)
                .verifyAndMeasure(harness);
        new Dag(classes, "Density DAG 2D-hoist (16x384x16, random)",
                df2d, 16, 384, 16, originX, -64, originZ)
                .verifyAndMeasure(harness);
        new Dag(classes, "Density DAG high-freq (16x384x16, random)",
                dfHigh, 16, 384, 16, originX, -64, originZ)
                .verifyAndMeasure(harness);
    }

    private static Object buildDag(
            Classes classes,
            SplittableRandom random,
            boolean twoDimensional,
            boolean highFrequency) throws ReflectiveOperationException {
        Object zero = classes.constant(0.0f);
        Object holderA = classes.holder(
                classes.normalNoise(random.nextInt(), randomAmplitudes(random)));
        Object holderB = classes.holder(
                classes.normalNoise(random.nextInt(), randomAmplitudes(random)));
        double scaleA = highFrequency
                ? 0.35 + random.nextDouble() * 0.3
                : 0.008 + random.nextDouble() * 0.02;
        double scaleB = 0.02 + random.nextDouble() * 0.10;
        double yScaleA = twoDimensional ? 0.0 : scaleA * (0.5 + random.nextDouble());
        double yScaleB = twoDimensional ? 0.0 : scaleB * (0.5 + random.nextDouble());
        Object noiseA = classes.noise(holderA, scaleA, yScaleA, zero);
        Object noiseB = classes.noise(holderB, scaleB, yScaleB, zero);

        float mulA = 0.3f + random.nextFloat() * 0.5f;
        float offset = -0.4f + random.nextFloat() * 0.8f;
        float clampMin = -1.5f + random.nextFloat() * 0.5f;
        float clampMax = 0.5f + random.nextFloat() * 0.8f;
        float crossMix = 0.2f + random.nextFloat() * 0.8f;
        float finalMul = 0.3f + random.nextFloat() * 0.5f;

        Object df = classes.invokeDf(noiseA, "mul", new Class<?>[]{float.class}, mulA);
        df = classes.invokeDf(df, "add", new Class<?>[]{classes.dfClass}, noiseB);
        df = classes.invokeDf(df, "add", new Class<?>[]{float.class}, offset);
        df = classes.invokeDf(df, "abs", new Class<?>[]{});
        df = classes.invokeDf(df, "clamp",
                new Class<?>[]{float.class, float.class}, clampMin, clampMax);
        Object cross = classes.invokeDf(noiseA, "mul", new Class<?>[]{classes.dfClass}, noiseB);
        cross = classes.invokeDf(cross, "mul", new Class<?>[]{float.class}, crossMix);
        df = classes.invokeDf(df, "add", new Class<?>[]{classes.dfClass}, cross);
        return classes.invokeDf(df, "mul", new Class<?>[]{float.class}, finalMul);
    }

    private static double[] randomAmplitudes(SplittableRandom random) {
        double[] amplitudes = new double[1 + random.nextInt(3)];
        for (int i = 0; i < amplitudes.length; i++) {
            amplitudes[i] = 0.3 + random.nextDouble() * 0.9;
        }
        return amplitudes;
    }

    private static final class Dag {
        private final Object bound;
        private final Object buffer;
        private final Object volume;
        private final float[] javaValues;
        private final float[] rustValues;
        private final MethodHandle sampleVolume;
        private final int slot;
        private final int sizeX;
        private final int sizeY;
        private final int sizeZ;
        private final int originX;
        private final int originY;
        private final int originZ;
        private final String label;

        Dag(Classes classes, String label, Object df,
            int sizeX, int sizeY, int sizeZ, int originX, int originY, int originZ)
                throws ReflectiveOperationException {
            this.label = label;
            this.sizeX = sizeX;
            this.sizeY = sizeY;
            this.sizeZ = sizeZ;
            this.originX = originX;
            this.originY = originY;
            this.originZ = originZ;
            int total = sizeX * sizeY * sizeZ;

            Object compileContext = classes.compileContext();
            Object sampler = classes.dfClass
                    .getMethod("compileSampler", classes.compileContextClass)
                    .invoke(df, compileContext);
            Object samplerContext = classes.samplerContext();
            this.bound = classes.samplerClass
                    .getMethod("bind", classes.samplerContextClass)
                    .invoke(sampler, samplerContext);
            this.volume = classes.volumeClass
                    .getConstructor(int.class, int.class, int.class, int.class, int.class, int.class)
                    .newInstance(sizeX, sizeY, sizeZ, originX, originY, originZ);
            this.buffer = classes.bufferClass
                    .getMethod("createUnpooled", int.class)
                    .invoke(null, total);
            this.javaValues = (float[]) classes.bufferValues.get(buffer);
            this.rustValues = new float[total];

            long start = System.nanoTime();
            this.slot = NoiseNative.register_density_dag_object(sampler, sizeX, sizeY, sizeZ);
            long elapsedNs = System.nanoTime() - start;
            BenchHarness.check(slot >= 0, label + ": unsupported DensitySampler DAG, slot=" + slot);

            Method sampleMethod = bound.getClass()
                    .getMethod("sampleVolume", classes.bufferClass, classes.volumeClass);
            this.sampleVolume = MethodHandles.lookup()
                    .unreflect(sampleMethod)
                    .bindTo(bound)
                    .asType(MethodType.methodType(void.class, Object.class, Object.class));
            System.out.printf("[density] %-40s compile=%7.2f ms slot=%d%n",
                    label, elapsedNs / 1_000_000.0, slot);
        }

        void verifyAndMeasure(BenchHarness harness) throws ReflectiveOperationException {
            try {
                sampleVolume.invokeExact(buffer, volume);
            } catch (Throwable t) {
                throw new IllegalStateException(label + ": sampleVolume failed", t);
            }
            boolean ok = NoiseNative.eval_density_dag_raw(
                    slot, rustValues,
                    sizeX, sizeY, sizeZ, originX, originY, originZ, 1, 1, 1);
            BenchHarness.check(ok, label + ": eval_density_dag_raw returned false");

            float maxAbsolute = 0.0f;
            for (int i = 0; i < javaValues.length; i++) {
                float difference = Math.abs(javaValues[i] - rustValues[i]);
                if (difference > maxAbsolute) {
                    maxAbsolute = difference;
                }
            }
            BenchHarness.check(maxAbsolute <= 1e-4f,
                    label + ": Java/Rust output mismatch, max diff=" + maxAbsolute);
            System.out.printf("[density] %-40s maxDiff=%.3e%n", label, maxAbsolute);

            harness.measure(
                    label,
                    () -> {
                        try {
                            sampleVolume.invokeExact(buffer, volume);
                        } catch (Throwable t) {
                            throw new IllegalStateException(t);
                        }
                        return Float.floatToIntBits(javaValues[0]);
                    },
                    () -> {
                        if (!NoiseNative.eval_density_dag_raw(
                                slot, rustValues,
                                sizeX, sizeY, sizeZ,
                                originX, originY, originZ, 1, 1, 1)) {
                            throw new IllegalStateException(label + ": eval_density_dag_raw returned false");
                        }
                        return Float.floatToIntBits(rustValues[0]);
                    });
        }
    }

    private static final class Classes {
        final ClassLoader loader;
        final Class<?> dfClass;
        final Class<?> holderClass;
        final Class<?> normalNoiseClass;
        final Class<?> randomSourceClass;
        final Class<?> identifierClass;
        final Class<?> constantClass;
        final Class<?> noiseFunctionClass;
        final Class<?> compileContextClass;
        final Class<?> samplerClass;
        final Class<?> samplerContextClass;
        final Class<?> samplerContextBuilderClass;
        final Class<?> bufferClass;
        final Class<?> volumeClass;
        final Field bufferValues;

        Classes(ClassLoader loader) throws ReflectiveOperationException {
            this.loader = loader;
            this.dfClass = Class.forName(DENSITY_FUNCTION, true, loader);
            this.holderClass = Class.forName("net.minecraft.core.Holder", true, loader);
            this.normalNoiseClass = Class.forName(
                    "net.minecraft.world.level.levelgen.synth.NormalNoise", true, loader);
            this.randomSourceClass = Class.forName("net.minecraft.util.RandomSource", true, loader);
            this.identifierClass = Class.forName("net.minecraft.resources.Identifier", true, loader);
            this.constantClass = Class.forName(
                    "net.minecraft.world.level.levelgen.densityfunction.generator.ConstantFunction",
                    true, loader);
            this.noiseFunctionClass = Class.forName(
                    "net.minecraft.world.level.levelgen.densityfunction.generator.NoiseFunction",
                    true, loader);
            this.compileContextClass = Class.forName(
                    DENSITY_FUNCTION + "$CompileContext", true, loader);
            this.samplerClass = Class.forName(
                    "net.minecraft.world.level.levelgen.densityfunction.DensitySampler", true, loader);
            this.samplerContextClass = Class.forName(
                    "net.minecraft.world.level.levelgen.densityfunction.SamplerContext", true, loader);
            this.samplerContextBuilderClass = Class.forName(
                    "net.minecraft.world.level.levelgen.densityfunction.SamplerContext$Builder",
                    true, loader);
            this.bufferClass = Class.forName(
                    "net.minecraft.world.level.levelgen.densityfunction.DensityBuffer", true, loader);
            this.volumeClass = Class.forName(
                    "net.minecraft.world.level.levelgen.densityfunction.DensityVolume", true, loader);
            this.bufferValues = bufferClass.getDeclaredField("values");
            this.bufferValues.setAccessible(true);
        }

        Object constant(float value) throws ReflectiveOperationException {
            return constantClass.getConstructor(float.class).newInstance(value);
        }

        Object normalNoise(int seed, double... amplitudes) throws ReflectiveOperationException {
            return normalNoiseClass
                    .getMethod("createParity", int.class, double[].class)
                    .invoke(null, seed, amplitudes);
        }

        Object holder(Object value) throws ReflectiveOperationException {
            return holderClass.getMethod("direct", Object.class).invoke(null, value);
        }

        Object noise(Object holder, double xzScale, double yScale, Object zero)
                throws ReflectiveOperationException {
            return noiseFunctionClass
                    .getConstructor(
                            holderClass, double.class, double.class,
                            dfClass, dfClass, dfClass)
                    .newInstance(holder, xzScale, yScale, zero, zero, zero);
        }

        Object invokeDf(Object target, String name, Class<?>[] parameterTypes, Object... args)
                throws ReflectiveOperationException {
            return dfClass.getMethod(name, parameterTypes).invoke(target, args);
        }

        Object samplerContext() throws ReflectiveOperationException {
            Object builder = samplerContextClass.getMethod("builder").invoke(null);
            builder = samplerContextBuilderClass.getMethod("enableCaches").invoke(builder);
            return samplerContextBuilderClass.getMethod("build").invoke(builder);
        }

        Object compileContext() {
            InvocationHandler handler = (proxy, method, args) -> {
                switch (method.getName()) {
                    case "createNoiseSampler": {
                        Object holder = args[0];
                        Object normal = holderClass.getMethod("value").invoke(holder);
                        Object random = randomSourceClass.getMethod("create", long.class)
                                .invoke(null, 0L);
                        return normalNoiseClass.getMethod("create", randomSourceClass)
                                .invoke(normal, random);
                    }
                    case "createRandom": {
                        Object identifier = args[0];
                        long seed = identifier == null ? 0L : identifier.hashCode();
                        return randomSourceClass.getMethod("create", long.class)
                                .invoke(null, seed);
                    }
                    case "createEndIslandRandom":
                        return randomSourceClass.getMethod("create", long.class)
                                .invoke(null, 0L);
                    case "toString":
                        return "CremaBenchmarkCompileContext";
                    case "hashCode":
                        return System.identityHashCode(proxy);
                    case "equals":
                        return proxy == args[0];
                    default:
                        throw new UnsupportedOperationException(method.toString());
                }
            };
            return Proxy.newProxyInstance(loader, new Class<?>[]{compileContextClass}, handler);
        }
    }
}
