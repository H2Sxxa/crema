import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.core.CremaNative;

import java.util.List;

public final class CremaBenchmark {
    private static final List<String> SUITES = List.of(
            "compression", "bitstorage", "trilinear", "noise", "lighting", "visgraph", "density");

    private CremaBenchmark() {
    }

    public static void main(String[] args) throws Exception {
        BenchHarness.Options options = BenchHarness.Options.parse(args);
        if (options.list) {
            printUsage();
            return;
        }
        if (Runtime.version().feature() < 22) {
            throw new IllegalStateException(
                    "Java 22+ is required for java.lang.foreign; current Java is "
                            + Runtime.version());
        }

        CremaNative.on_loader_init("neoforge");
        CremaConfig.set_master_enabled(true);
        CremaConfig.set_noise_enabled(true);
        CremaConfig.set_biome_enabled(true);
        CremaConfig.set_lighting_enabled(true);
        CremaConfig.set_compression_enabled(true);
        CremaConfig.set_bitstorage_enabled(true);
        CremaConfig.set_meshing_enabled(true);
        CremaConfig.set_occlusion_enabled(true);

        printEnvironment(options);
        BenchHarness harness = new BenchHarness(options);
        boolean all = options.suites.contains("all");

        if (all || options.suites.contains("compression")) {
            harness.header("Compression");
            CompressionBenchmark.run(harness);
        }
        if (all || options.suites.contains("bitstorage")) {
            harness.header("BitStorage");
            BitStorageBenchmark.run(harness);
        }
        if (all || options.suites.contains("trilinear")) {
            harness.header("Trilinear Interpolation");
            TrilinearBenchmark.run(harness);
        }
        if (all || options.suites.contains("noise")) {
            harness.header("Perlin Noise");
            NoiseBenchmark.run(harness);
        }
        if (all || options.suites.contains("lighting")) {
            harness.header("Section Lighting");
            LightingBenchmark.run(harness);
        }
        if (all || options.suites.contains("visgraph")) {
            harness.header("VisGraph BFS");
            VisGraphBenchmark.run(harness);
        }
        if (all || options.suites.contains("density")) {
            harness.header("Density DAG");
            DensityBenchmark.run(harness);
        }
    }

    private static void printEnvironment(BenchHarness.Options options) {
        String rayonThreads = System.getenv("RAYON_NUM_THREADS");
        System.out.println("=== Crema Benchmark ===");
        System.out.println("Java: " + System.getProperty("java.vendor")
                + " " + System.getProperty("java.version")
                + " (" + System.getProperty("java.vm.name") + ")");
        System.out.println("OS: " + System.getProperty("os.name")
                + " " + System.getProperty("os.arch")
                + ", processors=" + Runtime.getRuntime().availableProcessors());
        System.out.println("RAYON_NUM_THREADS=" + rayonThreads
                + ("1".equals(rayonThreads)
                ? " (fair 1-thread mode)"
                : " (WARNING: use 1 for fair head-to-head)"));
        System.out.println("Suites: " + options.suites
                + ", rounds=" + options.rounds
                + ", warmup=" + options.warmupMs + " ms"
                + ", target=" + options.targetMs + " ms"
                + ", cases=" + options.cases
                + ", seed=" + options.seed);
    }

    private static void printUsage() {
        System.out.println("Usage: CremaBenchmark [suite ...] [--quick] [--rounds=N] [--warmup=MS] [--target=MS] [--cases=N] [--seed=N]");
        System.out.println("Suites: all, " + String.join(", ", SUITES));
        System.out.println("Default: all");
        System.out.println("Data suites generate a randomized case corpus; --seed reproduces it and --cases controls its size.");
        System.out.println("The density suite builds one randomized DAG per shape per run.");
        System.out.println("The density suite requires the Minecraft 26.3 client jar and its libraries on the classpath.");
    }
}
