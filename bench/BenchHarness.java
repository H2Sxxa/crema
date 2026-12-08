import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.SplittableRandom;

public final class BenchHarness {
    @FunctionalInterface
    public interface Task {
        long run();
    }

    public static final class Options {
        public boolean quick;
        public int rounds;
        public long warmupMs;
        public long targetMs;
        public long seed;
        public int cases;
        public boolean list;
        public final List<String> suites = new ArrayList<>();

        public static Options parse(String[] args) {
            Options options = new Options();
            options.rounds = 7;
            options.warmupMs = 1000;
            options.targetMs = 150;
            options.seed = new SplittableRandom().nextLong();
            options.cases = 8;

            for (String arg : args) {
                if (arg.equals("--quick")) {
                    options.quick = true;
                    options.rounds = 3;
                    options.warmupMs = 300;
                    options.targetMs = 80;
                    options.cases = 3;
                } else if (arg.equals("--list")) {
                    options.list = true;
                } else if (arg.startsWith("--rounds=")) {
                    options.rounds = parseInt(arg, "--rounds=");
                } else if (arg.startsWith("--warmup=")) {
                    options.warmupMs = parseLong(arg, "--warmup=");
                } else if (arg.startsWith("--target=")) {
                    options.targetMs = parseLong(arg, "--target=");
                } else if (arg.startsWith("--seed=")) {
                    options.seed = parseLong(arg, "--seed=");
                } else if (arg.startsWith("--cases=")) {
                    options.cases = parseInt(arg, "--cases=");
                } else if (arg.startsWith("--")) {
                    throw new IllegalArgumentException("Unknown option: " + arg);
                } else {
                    for (String suite : arg.split(",")) {
                        String trimmed = suite.trim();
                        if (!trimmed.isEmpty()) {
                            options.suites.add(trimmed.toLowerCase(Locale.ROOT));
                        }
                    }
                }
            }

            if (options.rounds < 1) {
                throw new IllegalArgumentException("--rounds must be >= 1");
            }
            if (options.warmupMs < 0) {
                throw new IllegalArgumentException("--warmup must be >= 0");
            }
            if (options.targetMs < 1) {
                throw new IllegalArgumentException("--target must be >= 1");
            }
            if (options.cases < 1) {
                throw new IllegalArgumentException("--cases must be >= 1");
            }
            if (options.suites.isEmpty()) {
                options.suites.add("all");
            }
            return options;
        }

        public SplittableRandom random(String suite) {
            long mixed = seed ^ ((long) suite.hashCode() * 0x9E3779B97F4A7C15L);
            return new SplittableRandom(mixed);
        }

        private static int parseInt(String arg, String prefix) {
            try {
                return Integer.parseInt(arg.substring(prefix.length()));
            } catch (NumberFormatException e) {
                throw new IllegalArgumentException("Invalid integer for " + prefix, e);
            }
        }

        private static long parseLong(String arg, String prefix) {
            try {
                return Long.parseLong(arg.substring(prefix.length()));
            } catch (NumberFormatException e) {
                throw new IllegalArgumentException("Invalid integer for " + prefix, e);
            }
        }
    }

    public static final class Stats {
        public final double medianUs;
        public final double maxUs;
        public final double minUs;
        public final double meanUs;

        private Stats(double medianUs, double maxUs, double minUs, double meanUs) {
            this.medianUs = medianUs;
            this.maxUs = maxUs;
            this.minUs = minUs;
            this.meanUs = meanUs;
        }

        public static Stats of(double[] samplesUs) {
            double[] sorted = samplesUs.clone();
            Arrays.sort(sorted);
            int n = sorted.length;
            double median = (n & 1) == 0
                    ? (sorted[n / 2 - 1] + sorted[n / 2]) * 0.5
                    : sorted[n / 2];
            double sum = 0.0;
            for (double value : sorted) {
                sum += value;
            }
            return new Stats(median, sorted[n - 1], sorted[0], sum / n);
        }
    }

    public static final class Comparison {
        public final Stats javaStats;
        public final Stats rustStats;

        private Comparison(Stats javaStats, Stats rustStats) {
            this.javaStats = javaStats;
            this.rustStats = rustStats;
        }

        public double speedup() {
            return javaStats.medianUs / rustStats.medianUs;
        }
    }

    public static final class Cursor {
        private final int size;
        private int index;

        public Cursor(int size) {
            if (size < 1) {
                throw new IllegalArgumentException("Cursor size must be >= 1");
            }
            this.size = size;
        }

        public int next() {
            int value = index;
            index++;
            if (index == size) {
                index = 0;
            }
            return value;
        }
    }

    private static volatile long blackhole;

    private final Options options;

    public BenchHarness(Options options) {
        this.options = options;
    }

    public int cases() {
        return options.cases;
    }

    public SplittableRandom random(String suite) {
        return options.random(suite);
    }

    public static Cursor cursor(int size) {
        return new Cursor(size);
    }

    public void header(String title) {
        System.out.println();
        System.out.println("=== " + title + " ===");
        System.out.printf("%-48s | %10s | %10s | %9s | %10s | %10s%n",
                "Workload", "Java med", "Rust med", "Speedup", "Java max", "Rust max");
        System.out.println("-------------------------------------------------"
                + "+------------+------------+-----------+------------+------------");
    }

    public Comparison measure(String name, Task javaTask, Task rustTask) {
        warm(javaTask);
        warm(rustTask);

        int javaIterations = calibrate(javaTask);
        int rustIterations = calibrate(rustTask);
        double[] javaSamples = new double[options.rounds];
        double[] rustSamples = new double[options.rounds];

        for (int round = 0; round < options.rounds; round++) {
            if ((round & 1) == 0) {
                javaSamples[round] = timeBlock(javaTask, javaIterations);
                rustSamples[round] = timeBlock(rustTask, rustIterations);
            } else {
                rustSamples[round] = timeBlock(rustTask, rustIterations);
                javaSamples[round] = timeBlock(javaTask, javaIterations);
            }
        }

        Stats javaStats = Stats.of(javaSamples);
        Stats rustStats = Stats.of(rustSamples);
        Comparison result = new Comparison(javaStats, rustStats);
        System.out.printf("%-48s | %8.2f us | %8.2f us | %8.2fx | %8.2f us | %8.2f us%n",
                name,
                javaStats.medianUs,
                rustStats.medianUs,
                result.speedup(),
                javaStats.maxUs,
                rustStats.maxUs);
        return result;
    }

    private void warm(Task task) {
        long deadline = System.nanoTime() + options.warmupMs * 1_000_000L;
        long sink = 0L;
        long iterations = 0L;
        do {
            sink ^= task.run();
            iterations++;
        } while (System.nanoTime() < deadline);
        blackhole ^= sink;
        if (iterations == 0L) {
            throw new IllegalStateException("Warmup produced no iterations");
        }
    }

    private int calibrate(Task task) {
        long start = System.nanoTime();
        long elapsed = 0L;
        long sink = 0L;
        long iterations = 0L;
        long batch = 1L;
        while (elapsed < 20_000_000L) {
            for (long i = 0L; i < batch; i++) {
                sink ^= task.run();
            }
            iterations += batch;
            elapsed = System.nanoTime() - start;
            if (elapsed < 5_000_000L) {
                batch = Math.min(batch << 1, 1_000_000L);
            }
        }
        blackhole ^= sink;

        double nsPerOp = (double) elapsed / (double) iterations;
        long targetNs = options.targetMs * 1_000_000L;
        long count = (long) Math.ceil((double) targetNs / Math.max(1.0, nsPerOp));
        return (int) Math.max(1L, Math.min(count, 20_000_000L));
    }

    private double timeBlock(Task task, int iterations) {
        long sink = 0L;
        long start = System.nanoTime();
        for (int i = 0; i < iterations; i++) {
            sink ^= task.run();
        }
        long elapsed = System.nanoTime() - start;
        blackhole ^= sink;
        return (double) elapsed / (double) iterations / 1_000.0;
    }

    public static void check(boolean condition, String message) {
        if (!condition) {
            throw new IllegalStateException(message);
        }
    }

    public static void printSkip(String suite, String reason) {
        System.out.println();
        System.out.println("[skip] " + suite + ": " + reason);
    }
}
