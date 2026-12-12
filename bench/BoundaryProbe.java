import io.github.h2sxxa.crema.core.CremaConfig;
import io.github.h2sxxa.crema.core.CremaNative;
import io.github.h2sxxa.crema.engine.NoiseNative;

/**
 * Measures the pure FFM boundary cost of the production by-hash density path.
 *
 * <p>A bogus identity hash misses the DAG cache, so the native side performs
 * the lookup and returns {@code -1} without running a kernel. This isolates the
 * per-volume downcall and cache scan from the density math.
 *
 * <p>Run with:
 * <pre>
 * java --enable-native-access=ALL-UNNAMED \
 *     -cp "target/bench;target/crema-universal.jar" BoundaryProbe
 * </pre>
 */
public final class BoundaryProbe {
    private static volatile long sink;

    private BoundaryProbe() {
    }

    public static void main(String[] args) {
        CremaNative.on_loader_init("neoforge");
        CremaConfig.set_master_enabled(true);
        CremaConfig.set_noise_enabled(true);

        float[] dst = new float[1];
        int bogus = 0x13572468;
        int probe = NoiseNative.eval_density_dag_raw_by_hash(
                bogus, dst, 1, 1, 1, 0, 0, 0, 1, 1, 1);
        if (probe != -1) {
            throw new IllegalStateException("expected cache miss -1, got " + probe);
        }

        int warmup = 200_000;
        int iterations = 1_000_000;
        int rounds = 7;
        for (int i = 0; i < warmup; i++) {
            sink += NoiseNative.eval_density_dag_raw_by_hash(
                    bogus, dst, 1, 1, 1, 0, 0, 0, 1, 1, 1);
            sink += NoiseNative.get_density_dag_slot_raw(bogus, 1, 1, 1);
            if (NoiseNative.eval_density_dag_raw(
                    -1, dst, 1, 1, 1, 0, 0, 0, 1, 1, 1)) {
                throw new IllegalStateException();
            }
        }

        double[] byHash = new double[rounds];
        double[] slotLookup = new double[rounds];
        double[] rawLookup = new double[rounds];
        for (int round = 0; round < rounds; round++) {
            long t0 = System.nanoTime();
            for (int i = 0; i < iterations; i++) {
                sink += NoiseNative.eval_density_dag_raw_by_hash(
                        bogus, dst, 1, 1, 1, 0, 0, 0, 1, 1, 1);
            }
            long t1 = System.nanoTime();
            for (int i = 0; i < iterations; i++) {
                sink += NoiseNative.get_density_dag_slot_raw(bogus, 1, 1, 1);
            }
            long t2 = System.nanoTime();
            for (int i = 0; i < iterations; i++) {
                if (NoiseNative.eval_density_dag_raw(
                        -1, dst, 1, 1, 1, 0, 0, 0, 1, 1, 1)) {
                    throw new IllegalStateException();
                }
            }
            long t3 = System.nanoTime();
            byHash[round] = (t1 - t0) / (double) iterations;
            slotLookup[round] = (t2 - t1) / (double) iterations;
            rawLookup[round] = (t3 - t2) / (double) iterations;
        }

        System.out.printf(
                "eval_density_dag_raw_by_hash(miss): median %.1f ns/call%n",
                median(byHash));
        System.out.printf(
                "get_density_dag_slot_raw(miss):      median %.1f ns/call%n",
                median(slotLookup));
        System.out.printf(
                "eval_density_dag_raw(bad slot):      median %.1f ns/call%n",
                median(rawLookup));
        System.out.printf(
                "old two-call path:                   median %.1f ns/call%n",
                median(slotLookup) + median(rawLookup));
        System.out.println("sink=" + sink);
    }

    private static double median(double[] values) {
        double[] copy = values.clone();
        java.util.Arrays.sort(copy);
        return copy[copy.length / 2];
    }
}
