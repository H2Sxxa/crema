import java.util.ArrayList;
import java.util.Arrays;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.locks.ReentrantLock;

import io.github.h2sxxa.crema.scheduler.SchedulerGraph;
import io.github.h2sxxa.crema.scheduler.SchedulerHost;
import io.github.h2sxxa.crema.scheduler.SchedulerNode;
import io.github.h2sxxa.crema.scheduler.SchedulerRuntime;
import net.minecraft.server.level.ChunkGenerationTask;
import net.minecraft.server.level.GeneratingChunkMap;
import net.minecraft.server.level.GenerationChunkHolder;
import net.minecraft.util.StaticCache2D;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.chunk.status.ChunkPyramid;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.level.chunk.status.ChunkStep;

/**
 * Headless overhead benchmark for the real Crema scheduler classes.
 *
 * <p>Fake {@code applyStep} hooks complete immediately, so the measured time is
 * graph construction, heap/node bookkeeping, callbacks, and lock contention
 * rather than worldgen work. The run is intended to expose scheduler overhead
 * scaling without starting Minecraft.
 */
final class SchedulerOverheadBench {
    private static final int[] GRIDS = {4, 8, 12};
    private static final int[] WORKERS = {1, 2, 4, 8, 16, 32};
    private static final int WARMUP = 3;
    private static final int ROUNDS = 9;
    private static final int CORE_ROUNDS = 160;

    private SchedulerOverheadBench() {
    }

    static void run(List<ChunkStatus> statuses) throws Exception {
        for (int i = 0; i < 3; i++) {
            RoundResult ignored = runRound(statuses, 12, 8);
        }
        System.out.println("SchedulerOverheadBench: fake applyStep; reports scheduler overhead only");
        System.out.println(
                "Build-only graph expansion (single thread, no workers)");
        System.out.println("grid | tasks | nodes | median ms | per-task us | per-node us");
        for (int grid : GRIDS) {
            for (int i = 0; i < WARMUP; i++) {
                BuildResult ignored = runBuildOnly(statuses, grid);
            }
            double[] times = new double[ROUNDS];
            BuildResult last = null;
            for (int i = 0; i < ROUNDS; i++) {
                last = runBuildOnly(statuses, grid);
                times[i] = last.millis;
            }
            Arrays.sort(times);
            double median = times[ROUNDS / 2];
            System.out.printf(
                    "%4d | %5d | %5d | %9.3f | %11.2f | %11.3f%n",
                    grid,
                    grid * grid,
                    last.nodes,
                    median,
                    median * 1000.0 / (grid * grid),
                    median * 1000.0 / Math.max(1, last.nodes));
        }
        System.out.println();
        System.out.println("Concurrent submit + execute (workers already waiting before submit)");
        System.out.println(
                "grid | tasks | nodes | workers | submit ms | total ms | per-task us | per-node us");
        for (int grid : GRIDS) {
            for (int workers : WORKERS) {
                for (int i = 0; i < WARMUP; i++) {
                    RoundResult ignored = runRound(statuses, grid, workers);
                }
                double[] times = new double[ROUNDS];
                double[] submitTimes = new double[ROUNDS];
                RoundResult last = null;
                for (int i = 0; i < ROUNDS; i++) {
                    last = runRound(statuses, grid, workers);
                    times[i] = last.millis;
                    submitTimes[i] = last.submitMillis;
                }
                Arrays.sort(times);
                Arrays.sort(submitTimes);
                double median = times[ROUNDS / 2];
                double submitMedian = submitTimes[ROUNDS / 2];
                System.out.printf(
                        "%4d | %5d | %5d | %7d | %9.3f | %8.3f | %11.2f | %11.3f%n",
                        grid,
                        grid * grid,
                        last.nodes,
                        workers,
                        submitMedian,
                        median,
                        median * 1000.0 / (grid * grid),
                        median * 1000.0 / Math.max(1, last.nodes));
            }
        }
    }

    static void profile(List<ChunkStatus> statuses) throws Exception {
        for (int i = 0; i < 20; i++) {
            RoundResult ignored = runRound(statuses, 12, 1);
        }
        for (int i = 0; i < 500; i++) {
            RoundResult ignored = runRound(statuses, 12, 1);
        }
        System.out.println("SchedulerOverheadBench: profile pass complete");
    }

    static void runCore(List<ChunkStatus> statuses) throws Exception {
        for (int i = 0; i < 20; i++) {
            RoundResult ignored = runRound(statuses, 12, 1);
        }
        double[] walls = new double[CORE_ROUNDS];
        for (int i = 0; i < CORE_ROUNDS; i++) {
            RoundResult result = runRound(statuses, 12, 1);
            walls[i] = result.millis;
        }
        Arrays.sort(walls);
        System.out.printf(
                "SchedulerOverheadBench core 12x12 1 worker:"
                        + " min %.3f ms, p10 %.3f ms, median %.3f ms%n",
                walls[0],
                walls[CORE_ROUNDS / 10],
                walls[CORE_ROUNDS / 2]);
    }

    private static BuildResult runBuildOnly(List<ChunkStatus> statuses, int grid) {
        initHost();
        SchedulerProbeHooks.reset();
        BenchChunkMap chunkMap = new BenchChunkMap();
        SchedulerRuntime runtime = new SchedulerRuntime(
                chunkMap,
                statuses,
                ChunkPyramid.GENERATION_PYRAMID,
                ChunkPyramid.LOADING_PYRAMID);
        List<ChunkGenerationTask> tasks = createTasks(chunkMap, grid);
        long startNanos = System.nanoTime();
        for (ChunkGenerationTask task : tasks) {
            SchedulerHost.lock();
            try {
                SchedulerGraph.submit_task_locked(runtime, task);
            } finally {
                SchedulerHost.unlock();
            }
        }
        long elapsedNanos = System.nanoTime() - startNanos;
        return new BuildResult(elapsedNanos / 1_000_000.0, runtime.active_nodes);
    }

    private static RoundResult runRound(
            List<ChunkStatus> statuses, int grid, int workers) throws Exception {
        initHost();
        SchedulerProbeHooks.reset();
        BenchChunkMap chunkMap = new BenchChunkMap();
        SchedulerRuntime runtime = new SchedulerRuntime(
                chunkMap,
                statuses,
                ChunkPyramid.GENERATION_PYRAMID,
                ChunkPyramid.LOADING_PYRAMID);
        List<ChunkGenerationTask> tasks = createTasks(chunkMap, grid);

        CountDownLatch ready = new CountDownLatch(workers);
        CountDownLatch done = new CountDownLatch(workers);
        AtomicBoolean submitted = new AtomicBoolean(false);
        AtomicReference<Throwable> failure = new AtomicReference<>();
        List<Thread> threads = new ArrayList<>(workers);
        for (int i = 0; i < workers; i++) {
            Thread thread = new Thread(() -> {
                ready.countDown();
                try {
                    runWorker(runtime, submitted);
                } catch (Throwable error) {
                    failure.compareAndSet(null, error);
                } finally {
                    done.countDown();
                }
            }, "sched-overhead-" + i);
            thread.setDaemon(true);
            thread.start();
            threads.add(thread);
        }
        ready.await();
        long startNanos = System.nanoTime();
        for (ChunkGenerationTask task : tasks) {
            SchedulerHost.lock();
            try {
                SchedulerGraph.submit_task_locked(runtime, task);
            } finally {
                SchedulerHost.unlock();
            }
        }
        long submitNanos = System.nanoTime() - startNanos;
        SchedulerHost.lock();
        try {
            submitted.set(true);
            SchedulerHost.CONDITION.signalAll();
        } finally {
            SchedulerHost.unlock();
        }
        done.await();
        long elapsedNanos = System.nanoTime() - startNanos;
        for (Thread thread : threads) {
            thread.join();
        }
        Throwable error = failure.get();
        if (error != null) {
            throw new IllegalStateException("Scheduler overhead worker failed", error);
        }
        if (runtime.active_nodes != 0 || runtime.active_tasks != 0) {
            throw new IllegalStateException(
                    "Scheduler did not finish: active_nodes=" + runtime.active_nodes
                            + " active_tasks=" + runtime.active_tasks);
        }
        int nodes = 0;
        for (ProbeGenerationChunkHolder holder : chunkMap.holders.values()) {
            for (ChunkStatus status : statuses) {
                if (holder.isCompleted(status)) {
                    nodes++;
                }
            }
        }
        return new RoundResult(
                submitNanos / 1_000_000.0,
                elapsedNanos / 1_000_000.0,
                nodes);
    }

    private static List<ChunkGenerationTask> createTasks(
            BenchChunkMap chunkMap, int grid) {
        List<ChunkGenerationTask> tasks = new ArrayList<>(grid * grid);
        for (int z = 0; z < grid; z++) {
            for (int x = 0; x < grid; x++) {
                tasks.add(ChunkGenerationTask.create(
                        chunkMap, ChunkStatus.FULL, new ChunkPos(x, z)));
            }
        }
        return tasks;
    }

    private static void runWorker(
            SchedulerRuntime runtime, AtomicBoolean submitted) throws InterruptedException {
        SchedulerHost.lock();
        try {
            while (true) {
                Object popped = SchedulerHost.pop_ready_locked();
                if (popped != null) {
                    SchedulerHost.unlock();
                    try {
                        SchedulerGraph.execute_node((SchedulerNode) popped);
                    } finally {
                        SchedulerHost.lock();
                    }
                    continue;
                }
                if (submitted.get() && runtime.active_nodes == 0 && runtime.active_tasks == 0) {
                    SchedulerHost.CONDITION.signalAll();
                    return;
                }
                SchedulerHost.WAITING_WORKERS = SchedulerHost.WAITING_WORKERS + 1;
                try {
                    SchedulerHost.CONDITION.await();
                } finally {
                    SchedulerHost.WAITING_WORKERS = SchedulerHost.WAITING_WORKERS - 1;
                }
            }
        } finally {
            SchedulerHost.unlock();
        }
    }

    private static void initHost() {
        SchedulerHost.LOCK = new ReentrantLock();
        SchedulerHost.CONDITION = SchedulerHost.LOCK.newCondition();
        SchedulerHost.READY = new ArrayList<>();
        SchedulerHost.RUNTIMES = new IdentityHashMap<>();
        SchedulerHost.TASKS_BY_JAVA = new IdentityHashMap<>();
        SchedulerHost.NEXT_SEQ = 0L;
        SchedulerHost.STARTED = true;
        SchedulerHost.WAITING_WORKERS = 0;
    }

    private static final class RoundResult {
        final double submitMillis;
        final double millis;
        final int nodes;

        RoundResult(double submitMillis, double millis, int nodes) {
            this.submitMillis = submitMillis;
            this.millis = millis;
            this.nodes = nodes;
        }
    }

    private static final class BuildResult {
        final double millis;
        final int nodes;

        BuildResult(double millis, int nodes) {
            this.millis = millis;
            this.nodes = nodes;
        }
    }

    private static final class BenchChunkMap implements GeneratingChunkMap {
        final Map<Long, ProbeGenerationChunkHolder> holders = new LinkedHashMap<>();

        @Override
        public GenerationChunkHolder acquireGeneration(long packed) {
            return holders.computeIfAbsent(packed, key -> {
                int x = ChunkPos.getX(key);
                int z = ChunkPos.getZ(key);
                return new ProbeGenerationChunkHolder(new ChunkPos(x, z), null, 0);
            });
        }

        @Override
        public void releaseGeneration(GenerationChunkHolder holder) {
        }

        @Override
        public CompletableFuture<net.minecraft.world.level.chunk.ChunkAccess> applyStep(
                GenerationChunkHolder holder,
                ChunkStep step,
                StaticCache2D<GenerationChunkHolder> cache) {
            throw new UnsupportedOperationException("Holder fake handles applyStep directly");
        }

        @Override
        public ChunkGenerationTask scheduleGenerationTask(
                ChunkStatus status, ChunkPos pos) {
            throw new UnsupportedOperationException();
        }

        @Override
        public void runGenerationTasks() {
            throw new UnsupportedOperationException();
        }
    }
}
