import java.io.File;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.net.MalformedURLException;
import java.net.URL;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.locks.ReentrantLock;

import io.github.h2sxxa.crema.scheduler.SchedulerGraph;
import io.github.h2sxxa.crema.scheduler.SchedulerHost;
import io.github.h2sxxa.crema.scheduler.SchedulerNode;
import io.github.h2sxxa.crema.scheduler.SchedulerQueue;
import io.github.h2sxxa.crema.scheduler.SchedulerRuntime;
import io.github.h2sxxa.crema.scheduler.SchedulerWorker;
import net.minecraft.SharedConstants;
import net.minecraft.server.Bootstrap;
import net.minecraft.server.level.ChunkGenerationTask;
import net.minecraft.server.level.GeneratingChunkMap;
import net.minecraft.server.level.GenerationChunkHolder;
import net.minecraft.util.StaticCache2D;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.chunk.status.ChunkDependencies;
import net.minecraft.world.level.chunk.status.ChunkPyramid;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.level.chunk.status.ChunkStep;

/**
 * Parity probe for Crema's worldgen DAG scheduler.
 *
 * <p>Loads the real Crema scheduler classes in an isolated class loader whose
 * Minecraft holder/task classes are patched with the same bridge methods the
 * production Mixins add. The probe then drives the actual scheduler state
 * machine headlessly and compares it with an independent vanilla layer model.
 * It verifies:
 * <ul>
 *   <li>layer radii and EMPTY load/generate two-phase decisions;</li>
 *   <li>per-holder GEN/LOAD step selection;</li>
 *   <li>scheduler node sets equal vanilla layer expansion;</li>
 *   <li>direct dependency edges are closed and acyclic;</li>
 *   <li>FEATURES write-surface conflicts are ordered by deterministic rank.</li>
 *   <li>replaced chunk holders are not hidden by stale grid nodes.</li>
 * </ul>
 */
public final class SchedulerGraphProbe {
    private static List<ChunkStatus> STATUSES;
    private static int FEATURE_INDEX;
    private static int CHECKS;

    private SchedulerGraphProbe() {
    }

    public static void main(String[] args) throws Exception {
        if (!"true".equals(System.getProperty("crema.probe.child"))) {
            launchInPatchedLoader(args);
            return;
        }
        runProbe(args);
    }

    private static void launchInPatchedLoader(String[] args) throws Exception {
        String classpath = System.getProperty("java.class.path", "");
        String[] entries = classpath.split(java.util.regex.Pattern.quote(File.pathSeparator));
        List<URL> urls = new ArrayList<>();
        for (String entry : entries) {
            if (entry.isEmpty()) {
                continue;
            }
            try {
                urls.add(new File(entry).toURI().toURL());
            } catch (MalformedURLException exception) {
                throw new IllegalStateException("Invalid classpath entry: " + entry, exception);
            }
        }
        try (SchedulerProbeClassLoader loader =
                new SchedulerProbeClassLoader(urls.toArray(URL[]::new))) {
            Class<?> probe = Class.forName("SchedulerGraphProbe", true, loader);
            Method main = probe.getMethod("main", String[].class);
            String previous = System.getProperty("crema.probe.child");
            System.setProperty("crema.probe.child", "true");
            try {
                main.invoke(null, (Object) args);
            } catch (InvocationTargetException exception) {
                Throwable cause = exception.getCause();
                if (cause instanceof Exception error) {
                    throw error;
                }
                if (cause instanceof Error error) {
                    throw error;
                }
                throw exception;
            } finally {
                if (previous == null) {
                    System.clearProperty("crema.probe.child");
                } else {
                    System.setProperty("crema.probe.child", previous);
                }
            }
        }
    }

    private static void runProbe(String[] args) throws Exception {
        ClassLoader previousLoader = Thread.currentThread().getContextClassLoader();
        Thread.currentThread().setContextClassLoader(
                SchedulerGraphProbe.class.getClassLoader());
        try {
            SharedConstants.tryDetectVersion();
            Bootstrap.bootStrap();
        } finally {
            Thread.currentThread().setContextClassLoader(previousLoader);
        }
        STATUSES = ChunkStatus.getStatusList();
        FEATURE_INDEX = ChunkStatus.FEATURES.getIndex();
        for (String arg : args) {
            if ("--bench-overhead".equals(arg)) {
                SchedulerOverheadBench.run(STATUSES);
                return;
            }
            if ("--profile-overhead".equals(arg)) {
                SchedulerOverheadBench.profile(STATUSES);
                return;
            }
            if ("--profile-contention".equals(arg)) {
                SchedulerOverheadBench.profileContention(STATUSES);
                return;
            }
            if ("--bench-core".equals(arg)) {
                SchedulerOverheadBench.runCore(STATUSES);
                return;
            }
            if ("--bench-mixed".equals(arg)) {
                SchedulerOverheadBench.runMixedCore(STATUSES);
                return;
            }
        }
        if (Boolean.getBoolean("crema.dump.radii")) {
            dumpRadii();
        }
        verifyPyramidTables();
        verifyStepTables();
        verifySingleTaskScenarios();
        verifyOverlappingTaskGraph();
        verifyFarCoordinateFallback();
        verifyHolderReplacement();
        verifyHolderReset();
        verifyCancelledTask();
        verifyCancelledAfterSubmit();
        verifyFailureAndClose();
        verifyConcurrentStress();
        verifyProductionWorkerLoop();
        verifyAsyncCompletionDrain();
        System.out.println("SchedulerGraphProbe: " + CHECKS + " checks passed");
    }

    private static void verifyAsyncCompletionDrain() throws Exception {
        initHost();
        ProbeChunkMap chunkMap = new ProbeChunkMap(new PersistedMap());
        SchedulerRuntime runtime = new SchedulerRuntime(
                chunkMap,
                STATUSES,
                ChunkPyramid.GENERATION_PYRAMID,
                ChunkPyramid.LOADING_PYRAMID);
        runtime.active_nodes = 1;
        SchedulerNode node = new SchedulerNode(
                runtime, null, 0, -1, null, null, 0L, 0L, 0L, 0);
        SchedulerHost.LOCK.lock();
        Thread completer;
        try {
            completer = new Thread(
                    () -> SchedulerHost.complete_node_async(node, true),
                    "crema-async-completion-probe");
            completer.start();
            check(SchedulerHost.COMPLETIONS.isEmpty(),
                    "async completion entered queue unexpectedly");
            long deadline = System.nanoTime() + 5_000_000_000L;
            while (SchedulerHost.COMPLETIONS.isEmpty()) {
                if (System.nanoTime() >= deadline) {
                    throw new IllegalStateException("async completion was not queued");
                }
                Thread.sleep(1);
            }
            Thread.sleep(20);
            check(completer.isAlive(),
                    "async completion returned while scheduler lock was held");
        } finally {
            SchedulerHost.LOCK.unlock();
        }
        completer.join(5_000);
        check(!completer.isAlive(), "async completion did not finish after unlock");
        SchedulerHost.lock();
        try {
            check(SchedulerHost.COMPLETIONS.isEmpty(),
                    "async completion left queued after drain");
            check(node.state == 3, "async completion did not settle node");
            check(runtime.active_nodes == 0, "async completion did not settle runtime");
        } finally {
            SchedulerHost.unlock();
        }
    }

    private static void verifyPyramidTables() {
        int[] expectedGenEmpty = {0, 0, 8, 8, 9, 10, 10, 11, 11, 11};
        int[] expectedLoadEmpty = {0, 0, 0, 0, 0, 0, 0, 1, 1, 1};
        for (int i = 0; i < STATUSES.size(); i++) {
            ChunkStatus status = STATUSES.get(i);
            int gen = ChunkPyramid.GENERATION_PYRAMID.getStepTo(status)
                    .getAccumulatedRadiusOf(ChunkStatus.EMPTY);
            int load = ChunkPyramid.LOADING_PYRAMID.getStepTo(status)
                    .getAccumulatedRadiusOf(ChunkStatus.EMPTY);
            check(gen == expectedGenEmpty[i], "generation EMPTY radius @" + status + " = " + gen);
            check(load == expectedLoadEmpty[i], "loading EMPTY radius @" + status + " = " + load);
        }
    }

    private static void verifyStepTables() {
        for (int i = 0; i < STATUSES.size(); i++) {
            ChunkStatus status = STATUSES.get(i);
            ChunkStep genStep = ChunkPyramid.GENERATION_PYRAMID.getStepTo(status);
            ChunkStep loadStep = ChunkPyramid.LOADING_PYRAMID.getStepTo(status);
            ChunkDependencies genDeps = genStep.directDependencies();
            ChunkDependencies loadDeps = loadStep.directDependencies();
            if (i == 0) {
                check(genDeps.size() == 0, "generation EMPTY has no dependencies");
                check(loadDeps.size() == 0, "loading EMPTY has no dependencies");
            } else {
                check(genDeps.size() > 0, "generation step has dependencies @" + status);
                check(loadDeps.size() > 0, "loading step has dependencies @" + status);
                check(genDeps.get(0) == status.getParent(),
                        "generation step parent dependency @" + status);
                check(loadDeps.get(0) == status.getParent(),
                        "loading step parent dependency @" + status);
            }
            int genWrite = genStep.blockStateWriteRadius();
            int loadWrite = loadStep.blockStateWriteRadius();
            if (status == ChunkStatus.FEATURES) {
                check(genWrite == 1, "FEATURES write radius is 1");
            } else {
                check(genWrite <= 0, "only FEATURES generation writes across chunks @" + status);
            }
            check(loadWrite <= 0, "loading steps never write block states @" + status);
        }
    }

    private static void dumpRadii() {
        for (int targetIndex = 0; targetIndex < STATUSES.size(); targetIndex++) {
            ChunkStatus target = STATUSES.get(targetIndex);
            ChunkStep step = ChunkPyramid.GENERATION_PYRAMID.getStepTo(target);
            StringBuilder builder = new StringBuilder(target.getName()).append(" radii:");
            for (int statusIndex = 0; statusIndex <= targetIndex; statusIndex++) {
                ChunkStatus status = STATUSES.get(statusIndex);
                builder.append(' ')
                        .append(status.getName().replace("minecraft:", ""))
                        .append('=')
                        .append(step.getAccumulatedRadiusOf(status));
            }
            System.out.println(builder
                    + " genWrite=" + step.blockStateWriteRadius()
                    + " loadWrite=" + ChunkPyramid.LOADING_PYRAMID.getStepTo(target)
                            .blockStateWriteRadius());
            System.out.println("  loadDirect=" + ChunkPyramid.LOADING_PYRAMID.getStepTo(target)
                    .directDependencies().asList());
            System.out.println("  loadAccum=" + ChunkPyramid.LOADING_PYRAMID.getStepTo(target)
                    .accumulatedDependencies().asList());
            System.out.println("  genDirect=" + ChunkPyramid.GENERATION_PYRAMID.getStepTo(target)
                    .directDependencies().asList());
            System.out.println("  genAccum=" + ChunkPyramid.GENERATION_PYRAMID.getStepTo(target)
                    .accumulatedDependencies().asList());
        }
    }

    private static void verifySingleTaskScenarios() {
        for (int i = 0; i < STATUSES.size(); i++) {
            for (int j = 0; j < STATUSES.size(); j++) {
                ChunkStatus target = STATUSES.get(i);
                ChunkStatus saved = STATUSES.get(j);
                PersistedMap uniform = new PersistedMap();
                for (int dx = -1; dx <= 1; dx++) {
                    for (int dz = -1; dz <= 1; dz++) {
                        uniform.set(dx, dz, saved);
                    }
                }
                PersistedMap centerOnly = new PersistedMap();
                centerOnly.set(0, 0, saved);
                verifySingleTask(target, saved.getName(), "uniform", uniform);
                verifySingleTask(target, saved.getName(), "center", centerOnly);
            }
        }
        for (int i = 0; i < STATUSES.size(); i++) {
            verifySingleTask(STATUSES.get(i), "none", "fresh", new PersistedMap());
        }
    }

    private static void verifySingleTask(
            ChunkStatus target, String savedName, String shape, PersistedMap snapshot) {
        List<TaskSpec> tasks = List.of(new TaskSpec(0, 0, 0, target));
        GraphModel model = buildGraph(tasks, snapshot);
        check(model.errors.isEmpty(),
                "target=" + target.getName() + " saved=" + savedName
                        + " shape=" + shape + " errors=" + model.errors);
        check(model.nodes.size() > 0,
                "single-task nodes present target=" + target + " shape=" + shape);
        check(model.claimCounts.size() == 1 && model.claimCounts.get(0L) == 1,
                "single task claim release");
        runActualScheduler(tasks, snapshot, model);
    }

    private static void verifyOverlappingTaskGraph() {
        PersistedMap persisted = new PersistedMap();
        persisted.set(0, 0, ChunkStatus.BIOMES);
        persisted.set(1, 0, ChunkStatus.TERRAIN);
        persisted.set(0, 1, ChunkStatus.FULL);
        persisted.set(1, 1, ChunkStatus.STRUCTURE_REFERENCES);

        List<TaskSpec> tasks = new ArrayList<>();
        long seq = 0;
        for (int z = 0; z < 4; z++) {
            for (int x = 0; x < 4; x++) {
                ChunkStatus target = switch ((x + z) % 4) {
                    case 0 -> ChunkStatus.FULL;
                    case 1 -> ChunkStatus.LIGHT;
                    case 2 -> ChunkStatus.FEATURES;
                    default -> ChunkStatus.TERRAIN;
                };
                tasks.add(new TaskSpec(seq++, x, z, target));
            }
        }
        GraphModel model = buildGraph(tasks, persisted);
        check(model.errors.isEmpty(), "overlap graph errors: " + model.errors);
        check(model.cycleFree, "overlap graph has cycles");
        check(model.claimCounts.size() == tasks.size(), "claim registered for every task");
        for (Map.Entry<Long, Integer> entry : model.claimCounts.entrySet()) {
            check(entry.getValue() == 1, "claim count for task " + entry.getKey());
        }
        int featurePairs = 0;
        List<GraphNode> features = new ArrayList<>();
        for (GraphNode node : model.nodes.values()) {
            if (node.key.statusIndex == FEATURE_INDEX) {
                features.add(node);
            }
        }
        for (int i = 0; i < features.size(); i++) {
            for (int j = i + 1; j < features.size(); j++) {
                GraphNode a = features.get(i);
                GraphNode b = features.get(j);
                if (overlaps(a, b)) {
                    featurePairs++;
                    check(a.featureRank != b.featureRank,
                            "feature ranks must be unique");
                    GraphNode low = writeBefore(a, b) ? a : b;
                    GraphNode high = writeBefore(a, b) ? b : a;
                    check(high.deps.contains(low.key),
                            "feature conflict ordered " + low + " -> " + high);
                }
            }
        }
        check(featurePairs > 0, "overlap scenario contains feature write conflicts");
        System.out.printf(
                "overlap: tasks=%d nodes=%d featurePairs=%d%n",
                tasks.size(), model.nodes.size(), featurePairs);
        runActualScheduler(tasks, persisted, model);
    }

    private static void verifyFarCoordinateFallback() {
        PersistedMap persisted = new PersistedMap();
        persisted.set(100, 0, ChunkStatus.BIOMES);
        persisted.set(101, 0, ChunkStatus.TERRAIN);
        persisted.set(100, 1, ChunkStatus.STRUCTURE_REFERENCES);

        List<TaskSpec> tasks = new ArrayList<>();
        tasks.add(new TaskSpec(0, 0, 0, ChunkStatus.FULL));
        tasks.add(new TaskSpec(1, 100, 0, ChunkStatus.FULL));
        tasks.add(new TaskSpec(2, 100, 1, ChunkStatus.LIGHT));
        tasks.add(new TaskSpec(3, 0, 100, ChunkStatus.FEATURES));

        GraphModel model = buildGraph(tasks, persisted);
        check(model.errors.isEmpty(), "far-coordinate graph errors: " + model.errors);
        check(model.cycleFree, "far-coordinate graph has cycles");
        check(model.claimCounts.size() == tasks.size(), "far claim registered for every task");
        for (Map.Entry<Long, Integer> entry : model.claimCounts.entrySet()) {
            check(entry.getValue() == 1, "far claim count for task " + entry.getKey());
        }
        runActualScheduler(tasks, persisted, model);
    }

    private static void verifyHolderReplacement() {
        initHost();
        SchedulerProbeHooks.reset();
        ProbeChunkMap chunkMap = new ProbeChunkMap(new PersistedMap());
        SchedulerRuntime runtime = newRuntime(chunkMap);
        ChunkGenerationTask first = ChunkGenerationTask.create(
                chunkMap, ChunkStatus.FULL, new ChunkPos(0, 0));
        SchedulerGraph.submit_task_locked(runtime, first);

        ProbeGenerationChunkHolder original = (ProbeGenerationChunkHolder)
                chunkMap.acquireGeneration(ChunkPos.pack(5, 5));
        int guard = 0;
        while (!original.isCompleted(ChunkStatus.STRUCTURE_STARTS)) {
            SchedulerHost.lock();
            Object popped = SchedulerHost.pop_ready_locked();
            SchedulerHost.unlock();
            check(popped != null, "holder replacement setup stalled before STARTS");
            SchedulerGraph.execute_node((SchedulerNode) popped);
            guard++;
            check(guard < 1_000_000, "holder replacement setup exceeded guard");
        }
        check(runtime.active_nodes > 0 || runtime.active_tasks > 0,
                "holder replacement setup finished before replacement");

        ProbeGenerationChunkHolder replacement = chunkMap.replaceHolder(5, 5);
        ChunkGenerationTask second = ChunkGenerationTask.create(
                chunkMap, ChunkStatus.FULL, new ChunkPos(5, 5));
        SchedulerGraph.submit_task_locked(runtime, second);
        driveActual(5_000_000);

        check(replacement.isCompleted(ChunkStatus.STRUCTURE_STARTS),
                "replacement holder STARTS must execute");
        check(replacement.isCompleted(ChunkStatus.FULL),
                "replacement holder FULL must complete");
        check(original.isCompleted(ChunkStatus.STRUCTURE_STARTS),
                "original holder STARTS remains completed");
        check(SchedulerProbeHooks.RELEASES.getOrDefault(first, 0) == 1,
                "first holder-replacement task releases claim once");
        check(SchedulerProbeHooks.RELEASES.getOrDefault(second, 0) == 1,
                "second holder-replacement task releases claim once");
        check(runtime.active_nodes == 0 && runtime.active_tasks == 0,
                "holder replacement runtime idle");
    }

    private static void verifyHolderReset() {
        initHost();
        SchedulerProbeHooks.reset();
        ProbeChunkMap chunkMap = new ProbeChunkMap(new PersistedMap());
        SchedulerRuntime runtime = newRuntime(chunkMap);
        ChunkGenerationTask first = ChunkGenerationTask.create(
                chunkMap, ChunkStatus.TERRAIN, new ChunkPos(0, 0));
        ChunkGenerationTask keepAlive = ChunkGenerationTask.create(
                chunkMap, ChunkStatus.FULL, new ChunkPos(20, 0));
        SchedulerGraph.submit_task_locked(runtime, first);
        SchedulerGraph.submit_task_locked(runtime, keepAlive);

        int guard = 0;
        while (!SchedulerProbeHooks.RELEASES.containsKey(first)) {
            SchedulerHost.lock();
            Object popped = SchedulerHost.pop_ready_locked();
            SchedulerHost.unlock();
            check(popped != null, "holder reset setup stalled before first task release");
            SchedulerGraph.execute_node((SchedulerNode) popped);
            guard++;
            check(guard < 2_000_000, "holder reset setup exceeded guard");
        }
        check(runtime.active_tasks > 0, "holder reset runtime became idle before reset");

        ProbeGenerationChunkHolder reused = (ProbeGenerationChunkHolder)
                chunkMap.acquireGeneration(ChunkPos.pack(5, 5));
        check(reused.isCompleted(ChunkStatus.STRUCTURE_STARTS),
                "holder reset setup missing STARTS");
        reused.reset();
        ChunkGenerationTask third = ChunkGenerationTask.create(
                chunkMap, ChunkStatus.FULL, new ChunkPos(5, 5));
        SchedulerGraph.submit_task_locked(runtime, third);
        driveActual(5_000_000);

        check(reused.isCompleted(ChunkStatus.STRUCTURE_STARTS),
                "reused holder STARTS must execute after reset");
        check(reused.isCompleted(ChunkStatus.FULL),
                "reused holder FULL must complete after reset");
        check(SchedulerProbeHooks.RELEASES.getOrDefault(first, 0) == 1,
                "first holder-reset task releases claim once");
        check(SchedulerProbeHooks.RELEASES.getOrDefault(keepAlive, 0) == 1,
                "keep-alive holder-reset task releases claim once");
        check(SchedulerProbeHooks.RELEASES.getOrDefault(third, 0) == 1,
                "third holder-reset task releases claim once");
        check(runtime.active_nodes == 0 && runtime.active_tasks == 0,
                "holder reset runtime idle");
    }

    private static void verifyCancelledTask() {
        initHost();
        SchedulerProbeHooks.reset();
        ProbeChunkMap chunkMap = new ProbeChunkMap(new PersistedMap());
        SchedulerRuntime runtime = new SchedulerRuntime(
                chunkMap,
                STATUSES,
                ChunkPyramid.GENERATION_PYRAMID,
                ChunkPyramid.LOADING_PYRAMID);
        ChunkGenerationTask task = ChunkGenerationTask.create(
                chunkMap, ChunkStatus.FULL, new ChunkPos(0, 0));
        task.markForCancellation();
        SchedulerGraph.submit_task_locked(runtime, task);
        check(runtime.active_tasks == 0, "cancelled task active_tasks reset");
        check(runtime.active_nodes == 0, "cancelled task active_nodes reset");
        check(SchedulerQueue.is_empty(SchedulerHost.READY),
                "cancelled task must not schedule nodes");
        check(SchedulerProbeHooks.RELEASES.getOrDefault(task, 0) == 1,
                "pre-cancelled task releases claim once");
        for (ProbeGenerationChunkHolder holder : chunkMap.holders.values()) {
            for (ChunkStatus status : STATUSES) {
                check(!holder.isCompleted(status),
                        "cancelled task must not execute " + holder.x() + "," + holder.z()
                                + ":" + status);
            }
        }
    }

    private static void verifyCancelledAfterSubmit() {
        initHost();
        SchedulerProbeHooks.reset();
        ProbeChunkMap chunkMap = new ProbeChunkMap(new PersistedMap());
        SchedulerRuntime runtime = newRuntime(chunkMap);
        ChunkGenerationTask task = ChunkGenerationTask.create(
                chunkMap, ChunkStatus.FULL, new ChunkPos(0, 0));
        SchedulerGraph.submit_task_locked(runtime, task);
        SchedulerHost.on_task_cancel(task);
        driveActual(100_000);
        check(SchedulerProbeHooks.RELEASES.getOrDefault(task, 0) == 1,
                "cancelled-after-submit task releases claim once");
        check(runtime.active_tasks == 0 && runtime.active_nodes == 0,
                "cancelled-after-submit runtime idle");
        for (ProbeGenerationChunkHolder holder : chunkMap.holders.values()) {
            for (ChunkStatus status : STATUSES) {
                if (status == ChunkStatus.EMPTY) {
                    continue;
                }
                check(!holder.isCompleted(status),
                        "cancelled task advanced past EMPTY to " + status);
            }
        }
    }

    private static void verifyFailureAndClose() {
        initHost();
        SchedulerProbeHooks.reset();
        ProbeChunkMap failureMap = new ProbeChunkMap(new PersistedMap());
        SchedulerRuntime failureRuntime = newRuntime(failureMap);
        ChunkGenerationTask failureTask = ChunkGenerationTask.create(
                failureMap, ChunkStatus.FULL, new ChunkPos(0, 0));
        ProbeGenerationChunkHolder center = (ProbeGenerationChunkHolder)
                failureMap.acquireGeneration(ChunkPos.pack(0, 0));
        center.setFailStatus(ChunkStatus.TERRAIN);
        SchedulerGraph.submit_task_locked(failureRuntime, failureTask);
        driveActual(2_000_000);
        check(SchedulerProbeHooks.RELEASES.getOrDefault(failureTask, 0) == 1,
                "failed task releases claim once");
        check(failureRuntime.active_tasks == 0 && failureRuntime.active_nodes == 0,
                "failed task runtime idle");
        check(failureRuntime.holder_slots.isEmpty(),
                "failed task runtime slots cleared when idle");
        check(!center.isCompleted(ChunkStatus.TERRAIN),
                "failed node must not mark completed");

        initHost();
        SchedulerProbeHooks.reset();
        ProbeChunkMap closeMap = new ProbeChunkMap(new PersistedMap());
        SchedulerRuntime closeRuntime = newRuntime(closeMap);
        ChunkGenerationTask closeTask = ChunkGenerationTask.create(
                closeMap, ChunkStatus.FULL, new ChunkPos(0, 0));
        SchedulerGraph.submit_task_locked(closeRuntime, closeTask);
        SchedulerHost.RUNTIMES.put(closeMap, closeRuntime);
        SchedulerHost.close_map(closeMap);
        driveActual(100_000);
        check(SchedulerProbeHooks.RELEASES.getOrDefault(closeTask, 0) == 1,
                "closed runtime task releases claim once");
        check(closeRuntime.active_tasks == 0 && closeRuntime.active_nodes == 0,
                "closed runtime idle");
        check(!SchedulerHost.RUNTIMES.containsKey(closeMap),
                "closed runtime unregistered");
        for (ProbeGenerationChunkHolder holder : closeMap.holders.values()) {
            for (ChunkStatus status : STATUSES) {
                check(!holder.isCompleted(status),
                        "closed runtime must not execute " + status);
            }
        }
    }

    private static SchedulerRuntime newRuntime(ProbeChunkMap chunkMap) {
        return new SchedulerRuntime(
                chunkMap,
                STATUSES,
                ChunkPyramid.GENERATION_PYRAMID,
                ChunkPyramid.LOADING_PYRAMID);
    }

    private static void driveActual(int guardLimit) {
        int guard = 0;
        while (true) {
            SchedulerHost.lock();
            Object popped = SchedulerHost.pop_ready_locked();
            SchedulerHost.unlock();
            if (popped == null) {
                return;
            }
            SchedulerGraph.execute_node((SchedulerNode) popped);
            guard++;
            if (guard > guardLimit) {
                throw new IllegalStateException(
                        "Actual scheduler exceeded guard " + guardLimit);
            }
        }
    }

    private static void runActualScheduler(
            List<TaskSpec> taskSpecs, PersistedMap persisted, GraphModel model) {
        initHost();
        SchedulerProbeHooks.reset();
        ProbeChunkMap chunkMap = new ProbeChunkMap(persisted);
        SchedulerRuntime runtime = new SchedulerRuntime(
                chunkMap,
                STATUSES,
                ChunkPyramid.GENERATION_PYRAMID,
                ChunkPyramid.LOADING_PYRAMID);
        List<ChunkGenerationTask> javaTasks = new ArrayList<>();
        for (TaskSpec spec : taskSpecs) {
            ChunkGenerationTask task = ChunkGenerationTask.create(
                    chunkMap, spec.target, new ChunkPos(spec.x, spec.z));
            javaTasks.add(task);
            SchedulerGraph.submit_task_locked(runtime, task);
        }

        Map<NodeKey, Long> actualRanks = new LinkedHashMap<>();
        Map<NodeKey, Integer> executionIndex = new LinkedHashMap<>();
        List<NodeKey> featureOrder = new ArrayList<>();
        int executed = 0;
        int guard = 0;
        int limit = model.nodes.size() * 8 + 100_000;
        while (true) {
            SchedulerHost.lock();
            Object popped = SchedulerHost.pop_ready_locked();
            SchedulerHost.unlock();
            if (popped == null) {
                if (runtime.active_nodes != 0 || runtime.active_tasks != 0) {
                    throw new IllegalStateException(
                            "Actual scheduler stalled: active_nodes=" + runtime.active_nodes
                                    + " active_tasks=" + runtime.active_tasks);
                }
                break;
            }
            SchedulerNode node = (SchedulerNode) popped;
            ProbeGenerationChunkHolder holder = (ProbeGenerationChunkHolder) node.holder;
            ChunkStatus status = node.step.targetStatus();
            NodeKey key = new NodeKey(holder.x(), holder.z(), status.getIndex());
            executionIndex.put(key, executed);
            check(node.status_index == status.getIndex(),
                    "actual status index mismatch for " + key);
            GraphNode expected = model.nodes.get(key);
            check(expected != null, "actual scheduler created extra node " + key);
            check(node.step == expected.step,
                    "actual scheduler step mismatch for " + key);
            if (stepHasWriteSurface(expected.step)) {
                check(node.feature_rank >= 0, "actual write node missing rank " + key);
                actualRanks.put(key, node.feature_rank);
                featureOrder.add(key);
            }
            SchedulerGraph.execute_node(node);
            executed++;
            guard++;
            if (guard > limit) {
                throw new IllegalStateException("Actual scheduler exceeded guard " + limit);
            }
        }

        check(executed == model.nodes.size(),
                "actual executed " + executed + " != modeled " + model.nodes.size());
        check(runtime.active_tasks == 0, "runtime active_tasks not zero");
        check(runtime.active_nodes == 0, "runtime active_nodes not zero");
        check(runtime.tasks.isEmpty(), "runtime tasks not empty");
        check(runtime.holder_slots.isEmpty(), "runtime holder_slots not cleared when idle");

        Set<NodeKey> actualKeys = new LinkedHashSet<>();
        for (ProbeGenerationChunkHolder holder : chunkMap.holders.values()) {
            for (ChunkStatus status : STATUSES) {
                if (!holder.isCompleted(status)) {
                    continue;
                }
                NodeKey key = new NodeKey(holder.x(), holder.z(), status.getIndex());
                actualKeys.add(key);
                GraphNode expected = model.nodes.get(key);
                check(expected != null, "actual executed extra node " + key);
                check(holder.appliedStep(status) == expected.step,
                        "actual executed step mismatch for " + key);
            }
        }
        check(actualKeys.equals(model.nodes.keySet()),
                "actual executed node set differs from vanilla plan");

        for (GraphNode expectedNode : model.nodes.values()) {
            int dependentIndex = executionIndex.get(expectedNode.key);
            for (NodeKey dependencyKey : expectedNode.rawDeps) {
                check(executionIndex.get(dependencyKey) < dependentIndex,
                        "dependency order violated " + dependencyKey + " -> " + expectedNode.key);
            }
        }

        check(SchedulerProbeHooks.RELEASES.size() == javaTasks.size(),
                "unexpected releaseClaim count for tasks");
        for (ChunkGenerationTask task : javaTasks) {
            check(SchedulerProbeHooks.RELEASES.getOrDefault(task, 0) == 1,
                    "task releaseClaim count != 1");
            check(!SchedulerHost.TASKS_BY_JAVA.containsKey(task),
                    "task still registered after completion");
        }

        List<NodeKey> writeKeys = new ArrayList<>(actualRanks.keySet());
        for (int i = 0; i < writeKeys.size(); i++) {
            for (int j = i + 1; j < writeKeys.size(); j++) {
                NodeKey firstKey = writeKeys.get(i);
                NodeKey secondKey = writeKeys.get(j);
                GraphNode first = model.nodes.get(firstKey);
                GraphNode second = model.nodes.get(secondKey);
                if (!overlaps(first, second)) {
                    continue;
                }
                long firstRank = actualRanks.get(firstKey);
                long secondRank = actualRanks.get(secondKey);
                check(firstRank != secondRank,
                        "actual overlapping feature ranks equal");
                NodeKey low = firstRank < secondRank ? firstKey : secondKey;
                NodeKey high = firstRank < secondRank ? secondKey : firstKey;
                check(executionIndex.get(low) < executionIndex.get(high),
                        "actual overlapping feature order violated " + low + " -> " + high);
                GraphNode firstModel = model.nodes.get(firstKey);
                GraphNode secondModel = model.nodes.get(secondKey);
                check((firstModel.featureRank < secondModel.featureRank)
                                == (firstRank < secondRank),
                        "actual overlapping feature rank order differs from vanilla "
                                + firstKey + "(" + firstRank + "," + firstModel.featureRank
                                + ") / " + secondKey + "(" + secondRank + ","
                                + secondModel.featureRank + ")");
            }
        }
    }

    private static void initHost() {
        SchedulerHost.LOCK = new ReentrantLock();
        SchedulerHost.CONDITION = SchedulerHost.LOCK.newCondition();
        SchedulerHost.READY = new SchedulerQueue();
        SchedulerHost.COMPLETIONS = new ConcurrentLinkedQueue<>();
        SchedulerHost.RUNTIMES = new IdentityHashMap<>();
        SchedulerHost.TASKS_BY_JAVA = new IdentityHashMap<>();
        SchedulerHost.NEXT_SEQ = 0L;
        SchedulerHost.STARTED = true;
        SchedulerHost.WAITING_WORKERS = 0;
        SchedulerHost.PENDING_SIGNAL = false;
        SchedulerHost.BATCH_COMPLETIONS = new ThreadLocal<>();
        SchedulerHost.WORKER_COUNT = 1;
    }

    private static void verifyProductionWorkerLoop() {
        initHost();
        SchedulerHost.WORKER_COUNT = 4;
        SchedulerProbeHooks.reset();
        ProbeChunkMap chunkMap = new ProbeChunkMap(new PersistedMap());
        List<ChunkGenerationTask> tasks = new ArrayList<>();
        for (int z = 0; z < 2; z++) {
            for (int x = 0; x < 2; x++) {
                tasks.add(ChunkGenerationTask.create(
                        chunkMap, ChunkStatus.FULL, new ChunkPos(x, z)));
            }
        }
        for (int i = 0; i < 4; i++) {
            Thread thread = new Thread(new SchedulerWorker(), "crema-probe-worker-" + i);
            thread.setDaemon(true);
            thread.start();
        }
        SchedulerHost.submit(chunkMap, tasks);
        long deadline = System.nanoTime() + 30_000_000_000L;
        SchedulerRuntime runtime;
        while (true) {
            SchedulerHost.lock();
            runtime = (SchedulerRuntime) SchedulerHost.RUNTIMES.get(chunkMap);
            boolean idle = runtime != null
                    && runtime.active_tasks == 0
                    && runtime.active_nodes == 0;
            SchedulerHost.unlock();
            if (idle) {
                break;
            }
            if (System.nanoTime() >= deadline) {
                throw new IllegalStateException("production worker loop stalled");
            }
            try {
                Thread.sleep(1);
            } catch (InterruptedException error) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("interrupted waiting for workers", error);
            }
        }
        int executed = 0;
        for (ProbeGenerationChunkHolder holder : chunkMap.holders.values()) {
            for (ChunkStatus status : STATUSES) {
                if (holder.isCompleted(status)) {
                    executed++;
                }
            }
        }
        check(executed > 0, "production worker loop executed no nodes");
        for (ChunkGenerationTask task : tasks) {
            check(SchedulerProbeHooks.RELEASES.getOrDefault(task, 0) == 1,
                    "production worker loop releaseClaim count != 1");
        }
        check(runtime.active_tasks == 0 && runtime.active_nodes == 0,
                "production worker loop runtime not idle");
    }

    private static void verifyConcurrentStress() throws Exception {
        initHost();
        SchedulerHost.WORKER_COUNT = 4;
        SchedulerProbeHooks.reset();
        for (int i = 0; i < 4; i++) {
            Thread worker = new Thread(new SchedulerWorker(), "crema-stress-worker-" + i);
            worker.setDaemon(true);
            worker.start();
        }
        ProbeChunkMap normalMap = new ProbeChunkMap(new PersistedMap());
        ProbeChunkMap splitMap = new ProbeChunkMap(new PersistedMap());
        ProbeChunkMap cancelMap = new ProbeChunkMap(new PersistedMap());
        ProbeChunkMap closeMap = new ProbeChunkMap(new PersistedMap());
        List<ChunkGenerationTask> normalTasks = createStressTasks(normalMap, 4);
        List<ChunkGenerationTask> splitTasks = createStressTasks(splitMap, 4);
        List<ChunkGenerationTask> cancelTasks = createStressTasks(cancelMap, 4);
        List<ChunkGenerationTask> closeTasks = createStressTasks(closeMap, 4);
        cancelTasks.get(0).markForCancellation();
        List<List<ChunkGenerationTask>> allTaskLists = List.of(
                normalTasks, splitTasks, cancelTasks, closeTasks);

        CountDownLatch gate = new CountDownLatch(1);
        CountDownLatch firstCloseBatch = new CountDownLatch(1);
        CountDownLatch closeSubmitDone = new CountDownLatch(1);
        Throwable[] failures = new Throwable[7];
        List<Thread> operations = new ArrayList<>();
        operations.add(startProbeAction("stress-normal", failures, 0, () -> {
            gate.await();
            submitStressTasks(normalMap, normalTasks, 0, normalTasks.size());
        }));
        operations.add(startProbeAction("stress-split-a", failures, 1, () -> {
            gate.await();
            submitStressTasks(splitMap, splitTasks, 0, splitTasks.size(), 2);
        }));
        operations.add(startProbeAction("stress-split-b", failures, 2, () -> {
            gate.await();
            submitStressTasks(splitMap, splitTasks, 1, splitTasks.size(), 2);
        }));
        operations.add(startProbeAction("stress-cancel-submit", failures, 3, () -> {
            gate.await();
            submitStressTasks(cancelMap, cancelTasks, 0, cancelTasks.size());
        }));
        operations.add(startProbeAction("stress-cancel", failures, 4, () -> {
            gate.await();
            for (int i = 1; i < cancelTasks.size(); i++) {
                ChunkGenerationTask task = cancelTasks.get(i);
                task.markForCancellation();
                SchedulerHost.on_task_cancel(task);
                Thread.yield();
            }
        }));
        operations.add(startProbeAction("stress-close-submit", failures, 5, () -> {
            gate.await();
            int half = closeTasks.size() / 2;
            submitStressTasks(closeMap, closeTasks, 0, half);
            firstCloseBatch.countDown();
            submitStressTasks(closeMap, closeTasks, half, closeTasks.size());
            closeSubmitDone.countDown();
        }));
        operations.add(startProbeAction("stress-close", failures, 6, () -> {
            gate.await();
            firstCloseBatch.await();
            SchedulerHost.close_map(closeMap);
            closeSubmitDone.await();
            SchedulerHost.close_map(closeMap);
        }));
        gate.countDown();
        long joinDeadline = System.nanoTime() + 30_000_000_000L;
        for (Thread operation : operations) {
            long remainingMillis = Math.max(
                    1L, (joinDeadline - System.nanoTime()) / 1_000_000L);
            operation.join(remainingMillis);
            if (operation.isAlive()) {
                throw new IllegalStateException("concurrent stress operation stalled: "
                        + operation.getName());
            }
        }
        for (Throwable failure : failures) {
            if (failure != null) {
                throw new IllegalStateException("concurrent stress operation failed", failure);
            }
        }

        long deadline = System.nanoTime() + 60_000_000_000L;
        while (true) {
            boolean idle;
            SchedulerHost.lock();
            try {
                idle = SchedulerHost.TASKS_BY_JAVA.isEmpty()
                        && SchedulerQueue.is_empty(SchedulerHost.READY)
                        && SchedulerHost.COMPLETIONS.isEmpty();
                if (idle) {
                    for (Object value : SchedulerHost.RUNTIMES.values()) {
                        SchedulerRuntime runtime = (SchedulerRuntime) value;
                        if (runtime.active_nodes != 0 || runtime.active_tasks != 0) {
                            idle = false;
                            break;
                        }
                    }
                }
            } finally {
                SchedulerHost.unlock();
            }
            if (idle) {
                break;
            }
            if (System.nanoTime() >= deadline) {
                throw new IllegalStateException("concurrent stress did not become idle");
            }
            try {
                Thread.sleep(1);
            } catch (InterruptedException error) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("interrupted waiting for stress", error);
            }
        }

        SchedulerHost.lock();
        try {
            check(SchedulerQueue.is_empty(SchedulerHost.READY),
                    "concurrent stress left ready nodes");
            check(SchedulerHost.COMPLETIONS.isEmpty(),
                    "concurrent stress left pending completions");
            check(SchedulerHost.TASKS_BY_JAVA.isEmpty(),
                    "concurrent stress left registered tasks");
            check(!SchedulerHost.RUNTIMES.containsKey(closeMap),
                    "concurrent stress closed runtime left registered");
            for (Object value : SchedulerHost.RUNTIMES.values()) {
                SchedulerRuntime runtime = (SchedulerRuntime) value;
                check(runtime.active_nodes == 0 && runtime.active_tasks == 0,
                        "concurrent stress runtime not idle");
            }
            for (int listIndex = 0; listIndex < allTaskLists.size(); listIndex++) {
                List<ChunkGenerationTask> taskList = allTaskLists.get(listIndex);
                for (int taskIndex = 0; taskIndex < taskList.size(); taskIndex++) {
                    ChunkGenerationTask task = taskList.get(taskIndex);
                    int releases = SchedulerProbeHooks.RELEASES.getOrDefault(task, 0);
                    check(releases == 1,
                            "concurrent stress map " + listIndex + " task " + taskIndex
                                    + " releaseClaim count = " + releases);
                }
            }
        } finally {
            SchedulerHost.unlock();
        }
    }

    private static List<ChunkGenerationTask> createStressTasks(
            ProbeChunkMap chunkMap, int grid) {
        List<ChunkGenerationTask> tasks = new ArrayList<>(grid * grid);
        for (int z = 0; z < grid; z++) {
            for (int x = 0; x < grid; x++) {
                tasks.add(ChunkGenerationTask.create(
                        chunkMap, ChunkStatus.FULL, new ChunkPos(x, z)));
            }
        }
        return tasks;
    }

    private static void submitStressTasks(
            ProbeChunkMap chunkMap, List<ChunkGenerationTask> tasks, int start, int end) {
        submitStressTasks(chunkMap, tasks, start, end, 1);
    }

    private static void submitStressTasks(
            ProbeChunkMap chunkMap,
            List<ChunkGenerationTask> tasks,
            int start,
            int end,
            int stride) {
        int index = start;
        while (index < end) {
            List<ChunkGenerationTask> batch = new ArrayList<>();
            for (int offset = 0; offset < 8 && index < end; offset++) {
                batch.add(tasks.get(index));
                index += stride;
            }
            if (!batch.isEmpty()) {
                SchedulerHost.submit(chunkMap, batch);
            }
        }
    }

    @FunctionalInterface
    private interface ProbeAction {
        void run() throws Exception;
    }

    private static Thread startProbeAction(
            String name, Throwable[] failures, int slot, ProbeAction action) {
        Thread thread = new Thread(() -> {
            try {
                action.run();
            } catch (Throwable error) {
                failures[slot] = error;
            }
        }, name);
        thread.setDaemon(true);
        thread.start();
        return thread;
    }

    private static final class ProbeChunkMap implements GeneratingChunkMap {
        final Map<Long, ProbeGenerationChunkHolder> holders = new LinkedHashMap<>();
        final PersistedMap initialPersisted;
        int releaseCalls;

        ProbeChunkMap(PersistedMap initialPersisted) {
            this.initialPersisted = initialPersisted;
        }

        ProbeGenerationChunkHolder replaceHolder(int x, int z) {
            ProbeGenerationChunkHolder replacement = new ProbeGenerationChunkHolder(
                    new ChunkPos(x, z), initialPersisted.get(x, z), 0);
            holders.put(ChunkPos.pack(x, z), replacement);
            return replacement;
        }

        @Override
        public GenerationChunkHolder acquireGeneration(long packed) {
            return holders.computeIfAbsent(packed, key -> {
                int x = ChunkPos.getX(key);
                int z = ChunkPos.getZ(key);
                return new ProbeGenerationChunkHolder(
                        new ChunkPos(x, z), initialPersisted.get(x, z), 0);
            });
        }

        @Override
        public void releaseGeneration(GenerationChunkHolder holder) {
            releaseCalls++;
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

    private static boolean writeBefore(GraphNode a, GraphNode b) {
        return a.featureRank < b.featureRank;
    }

    private static final class TaskSpec {
        final long seq;
        final int x;
        final int z;
        final ChunkStatus target;

        TaskSpec(long seq, int x, int z, ChunkStatus target) {
            this.seq = seq;
            this.x = x;
            this.z = z;
            this.target = target;
        }
    }

    private static final class PersistedMap {
        final Map<Long, ChunkStatus> values = new HashMap<>();

        void set(int x, int z, ChunkStatus status) {
            values.put(ChunkPos.pack(x, z), status);
        }

        ChunkStatus get(int x, int z) {
            return values.get(ChunkPos.pack(x, z));
        }

        void advance(int x, int z, ChunkStatus status) {
            long key = ChunkPos.pack(x, z);
            ChunkStatus current = values.get(key);
            if (current == null || current.isBefore(status)) {
                values.put(key, status);
            }
        }
    }

    private static final class Layer {
        final ChunkStatus status;
        final List<NodeReq> nodes = new ArrayList<>();

        Layer(ChunkStatus status) {
            this.status = status;
        }
    }

    private static final class NodeReq {
        final int x;
        final int z;
        final ChunkStatus status;
        final boolean generationStep;

        NodeReq(int x, int z, ChunkStatus status, boolean generationStep) {
            this.x = x;
            this.z = z;
            this.status = status;
            this.generationStep = generationStep;
        }
    }

    private static final class NodeKey {
        final int x;
        final int z;
        final int statusIndex;

        NodeKey(int x, int z, int statusIndex) {
            this.x = x;
            this.z = z;
            this.statusIndex = statusIndex;
        }

        @Override
        public boolean equals(Object obj) {
            if (!(obj instanceof NodeKey other)) {
                return false;
            }
            return x == other.x && z == other.z && statusIndex == other.statusIndex;
        }

        @Override
        public int hashCode() {
            return Objects.hash(x, z, statusIndex);
        }

        @Override
        public String toString() {
            return "(" + x + "," + z + ":" + STATUSES.get(statusIndex).getName() + ")";
        }
    }

    private static final class GraphNode {
        final NodeKey key;
        final ChunkStep step;
        final boolean generationStep;
        final long sequence;
        final long featureRank;
        final Set<NodeKey> deps = new LinkedHashSet<>();
        final Set<NodeKey> rawDeps = new LinkedHashSet<>();
        final Set<NodeKey> dependents = new LinkedHashSet<>();

        GraphNode(
                NodeKey key,
                ChunkStep step,
                boolean generationStep,
                long sequence,
                long featureRank) {
            this.key = key;
            this.step = step;
            this.generationStep = generationStep;
            this.sequence = sequence;
            this.featureRank = featureRank;
        }

        @Override
        public String toString() {
            return key.toString();
        }
    }

    private static final class GraphModel {
        final Map<NodeKey, GraphNode> nodes = new LinkedHashMap<>();
        final List<String> errors = new ArrayList<>();
        final Map<Long, Integer> claimCounts = new LinkedHashMap<>();
        long nextSequence;
        boolean cycleFree = true;
    }

    private static final class TaskPlan {
        final List<Layer> layers = new ArrayList<>();
        final PersistedMap stepPersisted;
        final Set<NodeKey> plannedKeys = new LinkedHashSet<>();

        TaskPlan(PersistedMap stepPersisted) {
            this.stepPersisted = stepPersisted;
        }
    }

    private static GraphModel buildGraph(List<TaskSpec> tasks, PersistedMap initialPersisted) {
        GraphModel model = new GraphModel();
        List<TaskPlan> taskPlans = new ArrayList<>();
        for (TaskSpec task : tasks) {
            TaskPlan plan = planTask(task, initialPersisted);
            taskPlans.add(plan);
            for (Layer layer : plan.layers) {
                for (NodeReq req : layer.nodes) {
                    plan.plannedKeys.add(
                            new NodeKey(req.x, req.z, req.status.getIndex()));
                }
            }
            model.claimCounts.put(task.seq, 0);
        }

        int taskIndex = 0;
        for (TaskSpec task : tasks) {
            TaskPlan plan = taskPlans.get(taskIndex++);
            Set<NodeKey> touched = new LinkedHashSet<>();
            for (Layer layer : plan.layers) {
                for (NodeReq req : layer.nodes) {
                    boolean expectedGen = shouldUseGeneration(
                            plan.stepPersisted, req.x, req.z, req.status);
                    if (expectedGen != req.generationStep) {
                        model.errors.add("layer plan step mismatch for ("
                                + req.x + "," + req.z + ":" + req.status.getName()
                                + ") expected=" + expectedGen + " planned=" + req.generationStep);
                    }
                    ChunkStep step = req.generationStep
                            ? ChunkPyramid.GENERATION_PYRAMID.getStepTo(req.status)
                            : ChunkPyramid.LOADING_PYRAMID.getStepTo(req.status);
                    ensureNode(
                            model, task, plan, touched,
                            req.x, req.z, req.status, step, req.generationStep);
                }
            }
            for (NodeKey key : plan.plannedKeys) {
                if (!touched.contains(key)) {
                    model.errors.add("task " + task.seq + " missed planned node " + key);
                }
            }
            for (NodeKey key : touched) {
                if (!plan.plannedKeys.contains(key)) {
                    model.errors.add("task " + task.seq
                            + " recursively created extra node " + key);
                }
            }
        }
        List<GraphNode> features = new ArrayList<>();
        for (GraphNode node : model.nodes.values()) {
            if (stepHasWriteSurface(node.step)) {
                if (node.featureRank < 0) {
                    model.errors.add("write node without rank: " + node.key);
                }
                features.add(node);
            }
        }
        for (int i = 0; i < features.size(); i++) {
            for (int j = i + 1; j < features.size(); j++) {
                GraphNode a = features.get(i);
                GraphNode b = features.get(j);
                if (!overlaps(a, b)) {
                    continue;
                }
                if (a.featureRank == b.featureRank) {
                    model.errors.add("equal feature rank for overlapping " + a.key + " / " + b.key);
                    continue;
                }
                GraphNode low = writeBefore(a, b) ? a : b;
                GraphNode high = writeBefore(a, b) ? b : a;
                high.deps.add(low.key);
                low.dependents.add(high.key);
            }
        }

        model.cycleFree = acyclic(model);
        if (model.cycleFree) {
            for (long taskId : model.claimCounts.keySet()) {
                model.claimCounts.put(taskId, 1);
            }
        }
        return model;
    }

    private static GraphNode ensureNode(
            GraphModel model,
            TaskSpec task,
            TaskPlan plan,
            Set<NodeKey> touched,
            int x,
            int z,
            ChunkStatus status,
            ChunkStep step,
            boolean generationStep) {
        NodeKey key = new NodeKey(x, z, status.getIndex());
        GraphNode existing = model.nodes.get(key);
        if (existing != null) {
            if (existing.generationStep != generationStep) {
                model.errors.add("step mismatch for " + key
                        + " existing=" + existing.generationStep
                        + " requested=" + generationStep);
            }
            touched.add(key);
            return existing;
        }

        long sequence = model.nextSequence++;
        long featureRank = stepHasWriteSurface(step) ? sequence : -1L;
        GraphNode node = new GraphNode(
                key, step, generationStep, sequence, featureRank);
        model.nodes.put(key, node);
        touched.add(key);

        ChunkDependencies deps = step.directDependencies();
        int size = deps.size();
        if (size <= 0) {
            return node;
        }
        int maxRadius = size - 1;
        for (int dx = -maxRadius; dx <= maxRadius; dx++) {
            for (int dz = -maxRadius; dz <= maxRadius; dz++) {
                int distance = Math.max(Math.abs(dx), Math.abs(dz));
                if (distance >= size) {
                    continue;
                }
                ChunkStatus need = deps.get(distance);
                if (need.getIndex() >= status.getIndex()) {
                    model.errors.add("non-lower dependency " + need + " for " + key);
                }
                boolean depGeneration;
                if (need == ChunkStatus.EMPTY) {
                    depGeneration = false;
                } else {
                    depGeneration = shouldUseGeneration(
                            plan.stepPersisted, x + dx, z + dz, need);
                }
                ChunkStep depStep = depGeneration
                        ? ChunkPyramid.GENERATION_PYRAMID.getStepTo(need)
                        : ChunkPyramid.LOADING_PYRAMID.getStepTo(need);
                GraphNode dep = ensureNode(
                        model, task, plan, touched,
                        x + dx, z + dz, need, depStep, depGeneration);
                node.deps.add(dep.key);
                node.rawDeps.add(dep.key);
                dep.dependents.add(node.key);
            }
        }
        return node;
    }

    private static boolean shouldUseGeneration(
            PersistedMap persisted, int x, int z, ChunkStatus status) {
        if (status == ChunkStatus.EMPTY) {
            return false;
        }
        ChunkStatus saved = persisted.get(x, z);
        return saved == null || status.isAfter(saved);
    }

    private static TaskPlan planTask(TaskSpec task, PersistedMap initialPersisted) {
        PersistedMap layerPersisted = copy(initialPersisted);
        PersistedMap stepPersisted = copy(initialPersisted);
        TaskPlan plan = new TaskPlan(stepPersisted);
        ChunkStatus target = task.target;
        ChunkStep loadingTarget = ChunkPyramid.LOADING_PYRAMID.getStepTo(target);
        int initialRadius = loadingTarget.getAccumulatedRadiusOf(ChunkStatus.EMPTY);
        Layer initial = new Layer(ChunkStatus.EMPTY);
        for (int x = task.x - initialRadius; x <= task.x + initialRadius; x++) {
            for (int z = task.z - initialRadius; z <= task.z + initialRadius; z++) {
                initial.nodes.add(new NodeReq(x, z, ChunkStatus.EMPTY, false));
            }
        }
        for (NodeReq req : initial.nodes) {
            layerPersisted.advance(req.x, req.z, ChunkStatus.EMPTY);
            stepPersisted.advance(req.x, req.z, ChunkStatus.EMPTY);
        }
        plan.layers.add(initial);

        boolean needsGeneration = !canLoadWithoutGeneration(task, layerPersisted);
        ChunkPyramid pyramid = needsGeneration
                ? ChunkPyramid.GENERATION_PYRAMID
                : ChunkPyramid.LOADING_PYRAMID;
        if (needsGeneration) {
            ChunkStep generationTarget = ChunkPyramid.GENERATION_PYRAMID.getStepTo(target);
            int radius = generationTarget.getAccumulatedRadiusOf(ChunkStatus.EMPTY);
            Layer bigEmpty = new Layer(ChunkStatus.EMPTY);
            for (int x = task.x - radius; x <= task.x + radius; x++) {
                for (int z = task.z - radius; z <= task.z + radius; z++) {
                    bigEmpty.nodes.add(new NodeReq(x, z, ChunkStatus.EMPTY, false));
                }
            }
            for (NodeReq req : bigEmpty.nodes) {
                layerPersisted.advance(req.x, req.z, ChunkStatus.EMPTY);
                stepPersisted.advance(req.x, req.z, ChunkStatus.EMPTY);
            }
            plan.layers.add(bigEmpty);
        }

        ChunkStep targetStep = pyramid.getStepTo(target);
        for (int statusIndex = 1; statusIndex <= target.getIndex(); statusIndex++) {
            ChunkStatus status = STATUSES.get(statusIndex);
            int radius = targetStep.getAccumulatedRadiusOf(status);
            Layer layer = new Layer(status);
            for (int x = task.x - radius; x <= task.x + radius; x++) {
                for (int z = task.z - radius; z <= task.z + radius; z++) {
                    ChunkStatus saved = layerPersisted.get(x, z);
                    boolean generation = saved != null && status.isAfter(saved);
                    layer.nodes.add(new NodeReq(x, z, status, generation));
                }
            }
            for (NodeReq req : layer.nodes) {
                layerPersisted.advance(req.x, req.z, status);
            }
            plan.layers.add(layer);
        }
        return plan;
    }

    private static boolean canLoadWithoutGeneration(TaskSpec task, PersistedMap persisted) {
        if (task.target == ChunkStatus.EMPTY) {
            return true;
        }
        ChunkStatus center = persisted.get(task.x, task.z);
        if (center == null || center.isBefore(task.target)) {
            return false;
        }
        ChunkDependencies deps = ChunkPyramid.LOADING_PYRAMID
                .getStepTo(task.target)
                .accumulatedDependencies();
        if (deps.size() == 0) {
            return true;
        }
        int radius = deps.getRadius();
        for (int dx = -radius; dx <= radius; dx++) {
            for (int dz = -radius; dz <= radius; dz++) {
                int distance = Math.max(Math.abs(dx), Math.abs(dz));
                if (distance >= deps.size()) {
                    continue;
                }
                ChunkStatus required = deps.get(distance);
                ChunkStatus saved = persisted.get(task.x + dx, task.z + dz);
                if (saved == null || saved.isBefore(required)) {
                    return false;
                }
            }
        }
        return true;
    }

    private static PersistedMap copy(PersistedMap source) {
        PersistedMap copy = new PersistedMap();
        copy.values.putAll(source.values);
        return copy;
    }

    private static boolean stepHasWriteSurface(ChunkStep step) {
        return step.blockStateWriteRadius() > 0;
    }

    private static boolean overlaps(GraphNode a, GraphNode b) {
        int radius = a.step.blockStateWriteRadius() + b.step.blockStateWriteRadius();
        return Math.abs(a.key.x - b.key.x) <= radius
                && Math.abs(a.key.z - b.key.z) <= radius;
    }

    private static boolean acyclic(GraphModel model) {
        Map<NodeKey, Integer> indegree = new HashMap<>();
        for (NodeKey key : model.nodes.keySet()) {
            indegree.put(key, model.nodes.get(key).deps.size());
        }
        ArrayDeque<NodeKey> ready = new ArrayDeque<>();
        for (Map.Entry<NodeKey, Integer> entry : indegree.entrySet()) {
            if (entry.getValue() == 0) {
                ready.add(entry.getKey());
            }
        }
        int visited = 0;
        while (!ready.isEmpty()) {
            NodeKey key = ready.removeFirst();
            visited++;
            for (NodeKey dep : model.nodes.get(key).dependents) {
                int next = indegree.get(dep) - 1;
                indegree.put(dep, next);
                if (next == 0) {
                    ready.addLast(dep);
                }
            }
        }
        return visited == model.nodes.size();
    }

    private static void check(boolean condition, String message) {
        if (!condition) {
            throw new IllegalStateException(message);
        }
        CHECKS++;
    }
}
