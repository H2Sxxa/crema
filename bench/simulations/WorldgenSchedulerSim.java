import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.PriorityQueue;
import java.util.Set;

import net.minecraft.SharedConstants;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.chunk.status.ChunkDependencies;
import net.minecraft.world.level.chunk.status.ChunkPyramid;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.level.chunk.status.ChunkStep;

/**
 * Deterministic scheduling simulation comparing vanilla's per-task layer
 * barriers with Crema's DAG scheduler.
 *
 * <p>The graph is built from Minecraft 26.3's real {@link ChunkPyramid},
 * {@link ChunkStep}, {@link ChunkDependencies}, and {@link ChunkStatus} tables.
 * By default, per-status durations are synthetic relative cost units; pass
 * {@code --status-profile <tsv> --status-metric mean|median|p90|p99} to replace
 * them with measured gameplay timings.
 */
public final class WorldgenSchedulerSim {
    private static final int[] WORKER_COUNTS = {1, 2, 4, 8, 16, 32};
    private static final double[] SYNTHETIC_GENERATION_COST = {
        0.3, 0.2, 0.8, 2.0, 12.0, 5.0, 0.4, 1.5, 0.2, 0.2
    };
    private static final double[] GENERATION_COST = new double[SYNTHETIC_GENERATION_COST.length];
    private static final double[] LOADING_COST = new double[SYNTHETIC_GENERATION_COST.length];
    private static List<ChunkStatus> STATUSES;
    private static boolean[] SYNCHRONOUS_STATUS;

    private WorldgenSchedulerSim() {
    }

    public static void main(String[] args) {
        resetSyntheticCosts();
        String profilePath = null;
        String metric = "median";
        for (int index = 0; index < args.length; index++) {
            switch (args[index]) {
                case "--status-profile" -> {
                    if (index + 1 >= args.length) {
                        throw new IllegalArgumentException("--status-profile requires a TSV path");
                    }
                    profilePath = args[++index];
                }
                case "--status-metric" -> {
                    if (index + 1 >= args.length) {
                        throw new IllegalArgumentException("--status-metric requires a value");
                    }
                    metric = args[++index];
                }
                default -> throw new IllegalArgumentException("Unknown argument: " + args[index]);
            }
        }

        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        STATUSES = ChunkStatus.getStatusList();
        SYNCHRONOUS_STATUS = new boolean[STATUSES.size()];
        SYNCHRONOUS_STATUS[ChunkStatus.STRUCTURE_STARTS.getIndex()] = true;
        SYNCHRONOUS_STATUS[ChunkStatus.STRUCTURE_REFERENCES.getIndex()] = true;
        SYNCHRONOUS_STATUS[ChunkStatus.FEATURES.getIndex()] = true;
        SYNCHRONOUS_STATUS[ChunkStatus.SPAWN.getIndex()] = true;

        if (profilePath != null) {
            try {
                loadStatusProfile(Path.of(profilePath), metric);
            } catch (IOException exception) {
                throw new IllegalStateException("Failed to read status profile " + profilePath, exception);
            }
            System.out.printf("Status profile: %s (metric=%s)%n", profilePath, metric);
        } else {
            System.out.println("Status profile: synthetic");
        }

        List<Scenario> scenarios = new ArrayList<>();
        scenarios.add(singleFull());
        scenarios.add(pureGeneration());
        scenarios.add(profileWindow());
        scenarios.add(mixedPersisted());
        scenarios.add(overlappingWaves());

        for (Scenario scenario : scenarios) {
            ScenarioGraph graph = buildGraph(scenario);
            System.out.printf(
                    "Scenario %s: tasks=%d nodes=%d directEdges=%d featureEdges=%d totalWork=%.2f%n",
                    scenario.name,
                    graph.tasks.size(),
                    graph.nodes.size(),
                    graph.directEdgeCount,
                    graph.featureEdgeCount,
                    graph.totalWork);
            System.out.println(
                    "workers | vanilla makespan | scheduler makespan | speedup | "
                            + "vanilla util | scheduler util | vanilla idle | scheduler idle");
            for (int workers : WORKER_COUNTS) {
                SimulationResult vanilla = runSimulation(graph, false, workers);
                SimulationResult scheduler = runSimulation(graph, true, workers);
                double speedup = vanilla.makespan / scheduler.makespan;
                System.out.printf(
                        "%7d | %16.3f | %18.3f | %6.3fx | %11.1f%% | %13.1f%% | %11.1f%% | %13.1f%%%n",
                        workers,
                        vanilla.makespan,
                        scheduler.makespan,
                        speedup,
                        vanilla.utilizationPercent,
                        scheduler.utilizationPercent,
                        vanilla.idlePercent,
                        scheduler.idlePercent);
            }
            System.out.println();
        }
    }

    private static Scenario singleFull() {
        List<TaskSpec> tasks = List.of(new TaskSpec(0, 0, ChunkStatus.FULL, 0.0));
        return new Scenario("single-full", tasks, new PersistedMap());
    }

    private static Scenario pureGeneration() {
        List<TaskSpec> tasks = new ArrayList<>();
        for (int z = 0; z < 8; z++) {
            for (int x = 0; x < 8; x++) {
                tasks.add(new TaskSpec(x, z, ChunkStatus.FULL, 0.0));
            }
        }
        return new Scenario("pure-generation-8x8", tasks, new PersistedMap());
    }

    private static Scenario profileWindow() {
        List<TaskSpec> tasks = new ArrayList<>();
        for (int z = -8; z <= 8; z++) {
            for (int x = -8; x <= 8; x++) {
                tasks.add(new TaskSpec(x, z, ChunkStatus.FULL, 0.0));
            }
        }
        return new Scenario("profile-window-17x17", tasks, new PersistedMap());
    }

    private static Scenario mixedPersisted() {
        PersistedMap persisted = new PersistedMap();
        for (int z = -3; z <= 8; z++) {
            for (int x = -3; x <= 8; x++) {
                int mode = Math.floorMod(x * 31 + z * 17, 5);
                ChunkStatus saved = switch (mode) {
                    case 0 -> ChunkStatus.FULL;
                    case 1 -> ChunkStatus.LIGHT;
                    case 2 -> ChunkStatus.BIOMES;
                    case 3 -> ChunkStatus.TERRAIN;
                    default -> null;
                };
                if (saved != null) {
                    persisted.set(x, z, saved);
                }
            }
        }
        List<TaskSpec> tasks = new ArrayList<>();
        for (int z = 0; z < 6; z++) {
            for (int x = 0; x < 6; x++) {
                ChunkStatus target = switch ((x + 2 * z) % 4) {
                    case 0 -> ChunkStatus.FULL;
                    case 1 -> ChunkStatus.LIGHT;
                    case 2 -> ChunkStatus.FEATURES;
                    default -> ChunkStatus.TERRAIN;
                };
                tasks.add(new TaskSpec(x, z, target, 0.0));
            }
        }
        return new Scenario("mixed-persisted-6x6", tasks, persisted);
    }

    private static Scenario overlappingWaves() {
        List<TaskSpec> tasks = new ArrayList<>();
        for (int z = -4; z < 0; z++) {
            for (int x = -4; x < 0; x++) {
                ChunkStatus target = ((x + z) & 1) == 0
                        ? ChunkStatus.FULL
                        : ChunkStatus.LIGHT;
                tasks.add(new TaskSpec(x, z, target, 0.0));
            }
        }
        for (int z = -2; z < 2; z++) {
            for (int x = -2; x < 2; x++) {
                ChunkStatus target = ((x + z) & 1) == 0
                        ? ChunkStatus.FEATURES
                        : ChunkStatus.FULL;
                tasks.add(new TaskSpec(x, z, target, 25.0));
            }
        }
        return new Scenario("overlapping-waves-4x4", tasks, new PersistedMap());
    }

    private static ScenarioGraph buildGraph(Scenario scenario) {
        List<TaskSpec> orderedTasks = new ArrayList<>(scenario.tasks);
        orderedTasks.sort(Comparator.comparingDouble(task -> task.arrival));

        Map<NodeKey, Integer> idByKey = new LinkedHashMap<>();
        List<GraphNode> nodes = new ArrayList<>();
        List<TaskPlan> plans = new ArrayList<>();
        long sequence = 0L;
        for (int orderedIndex = 0; orderedIndex < orderedTasks.size(); orderedIndex++) {
            TaskSpec task = orderedTasks.get(orderedIndex);
            TaskPlan plan = planTask(task, scenario.persisted);
            List<int[]> layerIds = new ArrayList<>();
            Set<Integer> touched = new LinkedHashSet<>();
            for (Layer layer : plan.layers) {
                int[] ids = new int[layer.nodes.size()];
                int index = 0;
                for (NodeReq req : layer.nodes) {
                    int statusIndex = req.status.getIndex();
                    NodeKey key = new NodeKey(req.x, req.z, statusIndex);
                    Integer id = idByKey.get(key);
                    if (id == null) {
                        ChunkStep step = req.generationStep
                                ? ChunkPyramid.GENERATION_PYRAMID.getStepTo(req.status)
                                : ChunkPyramid.LOADING_PYRAMID.getStepTo(req.status);
                        double duration = req.generationStep
                                ? GENERATION_COST[statusIndex]
                                : LOADING_COST[statusIndex];
                        int writeRadius = step.blockStateWriteRadius();
                        long featureRank = writeRadius > 0 ? sequence : -1L;
                        id = nodes.size();
                        nodes.add(new GraphNode(
                                id,
                                key,
                                req.x,
                                req.z,
                                statusIndex,
                                step,
                                req.generationStep,
                                duration,
                                writeRadius,
                                sequence,
                                featureRank,
                                SYNCHRONOUS_STATUS[statusIndex],
                                orderedIndex));
                        idByKey.put(key, id);
                        sequence++;
                    } else {
                        GraphNode existing = nodes.get(id);
                        ChunkStep step = req.generationStep
                                ? ChunkPyramid.GENERATION_PYRAMID.getStepTo(req.status)
                                : ChunkPyramid.LOADING_PYRAMID.getStepTo(req.status);
                        if (existing.step != step) {
                            throw new IllegalStateException(
                                    "Step conflict for " + key + " across tasks");
                        }
                    }
                    ids[index++] = id;
                    touched.add(id);
                }
                layerIds.add(ids);
            }
            plan.layerIds.addAll(layerIds);
            plan.touched.addAll(touched);
            plans.add(plan);
        }

        List<LinkedHashSet<Integer>> directSets = new ArrayList<>(nodes.size());
        List<LinkedHashSet<Integer>> writeSets = new ArrayList<>(nodes.size());
        List<LinkedHashSet<Integer>> allSets = new ArrayList<>(nodes.size());
        List<LinkedHashSet<Integer>> allDependentSets = new ArrayList<>(nodes.size());
        List<LinkedHashSet<Integer>> writeDependentSets = new ArrayList<>(nodes.size());
        for (int i = 0; i < nodes.size(); i++) {
            directSets.add(new LinkedHashSet<>());
            writeSets.add(new LinkedHashSet<>());
            allSets.add(new LinkedHashSet<>());
            allDependentSets.add(new LinkedHashSet<>());
            writeDependentSets.add(new LinkedHashSet<>());
        }

        int directEdgeCount = 0;
        for (GraphNode node : nodes) {
            ChunkDependencies dependencies = node.step.directDependencies();
            int size = dependencies.size();
            if (size <= 0) {
                continue;
            }
            int maxRadius = size - 1;
            for (int dx = -maxRadius; dx <= maxRadius; dx++) {
                for (int dz = -maxRadius; dz <= maxRadius; dz++) {
                    int distance = Math.max(Math.abs(dx), Math.abs(dz));
                    if (distance >= size) {
                        continue;
                    }
                    ChunkStatus required = dependencies.get(distance);
                    NodeKey depKey = new NodeKey(
                            node.x + dx, node.z + dz, required.getIndex());
                    Integer depId = idByKey.get(depKey);
                    if (depId == null) {
                        throw new IllegalStateException(
                                "Missing dependency " + depKey + " for " + node.key);
                    }
                    if (directSets.get(node.id).add(depId)) {
                        directEdgeCount++;
                    }
                }
            }
        }

        List<GraphNode> writeNodes = new ArrayList<>();
        for (GraphNode node : nodes) {
            if (node.writeRadius > 0) {
                writeNodes.add(node);
            }
        }
        List<int[]> featurePairs = new ArrayList<>();
        for (int i = 0; i < writeNodes.size(); i++) {
            for (int j = i + 1; j < writeNodes.size(); j++) {
                GraphNode a = writeNodes.get(i);
                GraphNode b = writeNodes.get(j);
                if (!overlaps(a, b)) {
                    continue;
                }
                GraphNode low = a.featureRank < b.featureRank ? a : b;
                GraphNode high = a.featureRank < b.featureRank ? b : a;
                if (writeSets.get(high.id).add(low.id)) {
                    featurePairs.add(new int[] {low.id, high.id});
                }
            }
        }
        int featureEdgeCount = featurePairs.size();

        for (int id = 0; id < nodes.size(); id++) {
            allSets.get(id).addAll(directSets.get(id));
            allSets.get(id).addAll(writeSets.get(id));
        }
        for (int id = 0; id < nodes.size(); id++) {
            for (int depId : allSets.get(id)) {
                allDependentSets.get(depId).add(id);
            }
            for (int depId : writeSets.get(id)) {
                writeDependentSets.get(depId).add(id);
            }
        }

        double totalWork = 0.0;
        for (GraphNode node : nodes) {
            node.directDeps = toArray(directSets.get(node.id));
            node.writeDeps = toArray(writeSets.get(node.id));
            node.allDeps = toArray(allSets.get(node.id));
            node.allDependents = toArray(allDependentSets.get(node.id));
            node.writeDependents = toArray(writeDependentSets.get(node.id));
            totalWork += node.duration;
        }

        List<SimTask> tasks = new ArrayList<>();
        for (int i = 0; i < orderedTasks.size(); i++) {
            TaskSpec spec = orderedTasks.get(i);
            TaskPlan plan = plans.get(i);
            int[][] layers = new int[plan.layerIds.size()][];
            for (int layerIndex = 0; layerIndex < plan.layerIds.size(); layerIndex++) {
                layers[layerIndex] = plan.layerIds.get(layerIndex);
            }
            tasks.add(new SimTask(
                    i,
                    spec.x,
                    spec.z,
                    spec.target.getIndex(),
                    spec.arrival,
                    layers,
                    toArray(plan.touched)));
        }

        return new ScenarioGraph(
                nodes,
                tasks,
                featurePairs,
                directEdgeCount,
                featureEdgeCount,
                totalWork);
    }

    private static int[] toArray(Set<Integer> values) {
        int[] result = new int[values.size()];
        int index = 0;
        for (int value : values) {
            result[index++] = value;
        }
        return result;
    }

    private static void resetSyntheticCosts() {
        for (int status = 0; status < SYNTHETIC_GENERATION_COST.length; status++) {
            GENERATION_COST[status] = SYNTHETIC_GENERATION_COST[status];
            LOADING_COST[status] = SYNTHETIC_GENERATION_COST[status] * 0.2;
        }
    }

    private static void loadStatusProfile(Path path, String metric) throws IOException {
        if (!metric.equals("mean") && !metric.equals("median") && !metric.equals("p90")
                && !metric.equals("p99")) {
            throw new IllegalArgumentException("Unsupported --status-metric: " + metric);
        }
        resetSyntheticCosts();
        List<String> lines = Files.readAllLines(path);
        for (String line : lines) {
            String trimmed = line.trim();
            if (trimmed.isEmpty() || trimmed.startsWith("#")) {
                continue;
            }
            String[] parts = trimmed.split("\\t");
            if (parts[0].equals("status_index")) {
                continue;
            }
            if (parts.length < 8) {
                throw new IllegalArgumentException("Malformed status profile row: " + line);
            }
            int statusIndex = Integer.parseInt(parts[0]);
            if (statusIndex < 0 || statusIndex >= SYNTHETIC_GENERATION_COST.length) {
                throw new IllegalArgumentException("Invalid status index: " + statusIndex);
            }
            String mode = parts[2];
            long sampleCount = Long.parseLong(parts[3]);
            if (sampleCount <= 0L) {
                continue;
            }
            double meanUs = Double.parseDouble(parts[4]);
            double medianUs = Double.parseDouble(parts[5]);
            double p90Us = Double.parseDouble(parts[6]);
            double p99Us = Double.parseDouble(parts[7]);
            double costMs = switch (metric) {
                case "mean" -> meanUs / 1_000.0;
                case "median" -> medianUs / 1_000.0;
                case "p90" -> p90Us / 1_000.0;
                default -> p99Us / 1_000.0;
            };
            if (mode.equals("generation")) {
                GENERATION_COST[statusIndex] = costMs;
            } else if (mode.equals("loading")) {
                LOADING_COST[statusIndex] = costMs;
            } else {
                throw new IllegalArgumentException("Invalid status mode: " + mode);
            }
        }
    }

    private static boolean overlaps(GraphNode a, GraphNode b) {
        int radius = a.writeRadius + b.writeRadius;
        return Math.abs(a.x - b.x) <= radius && Math.abs(a.z - b.z) <= radius;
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
        ChunkDependencies dependencies = ChunkPyramid.LOADING_PYRAMID
                .getStepTo(task.target)
                .accumulatedDependencies();
        if (dependencies.size() == 0) {
            return true;
        }
        int radius = dependencies.getRadius();
        for (int dx = -radius; dx <= radius; dx++) {
            for (int dz = -radius; dz <= radius; dz++) {
                int distance = Math.max(Math.abs(dx), Math.abs(dz));
                if (distance >= dependencies.size()) {
                    continue;
                }
                ChunkStatus required = dependencies.get(distance);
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

    private static SimulationResult runSimulation(
            ScenarioGraph graph, boolean dag, int workers) {
        return new Simulator(graph, dag, workers).run();
    }

    private static final class Scenario {
        final String name;
        final List<TaskSpec> tasks;
        final PersistedMap persisted;

        Scenario(String name, List<TaskSpec> tasks, PersistedMap persisted) {
            this.name = name;
            this.tasks = tasks;
            this.persisted = persisted;
        }
    }

    private static final class TaskSpec {
        final int x;
        final int z;
        final ChunkStatus target;
        final double arrival;

        TaskSpec(int x, int z, ChunkStatus target, double arrival) {
            this.x = x;
            this.z = z;
            this.target = target;
            this.arrival = arrival;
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

    private static final class TaskPlan {
        final List<Layer> layers = new ArrayList<>();
        final List<int[]> layerIds = new ArrayList<>();
        final PersistedMap stepPersisted;
        final Set<Integer> touched = new LinkedHashSet<>();

        TaskPlan(PersistedMap stepPersisted) {
            this.stepPersisted = stepPersisted;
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
        final int id;
        final NodeKey key;
        final int x;
        final int z;
        final int statusIndex;
        final ChunkStep step;
        final boolean generationStep;
        final double duration;
        final int writeRadius;
        final long sequence;
        final long featureRank;
        final boolean vanillaSync;
        final int originTask;
        int[] directDeps = new int[0];
        int[] writeDeps = new int[0];
        int[] allDeps = new int[0];
        int[] allDependents = new int[0];
        int[] writeDependents = new int[0];

        GraphNode(
                int id,
                NodeKey key,
                int x,
                int z,
                int statusIndex,
                ChunkStep step,
                boolean generationStep,
                double duration,
                int writeRadius,
                long sequence,
                long featureRank,
                boolean vanillaSync,
                int originTask) {
            this.id = id;
            this.key = key;
            this.x = x;
            this.z = z;
            this.statusIndex = statusIndex;
            this.step = step;
            this.generationStep = generationStep;
            this.duration = duration;
            this.writeRadius = writeRadius;
            this.sequence = sequence;
            this.featureRank = featureRank;
            this.vanillaSync = vanillaSync;
            this.originTask = originTask;
        }
    }

    private static final class SimTask {
        final int id;
        final int x;
        final int z;
        final int targetIndex;
        final double arrival;
        final int[][] layers;
        final int[] touched;

        SimTask(
                int id,
                int x,
                int z,
                int targetIndex,
                double arrival,
                int[][] layers,
                int[] touched) {
            this.id = id;
            this.x = x;
            this.z = z;
            this.targetIndex = targetIndex;
            this.arrival = arrival;
            this.layers = layers;
            this.touched = touched;
        }
    }

    private static final class ScenarioGraph {
        final List<GraphNode> nodes;
        final List<SimTask> tasks;
        final List<int[]> featurePairs;
        final int directEdgeCount;
        final int featureEdgeCount;
        final double totalWork;

        ScenarioGraph(
                List<GraphNode> nodes,
                List<SimTask> tasks,
                List<int[]> featurePairs,
                int directEdgeCount,
                int featureEdgeCount,
                double totalWork) {
            this.nodes = nodes;
            this.tasks = tasks;
            this.featurePairs = featurePairs;
            this.directEdgeCount = directEdgeCount;
            this.featureEdgeCount = featureEdgeCount;
            this.totalWork = totalWork;
        }
    }

    private static final class SimulationResult {
        final double makespan;
        final double utilizationPercent;
        final double idlePercent;

        SimulationResult(double makespan, double utilizationPercent, double idlePercent) {
            this.makespan = makespan;
            this.utilizationPercent = utilizationPercent;
            this.idlePercent = idlePercent;
        }
    }

    private static final class Completion {
        final double finish;
        final int nodeId;
        final boolean dispatcher;

        Completion(double finish, int nodeId, boolean dispatcher) {
            this.finish = finish;
            this.nodeId = nodeId;
            this.dispatcher = dispatcher;
        }
    }

    private static final class TaskRun {
        final SimTask task;
        int layerIndex;
        int pending;
        int claimCount;
        boolean finished;

        TaskRun(SimTask task) {
            this.task = task;
        }
    }

    private static final class Simulator {
        private static final byte NEW = 0;
        private static final byte READY = 1;
        private static final byte RUNNING = 2;
        private static final byte DONE = 3;

        final ScenarioGraph graph;
        final boolean dag;
        final int workers;
        final byte[] state;
        final boolean[] requested;
        final int[] remaining;
        final double[] startTime;
        final double[] finishTime;
        final List<ArrayList<Integer>> waiters;
        final TaskRun[] runs;
        final PriorityQueue<Integer> ready;
        final PriorityQueue<Integer> dispatcherReady;
        final PriorityQueue<Completion> running;

        double now;
        double idleWorkerTime;
        double maxFinish;
        int arrivedUnfinished;
        int completedTasks;
        int nextArrival;
        boolean dispatcherBusy;

        Simulator(ScenarioGraph graph, boolean dag, int workers) {
            this.graph = graph;
            this.dag = dag;
            this.workers = workers;
            int nodeCount = graph.nodes.size();
            state = new byte[nodeCount];
            requested = new boolean[nodeCount];
            remaining = new int[nodeCount];
            startTime = new double[nodeCount];
            finishTime = new double[nodeCount];
            Arrays.fill(startTime, Double.NaN);
            Arrays.fill(finishTime, Double.NaN);
            waiters = new ArrayList<>(nodeCount);
            for (int i = 0; i < nodeCount; i++) {
                waiters.add(new ArrayList<>());
                GraphNode node = graph.nodes.get(i);
                remaining[i] = dag ? node.allDeps.length : node.writeDeps.length;
            }
            runs = new TaskRun[graph.tasks.size()];
            for (int i = 0; i < runs.length; i++) {
                runs[i] = new TaskRun(graph.tasks.get(i));
            }
            ready = new PriorityQueue<>(Comparator
                    .comparingInt((Integer id) -> graph.nodes.get(id).originTask)
                    .thenComparingInt(id -> -graph.nodes.get(id).statusIndex)
                    .thenComparingLong(id -> graph.nodes.get(id).sequence));
            dispatcherReady = new PriorityQueue<>(
                    Comparator.comparingLong(id -> graph.nodes.get(id).sequence));
            running = new PriorityQueue<>(Comparator
                    .comparingDouble((Completion completion) -> completion.finish)
                    .thenComparingInt(completion -> completion.nodeId));
        }

        SimulationResult run() {
            double firstArrival = graph.tasks.isEmpty() ? 0.0 : graph.tasks.get(0).arrival;
            while (completedTasks < graph.tasks.size()
                    || !running.isEmpty()
                    || !ready.isEmpty()
                    || !dispatcherReady.isEmpty()) {
                while (nextArrival < graph.tasks.size()
                        && graph.tasks.get(nextArrival).arrival <= now + 1e-9) {
                    TaskRun task = runs[nextArrival];
                    arrivedUnfinished++;
                    if (dag) {
                        activateDagTask(task);
                    } else {
                        activateVanillaTask(task);
                    }
                    nextArrival++;
                }

                dispatch();

                if (running.isEmpty() && ready.isEmpty() && dispatcherReady.isEmpty()) {
                    if (nextArrival < graph.tasks.size()) {
                        double next = graph.tasks.get(nextArrival).arrival;
                        if (next > now) {
                            now = next;
                            continue;
                        }
                        continue;
                    }
                    if (completedTasks < graph.tasks.size()) {
                        throw new IllegalStateException(
                                "Simulation stalled: completed=" + completedTasks
                                        + " active=" + arrivedUnfinished);
                    }
                    break;
                }

                double nextCompletion = running.isEmpty()
                        ? Double.POSITIVE_INFINITY
                        : running.peek().finish;
                double nextArrivalTime = nextArrival < graph.tasks.size()
                        ? graph.tasks.get(nextArrival).arrival
                        : Double.POSITIVE_INFINITY;
                double next = Math.min(nextCompletion, nextArrivalTime);
                if (!Double.isFinite(next)) {
                    throw new IllegalStateException("No next event");
                }
                if (arrivedUnfinished > 0
                        || !running.isEmpty()
                        || !ready.isEmpty()
                        || !dispatcherReady.isEmpty()) {
                    idleWorkerTime += (workers - running.size()) * Math.max(0.0, next - now);
                }
                now = next;

                while (!running.isEmpty() && running.peek().finish <= now + 1e-9) {
                    completeNode(running.poll());
                }
            }

            verify();
            double makespan = maxFinish - firstArrival;
            double utilization = graph.totalWork / (workers * makespan) * 100.0;
            double idle = idleWorkerTime / (workers * makespan) * 100.0;
            return new SimulationResult(makespan, utilization, idle);
        }

        private void activateDagTask(TaskRun task) {
            int pending = 0;
            for (int nodeId : task.task.touched) {
                if (state[nodeId] == DONE) {
                    continue;
                }
                waiters.get(nodeId).add(task.task.id);
                pending++;
                if (!requested[nodeId]) {
                    requested[nodeId] = true;
                    maybeEnqueue(nodeId);
                }
            }
            task.pending = pending;
            if (pending == 0) {
                finishTask(task);
            }
        }

        private void activateVanillaTask(TaskRun task) {
            task.layerIndex = 0;
            task.pending = 0;
            advanceVanillaTask(task);
        }

        private void advanceVanillaTask(TaskRun task) {
            while (task.layerIndex < task.task.layers.length) {
                int[] layer = task.task.layers[task.layerIndex];
                task.pending = 0;
                for (int nodeId : layer) {
                    if (state[nodeId] == DONE) {
                        continue;
                    }
                    if (!requested[nodeId]) {
                        requested[nodeId] = true;
                        maybeEnqueue(nodeId);
                    }
                    waiters.get(nodeId).add(task.task.id);
                    task.pending++;
                }
                if (task.pending > 0) {
                    return;
                }
                task.layerIndex++;
            }
            finishTask(task);
        }

        private void maybeEnqueue(int nodeId) {
            if (requested[nodeId] && remaining[nodeId] == 0 && state[nodeId] == NEW) {
                state[nodeId] = READY;
                if (!dag && graph.nodes.get(nodeId).vanillaSync) {
                    dispatcherReady.add(nodeId);
                } else {
                    ready.add(nodeId);
                }
            }
        }

        private void dispatch() {
            if (!dag
                    && !dispatcherBusy
                    && running.size() < workers
                    && !dispatcherReady.isEmpty()) {
                Integer nodeId = pollRunnable(dispatcherReady);
                if (nodeId != null) {
                    startNode(nodeId, true);
                }
            }
            while (running.size() < workers) {
                Integer nodeId = pollRunnable(ready);
                if (nodeId == null) {
                    break;
                }
                startNode(nodeId, false);
            }
        }

        private Integer pollRunnable(PriorityQueue<Integer> queue) {
            while (!queue.isEmpty()) {
                int nodeId = queue.poll();
                if (state[nodeId] == READY && remaining[nodeId] == 0) {
                    return nodeId;
                }
            }
            return null;
        }

        private void startNode(int nodeId, boolean dispatcher) {
            if (remaining[nodeId] != 0) {
                throw new IllegalStateException(
                        "Ready node still has dependencies: " + graph.nodes.get(nodeId).key);
            }
            GraphNode node = graph.nodes.get(nodeId);
            for (int dependency : node.directDeps) {
                if (state[dependency] != DONE) {
                    throw new IllegalStateException(
                            "Node " + node.key + " started before dependency "
                                    + graph.nodes.get(dependency).key);
                }
            }
            state[nodeId] = RUNNING;
            startTime[nodeId] = now;
            if (dispatcher) {
                dispatcherBusy = true;
            }
            running.add(new Completion(now + node.duration, nodeId, dispatcher));
        }

        private void completeNode(Completion completion) {
            int nodeId = completion.nodeId;
            if (state[nodeId] != RUNNING) {
                throw new IllegalStateException("Completing non-running node " + nodeId);
            }
            if (completion.dispatcher) {
                dispatcherBusy = false;
            }
            state[nodeId] = DONE;
            finishTime[nodeId] = now;
            maxFinish = Math.max(maxFinish, now);
            GraphNode node = graph.nodes.get(nodeId);
            int[] dependents = dag ? node.allDependents : node.writeDependents;
            for (int dependent : dependents) {
                remaining[dependent]--;
                if (remaining[dependent] < 0) {
                    throw new IllegalStateException(
                            "Negative dependency count for " + graph.nodes.get(dependent).key);
                }
                maybeEnqueue(dependent);
            }
            for (int taskId : waiters.get(nodeId)) {
                TaskRun task = runs[taskId];
                if (task.finished) {
                    continue;
                }
                task.pending--;
                if (task.pending == 0) {
                    if (dag) {
                        finishTask(task);
                    } else {
                        task.layerIndex++;
                        advanceVanillaTask(task);
                    }
                }
            }
        }

        private void finishTask(TaskRun task) {
            if (task.finished) {
                return;
            }
            task.finished = true;
            task.claimCount++;
            arrivedUnfinished--;
            completedTasks++;
            maxFinish = Math.max(maxFinish, now);
        }

        private void verify() {
            int executed = 0;
            for (int i = 0; i < state.length; i++) {
                if (state[i] == DONE) {
                    executed++;
                }
            }
            if (executed != graph.nodes.size()) {
                throw new IllegalStateException(
                        "Executed node count " + executed + " != " + graph.nodes.size());
            }
            for (TaskRun run : runs) {
                if (!run.finished || run.claimCount != 1) {
                    throw new IllegalStateException("Task did not release claim exactly once");
                }
            }
            for (int[] pair : graph.featurePairs) {
                int low = pair[0];
                int high = pair[1];
                if (finishTime[low] > startTime[high] + 1e-6) {
                    throw new IllegalStateException(
                            "Feature conflict order violated: "
                                    + graph.nodes.get(low).key + " -> "
                                    + graph.nodes.get(high).key);
                }
            }
        }
    }
}
