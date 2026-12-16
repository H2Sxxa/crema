import java.util.concurrent.CompletableFuture;

import net.minecraft.server.level.ChunkResult;
import net.minecraft.server.level.GeneratingChunkMap;
import net.minecraft.server.level.GenerationChunkHolder;
import net.minecraft.util.StaticCache2D;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.status.ChunkDependencies;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.level.chunk.status.ChunkStep;

public final class ProbeGenerationChunkHolder extends GenerationChunkHolder {
    private final int x;
    private final int z;
    private final int queueLevel;
    private final boolean[] completed;
    private final ChunkStep[] appliedSteps;
    private ChunkStatus persistedStatus;
    private ChunkStatus failStatus;

    public ProbeGenerationChunkHolder(
            ChunkPos pos,
            ChunkStatus initialPersisted,
            int queueLevel) {
        super(pos);
        this.x = pos.x();
        this.z = pos.z();
        this.queueLevel = queueLevel;
        this.persistedStatus = initialPersisted;
        int count = ChunkStatus.getStatusList().size();
        this.completed = new boolean[count];
        this.appliedSteps = new ChunkStep[count];
    }

    public int x() {
        return x;
    }

    public int z() {
        return z;
    }

    public boolean isCompleted(ChunkStatus status) {
        return completed[status.getIndex()];
    }

    public ChunkStep appliedStep(ChunkStatus status) {
        return appliedSteps[status.getIndex()];
    }

    public void setFailStatus(ChunkStatus failStatus) {
        this.failStatus = failStatus;
    }

    public void reset() {
        persistedStatus = null;
        for (int index = 0; index < completed.length; index++) {
            completed[index] = false;
            appliedSteps[index] = null;
        }
    }

    @Override
    public int getTicketLevel() {
        return 0;
    }

    @Override
    public int getQueueLevel() {
        return queueLevel;
    }

    @Override
    protected void addSaveDependency(CompletableFuture<?> future) {
    }

    @Override
    public ChunkStatus getPersistedStatus() {
        return persistedStatus;
    }

    CompletableFuture<ChunkResult<ChunkAccess>> applyFakeStep(
            ChunkStep step,
            GeneratingChunkMap chunkMap,
            StaticCache2D<GenerationChunkHolder> cache) {
        ChunkStatus target = step.targetStatus();
        int index = target.getIndex();
        if (target == failStatus) {
            return CompletableFuture.completedFuture(
                    ChunkResult.error("probe injected failure"));
        }
        if (completed[index]) {
            throw new IllegalStateException(
                    "Duplicate applyStep for (" + x + "," + z + ":" + target + ")");
        }
        if (target != ChunkStatus.EMPTY) {
            ChunkDependencies dependencies = step.directDependencies();
            int size = dependencies.size();
            int maxRadius = size - 1;
            for (int dx = -maxRadius; dx <= maxRadius; dx++) {
                for (int dz = -maxRadius; dz <= maxRadius; dz++) {
                    int distance = Math.max(Math.abs(dx), Math.abs(dz));
                    if (distance >= size) {
                        continue;
                    }
                    ChunkStatus required = dependencies.get(distance);
                    ProbeGenerationChunkHolder dependency = (ProbeGenerationChunkHolder)
                            cache.get(x + dx, z + dz);
                    if (!dependency.isCompleted(required)) {
                        throw new IllegalStateException(
                                "Dependency not complete for ("
                                        + x + "," + z + ":" + target + "): ("
                                        + (x + dx) + "," + (z + dz) + ":"
                                        + required + ")");
                    }
                }
            }
        }
        completed[index] = true;
        appliedSteps[index] = step;
        if (persistedStatus == null || target.isAfter(persistedStatus)) {
            persistedStatus = target;
        }
        return CompletableFuture.completedFuture(ChunkResult.of((ChunkAccess) null));
    }
}
