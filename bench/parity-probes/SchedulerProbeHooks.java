import java.util.IdentityHashMap;
import java.util.concurrent.CompletableFuture;

import net.minecraft.server.level.GeneratingChunkMap;
import net.minecraft.server.level.GenerationChunkHolder;
import net.minecraft.util.StaticCache2D;
import net.minecraft.world.level.chunk.status.ChunkStep;

public final class SchedulerProbeHooks {
    public static final IdentityHashMap<Object, Integer> RELEASES = new IdentityHashMap<>();

    private SchedulerProbeHooks() {
    }

    public static void reset() {
        RELEASES.clear();
    }

    public static void onRelease(Object task) {
        RELEASES.merge(task, 1, Integer::sum);
    }

    public static CompletableFuture<?> applyStep(
            GenerationChunkHolder holder,
            ChunkStep step,
            GeneratingChunkMap chunkMap,
            StaticCache2D<GenerationChunkHolder> cache) {
        if (holder instanceof ProbeGenerationChunkHolder probe) {
            return probe.applyFakeStep(step, chunkMap, cache);
        }
        throw new IllegalStateException("Unexpected holder " + holder);
    }
}
