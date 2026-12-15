import java.io.IOException;
import java.io.InputStream;
import java.net.URL;
import java.net.URLClassLoader;
import java.security.ProtectionDomain;

import org.objectweb.asm.ClassReader;
import org.objectweb.asm.ClassVisitor;
import org.objectweb.asm.ClassWriter;
import org.objectweb.asm.MethodVisitor;
import org.objectweb.asm.Opcodes;

final class SchedulerProbeClassLoader extends URLClassLoader {
    private static final String HOLDER = "net.minecraft.server.level.GenerationChunkHolder";
    private static final String TASK = "net.minecraft.server.level.ChunkGenerationTask";
    private static final String PEER = "net.minecraft.server.level.ChunkTaskPriorityQueue";

    SchedulerProbeClassLoader(URL[] urls) {
        super(urls, ClassLoader.getPlatformClassLoader());
    }

    @Override
    protected Class<?> findClass(String name) throws ClassNotFoundException {
        if (HOLDER.equals(name) || TASK.equals(name)) {
            String resource = name.replace('.', '/') + ".class";
            URL url = findResource(resource);
            if (url == null) {
                throw new ClassNotFoundException(name);
            }
            try (InputStream input = url.openStream()) {
                byte[] patched = patch(name, input.readAllBytes());
                ProtectionDomain domain = signedPackageDomain();
                if (domain == null) {
                    return defineClass(name, patched, 0, patched.length);
                }
                return defineClass(name, patched, 0, patched.length, domain);
            } catch (IOException exception) {
                throw new ClassNotFoundException(name, exception);
            }
        }
        return super.findClass(name);
    }

    private ProtectionDomain signedPackageDomain() {
        try {
            Class<?> peer = Class.forName(PEER, false, this);
            return peer.getProtectionDomain();
        } catch (ClassNotFoundException exception) {
            return null;
        }
    }

    private static byte[] patch(String name, byte[] original) {
        ClassReader reader = new ClassReader(original);
        ClassWriter writer = new ClassWriter(reader, ClassWriter.COMPUTE_MAXS);
        ClassVisitor visitor = new ClassVisitor(Opcodes.ASM9, writer) {
            @Override
            public void visitEnd() {
                if (HOLDER.equals(name)) {
                    addHolderBridge(this);
                } else {
                    addTaskBridges(this);
                }
                super.visitEnd();
            }
        };
        reader.accept(visitor, 0);
        return writer.toByteArray();
    }

    private static void addHolderBridge(ClassVisitor visitor) {
        MethodVisitor method = visitor.visitMethod(
                Opcodes.ACC_PUBLIC,
                "crema$applyStep",
                "(Lnet/minecraft/world/level/chunk/status/ChunkStep;"
                        + "Lnet/minecraft/server/level/GeneratingChunkMap;"
                        + "Lnet/minecraft/util/StaticCache2D;)"
                        + "Ljava/util/concurrent/CompletableFuture;",
                null,
                null);
        method.visitCode();
        method.visitVarInsn(Opcodes.ALOAD, 0);
        method.visitVarInsn(Opcodes.ALOAD, 1);
        method.visitVarInsn(Opcodes.ALOAD, 2);
        method.visitVarInsn(Opcodes.ALOAD, 3);
        method.visitMethodInsn(
                Opcodes.INVOKESTATIC,
                "SchedulerProbeHooks",
                "applyStep",
                "(Lnet/minecraft/server/level/GenerationChunkHolder;"
                        + "Lnet/minecraft/world/level/chunk/status/ChunkStep;"
                        + "Lnet/minecraft/server/level/GeneratingChunkMap;"
                        + "Lnet/minecraft/util/StaticCache2D;)"
                        + "Ljava/util/concurrent/CompletableFuture;",
                false);
        method.visitInsn(Opcodes.ARETURN);
        method.visitMaxs(0, 0);
        method.visitEnd();
    }

    private static void addTaskBridges(ClassVisitor visitor) {
        MethodVisitor cache = visitor.visitMethod(
                Opcodes.ACC_PUBLIC,
                "crema$cache",
                "()Lnet/minecraft/util/StaticCache2D;",
                null,
                null);
        cache.visitCode();
        cache.visitVarInsn(Opcodes.ALOAD, 0);
        cache.visitFieldInsn(
                Opcodes.GETFIELD,
                "net/minecraft/server/level/ChunkGenerationTask",
                "cache",
                "Lnet/minecraft/util/StaticCache2D;");
        cache.visitInsn(Opcodes.ARETURN);
        cache.visitMaxs(0, 0);
        cache.visitEnd();

        MethodVisitor marked = visitor.visitMethod(
                Opcodes.ACC_PUBLIC,
                "crema$isMarkedForCancellation",
                "()Z",
                null,
                null);
        marked.visitCode();
        marked.visitVarInsn(Opcodes.ALOAD, 0);
        marked.visitFieldInsn(
                Opcodes.GETFIELD,
                "net/minecraft/server/level/ChunkGenerationTask",
                "markedForCancellation",
                "Z");
        marked.visitInsn(Opcodes.IRETURN);
        marked.visitMaxs(0, 0);
        marked.visitEnd();

        MethodVisitor canLoad = visitor.visitMethod(
                Opcodes.ACC_PUBLIC,
                "crema$canLoadWithoutGeneration",
                "()Z",
                null,
                null);
        canLoad.visitCode();
        canLoad.visitVarInsn(Opcodes.ALOAD, 0);
        canLoad.visitMethodInsn(
                Opcodes.INVOKEVIRTUAL,
                "net/minecraft/server/level/ChunkGenerationTask",
                "canLoadWithoutGeneration",
                "()Z",
                false);
        canLoad.visitInsn(Opcodes.IRETURN);
        canLoad.visitMaxs(0, 0);
        canLoad.visitEnd();

        MethodVisitor release = visitor.visitMethod(
                Opcodes.ACC_PUBLIC,
                "crema$releaseClaim",
                "()V",
                null,
                null);
        release.visitCode();
        release.visitVarInsn(Opcodes.ALOAD, 0);
        release.visitMethodInsn(
                Opcodes.INVOKESTATIC,
                "SchedulerProbeHooks",
                "onRelease",
                "(Ljava/lang/Object;)V",
                false);
        release.visitVarInsn(Opcodes.ALOAD, 0);
        release.visitMethodInsn(
                Opcodes.INVOKEVIRTUAL,
                "net/minecraft/server/level/ChunkGenerationTask",
                "releaseClaim",
                "()V",
                false);
        release.visitInsn(Opcodes.RETURN);
        release.visitMaxs(0, 0);
        release.visitEnd();
    }
}
