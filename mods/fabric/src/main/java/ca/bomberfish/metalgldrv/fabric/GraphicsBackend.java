package ca.bomberfish.metalgldrv.fabric;

/**
 * Graphics backend preference for Minecraft 26.4+ (RenderPearl).
 *
 * From Minecraft 26.4 on, PreferredGraphicsApi.DEFAULT tries Vulkan (MoltenVK on macOS) before
 * OpenGL, so with the default setting Minecraft never initializes OpenGL and metalgldrv never
 * runs. While metalgldrv is active and prefer_opengl is on (the default), PreferredGraphicsApiMixin
 * moves GlBackend to the front of DEFAULT's list so metalgldrv is used automatically. Explicit
 * choices (Prefer Vulkan in Video Settings or --graphicsBackend vulkan) are left alone.
 */
public final class GraphicsBackend {
    private static volatile boolean preferOpenGL;
    private static volatile boolean logged;

    private GraphicsBackend() {}

    /** Configures whether DEFAULT prefers OpenGL (prefer_opengl = true by default). */
    static void configure(String setting) {
        preferOpenGL = setting == null || setting.trim().isEmpty() || !Bootstrap.isFalse(setting);
    }

    /** Reorders a PreferredGraphicsApi.DEFAULT backend array in place so GlBackend is tried first. */
    public static void reorderDefault(Object[] backends) {
        if (!preferOpenGL || backends == null || backends.length < 2) return;
        if (isOpenGL(backends[0])) return;
        for (int i = 1; i < backends.length; i++) {
            if (!isOpenGL(backends[i])) continue;
            Object gl = backends[i];
            System.arraycopy(backends, 0, backends, 1, i);
            backends[0] = gl;
            if (!logged) {
                logged = true;
                Log.info("using OpenGL (metalgldrv) for Default graphics API instead of Vulkan "
                         + "(pick Prefer Vulkan in Video Settings, or set prefer_opengl=false in config/"
                         + Bootstrap.CONFIG_FILE + ", to use Vulkan)");
            }
            return;
        }
    }

    private static boolean isOpenGL(Object backend) {
        if (backend == null) return false;
        if (backend.getClass().getName().equals("com.mojang.renderpearl.backend.opengl.GlBackend")) return true;
        try {
            return "OpenGL".equals(backend.getClass().getMethod("getName").invoke(backend));
        } catch (Throwable ignored) {
            return false;
        }
    }
}
