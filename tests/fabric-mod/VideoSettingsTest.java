package ca.bomberfish.metalgldrv.fabric;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.Set;
import net.fabricmc.loader.api.FakeLoader;

/** Run in a fresh JVM with a temporary Fabric instance and the actual bundled JNI driver. */
public class VideoSettingsTest {
    private static void check(boolean ok, String detail) {
        if (!ok) throw new AssertionError(detail);
    }

    // Exercise the packaged handler without loading ZogBattle or starting a game.
    private static void checkRelaunch(boolean active) throws Exception {
        var handler = Class.forName("ca.bomberfish.metalgldrv.fabric.mixin.ZogRelaunchMixin")
                .getDeclaredMethod("metalgldrv$restoreFirstThread", String[].class);
        handler.setAccessible(true);
        String javaPath = "/Java Home/bin/java", file = "@/game dir/launch.args";
        String[] original = {javaPath, file};
        String[] result = (String[])handler.invoke(null, (Object)original);
        String[] expected = active ? new String[]{javaPath, "-XstartOnFirstThread", file} : original;
        check(java.util.Arrays.equals(result, expected), "wrong macOS relaunch command");
        check(handler.invoke(null, (Object)result) == result, "duplicate first-thread option");
        String[] other = {javaPath, "-version"};
        check(handler.invoke(null, (Object)other) == other, "unrelated Java command changed");
    }

    public static void main(String[] args) throws Exception {
        checkRelaunch(false);
        Path dir = Files.createDirectories(Path.of(args[0]));
        Path file = dir.resolve(Bootstrap.CONFIG_FILE);
        Files.writeString(file, "# keep this\nunknown=value\nmetalgldrv.mailbox=1\nMETALGLDRV_MAILBOX=1\n"
                + "METALGLDRV_SWAP-INTERVAL:1\nmetalgldrv.swap.interval 1\nMETALGLDRV_TESS_FAST=off\n"
                + "metalgldrv.lazy-compile=0\nMETALGLDRV_SWAP_INTERVAL=\\\n    0\nMETALGLDRV_HITCH_MS=73\n");
        FakeLoader.install(new FakeLoader(dir, Set.of()));
        new MetalGLDrvPreLaunch().onPreLaunch();
        check("jni".equals(System.getProperty("metalgldrv.activation")), "driver unavailable");
        checkRelaunch(true);
        check("0".equals(System.getProperty("metalgldrv.SWAP_INTERVAL")), "last alias did not win at startup");
        check(LiveSettings.update("TESS_FAST", -1) == 0, "native driver ignored off");
        check(LiveSettings.update("LAZY_COMPILE", -1) == 1, "launcher override lost");
        VideoOptions options = new VideoOptions(file);
        var present = VideoOptions.GROUPS.get(0).entries().get(0);
        check(present.read(options.read()) == 2, "swap interval override");
        for (int mode : new int[]{1, 0, 1, 3, 2, 0}) {
            options.change(present, mode);
            options.save();
            check(present.read(options.read()) == mode, "presentation did not round trip");
            check(LiveSettings.update("PRESENTATION", -1) == mode, "driver presentation override");
        }
        String saved = Files.readString(file);
        check(!saved.contains("mailbox") && !saved.contains("MAILBOX") && !saved.contains("SWAP_INTERVAL"), "stale mode");
        check(!saved.contains("SWAP-INTERVAL") && !saved.contains("swap.interval") && !saved.contains("    0"), "stale alias");
        check(saved.contains("METALGLDRV_HITCH_MS=73"), "unrelated custom setting lost");

        Set<String> ids = new HashSet<>();
        for (var group : VideoOptions.GROUPS) for (var option : group.entries()) {
            String key = option.key();
            check(ids.add(option.id()), key + " duplicate ID");
            check(option.labels().length == option.values().length, key + " choice mismatch");
            for (int i = 0; i < option.labels().length; ++i) {
                options.change(option, i);
                options.save();
                check(option.read(options.read()) == i, key + " did not round trip index " + i);
                if (option.restart()) continue;
                if (key.equals("spoof_shader_os")) {
                    String expected = new String[]{"MC_OS_WINDOWS", "MC_OS_LINUX", "MC_OS_UNKNOWN", null}[i];
                    check(java.util.Objects.equals(ShaderOs.define(), expected), "Iris OS");
                } else {
                    int expected = key.equals("TESS_PASS1") || key.equals("COLORSPACE") ? i : Integer.parseInt(option.values()[i]);
                    if (key.equals("LAZY_COMPILE")) expected = 1; // JVM override from run.sh
                    check(LiveSettings.update(key, -1) == expected, key + " live value at " + i);
                }
            }
        }
        check(Files.readString(file).startsWith("# keep this\nunknown=value\n"), "lost comments or unrelated property");
        check(LiveSettings.update("STRICT", 1) == -1, "unsafe live change accepted");
        System.out.println("PASS (" + ids.size() + " video settings)");
    }
}
