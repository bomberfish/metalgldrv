package ca.bomberfish.metalgldrv.fabric.mixin;

import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Pseudo;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.ModifyArg;

/**
 * ZogBattle rebuilds the client JVM command from RuntimeMXBean.getInputArguments().
 * That list omits the macOS launcher flag needed by SDL's Cocoa video backend.
 * Keep the updater's argument file intact and restore the flag on the Java command.
 */
@Pseudo
@Mixin(targets = "dev.zogbattle.client.update.Relaunch", remap = false)
public abstract class ZogRelaunchMixin {
    @ModifyArg(method = "start(Ljava/nio/file/Path;[Ljava/lang/String;Ljava/util/Map;)Ljava/lang/Process;",
            at = @At(value = "INVOKE", target = "Ljava/lang/ProcessBuilder;<init>([Ljava/lang/String;)V"),
            index = 0, remap = false, require = 0)
    private static String[] metalgldrv$restoreFirstThread(String[] command) {
        if (command.length != 2 || !command[1].startsWith("@")) return command;
        if (!System.getProperty("os.name", "").startsWith("Mac")) return command;
        String activation = System.getProperty("metalgldrv.activation", "");
        if (!activation.equals("jni") && !activation.equals("agent")) return command;
        return new String[] {command[0], "-XstartOnFirstThread", command[1]};
    }
}
