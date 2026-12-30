package ca.bomberfish.metalgldrv.fabric.mixin;

import ca.bomberfish.metalgldrv.fabric.GraphicsBackend;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Pseudo;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Minecraft 26.4+ defaults PreferredGraphicsApi.DEFAULT to Vulkan (MoltenVK on macOS) ahead of
 * OpenGL. When metalgldrv is active, move OpenGL to the front for DEFAULT while leaving explicit
 * VULKAN / OPENGL selections untouched. @Pseudo: the class only exists from 26.3 on (Mojang names).
 */
@Pseudo
@Mixin(targets = "net.minecraft.client.PreferredGraphicsApi", remap = false)
public abstract class PreferredGraphicsApiMixin {
    @Inject(method = "getBackendsToTry", at = @At("RETURN"), remap = false, require = 0)
    private void metalgldrv$preferOpenGL(CallbackInfoReturnable<Object[]> cir) {
        Object self = this;
        if (self instanceof Enum<?> e && "DEFAULT".equals(e.name())) {
            GraphicsBackend.reorderDefault(cir.getReturnValue());
        }
    }
}
