package ca.bomberfish.metalgldrv.fabric.mixin;

import ca.bomberfish.metalgldrv.fabric.VanillaOptions;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Pseudo;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Pseudo
@Mixin(targets = {"net.minecraft.client.gui.screens.options.VideoSettingsScreen", "net.minecraft.class_446"}, remap = false)
public abstract class VideoSettingsMixin {
    // VideoOptionsScreen populated its own list in init() before addOptions existed.
    @Inject(method = {"addOptions()V", "method_60325()V", "method_25426()V"}, at = @At("TAIL"), remap = false, require = 0)
    private void metalgldrv$videoOptions(CallbackInfo ci) {
        VanillaOptions.append(this);
    }
}
