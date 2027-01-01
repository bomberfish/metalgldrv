package ca.bomberfish.metalgldrv.fabric;

import java.nio.file.Path;
import net.caffeinemc.mods.sodium.client.config.ConfigManager.ModMetadata;
import net.caffeinemc.mods.sodium.client.config.builder.ConfigBuilderImpl;
import net.caffeinemc.mods.sodium.client.config.structure.OptionPage;
import net.caffeinemc.mods.sodium.client.config.structure.StatefulOption;
import net.minecraft.client.OptionInstance;

/** Optional integration test with the actual Minecraft 26.4.1 and Sodium 0.9.4 classes. */
public class VideoApiTest {
    public static void main(String[] args) throws Exception {
        var options = new VideoOptions(Path.of(args[0]));
        var vanilla = new VanillaOptions();
        int count = 0;
        for (var group : VideoOptions.GROUPS) {
            for (var entry : group.entries()) {
                var row = (OptionInstance<?>) vanilla.row(entry, options, options.read());
                if (!row.get().equals(entry.initial())) throw new AssertionError(entry.title());
                count++;
            }
        }

        var builder = new ConfigBuilderImpl(id -> new ModMetadata("metalgldrv", "1"), "metalgldrv");
        SodiumOptions.register(builder, options);
        var config = builder.build().iterator().next();
        int tested = 0;
        for (var page : config.pages()) {
            for (var group : ((OptionPage) page).groups()) {
                for (var row : group.options()) {
                    exercise((StatefulOption<?>) row);
                    tested++;
                }
            }
        }
        if (tested != count) throw new AssertionError("Sodium built " + tested + " rows, expected " + count);
        System.out.println("PASS (" + count + " vanilla rows and Sodium bindings)");
    }

    @SuppressWarnings("unchecked")
    private static <T> void exercise(StatefulOption<T> row) {
        var binding = row.getBinding();
        T value = binding.load();
        Object next;
        if (value instanceof Boolean b) next = !b;
        else if (value instanceof Enum<?> e) {
            var choices = e.getDeclaringClass().getEnumConstants();
            next = choices[(e.ordinal() + 1) % choices.length];
        } else next = value.equals(0) ? 1 : 0;
        binding.save((T) next);
        if (!binding.load().equals(value)) throw new AssertionError("Saved before Apply");
        row.getStorage().afterSave();
        if (!binding.load().equals(next)) throw new AssertionError(row.getName().getString());
    }
}
