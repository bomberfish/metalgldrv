package ca.bomberfish.metalgldrv.fabric;

import static ca.bomberfish.metalgldrv.fabric.Ui.*;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.function.Supplier;
import net.caffeinemc.mods.sodium.api.config.ConfigEntryPoint;
import net.caffeinemc.mods.sodium.api.config.StorageEventHandler;
import net.caffeinemc.mods.sodium.api.config.option.OptionFlag;
import net.caffeinemc.mods.sodium.api.config.structure.ConfigBuilder;

/** Sodium's public config API. The entrypoint is loaded only by Sodium. */
public final class SodiumOptions implements ConfigEntryPoint {
    private enum Presentation { FIFO, MAILBOX, IMMEDIATE, VSYNC }
    private enum Profile { DEFAULT, STRICT, SUPER_STRICT, TURBOHAX, SPEEDDEMON }
    private enum Color { DISPLAY, SRGB, P3, UNTAGGED }
    private enum Os { WINDOWS, LINUX, UNKNOWN, MACOS }
    private enum LogLevel { ERROR, WARN, INFO, DEBUG, TRACE }
    private enum Context { AUTO, CORE, COMPATIBILITY }
    private enum Quirks { DEFAULT, WARN, INVARIANT, BOTH }
    private enum Destination { OFF, DOCUMENTS }
    private enum Preparation { AUTO, COMPUTE }

    @Override
    public void registerConfigLate(ConfigBuilder builder) {
        if (!System.getProperty("os.name", "").startsWith("Mac")) return;
        try {
            register(builder, new VideoOptions());
        } catch (Exception | LinkageError e) {
            Log.warn("Couldn't register metalgldrv video settings with this version of Sodium", e);
        }
    }

    // Use the public builders with the game's actual Component and Identifier
    // classes. Older Fabric releases use intermediary names in these signatures.
    static void register(ConfigBuilder builder, VideoOptions options) throws Exception {
        StorageEventHandler storage = options::save;
        var pages = new ArrayList<Object>();
        Method parse;
        try {
            parse = Class.forName("net.minecraft.resources.Identifier").getMethod("parse", String.class);
        } catch (ClassNotFoundException e) {
            parse = Class.forName("net.minecraft.class_2960").getMethod("method_60654", String.class);
        }
        for (var group : VideoOptions.GROUPS) {
            Object page = call(builder, "createOptionPage");
            call(page, "setName", text(group.title()));
            Object rows = call(builder, "createOptionGroup");
            for (var option : group.entries()) {
                Object id = parse.invoke(null, "metalgldrv:" + option.id());
                Object row = createOption(builder, options, option, id);
                call(row, "setName", text(option.title()));
                call(row, "setTooltip", text(option.tooltip()));
                call(row, "setStorageHandler", storage);
                if (option.restart()) call(row, "setFlags", (Object) new OptionFlag[]{OptionFlag.REQUIRES_GAME_RESTART});
                if (LiveSettings.overridden(option.key())) call(row, "setEnabled", false);
                call(rows, "addOption", row);
            }
            call(page, "addOptionGroup", rows);
            pages.add(page);
        }
        Object mod = call(builder, "registerOwnModOptions");
        for (Object page : pages) call(mod, "addPage", page);
    }

    private static Object createOption(ConfigBuilder builder, VideoOptions options, VideoOptions.Option option, Object id)
            throws Exception {
        if (option.toggle()) {
            Object row = call(builder, "createBooleanOption", id);
            call(row, "setDefaultValue", option.initial() == 1);
            call(row, "setBinding", (Consumer<Boolean>) v -> options.change(option, v ? 1 : 0),
                    (Supplier<Boolean>) () -> option.read(options.read()) == 1);
            return row;
        }
        Class<? extends Enum<?>> type = switch (option.key()) {
            case "PRESENTATION" -> Presentation.class;
            case "ACCURACY" -> Profile.class;
            case "COLORSPACE" -> Color.class;
            case "spoof_shader_os" -> Os.class;
            case "LOG" -> LogLevel.class;
            case "PROFILE" -> Context.class;
            case "GLSL_QUIRKS" -> Quirks.class;
            case "LOG_FILE" -> Destination.class;
            case "TESS_PASS1" -> Preparation.class;
            default -> null;
        };
        if (type != null) {
            Enum<?>[] choices = type.getEnumConstants();
            Object row = call(builder, "createEnumOption", id, type);
            call(row, "setElementNameProvider", (Function<Enum<?>, Object>) v -> text(option.labels()[v.ordinal()]));
            call(row, "setDefaultValue", choices[option.initial()]);
            call(row, "setBinding", (Consumer<Enum<?>>) v -> options.change(option, v.ordinal()),
                    (Supplier<Enum<?>>) () -> choices[option.read(options.read())]);
            return row;
        }
        Object row = call(builder, "createIntegerOption", id);
        call(row, "setRange", 0, option.labels().length - 1, 1);
        call(row, "setDefaultValue", option.initial());
        Class<?> formatter = Class.forName("net.caffeinemc.mods.sodium.api.config.option.ControlValueFormatter");
        call(row, "setValueFormatter", callback(formatter, args -> text(option.labels()[(Integer) args[0]])));
        call(row, "setBinding", (Consumer<Integer>) v -> options.change(option, v),
                (Supplier<Integer>) () -> option.read(options.read()));
        return row;
    }
}
