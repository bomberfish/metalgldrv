package ca.bomberfish.metalgldrv.fabric;

import com.terraformersmc.modmenu.api.ConfigScreenFactory;
import java.lang.reflect.Array;
import static ca.bomberfish.metalgldrv.fabric.Ui.*;
import java.lang.reflect.Proxy;
import java.util.Arrays;
import java.util.function.Consumer;
import java.util.function.Function;

/**
 * The config screen (Mod Menu's "Configure" button), built with Cloth Config when it's installed.
 *
 * The mod has no compile-time dependency on Minecraft, so that one jar serves 1.20.2 to 26.x: Minecraft's
 * runtime class names are intermediary ones up to 1.21 and Mojang's from 26.1. Cloth Config and Minecraft's
 * text class are therefore reached through reflection, and Mod Menu's ConfigScreenFactory (whose create()
 * takes a Screen) is implemented with a Proxy.
 */
final class ClothConfigScreen {
    private ClothConfigScreen() {}

    /** Mod Menu's factory: Cloth Config's screen, or no screen when Cloth Config isn't installed. */
    static ConfigScreenFactory<?> factory() {
        ClassLoader cl = ClothConfigScreen.class.getClassLoader();
        return (ConfigScreenFactory<?>) Proxy.newProxyInstance(cl, new Class<?>[] {ConfigScreenFactory.class}, (proxy, m, args) -> {
            switch (m.getName()) {
                case "create":
                    return clothAvailable() ? build(args[0]) : null;
                case "hashCode":
                    return System.identityHashCode(proxy);
                case "equals":
                    return proxy == args[0];
                case "toString":
                    return "metalgldrv config screen factory";
                default:
                    return null;
            }
        });
    }

    static boolean clothAvailable() {
        try {
            Class.forName("me.shedaniel.clothconfig2.api.ConfigBuilder", false, ClothConfigScreen.class.getClassLoader());
            return true;
        } catch (ClassNotFoundException e) {
            return false;
        }
    }

    private static Object build(Object parent) throws Exception {
        VideoOptions options = new VideoOptions();
        ConfigFile cfg = options.read();
        Class<?> builderClass = Class.forName("me.shedaniel.clothconfig2.api.ConfigBuilder", true, ClothConfigScreen.class.getClassLoader());
        Object builder = builderClass.getMethod("create").invoke(null);
        call(builder, "setParentScreen", parent);
        call(builder, "setTitle", text("metalgldrv"));
        call(builder, "setSavingRunnable", (Runnable) options::save);
        Object entries = call(builder, "entryBuilder");
        for (var group : VideoOptions.GROUPS) {
            Object category = call(builder, "getOrCreateCategory", text(group.title()));
            for (var option : group.entries()) {
                int current = option.read(cfg);
                String[] labels = option.labels();
                if (option.toggle()) {
                    add(category, toggle(entries, option.title(), current == 1, option.initial() == 1,
                            v -> options.change(option, v ? 1 : 0), option.restart(), option.tooltip()));
                } else if (option.key().equals("RENDER_SCALE")) {
                    Object slider = call(entries, "startIntSlider", text("Render resolution (%)"), current + 25, 25, 100);
                    call(slider, "setDefaultValue", 100);
                    call(slider, "setSaveConsumer", ifChanged(current + 25, v -> options.change(option, v - 25)));
                    finish(slider, option.restart(), option.tooltip());
                    add(category, call(slider, "build"));
                } else {
                    add(category, selector(entries, option.title(), labels, labels[current], labels[option.initial()],
                            option.restart(), v -> options.change(option, Arrays.asList(labels).indexOf(v)), option.tooltip()));
                }
            }
        }
        return call(builder, "build");
    }

    private static Object toggle(Object entries, String name, boolean value, boolean def, Consumer<Boolean> save, boolean restart,
                                 String... tooltip) throws Exception {
        Object b = call(entries, "startBooleanToggle", text(name), value);
        call(b, "setDefaultValue", def);
        call(b, "setSaveConsumer", ifChanged(value, save));
        finish(b, restart, tooltip);
        return call(b, "build");
    }

    private static Object selector(Object entries, String name, String[] values, String value, String def, boolean restart,
                                   Consumer<String> save, String... tooltip) throws Exception {
        Object b = call(entries, "startSelector", text(name), values, value);
        call(b, "setDefaultValue", (Object) def);
        call(b, "setSaveConsumer", ifChanged(value, save));
        Function<Object, Object> names = v -> text(String.valueOf(v));
        call(b, "setNameProvider", names);
        finish(b, restart, tooltip);
        return call(b, "build");
    }

    // Cloth Config saves every entry: those left alone keep what the file says, which the screen may only show
    // approximately (METALGLDRV_RENDER_SCALE=0.6, METALGLDRV_HITCH_MS=50).
    private static <T> Consumer<T> ifChanged(T shown, Consumer<T> save) {
        return v -> {
            if (!v.equals(shown)) save.accept(v);
        };
    }

    private static void finish(Object builder, boolean restart, String... tooltip) throws Exception {
        if (restart) {
            try {
                call(builder, "requireRestart", true);  // Cloth Config 4.11+
            } catch (NoSuchMethodException ignored) {
            }
        }
        if (tooltip.length > 0) {
            Object lines = Array.newInstance(componentClass(), tooltip.length);
            for (int i = 0; i < tooltip.length; i++) Array.set(lines, i, text(tooltip[i]));
            call(builder, "setTooltip", lines);
        }
    }

    private static void add(Object category, Object entry) throws Exception {
        call(category, "addEntry", entry);
    }

}
