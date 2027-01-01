package ca.bomberfish.metalgldrv.fabric;

import static ca.bomberfish.metalgldrv.fabric.Ui.*;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.IntStream;

/** Native OptionInstance rows, including on installations without Cloth Config or Mod Menu. */
public final class VanillaOptions {
    public static void append(Object screen) {
        if (!System.getProperty("os.name", "").startsWith("Mac")) return;
        try {
            var adapter = new VanillaOptions();
            Object list = adapter.findList(screen);
            adapter.populate(list, new VideoOptions());
        } catch (Exception | LinkageError e) {
            Log.warn("Couldn't add metalgldrv controls to this version of Video Settings", e);
        }
    }

    private final boolean intermediary;
    private final Class<?> listType;
    private final Constructor<?> option, cycle, range;
    private final Method tooltip, add, header;
    private final Object intCodec;

    VanillaOptions() throws Exception {
        Class<?> type;
        try {
            type = Class.forName("net.minecraft.client.OptionInstance");
        } catch (ClassNotFoundException old) {
            type = Class.forName("net.minecraft.class_7172");
        }
        intermediary = type.getName().equals("net.minecraft.class_7172");
        listType = Class.forName(intermediary ? "net.minecraft.class_353" : "net.minecraft.client.gui.components.OptionsList");
        option = Arrays.stream(type.getConstructors()).filter(c -> c.getParameterCount() == 6).findFirst().orElseThrow();
        Class<?> codec = Class.forName("com.mojang.serialization.Codec");
        intCodec = codec.getField("INT").get(null);
        cycle = Class.forName(type.getName() + (intermediary ? "$class_7173" : "$Enum")).getConstructor(List.class, codec);
        range = Class.forName(type.getName() + (intermediary ? "$class_7174" : "$IntRange")).getConstructor(int.class, int.class);
        tooltip = type.getMethod(intermediary ? "method_42717" : "cachedConstantTooltip", componentClass());
        add = listType.getMethod(intermediary ? "method_20406" : "addBig", type);
        Method title;
        try {
            title = listType.getMethod(intermediary ? "method_75365" : "addHeader", componentClass());
        } catch (NoSuchMethodException olderList) {
            title = null;
        }
        header = title;
    }

    private Object findList(Object screen) throws Exception {
        for (Class<?> owner = screen.getClass(); owner != null; owner = owner.getSuperclass()) {
            for (Field f : owner.getDeclaredFields()) {
                if (f.getType() != listType) continue;
                f.setAccessible(true);
                return f.get(screen);
            }
        }
        throw new NoSuchFieldException(listType.getName());
    }

    void populate(Object list, VideoOptions settings) throws Exception {
        ConfigFile file = settings.read();
        for (var group : VideoOptions.GROUPS) {
            List<Object> rows = new ArrayList<>();
            for (var entry : group.entries()) rows.add(row(entry, settings, file));
            if (header != null) header.invoke(list, text("metalgldrv · " + group.title()));
            for (Object row : rows) add.invoke(list, row);
        }
    }

    Object row(VideoOptions.Option entry, VideoOptions settings, ConfigFile file) throws Exception {
        String name = (header == null ? "metalgldrv · " : "") + entry.title();
        Class<?>[] parameters = option.getParameterTypes();
        Object description = tooltip.invoke(null, text(entry.tooltip()));
        Object caption = callback(parameters[2], args -> text(name + "  ·  " + entry.labels()[(int)args[1]]));
        int count = entry.labels().length;
        Object choices = count > 12 ? range.newInstance(0, count - 1)
                : cycle.newInstance(IntStream.range(0, count).boxed().toList(), intCodec);
        Object listener = callback(parameters[5], args -> {
            settings.change(entry, (int)args[0]);
            settings.save();
            return null;
        });
        return option.newInstance(name, description, caption, choices, entry.read(file), listener);
    }
}
