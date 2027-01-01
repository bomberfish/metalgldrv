package ca.bomberfish.metalgldrv.fabric;

import java.lang.reflect.Method;
import java.lang.reflect.Proxy;
import java.util.function.Function;
import net.fabricmc.loader.api.MappingResolver;
import net.fabricmc.loader.api.FabricLoader;

/** Shared adapters for optional mod APIs and Minecraft's two naming schemes. */
final class Ui {
    static Object callback(Class<?> type, Function<Object[], Object> body) {
        return Proxy.newProxyInstance(Ui.class.getClassLoader(), new Class<?>[]{type}, (proxy, method, args) -> {
            if (method.getDeclaringClass() == Object.class) return switch (method.getName()) {
                case "equals" -> proxy == args[0];
                case "hashCode" -> System.identityHashCode(proxy);
                default -> "metalgldrv " + type.getSimpleName();
            };
            return body.apply(args);
        });
    }

    // Calls the public method `name` whose parameters accept `args` (primitive booleans included).
    static Object call(Object target, String name, Object... args) throws Exception {
        for (Method m : target.getClass().getMethods()) {
            if (!m.getName().equals(name) || m.getParameterCount() != args.length) continue;
            Class<?>[] p = m.getParameterTypes();
            boolean ok = true;
            for (int i = 0; i < p.length && ok; i++) {
                Object a = args[i];
                if (p[i] == boolean.class) ok = a instanceof Boolean;
                else if (p[i] == int.class) ok = a instanceof Integer;
                else ok = a == null ? !p[i].isPrimitive() : p[i].isInstance(a);
            }
            if (!ok) continue;
            m.setAccessible(true);  // the builders are often package-private implementation classes
            return m.invoke(target, args);
        }
        throw new NoSuchMethodException(target.getClass().getName() + "." + name + " (" + args.length + " arguments)");
    }

    // ---- Minecraft's text class: Mojang names from 26.1, intermediary names before ----

    private static volatile Method literal;

    static Class<?> componentClass() throws Exception {
        literalMethod();
        return literal.getDeclaringClass();
    }

    static Object text(String s) {
        try {
            return literalMethod().invoke(null, s);
        } catch (Exception e) {
            throw new IllegalStateException("can't create Minecraft text: " + e, e);
        }
    }

    private static Method literalMethod() throws Exception {
        Method m = literal;
        if (m != null) return m;
        ClassLoader cl = Ui.class.getClassLoader();
        try {
            m = Class.forName("net.minecraft.network.chat.Component", false, cl).getMethod("literal", String.class);
        } catch (ClassNotFoundException e) {
            MappingResolver r = FabricLoader.getInstance().getMappingResolver();
            String cls = r.mapClassName("intermediary", "net.minecraft.class_2561");
            String method = r.mapMethodName("intermediary", "net.minecraft.class_2561", "method_43470",
                                            "(Ljava/lang/String;)Lnet/minecraft/class_5250;");
            m = Class.forName(cls, false, cl).getMethod(method, String.class);
        }
        literal = m;
        return m;
    }
}
