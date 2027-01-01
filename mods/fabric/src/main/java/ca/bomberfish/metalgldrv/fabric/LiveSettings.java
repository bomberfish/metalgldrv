package ca.bomberfish.metalgldrv.fabric;

import java.util.HashSet;
import java.util.Locale;
import java.util.Set;

/** Only the copy loaded by this mod exports JNI methods to its class loader. */
final class LiveSettings {
    private static final Set<String> overrides = new HashSet<>();

    // Capture launch overrides before Bootstrap converts the config into JVM properties.
    static void captureOverrides() {
        for (String key : System.getProperties().stringPropertyNames()) {
            if (key.startsWith("metalgldrv."))
                overrides.add(driverName(key.substring(11)));
        }
        for (String key : System.getenv().keySet()) {
            if (key.startsWith("METALGLDRV_")) overrides.add(key.substring(11));
        }
    }

    // Match the native loader's conversion of Java property names to environment names.
    static String driverName(String name) {
        return name.toUpperCase(Locale.ROOT).replace('.', '_').replace('-', '_');
    }

    static boolean overridden(String key) {
        return switch (key) {
            case "PRESENTATION" -> overrides.contains("MAILBOX") || overrides.contains("SWAP_INTERVAL");
            case "ACCURACY" -> overrides.contains("STRICT") || overrides.contains("TURBOHAX") || overrides.contains("SPEEDDEMON");
            default -> overrides.contains(key.toUpperCase(Locale.ROOT));
        };
    }

    static void apply(String key, int value, String stored) {
        if (overridden(key)) return;
        String activation = System.getProperty("metalgldrv.activation", "");
        if (key.equals("spoof_shader_os")) {
            if (activation.equals("jni") || activation.equals("agent")) ShaderOs.configure(stored);
        } else if (activation.equals("jni")) {
            try {
                if (update(key, value) != value) Log.warn(key + " saved, restart to apply");
            } catch (UnsatisfiedLinkError e) {
                Log.warn("This driver needs a restart to apply " + key);
            }
        }
    }

    static native int update(String key, int value);
}
