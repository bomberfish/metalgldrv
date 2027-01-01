package ca.bomberfish.metalgldrv.fabric;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Line-based editing of config/metalgldrv.properties for the config screen: values are read from and written to
 * their own `key=value` lines, so comments and the rest of the file stay as the user left them.
 */
final class ConfigFile {
    private final Path file;
    private boolean readable = true;
    private final List<String> lines = new ArrayList<>();

    ConfigFile(Path file) {
        this.file = file;
        try {
            if (Files.exists(file)) lines.addAll(Files.readAllLines(file, StandardCharsets.UTF_8));
        } catch (IOException e) {
            readable = false;
            Log.warn("couldn't read " + file + " (" + e + ")");
        }
    }

    // Index of the active (uncommented) line setting `key` (case-insensitive), or -1.
    private static String canonical(String key) {
        if (!key.regionMatches(true, 0, "metalgldrv.", 0, 11)) return key;
        return "METALGLDRV_" + key.substring(11).replace('.', '_').replace('-', '_');
    }

    private int find(String key) {
        for (int i = lines.size() - 1; i >= 0; i--) {
            String l = lines.get(i).trim();
            if (l.isEmpty() || l.startsWith("#") || l.startsWith("!")) continue;
            int eq = l.indexOf('=');
            if (eq > 0 && canonical(l.substring(0, eq).trim()).equalsIgnoreCase(key)) return i;
        }
        return -1;
    }

    /** The value of `key`, or null when it isn't set. */
    String get(String key) {
        int i = find(key);
        if (i < 0) return null;
        String l = lines.get(i);
        return l.substring(l.indexOf('=') + 1).trim();
    }

    boolean isOn(String key) {
        String v = get(key);
        return v != null && !v.isEmpty() && !Bootstrap.isFalse(v);
    }

    /** Sets `key` (replacing its line, else appending one); null removes the line. */
    void set(String key, String value) {
        int i = find(key);
        if (i >= 0) {
            lines.remove(i);
            int previous;
            while ((previous = find(key)) >= 0) {
                lines.remove(previous);
                --i;
            }
        }
        if (value != null) lines.add(i < 0 ? lines.size() : i, key + "=" + value);
    }

    boolean save() {
        if (!readable) return false;
        try {
            Files.createDirectories(file.getParent());
            Path tmp = Files.createTempFile(file.getParent(), "metalgldrv", ".tmp");
            try {
                Files.write(tmp, lines, StandardCharsets.UTF_8);
                Files.move(tmp, file, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } finally {
                Files.deleteIfExists(tmp);
            }
            return true;
        } catch (IOException e) {
            Log.warn("couldn't write " + file + " (" + e + ")");
            return false;
        }
    }

    static String lower(String s) {
        return s == null ? null : s.trim().toLowerCase(Locale.ROOT);
    }
}
