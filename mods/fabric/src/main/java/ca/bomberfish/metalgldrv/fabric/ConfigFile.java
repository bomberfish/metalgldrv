package ca.bomberfish.metalgldrv.fabric;

import java.io.IOException;
import java.io.StringReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Properties;

/** Parse settings once in file order and keep the original text of untouched properties and comments. */
final class ConfigFile {
    private final Path file;
    private boolean readable = true;
    private record Entry(String text, String key, String value) {}
    private final List<Entry> lines = new ArrayList<>();

    ConfigFile(Path file) {
        this.file = file;
        try {
            if (!Files.exists(file)) return;
            var physical = Files.readAllLines(file, StandardCharsets.UTF_8);
            Properties parsed = new Properties();
            for (int i = 0; i < physical.size(); ++i) {
                String line = physical.get(i);
                String start = line.stripLeading();
                if (start.isEmpty() || start.startsWith("#") || start.startsWith("!")) {
                    lines.add(new Entry(line, null, null));
                    continue;
                }
                int first = i;
                while (i + 1 < physical.size() && continues(physical.get(i))) ++i;
                if (first != i) line = String.join("\n", physical.subList(first, i + 1));
                parsed.clear();
                parsed.load(new StringReader(line));
                String key = parsed.stringPropertyNames().stream().findFirst().orElse(null);
                lines.add(key == null ? new Entry(line, null, null)
                        : new Entry(line, canonical(key), parsed.getProperty(key)));
            }
        } catch (IOException | IllegalArgumentException e) {
            readable = false;
            Log.warn("couldn't read " + file + " (" + e + ")");
        }
    }

    private static boolean continues(String line) {
        int i = line.length();
        while (i > 0 && line.charAt(i - 1) == '\\') --i;
        return (line.length() - i) % 2 != 0;
    }

    private static String canonical(String key) {
        if (key.regionMatches(true, 0, "metalgldrv.", 0, 11) || key.regionMatches(true, 0, "METALGLDRV_", 0, 11))
            return "METALGLDRV_" + LiveSettings.driverName(key.substring(11));
        return key;
    }

    Properties properties() {
        Properties result = new Properties();
        for (var entry : lines) if (entry.key != null) result.setProperty(entry.key, entry.value);
        return result;
    }

    private int find(String key) {
        String name = canonical(key);
        for (int i = lines.size() - 1; i >= 0; i--) {
            if (name.equals(lines.get(i).key)) return i;
        }
        return -1;
    }

    String get(String key) {
        int i = find(key);
        return i < 0 ? null : lines.get(i).value.trim();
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
        if (value != null) lines.add(i < 0 ? lines.size() : i, new Entry(key + "=" + value, canonical(key), value));
    }

    boolean save() {
        if (!readable) return false;
        try {
            Files.createDirectories(file.getParent());
            Path tmp = Files.createTempFile(file.getParent(), "metalgldrv", ".tmp");
            try {
                Files.write(tmp, lines.stream().map(Entry::text).toList(), StandardCharsets.UTF_8);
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
