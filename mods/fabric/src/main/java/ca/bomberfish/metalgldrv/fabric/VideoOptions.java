package ca.bomberfish.metalgldrv.fabric;

import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import net.fabricmc.loader.api.FabricLoader;

/** One set of choices and defaults for vanilla Video Settings, Sodium and Mod Menu. */
final class VideoOptions {
    enum Timing { LIVE, SHADERS, TEXTURES, PIPELINES, RESTART }
    static final String PREFIX = "METALGLDRV_";
    static final String[] PROFILES = {"STRICT", "TURBOHAX", "SPEEDDEMON"};
    static final String[] TOGGLE = {"Off", "On"};

    record Option(String key, String title, String description, Timing timing, int initial, String[] labels, String[] values) {
        boolean toggle() { return labels == TOGGLE; }
        String id() { return key.toLowerCase(Locale.ROOT); }
        String property() { return Character.isUpperCase(key.charAt(0)) ? PREFIX + key : key; }
        boolean restart() { return timing == Timing.RESTART; }
        String tooltip() {
            if (LiveSettings.overridden(key)) return description + " A launch override takes priority over this setting.";
            return description + switch (timing) {
                case LIVE -> " Applies while playing.";
                case SHADERS -> " Reload the shader pack to apply.";
                case TEXTURES -> " Applies to newly created textures.";
                case PIPELINES -> " Applies to new render pipelines.";
                case RESTART -> " Restart Minecraft to apply.";
            };
        }

        int read(ConfigFile file) {
            String raw = ConfigFile.lower(file.get(property()));
            if (key.equals("ACCURACY")) {
                if (file.isOn(PREFIX + "STRICT")) {
                    String level = ConfigFile.lower(file.get(PREFIX + "STRICT"));
                    return level.startsWith("super") || level.equals("2") ? 2 : 1;
                }
                if (file.isOn(PREFIX + "SPEEDDEMON")) return 4;
                return file.isOn(PREFIX + "TURBOHAX") ? 3 : 0;
            }
            if (key.equals("PRESENTATION")) {
                String interval = file.get(PREFIX + "SWAP_INTERVAL");
                if (interval != null && !interval.isEmpty()) return interval.equals("0") ? 2 : 3;
                return file.isOn(PREFIX + "MAILBOX") ? 1 : 0;
            }
            if (raw == null || raw.isEmpty()) return initial;
            if (key.equals("LOG_FILE")) return 1;
            if (toggle()) return Bootstrap.isFalse(raw) ? 0 : 1;
            for (int i = 0; i < values.length; ++i) if (raw.equals(values[i])) return i;
            if (key.equals("spoof_shader_os") && !Bootstrap.isTrue(raw)) return 3;
            if (key.equals("RENDER_SCALE")) {
                try { return Math.max(25, Math.min(100, (int)Math.round(Double.parseDouble(raw) * 100))) - 25; }
                catch (NumberFormatException ignored) {}
            }
            return initial;
        }

        void write(ConfigFile file, int i) {
            if (key.equals("ACCURACY")) {
                for (String k : PROFILES) file.set(PREFIX + k, null);
                if (i == 1 || i == 2) file.set(PREFIX + "STRICT", Integer.toString(i));
                if (i == 3) file.set(PREFIX + "TURBOHAX", "1");
                if (i == 4) file.set(PREFIX + "SPEEDDEMON", "1");
            } else if (key.equals("PRESENTATION")) {
                file.set(PREFIX + "SWAP_INTERVAL", i == 2 ? "0" : i == 3 ? "1" : null);
                file.set(PREFIX + "MAILBOX", i == 1 ? "1" : null);
            } else {
                file.set(property(), values[i].equals("-") ? null : values[i]);
            }
        }
    }

    record Group(String title, List<Option> entries) {}

    private static Option toggle(String key, String title, boolean enabled, Timing timing, String tip) {
        String[] values = Character.isUpperCase(key.charAt(0)) ? new String[]{"0", "1"} : new String[]{"false", "true"};
        return new Option(key, title, tip, timing, enabled ? 1 : 0, TOGGLE, values);
    }

    private static Option choices(String key, String title, String labels, String values, int initial, Timing timing, String tip) {
        return new Option(key, title, tip, timing, initial, labels.split("\\|"), values.split("\\|"));
    }

    private static Option resolution() {
        String[] labels = new String[76], values = new String[76];
        for (int i = 0; i < labels.length; ++i) {
            labels[i] = (i + 25) + "%";
            values[i] = Double.toString((i + 25) / 100.0);
        }
        return new Option("RENDER_SCALE", "Render resolution",
                "Scales width and height relative to the game framebuffer. 50% renders one quarter of its pixels.",
                Timing.RESTART, 75, labels, values);
    }

    static final List<Group> GROUPS = List.of(
        new Group("Display", List.of(
            choices("PRESENTATION", "Presentation", "FIFO|Mailbox|Immediate|Force VSync", "0|1|2|3", 0, Timing.LIVE,
                    "FIFO queues frames in order. Mailbox shows the newest frame each refresh. Turn off game VSync for Mailbox. Immediate can tear."),
            choices("MAX_FPS", "Presentation limit", "Unlimited|30|60|75|90|120|144|165|180|200|240|360|480|500",
                    "0|30|60|75|90|120|144|165|180|200|240|360|480|500", 0, Timing.LIVE,
                    "Limits displayed frames per second. Minecraft has a separate rendering limit."),
            resolution(),
            toggle("USE_METALFX", "MetalFX upscaling", false, Timing.LIVE, "Upscale a lower resolution image to the display's pixel size."),
            choices("COLORSPACE", "Color space", "Display|sRGB|Display P3|Untagged", "display|srgb|displayp3|none", 0, Timing.LIVE,
                    "Display follows the current screen. Choose a specific color space if a shader pack targets it."))),
        new Group("Driver", List.of(
            toggle("enabled", "Enable metalgldrv", true, Timing.RESTART, "Use the bundled Metal driver for OpenGL on macOS."),
            toggle("prefer_opengl", "Prefer OpenGL", true, Timing.RESTART, "Use OpenGL for the Default graphics API on Minecraft 26.4 and later."),
            choices("ACCURACY", "Accuracy and speed", "Default|Strict|Super strict|TURBOHAX|SPEEDDEMON", "0|1|2|3|4", 0, Timing.RESTART,
                    "Strict modes favor compatibility. The two speed modes reduce filtering and precision. SPEEDDEMON also skips query waits."),
            toggle("MORALLY_WRONG", "Private Metal APIs", true, Timing.RESTART, "Allow additional Metal features on supported driver builds."),
            toggle("GPU_OPTIMIZED_TEXTURES", "Compress float textures", false, Timing.TEXTURES, "Allow lossless compression for 32-bit float textures. Scattered reads may be slower."),
            toggle("SKIP_UNUSED_FS", "Skip unused pixel shaders", true, Timing.PIPELINES, "Omit fragment shaders with no visible output or side effects."))),
        new Group("Shader packs", List.of(
            choices("spoof_shader_os", "Shader pack OS", "Windows|Linux|Unknown|macOS", "windows|linux|unknown|off", 0, Timing.SHADERS,
                    "The OS reported to Iris shaders. Windows avoids workarounds for Apple's OpenGL driver."),
            toggle("IMPLICIT_PATCHES", "Implicit patches", true, Timing.LIVE, "Allow tessellation on terrain drawn as triangles by Iris and Sodium."),
            toggle("LAZY_COMPILE", "Defer shader compilation", false, Timing.SHADERS, "Compile Metal programs on first use. Faster loading can cause a hitch on the first draw."))),
        new Group("Tessellation", List.of(
            toggle("TESS_METAL", "Metal tessellation", true, Timing.LIVE, "Use the hardware tessellator when possible."),
            toggle("TESS_FAST", "Fast tessellation", true, Timing.LIVE, "Optimize simple tessellation levels. Disable if edges look wrong."),
            toggle("TESS_BATCH", "Batch patches", true, Timing.LIVE, "Group compatible tessellation draws to reduce overhead."),
            toggle("TESS_SEGMENT_DRAWS", "Group nearby draws", true, Timing.LIVE, "Keep ordinary draws in an active tessellation pass."),
            toggle("TESS_PREP_TRACK", "Track prepass reads", true, Timing.LIVE, "Wait only for dependencies used by the tessellation prepass."),
            toggle("TESS_MTL_TRACK", "Track Metal writes", true, Timing.LIVE, "Avoid waiting for unrelated GPU writes before tessellation."),
            choices("TESS_PASS1", "Patch preparation", "Automatic|Compute", "0|compute", 0, Timing.LIVE, "Force a compute prepass for compatibility."))),
        new Group("Compatibility", List.of(
            choices("PROFILE", "OpenGL context", "Automatic|Core|Compatibility", "-|core|compat", 0, Timing.RESTART,
                    "Override the context requested by Minecraft. Leave this on Automatic unless a mod requires a different profile."),
            choices("GLSL_QUIRKS", "Shader compatibility", "Default|Warn on extensions|Invariant positions|Both",
                    "-|force_glsl_extensions_warn|vs_position_always_invariant|force_glsl_extensions_warn,vs_position_always_invariant", 0, Timing.RESTART,
                    "Allow unsupported extension requests with a warning or keep vertex positions consistent across passes."),
            choices("VRAM_MB", "Reported video memory", "Automatic|2 GiB|4 GiB|6 GiB|8 GiB|12 GiB|16 GiB|24 GiB|32 GiB|48 GiB|64 GiB",
                    "-|2048|4096|6144|8192|12288|16384|24576|32768|49152|65536", 0, Timing.RESTART,
                    "Override the memory size reported to OpenGL applications. This does not reserve memory."),
            toggle("SHARE_FRAMEBUFFERS", "Share framebuffers", false, Timing.RESTART,
                    "Allow shared OpenGL contexts to use the same framebuffer objects. Only enable for mods that need this."))),
        new Group("Experimental", List.of(
            toggle("EXPERIMENTAL_BINDLESS", "Bindless textures", false, Timing.RESTART, "Expose texture handles to OpenGL. Some sparse images need expensive copies."),
            toggle("EXPERIMENTAL_DEPTH_BOUNDS", "Depth bounds fallback", false, Timing.RESTART, "Emulate depth bounds when hardware support is missing. Can require depth copies."),
            toggle("EXPERIMENTAL_EXT_DSA", "Legacy direct state access", false, Timing.RESTART, "Advertise GL_EXT_direct_state_access for older applications."))),
        new Group("Diagnostics", List.of(
            choices("LOG", "Log detail", "Errors|Warnings|Info|Debug|Trace", "0|1|2|3|4", 2, Timing.LIVE, "Higher levels write more information and can slow rendering."),
            toggle("LOG_UNSUPPORTED", "Log unsupported calls", false, Timing.LIVE, "Report unsupported OpenGL calls and shader features."),
            toggle("STATS", "Performance statistics", false, Timing.LIVE, "Log rendered and displayed frame rates, GPU time, memory and driver counters every five seconds."),
            choices("HITCH_MS", "Slow frame threshold", "Off|8 ms|16 ms|33 ms|50 ms|100 ms|150 ms|250 ms|500 ms", "0|8|16|33|50|100|150|250|500",
                    0, Timing.LIVE, "Record the calls and shader compiles that took time during a slow frame."),
            choices("LOG_FILE", "Driver log file", "Off|Documents", "-|documents", 0, Timing.RESTART,
                    "Write an additional log to metalgldrv.log in your Documents folder."),
            toggle("TRACE_CALLS", "Count OpenGL calls", false, Timing.RESTART, "Log the most frequent calls every five seconds. This can reduce performance."),
            toggle("SHADER_STATS", "Shader statistics", false, Timing.RESTART, "Log Metal compiler statistics for new pipelines."),
            toggle("PROFILE_PASSES", "Profile GPU passes", false, Timing.RESTART, "Enable performance statistics too. Separating passes for timing slows rendering.")))
    );

    private final Path path;
    private final Map<Option, Integer> changes = new LinkedHashMap<>();

    VideoOptions() { this(FabricLoader.getInstance().getConfigDir().resolve(Bootstrap.CONFIG_FILE)); }
    VideoOptions(Path path) { this.path = path; }
    ConfigFile read() { return new ConfigFile(path); }
    void change(Option option, int index) { changes.put(option, index); }

    void save() {
        if (changes.isEmpty()) return;
        ConfigFile cfg = read();
        changes.forEach((option, index) -> option.write(cfg, index));
        if (!cfg.save()) return;
        changes.forEach((option, index) -> {
            if (!option.restart()) {
                String value = option.values[index];
                int live = switch (option.key) {
                    case "spoof_shader_os", "TESS_PASS1", "COLORSPACE" -> index;
                    default -> Integer.parseInt(value);
                };
                LiveSettings.apply(option.key, live, value);
            }
        });
        changes.clear();
    }
}
