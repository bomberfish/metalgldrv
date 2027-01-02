# metalgldrv for Fabric

A Fabric mod that makes Minecraft (Java Edition, LWJGL 3) on macOS run its OpenGL on
metalgldrv. Drop the jar into `mods/`; no JVM arguments, custom GLFW or launcher
settings needed.

The jar bundles the universal (arm64 + x86_64) `libmetalgldrv.dylib`. A Fabric
`preLaunch` entrypoint runs before Minecraft's `main()`, so before LWJGL opens the
window. It extracts the dylib to `~/Library/Caches/metalgldrv/<sha256 prefix>/` and
loads it with `System.load`. The driver's `JNI_OnLoad` then:

* copies `metalgldrv.<NAME>` Java properties into `METALGLDRV_<NAME>` environment
  variables, skipping variables that are already set;
* replaces `NSOpenGLContext` / `NSOpenGLPixelFormat` with metalgldrv versions and
  points GLFW's / SDL's OpenGL.framework lookups at the driver. See
  `docs/minecraft-macos.md`, route B; the JVMTI agent does the same;
* sets `org.lwjgl.opengl.libname` to the dylib's path.

The mod uses Java 17 bytecode. Startup uses Fabric Loader's API. The video controls
use Minecraft's own option widgets or Sodium's public config API when available.
Sodium, Mod Menu and Cloth Config are optional.

## Requirements and supported versions

* An Apple silicon Mac (Metal 4 GPU) on macOS 26 or later. On anything else the
  driver declines (`not activating (the app keeps Apple's OpenGL)`) and the game runs
  as usual.
* Minecraft with LWJGL 3 on Fabric Loader 0.14 or later:

  | Minecraft | LWJGL | Windowing |
  |---|---|---|
  | 1.20.2 | 3.3.2 | GLFW (NSGL) |
  | 1.21.5, 1.21.11 | 3.3.3 | GLFW (NSGL) |
  | 26.2 | 3.4.1 | GLFW 3.4 (NSGL) |
  | 26.3 | 3.4.3 | SDL 3.4 (Cocoa GL). GLFW 3.5.1 is still bundled |
  | 26.4, 26.4.1 | 3.4.3-mojang | SDL 3.4 (Cocoa GL; `SDL_GL_LoadLibrary(null)` redirected by `dlopen` hook). Defaults to Vulkan (MoltenVK) unless overridden (see `prefer_opengl`) |

  These LWJGL versions were checked against their sources, LWJGL 3.3.2 through 3.4.3-mojang.
  The checks:
  * On 1.20.2–26.3, `org.lwjgl.opengl.libname` is honoured on macOS: an absolute path is
    opened with `dlopen`. On 26.4+, `GlBackend.loadLibrary()` calls `SDL_GL_LoadLibrary(null)`,
    which opens `/System/Library/Frameworks/OpenGL.framework/Libraries/libGL.dylib`; the
    driver's `dlopen` hook redirects that to `libmetalgldrv.dylib`, and LWJGL binds its
    OpenGL function provider to `SDL_GL_GetProcAddress`.
  * GL functions are looked up in that library. LWJGL 3.4 tries its
    `eglGetProcAddress` first, which metalgldrv exports and which returns the same
    pointers.
  * GLFW's `nsgl_context.m` (3.3 to 3.5.1) and SDL's `SDL_cocoaopengl.m` (3.4) use only
    the NSOpenGL / CFBundle / `dlopen` paths the driver redirects. SDL also uses
    `CVDisplayLinkSetCurrentCGDisplayFromOpenGLContext` for vsync, which the driver
    redirects as well (`tests/nsgl/sdl_test.mm`).
  * Nothing loads GL or creates a window before Fabric's preLaunch.

  Earlier LWJGL 3 releases probably work but weren't checked. Minecraft 26.x needs
  Java 25; 1.20.2 runs on Java 17.

### Not supported

* **LWJGL 2** (Minecraft 1.12 and older, such as a 1.8.9 Legacy Fabric instance). The
  mod detects it and doesn't activate. `force=true` overrides that, untested.
* **NeoForge / Forge.** They open an early loading window before mods load, so a mod
  is too late. That needs other work.
* **Intel Macs and other GPUs without Metal 4.** The driver checks for a Metal 4
  device and steps aside.
* Shader packs and mods that need GL features metalgldrv lacks: look for
  `unimplemented: glXxx` in the log.

## Install

1. Put `metalgldrv-fabric-<version>.jar` into the instance's `mods/` folder (in Prism:
   *Edit > Mods > Add file*, or *Open folder*).
2. Remove the old setups from the instance or the global settings (Prism:
   *Settings*, or *Edit > Settings* with the override boxes ticked):
   * **Java > JVM arguments**: remove `-agentpath:...libmetalgldrv.dylib` and every
     `-Dorg.lwjgl.opengl.libname=`, `-Dorg.lwjgl.glfw.libname=`,
     `-Dorg.lwjgl.egl.libname=` flag. They are left over from the Mesa/KosmicKrisp
     or EGL setups.
   * **Environment variables**: remove `DYLD_INSERT_LIBRARIES`, `DYLD_LIBRARY_PATH`,
     `MESA_*`, `LIBGL_DRIVERS_PATH`, `EGL_PLATFORM`, `VK_DRIVER_FILES`. Keep
     `METALGLDRV_*` variables if you want them; they take precedence over the config
     file.
   * **Workarounds**: turn *Use system installation of GLFW* off.
3. Launch. The first run writes `config/metalgldrv.properties`.

The mod refuses to activate while any of the old settings are there (see
*Conflicts*), so a half-cleaned instance keeps working the old way.

## Configuration: `config/metalgldrv.properties`

```properties
enabled=true        # false: mod off, Minecraft uses Apple's OpenGL (or Vulkan on 26.4+)
force=false         # true: activate despite conflicts (see below)
prefer_opengl=true  # 26.4+: try OpenGL (metalgldrv) before Vulkan for Default Graphics API
#library=/path/to/libmetalgldrv.dylib   # load this build instead of the bundled one

# Driver settings: any METALGLDRV_<NAME> variable of the driver
#METALGLDRV_LOG=3
#METALGLDRV_LOG_FILE=documents
#METALGLDRV_LOG_UNSUPPORTED=1
```

* **Turning it off:** set `enabled=false`, or add the JVM argument
  `-Dmetalgldrv.enabled=false`, which overrides the file (`=true` overrides it the
  other way). Removing the jar works too.
* **Driver settings:** `METALGLDRV_<NAME>=value` (or `metalgldrv.<name>=value`)
  becomes the environment variable `METALGLDRV_<NAME>` before the driver starts. The
  JVM argument `-Dmetalgldrv.<name>=value` does the same. An environment variable that
  is already set wins over both. In the file, the last spelling of a driver
  option wins. Dots, underscores and hyphens in the option name are equivalent.
* **`library=`** loads a local driver build, e.g. `build/libmetalgldrv.dylib`, which
  is handy while working on the driver.

### ZogBattle updates on macOS

ZogBattle starts a new Java process after an update. Its relaunch code copies JVM
arguments from Java's management API, which omits the launcher option
`-XstartOnFirstThread`. Without it, SDL can fail with “No available video device”.
When metalgldrv is active, the Fabric mod restores the flag on ZogBattle's
`java @argfile` command. Prism settings and the updater's argument file stay
unchanged. If an older version crashed after updating, launch the instance
again from Prism.

### Video settings

Open **Options → Video Settings**. With Sodium's config API, select **metalgldrv**
and choose a page. In vanilla, scroll to the metalgldrv headings. **Mods →
metalgldrv → Configure** opens the same settings with Mod Menu and Cloth Config.
All three interfaces use the instance's `config/metalgldrv.properties`. Launcher
environment variables and JVM overrides take priority. Custom library paths,
capture options and other developer settings stay in the file.

Hover over a control to see when it takes effect.

| When | Settings |
|---|---|
| While playing | Presentation, presentation limit, MetalFX, color space, implicit patches, tessellation, skipping unused fragment shaders, log detail, unsupported calls, performance statistics and slow frame threshold |
| On shader reload | Shader pack OS and deferred compilation |
| On new textures | Float texture compression |
| After restarting Minecraft | Render resolution, driver and backend selection, accuracy, private APIs, compatibility and experimental features, log file and detailed profiling |

### FIFO and Mailbox

Go to **Video Settings → metalgldrv → Display → Presentation** in Sodium.
Choose **Mailbox**, turn off Minecraft VSync and raise Minecraft's FPS limit to
render ahead of the display. Apply the changes while playing. The equivalent
file setting is `METALGLDRV_MAILBOX=1` without a `METALGLDRV_SWAP_INTERVAL`
override. Edits made directly in the file take effect at launch.

**FIFO** is the default. It presents frames in order. **Mailbox** presents the
newest finished frame at each refresh. Extra frames can increase CPU and GPU
load and power use. Neither mode changes the display refresh rate. **Immediate**
disables display sync and can tear. **Force VSync** keeps synchronization on
regardless of Minecraft's VSync setting.

To compare render and display rates, turn on **Diagnostics → Performance
statistics** and look for `window over` in Prism's console. The driver reports
window swaps and Metal-confirmed presentations per second. In Mailbox mode,
multiple swaps may replace a pending frame before the next drawable is available.
The skipped count covers only frames submitted to Metal that it did not display.
A positive swap interval indicates the game or driver requested VSync. The
rates cover all windows in the process. Allow a full five-second interval after
switching modes, then disable the counters when finished.

### Minecraft 26.4+ graphics API: `prefer_opengl`

From Minecraft 26.4 on, Mojang's RenderPearl renderer bundles MoltenVK on macOS and makes
*Video Settings > Graphics API = Default* (`PreferredGraphicsApi.DEFAULT`) try Vulkan before
OpenGL. Without intervention, Minecraft launches on Vulkan/MoltenVK and never initializes
OpenGL or metalgldrv.

While metalgldrv is active and `prefer_opengl=true` (the default), a mixin on
`PreferredGraphicsApi.getBackendsToTry()` moves `GlBackend` ahead of `VulkanBackend` for
`DEFAULT`. Explicit selections — *Prefer Vulkan* in Video Settings or
`--graphicsBackend vulkan` — are left alone, so you can switch back to Vulkan without removing
the mod. Set `prefer_opengl=false` (or `-Dmetalgldrv.prefer_opengl=false`) to leave `DEFAULT`
untouched as well.

### Shader packs: `spoof_shader_os`

Iris defines `MC_OS_MAC` for shader packs on macOS. Many packs use it to work around Apple's
OpenGL 4.1, for example by turning features off. metalgldrv isn't Apple's OpenGL, so while it is
active the mod makes Iris report another OS to shader packs:

* `spoof_shader_os=windows` (default) gives `MC_OS_WINDOWS`, the most widely tested path.
* `spoof_shader_os=linux` gives `MC_OS_LINUX`.
* `spoof_shader_os=unknown` gives `MC_OS_UNKNOWN`.
* `spoof_shader_os=off` keeps `MC_OS_MAC`.
* The `-Dmetalgldrv.spoof_shader_os=...` JVM argument overrides the config file.

Only the shader-pack define changes, both in GLSL and in `shaders.properties` conditions. The change
is a mixin on Iris's `StandardMacros.getOsString()`. Minecraft and other mods still detect macOS,
so macOS-specific input and windowing handling keeps working. When the spoof is applied, the log
says `shader packs see MC_OS_WINDOWS instead of MC_OS_MAC`.

### Color space

The driver tags the game's window with the screen's color space. Like Apple's OpenGL, the pixels
then reach the display without color conversion. Iris's "Display P3" color space option expects
this on wide-gamut Macs. Without the tag, macOS would convert the frame from sRGB and it would look
washed out. To override, set `METALGLDRV_COLORSPACE=srgb`, `displayp3` or `none` in the config file
(as a driver setting) or as an environment variable.

## Log lines to look for

Prism's log window, or `logs/latest.log`. The mod logs as `metalgldrv`; the driver
writes `[metalgldrv I] ...` lines to stderr:

```
[main/INFO] (metalgldrv) metalgldrv mod 0.1.0+abc1234 (driver abc1234): activating (LWJGL 3.3.3 (build 12))
[main/INFO] (metalgldrv) extracted the driver to /Users/you/Library/Caches/metalgldrv/1a2b3c4d5e6f7a8b/libmetalgldrv.dylib
[metalgldrv I] system GL replacement on (JNI_OnLoad): metalgldrv abc1234, /Users/you/Library/Caches/metalgldrv/.../libmetalgldrv.dylib
[metalgldrv I] NSOpenGLContext / NSOpenGLPixelFormat now run on metalgldrv
[metalgldrv I] JNI_OnLoad: org.lwjgl.opengl.libname=/Users/you/Library/Caches/metalgldrv/.../libmetalgldrv.dylib
[main/INFO] (metalgldrv) metalgldrv abc1234 active: ...
[metalgldrv I] rebound N GL/loader imports in /var/folders/.../libglfw.dylib     (libSDL3.dylib on 26.3)
[metalgldrv I] Metal 4 device: Apple M4 Pro (...)
[metalgldrv I] CGL: created GL 4.6 core context 0x... (pixel format GL4_Core, share 0x0)
[metalgldrv I] NSOpenGL: view 0x... (GLFWContentView) surface 1708x960, scale 2.0
```

Later runs say `using cached ...` instead of `extracted ...`. On Java 24+ the JVM also
prints `WARNING: A restricted method in java.lang.System has been called`. It is
harmless; LWJGL triggers the same warning.

When the mod stays out of the way it says why:

* `disabled by ...`: `enabled=false` or `-Dmetalgldrv.enabled=false`.
* `not activating: found ...`: a conflict, see below.
* `metalgldrv ... not activated (skipped: <reason>)`: the driver declined. Reasons:
  `... does not support Metal 4`, `no Metal device`, or `another copy is active`
  (an `-agentpath` copy at another path).
* `metalgldrv is already active (agent, ...)`: `-agentpath` is still in the JVM
  arguments. The agent does the job and the mod does nothing.
* `activation failed; Minecraft keeps Apple's OpenGL` with a stack trace: an
  unexpected error in the mod. The game continues on Apple's OpenGL.

## Conflicts

The mod doesn't activate, and logs a warning naming the conflict, when it finds:

* `-Dorg.lwjgl.opengl.libname`, `-Dorg.lwjgl.glfw.libname`, `-Dorg.lwjgl.egl.libname`
  or `-Dorg.lwjgl.sdl.libname` already set. These come from the old Mesa setup,
  route A (EGL with a custom GLFW), or Prism's *Use system installation of GLFW*.
* **VulkanMod** (`vulkanmod`), which replaces the OpenGL renderer. Use a separate
  instance without it, e.g. not the "Vulkan Optimized" one.
* **LWJGL 2.**

`force=true` activates anyway. It points `org.lwjgl.opengl.libname` at metalgldrv,
replacing an old value, but leaves custom GLFW/EGL/SDL library names alone. If the
driver then declines, the old value is put back.

The mod also warns if LWJGL's GLFW or SDL class is already loaded. The window might
already exist on Apple's OpenGL; this shouldn't happen with Fabric.

## Building

```sh
mods/fabric/build.sh                      # cmake/ninja build-universal, then the jar
mods/fabric/build.sh --dylib path/to/universal/libmetalgldrv.dylib
mods/fabric/build.sh --version 0.2.0      # default: 0.1.0+<git describe>
```

The jar is written to `dist/metalgldrv-fabric-<version>.jar`. The script:

1. configures `build-universal` with `-DMGL_UNIVERSAL=ON -DMGL_BUILD_TESTS=OFF
   -DCMAKE_OSX_DEPLOYMENT_TARGET=26.0`;
2. builds the dylib;
3. runs `gradle dist` in this directory (plain Java, `compileOnly` fabric-loader from
   maven.fabricmc.net, no Loom);
4. checks the jar's copy.

Gradle checks that the dylib has both slices. It then signs the bundled copy ad hoc
(`codesign -f -s -`): the linker only signs arm64, and the x86_64 slice should be
signed too. It also records the copy's SHA-256 and the versions in
`metalgldrv-build.properties`. The driver's own version (`git describe` at configure
time) is compiled into the dylib and reported at run time.

Run `tests/fabric-mod/run.sh --java "$JAVA_HOME"` to test startup, conflicts,
configuration and live JNI changes against the packaged driver. An x86_64
JDK exercises the x86_64 slice under Rosetta.

For optional client integration tests, set `MGL_MINECRAFT_CP` to a colon-separated
classpath containing the Minecraft 26.4.1 client, its libraries and LWJGL natives,
Fabric Loader and Sodium 0.9.4. Use a JDK that can run that client. The script
constructs vanilla options, saves and reloads Sodium bindings, then presents
frames to a hidden SDL window while changing settings under Metal validation.
These tests use a temporary config and do not start a game session.
