# metalgldrv for NotProton

A [NotProton](https://github.com/NotProtonNot/NotProton) plug-in that runs a game's OpenGL on
metalgldrv. It adds a **metalgldrv** section to each game's Properties > Compatibility page in Steam;
nothing changes for a game until you turn it on there.

Needs NotProton 1.3 or later, macOS 26 and Apple silicon. It works with Rosetta tools, FEX tools
(the driver then runs natively as arm64) and *Native (with plugins)*, except for native games whose
hardened runtime doesn't allow `DYLD_*` variables. It only affects games that use OpenGL.

## Install

Releases after 0.1.1 have an installer, `metalgldrv-notproton.pkg`: open it, no password needed. Or, from a
checkout of this repository,

    scripts/notproton-install.sh

downloads the latest driver release and installs the plug-in; run it again to update either.
`--build` or `--dylib PATH` installs your own driver, `--uninstall` removes the plug-in.

By hand, from the [latest release](https://github.com/bomberfish/metalgldrv/releases/latest):

| File | Goes in |
|---|---|
| `libmetalgldrv.dylib` | `~/Library/Application Support/metalgldrv/` |
| [`50-metalgldrv.conf`](50-metalgldrv.conf) | `~/Library/Application Support/notproton/plugins/` |

A row that says "(Not Installed)" means the driver isn't at that path.

## Options

| Row | Sets |
|---|---|
| OpenGL 4.6 (metalgldrv) | loads the driver, `METALGLDRV_HOOK_NSOPENGL=1` |
| MetalFX upscaling | `METALGLDRV_USE_METALFX=1` |
| Render scale (native games only) | `METALGLDRV_RENDER_SCALE` |
| Turn off vertical sync | `METALGLDRV_SWAP_INTERVAL=0` |
| Frame rate cap | `METALGLDRV_MAX_FPS` |
| Turbo | `METALGLDRV_TURBOHAX=1` |
| Speed demon | `METALGLDRV_SPEEDDEMON=1` |
| Strict accuracy | `METALGLDRV_STRICT` |
| Diagnostic log | `METALGLDRV_LOG_UNSUPPORTED=1`, `METALGLDRV_STATS=1` |

For any other `METALGLDRV_<NAME>` variable (docs/ARCHITECTURE.md), a Windows game takes the launch option
`NOTPROTON_ENV_METALGLDRV_<NAME>=value %command%`.

## Checking that it works

The game's `steamapps/compatdata/<appid>/notproton-run.log` says
`NOTPROTON_METALGLDRV will be loaded from ...`, and the driver logs to
`~/Library/Application Support/notproton/launchers/<appid>/notproton-wine.log`
(`[metalgldrv I] CGL: created GL 4.6 ...`). Native games log to
`~/Library/Application Support/notproton/notproton-native.log`.

`tests/notproton/run.sh NOTPROTON_SRC` checks the plug-in against a NotProton checkout, and
`tests/wine/run.sh [--arch arm64] RUNNER` renders with the driver in NotProton's Wine.
