#!/bin/bash
# Runs tests/wine/wgltest.exe in CrossOver's Wine with the driver loaded the way NotProton's plug-in
# (mods/notproton) loads it, and checks for a 4.6 core context that renders and 4.3 compatibility contexts that
# share objects. METALGLDRV_HOOK_NSOPENGL=1, and:
#   x86_64  NotProton's "Rosetta" tools: DYLD_INSERT_LIBRARIES
#   arm64   NotProton's "FEX" tools, whose Wine drops DYLD_* variables: NotProton's patched ntdll loads
#           npload.so from the prefix, which dlopens the paths in NOTPROTON_PLUGIN_LIBS
# The runner is cloned (APFS, no copy) with its original winemac.so, so a runner that
# scripts/crossover-install.sh patched is tested unpatched and left as it is. Opens a small window briefly.
#
# Usage: tests/wine/run.sh [--arch x86_64|arm64] RUNNER [DYLIB]
#   --arch  which of the runner's Wines to use (default: x86_64)
#   RUNNER  a CrossOver directory holding lib/wine/x86_64-unix (NotProton's runner, or
#           CrossOver.app/Contents/SharedSupport/CrossOver); its Wine loader must allow DYLD_*
#           variables (NotProton's runners do; CrossOver.app's doesn't). arm64 needs a runner that
#           NotProton has set up, for the patched ntdll
#   DYLIB   the driver (default: build-universal/libmetalgldrv.dylib)
# NPLOAD overrides where npload.so is (default: the installed NotProton's). KEEP_LOG=FILE keeps Wine's stderr.
# Builds the test with Homebrew's LLVM (clang, llvm-dlltool, lld-link); no Windows SDK needed.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCH=x86_64
if [[ "${1:-}" == --arch ]]; then ARCH="${2:-}"; shift 2; fi
RUNNER="$(cd "${1:?usage: tests/wine/run.sh [--arch x86_64|arm64] RUNNER [DYLIB]}" && pwd -P)"
DYLIB="${2:-$HERE/../../build-universal/libmetalgldrv.dylib}"
# Absolute: Wine starts its processes from another directory, where a relative DYLD path finds nothing.
DYLIB="$(cd "$(dirname "$DYLIB")" && pwd -P)/$(basename "$DYLIB")"
LLVM="${LLVM_BIN:-/opt/homebrew/opt/llvm/bin}" LLD="${LLD_BIN:-/opt/homebrew/opt/lld/bin}"
W="$(mktemp -d)"
LOG="${KEEP_LOG:-$W/wine.log}"
# The runner's Wine loader and wineserver. Runners with both Wines suffix the wineserver.
case "$ARCH" in
    x86_64) unix=x86_64-unix loader=wine server=wineserver-x86 ;;
    arm64) unix=aarch64-unix loader=wine.app/Contents/MacOS/wine server=wineserver-arm64 ;;
    *) echo "error: --arch is x86_64 or arm64" >&2; exit 2 ;;
esac
[[ -x "$RUNNER/lib/wine/$unix/$loader" ]] || { echo "error: $RUNNER has no $ARCH Wine" >&2; exit 2; }
[[ -x "$RUNNER/bin/$server" ]] || server=wineserver
cleanup() {
    [[ -x "$W/runner/bin/$server" ]] && WINEPREFIX="$W/pfx" "$W/runner/bin/$server" -k 2>/dev/null
    rm -rf "$W"
}
trap cleanup EXIT

# Import libraries for the few functions the test calls, and the test itself.
imports=(
    "kernel32:GetModuleHandleA GetStdHandle WriteFile Sleep ExitProcess"
    "user32:RegisterClassA CreateWindowExA GetDC DefWindowProcA PeekMessageA DispatchMessageA wsprintfA"
    "gdi32:ChoosePixelFormat SetPixelFormat SwapBuffers"
    "opengl32:wglCreateContext wglMakeCurrent wglGetProcAddress glGenTextures glBindTexture glIsTexture glGetString glClearColor glClear glViewport glReadPixels glGetError"
)
libs=()
for spec in "${imports[@]}"; do
    name=${spec%%:*}
    { echo "LIBRARY $name.dll"; echo EXPORTS; for f in ${spec#*:}; do echo "  $f"; done; } > "$W/$name.def"
    "$LLVM/llvm-dlltool" -m i386:x86-64 -d "$W/$name.def" -l "$W/$name.lib"
    libs+=("$W/$name.lib")
done
"$LLVM/clang" --target=x86_64-pc-windows-msvc -O1 -ffreestanding -fno-stack-protector -c "$HERE/wgltest.c" -o "$W/wgltest.obj"
"$LLD/lld-link" /entry:start /subsystem:console /nodefaultlib /out:"$W/wgltest.exe" "$W/wgltest.obj" "${libs[@]}"

cp -cR "$RUNNER" "$W/runner"
winemac="$W/runner/lib/wine/$unix/winemac.so"
[[ -f "$winemac.metalgldrv-backup" ]] && mv -f "$winemac.metalgldrv-backup" "$winemac"
export WINEPREFIX="$W/pfx" WINEDEBUG="${WINEDEBUG:--all}" WINEDLLOVERRIDES="mscoree,mshtml=" CX_ROOT="$W/runner" METALGLDRV_CONF=none
export WINESERVER="$W/runner/bin/$server" PATH="$W/runner/bin:$PATH"
export WINELOADER="$W/runner/lib/wine/$unix/$loader"
export WINEDLLPATH="$W/runner/lib/wine/x86_64-windows:$W/runner/lib/wine/$unix"
echo "==> wineboot (new prefix, $ARCH Wine)"
"$WINELOADER" wineboot -i >/dev/null 2>&1
if [[ $ARCH == arm64 ]]; then
    npload="${NPLOAD:-$HOME/Library/Application Support/notproton/bridge/npload.so}"
    [[ -f "$npload" ]] || { echo "error: no npload.so at $npload (install NotProton, or set NPLOAD)" >&2; exit 2; }
    mkdir -p "$WINEPREFIX/drive_c/Program Files (x86)/Steam"
    cp "$npload" "$WINEPREFIX/drive_c/Program Files (x86)/Steam/npload.so"
    load="NOTPROTON_PLUGIN_LIBS=$DYLIB"
else
    load="DYLD_INSERT_LIBRARIES=$DYLIB"
fi
echo "==> wgltest.exe, ${load%%=*}=$DYLIB"
out="$(export "$load" METALGLDRV_HOOK_NSOPENGL=1; "$WINELOADER" "$W/wgltest.exe" 2>"$LOG")" || true
echo "$out"
if [[ "$out" == *"core GL_VERSION: 4.6.0 Core Profile metalgldrv"* && "$out" == *"pixel: 255 0 0 255, glGetError 0"* &&
      "$out" == *"compatibility contexts: created 1 1, shared 1"* ]]; then
    echo "==> wine injection ($ARCH): pass"
else
    echo "==> wine injection ($ARCH): FAIL"
    grep -E 'metalgldrv|npload|dyld' "$LOG" | tail -20
    exit 1
fi
