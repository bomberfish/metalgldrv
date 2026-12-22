#!/bin/bash
# Checks the NotProton plug-in (mods/notproton) and its installer without touching the real NotProton:
#   1. NotProton's two conf readers (the one behind Steam's panel and the launch script's) accept every row and
#      agree on it;
#   2. every METALGLDRV_* variable the rows set is one the driver reads;
#   3. NotProton's native launch script loads the driver into a program when the switch is on;
#   4. scripts/notproton-install.sh installs, updates and uninstalls it in a scratch home folder.
#
# Usage: tests/notproton/run.sh NOTPROTON_SRC [DYLIB]
#   NOTPROTON_SRC  a checkout of https://github.com/NotProtonNot/NotProton
#   DYLIB          a universal driver (default: build-universal/libmetalgldrv.dylib)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
NP="$(cd "${1:?usage: tests/notproton/run.sh NOTPROTON_SRC [DYLIB]}" && pwd -P)"
DYLIB="${2:-$REPO/build-universal/libmetalgldrv.dylib}"
DYLIB="$(cd "$(dirname "$DYLIB")" && pwd -P)/$(basename "$DYLIB")"
CONF="$REPO/mods/notproton/50-metalgldrv.conf"
W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT
fail=0
ok() { echo "ok    $*"; }
bad() { echo "FAIL  $*"; fail=1; }
check() { local what="$1"; shift; if "$@"; then ok "$what"; else bad "$what"; fi; }

# --- 1. the conf readers
mkdir "$W/conf"
ln -s "$REPO/mods/notproton" "$W/conf/plugins"
clang -O1 -w -o "$W/confdump" "$NP/dylib/tests/confdump.c" "$NP/dylib/feats/conf.c" "$NP/dylib/util/file.c"
"$W/confdump" "$W/conf" | grep -v '^==' > "$W/panel"
eval "$(sed -n '/^np_conf_normalise() (/,/^)$/p' "$NP/dylib/feats/compat_run.sh")"
np_conf_normalise "$W/conf/plugins" plugins plugin | grep -v '^==' > "$W/launch"
rows="$(grep -c '^\[' "$CONF")"
grep '^!' "$W/panel" "$W/launch" || true
check "all $rows rows are accepted" [ "$(cut -f1 "$W/panel" | grep -v '^!' | sort -u | grep -c .)" = "$rows" ]
check "the panel and the launch script read the same rows" cmp -s "$W/panel" "$W/launch"

# --- 2. the variables
for v in $( (sed -n 's/^\[NOTPROTON_ENV_\(.*\)\]$/\1/p; s/^env *= *\([A-Z0-9_]*\)=.*/\1/p' "$CONF") | sort -u); do
    check "the driver reads $v" grep -rqF "\"$v\"" "$REPO/src"
done

# --- 4. the installer (3 uses what it installs)
export HOME="$W/home"
S="$HOME/Library/Application Support"
P="$S/notproton/plugins/50-metalgldrv.conf"
mkdir -p "$HOME/.config/notproton/features.d"
MARK="# Written by metalgldrv's scripts/notproton-install.sh"
printf '%s\nkey = X\n' "$MARK" > "$HOME/.config/notproton/features.d/50-metalgldrv.conf"
echo 'key = Y' > "$HOME/.config/notproton/features.d/60-other.conf"
install="$REPO/scripts/notproton-install.sh"
"$install" --plugin --dylib "$DYLIB" --dry-run >/dev/null
check "--dry-run writes nothing" [ ! -e "$P" ]
"$install" --plugin --dylib "$DYLIB" >/dev/null
check "installs the conf" cmp -s "$CONF" "$P"
check "installs the driver where the conf looks for it" \
    [ -f "$HOME/$(sed -n 's/^requires *= *//p' "$CONF")" ]
check "removes the old features.d switches" [ ! -e "$HOME/.config/notproton/features.d/50-metalgldrv.conf" ]
check "leaves other features.d files" [ -e "$HOME/.config/notproton/features.d/60-other.conf" ]
"$install" --plugin --dylib "$DYLIB" >/dev/null
check "installs over itself" cmp -s "$CONF" "$P"

# --- 3. a native launch
cat > "$W/gl.m" <<'M'
#import <AppKit/AppKit.h>
#include <OpenGL/gl.h>
#include <stdio.h>
int main(void) {
    NSOpenGLPixelFormatAttribute a[] = {NSOpenGLPFAOpenGLProfile, NSOpenGLProfileVersion4_1Core, 0};
    NSOpenGLContext* c = [[NSOpenGLContext alloc] initWithFormat:[[NSOpenGLPixelFormat alloc] initWithAttributes:a] shareContext:nil];
    [c makeCurrentContext];
    printf("GL_VERSION: %s\n", (const char*)glGetString(GL_VERSION));
}
M
clang -arch x86_64 -arch arm64 -w -fobjc-arc -framework AppKit -framework OpenGL -o "$W/gl" "$W/gl.m"
# The shipped script is assembled from two sources; the Makefile makes it.
native="$W/native_run.sh"
if make -s -C "$NP" GENERATED_DIR="$W" "$native" >/dev/null 2>&1 && [[ -s "$native" ]]; then
    out="$(METALGLDRV_CONF=none sh "$native" waitforexitandrun "$W/gl" 2>/dev/null)" || true
    check "a native game without the switch keeps Apple's OpenGL" [ "${out#*metalgldrv}" = "$out" ]
    # What the panel writes in the launch options for a switch that is on.
    out="$(METALGLDRV_CONF=none NOTPROTON_METALGLDRV=1 NOTPROTON_PLUGIN_LIBS="$S/metalgldrv/libmetalgldrv.dylib" \
        METALGLDRV_HOOK_NSOPENGL=1 sh "$native" waitforexitandrun "$W/gl" 2>/dev/null)" || true
    check "a native game with the switch runs on metalgldrv" [ "${out#*4.6*metalgldrv}" != "$out" ]
else
    echo "skip  native launch (NotProton's Makefile didn't make native_run.sh)"
fi

# --- 4 again: uninstalling
"$install" --uninstall >/dev/null
check "--uninstall removes the conf" [ ! -e "$P" ]
mkdir -p "$(dirname "$P")"
echo '# mine' > "$P"
if "$install" --plugin --dylib "$DYLIB" >/dev/null 2>&1; then bad "refuses to replace someone else's file"; else
    check "refuses to replace someone else's file" grep -qx '# mine' "$P"; fi

[[ $fail == 0 ]] && echo "==> notproton plug-in: pass" || echo "==> notproton plug-in: FAIL"
exit $fail
