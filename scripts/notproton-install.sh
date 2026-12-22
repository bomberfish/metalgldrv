#!/bin/bash
# Install metalgldrv for NotProton (docs/crossover.md): the latest GitHub release by default, or a
# driver built from this checkout (--build).
#
# Two ways, picked automatically:
#   plug-in  NotProton 1.3 and later: installs the driver and the plug-in mods/notproton/50-metalgldrv.conf,
#            which adds a "metalgldrv" section to each game's Properties > Compatibility page. Its switch
#            loads the driver into that game only. The runner isn't modified, so NotProton runner updates
#            don't undo it. Works with Rosetta, FEX and native games.
#   patch    Older NotProtons: the runner's winemac.so is patched (scripts/crossover-install.sh
#            --wine-root), so every NotProton game uses metalgldrv. A runner update undoes it; run
#            this again then.
# A game that is running keeps the driver it started with until it restarts.
#
# Usage: scripts/notproton-install.sh [options]
#   --plugin       install as a NotProton plug-in (default when NotProton supports them)
#   --patch        patch the runner instead
#   --runner DIR   the runner's CrossOver directory, for --patch (default: the newest one under
#                  "~/Library/Application Support/notproton/runners")
#   --release TAG  install that release instead of the latest (e.g. v0.1.1)
#   --build        build the driver from this checkout (build-universal/) instead of downloading it
#   --dylib PATH   install this driver file instead
#   --uninstall    plug-in: remove it; patch: restore winemac.so (the dylib is kept)
#   --dry-run      print what would be done, change nothing
#   -h, --help
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUPPORT="$HOME/Library/Application Support"
CONF="$HERE/../mods/notproton/50-metalgldrv.conf"
PLUGIN="$SUPPORT/notproton/plugins/50-metalgldrv.conf"
MODE="" RUNNER="" UNINSTALL=0 DRY=0
PASS=()
# The conf's first line starts with this; a file at $PLUGIN without it isn't ours to replace or remove.
MARK="# metalgldrv plug-in for NotProton"
# Versions of this script before NotProton 1.3 wrote switches here, in a format 1.3 doesn't read.
OLD_FEATURES="$HOME/.config/notproton/features.d"
OLD_MARK="# Written by metalgldrv's scripts/notproton-install.sh"

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "error: $*" >&2; exit 1; }
say() { echo "==> $*"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --plugin) MODE=plugin; shift ;;
        --patch) MODE=patch; shift ;;
        --runner) RUNNER="$2"; shift 2 ;;
        --uninstall) UNINSTALL=1; PASS+=("$1"); shift ;;
        --dry-run) DRY=1; PASS+=("$1"); shift ;;
        --build) PASS+=("$1"); shift ;;
        --release|--dylib) PASS+=("$1" "$2"); shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option $1 (see --help)" ;;
    esac
done

# NotProton installs its compatibility tools into Steam; their run script reads the plugins folder when
# the installed version has the plug-in system.
supports_plugins() {
    local run
    for run in "$SUPPORT/Steam/compatibilitytools.d"/*/run; do
        [[ -f "$run" ]] && grep -q 'np_support/plugins"' "$run" && return 0
    done
    return 1
}

ours() { [[ -f "$PLUGIN" ]] && head -n 1 "$PLUGIN" | grep -qF "$MARK"; }

old_switches() {
    local f
    for f in "$OLD_FEATURES"/*.conf; do
        if [[ -f "$f" ]] && grep -qxF "$OLD_MARK" "$f"; then printf '%s\n' "$f"; fi
    done
}

if [[ -z "$MODE" && $UNINSTALL == 1 ]]; then
    # Undo whichever this script did.
    if ours || [[ -n "$(old_switches)" ]]; then MODE=plugin; else MODE=patch; fi
elif [[ -z "$MODE" ]]; then
    if supports_plugins; then
        MODE=plugin
    else
        MODE=patch
        say "no NotProton with plug-ins (1.3 or later) found; patching the runner (--plugin to install the plug-in anyway)"
    fi
fi

# --- plug-in -----------------------------------------------------------------------------------

remove() {
    if [[ $DRY == 1 ]]; then say "would remove $1"; else rm -f "$1"; say "removed $1"; fi
}

remove_old_switches() {
    local f
    while IFS= read -r f; do
        if [[ -n "$f" ]]; then remove "$f"; fi
    done <<< "$(old_switches)"
}

plugin_uninstall() {
    if ours; then remove "$PLUGIN"; else say "the plug-in isn't installed in $(dirname "$PLUGIN")"; fi
    remove_old_switches
    say "the driver in $SUPPORT/metalgldrv is left in place (delete it if nothing else uses it)"
}

plugin_install() {
    [[ -f "$CONF" ]] || die "$CONF not found; run this script from a metalgldrv checkout"
    if [[ -e "$PLUGIN" ]] && ! ours; then
        die "$PLUGIN isn't metalgldrv's; move it away first"
    fi
    # The driver only; NotProton loads it into each game that has the switch on.
    "$HERE/crossover-install.sh" --driver-only ${PASS[@]+"${PASS[@]}"}

    if [[ $DRY == 1 ]]; then
        say "would write $PLUGIN"
    else
        mkdir -p "$(dirname "$PLUGIN")"
        cp "$CONF" "$PLUGIN.tmp"
        mv -f "$PLUGIN.tmp" "$PLUGIN"
        say "wrote $PLUGIN"
    fi
    remove_old_switches
    [[ $DRY == 0 ]] || return 0

    local dylib="$SUPPORT/metalgldrv/libmetalgldrv.dylib" v
    v="$(strings "$dylib" | grep -m1 'Core Profile metalgldrv' || true)"
    say "installed: ${v:-unknown version}"
    [[ " $(lipo -archs "$dylib") " == *" arm64 "* ]] ||
        say "note: this driver has no arm64 code, so NotProton's FEX tools can't load it"
    supports_plugins || say "note: this NotProton has no plug-ins; the section appears after updating to 1.3 or later"
    echo
    echo "Turn it on per game: Steam > the game's Properties > Compatibility > metalgldrv."
    echo "Undo with: $0 --plugin --uninstall"
}

# --- patch -------------------------------------------------------------------------------------

# The runner's CrossOver directory that holds the x86_64 Wine (the Rosetta build's).
find_runner() {
    local d best=""
    for d in "$SUPPORT/notproton/runners"/*/CrossOver "$SUPPORT/notproton/runners/current"; do
        [[ -f "$d/lib/wine/x86_64-unix/winemac.so" ]] || continue
        if [[ -z "$best" || "$d" -nt "$best" ]]; then best="$d"; fi
    done
    printf '%s' "$best"
}

patch_install() {
    [[ -n "$RUNNER" ]] || RUNNER="$(find_runner)"
    [[ -n "$RUNNER" && -d "$RUNNER" ]] || die "no NotProton runner found (install NotProton and start it once, or pass --runner)"
    RUNNER="$(cd "$RUNNER" && pwd -P)"
    say "runner: $RUNNER"
    if pgrep -f "$RUNNER/" >/dev/null 2>&1; then
        say "note: Wine from this runner is running; running games keep the old driver until they restart"
    fi

    "$HERE/crossover-install.sh" --wine-root "$RUNNER" ${PASS[@]+"${PASS[@]}"}

    if [[ $UNINSTALL == 0 && $DRY == 0 ]]; then
        local v
        v="$(strings "$SUPPORT/metalgldrv/libmetalgldrv.dylib" | grep -m1 'Core Profile metalgldrv' || true)"
        say "installed: ${v:-unknown version}"
    fi
}

case "$MODE/$UNINSTALL" in
    plugin/1) plugin_uninstall ;;
    plugin/0) plugin_install ;;
    patch/*) patch_install ;;
esac
