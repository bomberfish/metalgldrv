#!/bin/bash
# Build the NotProton plug-in's installer: a .pkg that puts the driver and mods/notproton/50-metalgldrv.conf
# in the user's home folder (no administrator password). scripts/make-release.sh runs this.
#
# Usage: scripts/make-notproton-pkg.sh --dylib PATH --version VERSION --out FILE.pkg
# METALGLDRV_INSTALLER_IDENTITY: the "Developer ID Installer: ..." certificate to sign it with. Unset, the
# package is unsigned, and Gatekeeper blocks it when it was downloaded with a browser.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DYLIB="" VERSION="" OUT=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dylib) DYLIB="$2"; shift 2 ;;
        --version) VERSION="${2#v}"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        *) echo "error: unknown option $1" >&2; exit 1 ;;
    esac
done
[[ -f "$DYLIB" && -n "$VERSION" && -n "$OUT" ]] || { echo "error: --dylib, --version and --out are needed" >&2; exit 1; }
for a in x86_64 arm64; do
    xcrun lipo "$DYLIB" -verify_arch "$a" || { echo "error: $DYLIB has no $a code" >&2; exit 1; }
done

W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT
S="$W/root/Library/Application Support"
mkdir -p "$S/metalgldrv" "$S/notproton/plugins"
cp "$DYLIB" "$S/metalgldrv/libmetalgldrv.dylib"
cp "$REPO/mods/notproton/50-metalgldrv.conf" "$S/notproton/plugins/"
xattr -cr "$W/root"
pkgbuild --quiet --root "$W/root" --install-location / --identifier ca.bomberfish.metalgldrv.notproton \
    --version "$VERSION" "$W/plugin.pkg"
cat > "$W/distribution.xml" <<X
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
    <title>metalgldrv for NotProton</title>
    <options customize="never" require-scripts="false" hostArchitectures="arm64"/>
    <domains enable_anywhere="false" enable_currentUserHome="true" enable_localSystem="false"/>
    <allowed-os-versions><os-version min="26.0"/></allowed-os-versions>
    <choices-outline><line choice="plugin"/></choices-outline>
    <choice id="plugin" title="metalgldrv"><pkg-ref id="ca.bomberfish.metalgldrv.notproton"/></choice>
    <pkg-ref id="ca.bomberfish.metalgldrv.notproton" version="$VERSION">plugin.pkg</pkg-ref>
</installer-gui-script>
X
sign=()
[[ -z "${METALGLDRV_INSTALLER_IDENTITY:-}" ]] || sign=(--sign "$METALGLDRV_INSTALLER_IDENTITY" --timestamp)
productbuild --quiet --distribution "$W/distribution.xml" --package-path "$W" ${sign[@]+"${sign[@]}"} "$OUT"
