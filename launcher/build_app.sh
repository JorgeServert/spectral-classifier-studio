#!/bin/bash
# Builds the "Mac version" folder in the project: "Miyan's Lab Spectral Classifier Studio.app" and a how-to note.
# The app carries a copy of the program, so the folder also works on its own (moved, or sent to someone): rebuild it
# after changing the code if you want to share it. Inside the project it always runs the live project code.
#   bash launcher/build_app.sh          build the Mac version folder
#   bash launcher/build_app.sh --zip    also make "Miyan's Lab Spectral Classifier Studio (Mac).zip" to send
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
NAME="Miyan's Lab Spectral Classifier Studio"
OUTDIR="$ROOT/Mac version"
APP="$OUTDIR/$NAME.app"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# The interface: rebuild it if its sources changed since the last build (needs Node.js on this computer).
DIST="$ROOT/frontend/dist/index.html"
if [ ! -f "$DIST" ] || [ -n "$(find "$ROOT/frontend/src" "$ROOT/frontend/index.html" -newer "$DIST" 2>/dev/null | head -1)" ]; then
  echo "Building the interface…"
  (cd "$ROOT/frontend" && npm run build >/dev/null) || { echo "Could not build the interface (is Node.js installed?)"; exit 1; }
fi

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

# Icon: every size macOS asks for, from the 1024 px master (launcher/icon-1024.png, drawn from launcher/icon.svg).
ICONSET="$TMP/AppIcon.iconset"
mkdir "$ICONSET"
for s in 16 32 128 256 512; do
  sips -z "$s" "$s" "$HERE/icon-1024.png" --out "$ICONSET/icon_${s}x${s}.png" >/dev/null
  d=$((s * 2))
  sips -z "$d" "$d" "$HERE/icon-1024.png" --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/AppIcon.icns"

cat >"$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Spectral Classifier Studio</string>
  <key>CFBundleDisplayName</key><string>$NAME</string>
  <key>CFBundleIdentifier</key><string>lab.miyan.spectral-classifier-studio</string>
  <key>CFBundleVersion</key><string>1.0</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>launch</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>LSUIElement</key><true/>
  <key>LSRequiresNativeExecution</key><true/>
  <key>LSArchitecturePriority</key><array><string>arm64</string><string>x86_64</string></array>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
EOF

cp "$HERE/app_launch.sh" "$APP/Contents/MacOS/launch"
chmod +x "$APP/Contents/MacOS/launch"

# A copy of the program, used when the app runs outside the project folder.
RES="$APP/Contents/Resources/app"
mkdir -p "$RES/backend" "$RES/frontend" "$RES/launcher"
rsync -a --exclude __pycache__ "$ROOT/backend/app" "$RES/backend/"
cp "$ROOT/backend/requirements.txt" "$RES/backend/"
rsync -a "$ROOT/frontend/dist" "$RES/frontend/"
cp "$HERE/launcher.py" "$HERE/loading.html" "$HERE/icon.svg" "$RES/launcher/"

cat >"$OUTDIR/How to start (Mac).txt" <<'EOF'
Miyan's Lab Spectral Classifier Studio - Mac
============================================

Starting it
  Double-click "Miyan's Lab Spectral Classifier Studio" (the app with the spectrum icon).
  You can first move it anywhere you like, for example into Applications.

  If the app came from someone else (downloaded, or sent by email or AirDrop), macOS blocks
  the first opening because the app is not signed with an Apple developer certificate:
    - macOS 15 or newer: open System Settings > Privacy & Security, scroll down and click
      "Open Anyway".
    - older macOS: right-click the app, choose "Open", then "Open" again.
  This is needed only once.

The first start sets everything up by itself (nothing needs to be installed first): if the
Mac has no Python, the app downloads a private copy (about 25 MB). A loading screen in the
browser then shows the analysis packages installing (a few minutes, about 550 MB, once; the
Mac needs to be online), and the app opens in the browser. Later starts take a few seconds.

Stopping it: click "Quit app" in the app, or just close the tab (it stops by itself
30 minutes later).

Needs macOS 11 or newer, on an Apple silicon or Intel Mac.

Where things are kept: Python, the packages and the logs are in
  ~/Library/Application Support/Miyan's Lab Spectral Classifier Studio
(in Finder: Go > Go to Folder..., then paste that). To remove the app, delete it and that folder.
EOF

touch "$APP"
LSREGISTER=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister
[ -x "$LSREGISTER" ] && "$LSREGISTER" -f "$APP" >/dev/null 2>&1 || true
echo "Built: Mac version/$NAME.app ($(du -sh "$APP" | cut -f1))"
if [ "${1:-}" = "--zip" ]; then
  # Inside the zip the folder is named after the app, so the person unzips one clearly named folder.
  mkdir "$TMP/$NAME"
  ditto "$OUTDIR" "$TMP/$NAME"
  ditto -c -k --sequesterRsrc --keepParent "$TMP/$NAME" "$TMP/out.zip"
  mv -f "$TMP/out.zip" "$ROOT/$NAME (Mac).zip"
  echo "Zipped: $NAME (Mac).zip ($(du -h "$ROOT/$NAME (Mac).zip" | cut -f1))"
fi
