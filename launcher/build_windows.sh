#!/bin/bash
# Builds the "Windows version" folder in the project: everything the app needs on Windows (no Python, no packages:
# the app downloads those on its first start). Copy or send the whole folder; on the Windows PC, double-click
# "Miyan's Lab Spectral Classifier Studio.cmd" in it. Rebuild it after changing the code.
#   bash launcher/build_windows.sh          build the Windows version folder
#   bash launcher/build_windows.sh --zip    also make "Miyan's Lab Spectral Classifier Studio (Windows).zip"
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
NAME="Miyan's Lab Spectral Classifier Studio"
OUTDIR="$ROOT/Windows version"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# The interface: rebuild it if its sources changed since the last build (needs Node.js on this computer).
DIST="$ROOT/frontend/dist/index.html"
if [ ! -f "$DIST" ] || [ -n "$(find "$ROOT/frontend/src" "$ROOT/frontend/index.html" -newer "$DIST" 2>/dev/null | head -1)" ]; then
  echo "Building the interface…"
  (cd "$ROOT/frontend" && npm run build >/dev/null) || { echo "Could not build the interface (is Node.js installed?)"; exit 1; }
fi

OUT="$TMP/$NAME"
mkdir -p "$OUT/backend" "$OUT/frontend" "$OUT/launcher/windows"
cp "$HERE/windows/$NAME.cmd" "$OUT/"
rsync -a --exclude __pycache__ --exclude .DS_Store "$ROOT/backend/app" "$OUT/backend/"
cp "$ROOT/backend/requirements.txt" "$OUT/backend/"
rsync -a --exclude .DS_Store "$ROOT/frontend/dist" "$OUT/frontend/"
cp "$HERE/launcher.py" "$HERE/loading.html" "$HERE/icon.svg" "$HERE/icon.ico" "$OUT/launcher/"
cp "$HERE/windows/launch.ps1" "$OUT/launcher/windows/"
rsync -a --exclude .DS_Store "$ROOT/sample_data" "$OUT/"

# Short instructions, with Windows line endings so every editor shows them properly.
sed 's/$/\r/' >"$OUT/How to start (Windows).txt" <<'EOF'
Miyan's Lab Spectral Classifier Studio - Windows
================================================

Starting it
  1. If you received a zip file, extract it first: right-click it and choose "Extract All...".
     (It does not run from inside the zip.) Put the folder wherever you like.
  2. In the folder, double-click "Miyan's Lab Spectral Classifier Studio.cmd".
  3. Windows may say "Windows protected your PC": click "More info", then "Run anyway".
     It may instead ask "Do you want to run this file?": click "Run".
     This happens because the file came from the internet; it is asked only the first time.

The first start sets everything up by itself (nothing needs to be installed first):
  - a small window shows Python being downloaded (about 50 MB, once);
  - then the browser opens a loading screen while the analysis packages install
    (a few minutes, about 500 MB, once; the computer needs to be online);
  - then the app opens in the browser.
Later starts take a few seconds. The first start also adds the app to the Start menu
and puts a shortcut on the Desktop.

Stopping it: click "Quit app" in the app, or just close the tab (it stops by itself
30 minutes later).

Needs Windows 10 (version 1803 or newer) or Windows 11, on an Intel, AMD or ARM PC.

Where things are kept: the program is this folder; Python, the packages and the logs are in
  %LOCALAPPDATA%\Miyan's Lab Spectral Classifier Studio
(paste that into the File Explorer address bar). To remove the app, delete this folder,
that folder, and the Start menu and Desktop shortcuts.

If it does not start: a message box says what went wrong. On a work or university PC, an
administrator may have blocked PowerShell scripts; ask them to allow this app. The logs in
the "runtime" folder inside the folder above show the details.
EOF

# Inside the zip the folder is named after the app, so the person unzips one clearly named folder.
if [ "${1:-}" = "--zip" ]; then
  (cd "$TMP" && zip -r -X -q out.zip "$NAME")
  mv -f "$TMP/out.zip" "$ROOT/$NAME (Windows).zip"
  echo "Zipped: $NAME (Windows).zip ($(du -h "$ROOT/$NAME (Windows).zip" | cut -f1))"
fi

# The folder itself: replace the previous build.
rm -rf "$OUTDIR"
mv "$OUT" "$OUTDIR"
echo "Built: Windows version ($(du -sh "$OUTDIR" | cut -f1))"
