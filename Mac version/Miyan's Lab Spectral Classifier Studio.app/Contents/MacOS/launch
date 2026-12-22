#!/bin/bash
# Entry point of "Miyan's Lab Spectral Classifier Studio.app" (copied into the bundle as Contents/MacOS/launch).
# Finds a Python 3.10+ (or downloads a private copy on a Mac that has none), then starts launcher.py in the
# background; the launcher shows the loading screen in the browser, installs the analysis packages on the first
# start and opens the app. Opening the app again while it runs just brings it back up in the browser.
#
# Inside the project (in its "Mac version" folder, or in the project folder itself) the app runs the live project code.
# Anywhere else (moved, downloaded, sent on its own) it runs the copy of the code embedded in the app, and keeps its
# Python environment in the app data folder.
NAME="Miyan's Lab Spectral Classifier Studio"

# Apple silicon: macOS may start a script-based app under Rosetta, and Python would then run as Intel code that cannot
# load the installed (arm64) packages. Re-run this script natively first.
if [ "$(/usr/sbin/sysctl -n sysctl.proc_translated 2>/dev/null)" = "1" ]; then
  exec /usr/bin/arch -arm64 /bin/bash "$0" "$@"
fi

BUNDLE="$(cd "$(dirname "$0")/../.." && pwd)"
PARENT="$(dirname "$BUNDLE")"
DATA="${MSCS_DATA_DIR:-$HOME/Library/Application Support/$NAME}"

# Private Python used when the Mac has no Python 3.10+ (python-build-standalone, pinned, checked by SHA-256).
PBS="https://github.com/astral-sh/python-build-standalone/releases/download/20261124"
PY_ARM64="cpython-3.13.18+20261124-aarch64-apple-darwin-install_only.tar.gz"
PY_ARM64_SHA="ae7030747b3daddea6925f4e270918c5d977f0347fe5d03adae94ce3a630ed74"
PY_X86="cpython-3.13.18+20261124-x86_64-apple-darwin-install_only.tar.gz"
PY_X86_SHA="0c3b06cbceff2c45077eb81718e604893401365a394f16a7ac380e92ce150e41"

alert() {  # alert "message"
  /usr/bin/osascript - "$NAME" "$1" <<'EOF' >/dev/null 2>&1
on run argv
  display dialog (item 2 of argv) with title (item 1 of argv) buttons {"OK"} default button 1 with icon caution
end run
EOF
}
notice() {  # a dialog that does not block: closes by itself after a while
  [ "${MSCS_NO_BROWSER:-}" = "1" ] && return 0  # silent in tests
  /usr/bin/osascript - "$NAME" "$1" "$2" <<'EOF' >/dev/null 2>&1 &
on run argv
  display dialog (item 2 of argv) with title (item 1 of argv) buttons {"OK"} default button 1 giving up after (item 3 of argv as integer)
end run
EOF
}

CODE="$BUNDLE/Contents/Resources/app"              # bundled mode, unless the app sits in the project
VENV_PY="$DATA/venv/bin/python"
for P in "$PARENT" "$(dirname "$PARENT")"; do
  if [ -f "$P/launcher/launcher.py" ] && [ -d "$P/backend/app" ]; then
    CODE="$P"                                        # project mode
    VENV_PY="$P/backend/.venv/bin/python"
    break
  fi
done
if [ ! -f "$CODE/launcher/launcher.py" ]; then
  alert "This copy of the app is incomplete. Rebuild it with launcher/build_app.sh in the project folder."
  exit 1
fi

# Apps opened from Finder get a minimal PATH: add the usual places Python and Node.js are installed.
export PATH="/Library/Frameworks/Python.framework/Versions/Current/bin:/opt/homebrew/bin:/usr/local/bin:$HOME/.pyenv/shims:$HOME/.local/bin:$PATH"

ok_py() { "$1" -c 'import sys, venv; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; }
CANDIDATES=("$VENV_PY" "$DATA/python/bin/python3")
[ "${MSCS_IGNORE_SYSTEM_PYTHON:-}" = "1" ] || CANDIDATES+=(python3.13 python3.12 python3.14 python3.11 python3.10 python3)
PY=""
for c in "${CANDIDATES[@]}"; do
  p="$(command -v "$c" 2>/dev/null)" || continue
  # /usr/bin/python3 is only a stub until Apple's command line tools are installed: don't trigger their installer.
  if [ "$p" = "/usr/bin/python3" ] && ! /usr/bin/xcode-select -p >/dev/null 2>&1; then continue; fi
  if ok_py "$p"; then PY="$p"; break; fi
done

install_python() {
  local file sha tmp
  case "$(/usr/bin/uname -m)" in
    arm64) file="$PY_ARM64"; sha="$PY_ARM64_SHA" ;;
    x86_64) file="$PY_X86"; sha="$PY_X86_SHA" ;;
    *) return 1 ;;
  esac
  notice "Setting up $NAME for its first start: downloading Python (about 25 MB). The loading screen opens in your browser when this is done." 90
  mkdir -p "$DATA" || return 1
  tmp="$DATA/python-download.tar.gz"
  /usr/bin/curl -fsSL --retry 3 --connect-timeout 20 -o "$tmp" "$PBS/${file//+/%2B}" || { rm -f "$tmp"; return 1; }
  if [ "$(/usr/bin/shasum -a 256 "$tmp" | cut -d' ' -f1)" != "$sha" ]; then rm -f "$tmp"; return 1; fi
  rm -rf "$DATA/python" && /usr/bin/tar -xzf "$tmp" -C "$DATA" && rm -f "$tmp" || return 1
  ok_py "$DATA/python/bin/python3"
}

if [ -z "$PY" ]; then
  if install_python; then
    PY="$DATA/python/bin/python3"
  else
    alert "$NAME could not download Python, which it needs on its first start. Check that this Mac is online, then open the app again."
    exit 1
  fi
fi

mkdir -p "$DATA/runtime"
cd "$CODE" || exit 1
nohup "$PY" "$CODE/launcher/launcher.py" >>"$DATA/runtime/launcher.out" 2>&1 &
disown
exit 0
