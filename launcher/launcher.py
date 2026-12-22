#!/usr/bin/env python3
"""Desktop launcher for Miyan's Lab Spectral Classifier Studio.

Started by the macOS app ("Miyan's Lab Spectral Classifier Studio.app") or, on Windows, by
"Miyan's Lab Spectral Classifier Studio.cmd" (through launcher/windows/launch.ps1). It shows a loading screen in the
browser while it checks (and on the first run installs) everything the app needs, starts the analysis engine,
then switches the page to the app. It keeps running until the engine stops (Quit in the app, or 30 minutes after
the app's tab is closed).

Two ways it runs:
- Project mode (this file sits in the project folder): runs the live project code, environment in backend/.venv.
- Bundled mode (this file is the copy inside the .app, e.g. the app was moved, downloaded or sent on its own):
  runs the code embedded in the app; its Python environment lives in the app data folder.
On Windows the Python environment always lives in the app data folder (deep paths inside the program folder could
pass Windows' 260-character path limit). Logs and the single-instance state always live in the app data folder:
~/Library/Application Support/<app name> on macOS, %LOCALAPPDATA%\\<app name> on Windows
(MSCS_DATA_DIR overrides it, for testing).

Standard library only: it has to run before any package is installed.
Environment: MSCS_NO_BROWSER=1 prints the loading-screen URL instead of opening a browser (used for testing).
"""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

APP_NAME = "Miyan's Lab Spectral Classifier Studio"
WINDOWS = sys.platform == "win32"
NO_WINDOW = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)} if WINDOWS else {}  # no console pop-ups
CHILD_ENV = dict(os.environ, PYTHONUTF8="1")             # child Pythons speak UTF-8 whatever the system language
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                      # the project folder, or the code copy inside the app
BUNDLED = ".app/Contents/Resources/" in str(HERE)
DATA = Path(os.environ.get("MSCS_DATA_DIR") or (
    Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / APP_NAME if WINDOWS
    else Path.home() / "Library" / "Application Support" / APP_NAME if sys.platform == "darwin"
    else Path.home() / ".local" / "share" / APP_NAME))
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"
VENV = DATA / "venv" if (BUNDLED or WINDOWS) else BACKEND / ".venv"
VPY = VENV / "Scripts" / "python.exe" if WINDOWS else VENV / "bin" / "python"
REQUIREMENTS = BACKEND / "requirements.txt"
STAMP = VENV / ".requirements.sha256"
ENV_STAMP = VENV / ".environment"                       # processor, Python version and location it was made for
RUNTIME = DATA / "runtime"
STATE = RUNTIME / "app.json"
LOG = RUNTIME / "launcher.log"
ENGINE_LOG = RUNTIME / "engine.log"
MIN_PY = (3, 10)
PORTS = range(8000, 8050)
IMPORT_CHECK = (
    "import importlib.util as u, sys; "
    "mods = ['fastapi', 'uvicorn', 'numpy', 'scipy', 'sklearn', 'pandas', 'openpyxl', 'docx', 'matplotlib', 'orjson']; "
    "sys.exit(any(u.find_spec(m) is None for m in mods) or not (u.find_spec('python_multipart') or u.find_spec('multipart')))"
)

STEPS = [
    ("python", "Checking Python"),
    ("env", "Preparing the Python environment"),
    ("packages", "Checking the analysis packages"),
    ("ui", "Preparing the interface"),
    ("engine", "Starting the analysis engine"),
]


class LaunchError(Exception):
    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.hint = hint


# ----------------------------------------------------------------------------------------------- status & log
class Status:
    """What the loading screen shows; read by the browser every few hundred milliseconds."""

    def __init__(self):
        self.lock = threading.Lock()
        self.data = {
            "app": APP_NAME,
            "steps": [{"key": k, "label": label, "state": "pending", "detail": ""} for k, label in STEPS],
            "detail": "", "first_run": False, "ready_url": None, "error": None, "hint": None, "log": [],
        }
        self.logfile = None

    def open_log(self):
        RUNTIME.mkdir(parents=True, exist_ok=True)
        try:
            if LOG.exists():
                LOG.replace(RUNTIME / "launcher.previous.log")
            self.logfile = open(LOG, "w", encoding="utf-8", buffering=1)
        except OSError:  # Windows: still held open by a process that has not quite ended
            self.logfile = open(RUNTIME / f"launcher-{os.getpid()}.log", "w", encoding="utf-8", buffering=1)

    def log(self, line: str):
        line = line.rstrip()
        if not line:
            return
        if self.logfile:
            self.logfile.write(time.strftime("%H:%M:%S ") + line + "\n")
        line = line.replace(str(DATA), "<app data>").replace(str(ROOT), "<app folder>").replace(str(Path.home()), "~")
        with self.lock:
            self.data["log"] = (self.data["log"] + [line])[-120:]

    def step(self, key: str, state: str, detail: str | None = None, label: str | None = None):
        with self.lock:
            for s in self.data["steps"]:
                if s["key"] == key:
                    s["state"] = state
                    if detail is not None:
                        s["detail"] = detail
                    if label is not None:
                        s["label"] = label
        self.log(f"[{key}] {state}{': ' + detail if detail else ''}")

    def set(self, **kw):
        with self.lock:
            self.data.update(kw)

    def snapshot(self) -> bytes:
        with self.lock:
            return json.dumps(self.data).encode()


STATUS = Status()
CHILD: dict[str, subprocess.Popen | None] = {"proc": None}  # the command or engine running now, if any


# ----------------------------------------------------------------------------------------------- loading screen
class LoadingHandler(http.server.BaseHTTPRequestHandler):
    FILES = {"/": ("loading.html", "text/html; charset=utf-8"), "/icon.svg": ("icon.svg", "image/svg+xml")}

    def do_GET(self):  # noqa: N802 (http.server naming)
        path = self.path.split("?")[0]
        if path == "/status":
            body, ctype = STATUS.snapshot(), "application/json"
        elif path in self.FILES:
            name, ctype = self.FILES[path]
            body = (HERE / name).read_bytes()
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep the log readable
        pass


def start_loading_server() -> tuple[http.server.ThreadingHTTPServer, str]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), LoadingHandler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True, name="loading-screen").start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/"


def open_in_browser(url: str):
    if os.environ.get("MSCS_NO_BROWSER") == "1":
        print(f"LOADING_URL {url}", flush=True)
        return
    if sys.platform == "darwin":
        subprocess.run(["/usr/bin/open", url], check=False)
    elif WINDOWS:
        os.startfile(url)  # the default browser
    else:
        import webbrowser
        webbrowser.open(url)


# ----------------------------------------------------------------------------------------------- helpers
def run_streaming(cmd: list[str], cwd: Path, on_line=None, env=None) -> int:
    """Run a command, sending each output line to the log (and to on_line)."""
    STATUS.log("$ " + " ".join(str(c) for c in cmd))
    proc = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env or CHILD_ENV, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1, **NO_WINDOW)
    CHILD["proc"] = proc
    for line in proc.stdout:
        STATUS.log(line)
        if on_line:
            on_line(line.strip())
    return proc.wait()


def quiet(cmd: list[str], cwd: Path | None = None) -> bool:
    try:
        return subprocess.run([str(c) for c in cmd], cwd=cwd, env=CHILD_ENV, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=120, **NO_WINDOW).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def http_ok(url: str, timeout: float = 1.5, contains: bytes | None = None) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200 and (contains is None or contains in r.read(200_000))
    except Exception:
        return False


def windows_program_of(pid: int) -> str | None:
    """Windows: the full path of the program a running process runs, or None if no such process is running."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                               ctypes.POINTER(wintypes.DWORD)]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        code = wintypes.DWORD()
        if not k32.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259:  # STILL_ACTIVE
            return None
        buf = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(buf))
        return buf.value if k32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)) else ""
    finally:
        k32.CloseHandle(handle)


def alive(pid: int) -> bool:
    if WINDOWS:
        # os.kill(pid, 0) would end the process on Windows, so ask the kernel. Windows soon reuses the numbers of ended
        # processes (a stale app.json after a restart could name anything): only count programs run from the app data
        # folder, which is where this launcher's Python and the engine's environment live.
        program = windows_program_of(int(pid))
        return bool(program) and os.path.normcase(program).startswith(os.path.normcase(str(DATA)) + os.sep)
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def stop_process(pid) -> None:
    """SIGTERM on macOS; on Windows os.kill terminates the process."""
    try:
        if pid and alive(int(pid)):
            os.kill(int(pid), signal.SIGTERM)
    except (OSError, ValueError):
        pass


def running_instance() -> str | None:
    """URL to show if the app is already running or starting; None if a new launcher should start."""
    try:
        state = json.loads(STATE.read_text(encoding="utf-8"))
        pid = int(state["pid"])
    except Exception:
        return None
    if alive(pid):
        if state.get("port"):
            base = f"http://127.0.0.1:{state['port']}"
            if http_ok(base + "/api/health") and http_ok(base + "/", contains=b'id="root"'):
                return base + "/"
        elif state.get("loading_url"):
            try:
                with urllib.request.urlopen(state["loading_url"] + "status", timeout=2) as r:
                    if not json.loads(r.read()).get("error"):
                        return state["loading_url"]  # still starting: show its loading screen again
            except Exception:
                pass
        stop_process(pid)  # stuck or showing an error: replace it with a fresh start
        stop_process(state.get("engine_pid"))  # Windows cannot pass a stop request on to the engine
        for _ in range(30):
            if not alive(pid):
                break
            time.sleep(0.1)
    STATE.unlink(missing_ok=True)
    return None


def free_port() -> int:
    for port in PORTS:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if WINDOWS:  # there SO_REUSEADDR would allow binding a port that is in use: probe strictly instead
                s.setsockopt(socket.SOL_SOCKET, getattr(socket, "SO_EXCLUSIVEADDRUSE", -5), 1)
            else:  # as uvicorn does: a just-closed port is fine
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise LaunchError("No free network port between 8000 and 8049 on this computer.",
                      "Close other programs that run local servers, then open the app again.")


def find_npm() -> str | None:
    extra = ["/opt/homebrew/bin", "/usr/local/bin", *sorted(str(p) for p in Path.home().glob(".nvm/versions/node/*/bin"))]
    path = os.pathsep.join([os.environ.get("PATH", ""), *extra])
    return shutil.which("npm", path=path)


def newest_mtime(paths) -> float:
    best = 0.0
    for p in paths:
        if p.is_dir():
            for f in p.rglob("*"):
                if f.is_file():
                    best = max(best, f.stat().st_mtime)
        elif p.exists():
            best = max(best, p.stat().st_mtime)
    return best


# ----------------------------------------------------------------------------------------------- the steps
def check_python():
    STATUS.step("python", "running")
    v = sys.version_info
    if v < MIN_PY:
        raise LaunchError(f"Python {v.major}.{v.minor} is too old; the app needs Python 3.10 or newer.",
                          "Install a current Python from python.org, then open the app again.")
    STATUS.step("python", "done", f"Python {v.major}.{v.minor}.{v.micro}")


def venv_identity() -> str | None:
    """Processor, Python version and location of the environment, as its own Python reports them."""
    try:
        r = subprocess.run([str(VPY), "-c", "import platform, sys; print(platform.machine(), sys.version.split()[0], sys.prefix)"],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", env=CHILD_ENV, timeout=120,
                           **NO_WINDOW)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def prepare_env():
    STATUS.step("env", "running")
    ident = venv_identity() if VPY.exists() else None
    if ident and quiet([VPY, "-c", "import sys; sys.exit(sys.version_info < (3, 10))"]):
        recorded = ENV_STAMP.read_text(encoding="utf-8").strip() if ENV_STAMP.exists() else None
        if recorded == ident:
            STATUS.step("env", "done", "ready")
            return
        if recorded is None and quiet([VPY, "-c", "import numpy"]):  # made before this check existed, and it works
            ENV_STAMP.write_text(ident, encoding="utf-8")
            STATUS.step("env", "done", "ready")
            return
        STATUS.log("The Python environment was made on another computer, for another processor or with another Python; "
                   "making a new one.")
    elif VENV.exists():
        STATUS.log("The existing Python environment does not work (Python was probably updated or removed); making a new one.")
    if VENV.exists():
        shutil.rmtree(VENV)
    VENV.parent.mkdir(parents=True, exist_ok=True)
    STATUS.set(first_run=True)
    STATUS.step("env", "running", "creating it (first start only)")
    base = Path(getattr(sys, "_base_executable", None) or sys.executable)
    if base.name.lower() == "pythonw.exe" and (base.parent / "python.exe").exists():  # Windows: the console Python
        base = base.parent / "python.exe"
    if run_streaming([base, "-m", "venv", VENV], cwd=VENV.parent) != 0 or not VPY.exists():
        raise LaunchError("Could not create the Python environment.", "See the details below.")
    ENV_STAMP.write_text(venv_identity() or "", encoding="utf-8")
    STATUS.step("env", "done", "created")


def install_packages():
    STATUS.step("packages", "running")
    want = hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest()
    have = STAMP.read_text().strip() if STAMP.exists() else ""
    if have == want and quiet([VPY, "-c", IMPORT_CHECK]):
        STATUS.step("packages", "done", "all installed")
        return
    STATUS.set(first_run=True)
    STATUS.step("packages", "running", "downloading (first start only, a few minutes)", label="Installing the analysis packages")
    count = {"n": 0}

    def progress(line: str):
        if line.startswith("Collecting "):
            count["n"] += 1
            name = line.split()[1].split("[")[0].split(">")[0].split("=")[0].split("<")[0]
            STATUS.step("packages", "running", f"downloading {name} ({count['n']} so far)")
        elif line.startswith("Installing collected packages"):
            STATUS.step("packages", "running", f"installing {count['n']} packages…")

    rc = run_streaming([VPY, "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off",
                        "-r", REQUIREMENTS], cwd=BACKEND, on_line=progress)
    if rc != 0 or not quiet([VPY, "-c", IMPORT_CHECK]):
        raise LaunchError("Could not install the analysis packages.",
                          "Check that this computer is online, then open the app again. The details below say what failed.")
    STAMP.write_text(want)
    STATUS.step("packages", "done", "installed", label="Installing the analysis packages")


def prepare_interface():
    STATUS.step("ui", "running")
    dist = FRONTEND / "dist" / "index.html"
    if BUNDLED:  # the app carries a built interface
        if not dist.exists():
            raise LaunchError("This copy of the app is incomplete (the interface is missing).",
                              "Rebuild the app with launcher/build_app.sh in the project folder.")
        STATUS.step("ui", "done", "ready")
        return
    sources = [FRONTEND / "src", FRONTEND / "index.html", FRONTEND / "package.json", FRONTEND / "vite.config.js"]
    if dist.exists() and dist.stat().st_mtime >= newest_mtime(sources):
        STATUS.step("ui", "done", "ready")
        return
    npm = find_npm()
    if not npm:
        if dist.exists():
            STATUS.log("The interface source changed but Node.js is not installed; using the last built interface.")
            STATUS.step("ui", "done", "ready")
            return
        raise LaunchError("The interface has not been built yet, and building it needs Node.js.",
                          "Install Node.js (LTS) from nodejs.org, then open the app again.")
    env = dict(os.environ, PATH=os.pathsep.join([str(Path(npm).parent), os.environ.get("PATH", "")]))
    stamp = FRONTEND / "node_modules" / ".package-lock.json"
    if not stamp.exists() or stamp.stat().st_mtime < (FRONTEND / "package.json").stat().st_mtime:
        STATUS.set(first_run=True)
        STATUS.step("ui", "running", "installing interface packages (first start only)")
        if run_streaming([npm, "install", "--no-audit", "--no-fund"], cwd=FRONTEND, env=env) != 0:
            raise LaunchError("Could not install the interface packages.", "Check that this computer is online, then try again.")
    STATUS.step("ui", "running", "building the interface")
    if run_streaming([npm, "run", "build"], cwd=FRONTEND, env=env) != 0 or not dist.exists():
        raise LaunchError("Could not build the interface.", "See the details below.")
    STATUS.step("ui", "done", "built")


def start_engine() -> tuple[subprocess.Popen, int]:
    STATUS.step("engine", "running", "loading the scientific libraries")
    port = free_port()
    env = dict(CHILD_ENV, MSCS_APP_MODE="1", PYTHONUNBUFFERED="1")
    if BUNDLED:  # never write compiled files into the app itself
        env["PYTHONPYCACHEPREFIX"] = str(DATA / "pycache")
    out = open(ENGINE_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen([str(VPY), "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port),
                             "--log-level", "warning"], cwd=BACKEND, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                            **NO_WINDOW)
    CHILD["proc"] = proc
    base = f"http://127.0.0.1:{port}"
    t0 = time.monotonic()
    while time.monotonic() - t0 < 240:
        if proc.poll() is not None:
            out.flush()
            for line in ENGINE_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]:
                STATUS.log(line)
            raise LaunchError("The analysis engine stopped while starting.", "The details below show the error.")
        if http_ok(base + "/api/health", timeout=1):
            STATUS.step("engine", "done", f"running on port {port}")
            return proc, port
        time.sleep(0.25)
    proc.terminate()
    raise LaunchError("The analysis engine did not start within 4 minutes.", "Open the app again; if it keeps happening, see the details below.")


# ----------------------------------------------------------------------------------------------- main
def ensure_native():
    """On Apple silicon, never run translated by Rosetta: the installed packages are arm64 and would not load."""
    if sys.platform != "darwin" or os.environ.get("MSCS_NATIVE_TRIED"):
        return
    try:
        translated = subprocess.run(["/usr/sbin/sysctl", "-n", "sysctl.proc_translated"], capture_output=True,
                                    text=True, timeout=5).stdout.strip() == "1"
    except (OSError, subprocess.TimeoutExpired):
        return
    if translated:
        os.environ["MSCS_NATIVE_TRIED"] = "1"
        os.execv("/usr/bin/arch", ["/usr/bin/arch", "-arm64", sys.executable, *sys.argv])


def main() -> int:
    ensure_native()
    url = running_instance()
    if url:  # opened again while it runs: just bring it back up
        open_in_browser(url)
        return 0

    STATUS.open_log()
    STATUS.log(f"{APP_NAME}: launcher started with Python {sys.version.split()[0]} from {sys.executable}")
    server, loading_url = start_loading_server()
    STATE.write_text(json.dumps({"pid": os.getpid(), "loading_url": loading_url}), encoding="utf-8")
    open_in_browser(loading_url)

    def stop(*_):
        proc = CHILD["proc"]
        if proc and proc.poll() is None:
            proc.terminate()
        STATE.unlink(missing_ok=True)
        sys.exit(0)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)

    current = None
    try:
        for current, fn in (("python", check_python), ("env", prepare_env), ("packages", install_packages),
                            ("ui", prepare_interface)):
            fn()
        current = "engine"
        engine, port = start_engine()
    except LaunchError as e:
        STATUS.step(current or "python", "error")
        STATUS.set(error=str(e), hint=e.hint)
        STATUS.log(f"ERROR: {e} {e.hint}")
        time.sleep(600)  # keep the loading screen (with the error) available for a while
        return 1
    except Exception as e:  # unexpected: still tell the user on the loading screen
        STATUS.step(current or "python", "error")
        STATUS.set(error=f"Unexpected problem: {e.__class__.__name__}: {e}", hint="The details below may help.")
        STATUS.log(f"ERROR: {e!r}")
        time.sleep(600)
        return 1

    app_url = f"http://127.0.0.1:{port}/"
    STATE.write_text(json.dumps({"pid": os.getpid(), "port": port, "engine_pid": engine.pid}), encoding="utf-8")
    STATUS.set(ready_url=app_url)
    STATUS.log(f"Ready: {app_url}")
    closer = threading.Timer(60, server.shutdown)  # the page has long switched to the app by then
    closer.daemon = True
    closer.start()
    code = engine.wait()
    STATUS.log(f"Analysis engine stopped (exit code {code}).")
    STATE.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # a crash before the loading screen could show it: keep it for the Windows starter to report
        import traceback
        RUNTIME.mkdir(parents=True, exist_ok=True)
        (RUNTIME / "launcher.crash.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
