"""One-click local setup, training, and Streamlit launcher."""
import argparse
from contextlib import contextmanager
import errno
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parent
PORT = 8517
APP_PATH = "halluscope"


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


@contextmanager
def startup_lock():
    """Only one launcher may prepare this installation or start a pending server."""
    lock_dir = ROOT / "runtime"
    lock_dir.mkdir(exist_ok=True)
    with (lock_dir / "startup.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            def acquire():
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            def acquire():
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        announced = False
        while True:
            try:
                acquire()
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if not announced:
                    print("Another HalluScope launch is in progress. Waiting for setup.", flush=True)
                    announced = True
                time.sleep(0.5)
        # Closing the file releases its OS lock, including following a process crash.
        yield


def ensure_dependencies():
    required = (ROOT / "requirements.txt").read_text().splitlines()
    try:
        from packaging.requirements import Requirement
        requirements = [Requirement(line) for line in required if line.strip()]
        if all(r.specifier.contains(version(r.name)) for r in requirements):
            return
    except (ImportError, PackageNotFoundError):
        pass
    run("-m", "pip", "install", "--disable-pip-version-check", "-r", "requirements.txt")


def healthy(port):
    try:
        with urlopen(f"http://127.0.0.1:{port}/{APP_PATH}/_stcore/health", timeout=1) as r:
            return r.read() == b"ok"
    except (OSError, URLError):
        return False


def start_server(args):
    """Called under the startup lock. Return when the requested server is healthy."""
    port = args.port
    while True:
        url = f"http://127.0.0.1:{port}/{APP_PATH}/"
        if healthy(port):
            print(f"HalluScope is ready at {url}.", flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            return None
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
                break
            except OSError:
                if port >= args.port + 15:
                    raise
                port += 1
    ensure_dependencies()
    run("prepare_model.py")
    from probes import DEFAULT_BUNDLE, ProbeBank
    bundle = Path(os.environ.get("HALLUSCOPE_BUNDLE", str(DEFAULT_BUNDLE))).resolve()
    if bundle.exists():
        ProbeBank.load(bundle)
    elif bundle != DEFAULT_BUNDLE:
        raise FileNotFoundError(f"The requested HALLUSCOPE_BUNDLE is missing: {bundle}")
    else:
        run("-u", "training.py")
    print(f"Opening HalluScope at {url}. Press Ctrl+C here to stop it.", flush=True)
    command = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.address", "127.0.0.1",
               "--server.port", str(port), "--server.baseUrlPath", APP_PATH, "--server.headless", "true",
               "--server.fileWatcherType", "none", "--browser.gatherUsageStats", "false"]
    server = subprocess.Popen(command, cwd=ROOT)
    try:
        while not healthy(port):
            status = server.poll()
            if status is not None:
                raise RuntimeError(f"Streamlit exited before becoming ready (exit {status}).")
            time.sleep(0.25)
        if not args.no_browser:
            webbrowser.open(url)
        return server
    except BaseException:
        if server.poll() is None:
            server.terminate()
            server.wait()
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--bootstrap", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.bootstrap:
        env_dir = ROOT / ".venv"
        python = env_dir / "Scripts" / "python.exe"
        with startup_lock():
            if not python.is_file() or not (python.parent / "pip.exe").is_file():
                run("-m", "venv", env_dir)
        # The venv interpreter acquires the same lock for the remainder of startup.
        forwarded = ["--port", str(args.port)] + (["--no-browser"] if args.no_browser else [])
        subprocess.run([str(python), str(ROOT / "launch.py"), *forwarded], cwd=ROOT, check=True)
        return
    with startup_lock():
        server = start_server(args)
    if server is not None:
        try:
            status = server.wait()
            if status:
                raise subprocess.CalledProcessError(status, server.args)
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
