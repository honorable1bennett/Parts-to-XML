#!/usr/bin/env python3
"""
Cross-platform launcher for Parts to XML (macOS, Windows, Linux).
Starts the local FastAPI backend if it isn't already running, then opens
the desktop UI in Chrome/Edge/Brave app mode (or the default web browser).
"""

from __future__ import annotations
import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
import webbrowser

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def _is_port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.4):
            return True
    except OSError:
        return False


def _find_python() -> str:
    """Prefer the project's local .venv Python if present."""
    if sys.platform == "win32":
        venv_py = os.path.join(APP_ROOT, ".venv", "Scripts", "python.exe")
    else:
        venv_py = os.path.join(APP_ROOT, ".venv", "bin", "python")
    return venv_py if os.path.isfile(venv_py) else sys.executable


def _start_server(host: str, port: int) -> None:
    cache_dir = os.path.join(APP_ROOT, ".cache")
    os.makedirs(cache_dir, exist_ok=True)
    log_path = os.path.join(cache_dir, "server.log")

    python_bin = _find_python()
    cmd = [
        python_bin,
        "-m",
        "uvicorn",
        "backend.server:app",
        "--host",
        host,
        "--port",
        str(port),
    ]

    log_file = open(log_path, "ab")
    popen_kwargs = {
        "cwd": APP_ROOT,
        "stdout": log_file,
        "stderr": subprocess.STDOUT,
    }
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
        if flags:
            popen_kwargs["creationflags"] = flags
    else:
        popen_kwargs["start_new_session"] = True

    subprocess.Popen(cmd, **popen_kwargs)

    # Wait up to 8 seconds for the server to start listening
    deadline = time.time() + 8.0
    while time.time() < deadline:
        if _is_port_open(host, port):
            return
        time.sleep(0.2)


def _open_app_window(url: str) -> None:
    """Open URL in Chromium --app mode if available, else default browser."""
    if sys.platform == "darwin":
        for app_name in ("Google Chrome", "Brave Browser", "Microsoft Edge"):
            if os.path.isdir(f"/Applications/{app_name}.app"):
                subprocess.Popen(["open", "-n", "-a", app_name, "--args", f"--app={url}"])
                return
    elif sys.platform == "win32":
        program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        local_app_data = os.environ.get("LOCALAPPDATA", "")
        browser_paths = [
            os.path.join(program_files, "Google", "Chrome", "Application", "chrome.exe"),
            os.path.join(program_files_x86, "Google", "Chrome", "Application", "chrome.exe"),
            os.path.join(local_app_data, "Google", "Chrome", "Application", "chrome.exe"),
            os.path.join(program_files, "Microsoft", "Edge", "Application", "msedge.exe"),
            os.path.join(program_files_x86, "Microsoft", "Edge", "Application", "msedge.exe"),
            os.path.join(program_files, "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
        ]
        for exe in browser_paths:
            if os.path.isfile(exe):
                subprocess.Popen([exe, f"--app={url}"])
                return
    else:
        for exe_name in ("google-chrome", "chromium", "chromium-browser", "brave-browser", "microsoft-edge"):
            found = shutil.which(exe_name)
            if found:
                subprocess.Popen([found, f"--app={url}"], start_new_session=True)
                return

    webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Parts to XML desktop app")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port to bind (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Start server without opening a browser")
    args = parser.parse_args()

    if not _is_port_open(args.host, args.port):
        _start_server(args.host, args.port)

    url = f"http://{args.host}:{args.port}"
    print(f"Parts to XML running at {url}")
    if not args.no_browser:
        _open_app_window(url)


if __name__ == "__main__":
    main()
