"""Start a local Ollama server on demand.

Used when ``generation.auto_start`` is true, so that the web UI and the scripts work without
starting Ollama by hand. The server is started detached: like the Ollama desktop app, it keeps
running after our process exits, and the loaded model stays warm for the next run.
"""

import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def is_running(host: str, timeout: float = 2.0) -> bool:
    """Return True if an Ollama server answers at ``host``."""
    try:
        return httpx.get(f"{host.rstrip('/')}/api/version", timeout=timeout).is_success
    except httpx.HTTPError:
        return False


def loaded_models(host: str) -> list[dict]:
    """Models currently in memory (``GET /api/ps``), with ``size`` and ``size_vram`` in bytes."""
    response = httpx.get(f"{host.rstrip('/')}/api/ps", timeout=5)
    response.raise_for_status()
    return response.json().get("models", [])


def unload_model(host: str, model: str) -> None:
    """Free the memory of a loaded model (a request with ``keep_alive: 0``)."""
    httpx.post(
        f"{host.rstrip('/')}/api/generate", json={"model": model, "keep_alive": 0}, timeout=30
    ).raise_for_status()


def find_executable() -> str | None:
    """Locate the ``ollama`` binary on PATH or in the default Windows install folder."""
    found = shutil.which("ollama")
    if found:
        return found
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidate = Path(local_app_data) / "Programs" / "Ollama" / "ollama.exe"
        if candidate.is_file():
            return str(candidate)
    return None


def _launch(executable: str, host: str) -> None:
    """Start ``ollama serve`` in the background, detached from this process."""
    parsed = urlparse(host)
    env = {**os.environ, "OLLAMA_HOST": f"{parsed.hostname}:{parsed.port or 11434}"}
    kwargs: dict = {
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        # No console window, and Ctrl+C in our terminal does not stop the server.
        kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW
            | subprocess.DETACHED_PROCESS
            | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen([executable, "serve"], **kwargs)


def ensure_ollama_running(host: str, start_timeout: float = 30.0) -> bool:
    """Make sure an Ollama server is reachable, starting a local one if needed.

    Args:
        host: Server URL from the config, e.g. "http://127.0.0.1:11434".
        start_timeout: Seconds to wait for a newly started server.

    Returns:
        True if this call started the server, False if it was already running.

    Raises:
        RuntimeError: If the host is remote and unreachable, Ollama is not installed,
            or the server does not come up in time.
    """
    if is_running(host):
        return False
    if urlparse(host).hostname not in _LOCAL_HOSTS:
        raise RuntimeError(f"Ollama is not reachable at {host} (remote host, not auto-started).")
    executable = find_executable()
    if executable is None:
        raise RuntimeError("Ollama is not installed or not on PATH; see https://ollama.com.")

    logger.info("Ollama is not running; starting `%s serve` ...", executable)
    _launch(executable, host)
    deadline = time.monotonic() + start_timeout
    while time.monotonic() < deadline:
        if is_running(host, timeout=1.0):
            logger.info("Ollama is ready at %s", host)
            return True
        time.sleep(0.5)
    raise RuntimeError(f"Started Ollama, but it did not answer at {host} within {start_timeout} s.")
