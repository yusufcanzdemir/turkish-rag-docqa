"""Saving experiment runs to ``results/`` in a reproducible form.

Each run gets its own folder with the exact config, the environment it ran in, the aggregated
metrics and the per-question records, so any number in docs/experiments.md can be traced back.
"""

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import asdict, is_dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

# Libraries whose version can change results.
_TRACKED_PACKAGES = (
    "torch",
    "transformers",
    "sentence-transformers",
    "chromadb",
    "pymupdf",
    "bitsandbytes",
)


def _git(*args: str) -> str | None:
    """Run a git command and return its output, or None if git is unavailable."""
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def environment_info() -> dict[str, Any]:
    """Describe the software and hardware a run was executed on."""
    packages: dict[str, str | None] = {}
    for name in _TRACKED_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None

    gpu = None
    if "torch" in sys.modules:  # Only if already loaded; importing torch here would be slow.
        torch = sys.modules["torch"]
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)

    status = _git("status", "--porcelain")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "packages": packages,
        "gpu": gpu,
    }


def gpu_memory_mib() -> dict[str, float] | None:
    """GPU memory held by PyTorch tensors in this process (None without CUDA).

    Returns:
        ``allocated``: memory in use now; ``peak``: maximum since the last
        :func:`reset_gpu_peak` (or since start-up).
    """
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    return {
        "allocated": round(torch.cuda.memory_allocated() / 2**20, 1),
        "peak": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    }


def reset_gpu_peak() -> None:
    """Start a new peak for :func:`gpu_memory_mib` (no-op without CUDA)."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def create_run_dir(base: str | Path, name: str) -> Path:
    """Create ``<base>/<YYYYmmdd-HHMMSS>_<name>`` and return it."""
    run_dir = Path(base) / f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _to_json(obj: Any) -> Any:
    """Convert dataclasses for json.dumps."""
    return asdict(obj) if is_dataclass(obj) and not isinstance(obj, type) else obj


def save_run(
    run_dir: Path,
    config_path: Path,
    summary: dict[str, Any],
    records: Iterable[Any],
    extra: dict[str, Any] | None = None,
) -> None:
    """Write config copy, environment, summary and per-question records of a run.

    Args:
        run_dir: Folder created by :func:`create_run_dir`.
        config_path: Config file used for the run (copied as is).
        summary: Aggregated metrics.
        records: Per-question results (dataclasses or dicts), one JSON line each.
        extra: Run parameters that are not in the config (eval set path, k values, ...). If it
            names an ``eval_set`` file, the file's hash is added as ``eval_set_sha1``.
    """
    shutil.copyfile(config_path, run_dir / "config.yaml")
    extra = dict(extra or {})
    eval_set = Path(extra["eval_set"]) if "eval_set" in extra else None
    if eval_set is not None and eval_set.is_file():
        # The set grows over time (35 questions in Phase 6-9.4); the hash tells runs apart.
        extra["eval_set_sha1"] = hashlib.sha1(eval_set.read_bytes()).hexdigest()[:12]
    info = {"environment": environment_info(), "run": extra}
    (run_dir / "run_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (run_dir / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(_to_json(record), ensure_ascii=False) + "\n")
