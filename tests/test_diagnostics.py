"""Setup checks (rag_assistant.diagnostics) and device selection, without models or Ollama."""

import hashlib
import sys
import types
from pathlib import Path

import httpx
import pytest
import yaml

from rag_assistant import diagnostics
from rag_assistant.diagnostics import (
    FAIL,
    OK,
    WARN,
    Check,
    check_chunks,
    check_index,
    check_ollama,
    check_packages,
    check_pages,
    check_pdfs,
    overall_status,
    run_checks,
)
from rag_assistant.pipeline import PipelineConfig
from rag_assistant.utils.device import resolve_device


def _sources(tmp_path: Path, files: dict[str, bytes], expected: dict[str, bytes]) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    for name, content in files.items():
        (raw / name).write_bytes(content)
    sources = {
        name: {"title": name, "sha256": hashlib.sha256(content).hexdigest()}
        for name, content in expected.items()
    }
    path = tmp_path / "sources.yaml"
    path.write_text(yaml.safe_dump(sources), encoding="utf-8")
    return path


def test_pdfs_ok_missing_and_changed(tmp_path: Path) -> None:
    expected = {"a.pdf": b"%PDF a", "b.pdf": b"%PDF b"}

    ok = check_pdfs(tmp_path / "raw", _sources(tmp_path, expected, expected))
    assert ok.status == OK

    other = tmp_path / "other"
    other.mkdir()
    missing = check_pdfs(other / "raw", _sources(other, {"a.pdf": b"%PDF a"}, expected))
    assert missing.status == FAIL and "b.pdf" in missing.detail and "data/README.md" in missing.fix

    third = tmp_path / "third"
    third.mkdir()
    changed = check_pdfs(third / "raw", _sources(third, {**expected, "b.pdf": b"new"}, expected))
    assert changed.status == WARN and "b.pdf" in changed.detail


def _fake_get(payload: dict | None):
    def get(url: str, timeout: float) -> httpx.Response:
        if payload is None:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json=payload, request=httpx.Request("GET", url))

    return get


def test_ollama_down_missing_model_and_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    host = "http://127.0.0.1:11434"

    monkeypatch.setattr(diagnostics.httpx, "get", _fake_get(None))
    down = check_ollama(host, "qwen3.5:4b")
    assert down.status == FAIL and "ollama serve" in down.fix

    monkeypatch.setattr(diagnostics.httpx, "get", _fake_get({"models": [{"name": "x:latest"}]}))
    missing = check_ollama(host, "qwen3.5:4b")
    assert missing.status == FAIL and missing.fix == "ollama pull qwen3.5:4b"
    assert check_ollama(host, "x").status == OK  # "x" is listed as "x:latest"

    monkeypatch.setattr(diagnostics.httpx, "get", _fake_get({"models": [{"name": "qwen3.5:4b"}]}))
    assert check_ollama(host, "qwen3.5:4b").status == OK


def test_packages_missing_different_and_platform_markers(tmp_path: Path) -> None:
    import pytest as installed  # a package that is surely installed

    requirements = tmp_path / "requirements.txt"
    requirements.write_text(
        f"# comment\npytest=={installed.__version__}\n"
        'not-a-real-package-xyz==1.0; sys_platform == "no-such-platform"\n',
        encoding="utf-8",
    )
    assert check_packages(requirements).status == OK  # the marker excludes the fake package

    requirements.write_text("pytest==0.0.1\n", encoding="utf-8")
    different = check_packages(requirements)
    assert different.status == WARN and "pytest" in different.detail

    requirements.write_text("not-a-real-package-xyz==1.0\n", encoding="utf-8")
    missing = check_packages(requirements)
    assert missing.status == FAIL and missing.fix == "pip install -r requirements.txt"


def _config(tmp_path: Path) -> PipelineConfig:
    data = {
        "paths": {"processed_dir": str(tmp_path / "processed"), "raw_dir": str(tmp_path / "raw")},
        "chunking": {"strategy": "fixed", "chunk_size": 800, "overlap": 100},
        "embedding": {"model_name": "intfloat/multilingual-e5-large"},
        "vectorstore": {"path": str(tmp_path / "chroma")},
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return PipelineConfig(path)


def test_build_steps_fail_in_order_with_their_commands(tmp_path: Path) -> None:
    config = _config(tmp_path)

    pages = check_pages(config, "cfg.yaml")
    assert pages.status == FAIL and pages.fix == "python scripts/ingest.py --config cfg.yaml"
    chunks = check_chunks(config, "cfg.yaml")
    assert chunks.status == FAIL and "build_chunks.py" in chunks.fix
    index = check_index(config, "cfg.yaml")
    assert index.status == FAIL and "build_index.py" in index.fix

    pages_dir = tmp_path / "processed" / "pages"
    pages_dir.mkdir(parents=True)
    (pages_dir / "a.jsonl").write_text("{}\n", encoding="utf-8")
    assert check_pages(config, "cfg.yaml").status == OK
    assert "oluşturulmamış" in check_chunks(config, "cfg.yaml").detail
    assert not (tmp_path / "chroma").exists()  # checks never create files


def test_overall_status_is_the_worst() -> None:
    checks = [Check("a", "A", OK, ""), Check("b", "B", WARN, "")]
    assert overall_status(checks) == WARN
    assert overall_status([*checks, Check("c", "C", FAIL, "")]) == FAIL
    assert overall_status([]) == OK


def test_a_crashing_check_becomes_a_failed_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom() -> Check:
        raise ValueError("bozuk")

    monkeypatch.setattr(diagnostics, "check_python", boom)
    monkeypatch.setattr(
        diagnostics, "check_ollama", lambda host, model: Check("ollama", "O", OK, "")
    )
    config = _config(tmp_path)
    data = {**config.data, "generation": {"backend": "ollama", "host": "h", "model": "m"}}
    data["paths"]["sources_file"] = str(_sources(tmp_path, {}, {}))
    path = tmp_path / "full.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    checks = run_checks(path)

    assert [c.key for c in checks][:4] == ["python", "packages", "device", "ollama"]
    assert checks[0].status == FAIL and "bozuk" in checks[0].detail


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_device_prefers_cuda_then_apple_gpu(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool, expected: str
) -> None:
    fake = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)

    assert resolve_device("auto") == expected
    assert resolve_device("cpu") == "cpu"
