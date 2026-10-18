import pytest

from rag_assistant.generation import ollama_server

HOST = "http://127.0.0.1:11434"


@pytest.fixture
def launches(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Record launches instead of starting a real server."""
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(ollama_server, "_launch", lambda exe, host: calls.append((exe, host)))
    monkeypatch.setattr(ollama_server, "find_executable", lambda: "ollama")
    monkeypatch.setattr(ollama_server.time, "sleep", lambda s: None)
    return calls


def test_running_server_is_not_started_again(
    monkeypatch: pytest.MonkeyPatch, launches: list[tuple[str, str]]
) -> None:
    monkeypatch.setattr(ollama_server, "is_running", lambda host, timeout=2.0: True)

    assert ollama_server.ensure_ollama_running(HOST) is False
    assert launches == []


def test_stopped_server_is_started_and_awaited(
    monkeypatch: pytest.MonkeyPatch, launches: list[tuple[str, str]]
) -> None:
    answers = iter([False, False, True])  # down, still starting, ready
    monkeypatch.setattr(ollama_server, "is_running", lambda host, timeout=2.0: next(answers))

    assert ollama_server.ensure_ollama_running(HOST) is True
    assert launches == [("ollama", HOST)]


def test_server_that_never_comes_up_raises(
    monkeypatch: pytest.MonkeyPatch, launches: list[tuple[str, str]]
) -> None:
    monkeypatch.setattr(ollama_server, "is_running", lambda host, timeout=2.0: False)

    with pytest.raises(RuntimeError, match="did not answer"):
        ollama_server.ensure_ollama_running(HOST, start_timeout=0.01)


def test_remote_host_is_never_started(
    monkeypatch: pytest.MonkeyPatch, launches: list[tuple[str, str]]
) -> None:
    monkeypatch.setattr(ollama_server, "is_running", lambda host, timeout=2.0: False)

    with pytest.raises(RuntimeError, match="remote host"):
        ollama_server.ensure_ollama_running("http://10.0.0.5:11434")
    assert launches == []


def test_missing_installation_is_reported(
    monkeypatch: pytest.MonkeyPatch, launches: list[tuple[str, str]]
) -> None:
    monkeypatch.setattr(ollama_server, "is_running", lambda host, timeout=2.0: False)
    monkeypatch.setattr(ollama_server, "find_executable", lambda: None)

    with pytest.raises(RuntimeError, match="not installed"):
        ollama_server.ensure_ollama_running(HOST)
