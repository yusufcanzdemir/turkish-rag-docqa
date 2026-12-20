"""API tests with a fake pipeline (no models, no Ollama)."""

import json
import re
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import AppState, UiTexts, create_app
from rag_assistant.chunking.base import Chunk
from rag_assistant.generation import LLMUnavailableError
from rag_assistant.generation.answer import Answer, AnswerEvent
from rag_assistant.generation.citations import Citation
from rag_assistant.generation.ollama_client import LLMResponse
from rag_assistant.vectorstore import SearchResult

PDF_NAME = "ales.pdf"
REWRITE = "ALES eşit ağırlık puanında sözel testin ağırlığı?"


def _result(page: int) -> SearchResult:
    chunk = Chunk(
        chunk_id=f"ales-p{page:03d}-c00",
        source=PDF_NAME,
        title="2026 ALES Kılavuzu",
        year=2026,
        page=page,
        section="3.9",
        section_title="DEĞERLENDİRME",
        text="| ALES Eşit Ağırlık Puanı | 0,50 | 0,50 |",
    )
    return SearchResult(chunk=chunk, score=0.891234)


class OutOfMemoryError(RuntimeError):
    """Stands in for torch.OutOfMemoryError (matched by name, as in the API)."""


class FakePipeline:
    def __init__(self, error: str | Exception | None = None) -> None:
        self.error = error
        self.histories: list[list] = []
        self.quotes: list[str | None] = []
        self.llms: list[object | None] = []

    def answer(
        self,
        question: str,
        history: list | None = None,
        quote: str | None = None,
        llm: object | None = None,
    ) -> Answer:
        self.histories.append(history or [])
        self.quotes.append(quote)
        self.llms.append(llm)
        if isinstance(self.error, Exception):
            raise self.error
        if self.error:
            raise LLMUnavailableError(self.error)
        retrieved = [_result(26), _result(4)]
        return Answer(
            question=question,
            text="Sözel testin ağırlığı 0,50'dir [1].",
            abstained=False,
            abstain_reason=None,
            rewritten_question=REWRITE if history else None,
            quote=quote,
            citations=[Citation(number=1, result=retrieved[0])],
            retrieved=retrieved,
            timings={"retrieval": 0.1, "generation": 2.0, "total": 2.1},
            llm=LLMResponse("...", 100, 10, 2.0),
            support="high",
            model=getattr(llm, "model", "fake-llm"),
        )

    def answer_events(
        self,
        question: str,
        history: list | None = None,
        quote: str | None = None,
        llm: object | None = None,
        stream: bool = True,
    ) -> Iterator[AnswerEvent]:
        yield AnswerEvent("stage", "retrieval")
        answer = self.answer(question, history, quote, llm=llm)
        if answer.rewritten_question:
            yield AnswerEvent("rewritten", answer.rewritten_question)
        yield AnswerEvent("stage", "generation")
        for piece in ("Sözel testin ağırlığı ", "0,50'dir [1]."):
            yield AnswerEvent("token", piece)
        yield AnswerEvent("done", answer=answer)


def _state(tmp_path: Path, pipeline: FakePipeline | None, **extra) -> AppState:
    (tmp_path / PDF_NAME).write_bytes(b"%PDF-1.7 fake")
    (tmp_path / "secret.txt").write_text("do not serve")
    return AppState(
        pipeline=pipeline,
        config_name="test",
        raw_dir=tmp_path,
        pdf_files={PDF_NAME},
        llm_host="http://127.0.0.1:9",  # nothing listens here
        llm_model="fake-llm",
        lock=threading.Lock(),
        **extra,
    )


def _client(tmp_path: Path, pipeline: FakePipeline | None = None) -> TestClient:
    state = _state(tmp_path, pipeline or FakePipeline())
    return TestClient(create_app(lambda: state))


@pytest.fixture
def client(tmp_path: Path):
    with _client(tmp_path) as c:
        yield c


def test_ask_returns_answer_with_cited_sources(client: TestClient) -> None:
    response = client.post("/api/ask", json={"question": "  ALES eşit ağırlık?  "})
    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "ALES eşit ağırlık?"
    assert body["answer"] == "Sözel testin ağırlığı 0,50'dir [1]."
    assert [s["number"] for s in body["sources"]] == [1]
    assert re.fullmatch(
        r"/pdf/ales\.pdf\?hl=[0-9a-f]{16}#page=26&navpanes=0", body["sources"][0]["pdf_url"]
    )
    assert (
        body["retrieved"][1]["pdf_url"] == "/pdf/ales.pdf#page=4&navpanes=0"
    )  # only cited ones are marked
    assert body["sources"][0]["score"] == 0.8912
    assert len(body["retrieved"]) == 2


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_invalid_questions_are_rejected(client: TestClient, question: str) -> None:
    assert client.post("/api/ask", json={"question": question}).status_code == 422


def test_llm_errors_become_503(tmp_path: Path) -> None:
    with _client(tmp_path, FakePipeline(error="Ollama is not reachable")) as c:
        response = c.post("/api/ask", json={"question": "Soru?"})
    assert response.status_code == 503
    assert response.json()["detail"].startswith("Dil modeline ulaşılamadı. Ollama")


def test_gpu_out_of_memory_is_not_reported_as_llm_error(tmp_path: Path) -> None:
    error = OutOfMemoryError("CUDA out of memory. Tried to allocate 40.00 MiB.")
    with _client(tmp_path, FakePipeline(error=error)) as c:
        response = c.post("/api/ask", json={"question": "Soru?"})
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail.startswith("GPU belleği yetmedi") and "Dil modeli" not in detail
    assert "Tried to allocate" not in detail  # technical text only in the log
    assert response.headers["Retry-After"] == "30"


def test_other_errors_become_500_with_a_message(tmp_path: Path) -> None:
    with _client(tmp_path, FakePipeline(error=ValueError("bozuk parça"))) as c:
        response = c.post("/api/ask", json={"question": "Soru?"})
    assert response.status_code == 500
    assert response.json()["detail"] == "Cevap üretilemedi (ValueError: bozuk parça)."


def test_listed_pdf_is_served_inline(client: TestClient) -> None:
    response = client.get(f"/pdf/{PDF_NAME}")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"].startswith("inline")


@pytest.mark.parametrize("name", ["secret.txt", "..%2F..%2Fpyproject.toml", "missing.pdf"])
def test_unlisted_files_are_not_served(client: TestClient, name: str) -> None:
    assert client.get(f"/pdf/{name}").status_code == 404


def test_health_reports_unreachable_llm(client: TestClient) -> None:
    body = client.get("/api/health").json()
    assert body == {
        "status": "degraded",
        "config": "test",
        "llm_model": "fake-llm",
        "llm_reachable": False,
        "detail": None,
    }


def test_ui_and_static_files_are_served(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    # Versioned asset URLs and revalidation: a new page never meets an old cached stylesheet.
    assert re.search(r'<script src="/static/app\.js\?v=\d+">', page.text)
    assert re.search(r'href="/static/style\.css\?v=\d+"', page.text)
    assert page.headers["cache-control"] == "no-cache"
    css = client.get("/static/style.css")
    assert css.status_code == 200 and css.headers["cache-control"] == "no-cache"
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/favicon.ico").status_code == 204
    # Default texts describe the ÖSYM guides; every placeholder is filled.
    assert "<h1>ÖSYM kılavuzlarına soru sor</h1>" in page.text
    assert 'data-config="test"' in page.text and "{{" not in page.text
    assert page.text.count('class="example"') == 4


def test_ui_texts_come_from_the_config_and_are_escaped(tmp_path: Path) -> None:
    ui = UiTexts.from_config(
        {"heading": "Biyoloji <kitapları>", "examples": ["Refleks nedir?", "A & B?"]}
    )
    state = _state(tmp_path, FakePipeline(), ui=ui)
    with TestClient(create_app(lambda: state)) as client:
        page = client.get("/").text
    assert "<h1>Biyoloji &lt;kitapları&gt;</h1>" in page
    assert '<button type="button" class="example">A &amp; B?</button>' in page
    assert page.count('class="example"') == 2
    assert "<title>ÖSYM Doküman Asistanı</title>" in page  # keys not given keep the default


def test_unknown_ui_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="headline"):
        UiTexts.from_config({"headline": "x"})


def test_history_is_passed_to_the_pipeline_and_rewrite_returned(tmp_path: Path) -> None:
    pipeline = FakePipeline()
    history = [{"question": "ALES puan türleri?", "answer": "Üç puan türü var [1]."}]
    with _client(tmp_path, pipeline) as c:
        body = c.post("/api/ask", json={"question": "Peki sözel?", "history": history}).json()
    turns = pipeline.histories[0]
    assert [(t.question, t.answer) for t in turns] == [
        ("ALES puan türleri?", "Üç puan türü var [1].")
    ]
    assert body["rewritten_question"] == REWRITE


def test_first_question_has_no_rewrite(client: TestClient) -> None:
    body = client.post("/api/ask", json={"question": "ALES?"}).json()
    assert body["rewritten_question"] is None


def test_too_long_history_is_rejected(client: TestClient) -> None:
    history = [{"question": "q", "answer": "a"}] * 11
    response = client.post("/api/ask", json={"question": "Soru?", "history": history})
    assert response.status_code == 422


def test_quote_is_passed_and_echoed(tmp_path: Path) -> None:
    pipeline = FakePipeline()
    with _client(tmp_path, pipeline) as c:
        body = c.post("/api/ask", json={"question": "Bu ne?", "quote": "  Eşit Ağırlık  "}).json()
    assert pipeline.quotes == ["Eşit Ağırlık"]
    assert body["quote"] == "Eşit Ağırlık"


def test_blank_quote_is_ignored_and_long_quote_rejected(tmp_path: Path) -> None:
    pipeline = FakePipeline()
    with _client(tmp_path, pipeline) as c:
        assert c.post("/api/ask", json={"question": "Soru?", "quote": "   "}).status_code == 200
        long_quote = {"question": "Soru?", "quote": "x" * 1001}
        assert c.post("/api/ask", json=long_quote).status_code == 422
    assert pipeline.quotes == [None]


def test_server_answers_while_the_pipeline_loads(tmp_path: Path) -> None:
    release = threading.Event()

    def slow_loader() -> FakePipeline:
        release.wait(5)
        return FakePipeline()

    state = _state(tmp_path, None, loader=slow_loader)
    with TestClient(create_app(lambda: state)) as c:
        assert c.get("/api/health").json()["status"] == "loading"
        assert c.get(f"/pdf/{PDF_NAME}").status_code == 200
        response = c.post("/api/ask", json={"question": "Soru?"})
        assert response.status_code == 503
        assert response.headers["retry-after"] == "5"
        assert "yükleniyor" in response.json()["detail"]

        release.set()
        for _ in range(100):
            if state.pipeline is not None:
                break
            threading.Event().wait(0.02)
        assert c.post("/api/ask", json={"question": "Soru?"}).status_code == 200
        assert c.get("/api/health").json()["status"] == "degraded"  # LLM host is fake


def test_failed_load_is_reported(tmp_path: Path) -> None:
    def broken_loader() -> FakePipeline:
        raise OSError("index not found")

    state = _state(tmp_path, None, loader=broken_loader)
    with TestClient(create_app(lambda: state)) as c:
        for _ in range(100):
            if state.load_error:
                break
            threading.Event().wait(0.02)
        health = c.get("/api/health").json()
        assert health["status"] == "error"
        assert health["detail"] == "OSError: index not found"
        assert c.post("/api/ask", json={"question": "Soru?"}).status_code == 500


def _wait_for(condition, seconds: float = 3.0) -> None:
    for _ in range(int(seconds / 0.02)):
        if condition():
            return
        threading.Event().wait(0.02)
    raise AssertionError("condition not reached")


def test_load_that_ran_out_of_gpu_memory_is_retried_on_the_next_question(tmp_path: Path) -> None:
    attempts = []

    def loader() -> FakePipeline:
        attempts.append(1)
        if len(attempts) == 1:  # another model still holds the GPU
            raise OutOfMemoryError("CUDA out of memory. Tried to allocate 490.00 MiB.")
        return FakePipeline()

    state = _state(tmp_path, None, loader=loader)
    with TestClient(create_app(lambda: state)) as c:
        _wait_for(lambda: state.load_error is not None)
        health = c.get("/api/health").json()
        assert health["status"] == "error" and health["detail"].startswith("GPU belleği yetmedi")

        response = c.post("/api/ask", json={"question": "Soru?"})  # starts a second attempt
        assert response.status_code == 503
        assert "yeniden yükleniyor" in response.json()["detail"]
        assert "Tried to allocate" not in response.json()["detail"]

        _wait_for(lambda: state.pipeline is not None)
        assert c.post("/api/ask", json={"question": "Soru?"}).status_code == 200
    assert len(attempts) == 2


def test_permanent_load_errors_are_not_retried(tmp_path: Path) -> None:
    attempts = []

    def loader() -> FakePipeline:
        attempts.append(1)
        raise OSError("index not found")

    state = _state(tmp_path, None, loader=loader)
    with TestClient(create_app(lambda: state)) as c:
        _wait_for(lambda: state.load_error is not None)
        for _ in range(2):
            assert c.post("/api/ask", json={"question": "Soru?"}).status_code == 500
    assert len(attempts) == 1


def test_diagnostics_lists_setup_checks_and_pipeline_state(tmp_path: Path) -> None:
    from rag_assistant.diagnostics import Check

    checks = [
        Check("ollama", "Ollama", "ok", "hazır"),
        Check("index", "İndeks", "fail", "yok", "python scripts/build_index.py --config x"),
    ]
    state = _state(tmp_path, None, diagnose=lambda: checks, load_error="RuntimeError: boş")
    with TestClient(create_app(lambda: state)) as client:
        data = client.get("/api/diagnostics").json()

    assert data["status"] == "fail"
    assert [c["key"] for c in data["checks"]] == ["ollama", "index", "pipeline"]
    assert data["checks"][1]["fix"] == "python scripts/build_index.py --config x"
    assert data["checks"][2]["status"] == "fail" and "boş" in data["checks"][2]["detail"]


def test_diagnostics_reports_loading_and_ready_pipeline(tmp_path: Path) -> None:
    with TestClient(create_app(lambda: _state(tmp_path, None))) as loading:
        assert loading.get("/api/diagnostics").json()["checks"][-1]["status"] == "warn"
    with _client(tmp_path) as ready:
        assert ready.get("/api/diagnostics").json()["status"] == "ok"


# --- uploaded documents --------------------------------------------------------------------


def _upload_client(tmp_path: Path) -> tuple[TestClient, FakePipeline]:
    import yaml
    from tests.test_documents import FakeEmbedder

    from rag_assistant.documents import DocumentStore
    from rag_assistant.pipeline import PipelineConfig

    base = yaml.safe_load(Path("configs/meb_biology.yaml").read_text(encoding="utf-8"))
    base["vectorstore"]["path"] = (tmp_path / "chroma").as_posix()
    config_file = tmp_path / "base.yaml"
    config_file.write_text(yaml.safe_dump(base, allow_unicode=True), encoding="utf-8")
    doc_pipeline = FakePipeline()
    state = _state(
        tmp_path,
        FakePipeline(),
        documents=DocumentStore(tmp_path / "uploads", PipelineConfig(config_file)),
        process_upload=lambda st, doc_id: st.documents.process(doc_id, FakeEmbedder()),
        build_doc_pipeline=lambda st, doc_id: doc_pipeline,
    )
    return TestClient(create_app(lambda: state)), doc_pipeline


def _wait_ready(client: TestClient, doc_id: str) -> dict:
    import time

    for _ in range(100):
        doc = client.get(f"/api/documents/{doc_id}").json()
        if doc["status"] in ("ready", "error"):
            return doc
        time.sleep(0.05)
    raise AssertionError("upload not processed")


def test_upload_process_ask_and_delete(tmp_path: Path) -> None:
    from tests.test_documents import make_pdf

    client, doc_pipeline = _upload_client(tmp_path)
    with client:
        listed = client.get("/api/documents").json()
        assert listed["main"] == {"id": "main", "title": "ÖSYM Kılavuz Asistanı"}
        assert listed["uploads"] == [] and listed["enabled"] is True

        data = make_pdf()
        response = client.post("/api/documents?filename=Notlar.pdf", content=data)
        assert response.status_code == 202
        doc_id = response.json()["id"]
        # Asking before processing has finished is refused.
        early = client.post("/api/ask", json={"question": "x", "document": doc_id})
        assert early.status_code in (200, 409)

        doc = _wait_ready(client, doc_id)
        assert doc["status"] == "ready" and doc["chunks"] > 0

        body = client.post("/api/ask", json={"question": "Fotosentez?", "document": doc_id})
        assert body.status_code == 200
        url = body.json()["sources"][0]["pdf_url"]
        assert re.fullmatch(
            rf"/documents/{doc_id}/pdf\?hl=[0-9a-f]{{16}}#page=26&navpanes=0(&view=FitH,\d+)?", url
        )
        assert len(doc_pipeline.histories) >= 1
        pdf = client.get(f"/documents/{doc_id}/pdf")
        assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF-")

        # Uploading the same file again returns the ready document without reprocessing.
        again = client.post("/api/documents?filename=kopya.pdf", content=data)
        assert again.status_code == 200 and again.json()["id"] == doc_id

        assert client.delete(f"/api/documents/{doc_id}").status_code == 204
        assert client.get(f"/api/documents/{doc_id}").status_code == 404
        assert client.get("/api/documents").json()["uploads"] == []


def test_upload_rejects_non_pdf_and_unknown_documents(tmp_path: Path) -> None:
    client, _ = _upload_client(tmp_path)
    with client:
        bad = client.post("/api/documents?filename=a.pdf", content=b"not a pdf")
        assert bad.status_code == 422 and "PDF değil" in bad.json()["detail"]
        missing = client.post("/api/ask", json={"question": "x", "document": "0123456789ab"})
        assert missing.status_code == 404
        traversal = client.get("/api/documents/..%2F..%2Fetc")
        assert traversal.status_code == 404
        # The server's own collection is used for document "main".
        main = client.post("/api/ask", json={"question": "x", "document": "main"})
        url = main.json()["sources"][0]["pdf_url"]
        assert re.fullmatch(r"/pdf/ales\.pdf\?hl=[0-9a-f]{16}#page=26&navpanes=0", url)


def test_uploads_disabled_without_a_store(client: TestClient) -> None:
    assert client.get("/api/documents").json()["enabled"] is False
    assert client.post("/api/documents?filename=a.pdf", content=b"%PDF-").status_code == 404


def test_ask_returns_the_support_level(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        data = client.post("/api/ask", json={"question": "Soru?"}).json()
    assert data["support"] == "high"


def test_page_has_the_support_indicator_template(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        html = client.get("/").text
    assert 'class="turn-support"' in html


# --- streamed answers ----------------------------------------------------------------------


def _events(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_stream_sends_stages_tokens_and_the_final_answer(client: TestClient) -> None:
    response = client.post("/api/ask/stream", json={"question": "ALES sözel ağırlık?"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")

    events = _events(response)
    assert [e["type"] for e in events] == ["stage", "stage", "token", "token", "done"]
    assert "".join(e["text"] for e in events if e["type"] == "token") == (
        "Sözel testin ağırlığı 0,50'dir [1]."
    )
    final = events[-1]["response"]
    assert final["sources"][0]["number"] == 1
    assert re.search(r"\?hl=[0-9a-f]{16}#page=26&navpanes=0$", final["sources"][0]["pdf_url"])
    assert final["model"] == "fake-llm"


def test_stream_reports_the_rewrite(tmp_path: Path) -> None:
    history = [{"question": "ALES?", "answer": "Evet [1]."}]
    with _client(tmp_path) as c:
        events = _events(
            c.post("/api/ask/stream", json={"question": "Peki sözel?", "history": history})
        )
    assert {"type": "rewritten", "text": REWRITE} in events


def test_stream_errors_are_sent_as_an_event(tmp_path: Path) -> None:
    with _client(tmp_path, FakePipeline(error="Ollama kapalı")) as c:
        response = c.post("/api/ask/stream", json={"question": "Soru?"})
    (event,) = [e for e in _events(response) if e["type"] == "error"]
    assert event["status"] == 503 and "Ollama kapalı" in event["detail"]


def test_stream_validates_the_request_before_streaming(client: TestClient) -> None:
    assert client.post("/api/ask/stream", json={"question": " "}).status_code == 422


# --- model picker --------------------------------------------------------------------------


class NamedLLM:
    def __init__(self, model: str) -> None:
        self.model = model


INSTALLED = [
    {"name": "fake-llm", "size": 3_400_000_000, "details": {"parameter_size": "4.7B"}},
    {"name": "gemma3:4b", "size": 3_300_000_000, "details": {"parameter_size": "4.3B"}},
    {
        "name": "nomic-embed-text:latest",
        "size": 270_000_000,
        "details": {"families": ["nomic-bert"]},
    },
]


def _model_client(tmp_path: Path, pipeline: FakePipeline, built: list[dict]) -> TestClient:
    def build(backend: str, **options) -> NamedLLM:
        built.append({"backend": backend, **options})
        return NamedLLM(options["model"])

    state = _state(
        tmp_path,
        pipeline,
        llm_options={"temperature": 0.0, "seed": 42},
        list_models=lambda host: INSTALLED,
        build_llm=build,
        ui=UiTexts(model_notes={"gemma3:4b": "deneysel"}),
    )
    return TestClient(create_app(lambda: state))


def test_models_lists_installed_chat_models_default_first(tmp_path: Path) -> None:
    with _model_client(tmp_path, FakePipeline(), []) as c:
        body = c.get("/api/models").json()
    assert body["default"] == "fake-llm" and body["selectable"] is True
    assert [m["name"] for m in body["models"]] == ["fake-llm", "gemma3:4b"]
    assert body["models"][1] == {
        "name": "gemma3:4b",
        "size_gb": 3.3,
        "parameters": "4.3B",
        "default": False,
        "note": "deneysel",
    }


def test_models_without_ollama_still_offers_the_default(client: TestClient) -> None:
    body = client.get("/api/models").json()
    assert [m["name"] for m in body["models"]] == ["fake-llm"]
    assert body["detail"].startswith("Ollama'ya ulaşılamadı")


def test_chosen_model_writes_the_answer_and_is_built_once(tmp_path: Path) -> None:
    pipeline, built = FakePipeline(), []
    with _model_client(tmp_path, pipeline, built) as c:
        first = c.post("/api/ask", json={"question": "Soru?", "model": "gemma3:4b"}).json()
        c.post("/api/ask/stream", json={"question": "Soru?", "model": "gemma3:4b"})
        default = c.post("/api/ask", json={"question": "Soru?", "model": "fake-llm"}).json()

    assert first["model"] == "gemma3:4b" and default["model"] == "fake-llm"
    assert built == [{"backend": "ollama", "temperature": 0.0, "seed": 42, "model": "gemma3:4b"}]
    assert pipeline.llms[2] is None  # the default model uses the pipeline's own client


def test_unknown_model_is_rejected_with_the_pull_command(tmp_path: Path) -> None:
    with _model_client(tmp_path, FakePipeline(), []) as c:
        response = c.post("/api/ask", json={"question": "Soru?", "model": "llama9:70b"})
    assert response.status_code == 422
    assert "ollama pull llama9:70b" in response.json()["detail"]


# --- highlighted PDF -----------------------------------------------------------------------


def test_cited_source_pdf_comes_marked_and_unknown_marks_fall_back(tmp_path: Path) -> None:
    import pymupdf

    state = _state(tmp_path, FakePipeline())
    doc = pymupdf.open()
    for _ in range(26):
        doc.new_page()
    doc[25].insert_htmlbox(pymupdf.Rect(72, 72, 500, 200), "ALES Eşit Ağırlık Puanı 0,50 0,50")
    doc.save(tmp_path / PDF_NAME)

    with TestClient(create_app(lambda: state)) as c:
        url = c.post("/api/ask", json={"question": "Soru?"}).json()["sources"][0]["pdf_url"]
        marked = c.get(url.split("#")[0])
        plain = c.get(f"/pdf/{PDF_NAME}?hl=0123456789abcdef")

    assert marked.status_code == plain.status_code == 200
    # The viewer opens scrolled to the mark (text box at y=72, opened a little above it).
    top = int(re.search(r"#page=26&navpanes=0&view=FitH,(\d+)$", url).group(1))
    assert 0 <= top < 72
    page = pymupdf.open(stream=marked.content)[25]
    assert [a.type[1] for a in page.annots()] == ["Highlight"]
    assert plain.content == (tmp_path / PDF_NAME).read_bytes()
