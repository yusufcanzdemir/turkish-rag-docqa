"""HTTP API and web UI server for the question-answering assistant.

Run from the project root:
    uvicorn app.api:app --reload
Then open http://localhost:8000 (UI) or http://localhost:8000/docs (API explorer).
The config is chosen with the RAG_CONFIG environment variable
(default: rag_assistant.pipeline.DEFAULT_CONFIG).
"""

import html
import logging
import os
import re
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, fields
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_assistant.diagnostics import Check, overall_status, run_checks
from rag_assistant.evaluation.dashboard import collect_dashboard, read_per_question
from rag_assistant.generation import Answer, RAGPipeline, Turn
from rag_assistant.ingestion.sources import load_sources
from rag_assistant.pipeline import DEFAULT_CONFIG, PipelineConfig, build_rag_from_config
from rag_assistant.utils.logging import setup_logging
from rag_assistant.vectorstore import SearchResult

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
MAX_QUESTION_LENGTH = 500
MAX_ANSWER_LENGTH = 4000
MAX_HISTORY_TURNS = 10  # request limit; the pipeline uses only the most recent ones
MAX_QUOTE_LENGTH = 1000


# --- API schemas ---------------------------------------------------------------------------


class HistoryTurn(BaseModel):
    """An earlier question-answer pair, sent back by the client."""

    question: str = Field(max_length=MAX_QUESTION_LENGTH)
    answer: str = Field(max_length=MAX_ANSWER_LENGTH)


class AskRequest(BaseModel):
    """A user question with the conversation so far (oldest first)."""

    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)
    quote: str | None = Field(
        default=None,
        max_length=MAX_QUOTE_LENGTH,
        description="Text selected from an earlier answer that the question replies to",
    )


class SourceOut(BaseModel):
    """A retrieved chunk as shown in the UI."""

    number: int = Field(description="Marker number used in the answer, e.g. 1 for [1]")
    title: str
    source: str
    page: int
    section: str | None
    section_title: str | None
    score: float
    text: str
    pdf_url: str = Field(description="Link that opens the PDF at the cited page")


class AskResponse(BaseModel):
    """Answer with its cited sources and timings."""

    question: str
    quote: str | None
    rewritten_question: str | None = Field(
        description="Standalone version of a follow-up question, if it was rewritten"
    )
    answer: str
    abstained: bool
    abstain_reason: str | None
    truncated: bool
    sources: list[SourceOut] = Field(description="Chunks cited in the answer, by number")
    retrieved: list[SourceOut] = Field(description="All chunks given to the LLM")
    invalid_citations: list[int]
    timings: dict[str, float]


class HealthResponse(BaseModel):
    """Status of the components the API depends on."""

    status: str = Field(description="ok, degraded (LLM unreachable), loading or error")
    config: str
    llm_model: str
    llm_reachable: bool
    detail: str | None = Field(default=None, description="Why the pipeline failed to load")


class CheckOut(BaseModel):
    """One setup check (see ``rag_assistant.diagnostics``)."""

    key: str
    title: str
    status: str = Field(description="ok, warn or fail")
    detail: str
    fix: str | None = Field(description="Command or action that fixes the problem")


class DiagnosticsResponse(BaseModel):
    """All setup checks, in the order the setup steps are done."""

    status: str = Field(description="Worst status of all checks: ok, warn or fail")
    config: str
    checks: list[CheckOut]


def pipeline_check(state: "AppState") -> Check:
    """Whether the models of the running server are loaded."""
    title = "Modellerin yüklenmesi"
    if state.load_error:
        return Check(
            "pipeline",
            title,
            "fail",
            f"Yüklenemedi: {state.load_error}",
            "Yukarıdaki hataları giderip sunucuyu yeniden başlatın (uvicorn app.api:app)",
        )
    if state.pipeline is None:
        return Check("pipeline", title, "warn", "Yükleniyor (ilk açılışta birkaç dakika sürebilir)")
    return Check("pipeline", title, "ok", f"Hazır (yapılandırma: {state.config_name})")


# --- application ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UiTexts:
    """Texts of the web UI that depend on the document collection (``ui`` section of a config).

    The defaults describe the ÖSYM guides; a config for other documents (e.g.
    configs/meb_biology.yaml) overrides any of them.
    """

    title: str = "ÖSYM Doküman Asistanı"
    brand: str = "ÖSYM Kılavuz Asistanı"
    heading: str = "ÖSYM kılavuzlarına soru sor"
    intro: str = (
        "Cevaplar yalnızca kılavuzlardan üretilir ve her bilgi kaynağına bağlanır. "
        "Cevap kılavuzlarda yoksa bunu açıkça söyler."
    )
    examples: tuple[str, ...] = (
        "ALES eşit ağırlık puanında sözel testin ağırlığı kaç?",
        "YKS'ye kimler başvurabilir?",
        "Sınava giriş belgemi kaybedersem ne yapmalıyım?",
        "Ortaöğretim başarı puanı nasıl hesaplanır?",
    )

    @classmethod
    def from_config(cls, section: dict | None) -> "UiTexts":
        """Defaults overridden by the keys of a config's ``ui`` section (unknown keys fail)."""
        section = dict(section or {})
        unknown = set(section) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown ui keys: {sorted(unknown)}")
        if "examples" in section:
            section["examples"] = tuple(section["examples"])
        return cls(**section)


def render_page(page: str, ui: UiTexts, config_name: str) -> str:
    """Fill the ``{{...}}`` placeholders of index.html (HTML-escaped)."""
    examples = "\n".join(
        f'            <button type="button" class="example">{html.escape(e)}</button>'
        for e in ui.examples
    )
    values = {
        "title": html.escape(ui.title),
        "brand": html.escape(ui.brand),
        "heading": html.escape(ui.heading),
        "intro": html.escape(ui.intro),
        "examples": examples,
        "config": html.escape(config_name),
    }
    for key, value in values.items():
        page = page.replace("{{" + key + "}}", value)
    return page


@dataclass
class AppState:
    """Objects shared by all requests.

    ``pipeline`` is None while ``loader`` builds it in the background (see ``create_app``).
    """

    pipeline: RAGPipeline | None
    config_name: str
    raw_dir: Path
    pdf_files: set[str]
    llm_host: str
    llm_model: str
    lock: threading.Lock
    # Statistics view: read from these at request time (paths relative to the project root).
    config_path: Path = Path(DEFAULT_CONFIG)
    results_dir: Path = Path("results")
    eval_set: Path = Path("data/eval/questions.yaml")
    drafts_dir: Path = Path("data/eval/drafts")
    loader: Callable[[], RAGPipeline] | None = None
    load_error: str | None = None
    # Setup checks of /api/diagnostics; tests replace them.
    diagnose: Callable[[], list[Check]] = lambda: []
    ui: UiTexts = field(default_factory=UiTexts)


def _source_out(number: int, result: SearchResult) -> SourceOut:
    chunk = result.chunk
    return SourceOut(
        number=number,
        title=chunk.title,
        source=chunk.source,
        page=chunk.page,
        section=chunk.section,
        section_title=chunk.section_title,
        score=round(result.score, 4),
        text=chunk.text,
        pdf_url=f"/pdf/{chunk.source}#page={chunk.page}",
    )


def to_response(answer: Answer) -> AskResponse:
    """Convert a pipeline answer into the API response."""
    return AskResponse(
        question=answer.question,
        quote=answer.quote,
        rewritten_question=answer.rewritten_question,
        answer=answer.text,
        abstained=answer.abstained,
        abstain_reason=answer.abstain_reason,
        truncated=bool(answer.llm and answer.llm.truncated),
        sources=[
            _source_out(c.number, c.result)
            for c in sorted(answer.citations, key=lambda c: c.number)
        ],
        retrieved=[_source_out(i, r) for i, r in enumerate(answer.retrieved, start=1)],
        invalid_citations=answer.invalid_citations,
        timings={k: round(v, 3) for k, v in answer.timings.items()},
    )


def load_state(config_path: str) -> AppState:
    """Collect what the endpoints need from the config; the pipeline is built later.

    Reading the config takes milliseconds, loading the models ~30 s: the server starts without
    the pipeline and ``loader`` builds it in a background thread.
    """
    config = PipelineConfig(config_path)
    paths, generation = config["paths"], config["generation"]
    return AppState(
        pipeline=None,
        loader=lambda: build_rag_from_config(config),
        config_name=config.name,
        raw_dir=Path(paths["raw_dir"]),
        pdf_files=set(load_sources(Path(paths["sources_file"]))),
        llm_host=generation["host"],
        llm_model=generation["model"],
        lock=threading.Lock(),
        config_path=config.path,
        diagnose=lambda: run_checks(config_path),
        ui=UiTexts.from_config(config.data.get("ui")),
    )


_ASSET = re.compile(r'(/static/[\w.-]+\.(?:css|js))"')


def versioned_assets(html: str) -> str:
    """Append ``?v=<modification time>`` to the CSS/JS URLs of a page.

    A changed file gets a new URL, so no browser can combine a new page with an old cached
    stylesheet or script.
    """

    def version(match: re.Match) -> str:
        path = STATIC_DIR / match.group(1).removeprefix("/static/")
        stamp = int(path.stat().st_mtime) if path.is_file() else 0
        return f'{match.group(1)}?v={stamp}"'

    return _ASSET.sub(version, html)


def _load_pipeline(state: AppState) -> None:
    """Build the pipeline (runs in a background thread)."""
    try:
        state.pipeline = state.loader()
        logger.info("Ready: config '%s'", state.config_name)
    except Exception as exc:  # shown in /api/health instead of killing the thread silently
        logger.exception("Could not load the pipeline")
        state.load_error = f"{type(exc).__name__}: {exc}"


def create_app(state_factory: Callable[[], AppState] | None = None) -> FastAPI:
    """Create the FastAPI app.

    Args:
        state_factory: Builds the shared state at startup; tests pass a fake one.
            Defaults to loading the config named by the RAG_CONFIG environment variable.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Load the models once, not on every request, and in the background: the UI, the
        # statistics view and the PDFs are available at once; /api/ask waits for the models.
        setup_logging()
        factory = state_factory or (
            lambda: load_state(os.environ.get("RAG_CONFIG", DEFAULT_CONFIG))
        )
        state = app.state.rag = factory()
        if state.pipeline is None and state.loader is not None:
            logger.info("Loading config '%s' in the background ...", state.config_name)
            threading.Thread(target=_load_pipeline, args=(state,), daemon=True).start()
        yield

    app = FastAPI(title="Turkish RAG Document Assistant", version="0.1.0", lifespan=lifespan)

    @app.get("/api/health")
    def health(request: Request) -> HealthResponse:
        """Report whether the pipeline is loaded and the LLM server is reachable."""
        state: AppState = request.app.state.rag
        try:
            reachable = httpx.get(f"{state.llm_host}/api/version", timeout=2).is_success
        except httpx.HTTPError:
            reachable = False
        if state.load_error:
            status = "error"
        elif state.pipeline is None:
            status = "loading"
        else:
            status = "ok" if reachable else "degraded"
        return HealthResponse(
            status=status,
            config=state.config_name,
            llm_model=state.llm_model,
            llm_reachable=reachable,
            detail=state.load_error,
        )

    @app.get("/api/diagnostics")
    def diagnostics(request: Request) -> DiagnosticsResponse:
        """Setup checks with the command that fixes each problem (system status panel)."""
        state: AppState = request.app.state.rag
        checks = [*state.diagnose(), pipeline_check(state)]
        return DiagnosticsResponse(
            status=overall_status(checks),
            config=state.config_name,
            checks=[CheckOut(**c.to_dict()) for c in checks],
        )

    @app.post("/api/ask")
    def ask(body: AskRequest, request: Request) -> AskResponse:
        """Answer a question with cited sources, or abstain."""
        state: AppState = request.app.state.rag
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Soru boş olamaz.")
        if state.load_error:
            raise HTTPException(status_code=500, detail=f"Model yüklenemedi: {state.load_error}")
        if state.pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="Modeller yükleniyor, birkaç saniye sonra tekrar deneyin.",
                headers={"Retry-After": "5"},
            )
        # One request at a time: the models share a single GPU.
        with state.lock:
            try:
                history = [Turn(t.question, t.answer) for t in body.history]
                quote = body.quote.strip() if body.quote and body.quote.strip() else None
                answer = state.pipeline.answer(question, history, quote)
            except RuntimeError as exc:
                logger.error("LLM error: %s", exc)
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return to_response(answer)

    @app.get("/api/stats")
    def stats(request: Request) -> dict:
        """Experiment results for the statistics view, read from results/ now."""
        state: AppState = request.app.state.rag
        return collect_dashboard(
            state.results_dir, state.eval_set, state.drafts_dir, state.config_path
        )

    @app.get("/api/stats/run")
    def stats_run(run: str, request: Request) -> list[dict]:
        """Per-question records of one run (id = its path below results/)."""
        state: AppState = request.app.state.rag
        try:
            return read_per_question(state.results_dir, run)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Çalıştırma bulunamadı.") from exc

    @app.get("/pdf/{filename}", include_in_schema=False)
    def pdf(filename: str, request: Request) -> FileResponse:
        """Serve a source PDF; only files listed in the config's sources file are allowed."""
        state: AppState = request.app.state.rag
        path = state.raw_dir / filename
        if filename not in state.pdf_files or not path.is_file():
            raise HTTPException(status_code=404, detail="PDF bulunamadı.")
        # "inline" + filename: the browser shows the PDF instead of downloading it.
        return FileResponse(
            path, media_type="application/pdf", filename=filename, content_disposition_type="inline"
        )

    @app.get("/", include_in_schema=False)
    def index(request: Request) -> HTMLResponse:
        """Serve the web UI: config texts filled in, versioned asset URLs."""
        state: AppState = request.app.state.rag
        page = STATIC_DIR / "index.html"
        if not page.is_file():
            raise HTTPException(status_code=404, detail="UI not built yet; see /docs.")
        text = render_page(page.read_text(encoding="utf-8"), state.ui, state.config_name)
        return HTMLResponse(versioned_assets(text), headers={"Cache-Control": "no-cache"})

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        """The page declares an inline SVG icon; answer browsers that still ask for this."""
        return Response(status_code=204)

    @app.middleware("http")
    async def revalidate_static(request: Request, call_next):
        # Without Cache-Control browsers reuse old static files by heuristic freshness: a new
        # index.html was shown with a stale style.css. no-cache = always revalidate (ETag, 304).
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
