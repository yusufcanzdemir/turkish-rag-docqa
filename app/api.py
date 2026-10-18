"""HTTP API and web UI server for the question-answering assistant.

Run from the project root:
    uvicorn app.api:app --reload
Then open http://localhost:8000 (UI) or http://localhost:8000/docs (API explorer).
The config is chosen with the RAG_CONFIG environment variable
(default: rag_assistant.pipeline.DEFAULT_CONFIG).
"""

import logging
import os
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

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

    status: str
    config: str
    llm_model: str
    llm_reachable: bool


# --- application ---------------------------------------------------------------------------


@dataclass
class AppState:
    """Objects shared by all requests."""

    pipeline: RAGPipeline
    config_name: str
    raw_dir: Path
    pdf_files: set[str]
    llm_host: str
    llm_model: str
    lock: threading.Lock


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
    """Build the pipeline and collect what the endpoints need from the config."""
    config = PipelineConfig(config_path)
    paths, generation = config["paths"], config["generation"]
    return AppState(
        pipeline=build_rag_from_config(config),
        config_name=config.name,
        raw_dir=Path(paths["raw_dir"]),
        pdf_files=set(load_sources(Path(paths["sources_file"]))),
        llm_host=generation["host"],
        llm_model=generation["model"],
        lock=threading.Lock(),
    )


def create_app(state_factory: Callable[[], AppState] | None = None) -> FastAPI:
    """Create the FastAPI app.

    Args:
        state_factory: Builds the shared state at startup; tests pass a fake one.
            Defaults to loading the config named by the RAG_CONFIG environment variable.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Load the models once at startup, not on every request.
        setup_logging()
        factory = state_factory or (
            lambda: load_state(os.environ.get("RAG_CONFIG", DEFAULT_CONFIG))
        )
        app.state.rag = factory()
        logger.info("Ready: config '%s'", app.state.rag.config_name)
        yield

    app = FastAPI(title="Turkish RAG Document Assistant", version="0.1.0", lifespan=lifespan)

    @app.get("/api/health")
    def health(request: Request) -> HealthResponse:
        """Report whether the LLM server is reachable."""
        state: AppState = request.app.state.rag
        try:
            reachable = httpx.get(f"{state.llm_host}/api/version", timeout=2).is_success
        except httpx.HTTPError:
            reachable = False
        return HealthResponse(
            status="ok" if reachable else "degraded",
            config=state.config_name,
            llm_model=state.llm_model,
            llm_reachable=reachable,
        )

    @app.post("/api/ask")
    def ask(body: AskRequest, request: Request) -> AskResponse:
        """Answer a question with cited sources, or abstain."""
        state: AppState = request.app.state.rag
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Soru boş olamaz.")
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

    @app.get("/pdf/{filename}", include_in_schema=False)
    def pdf(filename: str, request: Request) -> FileResponse:
        """Serve a source PDF; only files listed in data/sources.yaml are allowed."""
        state: AppState = request.app.state.rag
        path = state.raw_dir / filename
        if filename not in state.pdf_files or not path.is_file():
            raise HTTPException(status_code=404, detail="PDF bulunamadı.")
        # "inline" + filename: the browser shows the PDF instead of downloading it.
        return FileResponse(
            path, media_type="application/pdf", filename=filename, content_disposition_type="inline"
        )

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        """Serve the web UI."""
        page = STATIC_DIR / "index.html"
        if not page.is_file():
            raise HTTPException(status_code=404, detail="UI not built yet; see /docs.")
        return FileResponse(page)

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
