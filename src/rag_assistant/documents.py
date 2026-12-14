"""PDFs uploaded in the web UI: each one becomes its own small, config-driven collection.

An upload gets a folder ``<root>/<id>/`` with

- ``raw/<name>.pdf`` and ``sources.yaml`` (title),
- ``config.yaml``: the server's config with the data paths pointing into the folder, the
  ``document`` prompt and UI texts; the same file works with the command-line scripts
  (``python scripts/ask.py --config data/uploads/<id>/config.yaml``),
- ``processed/`` (pages, chunks) and ``meta.json`` (status shown in the UI).

Processing runs the normal stages (ingest -> chunks -> index) with the models the server has
already loaded; its own Chroma collection keeps the main index unchanged.
"""

import copy
import hashlib
import json
import logging
import re
import shutil
import threading
import time
import unicodedata
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from rag_assistant.embedding.base import Embedder
from rag_assistant.ingestion.run import ingest_all
from rag_assistant.pipeline import PipelineConfig, build_chunks, build_index
from rag_assistant.utils.gpu import GPU_MEMORY_MESSAGE, free_gpu_memory, is_gpu_out_of_memory

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_PAGES = 300
# Below this many characters per page on average the PDF is most likely scanned images.
MIN_CHARS_PER_PAGE = 200
# Stages in processing order, as shown in the UI.
STAGES = ("queued", "extracting", "chunking", "indexing", "ready")
_ID = re.compile(r"[0-9a-f]{12}")


class UploadError(ValueError):
    """The uploaded file cannot be used (message is shown to the user, in Turkish)."""


@dataclass
class UploadedDocument:
    """One uploaded PDF and its processing state (``meta.json``)."""

    id: str
    title: str
    filename: str
    size: int
    pages: int
    created: float
    status: str = "queued"
    detail: str | None = None
    chunks: int | None = None
    seconds: dict[str, float] = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        """Whether questions can be asked."""
        return self.status == "ready"

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        return asdict(self)


def safe_filename(name: str) -> str:
    """ASCII file name for an uploaded PDF ("Ders Notu (1).pdf" -> "ders-notu-1.pdf")."""
    stem = Path(name).stem
    ascii_stem = unicodedata.normalize("NFKD", stem.translate(str.maketrans("ıİ", "iI")))
    ascii_stem = ascii_stem.encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_stem.lower()).strip("-")[:60]
    return f"{slug or 'belge'}.pdf"


def guess_title(metadata_title: str | None, filename: str) -> str:
    """The PDF's own title if it looks like one, else the file name without extension.

    Metadata titles are often junk ("2008", "Untitled", "Microsoft Word - x.docx"),
    so a title is only used if it has at least four letters and is not a known
    placeholder or a file name.
    """
    title = (metadata_title or "").strip()
    generic = re.match(r"(?i)^(untitled|microsoft word|document|belge\d*$)", title)
    letters = sum(ch.isalpha() for ch in title)
    if letters >= 4 and not generic and not title.lower().endswith((".pdf", ".doc", ".docx")):
        return title[:150]
    stem = Path(filename).stem.replace("_", " ").strip()
    return stem[:150] or "Yüklenen belge"


def inspect_pdf(data: bytes) -> tuple[int, str | None]:
    """Page count and metadata title of a PDF given as bytes.

    Raises:
        UploadError: If the bytes are not a readable PDF.
    """
    import pymupdf

    if not data.startswith(b"%PDF-"):
        raise UploadError("Dosya bir PDF değil.")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise UploadError("PDF parola korumalı.")
            return doc.page_count, (doc.metadata or {}).get("title")
    except UploadError:
        raise
    except Exception as exc:  # pymupdf raises several types for broken files
        raise UploadError("PDF okunamadı (dosya bozuk olabilir).") from exc


class DocumentStore:
    """Uploaded documents on disk and their processing.

    Args:
        root: Folder of the uploads (``data/uploads``).
        base_config: The server's config; uploads copy its settings.
    """

    def __init__(self, root: Path, base_config: PipelineConfig) -> None:
        """Remember where uploads live; nothing is read yet."""
        self.root = Path(root)
        self.base_config = base_config
        self._lock = threading.Lock()  # meta.json writes and the in-memory list

    # --- paths and config ------------------------------------------------------------------

    def folder(self, doc_id: str) -> Path:
        """Folder of an upload (the id is validated: it is used in a path)."""
        if not _ID.fullmatch(doc_id):
            raise KeyError(doc_id)
        return self.root / doc_id

    def config_path(self, doc_id: str) -> Path:
        """``config.yaml`` of an upload."""
        return self.folder(doc_id) / "config.yaml"

    def pdf_path(self, doc: UploadedDocument) -> Path:
        """The stored PDF."""
        return self.folder(doc.id) / "raw" / doc.filename

    def _write_config(self, doc: UploadedDocument) -> None:
        folder = self.folder(doc.id)
        data = copy.deepcopy(self.base_config.data)
        data["paths"] = {
            "raw_dir": (folder / "raw").as_posix(),
            "processed_dir": (folder / "processed").as_posix(),
            "sources_file": (folder / "sources.yaml").as_posix(),
        }
        # Generic documents: real compounds may end a line ("e-devlet"), so no dehyphenation.
        data["ingestion"]["dehyphenate"] = False
        data["generation"]["system_prompt"] = "document"
        data["ui"] = {
            "title": doc.title,
            "brand": doc.title,
            "heading": f"“{doc.title}” belgesine soru sor",
            "intro": (
                "Cevaplar yalnızca yüklediğin belgeden üretilir ve her bilgi kaynak sayfasına "
                "bağlanır. Cevap belgede yoksa bunu açıkça söyler."
            ),
            "examples": [],
        }
        header = (
            f"# Generated for the uploaded PDF '{doc.filename}' from {self.base_config.path}.\n"
            "# Usable with the scripts, e.g. python scripts/ask.py --config <this file>\n"
        )
        text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
        self.config_path(doc.id).write_text(header + text, encoding="utf-8")
        sources = {doc.filename: {"title": doc.title, "year": None}}
        (folder / "sources.yaml").write_text(
            yaml.safe_dump(sources, allow_unicode=True), encoding="utf-8"
        )

    def _save(self, doc: UploadedDocument) -> None:
        with self._lock:
            path = self.folder(doc.id) / "meta.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(doc.to_dict(), ensure_ascii=False, indent=2), "utf-8")
            tmp.replace(path)

    # --- listing ---------------------------------------------------------------------------

    def get(self, doc_id: str) -> UploadedDocument:
        """Read one upload's state.

        Raises:
            KeyError: If there is no such upload.
        """
        path = self.folder(doc_id) / "meta.json"
        if not path.is_file():
            raise KeyError(doc_id)
        return UploadedDocument(**json.loads(path.read_text(encoding="utf-8")))

    def list(self) -> list[UploadedDocument]:
        """All uploads, newest first."""
        if not self.root.is_dir():
            return []
        docs = []
        for folder in self.root.iterdir():
            try:
                docs.append(self.get(folder.name))
            except (KeyError, ValueError, TypeError, json.JSONDecodeError):
                continue
        return sorted(docs, key=lambda d: d.created, reverse=True)

    def mark_failed(self, doc_id: str, detail: str) -> None:
        """Set an upload's state to ``error`` with a message for the user."""
        self._save(replace(self.get(doc_id), status="error", detail=detail))

    def recover(self) -> None:
        """Mark uploads that were being processed when the server stopped as failed."""
        for doc in self.list():
            if doc.status not in ("ready", "error"):
                self._save(replace(doc, status="error", detail="Sunucu işlem sırasında kapandı."))

    # --- creating, processing, deleting ----------------------------------------------------

    def create(self, data: bytes, original_name: str) -> UploadedDocument:
        """Validate and store an uploaded PDF; processing is started separately.

        The id is derived from the content, so uploading the same file again returns the
        existing document instead of processing it twice.

        Raises:
            UploadError: If the file is too large, not a PDF, encrypted or too long.
        """
        if len(data) > MAX_UPLOAD_BYTES:
            raise UploadError(f"Dosya çok büyük (en fazla {MAX_UPLOAD_BYTES // 2**20} MB).")
        pages, metadata_title = inspect_pdf(data)
        if pages == 0:
            raise UploadError("PDF'te sayfa yok.")
        if pages > MAX_PAGES:
            raise UploadError(f"PDF çok uzun: {pages} sayfa (en fazla {MAX_PAGES}).")
        doc_id = hashlib.sha256(data).hexdigest()[:12]
        try:
            existing = self.get(doc_id)
            if existing.status != "error":
                return existing
            self.delete(doc_id)  # a failed earlier attempt: start over
        except KeyError:
            pass
        doc = UploadedDocument(
            id=doc_id,
            title=guess_title(metadata_title, original_name),
            filename=safe_filename(original_name),
            size=len(data),
            pages=pages,
            created=time.time(),
        )
        (self.folder(doc_id) / "raw").mkdir(parents=True, exist_ok=True)
        self.pdf_path(doc).write_bytes(data)
        self._write_config(doc)
        self._save(doc)
        logger.info("Upload %s: '%s' (%d pages)", doc.id, doc.title, pages)
        return doc

    def process(
        self,
        doc_id: str,
        embedder: Embedder,
        index_lock: AbstractContextManager[Any] | None = None,
    ) -> UploadedDocument:
        """Run ingest -> chunks -> index for an upload, saving the state after each stage.

        Args:
            doc_id: The upload.
            embedder: Already loaded embedder with the config's settings.
            index_lock: Held while embedding (the server's GPU lock), if given.

        Returns:
            The final state (``ready`` or ``error``); errors are not raised.
        """
        doc = self.get(doc_id)
        config = PipelineConfig(self.config_path(doc_id))

        def stage(name: str, work: Callable[[], Any]) -> Any:
            nonlocal doc
            doc = replace(doc, status=name, detail=None)
            self._save(doc)
            start = time.perf_counter()
            result = work()
            doc.seconds[name] = round(time.perf_counter() - start, 2)
            return result

        try:
            reports = stage("extracting", lambda: ingest_all(config.data))
            chars = sum(r.chars for r in reports)
            if not reports or chars / max(doc.pages, 1) < MIN_CHARS_PER_PAGE:
                raise UploadError(
                    "PDF'te okunabilir metin yok gibi görünüyor (taranmış sayfa olabilir). "
                    "Bu sürüm OCR yapmıyor; metin seçilebilen bir PDF yükleyin."
                )
            chunks = stage("chunking", lambda: build_chunks(config))
            if not chunks:
                raise UploadError("PDF'ten soru sorulabilecek metin parçası çıkmadı.")

            def index() -> None:
                if index_lock is None:
                    build_index(config, embedder=embedder)
                    return
                with index_lock:
                    build_index(config, embedder=embedder)

            stage("indexing", index)
            doc = replace(doc, status="ready", chunks=len(chunks))
            logger.info("Upload %s ready: %d chunks, %s", doc.id, len(chunks), doc.seconds)
        except UploadError as exc:
            doc = replace(doc, status="error", detail=str(exc))
        except Exception as exc:  # shown in the UI; the server keeps running
            logger.exception("Processing upload %s failed", doc_id)
            if is_gpu_out_of_memory(exc):
                free_gpu_memory()
                detail = GPU_MEMORY_MESSAGE
            else:
                detail = f"İşlenemedi: {type(exc).__name__}: {exc}"
            doc = replace(doc, status="error", detail=detail)
        self._save(doc)
        return doc

    def delete(self, doc_id: str) -> None:
        """Remove an upload's files and its vector collection.

        Raises:
            KeyError: If there is no such upload.
        """
        folder = self.folder(doc_id)
        if not folder.is_dir():
            raise KeyError(doc_id)
        try:
            config = PipelineConfig(self.config_path(doc_id))
            from rag_assistant.pipeline import build_store_from_config

            build_store_from_config(config).drop()
        except (OSError, RuntimeError, KeyError, ValueError) as exc:
            logger.warning("Upload %s: collection not removed (%s)", doc_id, exc)
        shutil.rmtree(folder)
        logger.info("Upload %s deleted", doc_id)
