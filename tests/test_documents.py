"""Uploaded documents: validation, processing into a collection, listing and deletion."""

from pathlib import Path

import numpy as np
import pymupdf
import pytest
import yaml

from rag_assistant.documents import (
    DocumentStore,
    UploadError,
    guess_title,
    safe_filename,
)
from rag_assistant.pipeline import PipelineConfig, build_store_from_config, load_chunks

PARAGRAPH = (
    "Fotosentez, bitkilerin isik enerjisini kullanarak karbondioksit ve sudan glikoz "
    "uretmesidir. Bu olay kloroplastlarda gerceklesir ve oksijen aciga cikar. "
)


class FakeEmbedder:
    """Deterministic 8-dimensional vectors instead of E5 (no model download)."""

    dimension = 8

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        rng = np.random.default_rng(len(texts))
        return rng.random((len(texts), self.dimension), dtype=np.float32)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self.embed_passages(texts)


def make_pdf(pages: int = 2, text: str = PARAGRAPH * 4, title: str = "") -> bytes:
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), f"Bolum {i + 1}\n{text}")
    doc.set_metadata({"title": title})
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def store(tmp_path: Path) -> DocumentStore:
    base = yaml.safe_load(Path("configs/meb_biology.yaml").read_text(encoding="utf-8"))
    base["vectorstore"]["path"] = (tmp_path / "chroma").as_posix()
    config_file = tmp_path / "base.yaml"
    config_file.write_text(yaml.safe_dump(base, allow_unicode=True), encoding="utf-8")
    return DocumentStore(tmp_path / "uploads", PipelineConfig(config_file))


def test_safe_filename_and_title() -> None:
    assert safe_filename("Ders Notu (1) İçerik.pdf") == "ders-notu-1-icerik.pdf"
    assert safe_filename("ğüş.pdf") == "gus.pdf"
    assert safe_filename("???.pdf") == "belge.pdf"
    assert guess_title("Fotosentez Notları", "x.pdf") == "Fotosentez Notları"
    assert guess_title("Microsoft Word - notlar.docx", "biyo_notlar.pdf") == "biyo notlar"
    assert guess_title(None, "rapor.pdf") == "rapor"
    assert guess_title("2008", "ALES_Kilavuzu.pdf") == "ALES Kilavuzu"
    assert guess_title("12-3/A", "rapor.pdf") == "rapor"


def test_rejects_files_that_are_not_usable_pdfs(store: DocumentStore) -> None:
    with pytest.raises(UploadError, match="PDF değil"):
        store.create(b"hello", "a.pdf")
    with pytest.raises(UploadError, match="okunamadı"):
        store.create(b"%PDF-1.7 broken", "a.pdf")
    with pytest.raises(UploadError, match="çok uzun"):
        store.create(make_pdf(pages=301, text="x"), "long.pdf")


def test_upload_is_processed_into_its_own_collection(store: DocumentStore) -> None:
    doc = store.create(make_pdf(title="Fotosentez Notları"), "notlar.pdf")
    assert (doc.status, doc.pages, doc.title, doc.filename) == (
        "queued",
        2,
        "Fotosentez Notları",
        "notlar.pdf",
    )
    # The generated config points into the upload folder and uses the document prompt.
    config = PipelineConfig(store.config_path(doc.id))
    assert config["paths"]["raw_dir"].endswith(f"{doc.id}/raw")
    assert config["generation"]["system_prompt"] == "document"
    assert config.data["ui"]["title"] == "Fotosentez Notları"

    done = store.process(doc.id, FakeEmbedder())
    assert done.status == "ready", done.detail
    assert done.chunks and set(done.seconds) == {"extracting", "chunking", "indexing"}
    chunks = load_chunks(config.chunks_path)
    assert {c.page for c in chunks} == {1, 2}
    assert chunks[0].title == "Fotosentez Notları" and chunks[0].source == "notlar.pdf"
    assert build_store_from_config(config).count() == len(chunks)
    assert [d.id for d in store.list()] == [doc.id]


def test_same_file_is_not_processed_twice(store: DocumentStore) -> None:
    data = make_pdf()
    first = store.create(data, "a.pdf")
    store.process(first.id, FakeEmbedder())
    again = store.create(data, "copy.pdf")
    assert again.id == first.id and again.status == "ready"


def test_scanned_pdf_is_reported_not_indexed(store: DocumentStore) -> None:
    doc = store.create(make_pdf(pages=3, text="."), "scan.pdf")
    done = store.process(doc.id, FakeEmbedder())
    assert done.status == "error" and "taranmış" in done.detail


def test_delete_removes_files_and_collection(store: DocumentStore) -> None:
    doc = store.create(make_pdf(), "a.pdf")
    store.process(doc.id, FakeEmbedder())
    config = PipelineConfig(store.config_path(doc.id))
    collection = config.index_name
    client = build_store_from_config(config).client
    store.delete(doc.id)
    assert not store.folder(doc.id).exists()
    assert collection not in [c.name for c in client.list_collections()]
    with pytest.raises(KeyError):
        store.get(doc.id)


def test_interrupted_processing_is_marked_failed(store: DocumentStore) -> None:
    doc = store.create(make_pdf(), "a.pdf")
    store.recover()
    assert store.get(doc.id).status == "error"


def test_ids_are_validated_before_use_in_paths(store: DocumentStore) -> None:
    with pytest.raises(KeyError):
        store.folder("../../etc")


def test_gpu_out_of_memory_during_upload_gets_a_clear_message(store: DocumentStore) -> None:
    class OutOfMemoryError(RuntimeError):
        """Stands in for torch.OutOfMemoryError (matched by name)."""

    class FullGpuEmbedder(FakeEmbedder):
        def embed_passages(self, texts: list[str]) -> np.ndarray:
            raise OutOfMemoryError("CUDA out of memory. Tried to allocate 40.00 MiB.")

    doc = store.create(make_pdf(), "notlar.pdf")
    store.process(doc.id, FullGpuEmbedder())
    failed = store.get(doc.id)
    assert failed.status == "error"
    assert failed.detail.startswith("GPU belleği yetmedi")
