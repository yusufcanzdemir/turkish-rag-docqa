"""Setup checks: is everything the assistant needs installed, downloaded and built?

Used by ``scripts/doctor.py`` (command line) and ``/api/diagnostics`` (the UI's system status
panel). Every failed check says what is wrong and which command fixes it, so that the system can
be set up on a new machine without reading the code. Messages are Turkish, like the UI.

The checks only read: they never download models or build files themselves.
"""

import hashlib
import importlib.metadata
import platform
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import httpx

from rag_assistant.ingestion.sources import load_sources
from rag_assistant.pipeline import PipelineConfig, index_signature

OK, WARN, FAIL = "ok", "warn", "fail"
_SEVERITY = {OK: 0, WARN: 1, FAIL: 2}
MIN_PYTHON = (3, 11)


@dataclass(frozen=True)
class Check:
    """Result of one setup check.

    Attributes:
        key: Stable identifier, e.g. "ollama".
        title: Short name shown in the UI.
        status: "ok", "warn" (works, but not as intended) or "fail" (blocks answering).
        detail: What was found.
        fix: Command or action that fixes the problem; None if nothing is to be done.
    """

    key: str
    title: str
    status: str
    detail: str
    fix: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        """JSON-friendly form."""
        return asdict(self)


def overall_status(checks: list[Check]) -> str:
    """The worst status of all checks."""
    return max((c.status for c in checks), key=_SEVERITY.__getitem__, default=OK)


# --- individual checks ---------------------------------------------------------------------


def check_python() -> Check:
    """Python version (3.11+ is required)."""
    version = platform.python_version()
    if sys.version_info[:2] >= MIN_PYTHON:
        return Check("python", "Python", OK, f"Python {version}")
    return Check(
        "python",
        "Python",
        FAIL,
        f"Python {version}; en az 3.11 gerekli",
        "Python 3.11 kurup sanal ortamı yeniden oluşturun (README: Setup)",
    )


def check_packages(requirements: Path = Path("requirements.txt")) -> Check:
    """Installed versions of the pinned packages in requirements.txt."""
    if not requirements.is_file():
        return Check("packages", "Python paketleri", WARN, f"{requirements} bulunamadı")
    missing, different = [], []
    from packaging.requirements import Requirement

    for line in requirements.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        requirement = Requirement(line)
        if requirement.marker and not requirement.marker.evaluate():
            continue  # platform-specific requirement that does not apply here
        pins = [s.version for s in requirement.specifier if s.operator == "=="]
        if not pins:
            continue
        name, pinned = requirement.name, pins[0]
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
            continue
        if installed.split("+", 1)[0] != pinned:
            different.append(f"{name} {installed} (beklenen {pinned})")
    fix = "pip install -r requirements.txt"
    if missing:
        return Check("packages", "Python paketleri", FAIL, "Eksik: " + ", ".join(missing), fix)
    if different:
        detail = "Farklı sürüm: " + ", ".join(different)
        return Check("packages", "Python paketleri", WARN, detail, fix)
    return Check("packages", "Python paketleri", OK, "requirements.txt ile uyumlu")


def check_device() -> Check:
    """Device the embedding and re-ranking models will run on."""
    from rag_assistant.utils.device import resolve_device

    device = resolve_device("auto")
    if device == "cuda":
        import torch

        return Check("device", "Hesaplama cihazı", OK, f"CUDA: {torch.cuda.get_device_name(0)}")
    if device == "mps":
        return Check("device", "Hesaplama cihazı", OK, "Apple GPU (MPS)")
    return Check(
        "device",
        "Hesaplama cihazı",
        WARN,
        "GPU bulunamadı; modeller CPU'da çalışır (indeks oluşturma ve cevaplar daha yavaş)",
    )


def check_ollama(host: str, model: str) -> Check:
    """The Ollama server is running and the configured LLM is downloaded."""
    try:
        response = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=3)
        response.raise_for_status()
    except httpx.HTTPError:
        return Check(
            "ollama",
            "Ollama (dil modeli)",
            FAIL,
            f"Ollama sunucusuna ulaşılamıyor ({host})",
            "Ollama'yı kurup başlatın: https://ollama.com/download, ardından: ollama serve",
        )
    names = {m.get("name", "") for m in response.json().get("models", [])}
    names |= {n.removesuffix(":latest") for n in names}
    if model not in names:
        return Check(
            "ollama",
            "Ollama (dil modeli)",
            FAIL,
            f"Ollama çalışıyor ama '{model}' modeli indirilmemiş",
            f"ollama pull {model}",
        )
    return Check("ollama", "Ollama (dil modeli)", OK, f"{model} hazır")


@lru_cache(maxsize=32)
def _file_sha256(path: str, size: int, mtime_ns: int) -> str:
    # Keyed by size and modification time: a file is hashed again only after it changed.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_pdfs(raw_dir: Path, sources_file: Path) -> Check:
    """All source PDFs are in ``raw_dir`` and are the versions the evaluation set refers to."""
    sources = load_sources(sources_file)
    missing, changed = [], []
    for name, info in sources.items():
        path = raw_dir / name
        if not path.is_file():
            missing.append(name)
            continue
        stat = path.stat()
        if info.sha256 and _file_sha256(str(path), stat.st_size, stat.st_mtime_ns) != info.sha256:
            changed.append(name)
    if missing:
        return Check(
            "pdfs",
            "Kaynak PDF'ler",
            FAIL,
            f"{len(missing)}/{len(sources)} PDF eksik: " + ", ".join(missing),
            f"PDF'leri data/README.md'deki bağlantılardan indirip {raw_dir}/ klasörüne koyun",
        )
    if changed:
        return Check(
            "pdfs",
            "Kaynak PDF'ler",
            WARN,
            "Farklı sürüm (SHA-256 tutmuyor): "
            + ", ".join(changed)
            + ". Sistem çalışır, ama değerlendirme setindeki sayfa numaraları kayabilir.",
            "data/README.md'deki SHA-256 tablosuyla aynı dosyaları kullanın",
        )
    return Check("pdfs", "Kaynak PDF'ler", OK, f"{len(sources)} PDF mevcut ve doğrulandı")


def check_pages(config: PipelineConfig, config_arg: str) -> Check:
    """Text extracted from the PDFs (``scripts/ingest.py``)."""
    pages = sorted(config.pages_dir.glob("*.jsonl"))
    if not pages:
        return Check(
            "pages",
            "PDF metinleri",
            FAIL,
            f"{config.pages_dir}/ içinde çıkarılmış metin yok",
            f"python scripts/ingest.py --config {config_arg}",
        )
    return Check("pages", "PDF metinleri", OK, f"{len(pages)} belge işlenmiş")


def check_chunks(config: PipelineConfig, config_arg: str) -> Check:
    """Chunks file of the config (``scripts/build_chunks.py``)."""
    fix = f"python scripts/build_chunks.py --config {config_arg}"
    try:
        path = config.chunks_path
    except RuntimeError:  # no processed pages yet
        return Check("chunks", "Parçalar (chunk)", FAIL, "Önce PDF metinleri çıkarılmalı", fix)
    if not path.is_file():
        return Check("chunks", "Parçalar (chunk)", FAIL, f"{path.name} oluşturulmamış", fix)
    with path.open(encoding="utf-8") as f:
        count = sum(1 for _ in f)
    return Check("chunks", "Parçalar (chunk)", OK, f"{count} parça ({path.name})")


def check_index(config: PipelineConfig, config_arg: str) -> Check:
    """Vector index of the config exists and matches its settings (``scripts/build_index.py``)."""
    fix = f"python scripts/build_index.py --config {config_arg}"
    store_dir = Path(config["vectorstore"]["path"])
    try:
        signature = index_signature(config)
    except RuntimeError:
        return Check("index", "Vektör indeksi", FAIL, "Önce parçalar oluşturulmalı", fix)
    if not store_dir.is_dir():
        return Check("index", "Vektör indeksi", FAIL, f"{store_dir}/ bulunamadı", fix)
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(
        path=str(store_dir), settings=Settings(anonymized_telemetry=False)
    )
    names = {c if isinstance(c, str) else c.name for c in client.list_collections()}
    if config.index_name not in names:
        return Check("index", "Vektör indeksi", FAIL, "Bu yapılandırmanın indeksi yok", fix)
    collection = client.get_collection(config.index_name)
    if collection.count() == 0:
        return Check("index", "Vektör indeksi", FAIL, "İndeks boş", fix)
    if dict(collection.metadata or {}) != signature:
        return Check("index", "Vektör indeksi", FAIL, "İndeks farklı ayarlarla oluşturulmuş", fix)
    return Check("index", "Vektör indeksi", OK, f"{collection.count()} parça indeksli")


def _cached(repo: str, revision: str | None) -> bool:
    from huggingface_hub import try_to_load_from_cache

    def has(name: str) -> bool:
        return isinstance(try_to_load_from_cache(repo, name, revision=revision), str)

    return has("config.json") and (has("model.safetensors") or has("pytorch_model.bin"))


def check_hf_models(config: PipelineConfig) -> Check:
    """Embedding and re-ranking models are in the local Hugging Face cache."""
    models = [(config["embedding"]["model_name"], config["embedding"].get("revision"))]
    reranking = config.data.get("reranking") or {}
    if reranking.get("enabled"):
        models.append((reranking["model_name"], reranking.get("revision")))
    missing = [name for name, revision in models if not _cached(name, revision)]
    if missing:
        return Check(
            "hf_models",
            "Embedding / reranker modelleri",
            WARN,
            "Henüz indirilmemiş: " + ", ".join(missing),
            "İlk çalıştırmada Hugging Face'ten otomatik indirilir (internet gerekir, ~2-3 GB)",
        )
    return Check("hf_models", "Embedding / reranker modelleri", OK, ", ".join(n for n, _ in models))


# --- all checks ----------------------------------------------------------------------------


def _guarded(key: str, title: str, check: Callable[[], Check]) -> Check:
    """Run a check; an unexpected error becomes a failed check instead of a crash."""
    try:
        return check()
    except Exception as exc:  # a broken check must not hide the others
        return Check(key, title, FAIL, f"Kontrol hata verdi: {type(exc).__name__}: {exc}")


def run_checks(config_path: str | Path) -> list[Check]:
    """Run every setup check for a config, in the order the setup steps are done."""
    config = PipelineConfig(config_path)
    arg = Path(config_path).as_posix()
    paths, generation = config["paths"], config["generation"]
    steps: list[tuple[str, str, Callable[[], Check]]] = [
        ("python", "Python", check_python),
        ("packages", "Python paketleri", check_packages),
        ("device", "Hesaplama cihazı", check_device),
        ("ollama", "Ollama (dil modeli)", lambda: _check_llm(generation)),
        (
            "pdfs",
            "Kaynak PDF'ler",
            lambda: check_pdfs(Path(paths["raw_dir"]), Path(paths["sources_file"])),
        ),
        ("pages", "PDF metinleri", lambda: check_pages(config, arg)),
        ("chunks", "Parçalar (chunk)", lambda: check_chunks(config, arg)),
        ("index", "Vektör indeksi", lambda: check_index(config, arg)),
        ("hf_models", "Embedding / reranker modelleri", lambda: check_hf_models(config)),
    ]
    return [_guarded(key, title, check) for key, title, check in steps]


def _check_llm(generation: dict) -> Check:
    if generation.get("backend", "ollama") != "ollama":
        backend = generation["backend"]
        return Check("ollama", "Dil modeli", OK, f"{backend}: {generation.get('model')}")
    return check_ollama(generation["host"], generation["model"])
