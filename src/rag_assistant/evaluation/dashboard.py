"""Collect experiment results from disk for the statistics view of the web UI.

Everything is read from the files at request time, so a new run in ``results/`` shows up on the
next page refresh; nothing is copied or cached in the UI. Missing or malformed files are skipped
(an unfinished run has no ``summary.json`` yet).

Layout read here (written by the evaluation scripts):
- ``results/**/<ts>_<config>_retrieval|answers/``: ``summary.json``, ``run_info.json``,
  ``per_question.jsonl``, ``judge_<name>_summary.json``, ``review_summary.json``,
  ``threshold_sweep.json``; also inside ``results/matrix/*/runs/``.
- ``results/matrix/<ts>_<name>/summary.csv``: one row per combination.
- ``results/comparisons/*_gate_signals/gate_signals.json``: abstention signal AUCs.
- ``results/final/report_spec.yaml``: the labelled runs of the project story.
- ``data/eval/questions.yaml`` and ``data/eval/drafts/batch*.yaml``: the question set.
"""

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from rag_assistant.pipeline import PipelineConfig

# "<YYYYmmdd-HHMMSS>_<config>_<kind>"
_RUN_DIR = re.compile(r"^(\d{8}-\d{6})_(.+)_(retrieval|answers)$")
_PER_QUESTION_FIELDS = (
    "id",
    "type",
    "answerable",
    "question",
    "rank",
    "top_score",
    "abstained",
    "abstain_reason",
    "strict_correct",
)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_yaml(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None


def _judge_summary(data: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "correctness",
        "semantic_accuracy_all",
        "hallucination_rate",
        "answers_with_hallucination",
        "citation_faithfulness",
        "answers_judged",
    )
    return {k: data.get(k) for k in keys}


def read_run(path: Path, results_dir: Path) -> dict[str, Any] | None:
    """Summarise one run folder, or None if it is not a finished run."""
    match = _RUN_DIR.match(path.name)
    summary = _read_json(path / "summary.json")
    if not match or not isinstance(summary, dict):
        return None
    timestamp, config, kind = match.groups()
    info = _read_json(path / "run_info.json") or {}
    run_extra = info.get("run", {})
    relative = path.relative_to(results_dir)
    group = relative.parts[1] if relative.parts[0] == "matrix" else None
    run: dict[str, Any] = {
        "id": relative.as_posix(),
        "kind": kind,
        "config": config,
        "timestamp": timestamp,
        "matrix": group,
        "eval_set_sha1": run_extra.get("eval_set_sha1"),
        "questions": run_extra.get("questions"),
        "git_commit": (info.get("environment") or {}).get("git_commit"),
    }
    if kind == "retrieval":
        run["overall"] = summary.get("overall")
        run["by_type"] = summary.get("by_type")
        run["latency_ms"] = summary.get("latency_ms_mean")
        run["gpu_memory"] = run_extra.get("gpu_memory")
    else:
        run["answerable"] = summary.get("answerable")
        run["by_type"] = summary.get("by_type")
        run["unanswerable"] = summary.get("unanswerable")
        run["latency_s"] = summary.get("latency_s")
        run["judges"] = {
            p.stem.removeprefix("judge_").removesuffix("_summary"): _judge_summary(data)
            for p in sorted(path.glob("judge_*_summary.json"))
            if isinstance(data := _read_json(p), dict)
        }
        review = _read_json(path / "review_summary.json")
        run["human"] = review.get("human") if isinstance(review, dict) else None
        run["threshold"] = _read_json(path / "threshold_sweep.json")
    return run


def collect_runs(results_dir: Path) -> list[dict[str, Any]]:
    """All finished runs under ``results_dir``, newest first."""
    runs = [
        run
        for summary in results_dir.rglob("summary.json")
        if (run := read_run(summary.parent, results_dir)) is not None
    ]
    return sorted(runs, key=lambda r: (r["timestamp"], r["id"]), reverse=True)


def collect_matrices(results_dir: Path) -> list[dict[str, Any]]:
    """Summary tables of the experiment matrices, newest first."""
    matrices = []
    for path in sorted((results_dir / "matrix").glob("*/summary.csv"), reverse=True):
        try:
            with path.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
        except OSError:
            continue
        spec = _read_yaml(path.parent / "matrix.yaml") or {}
        axes = list((spec.get("axes") or {}).keys())
        for row in rows:
            for key, value in row.items():
                if key not in ("config", *axes):
                    try:
                        row[key] = float(value)
                    except (TypeError, ValueError):
                        pass
        matrices.append(
            {
                "id": path.parent.relative_to(results_dir).as_posix(),
                "name": spec.get("name", path.parent.name),
                "axes": axes,
                "rows": rows,
            }
        )
    return matrices


def collect_gate_signals(results_dir: Path) -> list[dict[str, Any]]:
    """AUC tables written by ``compare_gate_signals.py``."""
    reports = []
    for path in sorted((results_dir / "comparisons").glob("*_gate_signals/gate_signals.json")):
        data = _read_json(path)
        if isinstance(data, dict):
            reports.append({"id": path.parent.name, "runs": data})
    return reports


def collect_story(results_dir: Path, runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The labelled runs of ``results/final/report_spec.yaml``, resolved to run ids."""
    spec = _read_yaml(results_dir / "final" / "report_spec.yaml")
    if not isinstance(spec, dict):
        return None
    known = {r["id"] for r in runs}
    root = results_dir.name

    def resolve(entries: list[dict]) -> list[dict[str, str]]:
        steps = []
        for entry in entries or []:
            run_path = Path(str(entry.get("run", ""))).as_posix()
            run_id = run_path.split(f"{root}/", 1)[1] if f"{root}/" in run_path else run_path
            if run_id in known:
                steps.append({"label": str(entry.get("label", run_id)), "run": run_id})
        return steps

    return {
        "notes": spec.get("notes"),
        "retrieval": resolve(spec.get("retrieval")),
        "answers": resolve(spec.get("answers")),
    }


def collect_eval_set(eval_set: Path, drafts_dir: Path) -> dict[str, Any]:
    """Composition of the question set and review state of the drafts."""
    data = _read_yaml(eval_set) or {}
    questions = data.get("questions") or []
    drafts = []
    for path in sorted(drafts_dir.glob("batch*.yaml")):
        batch = _read_yaml(path) or {}
        drafts += [dict(q, batch=path.stem) for q in batch.get("questions") or []]
    return {
        "total": len(questions),
        "answerable": sum(bool(q.get("answerable")) for q in questions),
        "types": dict(Counter(q.get("type") for q in questions)),
        "origins": dict(Counter(q.get("origin", "human") for q in questions)),
        "tags": dict(Counter(t for q in questions for t in q.get("tags") or [])),
        "drafts": {
            "total": len(drafts),
            "review": dict(Counter(q.get("review") for q in drafts)),
            "types": dict(Counter(q.get("type") for q in drafts)),
            "tags": dict(Counter(t for q in drafts for t in q.get("tags") or [])),
        },
    }


def collect_corpus(config_path: Path) -> dict[str, Any]:
    """Documents, pages and chunks of a config, and its main settings."""
    config = PipelineConfig(config_path)
    sources = _read_yaml(Path(config["paths"]["sources_file"])) or {}
    documents = []
    for pages_file in sorted(config.pages_dir.glob("*.jsonl")):
        try:
            pages = sum(1 for _ in pages_file.open(encoding="utf-8"))
        except OSError:
            continue
        name = f"{pages_file.stem}.pdf"
        documents.append(
            {"file": name, "title": (sources.get(name) or {}).get("title"), "pages": pages}
        )
    try:
        chunks = sum(1 for _ in config.chunks_path.open(encoding="utf-8"))
    except (OSError, RuntimeError):
        chunks = None
    generation, retrieval = config["generation"], config["retrieval"]
    return {
        "config": config.name,
        "documents": documents,
        "chunks": chunks,
        "settings": {
            "embedding": config["embedding"]["model_name"],
            "chunking": config["chunking"]["strategy"],
            "prepend_title": bool(config["chunking"].get("prepend_title")),
            "retrieval": retrieval["strategy"],
            "dedup": bool(retrieval.get("dedup")),
            "top_k": retrieval["top_k"],
            "min_score": retrieval["min_score"],
            "reranking": bool((config.data.get("reranking") or {}).get("enabled")),
            "llm": generation["model"],
            "system_prompt": generation.get("system_prompt", "default"),
        },
    }


def _signature(*roots: Path) -> tuple[tuple[str, int, int], ...]:
    """(path, size, mtime) of every file below the roots; changes when any file changes."""
    files = []
    for root in roots:
        candidates = [root] if root.is_file() else root.rglob("*") if root.is_dir() else []
        for path in candidates:
            if path.is_file():
                stat = path.stat()
                files.append((str(path), stat.st_size, stat.st_mtime_ns))
    return tuple(sorted(files))


_cache: dict[str, Any] = {"key": None, "value": None}


def collect_dashboard(
    results_dir: Path, eval_set: Path, drafts_dir: Path, config_path: Path
) -> dict[str, Any]:
    """Everything the statistics view shows, read from disk.

    The result is reused while no file under the inputs changes (hashing the processed pages
    and counting chunks takes about a second), so a new or edited run appears immediately.
    """
    pages_dir = PipelineConfig(config_path).pages_dir
    key = _signature(results_dir, eval_set, drafts_dir, config_path, pages_dir)
    if _cache["key"] != key:
        runs = collect_runs(results_dir)
        _cache["value"] = {
            "corpus": collect_corpus(config_path),
            "eval_set": collect_eval_set(eval_set, drafts_dir),
            "runs": runs,
            "matrices": collect_matrices(results_dir),
            "gate_signals": collect_gate_signals(results_dir),
            "story": collect_story(results_dir, runs),
        }
        _cache["key"] = key
    return _cache["value"]


def resolve_run_dir(results_dir: Path, run_id: str) -> Path:
    """The folder of a run id, refusing anything outside ``results_dir``.

    Raises:
        ValueError: If the id leaves ``results_dir`` or is not a run folder.
    """
    root = results_dir.resolve()
    path = (root / run_id).resolve()
    if root not in path.parents or not _RUN_DIR.match(path.name):
        raise ValueError(f"not a run: {run_id}")
    if not (path / "per_question.jsonl").is_file():
        raise ValueError(f"not a run: {run_id}")
    return path


def read_per_question(results_dir: Path, run_id: str) -> list[dict[str, Any]]:
    """Per-question records of a run (selected fields), with judge labels if present.

    Raises:
        ValueError: See :func:`resolve_run_dir`.
    """
    path = resolve_run_dir(results_dir, run_id)
    judge: dict[str, str] = {}
    for judge_file in sorted(path.glob("judge_*.jsonl")):
        try:
            with judge_file.open(encoding="utf-8") as f:
                judge = {r["id"]: r.get("correctness") for r in map(json.loads, f)}
        except (OSError, ValueError, KeyError):
            judge = {}
        break
    records = []
    with (path / "per_question.jsonl").open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            item = {k: record.get(k) for k in _PER_QUESTION_FIELDS if k in record}
            if record.get("id") in judge:
                item["judge"] = judge[record["id"]]
            records.append(item)
    return records
