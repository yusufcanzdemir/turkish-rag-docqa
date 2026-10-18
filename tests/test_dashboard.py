"""Unit tests for the statistics view: collecting results from disk and the API endpoints."""

import json
import threading
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from app.api import AppState, create_app
from rag_assistant.evaluation import dashboard
from rag_assistant.evaluation.dashboard import (
    collect_dashboard,
    collect_runs,
    read_per_question,
    resolve_run_dir,
)

RETRIEVAL_SUMMARY = {
    "overall": {"n": 2, "hit@1": 0.5, "hit@5": 1.0, "mrr@10": 0.75},
    "by_type": {},
    "latency_ms_mean": 40.0,
}
ANSWERS_SUMMARY = {
    "answerable": {"n": 2, "strict_accuracy": 0.5, "false_abstention_rate": 0.0},
    "unanswerable": {"n": 1, "correct_abstention_rate": 1.0},
    "latency_s": {"total_mean": 3.0},
}


def _run(root: Path, name: str, summary: dict, extra: dict | None = None) -> Path:
    path = root / name
    path.mkdir(parents=True)
    (path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    info = {"environment": {"git_commit": "abc"}, "run": extra or {}}
    (path / "run_info.json").write_text(json.dumps(info), encoding="utf-8")
    records = [
        {"id": "q1", "type": "table", "answerable": True, "rank": 1, "question": "Soru 1?"},
        {"id": "q2", "type": "unanswerable", "answerable": False, "rank": None, "abstained": True},
    ]
    with (path / "per_question.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    return path


@pytest.fixture
def tree(tmp_path: Path) -> dict[str, Path]:
    dashboard._cache.update(key=None, value=None)
    results = tmp_path / "results"
    _run(results, "20261018-120000_hybrid_retrieval", RETRIEVAL_SUMMARY, {"eval_set_sha1": "aaa"})
    answers = _run(results, "20261018-130000_final_answers", ANSWERS_SUMMARY)
    judge = {"correctness": {"correct": 1, "partial": 1}, "semantic_accuracy_all": 0.5}
    (answers / "judge_qwen3.5-9b_summary.json").write_text(json.dumps(judge), encoding="utf-8")
    (answers / "judge_qwen3.5-9b.jsonl").write_text(
        json.dumps({"id": "q1", "correctness": "correct"}) + "\n", encoding="utf-8"
    )
    sweep = {"current": 0.8, "sweep": [{"threshold": 0.8, "answerable_lost": 0}]}
    (answers / "threshold_sweep.json").write_text(json.dumps(sweep), encoding="utf-8")
    (results / "20261018-140000_broken_answers").mkdir()  # unfinished run: no summary.json

    matrix = results / "matrix" / "20261018-150000_chunking"
    _run(matrix / "runs", "20261018-150100_fixed-dense_retrieval", RETRIEVAL_SUMMARY)
    (matrix / "summary.csv").write_text(
        "config,chunking,n,hit@1,latency_ms\nfixed-dense,fixed,2,0.5,40.0\n", encoding="utf-8"
    )
    (matrix / "matrix.yaml").write_text("name: chunking\naxes: {chunking: {fixed: {}}}\n")

    spec = {
        "name": "final",
        "retrieval": [{"label": "hybrid", "run": "results/20261018-120000_hybrid_retrieval"}],
        "answers": [
            {"label": "final", "run": "results/20261018-130000_final_answers"},
            {"label": "missing", "run": "results/nope_answers"},
        ],
    }
    (results / "final").mkdir()
    (results / "final" / "report_spec.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")

    eval_set = tmp_path / "questions.yaml"
    questions = [
        {"id": "q1", "type": "table", "answerable": True},
        {"id": "q2", "type": "unanswerable", "answerable": False, "origin": "drafted"},
    ]
    eval_set.write_text(yaml.safe_dump({"questions": questions}), encoding="utf-8")
    drafts = tmp_path / "drafts"
    drafts.mkdir()
    batch = [{"id": "d1", "type": "table", "review": "pending", "tags": ["big_guide"]}]
    (drafts / "batch1.yaml").write_text(yaml.safe_dump({"questions": batch}), encoding="utf-8")

    processed = tmp_path / "processed"
    (processed / "pages").mkdir(parents=True)
    (processed / "pages" / "doc.jsonl").write_text("{}\n{}\n", encoding="utf-8")
    sources = tmp_path / "sources.yaml"
    sources.write_text("doc.pdf: {title: Doc, year: 2026}\n", encoding="utf-8")
    config = tmp_path / "final.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "paths": {"processed_dir": str(processed), "sources_file": str(sources)},
                "chunking": {"strategy": "fixed_size", "prepend_title": True},
                "embedding": {"model_name": "e5"},
                "retrieval": {"strategy": "hybrid", "top_k": 5, "min_score": 0.8, "dedup": True},
                "generation": {"model": "qwen", "system_prompt": "strict"},
            }
        ),
        encoding="utf-8",
    )
    return {"results": results, "eval_set": eval_set, "drafts": drafts, "config": config}


def _collect(tree: dict[str, Path]) -> dict:
    return collect_dashboard(tree["results"], tree["eval_set"], tree["drafts"], tree["config"])


def test_runs_are_found_including_matrix_runs_and_unfinished_ones_skipped(tree) -> None:
    runs = collect_runs(tree["results"])

    assert [r["id"] for r in runs] == [
        "matrix/20261018-150000_chunking/runs/20261018-150100_fixed-dense_retrieval",
        "20261018-130000_final_answers",
        "20261018-120000_hybrid_retrieval",
    ]
    assert runs[0]["matrix"] == "20261018-150000_chunking"
    answers = runs[1]
    assert answers["judges"]["qwen3.5-9b"]["correctness"] == {"correct": 1, "partial": 1}
    assert answers["threshold"]["current"] == 0.8
    assert runs[2]["eval_set_sha1"] == "aaa" and runs[2]["overall"]["hit@5"] == 1.0


def test_dashboard_contents(tree) -> None:
    data = _collect(tree)

    assert data["matrices"][0]["axes"] == ["chunking"]
    assert data["matrices"][0]["rows"][0]["hit@1"] == 0.5  # numbers parsed from CSV
    assert data["story"]["retrieval"] == [
        {"label": "hybrid", "run": "20261018-120000_hybrid_retrieval"}
    ]
    assert [s["label"] for s in data["story"]["answers"]] == ["final"]  # missing run dropped
    assert data["eval_set"]["origins"] == {"human": 1, "drafted": 1}
    assert data["eval_set"]["drafts"]["review"] == {"pending": 1}
    corpus = data["corpus"]
    assert corpus["documents"] == [{"file": "doc.pdf", "title": "Doc", "pages": 2}]
    assert corpus["settings"]["system_prompt"] == "strict" and corpus["settings"]["dedup"]


def test_new_run_appears_without_restart(tree) -> None:
    assert len(_collect(tree)["runs"]) == 3

    _run(tree["results"], "20261018-160000_extra_retrieval", RETRIEVAL_SUMMARY)

    assert len(_collect(tree)["runs"]) == 4


def test_per_question_records_carry_judge_labels(tree) -> None:
    records = read_per_question(tree["results"], "20261018-130000_final_answers")

    assert records[0]["judge"] == "correct" and "judge" not in records[1]


@pytest.mark.parametrize("run_id", ["../questions.yaml", "final", "20261018-140000_broken_answers"])
def test_run_ids_outside_results_or_not_runs_are_refused(tree, run_id: str) -> None:
    with pytest.raises(ValueError):
        resolve_run_dir(tree["results"], run_id)


def test_stats_endpoints(tree) -> None:
    state = AppState(
        pipeline=None,
        config_name="final",
        raw_dir=tree["results"],
        pdf_files=set(),
        llm_host="http://127.0.0.1:9",
        llm_model="fake",
        lock=threading.Lock(),
        config_path=tree["config"],
        results_dir=tree["results"],
        eval_set=tree["eval_set"],
        drafts_dir=tree["drafts"],
    )
    with TestClient(create_app(lambda: state)) as client:
        stats = client.get("/api/stats")
        assert stats.status_code == 200 and len(stats.json()["runs"]) == 3

        run = client.get("/api/stats/run", params={"run": "20261018-120000_hybrid_retrieval"})
        assert run.status_code == 200 and run.json()[0]["rank"] == 1

        bad = client.get("/api/stats/run", params={"run": "../questions.yaml"})
        assert bad.status_code == 404
