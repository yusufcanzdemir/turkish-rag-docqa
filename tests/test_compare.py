import json
from pathlib import Path

import pytest

from rag_assistant.evaluation.compare import (
    correctness_changes,
    load_run,
    plot_accuracy_vs_latency,
    plot_hit_by_type,
    plot_progression,
    rank_changes,
    retrieval_table,
)


def _write_run(root: Path, name: str, summary: dict, records: list[dict], judge=None) -> Path:
    path = root / name
    path.mkdir()
    (path / "config.yaml").write_text("retrieval: {}\n", encoding="utf-8")
    (path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with (path / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    if judge is not None:
        with (path / "judge_qwen3.5-9b.jsonl").open("w", encoding="utf-8") as f:
            for record in judge:
                f.write(json.dumps(record) + "\n")
    return path


def _retrieval_summary(hit5: float) -> dict:
    block = {"n": 2, **{f"hit@{k}": hit5 for k in (1, 3, 5, 10)}, "recall@10": hit5}
    return {
        "overall": {**block, "mrr@10": hit5},
        "by_type": {"table": {**block, "mrr@10": hit5}},
        "latency_ms_mean": 40.0,
    }


def test_retrieval_comparison(tmp_path: Path) -> None:
    before = load_run(
        _write_run(
            tmp_path,
            "20261018-120000_baseline_retrieval",
            _retrieval_summary(0.5),
            [
                {"id": "q1", "answerable": True, "rank": 1},
                {"id": "q2", "answerable": True, "rank": None},
                {"id": "q3", "answerable": False, "rank": None},
            ],
        )
    )
    after = load_run(
        _write_run(
            tmp_path,
            "20261018-130000_hybrid_k10_retrieval",
            _retrieval_summary(0.5),
            [
                {"id": "q1", "answerable": True, "rank": 9},
                {"id": "q2", "answerable": True, "rank": 2},
                {"id": "q3", "answerable": False, "rank": None},
            ],
        )
    )

    assert (before.config, after.config, after.kind) == ("baseline", "hybrid_k10", "retrieval")
    assert rank_changes(before, after, k=5) == {"gained": ["q2 (– → 2)"], "lost": ["q1 (1 → 9)"]}
    table = retrieval_table([before, after])
    assert table.splitlines()[0].startswith("| Config | Hit@1")
    assert "| hybrid_k10 | 0.50 |" in table

    plot = tmp_path / "plot.png"
    plot_hit_by_type([before, after], 5, plot, "test")
    assert plot.read_bytes()[:4] == b"\x89PNG"


def test_correctness_changes_treat_abstention_on_unanswerable_as_correct(tmp_path: Path) -> None:
    def run(name: str, abstained: dict[str, bool], judged: dict[str, str]) -> Path:
        records = [
            {"id": "q1", "answerable": True, "abstained": abstained["q1"]},
            {"id": "q2", "answerable": False, "abstained": abstained["q2"]},
            {"id": "q3", "answerable": True, "abstained": abstained["q3"]},
        ]
        judge = [{"id": qid, "correctness": label} for qid, label in judged.items()]
        return _write_run(tmp_path, name, {}, records, judge)

    before = load_run(
        run(
            "20261018-120000_baseline_answers",
            {"q1": False, "q2": False, "q3": False},
            {"q1": "partial", "q2": "partial", "q3": "correct"},
        )
    )
    after = load_run(
        run(
            "20261018-130000_hybrid_answers",
            {"q1": False, "q2": True, "q3": True},
            {"q1": "correct"},
        )
    )

    changes = correctness_changes(before, after, "qwen3.5-9b")

    assert changes["better"] == ["q1 (partial → correct)", "q2 (incorrect → correct)"]
    assert changes["worse"] == ["q3 (correct → abstained)"]


def test_correctness_changes_handle_invalid_judge_output(tmp_path: Path) -> None:
    # The judge writes correctness None when its JSON output was invalid (truncated).
    def run(name: str, label: str | None) -> Path:
        records = [{"id": "q1", "answerable": True, "abstained": False}]
        return _write_run(tmp_path, name, {}, records, [{"id": "q1", "correctness": label}])

    before = load_run(run("20261018-120000_baseline_answers", None))
    after = load_run(run("20261018-130000_hybrid_answers", "correct"))

    assert correctness_changes(before, after, "qwen3.5-9b")["better"] == ["q1 (? → correct)"]


def _judged_answers_run(root: Path, name: str, seconds: float, accuracy: float | None) -> Path:
    path = _write_run(root, name, {"latency_s": {"total_mean": seconds}}, [])
    if accuracy is not None:
        summary = {"semantic_accuracy_all": accuracy}
        (path / "judge_qwen3.5-9b_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return path


def test_accuracy_vs_latency_plot(tmp_path: Path) -> None:
    runs = [
        load_run(_judged_answers_run(tmp_path, "20261018-120000_hybrid_answers", 3.1, 0.52)),
        load_run(_judged_answers_run(tmp_path, "20261018-130000_rerank_answers", 3.9, 0.60)),
    ]
    path = tmp_path / "acc.png"

    plot_accuracy_vs_latency(runs, "qwen3.5-9b", path, "test")

    assert runs[1].judges["qwen3.5-9b"]["semantic_accuracy_all"] == 0.60
    assert path.stat().st_size > 0


def test_accuracy_vs_latency_needs_judge(tmp_path: Path) -> None:
    run = load_run(_judged_answers_run(tmp_path, "20261018-120000_hybrid_answers", 3.1, None))

    with pytest.raises(ValueError, match="no qwen3.5-9b judgments for: hybrid"):
        plot_accuracy_vs_latency([run], "qwen3.5-9b", tmp_path / "acc.png", "test")


def test_progression_plot(tmp_path: Path) -> None:
    runs = [
        load_run(
            _write_run(tmp_path, f"20261018-12000{i}_step{i}_retrieval", _retrieval_summary(v), [])
        )
        for i, v in enumerate([0.6, 0.72, 0.76])
    ]
    path = tmp_path / "progression.png"

    plot_progression(runs, path, "test")

    assert path.stat().st_size > 0
