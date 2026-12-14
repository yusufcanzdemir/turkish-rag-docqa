"""Unit tests for the offline layer-1 gate analysis (small hand-checkable data)."""

import json
from pathlib import Path

import numpy as np
import pytest

from rag_assistant.evaluation.gate import (
    FixedGate,
    GateRecord,
    LogisticGate,
    NoGate,
    OrGate,
    ThresholdGate,
    _best_threshold,
    answer_utility,
    cross_validate,
    load_gate_records,
    total_utility,
)


def _rec(qid: str, dense: float, rerank: float, utility: float, answerable: bool = True):
    return GateRecord(qid, answerable, dense, rerank, utility)


def test_answer_utility() -> None:
    answered = {"abstained": False, "answerable": True, "strict_correct": False}
    assert answer_utility(answered, "correct") == 1.0
    assert answer_utility(answered, "partial") == 0.0
    assert answer_utility(answered, "partial", partial=-1.0) == -1.0
    assert answer_utility(answered, "incorrect") == -1.0
    assert answer_utility({**answered, "strict_correct": True}, None) == 1.0  # judge failed
    assert answer_utility({**answered, "abstained": True}, "correct") == 0.0
    unanswerable = {"abstained": False, "answerable": False}
    assert answer_utility(unanswerable, None) == -1.0
    assert answer_utility({**unanswerable, "abstained": True}, None) == 0.0


def test_best_threshold_refuses_only_the_harmful_low_scores() -> None:
    scores = np.array([0.1, 0.2, 0.5, 0.9])
    utilities = np.array([-1.0, -1.0, 1.0, 1.0])
    assert _best_threshold(scores, utilities) == 0.5  # refuse 0.1 and 0.2


def test_best_threshold_prefers_refusing_nothing_on_ties() -> None:
    scores = np.array([0.1, 0.5, 0.9])
    utilities = np.array([-1.0, 1.0, 1.0])
    assert _best_threshold(scores, utilities) == 0.5
    # refusing the first two questions gives the same utility as refusing nothing
    assert _best_threshold(np.array([0.1, 0.5]), np.array([-1.0, 1.0])) == 0.5
    assert _best_threshold(np.array([0.1, 0.5]), np.array([1.0, -1.0])) == -np.inf


def test_threshold_and_fixed_gates() -> None:
    # c has a higher dense score than the good answer a: only the reranker can catch it
    records = [_rec("a", 0.9, 0.95, 1), _rec("b", 0.7, 0.01, -1), _rec("c", 0.95, 0.02, -1)]
    dense = ThresholdGate("dense").fit(records)
    rerank = ThresholdGate("rerank").fit(records)

    assert total_utility(records, NoGate().refuses(records)) == -1
    assert dense.refuses(records).tolist() == [False, True, False]  # catches b only
    assert total_utility(records, dense.refuses(records)) == 0
    assert rerank.refuses(records).tolist() == [False, True, True]  # catches b and c
    assert total_utility(records, rerank.refuses(records)) == 1
    assert FixedGate("dense", 0.80).refuses(records).tolist() == [False, True, False]


def test_or_gate_combines_both_signals() -> None:
    # b is only caught by dense, c only by rerank
    records = [
        _rec("a", 0.90, 0.90, 1),
        _rec("b", 0.60, 0.80, -1),
        _rec("c", 0.88, 0.05, -1),
        _rec("d", 0.85, 0.70, 1),
    ]
    gate = OrGate(grid=5).fit(records)
    assert gate.refuses(records).tolist() == [False, True, True, False]


def test_logistic_gate_refuses_nothing_with_one_class() -> None:
    records = [_rec("a", 0.9, 0.9, 1), _rec("b", 0.8, 0.5, 0)]
    assert not LogisticGate().fit(records).refuses(records).any()


def test_cross_validation_shapes_and_baseline() -> None:
    rng = np.random.default_rng(0)
    records = [
        _rec(f"q{i}", float(rng.uniform(0.7, 0.9)), float(rng.uniform()), 1.0, answerable=True)
        for i in range(20)
    ] + [_rec(f"u{i}", 0.7, 0.01, -1.0, answerable=False) for i in range(5)]

    none = cross_validate(records, NoGate, n_splits=5, n_repeats=3)
    assert none.utility == [15.0, 15.0, 15.0]  # 20 correct, 5 harmful
    assert none.gain_vs_none == [0.0, 0.0, 0.0]

    rerank = cross_validate(records, lambda: ThresholdGate("rerank"), n_splits=5, n_repeats=3)
    assert len(rerank.utility) == 3
    assert all(g > 0 for g in rerank.gain_vs_none)  # the 0.01 rerank scores are always caught
    assert set(rerank.summary()) == {
        "utility",
        "refused",
        "gain_vs_none",
        "share_of_repeats_with_gain",
    }


def test_load_gate_records(tmp_path: Path) -> None:
    rows = [
        {
            "id": "q1",
            "answerable": True,
            "abstained": False,
            "abstain_reason": None,
            "top_score": 0.85,
            "scores": [0.97, 0.2],
            "strict_correct": True,
        },
        {
            "id": "q2",
            "answerable": False,
            "abstained": False,
            "abstain_reason": None,
            "top_score": 0.80,
            "scores": [0.10],
            "strict_correct": False,
        },
    ]
    (tmp_path / "per_question.jsonl").write_text("\n".join(map(json.dumps, rows)), "utf-8")
    (tmp_path / "judge.jsonl").write_text(
        json.dumps({"id": "q1", "correctness": "correct"}), "utf-8"
    )

    records = load_gate_records(tmp_path, "judge.jsonl")
    assert [(r.dense, r.rerank, r.utility) for r in records] == [
        (0.85, 0.97, 1.0),
        (0.8, 0.1, -1.0),
    ]

    rows[1]["abstain_reason"] = "low_score"
    (tmp_path / "per_question.jsonl").write_text("\n".join(map(json.dumps, rows)), "utf-8")
    with pytest.raises(ValueError, match="min_score 0"):
        load_gate_records(tmp_path, "judge.jsonl")
