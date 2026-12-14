"""Choosing the layer-1 abstention gate offline, with cross-validation.

Input is one answers run made with layer 1 switched off, so the LLM answered every question,
plus its judge file. Each question gets the *utility of letting the LLM answer it*:

* answerable, judged correct: +1; partially correct: ``partial`` (0 by default); incorrect: -1
* answerable, the LLM refused: 0
* unanswerable, the LLM answered: -1; the LLM refused: 0

A gate refuses a question before the LLM (utility 0). Because the LLM output of the questions it
lets through does not depend on the gate (checked: identical answers with and without layer 1),
the utility of any gate follows exactly from this one run: the sum of the utilities of the
questions it lets through.

Gates are fitted on training folds and scored on held-out folds (repeated stratified k-fold), so
the reported utility estimates how a threshold chosen on known questions does on new ones.
"""

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

UTILITY_CORRECT = 1.0
UTILITY_WRONG = -1.0


@dataclass(frozen=True)
class GateRecord:
    """Signals and outcome of one question.

    Attributes:
        id: Question id.
        answerable: Whether the documents contain the answer.
        dense: Best dense cosine score (today's layer-1 signal).
        rerank: Reranker score of the first chunk.
        utility: Utility of letting the LLM answer (see the module docstring).
    """

    id: str
    answerable: bool
    dense: float
    rerank: float
    utility: float


def answer_utility(record: dict, verdict: str | None, partial: float = 0.0) -> float:
    """Utility of the LLM's answer to one question.

    Args:
        record: Per-question record of an answers run.
        verdict: Judge correctness ("correct", "partial", "incorrect"), None if not judged.
        partial: Utility of a partially correct answer.
    """
    if record["abstained"]:
        return 0.0
    if not record["answerable"]:
        return UTILITY_WRONG
    if verdict == "correct":
        return UTILITY_CORRECT
    if verdict == "partial":
        return partial
    if verdict == "incorrect":
        return UTILITY_WRONG
    # No judge verdict (e.g. truncated judge output): fall back to the rule-based check.
    return UTILITY_CORRECT if record.get("strict_correct") else 0.0


def load_gate_records(run_dir: Path, judge_file: str, partial: float = 0.0) -> list[GateRecord]:
    """Read an answers run (made with layer 1 off) and its judge file.

    Raises:
        ValueError: If the run used layer 1 or lacks the ranking scores.
    """
    with (run_dir / "per_question.jsonl").open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    with (run_dir / judge_file).open(encoding="utf-8") as f:
        verdicts = {row["id"]: row.get("correctness") for row in map(json.loads, f)}

    gated = [r["id"] for r in records if r["abstain_reason"] == "low_score"]
    if gated:
        raise ValueError(f"Layer 1 refused {gated}; use a run with min_score 0")
    if any(not r.get("scores") for r in records):
        raise ValueError("Records without ranking scores (run made before Phase 12?)")
    return [
        GateRecord(
            id=r["id"],
            answerable=r["answerable"],
            dense=r["top_score"],
            rerank=r["scores"][0],
            utility=answer_utility(r, verdicts.get(r["id"]), partial),
        )
        for r in records
    ]


def total_utility(records: Sequence[GateRecord], refused: np.ndarray) -> float:
    """Sum of the utilities of the questions the gate lets through."""
    utilities = np.array([r.utility for r in records])
    return float(utilities[~refused].sum())


def _signal(records: Sequence[GateRecord], name: str) -> np.ndarray:
    return np.array([getattr(r, name) for r in records], dtype=float)


def _best_threshold(scores: np.ndarray, utilities: np.ndarray) -> float:
    """Threshold t maximising the utility of "refuse if score < t".

    Candidates are the observed scores (t = s refuses everything strictly below s) and +inf
    (refuse all); -inf means refuse nothing. Candidates are tried in ascending order and only a
    strictly better utility replaces the best, so ties go to the lowest threshold, i.e. the gate
    that refuses the fewest questions.
    """
    best, best_utility = -np.inf, float(utilities.sum())
    for threshold in np.concatenate([np.unique(scores), [np.inf]]):
        kept = float(utilities[scores >= threshold].sum())
        if kept > best_utility + 1e-9:
            best, best_utility = float(threshold), kept
    return best


class Gate(Protocol):
    """A layer-1 rule that can be fitted on questions with known outcomes."""

    name: str

    def fit(self, records: Sequence[GateRecord]) -> "Gate":
        """Choose the gate's parameters on these questions."""
        ...

    def refuses(self, records: Sequence[GateRecord]) -> np.ndarray:
        """Boolean mask of the questions the gate refuses."""
        ...


class NoGate:
    """Layer 1 off: every question reaches the LLM."""

    name = "none"

    def fit(self, records: Sequence[GateRecord]) -> "NoGate":
        """Nothing to fit."""
        return self

    def refuses(self, records: Sequence[GateRecord]) -> np.ndarray:
        """Refuse nothing."""
        return np.zeros(len(records), dtype=bool)


class FixedGate:
    """A fixed threshold on one signal (e.g. today's dense cosine 0.80); not fitted."""

    def __init__(self, signal: str, threshold: float) -> None:
        """Store the signal name ("dense" or "rerank") and the threshold."""
        self.signal = signal
        self.threshold = threshold
        self.name = f"{signal} fixed {threshold:g}"

    def fit(self, records: Sequence[GateRecord]) -> "FixedGate":
        """Nothing to fit."""
        return self

    def refuses(self, records: Sequence[GateRecord]) -> np.ndarray:
        """Refuse questions whose signal is below the threshold."""
        return _signal(records, self.signal) < self.threshold


class ThresholdGate:
    """Threshold on one signal, chosen to maximise the training utility."""

    def __init__(self, signal: str) -> None:
        """Store the signal name ("dense" or "rerank")."""
        self.signal = signal
        self.name = f"{signal} fitted"
        self.threshold = -np.inf

    def fit(self, records: Sequence[GateRecord]) -> "ThresholdGate":
        """Pick the best threshold on these questions."""
        utilities = np.array([r.utility for r in records])
        self.threshold = _best_threshold(_signal(records, self.signal), utilities)
        return self

    def refuses(self, records: Sequence[GateRecord]) -> np.ndarray:
        """Refuse questions whose signal is below the threshold."""
        return _signal(records, self.signal) < self.threshold


class OrGate:
    """Refuse if the dense cosine OR the reranker score is below its own threshold.

    Both thresholds are searched on a grid of training-score quantiles.
    """

    name = "dense OR rerank"

    def __init__(self, grid: int = 30) -> None:
        """Store the number of quantiles searched per signal."""
        self.grid = grid
        self.dense_threshold = -np.inf
        self.rerank_threshold = -np.inf

    def fit(self, records: Sequence[GateRecord]) -> "OrGate":
        """Grid-search both thresholds; ties go to the gate refusing the fewest questions."""
        dense, rerank = _signal(records, "dense"), _signal(records, "rerank")
        utilities = np.array([r.utility for r in records])
        quantiles = np.linspace(0, 1, self.grid)
        dense_grid = np.concatenate([[-np.inf], np.unique(np.quantile(dense, quantiles))])
        rerank_grid = np.concatenate([[-np.inf], np.unique(np.quantile(rerank, quantiles))])
        best_utility, best_refused = -np.inf, len(records) + 1
        for d in dense_grid:
            for r in rerank_grid:
                refused = (dense < d) | (rerank < r)
                utility, count = float(utilities[~refused].sum()), int(refused.sum())
                better = utility > best_utility + 1e-9
                tie_with_fewer = abs(utility - best_utility) <= 1e-9 and count < best_refused
                if better or tie_with_fewer:
                    best_utility, best_refused = utility, count
                    self.dense_threshold, self.rerank_threshold = float(d), float(r)
        return self

    def refuses(self, records: Sequence[GateRecord]) -> np.ndarray:
        """Refuse questions below either threshold."""
        return (_signal(records, "dense") < self.dense_threshold) | (
            _signal(records, "rerank") < self.rerank_threshold
        )


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class LogisticGate:
    """Logistic regression on both signals predicting a harmful answer (utility < 0).

    Features: the dense cosine and the logit of the reranker score (the reranker outputs a
    probability, mostly near 0 or 1), standardised. The gate refuses questions whose predicted
    risk is above a cut-off chosen to maximise the training utility.
    """

    name = "logistic (dense + rerank)"

    def __init__(self, c: float = 1.0) -> None:
        """Store the inverse regularisation strength."""
        self.c = c
        self.model = None
        self.cutoff = np.inf

    def _features(self, records: Sequence[GateRecord]) -> np.ndarray:
        return np.column_stack([_signal(records, "dense"), _logit(_signal(records, "rerank"))])

    def _risk(self, records: Sequence[GateRecord]) -> np.ndarray:
        return self.model.predict_proba(self._features(records))[:, 1]

    def fit(self, records: Sequence[GateRecord]) -> "LogisticGate":
        """Fit the regression, then the cut-off on the same questions."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        harmful = np.array([r.utility < 0 for r in records])
        if harmful.all() or not harmful.any():  # one class only: refuse nothing
            self.model, self.cutoff = None, np.inf
            return self
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=self.c))
        self.model.fit(self._features(records), harmful)
        utilities = np.array([r.utility for r in records])
        # "refuse if risk > c" equals "refuse if -risk < -c": reuse the threshold search.
        self.cutoff = -_best_threshold(-self._risk(records), utilities)
        return self

    def refuses(self, records: Sequence[GateRecord]) -> np.ndarray:
        """Refuse questions whose predicted risk is above the cut-off."""
        if self.model is None:
            return np.zeros(len(records), dtype=bool)
        return self._risk(records) > self.cutoff


@dataclass
class CVResult:
    """Held-out utility of a gate over repeated k-fold cross-validation.

    Attributes:
        name: Gate name.
        utility: Total held-out utility over all questions, one value per repeat.
        refused: Number of refused questions, one value per repeat.
        gain_vs_none: Utility minus the utility without a gate, one value per repeat.
    """

    name: str
    utility: list[float]
    refused: list[int]
    gain_vs_none: list[float]

    def summary(self) -> dict[str, float]:
        """Mean and 5th/95th percentiles over the repeats."""

        def stats(values: Sequence[float]) -> dict[str, float]:
            arr = np.asarray(values, dtype=float)
            return {
                "mean": round(float(arr.mean()), 2),
                "p05": round(float(np.percentile(arr, 5)), 2),
                "p95": round(float(np.percentile(arr, 95)), 2),
            }

        return {
            "utility": stats(self.utility),
            "refused": stats(self.refused),
            "gain_vs_none": stats(self.gain_vs_none),
            "share_of_repeats_with_gain": round(
                float(np.mean(np.asarray(self.gain_vs_none) > 0)), 3
            ),
        }


def cross_validate(
    records: Sequence[GateRecord],
    make_gate: Callable[[], Gate],
    n_splits: int = 5,
    n_repeats: int = 50,
    seed: int = 42,
) -> CVResult:
    """Fit a fresh gate on each training fold and score it on the held-out fold.

    Folds are stratified by answerability, so every fold holds unanswerable questions.
    """
    from sklearn.model_selection import RepeatedStratifiedKFold

    records = list(records)
    labels = np.array([r.answerable for r in records])
    utilities = np.array([r.utility for r in records])
    baseline = float(utilities.sum())
    splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)

    totals, refused_counts, name = [], [], make_gate().name
    utility, refused = 0.0, 0
    for i, (train, test) in enumerate(splitter.split(np.zeros(len(records)), labels)):
        gate = make_gate().fit([records[j] for j in train])
        test_records = [records[j] for j in test]
        mask = gate.refuses(test_records)
        utility += total_utility(test_records, mask)
        refused += int(mask.sum())
        if (i + 1) % n_splits == 0:  # one repeat = every question held out once
            totals.append(utility)
            refused_counts.append(refused)
            utility, refused = 0.0, 0
    return CVResult(name, totals, refused_counts, [t - baseline for t in totals])


def describe_fit(gate: Gate) -> str:
    """Human-readable parameters of a fitted gate."""
    if isinstance(gate, (ThresholdGate, FixedGate)):
        return f"{gate.signal} < {gate.threshold:.4f}" if math.isfinite(gate.threshold) else "-"
    if isinstance(gate, OrGate):
        parts = []
        if math.isfinite(gate.dense_threshold):
            parts.append(f"dense < {gate.dense_threshold:.4f}")
        if math.isfinite(gate.rerank_threshold):
            parts.append(f"rerank < {gate.rerank_threshold:.4f}")
        return " or ".join(parts) or "-"
    if isinstance(gate, LogisticGate):
        return f"risk > {gate.cutoff:.3f}" if math.isfinite(gate.cutoff) else "-"
    return "-"
