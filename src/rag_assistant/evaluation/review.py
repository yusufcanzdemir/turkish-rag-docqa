"""Blind human review of answers, and agreement between human and judge labels.

The review file shows exactly what the judge saw (question, reference answer, context texts and
the answer split into the same sentences) but none of the judges' or the rule-based verdicts, so
the human labels are not anchored on them. Agreement is reported as raw percentage and as
Cohen's kappa, which discounts the agreement expected by chance.
"""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from rag_assistant.evaluation.dataset import EvalQuestion
from rag_assistant.evaluation.judge import (
    CORRECTNESS_LABELS,
    HALLUCINATION_LABELS,
    SENTENCE_LABELS,
    split_sentences,
)

REVIEW_HEADER = """\
# Blind human review: label every sentence and every answer, then run
#   python scripts/score_review.py --run <this folder>
# Partly labelled files can be scored; unlabelled items are skipped.
#
# sentences[].label - judge each sentence ONLY against the context texts:
#   supported     everything the sentence says is in the context
#   unsupported   (part of) the sentence is not in the context
#   contradicted  the sentence conflicts with the context
#   no_claim      no factual content at all ("Şartlar şunlardır:", "Ayrıntılar kılavuzdadır.")
#   A value correctly derived from the context counts as supported (700 TL + %50 -> 1.050 TL);
#   a wrong derivation counts as contradicted. Every sentence with facts is one of the first three.
#   [n] markers are the sources the system cited: check them, do not trust them.
#
# correctness - the whole answer against the reference answer:
#   correct    the key information is right and complete
#   partial    some of it is right, but something is missing or wrong
#   incorrect  the key information is wrong or missing
#   Style, length and extra remarks do not count. For questions the documents do not answer,
#   the expected behaviour is not to answer.
#
# note - optional free text (why you chose a label, doubts).
"""

_NO_REFERENCE = "(not answerable: the documents do not contain the answer)"


class _ReviewDumper(yaml.SafeDumper):
    """YAML dumper that writes long texts as readable blocks and empty fields as blanks."""


def _str(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    style = "|" if "\n" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


def _none(dumper: yaml.SafeDumper, value: None) -> yaml.ScalarNode:
    return dumper.represent_scalar("tag:yaml.org,2002:null", "")


_ReviewDumper.add_representer(str, _str)
_ReviewDumper.add_representer(type(None), _none)


def build_review_items(
    records: Sequence[dict[str, Any]], questions: dict[str, EvalQuestion]
) -> list[dict[str, Any]]:
    """Create one blank review item per answered question of an answers run.

    Args:
        records: Lines of ``per_question.jsonl`` written by ``scripts/eval_answers.py``.
        questions: Evaluation questions by id (for the reference answers).

    Returns:
        Review items in run order, with empty ``label``, ``correctness`` and ``note`` fields.
    """
    items = []
    for record in records:
        if record["abstained"]:
            continue
        item: dict[str, Any] = {"id": record["id"], "question": record["question"]}
        if record.get("history"):
            item["history"] = [turn["question"] for turn in record["history"]]
        if record.get("rewritten_question"):
            item["rewritten_question"] = record["rewritten_question"]
        item["reference_answer"] = questions[record["id"]].reference_answer or _NO_REFERENCE
        item["contexts"] = {f"[{i}]": text for i, text in enumerate(record["contexts"], start=1)}
        item["sentences"] = [
            {"text": sentence, "label": None} for sentence in split_sentences(record["answer"])
        ]
        item["correctness"] = None
        item["note"] = None
        items.append(item)
    return items


def dump_review(items: list[dict[str, Any]], path: Path) -> None:
    """Write review items with the labelling guide as a header."""
    body = yaml.dump(
        items, Dumper=_ReviewDumper, allow_unicode=True, sort_keys=False, width=110, indent=2
    )
    path.write_text(REVIEW_HEADER + "\n" + body, encoding="utf-8")


def load_review(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Read a review file and check the labels that were filled in.

    Returns:
        The items and a list of problems (invalid labels); empty fields are not problems.
    """
    with path.open(encoding="utf-8") as f:
        items = yaml.safe_load(f) or []
    problems = []
    for item in items:
        for i, sentence in enumerate(item.get("sentences", []), start=1):
            label = sentence.get("label")
            if label is not None and label not in SENTENCE_LABELS:
                problems.append(f"{item['id']} S{i}: unknown label {label!r}")
        correctness = item.get("correctness")
        if correctness is not None and correctness not in CORRECTNESS_LABELS:
            problems.append(f"{item['id']}: unknown correctness {correctness!r}")
    return items, problems


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Cohen's kappa of two label sequences (None if undefined, e.g. both constant and equal).

    kappa = (p_o - p_e) / (1 - p_e), with p_o the observed agreement and p_e the agreement
    expected if both raters labelled at random with their own label frequencies.
    """
    if len(a) != len(b):
        raise ValueError("label sequences differ in length")
    if not a:
        return None
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    count_a, count_b = Counter(a), Counter(b)
    expected = sum(count_a[label] * count_b[label] for label in count_a) / (n * n)
    if expected == 1:
        return None
    return round((observed - expected) / (1 - expected), 4)


def _agreement(a: Sequence[str], b: Sequence[str]) -> dict[str, Any]:
    """Count, percent agreement and kappa of two aligned label sequences."""
    return {
        "n": len(a),
        "agreement": round(sum(x == y for x, y in zip(a, b, strict=True)) / len(a), 4)
        if a
        else None,
        "kappa": cohen_kappa(a, b),
    }


def _binary(label: str) -> str:
    return "hallucinated" if label in HALLUCINATION_LABELS else "ok"


def compare_with_judge(
    items: Sequence[dict[str, Any]], judged: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Agreement between the human labels and one judge's labels.

    Args:
        items: Review items (partly labelled is fine; unlabelled entries are skipped).
        judged: Lines of a ``judge_<name>.jsonl`` file of the same answers run.

    Returns:
        Agreement on sentence labels (4 classes and hallucinated-or-not), on answer correctness,
        and a confusion table human label -> judge label.

    Raises:
        ValueError: If the judge saw different sentences than the review file contains.
    """
    by_id = {r["id"]: r for r in judged}
    human_s, judge_s, human_c, judge_c = [], [], [], []
    confusion: Counter[str] = Counter()
    for item in items:
        record = by_id.get(item["id"])
        if record is None:
            continue
        if [s["text"] for s in item["sentences"]] != [s["text"] for s in record["sentences"]]:
            raise ValueError(f"{item['id']}: review and judge sentences differ")
        for mine, theirs in zip(item["sentences"], record["sentences"], strict=True):
            if mine.get("label") and theirs["label"] != "missing":
                human_s.append(mine["label"])
                judge_s.append(theirs["label"])
                confusion[f"{mine['label']} -> {theirs['label']}"] += 1
        if item.get("correctness") and record.get("correctness"):
            human_c.append(item["correctness"])
            judge_c.append(record["correctness"])
    return {
        "sentence_label": _agreement(human_s, judge_s),
        "sentence_hallucinated": _agreement(
            [_binary(x) for x in human_s], [_binary(x) for x in judge_s]
        ),
        "correctness": _agreement(human_c, judge_c),
        "confusion_human_to_judge": dict(confusion.most_common()),
    }


def human_metrics(
    items: Sequence[dict[str, Any]], records: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Hallucination rate and semantic accuracy according to the human labels.

    Also checks the rule-based ``strict_correct`` of the answers run against the human
    correctness label, to show how often the key-fact rule is wrong (e.g. Turkish suffixes).
    """
    labels = [s["label"] for item in items for s in item["sentences"] if s.get("label")]
    claims = [x for x in labels if x != "no_claim"]
    rated = [item for item in items if item.get("correctness")]
    answerable = {r["id"] for r in records if r["answerable"]}
    strict = {r["id"]: r.get("strict_correct", False) for r in records}

    rule_vs_human = [
        (item["id"], strict[item["id"]], item["correctness"] == "correct")
        for item in rated
        if item["id"] in answerable
    ]
    return {
        "sentences_labelled": len(labels),
        "answers_rated": len(rated),
        "hallucination_rate": round(sum(x in HALLUCINATION_LABELS for x in claims) / len(claims), 4)
        if claims
        else None,
        "correctness": dict(
            Counter(item["correctness"] for item in rated if item["id"] in answerable)
        ),
        "rule_based_agreement": round(
            sum(rule == human for _, rule, human in rule_vs_human) / len(rule_vs_human), 4
        )
        if rule_vs_human
        else None,
        "rule_based_disagreements": [qid for qid, rule, human in rule_vs_human if rule != human],
    }
