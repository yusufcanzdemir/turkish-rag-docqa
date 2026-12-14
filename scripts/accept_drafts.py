"""Check reviewed draft questions and append the accepted ones to the evaluation set.

Draft files (data/eval/drafts/*.yaml) use the question format of data/eval/README.md plus two
review fields: `review` (pending / accepted / edited / rejected) and `evidence` (a quote from the
page). Accepted and edited questions get the next free ids (q036, q037, ...), keep their `origin`
(drafted by default, human for questions written by a person) and are appended to
the end of questions.yaml, so its comments stay intact; questions already in the set (same text)
are skipped. All drafts are checked against the processed pages first, like check_eval_set.py.

Usage:
    python scripts/accept_drafts.py --drafts data/eval/drafts/batch1.yaml --check-only
    python scripts/accept_drafts.py --drafts data/eval/drafts/batch1.yaml
    python scripts/accept_drafts.py --drafts data/eval/drafts/meb_batch1.yaml \
        --eval-set data/eval/meb_questions.yaml --pages-dir data/processed/meb/pages --id-prefix m
"""

import argparse
import logging
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import yaml

from rag_assistant.evaluation import EvalSetError, check_against_corpus, parse_eval_set
from rag_assistant.evaluation.dataset import load_page_texts
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("accept_drafts")

REVIEW_STATES = ("pending", "accepted", "edited", "rejected")
_REVIEW_FIELDS = ("review", "evidence")
# Field order of the hand-written set, so appended questions look the same.
_FIELD_ORDER = (
    "id",
    "history",
    "question",
    "type",
    "answerable",
    "reference_answer",
    "key_facts",
    "gold_sources",
    "origin",
    "tags",
    "notes",
)


def next_id(existing: list[str], prefix: str = "q") -> int:
    """Number after the highest "<prefix>NNN" id (e.g. q148 -> 149)."""
    pattern = re.compile(rf"{re.escape(prefix)}(\d+)")
    numbers = [int(m.group(1)) for i in existing if (m := pattern.fullmatch(i))]
    return max(numbers, default=0) + 1


def to_yaml_item(question: dict) -> str:
    """One question as an indented YAML list item."""
    ordered = {k: question[k] for k in _FIELD_ORDER if k in question}
    text = yaml.safe_dump([ordered], allow_unicode=True, sort_keys=False, width=100)
    return "\n".join(f"  {line}" if line else line for line in text.splitlines())


def main() -> int:
    """Check drafts and merge the accepted ones; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--drafts", required=True, type=Path)
    parser.add_argument("--eval-set", default="data/eval/questions.yaml", type=Path)
    parser.add_argument("--pages-dir", default="data/processed/pages", type=Path)
    parser.add_argument("--check-only", action="store_true", help="validate, do not merge")
    parser.add_argument("--id-prefix", default="q", help="id prefix of the set (MEB set: m)")
    args = parser.parse_args()

    setup_logging()
    drafts = yaml.safe_load(args.drafts.read_text(encoding="utf-8"))["questions"]
    bad = [d.get("id") for d in drafts if d.get("review") not in REVIEW_STATES]
    if bad:
        logger.error("invalid 'review' (allowed: %s): %s", REVIEW_STATES, bad)
        return 1
    logger.info("review states: %s", dict(Counter(d["review"] for d in drafts)))

    plain = [{k: v for k, v in d.items() if k not in _REVIEW_FIELDS} for d in drafts]
    try:
        questions = parse_eval_set({"questions": plain})
    except EvalSetError as error:
        logger.error("%s", error)
        return 1
    report = check_against_corpus(questions, load_page_texts(args.pages_dir))
    for warning in report.warnings:
        logger.warning("%s", warning)
    for error in report.errors:
        logger.error("%s", error)
    if report.errors:
        return 1
    logger.info("%d drafts pass the structure and corpus checks", len(questions))
    if args.check_only:
        return 0

    current = yaml.safe_load(args.eval_set.read_text(encoding="utf-8"))["questions"]
    known = {q["question"].strip() for q in current}
    number = next_id([q["id"] for q in current], args.id_prefix)
    items = []
    for draft, item in zip(drafts, plain, strict=True):
        if draft["review"] not in ("accepted", "edited"):
            continue
        if item["question"].strip() in known:
            logger.info("%s already in the set, skipped", draft["id"])
            continue
        notes = f"Draft {draft['id']} ({args.drafts.name}), review: {draft['review']}."
        # Drafts say origin: drafted; questions written by a person keep origin: human.
        item = {
            **item,
            "id": f"{args.id_prefix}{number:03d}",
            "origin": item.get("origin", "drafted"),
        }
        item["notes"] = f"{item['notes']} {notes}" if item.get("notes") else notes
        items.append(to_yaml_item(item))
        number += 1
    if not items:
        logger.info("nothing to merge")
        return 0
    header = f"\n  # --- Drafted questions from {args.drafts.name}, reviewed {date.today()} ---\n\n"
    with args.eval_set.open("a", encoding="utf-8") as f:
        f.write(header + "\n\n".join(items) + "\n")
    logger.info("appended %d questions to %s", len(items), args.eval_set)
    logger.info("run scripts/check_eval_set.py to validate the whole set")
    return 0


if __name__ == "__main__":
    sys.exit(main())
