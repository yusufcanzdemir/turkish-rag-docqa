"""Hand-made evaluation question set: data model, loading and validation.

The set is written by hand in YAML (see ``data/eval/README.md``). Validation happens in two steps:

1. :func:`load_eval_set` checks the structure of every question (fields, types, consistency rules)
   and reports all problems at once.
2. :func:`check_against_corpus` checks the questions against the processed documents: gold files
   exist, pages are in range and every key fact really appears on a gold page. This catches typos
   and wrong page numbers, which would otherwise silently lower the retrieval metrics.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from rag_assistant.utils.text import turkish_lower

QUESTION_TYPES = ("factual", "table", "list", "ambiguous", "multi_turn", "unanswerable")
# Who wrote a question: by hand, or drafted with an LLM from sampled pages and checked by hand.
ORIGINS = ("human", "drafted")

_REQUIRED_FIELDS = ("id", "question", "type", "answerable")
_KNOWN_FIELDS = {
    *_REQUIRED_FIELDS,
    "reference_answer",
    "key_facts",
    "gold_sources",
    "history",
    "notes",
    "origin",
    "tags",
}


class EvalSetError(ValueError):
    """Raised when the evaluation set is malformed; ``problems`` lists every issue found."""

    def __init__(self, problems: list[str]) -> None:
        """Store the problems and build a readable message."""
        self.problems = problems
        super().__init__("Invalid evaluation set:\n" + "\n".join(f"  - {p}" for p in problems))


@dataclass(frozen=True)
class GoldSource:
    """A page that contains (part of) the answer.

    Attributes:
        file: PDF file name exactly as listed in ``data/sources.yaml``.
        page: 1-based physical page number (see docs/decisions.md, D-005).
    """

    file: str
    page: int


@dataclass(frozen=True)
class EvalQuestion:
    """One question of the evaluation set.

    Attributes:
        id: Unique identifier, e.g. "q001".
        question: The question as a user would type it.
        type: One of :data:`QUESTION_TYPES`.
        answerable: Whether the documents contain the answer.
        reference_answer: Correct answer written by hand (None if not answerable).
        key_facts: Short phrases a correct answer must contain, copied from the document.
        gold_sources: Pages that contain the answer; any of them counts as a hit.
        history: Previous user questions of the conversation (multi-turn questions only).
        notes: Free-text remarks.
        origin: "human" or "drafted" (see :data:`ORIGINS`), reported separately.
        tags: Free labels for slicing results, e.g. "programme_table", "multi_hop".
    """

    id: str
    question: str
    type: str
    answerable: bool
    reference_answer: str | None = None
    key_facts: tuple[str, ...] = ()
    gold_sources: tuple[GoldSource, ...] = ()
    history: tuple[str, ...] = ()
    notes: str | None = None
    origin: str = "human"
    tags: tuple[str, ...] = ()


@dataclass
class CorpusReport:
    """Result of :func:`check_against_corpus`.

    Attributes:
        errors: Problems that make a question wrong (unknown file, missing key fact, ...).
        warnings: Suspicious but possibly intended cases (a gold page without any key fact).
    """

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def normalize_for_match(text: str) -> str:
    """Normalize text for robust substring matching.

    Uses Turkish lowercasing and collapses all whitespace, because PDF extraction breaks lines
    in the middle of phrases and Markdown tables add extra spaces.

    Args:
        text: Input text.

    Returns:
        Lowercased text with single spaces.
    """
    return re.sub(r"\s+", " ", turkish_lower(text)).strip()


def _string_list(raw: Any, name: str, where: str, problems: list[str]) -> tuple[str, ...]:
    """Validate a list of non-empty strings; numbers must be quoted to keep their exact form."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        problems.append(f"{where}: '{name}' must be a list")
        return ()
    items: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            # Unquoted YAML numbers lose their form: 0,50 stays a string but 0.50 becomes 0.5.
            problems.append(f"{where}: '{name}' item {item!r} must be a quoted string")
        elif not item.strip():
            problems.append(f"{where}: '{name}' contains an empty item")
        else:
            items.append(item.strip())
    return tuple(items)


def _gold_sources(raw: Any, where: str, problems: list[str]) -> tuple[GoldSource, ...]:
    """Validate the ``gold_sources`` list of {file, page} mappings."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        problems.append(f"{where}: 'gold_sources' must be a list")
        return ()
    sources: list[GoldSource] = []
    for item in raw:
        if not isinstance(item, dict) or set(item) != {"file", "page"}:
            problems.append(f"{where}: each gold source needs exactly 'file' and 'page': {item!r}")
            continue
        file, page = item["file"], item["page"]
        # bool is a subclass of int, so it is excluded explicitly.
        if not isinstance(file, str) or not isinstance(page, int) or isinstance(page, bool):
            problems.append(f"{where}: gold source must be a file name and a page number: {item!r}")
            continue
        if page < 1:
            problems.append(f"{where}: page numbers start at 1: {item!r}")
            continue
        sources.append(GoldSource(file=file, page=page))
    if len(set(sources)) != len(sources):
        problems.append(f"{where}: duplicate gold source")
    return tuple(sources)


def _parse_question(raw: Any, index: int, problems: list[str]) -> EvalQuestion | None:
    """Turn one YAML mapping into an :class:`EvalQuestion`, collecting problems."""
    if not isinstance(raw, dict):
        problems.append(f"question #{index + 1}: must be a mapping")
        return None
    where = f"{raw.get('id', f'question #{index + 1}')}"
    start = len(problems)

    missing = [name for name in _REQUIRED_FIELDS if raw.get(name) in (None, "")]
    if missing:
        problems.append(f"{where}: missing required field(s): {', '.join(missing)}")
        return None
    unknown = sorted(set(raw) - _KNOWN_FIELDS)
    if unknown:
        problems.append(f"{where}: unknown field(s): {', '.join(unknown)}")

    for name in ("id", "question"):
        if not isinstance(raw[name], str):
            problems.append(f"{where}: '{name}' must be a string")
    if raw["type"] not in QUESTION_TYPES:
        problems.append(f"{where}: unknown type '{raw['type']}' (allowed: {QUESTION_TYPES})")
    if not isinstance(raw["answerable"], bool):
        problems.append(f"{where}: 'answerable' must be true or false")

    reference = raw.get("reference_answer")
    if reference is not None and not isinstance(reference, str):
        problems.append(f"{where}: 'reference_answer' must be a string")
    notes = raw.get("notes")
    if notes is not None and not isinstance(notes, str):
        problems.append(f"{where}: 'notes' must be a string")
    key_facts = _string_list(raw.get("key_facts"), "key_facts", where, problems)
    history = _string_list(raw.get("history"), "history", where, problems)
    tags = _string_list(raw.get("tags"), "tags", where, problems)
    origin = raw.get("origin", "human")
    if origin not in ORIGINS:
        problems.append(f"{where}: unknown origin '{origin}' (allowed: {ORIGINS})")
    gold = _gold_sources(raw.get("gold_sources"), where, problems)

    # Consistency rules between fields.
    answerable = raw["answerable"]
    if answerable is True:
        if not (isinstance(reference, str) and reference.strip()):
            problems.append(f"{where}: answerable questions need a 'reference_answer'")
        if not gold:
            problems.append(f"{where}: answerable questions need at least one gold source")
        if not key_facts:
            problems.append(f"{where}: answerable questions need at least one key fact")
        if raw["type"] == "unanswerable":
            problems.append(f"{where}: type 'unanswerable' requires answerable: false")
    elif answerable is False:
        if raw["type"] != "unanswerable":
            problems.append(f"{where}: answerable: false requires type 'unanswerable'")
        if gold or key_facts:
            problems.append(f"{where}: unanswerable questions must not have gold sources/key facts")
    if raw["type"] == "multi_turn" and not history:
        problems.append(f"{where}: type 'multi_turn' needs a non-empty 'history'")
    if history and raw["type"] != "multi_turn":
        problems.append(f"{where}: 'history' is only allowed for type 'multi_turn'")

    if len(problems) > start:
        return None
    return EvalQuestion(
        id=raw["id"],
        question=raw["question"].strip(),
        type=raw["type"],
        answerable=answerable,
        reference_answer=reference.strip() if reference else None,
        key_facts=key_facts,
        gold_sources=gold,
        history=history,
        notes=notes,
        origin=origin,
        tags=tags,
    )


def parse_eval_set(data: Any) -> list[EvalQuestion]:
    """Validate the structure of an already-loaded evaluation set.

    Args:
        data: Content of the YAML file: a mapping with a ``questions`` list.

    Returns:
        The questions in file order.

    Raises:
        EvalSetError: If any question is malformed or ids are not unique.
    """
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise EvalSetError(["the file must contain a top-level 'questions' list"])

    problems: list[str] = []
    questions: list[EvalQuestion] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(data["questions"]):
        question = _parse_question(raw, index, problems)
        if question is None:
            continue
        if question.id in seen_ids:
            problems.append(f"{question.id}: duplicate id")
        seen_ids.add(question.id)
        questions.append(question)

    if problems:
        raise EvalSetError(problems)
    if not questions:
        raise EvalSetError(["the 'questions' list is empty"])
    return questions


def load_eval_set(path: str | Path) -> list[EvalQuestion]:
    """Read and validate the evaluation set from a YAML file.

    Args:
        path: Path to the YAML file.

    Returns:
        The questions in file order.

    Raises:
        EvalSetError: If the file is malformed.
    """
    with Path(path).open(encoding="utf-8") as f:
        return parse_eval_set(yaml.safe_load(f))


def load_page_texts(pages_dir: str | Path) -> dict[str, dict[int, str]]:
    """Read the processed pages of all documents.

    Args:
        pages_dir: Folder with the ``*.jsonl`` files written by ``scripts/ingest.py``.

    Returns:
        Mapping from PDF file name to {page number: page text}.
    """
    texts: dict[str, dict[int, str]] = {}
    for pages_file in sorted(Path(pages_dir).glob("*.jsonl")):
        with pages_file.open(encoding="utf-8") as f:
            for line in f:
                page = json.loads(line)
                texts.setdefault(page["source"], {})[page["page"]] = page["text"]
    return texts


def check_against_corpus(
    questions: list[EvalQuestion],
    page_texts: dict[str, dict[int, str]],
) -> CorpusReport:
    """Check gold sources and key facts against the processed documents.

    Args:
        questions: Structurally valid questions (from :func:`load_eval_set`).
        page_texts: Output of :func:`load_page_texts`.

    Returns:
        Errors (unknown file, page out of range, key fact found on no gold page) and warnings
        (a gold page that contains none of the key facts, e.g. a wrong page in a list of sources).
    """
    report = CorpusReport()
    for q in questions:
        normalized_pages: list[str] = []
        for source in q.gold_sources:
            pages = page_texts.get(source.file)
            if pages is None:
                report.errors.append(f"{q.id}: unknown or unprocessed file '{source.file}'")
            elif source.page not in pages:
                report.errors.append(
                    f"{q.id}: {source.file} has no page {source.page} (pages 1-{max(pages)})"
                )
            else:
                normalized_pages.append(normalize_for_match(pages[source.page]))
        if len(normalized_pages) != len(q.gold_sources):
            continue  # Key facts cannot be checked reliably against missing pages.

        facts = [normalize_for_match(fact) for fact in q.key_facts]
        for fact, original in zip(facts, q.key_facts, strict=True):
            if not any(fact in page for page in normalized_pages):
                report.errors.append(f"{q.id}: key fact '{original}' not found on any gold page")
        # Multi-hop questions have a gold page that only leads to the answer (a programme row
        # pointing to condition "Bk. 150"); it is expected to contain none of the key facts.
        multi_hop = "multi_hop" in q.tags
        for source, page in zip(q.gold_sources, normalized_pages, strict=True):
            if facts and not multi_hop and not any(fact in page for fact in facts):
                label = f"{source.file} p.{source.page}"
                report.warnings.append(f"{q.id}: gold page {label} contains none of the key facts")
    return report
