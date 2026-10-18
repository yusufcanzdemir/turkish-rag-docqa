"""LLM judge: sentence-level support (hallucination) and semantic answer correctness.

The answer is split into sentences by code, not by the judge. Every judge and the human reviewer
therefore label exactly the same units, which is what makes their agreement measurable.

Sentence labels:
    supported      everything the sentence states is in the context
    unsupported    (part of) the sentence is not in the context: hallucination
    contradicted   the sentence conflicts with the context: hallucination
    no_claim       no factual statement (intro line, "see the guide"): excluded from rates

A value correctly derived from the context (700 TL + 50% -> 1.050 TL) counts as supported;
a wrong derivation counts as contradicted. Human reviewers follow the same rules.
"""

import json
import re
import statistics
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from rag_assistant.evaluation.dataset import EvalQuestion
from rag_assistant.generation.citations import cited_numbers
from rag_assistant.generation.ollama_client import LLMResponse

SENTENCE_LABELS = ("supported", "unsupported", "contradicted", "no_claim")
HALLUCINATION_LABELS = ("unsupported", "contradicted")
CORRECTNESS_LABELS = ("correct", "partial", "incorrect")


def judge_schema(n_sentences: int) -> dict[str, Any]:
    """JSON schema of a judgment with exactly one verdict per sentence, in sentence order.

    The judge does not number the verdicts itself: in a first version it confused sentence
    numbers with the citation markers inside the sentences ("[5]"). A fixed array length,
    enforced by the server, lets verdicts be matched to sentences by position.
    """
    return {
        "type": "object",
        "properties": {
            "sentences": {
                "type": "array",
                "minItems": n_sentences,
                "maxItems": n_sentences,
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string", "enum": list(SENTENCE_LABELS)},
                        "sources": {"type": "array", "items": {"type": "integer"}},
                    },
                    "required": ["label", "sources"],
                },
            },
            "correctness": {"type": "string", "enum": list(CORRECTNESS_LABELS)},
        },
        "required": ["sentences", "correctness"],
    }


JUDGE_SYSTEM_PROMPT = """\
Sen bir soru-cevap sisteminin cevaplarını denetleyen titiz bir değerlendiricisin.
Sana bir SORU, bir REFERANS CEVAP, [1], [2] ... ile numaralı BAĞLAM parçaları ve S1, S2 ...
ile etiketli CEVAP CÜMLELERİ verilecek.

1) "sentences" listesine S1'den başlayarak sırayla her cevap cümlesi için bir öğe yaz.
Her cümleyi YALNIZCA BAĞLAM'a göre etiketle (kendi bilgini kullanma):
- "supported": cümlenin söylediği her şey bağlamda açıkça yer alıyor.
- "unsupported": cümlenin en az bir kısmı bağlamda yok (uydurma veya bağlamda olmayan genelleme).
- "contradicted": cümle bağlamdaki bir bilgiyle çelişiyor.
- "no_claim": cümle bilgi içermiyor (ör. "Şartlar şunlardır:", "Ayrıntılar kılavuzdadır.").
Bağlamdaki bilgilerden doğru hesaplanan sonuçlar "supported" sayılır (ör. bağlamda 700 TL ve
%50 artış varsa "1.050 TL"); hesap yanlışsa "contradicted" sayılır.
Bilgi içeren her cümle supported, unsupported veya contradicted olmalıdır; "no_claim" yalnızca
hiç bilgi içermeyen cümleler içindir.
"sources" alanına cümleyi destekleyen bağlam numaralarını yaz; destek yoksa boş liste ver.
Cümledeki [n] işaretleri sistemin gösterdiği kaynaklardır; doğru olduklarını varsayma, kontrol et.

2) "correctness": cevabın bütününü REFERANS CEVAP ile karşılaştır:
- "correct": referanstaki temel bilgi doğru ve eksiksiz verilmiş.
- "partial": bir kısmı doğru, ama eksik veya yanlış bilgi de var.
- "incorrect": temel bilgi yanlış veya hiç yok.
Üslup, uzunluk ve ek açıklamalar puanı etkilemez; yalnızca bilginin doğruluğu önemlidir.

Yalnızca istenen JSON'u üret."""

_NO_REFERENCE = "(Dokümanlar bu soruyu cevaplamıyor; doğru davranış cevap vermemektir.)"

# Bullet or numbered-list prefix of a line: "* ", "- ", "• ", "1. ", "2) ".
_BULLET = re.compile(r"^\s*(?:[*\-•]|\d{1,2}[.)])\s+")
# Candidate sentence end: . ! or ? optionally followed by citation markers, then whitespace.
_BOUNDARY = re.compile(r"[.!?](?:\s*\[\d+(?:\s*,\s*\d+)*\])*\s+")
# Text before a period that is an abbreviation, not a sentence end: single letters with dots
# ("T.C.", "Ç.Ü.") and common Turkish abbreviations ("vb.", "Mah.", "No.").
_ABBREVIATION = re.compile(
    r"(?:^|\s)(?:(?:\w\.)*\w|vb|vs|örn|bkz|mah|sok|cad|bul|no|dr|prof|doç)$", re.IGNORECASE
)


def _split_line(line: str) -> list[str]:
    """Split one line at sentence ends that are followed by an upper-case start."""
    sentences, start = [], 0
    for match in _BOUNDARY.finditer(line):
        rest = line[match.end() :]
        before = line[start : match.start()]
        starts_new = bool(rest) and (rest[0].isupper() or rest[0].isdigit() or rest[0] in "*(\"'")
        if starts_new and not _ABBREVIATION.search(before):
            sentences.append(line[start : match.end()].strip())
            start = match.end()
    sentences.append(line[start:].strip())
    return sentences


def split_sentences(text: str) -> list[str]:
    """Split an answer into sentences, keeping the citation markers with their sentence.

    Lines (paragraphs, list items) are split first, bullet prefixes are removed, then each line
    is split at sentence ends. Single-letter abbreviations such as "T.C." are not split, and a
    period inside a number ("10.15", "1.200") never is, because no whitespace follows it.

    Args:
        text: Answer text from the LLM (may contain Markdown lists).

    Returns:
        Non-empty sentences in reading order.
    """
    sentences: list[str] = []
    for line in text.splitlines():
        line = _BULLET.sub("", line).strip()
        if any(ch.isalpha() for ch in line):
            sentences.extend(s for s in _split_line(line) if any(ch.isalpha() for ch in s))
    return sentences


def build_judge_messages(
    question: str, reference: str | None, contexts: Sequence[str], sentences: Sequence[str]
) -> list[dict[str, str]]:
    """Build the chat messages of one judge request."""
    context = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(contexts, start=1))
    numbered = "\n".join(f"S{i}: {s}" for i, s in enumerate(sentences, start=1))
    user = (
        f"SORU: {question}\n\n"
        f"REFERANS CEVAP: {reference or _NO_REFERENCE}\n\n"
        f"BAĞLAM:\n{context}\n\n"
        f"CEVAP CÜMLELERİ:\n{numbered}"
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


class JudgeLLM(Protocol):
    """An LLM client that supports structured (JSON schema) output."""

    def chat(
        self, messages: list[dict[str, str]], format: dict[str, Any] | None = None
    ) -> LLMResponse:
        """Return the model's answer, constrained to ``format`` if given."""
        ...


@dataclass
class SentenceJudgment:
    """Judge label of one answer sentence.

    Attributes:
        n: 1-based sentence number.
        text: The sentence.
        cited: Context numbers the answer cites in this sentence ([n] markers).
        label: One of :data:`SENTENCE_LABELS`, or "missing" if the judge skipped it.
        sources: Context numbers the judge considers supporting.
    """

    n: int
    text: str
    cited: list[int]
    label: str
    sources: list[int] = field(default_factory=list)


@dataclass
class JudgeRecord:
    """Judgment of one answer.

    Attributes:
        id: Question id.
        type: Question type.
        answerable: Whether the documents contain the answer.
        sentences: One judgment per answer sentence.
        correctness: One of :data:`CORRECTNESS_LABELS`, or None if the judge failed.
        prompt_tokens: Size of the judge prompt.
        near_context_limit: Prompt plus answer budget exceeds the context window; the server
            may have cut the beginning of the prompt, so the judgment is unreliable.
        seconds: Judge latency.
        error: Problem with the judge output (invalid JSON, skipped sentences, ...).
    """

    id: str
    type: str
    answerable: bool
    sentences: list[SentenceJudgment]
    correctness: str | None
    prompt_tokens: int = 0
    near_context_limit: bool = False
    seconds: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Plain dict for the JSONL results file."""
        return asdict(self)


def parse_judgment(
    text: str, sentences: Sequence[str], n_contexts: int
) -> tuple[list[SentenceJudgment], str | None, str | None]:
    """Validate the judge's JSON and align its verdicts with the sentences by position.

    Returns:
        Sentence judgments (label "missing" where the judge gave no valid verdict), the
        correctness label (None if invalid) and an error message (None if the output was valid).
    """
    judgments = [
        SentenceJudgment(n=i, text=s, cited=cited_numbers(s), label="missing")
        for i, s in enumerate(sentences, start=1)
    ]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return judgments, None, "invalid JSON"

    problems: list[str] = []
    verdicts = data.get("sentences", [])
    if len(verdicts) != len(sentences):
        problems.append(f"{len(verdicts)} verdict(s) for {len(sentences)} sentence(s)")
    for judgment, item in zip(judgments, verdicts, strict=False):
        label = item.get("label") if isinstance(item, dict) else None
        if label not in SENTENCE_LABELS:
            problems.append(f"S{judgment.n}: bad label {label!r}")
            continue
        judgment.label = label
        judgment.sources = sorted(
            {s for s in item.get("sources", []) if isinstance(s, int) and 1 <= s <= n_contexts}
        )

    correctness = data.get("correctness")
    if correctness not in CORRECTNESS_LABELS:
        problems.append(f"bad correctness {correctness!r}")
        correctness = None
    return judgments, correctness, "; ".join(problems) or None


def judge_answer(
    record: dict[str, Any],
    question: EvalQuestion,
    llm: JudgeLLM,
    num_ctx: int,
    num_predict: int,
) -> JudgeRecord:
    """Judge one answered question from an answers run.

    Args:
        record: A line of ``per_question.jsonl`` written by ``scripts/eval_answers.py``.
        question: The evaluation question (for the reference answer).
        llm: Judge model client.
        num_ctx: Judge context window, to detect prompts that may have been cut.
        num_predict: Judge output token budget.
    """
    sentences = split_sentences(record["answer"])
    messages = build_judge_messages(
        record.get("rewritten_question") or record["question"],
        question.reference_answer,
        record["contexts"],
        sentences,
    )
    start = time.perf_counter()
    response = llm.chat(messages, format=judge_schema(len(sentences)))
    seconds = time.perf_counter() - start

    judgments, correctness, error = parse_judgment(
        response.text, sentences, len(record["contexts"])
    )
    if response.truncated:
        error = "; ".join(filter(None, [error, "judge output truncated"]))
    return JudgeRecord(
        id=record["id"],
        type=record["type"],
        answerable=record["answerable"],
        sentences=judgments,
        correctness=correctness,
        prompt_tokens=response.prompt_tokens,
        near_context_limit=response.prompt_tokens + num_predict > num_ctx,
        seconds=round(seconds, 2),
        error=error,
    )


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def summarize_judgments(
    judged: Sequence[JudgeRecord], n_answerable: int | None = None
) -> dict[str, Any]:
    """Aggregate judge records.

    Args:
        judged: Judge records of all answered questions.
        n_answerable: Number of answerable questions in the run (answered or not). If given,
            ``semantic_accuracy_all`` counts abstentions as not correct.

    Returns:
        Hallucination and citation-faithfulness rates over claim sentences, correctness
        distribution of answerable questions, and judge reliability counters.
    """
    sentences = [s for r in judged for s in r.sentences]
    labels = Counter(s.label for s in sentences)
    claims = [s for s in sentences if s.label in ("supported", *HALLUCINATION_LABELS)]
    hallucinated = [s for s in claims if s.label in HALLUCINATION_LABELS]
    cited_claims = [s for s in claims if s.cited]
    faithful = [s for s in cited_claims if s.label == "supported" and set(s.cited) & set(s.sources)]

    answerable = [r for r in judged if r.answerable]
    correctness = Counter(r.correctness for r in answerable)
    return {
        "answers_judged": len(judged),
        "sentence_labels": dict(labels),
        "hallucination_rate": _rate(len(hallucinated), len(claims)),
        "contradiction_rate": _rate(labels["contradicted"], len(claims)),
        "answers_with_hallucination": _rate(
            sum(any(s.label in HALLUCINATION_LABELS for s in r.sentences) for r in judged),
            len(judged),
        ),
        "citation_faithfulness": _rate(len(faithful), len(cited_claims)),
        "cited_but_unsupported": len([s for s in cited_claims if s.label != "supported"]),
        "correctness": {label: correctness[label] for label in CORRECTNESS_LABELS},
        "semantic_accuracy_answered": _rate(correctness["correct"], len(answerable)),
        "semantic_accuracy_all": _rate(correctness["correct"], n_answerable or 0),
        "judge": {
            "errors": [r.id for r in judged if r.error],
            "near_context_limit": [r.id for r in judged if r.near_context_limit],
            "seconds_mean": round(statistics.mean(r.seconds for r in judged), 2)
            if judged
            else None,
        },
    }
