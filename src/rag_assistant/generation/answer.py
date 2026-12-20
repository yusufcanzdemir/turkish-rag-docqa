"""Question answering: retrieve, abstain if needed, generate and resolve citations."""

import logging
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol

from rag_assistant.generation.citations import Citation, resolve_citations
from rag_assistant.generation.ollama_client import LLMResponse
from rag_assistant.generation.prompts import (
    NO_ANSWER,
    SYSTEM_PROMPT,
    Turn,
    build_messages,
    build_rewrite_messages,
)
from rag_assistant.retrieval.base import Retriever
from rag_assistant.utils.text import turkish_lower
from rag_assistant.vectorstore.base import SearchResult, abstention_score

logger = logging.getLogger(__name__)

# Paraphrased abstentions: the first sentence refers to the documents and negates presence.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s")
_MENTIONS_SOURCE = re.compile(r"doküman|bağlam|kılavuz|belge|metin")
_NEGATION = re.compile(
    r"yer al(m[ıa]|mamakta)|bulunm(uyor|amakta)|belirtilme(miş|mekte)|içerm(iyor|emekte)|bilgi yok"
)

# A rewritten question much longer than this is treated as a failed rewrite.
_MAX_REWRITE_LENGTH = 400


class LLM(Protocol):
    """Interface every LLM client must follow."""

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        """Return the model's answer to a list of chat messages."""
        ...


@dataclass
class Answer:
    """Result of answering one question.

    Attributes:
        question: The question as asked by the user.
        quote: Text from an earlier answer the user replied to, if any.
        text: Final answer text (``NO_ANSWER`` when abstaining).
        abstained: True if the system said it does not know.
        abstain_reason: "low_score" (layer 1, no LLM call), "llm" (layer 2) or None.
        rewritten_question: Standalone version of a follow-up question used for retrieval
            and generation; None if the question was used as asked.
        citations: Sources referenced in the answer.
        invalid_citations: Marker numbers that point to no retrieved chunk.
        retrieved: All chunks retrieved for the question.
        timings: Seconds per stage ("rewrite", "retrieval", "generation", "total").
        llm: Raw LLM response of the answer step, None if the LLM was not called.
        support: How strongly the best retrieved chunk matches the question ("high", "medium",
            "low"; see ``support_level``); None when abstaining or when the pipeline has no
            support thresholds.
        model: Name of the LLM that wrote the answer; None if no LLM was called.
    """

    question: str
    text: str
    abstained: bool
    abstain_reason: str | None
    rewritten_question: str | None = None
    quote: str | None = None
    citations: list[Citation] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    retrieved: list[SearchResult] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    llm: LLMResponse | None = None
    support: str | None = None
    model: str | None = None


@dataclass(frozen=True)
class AnswerEvent:
    """One step of answering a question, for showing progress while the answer is written.

    Attributes:
        kind: "stage" (``text`` = "rewrite", "retrieval" or "generation" starts), "rewritten"
            (``text`` = the standalone question), "token" (``text`` = a piece of the answer)
            or "done" (``answer`` = the final result, always the last event).
        text: Payload of "stage", "rewritten" and "token" events.
        answer: The final answer, only in the "done" event.
    """

    kind: str
    text: str | None = None
    answer: Answer | None = None


def _final(events: Iterator[AnswerEvent]) -> Answer:
    """Run an event stream to its end and return the answer of its "done" event."""
    for event in events:
        if event.kind == "done":
            return event.answer
    raise RuntimeError("The answer stream ended without a result")


def is_no_answer(text: str) -> bool:
    """Detect an LLM abstention, including paraphrases of ``NO_ANSWER``.

    The model often rephrases the required sentence ("Verilen dokümanlarda ... yer
    almamaktadır."). An answer counts as an abstention if it contains ``NO_ANSWER`` or
    if its first sentence says that the documents/context do not contain the information.
    """
    lowered = turkish_lower(text)
    if turkish_lower(NO_ANSWER.rstrip(".")) in lowered:
        return True
    first_sentence = _SENTENCE_END.split(lowered, maxsplit=1)[0]
    return bool(_MENTIONS_SOURCE.search(first_sentence) and _NEGATION.search(first_sentence))


def clean_rewrite(text: str, original: str) -> str:
    """Take the first line of a rewrite, strip quotes; fall back to the original if unusable.

    A rewrite that is not a question (no trailing "?") is rejected: small models sometimes
    answer the question instead of rewriting it, and such an answer may be invented
    (Phase 5 experiment). Falling back to the original question is always safe.
    """
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    candidate = lines[0].strip("\"'“”‘’ ") if lines else ""
    if not candidate or len(candidate) > _MAX_REWRITE_LENGTH or not candidate.endswith("?"):
        return original
    return candidate


@dataclass(frozen=True)
class SupportThresholds:
    """Reranker-score bands of the source-support indicator.

    Attributes:
        high: Top reranker score at or above which support is "high".
        low: Top reranker score below which support is "low"; in between it is "medium".
    """

    high: float
    low: float

    def __post_init__(self) -> None:
        """Reject bands in the wrong order."""
        if not 0.0 <= self.low <= self.high:
            raise ValueError(f"Support thresholds need 0 <= low <= high, got {self}")


def support_level(score: float, thresholds: SupportThresholds) -> str:
    """Band of a top reranker score: "high", "medium" or "low".

    A weak signal (D-036: on the 148 ÖSYM questions the top reranker score separates correct
    from other answers with AUC 0.66): it tells the user how well the sources match the
    question, not whether the answer is right.
    """
    if score >= thresholds.high:
        return "high"
    return "medium" if score >= thresholds.low else "low"


def with_quote(question: str, quote: str | None) -> str:
    """Fallback query when a quote cannot be merged by rewriting: question + quoted text."""
    return f"{question} (Alıntı: {quote})" if quote else question


def fallback_query(question: str, history: list[Turn], quote: str | None = None) -> str:
    """Query used when a follow-up rewrite is rejected: the user's own words only.

    The previous question is put in front of the follow-up, so that what "bunlar" or "orada"
    refers to still reaches retrieval ("Bir nöron hangi kısımlardan oluşur? Bunlardan hangisi
    çekirdeği bulundurur?"). Nothing generated by the LLM is used, so nothing can be invented.
    """
    query = with_quote(question, quote)
    return f"{history[-1].question} {query}" if history else query


_WORD = re.compile(r"\w+")
_APOSTROPHES = "'’"
_OPENERS = {"peki", "ya", "ve", "ama"}  # follow-up openers, never names
_NAME_PREFIX = 5  # Turkish suffixes change word endings: "Hacettepe'de" ~ "Hacettepe Üniversitesi"


def question_names(question: str) -> list[str]:
    """Names the question gives itself: the subject a rewrite must not replace.

    In Turkish orthography these are recognisable without a model: acronyms (YKS, KTÜ),
    proper nouns that take a suffix after an apostrophe ("Hacettepe'de", "ALES'te") and
    capitalised words after the first one ("... Koç Üniversitesi ..."). The capitalised first
    word is a name only when a capitalised word follows ("Koç Üniversitesi ..."), unless it is a
    follow-up opener ("Peki", "Ya").
    """
    matches = [m for m in _WORD.finditer(question) if not m.group().isdigit()]
    names = []
    for i, match in enumerate(matches):
        word = match.group()
        next_char = question[match.end() : match.end() + 1]
        acronym = len(word) >= 2 and word.isupper()
        suffixed = bool(next_char) and next_char in _APOSTROPHES
        if i == 0:
            following = matches[1].group() if len(matches) > 1 else ""
            capitalised = (
                word[0].isupper()
                and turkish_lower(word) not in _OPENERS
                and following[:1].isupper()
                and not following.isupper()
            )
        else:
            capitalised = word[0].isupper()
        if acronym or suffixed or capitalised:
            names.append(word)
    return names


def _keeps(name: str, words: list[str]) -> bool:
    """True if a word starts with the first letters of ``name`` (suffixes differ)."""
    key = turkish_lower(name)[:_NAME_PREFIX]
    return any(word.startswith(key) for word in words)


def _words(text: str) -> list[str]:
    return [turkish_lower(w) for w in _WORD.findall(text)]


# Words that do not ask anything of their own in a short follow-up ("Peki ALES'te durum ne?").
_FILLER = _OPENERS | {"ne", "nasıl", "nedir", "durum", "için", "mi", "mı", "mu", "mü", "de", "da"}
_SUFFIX = re.compile(r"[\'’]\w+")


def _elliptical(question: str) -> bool:
    """True if the question is only names and filler words: "Peki ALES'te?", "Ya YKS?"."""
    names = question_names(question)
    rest = [
        word
        for word in _words(_SUFFIX.sub("", question))
        if word not in _FILLER and not any(_keeps(name, [word]) for name in names)
    ]
    return bool(names) and not rest


def swap_subject(question: str, history: list[Turn]) -> str | None:
    """The earlier question asked about this question's subject, for an elliptical follow-up.

    "Peki ALES'te?" after "YKS başvuru ücreti ne kadar?" asks the same about another exam: the
    earlier question with its name replaced, "ALES başvuru ücreti ne kadar?". The earlier
    question is the last one that was not elliptical itself. Returns None unless the question
    has exactly one name and exactly one name of the earlier question is missing from it.
    """
    names = question_names(question)
    if len(names) != 1 or not _elliptical(question):
        return None
    earlier = next((t.question for t in reversed(history) if not _elliptical(t.question)), None)
    if earlier is None:
        return None
    own = _words(question)
    old = [name for name in question_names(earlier) if not _keeps(name, own)]
    if len(old) != 1:
        return None
    pattern = re.compile(re.escape(old[0]) + r"(?:/\d+)?(?:['’]\w+)?")
    return pattern.sub(names[0], earlier, count=1)


def choose_query(
    question: str, rewrite_text: str, history: list[Turn], quote: str | None = None
) -> str:
    """Pick the retrieval query from the LLM's rewrite of a follow-up.

    1. A rewrite that is not a usable question falls back to the user's own words
       (``fallback_query``, D-035).
    2. A rewrite that drops a name the question gave itself replaced the subject: after an ALES
       conversation, "YKS başvuru ücreti ne kadar?" came back as the earlier ALES question.
    3. If the question moves to a subject the conversation has not mentioned, the rewrite must
       not bring back an acronym of the earlier subject ("YKS'de giriş belgesi ...?" after ALES
       became "ALES ve YKS sınavlarına ...?"). Only acronyms: a short follow-up such as
       "Peki Hacettepe'de?" rightly takes the program name from the conversation.

    In cases 2 and 3 the question names its own subject, so it is used as written (D-039);
    an elliptical one ("Peki ALES'te?") becomes the earlier question about the new subject
    (``swap_subject``, D-040).
    """
    fallback = fallback_query(question, history, quote)
    candidate = clean_rewrite(rewrite_text, fallback)
    if candidate == fallback:
        return candidate
    names = question_names(question)
    rewrite_words = _words(candidate)
    missing = [name for name in names if not _keeps(name, rewrite_words)]
    if missing:
        logger.info("Rewrite %r dropped %s; using the question as written", candidate, missing)
        return _own_words(question, history, quote)
    earlier = _words(" ".join(f"{t.question} {t.answer}" for t in history))
    if names and not any(_keeps(name, earlier) for name in names):
        own = _words(question)
        carried = [
            name
            for name in question_names(candidate)
            if name.isupper() and not _keeps(name, own) and _keeps(name, earlier)
        ]
        if carried:
            logger.info(
                "Rewrite %r brought back %s from the conversation; using the question as written",
                candidate,
                carried,
            )
            return _own_words(question, history, quote)
    return candidate


def _own_words(question: str, history: list[Turn], quote: str | None) -> str:
    """Query from the user's words when the rewrite replaced the subject (D-039, D-040)."""
    swapped = None if quote else swap_subject(question, history)
    if swapped:
        logger.info("Elliptical follow-up %r: asking %r", question, swapped)
        return swapped
    return with_quote(question, quote)


class RAGPipeline:
    """Conversational question answering with a two-layer "I don't know".

    Follow-up questions are first rewritten into standalone questions using the last
    ``max_history_turns`` turns, because the retriever only sees the question text.
    Layer 1: if the best retrieval score is below ``min_score`` the LLM is not
    called. Layer 2: the prompt tells the LLM to answer with ``NO_ANSWER`` when
    the context is insufficient.

    Args:
        retriever: Retrieval strategy.
        llm: LLM client.
        top_k: Number of chunks given to the LLM.
        min_score: Retrieval score threshold for layer 1 (0 disables it).
        rewrite_followups: Rewrite questions that come with a history.
        max_history_turns: Number of most recent turns used for rewriting.
        system_prompt: System prompt of the answer step (see ``prompts.SYSTEM_PROMPTS``).
        support: Bands of the source-support indicator, applied to the score of the best
            retrieved chunk (must be a reranker score); None disables the indicator.
    """

    def __init__(
        self,
        retriever: Retriever,
        llm: LLM,
        top_k: int = 5,
        min_score: float = 0.0,
        rewrite_followups: bool = True,
        max_history_turns: int = 3,
        system_prompt: str = SYSTEM_PROMPT,
        support: SupportThresholds | None = None,
    ) -> None:
        """Store the components."""
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score
        self.rewrite_followups = rewrite_followups
        self.max_history_turns = max_history_turns
        self.system_prompt = system_prompt
        self.support = support

    def rewrite(self, question: str, history: list[Turn], quote: str | None = None) -> str:
        """Turn a follow-up (or a reply to a quote) into a standalone question.

        If the rewrite is unusable, the previous question and the quote are combined with the
        question instead (``fallback_query``), so their context still reaches retrieval; if it
        drops a name the question gave itself, the question is used as written (``choose_query``).
        """
        recent = history[-self.max_history_turns :] if self.max_history_turns > 0 else []
        response = self.llm.chat(build_rewrite_messages(question, recent, quote))
        return choose_query(question, response.text, recent, quote)

    def answer(
        self,
        question: str,
        history: list[Turn] | None = None,
        quote: str | None = None,
        llm: LLM | None = None,
    ) -> Answer:
        """Answer a question with citations, or abstain.

        Args:
            question: The user's question.
            history: Earlier turns of the conversation, oldest first.
            quote: Text from an earlier answer the user is replying to.
            llm: Write the answer with this LLM instead of the pipeline's (the rewrite of a
                follow-up still uses the pipeline's LLM).
        """
        return _final(self.answer_events(question, history, quote, llm=llm, stream=False))

    def answer_events(
        self,
        question: str,
        history: list[Turn] | None = None,
        quote: str | None = None,
        llm: LLM | None = None,
        stream: bool = True,
    ) -> Iterator[AnswerEvent]:
        """Answer a question step by step (see ``AnswerEvent``); the last event is "done".

        With ``stream`` the answer arrives in "token" events while the LLM writes it (if the
        LLM has ``chat_stream``; otherwise as one piece). Without it the LLM is called exactly
        as in ``answer``, which is this method run to its end. Closing the iterator stops a
        running generation.

        Args:
            question: The user's question.
            history: Earlier turns of the conversation, oldest first.
            quote: Text from an earlier answer the user is replying to.
            llm: Write the answer with this LLM instead of the pipeline's.
            stream: Deliver the answer text while it is generated.
        """
        start = time.perf_counter()
        timings: dict[str, float] = {}
        quote = " ".join(quote.split()) if quote else None

        query = with_quote(question, quote)
        uses_history = bool(history) and self.max_history_turns > 0
        if (uses_history or quote) and self.rewrite_followups:
            yield AnswerEvent("stage", "rewrite")
            query = self.rewrite(question, history or [], quote)
            timings["rewrite"] = time.perf_counter() - start
        rewritten = query if query != question else None
        if rewritten:
            yield AnswerEvent("rewritten", rewritten)

        yield AnswerEvent("stage", "retrieval")
        stage = time.perf_counter()
        results = self.retriever.retrieve(query, self.top_k)
        timings["retrieval"] = time.perf_counter() - stage
        yield from self._generate(
            question, results, rewritten, quote, timings, start, llm or self.llm, stream
        )

    def answer_from_results(
        self,
        question: str,
        results: list[SearchResult],
        rewritten_question: str | None = None,
        quote: str | None = None,
        timings: dict[str, float] | None = None,
        start: float | None = None,
        llm: LLM | None = None,
    ) -> Answer:
        """Answer from already retrieved chunks: layer-1 check, generation, citations.

        The second half of ``answer``. Called directly to replay the retrieved contexts of an
        earlier run with another LLM (Phase 13), so that only the generator differs.

        Args:
            question: The user's question as asked.
            results: Retrieved chunks, best first.
            rewritten_question: Standalone question used for retrieval and generation, if the
                question was rewritten.
            quote: Quoted text the user replied to, if any.
            timings: Timings of earlier stages; "generation" and "total" are added.
            start: ``time.perf_counter()`` at the start of the request (for "total").
            llm: Write the answer with this LLM instead of the pipeline's.
        """
        return _final(
            self._generate(
                question,
                results,
                rewritten_question,
                quote,
                timings,
                start,
                llm or self.llm,
                stream=False,
            )
        )

    def _generate(
        self,
        question: str,
        results: list[SearchResult],
        rewritten_question: str | None,
        quote: str | None,
        timings: dict[str, float] | None,
        start: float | None,
        llm: LLM,
        stream: bool,
    ) -> Iterator[AnswerEvent]:
        """Layer-1 check, generation (streamed or not) and citations; ends with "done"."""
        start = time.perf_counter() if start is None else start
        timings = dict(timings or {})
        query = rewritten_question or with_quote(question, quote)
        base = {
            "question": question,
            "quote": quote,
            "rewritten_question": rewritten_question,
            "retrieved": results,
        }

        if not results or abstention_score(results) < self.min_score:
            timings["total"] = time.perf_counter() - start
            answer = Answer(
                text=NO_ANSWER,
                abstained=True,
                abstain_reason="low_score",
                timings=timings,
                **base,
            )
            yield AnswerEvent("done", answer=answer)
            return

        yield AnswerEvent("stage", "generation")
        stage = time.perf_counter()
        messages = build_messages(query, results, self.system_prompt)
        response: LLMResponse | None = None
        if stream and hasattr(llm, "chat_stream"):
            pieces = llm.chat_stream(messages)
            try:
                for item in pieces:
                    if isinstance(item, LLMResponse):
                        response = item
                    else:
                        yield AnswerEvent("token", item)
            finally:
                pieces.close()  # stops the LLM when the caller closes this stream early
            if response is None:
                raise RuntimeError("The LLM stream ended without a final response")
        else:
            response = llm.chat(messages)
            if stream:
                yield AnswerEvent("token", response.text)
        text = response.text.strip()
        model = getattr(llm, "model", None)
        timings["generation"] = time.perf_counter() - stage
        timings["total"] = time.perf_counter() - start

        if is_no_answer(text):
            answer = Answer(
                text=NO_ANSWER,
                abstained=True,
                abstain_reason="llm",
                timings=timings,
                llm=response,
                model=model,
                **base,
            )
            yield AnswerEvent("done", answer=answer)
            return

        citations, invalid = resolve_citations(text, results)
        answer = Answer(
            text=text,
            abstained=False,
            abstain_reason=None,
            citations=citations,
            invalid_citations=invalid,
            timings=timings,
            llm=response,
            support=support_level(results[0].score, self.support) if self.support else None,
            model=model,
            **base,
        )
        yield AnswerEvent("done", answer=answer)
