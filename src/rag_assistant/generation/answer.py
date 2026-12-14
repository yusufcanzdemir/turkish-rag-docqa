"""Question answering: retrieve, abstain if needed, generate and resolve citations."""

import re
import time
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


def with_quote(question: str, quote: str | None) -> str:
    """Fallback query when a quote cannot be merged by rewriting: question + quoted text."""
    return f"{question} (Alıntı: {quote})" if quote else question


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
    ) -> None:
        """Store the components."""
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score
        self.rewrite_followups = rewrite_followups
        self.max_history_turns = max_history_turns
        self.system_prompt = system_prompt

    def rewrite(self, question: str, history: list[Turn], quote: str | None = None) -> str:
        """Turn a follow-up (or a reply to a quote) into a standalone question.

        If the rewrite is unusable, the question is returned with the quote appended,
        so the quoted text still reaches retrieval.
        """
        recent = history[-self.max_history_turns :] if self.max_history_turns > 0 else []
        response = self.llm.chat(build_rewrite_messages(question, recent, quote))
        return clean_rewrite(response.text, with_quote(question, quote))

    def answer(
        self, question: str, history: list[Turn] | None = None, quote: str | None = None
    ) -> Answer:
        """Answer a question with citations, or abstain.

        Args:
            question: The user's question.
            history: Earlier turns of the conversation, oldest first.
            quote: Text from an earlier answer the user is replying to.
        """
        start = time.perf_counter()
        timings: dict[str, float] = {}
        quote = " ".join(quote.split()) if quote else None

        query = with_quote(question, quote)
        uses_history = bool(history) and self.max_history_turns > 0
        if (uses_history or quote) and self.rewrite_followups:
            query = self.rewrite(question, history or [], quote)
            timings["rewrite"] = time.perf_counter() - start
        rewritten = query if query != question else None

        stage = time.perf_counter()
        results = self.retriever.retrieve(query, self.top_k)
        timings["retrieval"] = time.perf_counter() - stage
        return self.answer_from_results(
            question,
            results,
            rewritten_question=rewritten,
            quote=quote,
            timings=timings,
            start=start,
        )

    def answer_from_results(
        self,
        question: str,
        results: list[SearchResult],
        rewritten_question: str | None = None,
        quote: str | None = None,
        timings: dict[str, float] | None = None,
        start: float | None = None,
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
        """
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
            return Answer(
                text=NO_ANSWER,
                abstained=True,
                abstain_reason="low_score",
                timings=timings,
                **base,
            )

        stage = time.perf_counter()
        response = self.llm.chat(build_messages(query, results, self.system_prompt))
        text = response.text.strip()
        timings["generation"] = time.perf_counter() - stage
        timings["total"] = time.perf_counter() - start

        if is_no_answer(text):
            return Answer(
                text=NO_ANSWER,
                abstained=True,
                abstain_reason="llm",
                timings=timings,
                llm=response,
                **base,
            )

        citations, invalid = resolve_citations(text, results)
        return Answer(
            text=text,
            abstained=False,
            abstain_reason=None,
            citations=citations,
            invalid_citations=invalid,
            timings=timings,
            llm=response,
            **base,
        )
