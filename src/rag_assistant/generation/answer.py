"""Question answering: retrieve, abstain if needed, generate and resolve citations."""

import re
import time
from dataclasses import dataclass, field
from typing import Protocol

from rag_assistant.generation.citations import Citation, resolve_citations
from rag_assistant.generation.ollama_client import LLMResponse
from rag_assistant.generation.prompts import NO_ANSWER, build_messages
from rag_assistant.retrieval.base import Retriever
from rag_assistant.utils.text import turkish_lower
from rag_assistant.vectorstore.base import SearchResult

# Paraphrased abstentions: the first sentence refers to the documents and negates presence.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s")
_MENTIONS_SOURCE = re.compile(r"doküman|bağlam|kılavuz|belge|metin")
_NEGATION = re.compile(
    r"yer al(m[ıa]|mamakta)|bulunm(uyor|amakta)|belirtilme(miş|mekte)|içerm(iyor|emekte)|bilgi yok"
)


class LLM(Protocol):
    """Interface every LLM client must follow."""

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        """Return the model's answer to a list of chat messages."""
        ...


@dataclass
class Answer:
    """Result of answering one question.

    Attributes:
        question: The question.
        text: Final answer text (``NO_ANSWER`` when abstaining).
        abstained: True if the system said it does not know.
        abstain_reason: "low_score" (layer 1, no LLM call), "llm" (layer 2) or None.
        citations: Sources referenced in the answer.
        invalid_citations: Marker numbers that point to no retrieved chunk.
        retrieved: All chunks retrieved for the question.
        timings: Seconds spent per stage ("retrieval", "generation", "total").
        llm: Raw LLM response, None if the LLM was not called.
    """

    question: str
    text: str
    abstained: bool
    abstain_reason: str | None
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


class RAGPipeline:
    """Two-layer "I don't know" question answering over retrieved chunks.

    Layer 1: if the best retrieval score is below ``min_score`` the LLM is not
    called. Layer 2: the prompt tells the LLM to answer with ``NO_ANSWER`` when
    the context is insufficient.

    Args:
        retriever: Retrieval strategy.
        llm: LLM client.
        top_k: Number of chunks given to the LLM.
        min_score: Retrieval score threshold for layer 1 (0 disables it).
    """

    def __init__(self, retriever: Retriever, llm: LLM, top_k: int = 5, min_score: float = 0.0):
        """Store the components."""
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score

    def answer(self, question: str) -> Answer:
        """Answer a question with citations, or abstain."""
        start = time.perf_counter()
        results = self.retriever.retrieve(question, self.top_k)
        retrieval_seconds = time.perf_counter() - start

        if not results or results[0].score < self.min_score:
            return Answer(
                question=question,
                text=NO_ANSWER,
                abstained=True,
                abstain_reason="low_score",
                retrieved=results,
                timings={"retrieval": retrieval_seconds, "total": retrieval_seconds},
            )

        response = self.llm.chat(build_messages(question, results))
        text = response.text.strip()
        total = time.perf_counter() - start
        timings = {
            "retrieval": retrieval_seconds,
            "generation": total - retrieval_seconds,
            "total": total,
        }

        if is_no_answer(text):
            return Answer(
                question=question,
                text=NO_ANSWER,
                abstained=True,
                abstain_reason="llm",
                retrieved=results,
                timings=timings,
                llm=response,
            )

        citations, invalid = resolve_citations(text, results)
        return Answer(
            question=question,
            text=text,
            abstained=False,
            abstain_reason=None,
            citations=citations,
            invalid_citations=invalid,
            retrieved=results,
            timings=timings,
            llm=response,
        )
