"""Follow-up question rewriting (conversation memory), with fake retriever and LLM."""

import pytest

from rag_assistant.chunking.base import Chunk
from rag_assistant.generation.answer import RAGPipeline, clean_rewrite
from rag_assistant.generation.ollama_client import LLMResponse
from rag_assistant.generation.prompts import Turn, build_rewrite_messages
from rag_assistant.vectorstore.base import SearchResult

HISTORY = [
    Turn("Ortaöğretimi bitirdim, YKS'ye başvurabilir miyim?", "Evet, başvurabilirsiniz [1].")
]
FOLLOW_UP = "Peki şu an yapmam gerekenler neler?"
STANDALONE = "Ortaöğretimi bitirmiş bir aday YKS'ye başvurmak için neler yapmalıdır?"


def _result() -> SearchResult:
    chunk = Chunk("yks-p005-c00", "yks.pdf", "2026 YKS Kılavuzu", 2026, 5, "2.1", None, "metin")
    return SearchResult(chunk=chunk, score=0.9)


class RecordingRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        self.queries.append(query)
        return [_result()]


class ScriptedLLM:
    """Returns the given texts in order (rewrite first, then the answer)."""

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        self.calls.append(messages)
        return LLMResponse(self.texts.pop(0), 10, 5, 0.1)


def test_follow_up_is_rewritten_before_retrieval_and_generation() -> None:
    retriever = RecordingRetriever()
    llm = ScriptedLLM(f'"{STANDALONE}"', "Başvuru formunu doldurmalısınız [1].")
    pipeline = RAGPipeline(retriever, llm, rewrite_followups=True, max_history_turns=3)

    answer = pipeline.answer(FOLLOW_UP, HISTORY)

    assert retriever.queries == [STANDALONE]
    assert answer.question == FOLLOW_UP
    assert answer.rewritten_question == STANDALONE
    assert STANDALONE in llm.calls[1][1]["content"]  # the answer prompt uses the rewrite
    assert {"rewrite", "retrieval", "generation", "total"} <= set(answer.timings)


def test_unchanged_rewrite_is_not_reported() -> None:
    llm = ScriptedLLM(FOLLOW_UP, "Cevap [1].")
    answer = RAGPipeline(RecordingRetriever(), llm).answer(FOLLOW_UP, HISTORY)
    assert answer.rewritten_question is None


def test_no_history_means_no_rewrite_call() -> None:
    llm = ScriptedLLM("Cevap [1].")
    RAGPipeline(RecordingRetriever(), llm, rewrite_followups=True).answer("Soru?")
    assert len(llm.calls) == 1


def test_rewrite_can_be_disabled() -> None:
    retriever = RecordingRetriever()
    llm = ScriptedLLM("Cevap [1].")
    RAGPipeline(retriever, llm, rewrite_followups=False).answer(FOLLOW_UP, HISTORY)
    assert retriever.queries == [FOLLOW_UP]
    assert len(llm.calls) == 1


def test_only_recent_turns_are_used() -> None:
    history = [Turn(f"soru {i}", f"cevap {i}") for i in range(5)]
    llm = ScriptedLLM("yeni soru", "Cevap [1].")
    RAGPipeline(RecordingRetriever(), llm, max_history_turns=2).answer("Peki?", history)
    prompt = llm.calls[0][1]["content"]
    assert "soru 3" in prompt and "soru 4" in prompt and "soru 2" not in prompt


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (f'"{STANDALONE}"', STANDALONE),
        (f"“{STANDALONE}”", STANDALONE),
        (f"{STANDALONE}\nAçıklama: geçmişten sınav adı eklendi.", STANDALONE),
        # Real failure: the model answered (and invented) instead of rewriting.
        ("Sınava giriş belgesi kaybedilirse en yakın ALES merkezine gidilmelidir.", "orijinal"),
        ("", "orijinal"),
        ("x" * 401, "orijinal"),
    ],
)
def test_clean_rewrite(raw: str, expected: str) -> None:
    assert clean_rewrite(raw, "orijinal") == expected


def test_rewrite_prompt_lists_history_and_shortens_long_answers() -> None:
    messages = build_rewrite_messages("Peki?", [Turn("Soru", "uzun " * 300)])
    user = messages[1]["content"]
    assert user.startswith("Sohbet geçmişi:\nKullanıcı: Soru\nAsistan: uzun")
    assert "…" in user
    assert user.endswith("Son soru: Peki?\n\nTek başına soru:")


# --- quoting -------------------------------------------------------------------------------

QUOTE = "Aday Başvuru Formunu eksiksiz doldurmalıdır"


def test_quote_is_used_for_rewriting_even_without_history() -> None:
    retriever = RecordingRetriever()
    llm = ScriptedLLM("YKS Aday Başvuru Formu nasıl doldurulur?", "Formu ... doldurun [1].")
    answer = RAGPipeline(retriever, llm).answer("Bunu nasıl dolduracağım?", quote=QUOTE)

    assert f"Alıntılanan metin: {QUOTE}" in llm.calls[0][1]["content"]
    assert retriever.queries == ["YKS Aday Başvuru Formu nasıl doldurulur?"]
    assert answer.quote == QUOTE


def test_failed_rewrite_keeps_the_quote_in_the_query() -> None:
    retriever = RecordingRetriever()
    llm = ScriptedLLM("Form şöyle doldurulur.", "Cevap [1].")  # not a question -> rejected
    RAGPipeline(retriever, llm).answer("Bunu nasıl dolduracağım?", quote=QUOTE)
    assert retriever.queries == [f"Bunu nasıl dolduracağım? (Alıntı: {QUOTE})"]


def test_quote_without_rewriting_is_appended_to_the_query() -> None:
    retriever = RecordingRetriever()
    llm = ScriptedLLM("Cevap [1].")
    answer = RAGPipeline(retriever, llm, rewrite_followups=False).answer("Bu ne?", quote=" a\n b ")
    assert retriever.queries == ["Bu ne? (Alıntı: a b)"]
    assert answer.rewritten_question == "Bu ne? (Alıntı: a b)"


def test_failed_rewrite_falls_back_to_previous_question_plus_follow_up() -> None:
    retriever = RecordingRetriever()
    # The m015 case: the model describes the question instead of asking it -> rejected.
    llm = ScriptedLLM("Bunlardan hangisinin çekirdeği bulundurduğu soruluyor.", "Cevap [1].")
    answer = RAGPipeline(retriever, llm).answer(FOLLOW_UP, HISTORY)
    assert retriever.queries == [f"{HISTORY[0].question} {FOLLOW_UP}"]
    assert answer.rewritten_question == f"{HISTORY[0].question} {FOLLOW_UP}"


def test_fallback_uses_only_the_most_recent_question() -> None:
    history = [Turn("Eski soru?", "a"), Turn("Son soru?", "b")]
    retriever = RecordingRetriever()
    llm = ScriptedLLM("geçersiz", "Cevap [1].")
    RAGPipeline(retriever, llm).answer("Peki bu?", history, quote="alıntı")
    assert retriever.queries == ["Son soru? Peki bu? (Alıntı: alıntı)"]
