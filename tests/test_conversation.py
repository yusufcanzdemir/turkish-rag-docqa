"""Follow-up question rewriting (conversation memory), with fake retriever and LLM."""

import pytest

from rag_assistant.chunking.base import Chunk
from rag_assistant.generation.answer import (
    RAGPipeline,
    choose_query,
    clean_rewrite,
    question_names,
    swap_subject,
)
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


# --- names the question gives itself (D-039) -----------------------------------------------


@pytest.mark.parametrize(
    ("question", "names"),
    [
        ("YKS başvuru ücreti ne kadar?", ["YKS"]),
        ("2026 KPSS başvuruları ne zaman başlıyor?", ["KPSS"]),
        ("Hacettepe'de tıp kaç kişi alıyor?", ["Hacettepe"]),
        ("Koç Üniversitesi tıp taban puanı?", ["Koç", "Üniversitesi"]),
        ("Peki Koç'ta hazırlık var mı?", ["Koç"]),
        ("YDS/2 ne zaman yapılacak?", ["YDS"]),
        # follow-ups of the evaluation sets: no names of their own
        ("Peki kaç kişi alıyor?", []),
        ("Orada hazırlık okumak zorunlu mu?", []),
        ("Bunlardan hangisi çekirdeği bulundurur?", []),
        ("Ya eczacılık için?", []),
    ],
)
def test_question_names(question: str, names: list[str]) -> None:
    assert question_names(question) == names


ALES = [Turn("ALES eşit ağırlık puanında sözel testin ağırlığı nedir?", "0,50'dir [1].")]


def test_rewrite_that_replaces_the_subject_is_not_used() -> None:
    # Seen in the UI (Phase 16): a new YKS question came back as the earlier ALES question.
    rewrite = "2026 ALES eşit ağırlık puan türünde sözel testin ağırlığı nedir?"
    assert choose_query("YKS başvuru ücreti ne kadar?", rewrite, ALES) == (
        "YKS başvuru ücreti ne kadar?"
    )


@pytest.mark.parametrize(
    ("question", "rewrite"),
    [
        # names kept with other suffixes or extra context: accepted
        ("YKS başvuru ücreti ne kadar?", "2026 YKS başvuru ücreti ne kadar?"),
        ("Hacettepe'de tıp kaç kişi alıyor?", "Hacettepe Üniversitesi Tıp kaç öğrenci alıyor?"),
        # recorded rewrites of the evaluation sets: unchanged
        ("Peki kaç kişi alıyor?", "KTÜ Yönetim Bilişim Sistemleri'ne kabul edilen öğrenci sayısı?"),
        ("Ya eczacılık için?", "Eczacılık programları için başarı sırası şartı nedir?"),
    ],
)
def test_rewrite_that_keeps_the_names_is_used(question: str, rewrite: str) -> None:
    assert choose_query(question, rewrite, ALES) == rewrite


def test_subject_guard_keeps_the_quote() -> None:
    query = choose_query("KPSS'de bu nasıl?", "YKS'de form nasıl doldurulur?", ALES, quote="form")
    assert query == "KPSS'de bu nasıl? (Alıntı: form)"


def test_pipeline_retrieves_with_the_question_when_the_rewrite_drops_its_name() -> None:
    retriever = RecordingRetriever()
    llm = ScriptedLLM("2026 ALES sözel testin ağırlığı nedir?", "Cevap [1].")
    answer = RAGPipeline(retriever, llm).answer("YKS başvuru ücreti ne kadar?", ALES)
    assert retriever.queries == ["YKS başvuru ücreti ne kadar?"]
    assert answer.rewritten_question is None  # nothing changed, nothing to report


def test_rewrite_that_brings_back_the_earlier_exam_is_not_used() -> None:
    # Rewrite run of D-039 (s04): the earlier subject was added next to the new one.
    history = [Turn("ALES'te hangi puan türleri var?", "Sayısal, sözel ve eşit ağırlık [1].")]
    question = "YKS'de sınava giriş belgesi nereden alınır?"
    rewrite = "ALES ve YKS sınavlarına giriş belgesi nasıl alınır?"
    assert choose_query(question, rewrite, history) == question


def test_short_follow_up_with_a_new_name_may_take_context_from_the_conversation() -> None:
    history = [Turn("Koç Üniversitesi diş hekimliği taban puanı nedir?", "Puan ... [1].")]
    rewrite = "Hacettepe Üniversitesi Diş Hekimliği taban puanı nedir?"
    assert choose_query("Peki Hacettepe'de?", rewrite, history) == rewrite


def test_same_subject_may_repeat_the_conversation_acronym() -> None:
    history = [Turn("YKS'de sınav ücreti ne kadar?", "... [1].")]
    rewrite = "YKS'de geç başvuru ücreti ne kadar?"
    assert choose_query("YKS'de geç başvuru ücreti ne kadar?", rewrite, history) == rewrite


def test_elliptical_follow_up_asks_the_earlier_question_about_the_new_subject() -> None:
    history = [Turn("YKS başvuru ücreti ne kadar?", "... [1].")]
    bad_rewrite = "2026 YKS sınavında ALES'e girecek adayların başvuru ücreti ne kadar?"
    query = choose_query("Peki ALES'te?", bad_rewrite, history)
    assert query == "ALES başvuru ücreti ne kadar?"


def test_subject_swap_drops_the_old_name_suffix() -> None:
    history = [Turn("ALES'te sözel testin ağırlığı kaç?", "... [1].")]
    assert swap_subject("Peki YKS'de durum ne?", history) == "YKS sözel testin ağırlığı kaç?"


def test_subject_swap_skips_earlier_elliptical_questions() -> None:
    history = [
        Turn("YKS başvuru ücreti ne kadar?", "... [1]."),
        Turn("Peki ALES'te?", "... [1]."),
    ]
    assert swap_subject("Ya YDS?", history) == "YDS başvuru ücreti ne kadar?"


@pytest.mark.parametrize(
    "question",
    ["ALES ne zaman yapılır?", "Peki ALES'te ücret iadesi var mı?", "Peki bu ne demek?"],
)
def test_subject_swap_leaves_full_questions_alone(question: str) -> None:
    history = [Turn("YKS başvuru ücreti ne kadar?", "... [1].")]
    assert swap_subject(question, history) is None


def test_quoted_follow_up_is_not_swapped() -> None:
    history = [Turn("YKS başvuru ücreti ne kadar?", "... [1].")]
    bad_rewrite = "2026 YKS sınavında ALES'e girecek adayların başvuru ücreti ne kadar?"
    query = choose_query("Peki ALES'te?", bad_rewrite, history, quote="ALES ücreti")
    assert query.startswith("Peki ALES'te?")
