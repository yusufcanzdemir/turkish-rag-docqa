from rag_assistant.chunking.base import Chunk
from rag_assistant.evaluation import parse_eval_set
from rag_assistant.evaluation.answer_eval import run_answers, summarize_answers
from rag_assistant.generation import RAGPipeline
from rag_assistant.generation.ollama_client import LLMResponse
from rag_assistant.generation.prompts import NO_ANSWER
from rag_assistant.vectorstore.base import SearchResult


def _result(page: int, score: float) -> SearchResult:
    chunk = Chunk(
        chunk_id=f"ales-p{page:03d}-c00",
        source="ales.pdf",
        title="ALES",
        year=2026,
        page=page,
        section=None,
        section_title=None,
        text=f"metin sayfa {page}",
    )
    return SearchResult(chunk=chunk, score=score)


class FakeRetriever:
    """Low scores for questions containing 'hava' (layer-1 abstention), else pages 26 and 38."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        self.queries.append(query)
        if "hava" in query:
            return [_result(5, 0.5)]
        return [_result(26, 0.9), _result(38, 0.85)][:k]


class ScriptedLLM:
    """Returns prepared replies in order."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        return LLMResponse(
            self.replies.pop(0), prompt_tokens=10, completion_tokens=5, total_seconds=0
        )


def _answerable(qid: str, question: str, **extra: object) -> dict:
    return {
        "id": qid,
        "question": question,
        "type": "table",
        "answerable": True,
        "reference_answer": "0,50",
        "key_facts": ["0,50"],
        "gold_sources": [{"file": "ales.pdf", "page": 26}],
        **extra,
    }


def _unanswerable(qid: str, question: str) -> dict:
    return {"id": qid, "question": question, "type": "unanswerable", "answerable": False}


def _run(questions: list[dict], replies: list[str]) -> list:
    retriever = FakeRetriever()
    pipeline = RAGPipeline(retriever, ScriptedLLM(replies), top_k=2, min_score=0.8)
    return run_answers(parse_eval_set({"questions": questions}), pipeline)


def test_correct_answer_with_gold_citation() -> None:
    [record] = _run([_answerable("q1", "Ağırlık?")], ["Ağırlık 0,50'dir [1]."])

    assert record.key_facts_found == ["0,50"]
    assert record.cited == ["ales.pdf p.26"]
    assert record.cited_gold is True
    assert record.citation_precision == 1.0
    assert record.strict_correct is True
    assert record.contexts == ["metin sayfa 26", "metin sayfa 38"]


def test_correct_fact_with_wrong_citation_is_not_strictly_correct() -> None:
    [record] = _run([_answerable("q1", "Ağırlık?")], ["Ağırlık 0,50'dir [2]."])

    assert record.key_facts_missing == []
    assert record.cited_gold is False
    assert record.citation_precision == 0.0
    assert record.strict_correct is False


def test_abstention_layers_and_false_abstention() -> None:
    records = _run(
        [
            _answerable("q1", "Ağırlık?"),
            _unanswerable("q2", "Yarın hava nasıl?"),
            _unanswerable("q3", "KPSS ne zaman?"),
        ],
        [NO_ANSWER, NO_ANSWER],  # q2 never reaches the LLM (layer 1)
    )

    assert [r.abstain_reason for r in records] == ["llm", "low_score", "llm"]
    assert records[0].key_facts_missing == ["0,50"]
    assert records[0].cited_gold is None

    summary = summarize_answers(records)
    assert summary["answerable"]["false_abstention_rate"] == 1.0
    assert summary["unanswerable"]["correct_abstention_rate"] == 1.0
    assert summary["unanswerable"]["abstained_by_layer"] == {"low_score": 1, "llm": 1}
    assert summary["failures"]["false_abstentions"] == ["q1"]


def test_hallucinated_answer_to_unanswerable_question_is_reported() -> None:
    records = _run([_unanswerable("q1", "KPSS ne zaman?")], ["KPSS 5 Temmuz'da [1]."])

    summary = summarize_answers(records)
    assert summary["unanswerable"]["answered"] == ["q1"]
    assert summary["unanswerable"]["correct_abstention_rate"] == 0.0


def test_multi_turn_question_is_answered_after_its_history() -> None:
    question = _answerable(
        "q1", "Bunlardan sözel ağırlık?", type="multi_turn", history=["ALES puan türleri?"]
    )
    replies = [
        "Sayısal, sözel ve eşit ağırlık [1].",  # answer to the history question
        "ALES eşit ağırlık puanında sözel testin ağırlığı kaç?",  # rewrite
        "0,50 [1].",  # final answer
    ]

    [record] = _run([question], replies)

    assert record.history == [
        {"question": "ALES puan türleri?", "answer": "Sayısal, sözel ve eşit ağırlık [1]."}
    ]
    assert record.rewritten_question == "ALES eşit ağırlık puanında sözel testin ağırlığı kaç?"
    assert record.strict_correct is True
    assert record.to_dict()["strict_correct"] is True


def test_ranking_and_gate_scores_are_recorded() -> None:
    class RerankedRetriever(FakeRetriever):
        """Reranker scores as ``score``, the dense cosine as ``gate_score``."""

        def retrieve(self, query: str, k: int) -> list[SearchResult]:
            return [
                SearchResult(_result(26, 0.0).chunk, score=0.97, gate_score=0.83),
                SearchResult(_result(38, 0.0).chunk, score=0.12, gate_score=0.83),
            ][:k]

    pipeline = RAGPipeline(RerankedRetriever(), ScriptedLLM(["Ağırlık 0,50'dir [1]."]), top_k=2)
    [record] = run_answers(parse_eval_set({"questions": [_answerable("q1", "Ağırlık?")]}), pipeline)

    assert record.top_score == 0.83  # layer-1 signal (dense cosine)
    assert record.scores == [0.97, 0.12]  # ranking scores (reranker)
    assert record.to_dict()["scores"] == [0.97, 0.12]
