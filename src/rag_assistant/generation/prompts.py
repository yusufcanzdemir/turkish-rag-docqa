"""Prompt templates for grounded, cited answers in Turkish.

The prompt text is Turkish on purpose: the model should answer in Turkish, and
instructions in the same language as the documents work more reliably.
"""

from rag_assistant.vectorstore.base import SearchResult

# Exact sentence used for abstention, both by the score threshold and by the LLM.
NO_ANSWER = "Bu bilgi dokümanlarda yer almıyor."

SYSTEM_PROMPT = f"""Sen ÖSYM belgelerine dayanarak soruları yanıtlayan bir asistansın.

Kurallar:
1. Yalnızca kullanıcının verdiği bağlamdaki bilgileri kullan. Kendi bilgini ekleme, tahmin yürütme.
2. Her bilgi cümlesinin sonuna dayandığı kaynağın numarasını köşeli parantez içinde yaz, \
örneğin [1] veya [2][3].
3. Bilgi belirli bir sınava aitse (YKS, ALES, YDS vb.) hangi sınava ait olduğunu belirt.
4. Bağlamdaki bir bilgi sorulandan farklı bir sınava, programa veya aday grubuna aitse \
onu genel bir kuralmış gibi sunma; ya kullanma ya da kime ait olduğunu açıkça belirt.
5. Bağlamda bulamadığın bir bilgi için "kılavuzda yer almıyor" gibi iddialarda bulunma; \
sana verilen parçaların belgenin tamamı olmadığını unutma.
6. Bağlam soruyu yanıtlamak için yeterli bilgi içermiyorsa yalnızca ve aynen şu cümleyi yaz, \
başka hiçbir şey ve kaynak numarası ekleme: "{NO_ANSWER}"
7. Kısa ve öz yanıtla: en fazla 6-8 cümle ya da madde. Açık ve doğru bir Türkçe kullan."""


def format_source_label(result: SearchResult) -> str:
    """Human-readable source description: document, page and section."""
    chunk = result.chunk
    label = f"{chunk.title}, sayfa {chunk.page}"
    if chunk.section:
        label += f", bölüm {chunk.section} {chunk.section_title or ''}".rstrip()
    return label


def format_context(results: list[SearchResult]) -> str:
    """Number the retrieved chunks as [1], [2], ... with their source labels."""
    blocks = [
        f"[{i}] Kaynak: {format_source_label(r)}\n{r.chunk.text}"
        for i, r in enumerate(results, start=1)
    ]
    return "\n\n".join(blocks)


def build_messages(question: str, results: list[SearchResult]) -> list[dict[str, str]]:
    """Build the chat messages for a question and its retrieved chunks."""
    user = f"Bağlam:\n\n{format_context(results)}\n\nSoru: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
