"""Prompt templates for grounded, cited answers in Turkish.

The prompt text is Turkish on purpose: the model should answer in Turkish, and
instructions in the same language as the documents work more reliably.
"""

from dataclasses import dataclass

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


# Variant of rule 4 for near-miss questions (another exam, year, university or programme than
# the one asked about). With the default prompt the model often answered with the information it
# found ("the documents are about YKS, not KPSS; YKS applications are ..."), a "soft refusal"
# that rule 4 allows (Phase 8, D-020). The strict variant asks for a plain refusal instead.
_STRICT_RULE_4 = (
    "4. Soru belirli bir sınav, yıl, üniversite veya program hakkındaysa ve bağlamda tam olarak o "
    "sınava, yıla, üniversiteye veya programa ait bilgi yoksa, başka bir sınavın, yılın veya "
    f'programın bilgisini verme; yalnızca ve aynen şu cümleyi yaz: "{NO_ANSWER}"'
)
_DEFAULT_RULE_4 = SYSTEM_PROMPT.split("\n4. ", 1)[1].split("\n5. ", 1)[0]

# Textbook variant (MEB biology books, configs/meb_biology.yaml): same grounding, citation and
# abstention rules; the exam-specific rules 3-4 become "keep to the concept and grade asked".
TEXTBOOK_SYSTEM_PROMPT = f"""Sen MEB ders kitaplarına dayanarak soruları yanıtlayan bir asistansın.

Kurallar:
1. Yalnızca kullanıcının verdiği bağlamdaki bilgileri kullan. Kendi bilgini ekleme, tahmin yürütme.
2. Her bilgi cümlesinin sonuna dayandığı kaynağın numarasını köşeli parantez içinde yaz, \
örneğin [1] veya [2][3].
3. Kavramları ders kitabındaki tanımlara ve terimlere sadık kalarak açıkla; örnek varsa kısaca ver.
4. Soru belirli bir kavram veya sınıf düzeyi hakkındaysa ve bağlamda tam olarak o kavrama ait \
bilgi yoksa, benzer bir kavramın bilgisini verme; yalnızca ve aynen şu cümleyi yaz: "{NO_ANSWER}"
5. Bağlamda bulamadığın bir bilgi için "kitapta yer almıyor" gibi iddialarda bulunma; \
sana verilen parçaların kitabın tamamı olmadığını unutma.
6. Bağlam soruyu yanıtlamak için yeterli bilgi içermiyorsa yalnızca ve aynen şu cümleyi yaz, \
başka hiçbir şey ve kaynak numarası ekleme: "{NO_ANSWER}"
7. Kısa ve öz yanıtla: en fazla 6-8 cümle ya da madde. Açık ve doğru bir Türkçe kullan."""

# Any uploaded document (web UI, D-034): the grounding, citation and refusal rules of the other
# prompts, worded for an arbitrary document.
DOCUMENT_SYSTEM_PROMPT = f"""Sen kullanıcının yüklediği belgeye dayanarak soruları yanıtlayan bir \
asistansın.

Kurallar:
1. Yalnızca kullanıcının verdiği bağlamdaki bilgileri kullan. Kendi bilgini ekleme, tahmin yürütme.
2. Her bilgi cümlesinin sonuna dayandığı kaynağın numarasını köşeli parantez içinde yaz, \
örneğin [1] veya [2][3].
3. Belgedeki tanımlara, terimlere ve sayılara sadık kal.
4. Soru belirli bir konu, kişi, tarih veya kurum hakkındaysa ve bağlamda tam olarak onunla ilgili \
bilgi yoksa, benzer bir konunun bilgisini verme; yalnızca ve aynen şu cümleyi yaz: "{NO_ANSWER}"
5. Bağlamda bulamadığın bir bilgi için "belgede yer almıyor" gibi iddialarda bulunma; \
sana verilen parçaların belgenin tamamı olmadığını unutma.
6. Bağlam soruyu yanıtlamak için yeterli bilgi içermiyorsa yalnızca ve aynen şu cümleyi yaz, \
başka hiçbir şey ve kaynak numarası ekleme: "{NO_ANSWER}"
7. Kısa ve öz yanıtla: en fazla 6-8 cümle ya da madde. Açık ve doğru bir Türkçe kullan."""

# System prompts selectable with ``generation.system_prompt`` in the config.
SYSTEM_PROMPTS = {
    "default": SYSTEM_PROMPT,
    "strict": SYSTEM_PROMPT.replace(f"4. {_DEFAULT_RULE_4}", _STRICT_RULE_4),
    "textbook": TEXTBOOK_SYSTEM_PROMPT,
    "document": DOCUMENT_SYSTEM_PROMPT,
}


def build_messages(
    question: str, results: list[SearchResult], system_prompt: str = SYSTEM_PROMPT
) -> list[dict[str, str]]:
    """Build the chat messages for a question and its retrieved chunks."""
    user = f"Bağlam:\n\n{format_context(results)}\n\nSoru: {question}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user},
    ]


# --- follow-up question rewriting ----------------------------------------------------------


@dataclass(frozen=True)
class Turn:
    """One earlier question-answer pair of the conversation."""

    question: str
    answer: str


# Earlier answers are shortened in the rewrite prompt; the topic is usually in the first lines.
MAX_HISTORY_ANSWER_CHARS = 500

REWRITE_SYSTEM_PROMPT = """Sana bir sohbet geçmişi ve kullanıcının son sorusu verilecek. \
Görevin, son soruyu sohbet geçmişini görmeyen birinin de anlayabileceği tek başına bir soruya \
dönüştürmek.

Kurallar:
1. Yalnızca yeniden yazılmış soruyu yaz. Açıklama, cevap, tırnak işareti veya başlık ekleme.
2. Son soruda eksik olan bağlamı (sınav adı, adayın durumu, konu) sohbet geçmişinden tamamla.
3. Son soru zaten tek başına anlaşılıyorsa ya da yeni bir konuya geçiyorsa onu değiştirmeden yaz.
4. Soruyu ASLA cevaplama. Çıktın her zaman soru işaretiyle biten bir soru olmalı.
5. Kullanıcı bir metin alıntılamışsa, son sorudaki "bu", "bunu", "burada" gibi ifadeler \
o metni işaret eder; alıntının konusunu soruya ekle.

Örnek 1 (eksik bağlam tamamlanır):
Sohbet geçmişi: Kullanıcı: YKS'ye kimler başvurabilir? / Asistan: Lise son sınıflar ve mezunlar...
Son soru: Başvuru ücreti ne kadar?
Tek başına soru: YKS başvuru ücreti ne kadar?

Örnek 2 (konu değişti, soru aynen kalır):
Sohbet geçmişi: Kullanıcı: ALES'te hangi puan türleri var? / Asistan: Sayısal, sözel, eşit...
Son soru: Sınava giriş belgemi kaybedersem ne yapmalıyım?
Tek başına soru: Sınava giriş belgemi kaybedersem ne yapmalıyım?

Örnek 3 (zamir çözülür, cevap verilmez):
Sohbet geçmişi: Kullanıcı: YDS hangi dillerde yapılıyor? / Asistan: Almanca, Arapça, İngilizce...
Son soru: Bunların sınav süresi ne kadar?
Tek başına soru: YDS'de dil sınavlarının süresi ne kadar?

Örnek 4 (alıntı kullanılır):
Alıntılanan metin: Aday Başvuru Formunu eksiksiz doldurmalıdır
Son soru: Bunu nasıl dolduracağım?
Tek başına soru: YKS Aday Başvuru Formu nasıl doldurulur?"""


def build_rewrite_messages(
    question: str, history: list[Turn], quote: str | None = None
) -> list[dict[str, str]]:
    """Build the chat messages that turn a follow-up into a standalone question.

    Args:
        question: The user's latest question.
        history: Earlier turns, oldest first (may be empty if only a quote is given).
        quote: Text the user selected from an earlier answer and replied to.
    """
    lines = []
    for turn in history:
        answer = " ".join(turn.answer.split())
        if len(answer) > MAX_HISTORY_ANSWER_CHARS:
            answer = answer[:MAX_HISTORY_ANSWER_CHARS] + "…"
        lines += [f"Kullanıcı: {turn.question}", f"Asistan: {answer}"]
    user = "Sohbet geçmişi:\n" + ("\n".join(lines) or "(yok)")
    if quote:
        user += f"\n\nAlıntılanan metin: {' '.join(quote.split())}"
    user += f"\n\nSon soru: {question}\n\nTek başına soru:"
    return [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
