# ruff: noqa: E501  (example chunk texts are verbatim copies of the chunks file)
"""Few-shot completion prompts for base (non-instruction-tuned) language models.

A base model such as Bilge-9B-base has no chat template and does not follow a system prompt: it
continues text. The rules of the system prompt are therefore shown, not told: the prompt starts
with a short header and worked examples (context, question, cited answer) and ends with the real
context, the real question and ``Cevap:``, so that the most likely continuation is a cited answer
in the same format (Phase 13, D-032).

The example chunks are real ÖSYM chunks that are neither gold pages of the evaluation set nor
retrieved for any of its questions in the Phase 12 no-gate run, so the examples cannot leak
answers. One example teaches the exact abstention sentence ``NO_ANSWER``.

Example sets are versioned (``EXEMPLAR_SETS``, chosen with ``generation.exemplars``) so that
earlier runs stay reproducible. v1: two cited answers and the abstention last; the model refused
69 of 123 answerable questions. v2: four cited answers (two tables) with the abstention in the
middle, because a base model tends to copy the last example and a refusal is the shortest, safest
continuation; chosen without looking at further evaluation questions.
"""

from dataclasses import dataclass

from rag_assistant.chunking.base import Chunk
from rag_assistant.generation.prompts import NO_ANSWER, format_context
from rag_assistant.vectorstore.base import SearchResult

FEWSHOT_HEADER = (
    "Aşağıda ÖSYM belgelerinden alınmış numaralı parçalar, sorular ve yalnızca bu parçalara "
    "dayanarak verilmiş cevaplar vardır. Her cevap kısa, tek paragraf ve doğru bir Türkçeyle "
    "yazılır; her bilgi cümlesinin sonunda dayandığı parçanın numarası köşeli parantez içinde "
    f'belirtilir. Parçalar soruyu yanıtlamıyorsa cevap yalnızca "{NO_ANSWER}" olur.'
)

# Generation stops at the first of these after the answer has started: the examples are single
# paragraphs, and a base model that goes on usually starts a new example or a comment.
DEFAULT_STOP = ("\n\n", "\nSoru:", "\nBağlam:")


@dataclass(frozen=True)
class Exemplar:
    """A worked example: retrieved chunks, a question and the expected answer."""

    chunks: tuple[Chunk, ...]
    question: str
    answer: str

    def render(self) -> str:
        """The example in the same layout as the real question, answer included."""
        results = [SearchResult(chunk=c, score=1.0) for c in self.chunks]
        return (
            f"Bağlam:\n\n{format_context(results)}\n\nSoru: {self.question}\nCevap: {self.answer}"
        )


_YDS = "2026 Yabancı Dil Bilgisi Seviye Tespit Sınavı (YDS/2) Kılavuzu"
_ALES = "2026 Akademik Personel ve Lisansüstü Eğitimi Giriş Sınavı (ALES) Başvuru Kılavuzu"
_YKS = "2026 Yükseköğretim Kurumları Sınavı (YKS) Kılavuzu"
_YKDS = (
    "2026 YÖK Öncelikli Alanlardaki Doktora Programlarına Öğrenci Seçme Sınavı (YÖK-YKDS) Kılavuzu"
)

_ALES_P23 = Chunk(
    chunk_id="basvuru-kilavuzu-pijez5-06105839-p023-c02",
    source="basvuru-kilavuzu-pijez5-06105839.pdf",
    title=_ALES,
    year=2026,
    page=23,
    section="3.5",
    section_title="SINAVDA KULLANILACAK SORU KİTAPÇIĞI VE CEVAP KAĞIDI",
    text=f"""{_ALES}
3.5 SINAVDA KULLANILACAK SORU KİTAPÇIĞI VE CEVAP KAĞIDI
Adaylar kendilerine verilen soru kitapçığının üzerinde basılı soru kitapçık numarasını cevap kâğıdı
üzerindeki ilgili alana yazıp kodlayacak, numarayı doğru yazıp kodladığını soru kitapçığı ve cevap kâğıdı
üzerinde yer alan ilgili alanda da onaylayacaktır. Soru kitapçığı numarası yazılıp kodlanmayan veya yanlış
yazılıp kodlanan cevap kâğıtlarının optik okuyucuda okunması ve değerlendirilmesi mümkün değildir. Bu
işlemlerin eksiksiz ve doğru olarak yapılmasının sorumluluğu adaya aittir. Bütün adaylara sadece 9 punto
cevap kâğıdı verilecektir.""",
)

_YDS_P8 = Chunk(
    chunk_id="basvuru-kilavuzu-8g5h1l-29160339-p008-c03",
    source="basvuru-kilavuzu-8g5h1l-29160339.pdf",
    title=_YDS,
    year=2026,
    page=8,
    section="2.3",
    section_title="ADAY BAŞVURU FORMUNUN DOLDURULMASI",
    text=f"""{_YDS}
2.3 ADAY BAŞVURU FORMUNUN DOLDURULMASI
Adaylar, sınava hangi dilden gireceklerini belirtmek üzere bu alandaki seçeneklerden birini işaretleyeceklerdir. Bir
dönemde yalnız bir dilden sınava girilebildiği için tek bir yabancı dilin işaretlenmesi gerekmektedir. Başvurusunu yapan
aday, başvuru süresi içinde (geç başvuru günü de dâhil) ÖSYM’nin https://ais.osym.gov.tr internet adresinden
yabancı dil değişikliği yapabilecektir. Bu süre bittikten sonra yabancı dil değişikliği yapılamaz.

15. SINAV MERKEZİ TERCİHİ

Sınav merkezi tercihinde aşağıdaki kurallar geçerlidir:""",
)

_YKS_P57 = Chunk(
    chunk_id="basvuru_kilavuz06022026-p057-c04",
    source="basvuru_kilavuz06022026.pdf",
    title=_YKS,
    year=2026,
    page=57,
    section="Tablo 3A",
    section_title="Ortaöğretimdeki Bazı Alanların Yerleştirmede Ek Puan Alacağı Lisans Programları",
    text=f"""{_YKS}
Tablo 3A Ortaöğretimdeki Bazı Alanların Yerleştirmede Ek Puan Alacağı Lisans Programları
| Okul Türü | AKod | Alan Adı | Yükseköğretim Lisans Programları | Puan Türü |
| --- | --- | --- | --- | --- |
| İmam Hatip Okulu | - | TÜM ALANLAR | İlahiyat | SÖZ |
| İmam Hatip Okulu | - | TÜM ALANLAR | İslam Bilimleri | SÖZ |
| İmam Hatip Okulu | - | TÜM ALANLAR | İslami İlimler | SÖZ |""",
)

_YKS_P39 = Chunk(
    chunk_id="basvuru_kilavuz06022026-p039-c05",
    source="basvuru_kilavuz06022026.pdf",
    title=_YKS,
    year=2026,
    page=39,
    section="6",
    section_title="ÖZEL YETENEK SINAVI İLE SEÇME YÖNTEMİ",
    text=f"""{_YKS}
6 ÖZEL YETENEK SINAVI İLE SEÇME YÖNTEMİ
altında açıklanan ilke ve kurallar doğrultusunda spor ile ilgili alanlarda bir yükseköğretim
programına yerleştirilmek için ayrıca başvuru yapabileceklerdir. Millî sporcuların bu haktan faydalanabilmeleri için ilgili başlık
altında açıklanan ilke ve kurallar doğrultusunda başvurularını ÖSYM’ye ulaştırmış olmaları gerekmektedir.""",
)

_YKDS_P19 = Chunk(
    chunk_id="basvuru-kilavuzu-7oeck0-08135106-p019-c04",
    source="basvuru-kilavuzu-7oeck0-08135106.pdf",
    title=_YKDS,
    year=2026,
    page=19,
    section=None,
    section_title=None,
    text=f"""{_YKDS}
Adaylar aşağıda belirtilen konular için dilekçe yazabilecektir:

•
Engelli adaylar için ESKR, ÇÖZGER veya Sağlık Kurulu Raporlarının bir örneğini ile engeli/sağlık durumu nedeniyle
ihtiyacı olduğunu düşündüğü sınav uygulama talepleri
•
Sınav/yerleştirme sonuçlarının incelenmesi isteği

•
Aday İşlemleri Sisteminde mevcut olan fotoğrafın değiştirilmesi isteği

e-DEVLET ŞİFRESİ İLE ÖSYM SİSTEMLERİNE GİRİŞ""",
)

_ALES_P27 = Chunk(
    chunk_id="basvuru-kilavuzu-pijez5-06105839-p027-c05",
    source="basvuru-kilavuzu-pijez5-06105839.pdf",
    title=_ALES,
    year=2026,
    page=27,
    section="4.1",
    section_title="İNTERNET ERİŞİM ŞİFRESİ BİLGİSİ",
    text=f"""{_ALES}
4.1 İNTERNET ERİŞİM ŞİFRESİ BİLGİSİ
Ceza infaz kurumunda olması nedeniyle şahsen bu merkezlere gidemeyecek olan adaylara, bulundukları
ceza infaz kurumu müdürlükleri tarafından şifre verilebilecektir. Zorunlu askerlik görevini yapmakta
olduğu için şahsen bu merkezlere gidemeyecek olan adaylara ise askeri birlik komutanlarının resmi yazı
ile ÖSYM’ye müracaat etmesi halinde, adayın ismine düzenlenmiş kapalı zarf içinde adaya iletilmek
üzere şifre verilebilecektir. Adayın kendisinden başka hiç kimse aday adına şifre edinemez.""",
)

_YKS_P118 = Chunk(
    chunk_id="basvuru_kilavuz06022026-p118-c04",
    source="basvuru_kilavuz06022026.pdf",
    title=_YKS,
    year=2026,
    page=118,
    section="Tablo 4",
    section_title="ÖSYM Tarafından Merkezî Yerleştirme Yapılan",
    text=f"""{_YKS}
Tablo 4 ÖSYM Tarafından Merkezî Yerleştirme Yapılan
| Yükseköğretim Programları | Öğretim Süresi | Puan Türü |
| --- | --- | --- |
| Metalurji ve Malzeme Mühendisliği | 4 | SAY |
| Mimarlık | 4 | SAY |
| Moda Tasarımı (Fakülte) | 4 | EA |
| Moda Tasarımı (Yüksekokul) | 4 | EA |
| Moleküler Biyoloji ve Genetik | 4 | SAY |
| Moleküler Biyoteknoloji | 4 | SAY |""",
)

_YDS_LANGUAGE = Exemplar(
    chunks=(_ALES_P23, _YDS_P8),
    question="YDS/2'de aynı dönemde iki farklı dilden sınava girebilir miyim?",
    answer=(
        "Hayır. YDS/2'de bir dönemde yalnız bir dilden sınava girilebilir; bu yüzden başvuru "
        "formunda tek bir yabancı dil işaretlenmelidir [2]. Dil, başvuru süresi içinde (geç "
        "başvuru günü dâhil) https://ais.osym.gov.tr adresinden değiştirilebilir; bu süre "
        "bittikten sonra değişiklik yapılamaz [2]."
    ),
)
_YKS_EXTRA_POINTS = Exemplar(
    chunks=(_YKS_P57, _YKS_P39),
    question="YKS'de İmam Hatip Okulu mezunları hangi lisans programlarında ek puan alır?",
    answer=(
        "YKS Tablo 3A'ya göre İmam Hatip Okulu mezunları (tüm alanlar) İlahiyat, İslam "
        "Bilimleri ve İslami İlimler lisans programlarında ek puan alır; bu programların puan "
        "türü SÖZ'dür [1]."
    ),
)
_YKDS_FEE_MISSING = Exemplar(
    chunks=(_YKDS_P19, _ALES_P23),
    question="YÖK-YKDS sınav ücreti ne kadar?",
    answer=NO_ANSWER,
)
_ALES_PASSWORD = Exemplar(
    chunks=(_YDS_P8, _ALES_P27),
    question="ALES'e başvuracak bir aday ceza infaz kurumundaysa internet şifresini nasıl alır?",
    answer=(
        "ALES kılavuzuna göre ceza infaz kurumunda olduğu için şahsen gidemeyen adaylara şifre, "
        "bulundukları ceza infaz kurumu müdürlükleri tarafından verilebilir [2]. Adayın kendisinden "
        "başka hiç kimse aday adına şifre edinemez [2]."
    ),
)
_YKS_PROGRAMME_TABLE = Exemplar(
    chunks=(_YKS_P39, _YKS_P118),
    question="YKS'de Mimarlık programının öğretim süresi ve puan türü nedir?",
    answer=("YKS Tablo 4'e göre Mimarlık programının öğretim süresi 4 yıl, puan türü SAY'dır [2]."),
)

# v1: two cited answers (prose with a distractor first, a table) and the abstention last.
# v2: four cited answers, abstention in the middle, a table answer last (see module docstring).
EXEMPLAR_SETS: dict[str, tuple[Exemplar, ...]] = {
    "v1": (_YDS_LANGUAGE, _YKS_EXTRA_POINTS, _YKDS_FEE_MISSING),
    "v2": (
        _YDS_LANGUAGE,
        _YKS_EXTRA_POINTS,
        _YKDS_FEE_MISSING,
        _ALES_PASSWORD,
        _YKS_PROGRAMME_TABLE,
    ),
}
EXEMPLARS = EXEMPLAR_SETS["v1"]


def build_fewshot_prompt(
    user_message: str,
    exemplars: tuple[Exemplar, ...] = EXEMPLARS,
    header: str = FEWSHOT_HEADER,
) -> str:
    r"""Turn the user message of ``prompts.build_messages`` into a few-shot completion prompt.

    Args:
        user_message: "Bağlam:\\n\\n<numbered chunks>\\n\\nSoru: <question>".
        exemplars: Worked examples placed before the real question.
        header: Short description of the task at the top of the prompt.

    Returns:
        Header, examples and the real question, ending with "Cevap:".

    Raises:
        ValueError: If the message is not an answer request (e.g. a follow-up rewrite request,
            which a base model cannot do with these examples).
    """
    if not user_message.startswith("Bağlam:") or "\n\nSoru: " not in user_message:
        raise ValueError("Few-shot prompts support only answer requests ('Bağlam: ... Soru: ...').")
    blocks = [header, *(e.render() for e in exemplars), f"{user_message}\nCevap:"]
    return "\n\n".join(blocks)


def cut_at_stop(text: str, stop: tuple[str, ...] = DEFAULT_STOP) -> tuple[str, bool]:
    """Cut a completion at the first stop string after the answer has started.

    Leading whitespace is ignored, so an answer that starts with a newline is not cut to nothing.

    Returns:
        The answer without the stop string and surrounding whitespace, and whether a stop string
        was found.
    """
    body = text.lstrip()
    positions = [i for i in (body.find(s) for s in stop) if i >= 0]
    if not positions:
        return body.strip(), False
    return body[: min(positions)].strip(), True


def trim_repetition(text: str, window: int = 80) -> tuple[str, bool]:
    """Detect a generation loop and cut the text after the first copy of the repeated part.

    Base models sometimes repeat a phrase until the token limit (Phase 13, v1 run: 7 of 148
    answers). A loop is assumed when the last ``window`` characters already occurred earlier in
    the text; ``window`` is long enough that an answer naming the same title twice is not cut.

    Returns:
        The text up to the end of the first occurrence of the repeated part, and whether a loop
        was found. ``window`` <= 0 disables the check.
    """
    if window <= 0 or len(text) < 2 * window:
        return text, False
    tail = text[-window:]
    first = text.find(tail)
    if first >= len(text) - window:
        return text, False
    return text[: first + window].rstrip(), True
