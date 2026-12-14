# Evaluation Set

Hand-made questions used to compare RAG configurations (Phase 6 onwards). The questions are written
by hand and checked against the documents. Unlike the documents, they are committed to git.

- `questions.yaml`: the question set
- Validate after every edit: `python scripts/check_eval_set.py` (needs `data/processed/pages`, see
  the main README)

## Format

```yaml
version: 1
questions:
  - id: q001                       # unique
    question: "ALES eşit ağırlık puanında sözel testin ağırlığı kaç?"
    type: table                    # see "Question types"
    answerable: true
    reference_answer: "ALES eşit ağırlık puanında sözel testin ağırlığı 0,50'dir."
    key_facts: ["0,50"]            # phrases a correct answer must contain
    gold_sources:                  # pages that contain the answer
      - {file: basvuru-kilavuzu-pijez5-06105839.pdf, page: 26}
    history: []                    # multi_turn only: previous user questions, oldest first
    notes: "optional remark"
```

| Field | Required | Description |
|---|---|---|
| `id` | yes | Unique id, e.g. `q001` |
| `question` | yes | The question as a user would type it |
| `type` | yes | One of the question types below |
| `answerable` | yes | `true` if the documents contain the answer |
| `reference_answer` | if answerable | The correct answer, in a full sentence |
| `key_facts` | if answerable | Short phrases **copied from the document** that a correct answer must contain (numbers, dates, names). Used for a cheap correctness check and verified against the gold pages. Matching is by substring, so prefer the stem of an inflected word ("olgunlaş", not "olgunlaşmayı"). |
| `gold_sources` | if answerable | `{file, page}` pairs. Any of them counts as a hit for Recall@k and MRR. |
| `history` | `multi_turn` only | Earlier user questions of the conversation |
| `notes` | no | Free text |
| `origin` | no | `human` (default) or `drafted`: drafted with an LLM from sampled pages and checked by hand (see below) |
| `tags` | no | Free labels for slicing results: `big_guide`, `programme_table`, `multi_hop`, `fee_table`, `near_miss`, ... A `multi_hop` question has a gold page that only leads to the answer (a programme row pointing to condition "Bk. 150"); it is exempt from the "gold page without key facts" warning. |

## Question types

| Type | What it tests | Example |
|---|---|---|
| `factual` | A single fact in running text | Başvuru ücreti ne zaman yatırılmalı? |
| `table` | A value that requires the row–column link of a table | ALES eşit ağırlıkta sözel testin ağırlığı |
| `list` | An answer made of several items | Sınava hangi kimlik belgeleriyle girilebilir? |
| `ambiguous` | No exam named, several documents answer it differently | Sınav ücretini hangi bankalara yatırabilirim? |
| `multi_turn` | A follow-up that only makes sense with the `history` | "Bunlardan sayısal puanda…" |
| `unanswerable` | Not in the documents: past years, other exams, off-topic | 2025 ALES'e kaç aday başvurdu? |

## Rules (enforced by the check script)

- `answerable: false` ⇔ `type: unanswerable`; unanswerable questions have no `gold_sources` and no
  `key_facts`. Note the kind (near-miss / off-topic) in `notes`.
- `type: multi_turn` ⇔ non-empty `history`.
- Every key fact must appear on at least one gold page. Matching ignores case (Turkish rules) and
  line breaks, so copying a phrase across a line break in the PDF is fine.
- A warning (not an error) is shown when a gold page contains none of the key facts; this usually
  means a wrong page number in a list of several sources.

## MEB biology set

`meb_questions.yaml` is a separate mini set (ids `m001`, ...) for the MEB biology textbooks
(`configs/meb_biology.yaml`, D-033): simple concept questions written by hand from the running
text of the books, plus unanswerable ones (topics the books do not cover, details they leave
out). Same format and rules; always pass both paths:

```bash
python scripts/check_eval_set.py --eval-set data/eval/meb_questions.yaml --config configs/meb_biology.yaml
python scripts/search.py --config configs/meb_biology.yaml "fotosentez nerede gerçekleşir" -k 5   # find the page
python scripts/eval_retrieval.py --config configs/meb_biology.yaml --eval-set data/eval/meb_questions.yaml
python scripts/eval_answers.py --config configs/meb_biology.yaml --eval-set data/eval/meb_questions.yaml
```

Page numbers are PDF page numbers (the viewer's numbering); in these books they match the
printed page numbers.

## Drafted questions (Phase 9.5)

The set was extended from 35 questions with drafts written by an LLM (Claude, not one of the models
under test) and checked one by one by a person (docs/decisions.md, D-026):

1. `python scripts/sample_pages.py --out data/eval/drafts/page_sample.yaml` draws a seeded,
   stratified random sample of pages (and, on programme-table pages, a random focus row), so the
   drafter does not choose the easy pages.
2. Drafts are written to `data/eval/drafts/batchN.yaml` with two extra fields: `evidence` (a quote
   from the page) and `review: pending`.
3. The reviewer checks every draft against the PDF and sets `review` to `accepted`, `edited` or
   `rejected`.
4. `python scripts/accept_drafts.py --drafts data/eval/drafts/batchN.yaml` validates the drafts
   against the pages and appends the accepted and edited ones with new ids and `origin: drafted`.

Results can be reported separately for `origin: human` and `origin: drafted`.

## Tips

- **Page numbers are physical PDF pages** (what the PDF viewer shows), not the numbers printed on the
  page (docs/decisions.md, D-005).
- **Quote numbers** in `key_facts`: `"0,50"`, `"2026"`. Unquoted values such as `0.50` are read as
  numbers by YAML and lose their exact form; the check script rejects them.
- Keep key facts short and specific (`"0,50"`, `"Halkbank"`), not whole sentences: the LLM may
  phrase the answer differently.
- For `ambiguous` questions, list every document that answers it as a gold source.
- Write questions the way a candidate would ask them, not by copying sentences from the guide;
  copied wording makes retrieval artificially easy.
