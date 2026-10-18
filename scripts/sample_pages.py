"""Draw a reproducible, stratified random sample of pages for drafting evaluation questions.

Pages are not picked by whoever drafts the questions, which would favour pages where a question
is easy to write (D-026). Every processed page is classified by kind, pages that are already gold
sources are excluded, and a seeded random sample is drawn per (document group, kind) stratum. For
record pages (programme tables) one record is drawn as the focus of the question, for the same
reason.

Output: a YAML file with the seed, the strata and the sampled pages (with the focus record).

Usage:
    python scripts/sample_pages.py --out data/eval/drafts/page_sample.yaml [--seed 42]
"""

import argparse
import json
import logging
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

from rag_assistant.evaluation import load_eval_set
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("sample_pages")

BIG_GUIDE = "2026-yuksekogretim-programlari-ve-kontenjanlari-kilavuzu-90wzzd-04155310.pdf"
# Pages to draw per stratum: (document group, page kind) -> count.
DEFAULT_COUNTS = {
    ("big_guide", "programme_table"): 25,
    ("big_guide", "programme_condition"): 8,  # a record with a condition number (multi-hop)
    ("big_guide", "fee_table"): 5,
    ("big_guide", "prose"): 8,
    ("other", "prose"): 14,
    ("other", "table"): 8,
}
_RECORD = re.compile(r"^.+ \| (?:PROGRAM )?KODU: \d{9}.*$", re.M)
_CONDITION = re.compile(r"ÖZEL KOŞUL VE AÇIKLAMA(?:LAR)?: \S")
_AMOUNT = re.compile(r"\b\d{1,3}(?:\.\d{3})+,00\b")  # "190.000,00"
MIN_CHARS = 300  # nearly empty pages (covers, separators) are not sampled


def page_kind(file: str, text: str) -> str:
    """Classify a page by the kind of question it can support."""
    records = _RECORD.findall(text)
    if len(records) >= 3:
        return "programme_table"
    if file == BIG_GUIDE and len(_AMOUNT.findall(text)) >= 5:
        return "fee_table"
    if "| --- |" in text:
        return "table"
    return "prose"


def main() -> int:
    """Sample pages; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pages-dir", default="data/processed/pages", type=Path)
    parser.add_argument("--eval-set", default="data/eval/questions.yaml", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    setup_logging()
    gold = {(s.file, s.page) for q in load_eval_set(args.eval_set) for s in q.gold_sources}
    strata: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for path in sorted(args.pages_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for page in map(json.loads, f):
                file, text = page["source"], page["text"]
                if (file, page["page"]) in gold or len(text) < MIN_CHARS:
                    continue
                group = "big_guide" if file == BIG_GUIDE else "other"
                kind = page_kind(file, text)
                entry = {"file": file, "page": page["page"], "records": _RECORD.findall(text)}
                strata[(group, kind)].append(entry)
                if kind == "programme_table":
                    with_condition = [r for r in entry["records"] if _CONDITION.search(r)]
                    if with_condition:
                        conditioned = {**entry, "records": with_condition}
                        strata[(group, "programme_condition")].append(conditioned)

    rng = random.Random(args.seed)
    sample = []
    for (group, kind), count in DEFAULT_COUNTS.items():
        pages = strata.get((group, kind), [])
        chosen = rng.sample(pages, min(count, len(pages)))
        for entry in sorted(chosen, key=lambda e: (e["file"], e["page"])):
            item = {"stratum": f"{group}/{kind}", "file": entry["file"], "page": entry["page"]}
            if entry["records"]:
                item["focus_record"] = rng.choice(entry["records"])
            sample.append(item)
        logger.info("%s/%s: %d of %d pages", group, kind, len(chosen), len(pages))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "seed": args.seed,
        "eval_set_excluded": args.eval_set.as_posix(),
        "strata": {f"{g}/{k}": len(v) for (g, k), v in sorted(strata.items())},
        "pages": sample,
    }
    args.out.write_text(
        yaml.safe_dump(out, allow_unicode=True, sort_keys=False, width=1000), encoding="utf-8"
    )
    logger.info("%d pages -> %s", len(sample), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
