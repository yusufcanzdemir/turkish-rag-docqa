"""Compare experiment runs: Markdown tables, per-question changes and a grouped bar chart.

Runs are the folders written by ``scripts/eval_retrieval.py`` (``*_retrieval``) and
``scripts/eval_answers.py`` (``*_answers``, optionally with judge and human-review files).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Run:
    """A finished experiment run.

    Attributes:
        path: Run folder.
        config: Config name (file stem), e.g. "hybrid".
        kind: "retrieval" or "answers".
        summary: Contents of ``summary.json``.
        records: Per-question records by question id.
        judges: Judge summaries by judge name (answers runs only).
        human: ``review_summary.json`` human metrics, if the run was reviewed.
    """

    path: Path
    config: str
    kind: str
    summary: dict[str, Any]
    records: dict[str, dict[str, Any]]
    judges: dict[str, dict[str, Any]]
    human: dict[str, Any] | None


def load_run(path: str | Path) -> Run:
    """Read a run folder."""
    path = Path(path)
    kind = "retrieval" if path.name.endswith("_retrieval") else "answers"
    name = path.name.split("_", 1)[1].rsplit("_", 1)[0]  # "<timestamp>_<config>_<kind>"
    with (path / "per_question.jsonl").open(encoding="utf-8") as f:
        records = {r["id"]: r for r in map(json.loads, f)}
    judges = {
        p.stem.removeprefix("judge_").removesuffix("_summary"): json.loads(
            p.read_text(encoding="utf-8")
        )
        for p in sorted(path.glob("judge_*_summary.json"))
    }
    review = path / "review_summary.json"
    human = json.loads(review.read_text(encoding="utf-8"))["human"] if review.is_file() else None
    return Run(
        path,
        name,
        kind,
        json.loads((path / "summary.json").read_text(encoding="utf-8")),
        records,
        judges,
        human,
    )


def _fmt(value: float | None, digits: int = 2) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def retrieval_table(runs: list[Run], ks: tuple[int, ...] = (1, 3, 5, 10)) -> str:
    """Overall retrieval metrics, one row per run."""
    depth = max(ks)
    header = ["Config", *[f"Hit@{k}" for k in ks], f"Recall@{depth}", f"MRR@{depth}", "ms"]
    rows = []
    for run in runs:
        overall = run.summary["overall"]
        rows.append(
            [
                run.config,
                *[_fmt(overall[f"hit@{k}"]) for k in ks],
                _fmt(overall[f"recall@{depth}"]),
                _fmt(overall[f"mrr@{depth}"]),
                f"{run.summary['latency_ms_mean']:.0f}",
            ]
        )
    return _table(header, rows)


def answers_table(runs: list[Run], judge: str = "qwen3.5-9b") -> str:
    """Answer metrics per run: rule-based, judge and (if reviewed) human."""
    header = [
        "Config",
        "Strict acc. (rules)",
        "Answerable refused",
        "Unanswerable refused",
        f"Correct ({judge})",
        f"Halluc. ({judge})",
        "Correct (human)",
        "Halluc. (human)",
        "Mean s",
    ]
    rows = []
    for run in runs:
        s = run.summary
        un = s["unanswerable"]
        j = run.judges.get(judge, {})
        human_correct = None
        if run.human and run.human.get("correctness") is not None:
            human_correct = run.human["correctness"].get("correct", 0) / s["answerable"]["n"]
        rows.append(
            [
                run.config,
                _fmt(s["answerable"]["strict_accuracy"]),
                _fmt(s["answerable"]["false_abstention_rate"]),
                f"{round(un['correct_abstention_rate'] * un['n'])}/{un['n']}",
                _fmt(j.get("semantic_accuracy_all")),
                _fmt(j.get("hallucination_rate")),
                _fmt(human_correct),
                _fmt(run.human["hallucination_rate"] if run.human else None),
                _fmt(s["latency_s"]["total_mean"], 1),
            ]
        )
    return _table(header, rows)


def rank_changes(before: Run, after: Run, k: int = 5) -> dict[str, list[str]]:
    """Answerable questions whose first relevant chunk moved into or out of the top k."""
    gained, lost = [], []
    for qid, record in after.records.items():
        if not record["answerable"]:
            continue
        was = before.records[qid]["rank"]
        now = record["rank"]
        was_in, now_in = was is not None and was <= k, now is not None and now <= k
        if now_in and not was_in:
            gained.append(f"{qid} ({was or '–'} → {now})")
        elif was_in and not now_in:
            lost.append(f"{qid} ({was} → {now or '–'})")
    return {"gained": gained, "lost": lost}


def correctness_changes(before: Run, after: Run, judge: str) -> dict[str, list[str]]:
    """Questions whose judge correctness label changed between two answers runs.

    Abstentions count as "abstained"; an unanswerable question answered counts as wrong.
    """

    def label(run: Run, qid: str) -> str:
        record = run.records[qid]
        if record["abstained"]:
            return "abstained"
        judged = _judge_records(run, judge).get(qid)
        # "?" when not judged, or when the judge's output was invalid (correctness None).
        return (judged or {}).get("correctness") or "?"

    order = {"correct": 3, "partial": 2, "abstained": 1, "incorrect": 0, "?": -1}
    better, worse = [], []
    for qid, record in after.records.items():
        was, now = label(before, qid), label(after, qid)
        if not record["answerable"]:
            # For unanswerable questions abstaining is the right answer.
            was = "correct" if was == "abstained" else "incorrect"
            now = "correct" if now == "abstained" else "incorrect"
        if was == now:
            continue
        (better if order[now] > order[was] else worse).append(f"{qid} ({was} → {now})")
    return {"better": better, "worse": worse}


def _judge_records(run: Run, judge: str) -> dict[str, dict[str, Any]]:
    path = run.path / f"judge_{judge}.jsonl"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


# Reference palette (dataviz skill): categorical slots 1-3, validated for colour-vision
# deficiency. Slot 3 is below 3:1 contrast, so every bar carries its value as a label.
_SURFACE, _TEXT, _TEXT_MUTED, _GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
_SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")


def plot_hit_by_type(runs: list[Run], k: int, path: Path, title: str) -> None:
    """Grouped bars: Hit@k per question type (groups) and config (bars).

    Args:
        runs: Retrieval runs, at most 4 (one colour each, fixed order).
        k: Cut-off.
        path: Output PNG path.
        title: Figure title.
    """
    if len(runs) > len(_SERIES):
        raise ValueError(f"at most {len(_SERIES)} runs per chart")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    types = ["ALL", *sorted(runs[0].summary["by_type"])]
    width = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=200)
    fig.patch.set_facecolor(_SURFACE)
    ax.set_facecolor(_SURFACE)

    for i, run in enumerate(runs):
        blocks = {"ALL": run.summary["overall"], **run.summary["by_type"]}
        values = [blocks[t][f"hit@{k}"] for t in types]
        xs = [x + (i - (len(runs) - 1) / 2) * width for x in range(len(types))]
        bars = ax.bar(
            xs, values, width * 0.9, color=_SERIES[i], label=run.config, zorder=3
        )  # 10% gap between adjacent bars
        ax.bar_label(
            bars, labels=[f"{v:.2f}" for v in values], fontsize=6.5, color=_TEXT, padding=2
        )

    counts = {"ALL": runs[0].summary["overall"]["n"]}
    counts.update({t: b["n"] for t, b in runs[0].summary["by_type"].items()})
    ax.set_xticks(range(len(types)), [f"{t}\n(n={counts[t]})" for t in types])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(f"Hit@{k}", fontsize=9, color=_TEXT_MUTED)
    ax.set_title(title, fontsize=10, color=_TEXT, loc="left")
    ax.tick_params(colors=_TEXT_MUTED, labelsize=8, length=0)
    ax.grid(axis="y", color=_GRID, linewidth=0.8, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(
        frameon=False, fontsize=8, ncols=len(runs), loc="upper left", bbox_to_anchor=(0, -0.18)
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=_SURFACE)
    plt.close(fig)


def plot_accuracy_vs_latency(runs: list[Run], judge: str, path: Path, title: str) -> None:
    """Scatter: mean answer time (x) against judge correctness (y), one labelled dot per run.

    Up and to the left is better; the chart shows whether a gain is worth the extra seconds.

    Args:
        runs: Answers runs judged by ``judge``, at most 4 (one colour each, fixed order).
        judge: Judge file name part, e.g. "qwen3.5-9b".
        path: Output PNG path.
        title: Figure title.

    Raises:
        ValueError: If there are too many runs or a run has no ``judge`` summary.
    """
    if len(runs) > len(_SERIES):
        raise ValueError(f"at most {len(_SERIES)} runs per chart")
    missing = [run.config for run in runs if judge not in run.judges]
    if missing:
        raise ValueError(f"no {judge} judgments for: {', '.join(missing)}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=200)
    fig.patch.set_facecolor(_SURFACE)
    ax.set_facecolor(_SURFACE)
    xs = []
    for i, run in enumerate(runs):
        x = run.summary["latency_s"]["total_mean"]
        y = run.judges[judge]["semantic_accuracy_all"]
        xs.append(x)
        # Values go into the legend: configs often lie too close for labels next to the dots.
        ax.scatter(
            x,
            y,
            s=60,
            color=_SERIES[i],
            edgecolors=_SURFACE,
            linewidths=1.2,
            zorder=3,
            label=f"{run.config}: {y:.2f} @ {x:.1f} s",
        )

    ax.set_xlim(max(0.0, min(xs) - 1.0), max(xs) + 1.0)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_xlabel("Mean answer time per question (s)", fontsize=9, color=_TEXT_MUTED)
    ax.set_ylabel(f"Correct ({judge}, all answerable)", fontsize=9, color=_TEXT_MUTED)
    ax.set_title(title, fontsize=10, color=_TEXT, loc="left")
    ax.tick_params(colors=_TEXT_MUTED, labelsize=8, length=0)
    ax.grid(color=_GRID, linewidth=0.8, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor=_SURFACE)
    plt.close(fig)


def plot_progression(
    runs: list[Run], path: Path, title: str, metrics: tuple[str, ...] = ("hit@1", "hit@5", "mrr@10")
) -> None:
    """Grouped bars: retrieval metrics (bars) for each step of the project (groups, in order).

    Args:
        runs: Retrieval runs in the order of the project; ``config`` is used as the step label.
        path: Output PNG path.
        title: Figure title.
        metrics: Overall metrics to draw (at most 4, one colour each).
    """
    if len(metrics) > len(_SERIES):
        raise ValueError(f"at most {len(_SERIES)} metrics per chart")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    width = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(runs)), 3.8), dpi=200)
    fig.patch.set_facecolor(_SURFACE)
    ax.set_facecolor(_SURFACE)
    for i, metric in enumerate(metrics):
        values = [run.summary["overall"][metric] for run in runs]
        xs = [x + (i - (len(metrics) - 1) / 2) * width for x in range(len(runs))]
        bars = ax.bar(xs, values, width * 0.9, color=_SERIES[i], label=metric, zorder=3)
        ax.bar_label(
            bars, labels=[f"{v:.2f}" for v in values], fontsize=6.5, color=_TEXT, padding=2
        )
    ax.set_xticks(range(len(runs)), [run.config for run in runs], fontsize=7.5)
    ax.set_ylim(0, 1.12)
    ax.set_title(title, fontsize=10, color=_TEXT, loc="left")
    ax.tick_params(colors=_TEXT_MUTED, labelsize=8, length=0)
    ax.grid(axis="y", color=_GRID, linewidth=0.8, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(
        frameon=False, fontsize=8, ncols=len(metrics), loc="upper left", bbox_to_anchor=(0, -0.2)
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=_SURFACE)
    plt.close(fig)
