"""Calibrating the layer-1 abstention threshold (``retrieval.min_score``).

Below the threshold the LLM is not called and the system says it does not know. A higher
threshold catches more unanswerable questions without an LLM call, but also refuses answerable
questions whose best chunk happens to score low. The sweep makes that trade-off explicit.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any


def sweep_thresholds(
    answerable: Sequence[float], unanswerable: Sequence[float], thresholds: Sequence[float]
) -> list[dict[str, Any]]:
    """Count what each threshold would refuse.

    Args:
        answerable: Top-1 retrieval scores of answerable questions.
        unanswerable: Top-1 retrieval scores of unanswerable questions.
        thresholds: Candidate values of ``min_score``.

    Returns:
        One row per threshold: answerable questions lost (refused without an LLM call) and
        unanswerable questions caught by layer 1.
    """
    return [
        {
            "threshold": round(t, 4),
            "answerable_lost": sum(s < t for s in answerable),
            "unanswerable_caught": sum(s < t for s in unanswerable),
        }
        for t in thresholds
    ]


# Reference palette (dataviz skill), validated for colour-vision deficiency on the light surface.
_SURFACE = "#fcfcfb"
_TEXT = "#0b0b0b"
_TEXT_MUTED = "#52514e"
_GRID = "#e4e3df"
_SERIES = ("#2a78d6", "#eb6834")


def plot_score_distribution(
    answerable: Sequence[float],
    unanswerable: Sequence[float],
    threshold: float,
    path: Path,
    title: str,
) -> None:
    """Draw the top-1 scores of both groups as a strip plot with the threshold line.

    Each question is one dot, so a small evaluation set is shown as it is (no binning).
    Groups sit on separate rows and are labelled on the axis, so colour is not the only cue.

    Args:
        answerable: Top-1 scores of answerable questions.
        unanswerable: Top-1 scores of unanswerable questions.
        threshold: Current ``min_score``, drawn as a vertical line.
        path: Output PNG path.
        title: Figure title.
    """
    import matplotlib

    matplotlib.use("Agg")  # no display needed
    import matplotlib.pyplot as plt

    groups = [
        (f"Answerable (n={len(answerable)})", answerable, _SERIES[0]),
        (f"Unanswerable (n={len(unanswerable)})", unanswerable, _SERIES[1]),
    ]
    fig, ax = plt.subplots(figsize=(8, 2.8), dpi=200)
    fig.patch.set_facecolor(_SURFACE)
    ax.set_facecolor(_SURFACE)

    for row, (_, scores, color) in enumerate(groups):
        # Deterministic vertical offsets so overlapping dots stay visible.
        offsets = [((i * 7) % 5 - 2) * 0.06 for i in range(len(scores))]
        ax.scatter(
            scores,
            [row + o for o in offsets],
            s=42,
            color=color,
            edgecolors=_SURFACE,  # surface ring separates overlapping dots
            linewidths=1.2,
            zorder=3,
        )

    ax.axvline(threshold, color=_TEXT, linewidth=1.2, linestyle=(0, (4, 3)), zorder=2)
    ax.annotate(
        f"min_score = {threshold:.2f}",
        xy=(threshold, len(groups) - 0.45),
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=8,
        color=_TEXT,
    )

    ax.set_yticks(range(len(groups)), [label for label, _, _ in groups])
    ax.set_ylim(-0.6, len(groups) - 0.3)
    ax.invert_yaxis()
    ax.set_xlabel("Top-1 retrieval score (cosine similarity)", fontsize=9, color=_TEXT_MUTED)
    ax.set_title(title, fontsize=10, color=_TEXT, loc="left")
    ax.tick_params(colors=_TEXT_MUTED, labelsize=8, length=0)
    ax.grid(axis="x", color=_GRID, linewidth=0.8, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout()
    fig.savefig(path, facecolor=_SURFACE)
    plt.close(fig)
