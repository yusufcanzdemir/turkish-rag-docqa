from pathlib import Path

from rag_assistant.evaluation.threshold import plot_score_distribution, sweep_thresholds


def test_sweep_counts_scores_strictly_below_the_threshold() -> None:
    rows = sweep_thresholds([0.80, 0.85, 0.90], [0.78, 0.80, 0.86], [0.80, 0.85])

    assert rows == [
        {"threshold": 0.8, "answerable_lost": 0, "unanswerable_caught": 1},
        {"threshold": 0.85, "answerable_lost": 1, "unanswerable_caught": 2},
    ]


def test_plot_is_written(tmp_path: Path) -> None:
    path = tmp_path / "scores.png"

    plot_score_distribution([0.85, 0.9], [0.78], 0.8, path, "test")

    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
