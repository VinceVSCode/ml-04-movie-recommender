"""The results files: reports/metrics.json, reports/metrics.md and the comparison figure."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROWS = ("popularity", "item-item", "matrix factorization", "combined list")
LABELS = {
    "popularity": "Popularity",
    "item-item": "Item-item",
    "matrix factorization": "Matrix factorization",
    "combined list": "Combined 3-3-2-2 list",
}


def write_reports(metrics: dict[str, Any], folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "figures").mkdir(exist_ok=True)
    json_path = folder / "metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    md_path = folder / "metrics.md"
    md_path.write_text(markdown(metrics), encoding="utf-8")
    figure_path = folder / "figures" / "comparison.png"
    figure(metrics, figure_path)
    return [json_path, md_path, figure_path]


def markdown(metrics: dict[str, Any]) -> str:
    k = metrics["settings"]["top_k"]
    lines = [
        "# Results",
        "",
        "Written by `python scripts/train.py`. Each user's "
        f"{metrics['settings']['test_per_user']} latest ratings are the test set; a test film "
        f"rated {metrics['settings']['relevant_stars']}+ stars counts as liked. "
        f"Ranking measures over {metrics['users_evaluated']:,} users with a liked test film.",
        "",
        f"| Model | RMSE | Precision@{k} | NDCG@{k} |",
        "|---|---:|---:|---:|",
    ]
    for name in ROWS:
        row = metrics["models"][name]
        error = f"{row['rmse']:.4f}" if "rmse" in row else "-"
        lines.append(
            f"| {LABELS[name]} | {error} | {row['precision_at_k']:.4f} | {row['ndcg_at_k']:.4f} |"
        )
    lines += [
        "",
        "Explorer (the 4th model, 2 films per list): "
        f"{metrics['models']['explorer']['hit_rate']:.4f} of its films were liked test films.",
        "",
        f"Training: {metrics['seconds']['train']:.0f} s; evaluation: "
        f"{metrics['seconds']['evaluate']:.0f} s.",
        "",
        "Settings: " + json.dumps(metrics["settings"]),
        "",
    ]
    return "\n".join(lines)


def figure(metrics: dict[str, Any], path: Path) -> None:
    names = list(ROWS)
    precision = [metrics["models"][n]["precision_at_k"] for n in names]
    ndcg = [metrics["models"][n]["ndcg_at_k"] for n in names]
    k = metrics["settings"]["top_k"]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=120)
    x = range(len(names))
    width = 0.38
    bars1 = ax.bar(
        [v - width / 2 for v in x], precision, width, label=f"Precision@{k}", color="#4c78a8"
    )
    bars2 = ax.bar([v + width / 2 for v in x], ndcg, width, label=f"NDCG@{k}", color="#f58518")
    for bars in (bars1, bars2):
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(list(x), [LABELS[n] for n in names])
    ax.set_title(f"Ranking on each user's {metrics['settings']['test_per_user']} latest ratings")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
