from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_evaluation_history(history_path: Path) -> list[dict]:
    if not history_path.exists():
        return []
    records = []
    for line in history_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def save_run_learning_plots(
    history_path: Path, output_dir: Path, title_prefix: str = ""
) -> list[Path]:
    records = load_evaluation_history(history_path)
    if not records:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    timesteps = [r["timesteps"] for r in records]
    mean_returns = [r["mean_return"] for r in records]
    std_returns = [r.get("std_return", 0.0) for r in records]
    tiles = [r.get("mean_tiles_visited", 0.0) for r in records]
    laps = [r.get("lap_completion_rate", 0.0) * 100.0 for r in records]

    created: list[Path] = []
    prefix = f"{title_prefix} — " if title_prefix else ""

    # 1. Return-Lernkurve
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(timesteps, mean_returns, marker="o", linewidth=2, label="Mean Return")
    lower = [m - s for m, s in zip(mean_returns, std_returns)]
    upper = [m + s for m, s in zip(mean_returns, std_returns)]
    ax.fill_between(timesteps, lower, upper, alpha=0.2, label="±1 Std")
    ax.set_title(f"{prefix}Lernkurve: Episode Return")
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Mean Return")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return_plot = output_dir / "learning_curve_return.png"
    fig.tight_layout()
    fig.savefig(return_plot, dpi=150)
    plt.close(fig)
    created.append(return_plot)

    # 2. Streckenfortschritt & Rundenabschluss
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    color_tiles = "tab:blue"
    ax1.plot(timesteps, tiles, marker="o", color=color_tiles, linewidth=2, label="Tiles Visited")
    ax1.set_xlabel("Timesteps")
    ax1.set_ylabel("Mean Tiles Visited", color=color_tiles)
    ax1.tick_params(axis="y", labelcolor=color_tiles)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    color_laps = "tab:green"
    ax2.plot(
        timesteps,
        laps,
        marker="s",
        linestyle="--",
        color=color_laps,
        linewidth=2,
        label="Lap Completion (%)",
    )
    ax2.set_ylabel("Lap Completion Rate (%)", color=color_laps)
    ax2.set_ylim(-5, 105)
    ax2.tick_params(axis="y", labelcolor=color_laps)

    ax1.set_title(f"{prefix}Lernkurve: Streckenfortschritt & Runden")
    fig.tight_layout()
    progress_plot = output_dir / "learning_curve_progress.png"
    fig.savefig(progress_plot, dpi=150)
    plt.close(fig)
    created.append(progress_plot)

    return created
