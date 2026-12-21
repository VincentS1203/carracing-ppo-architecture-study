from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "results" / "experiments" / "20261218-113449"
ASSETS = ROOT / "poster" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

NAVY = "#0F2942"
BLUE = "#1D5B8C"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"


def load_summary() -> list[dict]:
    with (EXP_DIR / "summary.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_learning_curves() -> None:
    """Mean validation return curves across 3 seeds per architecture."""
    selected = [
        ("layers_1_width_16", "1×16 (256–1k Params)", "#94A3B8", "--", 2.0),
        ("layers_1_width_64", "1×64", "#64748B", "--", 2.0),
        ("layers_2_width_32", "2×32", "#3B82F6", "-", 2.4),
        ("layers_3_width_32", "3×32", "#0D9488", "-", 2.6),
        ("layers_2_width_64", "2×64", "#D97706", "-", 3.0),
        ("layers_3_width_64", "3×64", "#0F2942", "-", 3.4),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 4.9), facecolor="white")
    ax.set_facecolor(LIGHT_BG)

    for arch_prefix, label, color, ls, lw in selected:
        by_step: dict[int, list[float]] = defaultdict(list)
        for seed in (0, 1, 2):
            hist = EXP_DIR / f"{arch_prefix}_seed_{seed}" / "training" / "evaluation_history.jsonl"
            if not hist.exists():
                continue
            for line in hist.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                by_step[int(rec["timesteps"])].append(float(rec["mean_return"]))
        if not by_step:
            continue
        steps = sorted(by_step.keys())
        steps_k = [s / 1000.0 for s in steps]
        means = np.array([np.mean(by_step[s]) for s in steps])
        stds = np.array([np.std(by_step[s]) for s in steps])
        ax.plot(steps_k, means, label=label.replace(" (256–1k Params)", ""), color=color, linestyle=ls, linewidth=lw)
        if arch_prefix in {"layers_2_width_64", "layers_3_width_64"}:
            ax.fill_between(steps_k, means - stds, means + stds, color=color, alpha=0.11)

    ax.set_title("Validierungs-Lernkurven (Mittelwert über 3 Seeds, Seeds 100–104)", fontsize=14, fontweight="bold", color=NAVY, pad=12)
    ax.set_xlabel("Trainingsfortschritt (in Tausend Timesteps)", fontsize=11.5, fontweight="bold", color=NAVY)
    ax.set_ylabel("Mittlerer Episode-Return", fontsize=11.5, fontweight="bold", color=NAVY)
    ax.set_xlim(0, 720)
    ax.set_ylim(-40, 1080)
    ax.grid(True, linestyle=":", color="#CBD5E1", linewidth=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10.5, ncol=2)
    fig.tight_layout()
    fig.savefig(ASSETS / "chart_learning_curves.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def generate_architecture_heatmap(rows: list[dict]) -> None:
    """3x3 Heatmap: Hidden Layers x Neurons showing Mean Return and Lap Completion Rate."""
    layers_list = [1, 2, 3]
    widths_list = [16, 32, 64]
    ret_mat = np.zeros((3, 3))
    lap_mat = np.zeros((3, 3))
    tile_mat = np.zeros((3, 3))

    for i, ly in enumerate(layers_list):
        for j, wd in enumerate(widths_list):
            target = str((wd,) * ly)
            grp = [r for r in rows if r["net_arch"] == target]
            ret_mat[i, j] = np.mean([float(r["mean_return"]) for r in grp])
            lap_mat[i, j] = np.mean([float(r["lap_completion_rate"]) for r in grp]) * 100.0
            tile_mat[i, j] = np.mean([float(r["mean_tiles_visited"]) for r in grp])

    fig, ax = plt.subplots(figsize=(7.8, 4.7), facecolor="white")
    im = ax.imshow(ret_mat, cmap="YlGnBu", vmin=0, vmax=900, aspect="auto")

    ax.set_xticks(range(3), [f"{w} Neuronen" for w in widths_list], fontsize=11.5, fontweight="bold", color=NAVY)
    ax.set_yticks(range(3), [f"{l} Layer" for l in layers_list], fontsize=11.5, fontweight="bold", color=NAVY)
    ax.set_title("Ergebnisse nach Architektur (Test-Seeds 200–204, n = 3 Seeds)", fontsize=13.5, fontweight="bold", color=NAVY, pad=12)

    for i in range(3):
        for j in range(3):
            val = ret_mat[i, j]
            lap = lap_mat[i, j]
            tiles = tile_mat[i, j]
            txt_color = "white" if val > 480 else NAVY
            ax.text(
                j,
                i,
                f"Return: {val:.1f}\nRunden: {lap:.1f}%\nTiles: {tiles:.0f}",
                ha="center",
                va="center",
                fontsize=11.2,
                fontweight="bold",
                color=txt_color,
                linespacing=1.45,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Mean Return", fontsize=10.5, fontweight="bold", color=NAVY)
    fig.tight_layout()
    fig.savefig(ASSETS / "chart_architecture_heatmap.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def generate_ablation_chart() -> None:
    """Comparison of iterative engineering fixes on 2x64 architecture."""
    labels = [
        "Alt-Stand 16D\n(Sättigung,\ntruncated=True)",
        "16D Fixed\n(Skalen, Pedal,\n300k Steps)",
        "16D Lookahead\n(Ray=60,\nOff-Track-Strafe)",
        "17D + Target-Angle\n(2×64, 700k Steps,\nØ 3 Seeds)",
    ]
    returns = [129.4, 49.7, 234.7, 738.9]
    tiles = [45.7, 33.8, 94.8, 231.1]
    colors = ["#94A3B8", "#64748B", "#0D9488", "#0F2942"]

    fig, ax = plt.subplots(figsize=(8.2, 4.1), facecolor="white")
    ax.set_facecolor(LIGHT_BG)
    x = np.arange(len(labels))
    bars = ax.bar(x, returns, width=0.58, color=colors, edgecolor="white", linewidth=1.2)

    for bar, ret, tl in zip(bars, returns, tiles):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 22,
            f"{ret:.1f}\n({tl:.0f} Tiles)",
            ha="center",
            va="bottom",
            fontsize=10.3,
            fontweight="bold",
            color=NAVY,
        )

    ax.set_xticks(x, labels, fontsize=9.8, fontweight="bold", color=NAVY)
    ax.set_ylabel("Mean Return (Test-Seeds)", fontsize=11, fontweight="bold", color=NAVY)
    ax.set_title("Iterativer Fortschritt an der 2×64-Baseline (Evaluation)", fontsize=13.2, fontweight="bold", color=NAVY, pad=10)
    ax.set_ylim(0, 920)
    ax.grid(axis="y", linestyle=":", color="#CBD5E1", linewidth=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS / "chart_ablation_progression.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def generate_sensor_diagram() -> None:
    """Clean schematic of the 17D LaserCarRacingEnv observation."""
    fig, ax = plt.subplots(figsize=(8.0, 4.4), facecolor="white")
    ax.set_facecolor("#F1F5F9")
    ax.set_xlim(-3.8, 6.2)
    ax.set_ylim(-2.4, 3.9)
    ax.set_aspect("equal")
    ax.axis("off")

    # Curved road
    t = np.linspace(-0.5, 1.45, 80)
    cx = 2.6 * t**2
    cy = 3.2 * t - 0.9
    tx = 5.2 * t
    ty = np.full_like(t, 3.2)
    tnorm = np.hypot(tx, ty)
    nx, ny = -ty / tnorm, tx / tnorm
    w = 1.28

    left_x, left_y = cx + nx * w, cy + ny * w
    right_x, right_y = cx - nx * w, cy - ny * w

    poly_x = np.concatenate([left_x, right_x[::-1]])
    poly_y = np.concatenate([left_y, right_y[::-1]])
    ax.fill(poly_x, poly_y, color="#334155", alpha=0.92, zorder=1)
    ax.plot(left_x, left_y, color="white", linewidth=2.2, zorder=2)
    ax.plot(right_x, right_y, color="white", linewidth=2.2, zorder=2)
    ax.plot(cx, cy, color="#94A3B8", linestyle="--", linewidth=1.3, zorder=2)

    # Car position
    car_x, car_y = -0.05, -0.35
    car_angle = math.radians(74)
    fx, fy = math.cos(car_angle), math.sin(car_angle)
    sx, sy = math.sin(car_angle), -math.cos(car_angle)

    # 11 laser rays
    angles = np.linspace(-math.pi / 2, math.pi / 2, 11)
    for idx, ang in enumerate(angles):
        dx = fx * math.cos(ang) + sx * math.sin(ang)
        dy = fy * math.cos(ang) + sy * math.sin(ang)
        # Approximate intersection distance visually
        dist = 1.15 if idx in {0, 1, 10} else (1.55 if idx in {2, 9} else (2.4 if idx in {3, 4, 8} else 3.15))
        if idx == 5:
            dist = 3.05
        ex, ey = car_x + dx * dist, car_y + dy * dist
        ax.plot([car_x, ex], [car_y, ey], color="#EF4444", linewidth=1.55, alpha=0.9, zorder=3)
        ax.scatter([ex], [ey], color="#FACC15", s=24, edgecolors="#991B1B", linewidth=0.6, zorder=4)

    # Lookahead target point (+4 tiles)
    tgt_idx = 56
    tx_pt, ty_pt = cx[tgt_idx], cy[tgt_idx]
    ax.annotate(
        "",
        xy=(tx_pt, ty_pt),
        xytext=(car_x, car_y),
        arrowprops={"arrowstyle": "->", "color": "#14B8A6", "lw": 2.8, "ls": "-"},
        zorder=5,
    )
    ax.scatter([tx_pt], [ty_pt], color="#14B8A6", s=110, edgecolors="white", linewidth=1.5, zorder=6)
    ax.text(tx_pt + 0.16, ty_pt - 0.15, "Lookahead (+4 Tiles)\n→ lookahead_angle_error", fontsize=9.2, fontweight="bold", color=NAVY,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#14B8A6", "lw": 1.3}, zorder=7)

    # Car body
    car_rect = patches.FancyBboxPatch(
        (car_x - 0.19, car_y - 0.34), 0.38, 0.68,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#38BDF8", edgecolor="white", linewidth=1.6, zorder=6
    )
    t_rot = matplotlib.transforms.Affine2D().rotate_around(car_x, car_y, car_angle - math.pi / 2) + ax.transData
    car_rect.set_transform(t_rot)
    ax.add_patch(car_rect)

    # Annotation badges
    ax.text(-3.55, 3.35, "17D-Beobachtungsvektor (normiert)", fontsize=10.8, fontweight="bold", color=NAVY,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": NAVY, "lw": 1.2})
    ax.text(-3.55, 2.35, "• 11 Laserstrahlen (−90° bis +90°)\n  Reichweite: 60 m\n• heading_error ∈ [−1, 1]\n• lateral_offset ∈ [−1, 1]\n• speed ∈ [0, 1] (Skala 80)\n• lateral_velocity, yaw_rate\n• lookahead_angle_error (neu)",
            fontsize=8.2, color=NAVY, va="top",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CBD5E1", "lw": 1.0}, linespacing=1.42)

    ax.text(2.5, -1.85, "Action Space (2D, action_repeat = 2)\nsteering ∈ [−1, 1]  |  pedal ∈ [−1, 1] (Bremse / Gas)",
            ha="center", fontsize=8.8, fontweight="bold", color=NAVY,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FEF3C7", "edgecolor": AMBER, "lw": 1.2})

    fig.tight_layout(pad=0.2)
    fig.savefig(ASSETS / "diagram_sensors.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rows = load_summary()
    generate_learning_curves()
    generate_architecture_heatmap(rows)
    generate_ablation_chart()
    generate_sensor_diagram()
    print("Charts generated:", sorted(p.name for p in ASSETS.glob("*.png")))


if __name__ == "__main__":
    main()
