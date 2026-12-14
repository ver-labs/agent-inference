# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""Draw the warm versus cold charts from the raw timings.

    uv run replay/plot.py

Writes results/ttft.png, results/time.png and results/share.png.
"""
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results/gpu/20-tasks"
INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e5e4e0"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#c9c8c2"


def load(mode):
    return [
        [json.loads(line) for line in open(path)]
        for path in sorted(RUNS.glob(f"{mode}-*.jsonl"))
    ]


cold, warm = load("cold"), load("warm")


def per_trial(trials, value):
    """Median over trials of a sum over requests."""
    return statistics.median(sum(value(r) for r in t) for t in trials)


def figure(height, title, subtitle):
    fig, ax = plt.subplots(figsize=(9, height), dpi=160, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    fig.text(0.02, 1 - 0.28 / height, title, color=INK, fontsize=14)
    fig.text(0.02, 1 - 0.55 / height, subtitle, color=MUTED, fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    return fig, ax


def save(fig, name):
    fig.savefig(ROOT / "results" / name, facecolor=SURFACE)
    plt.close(fig)


# 1. Time to first token against prompt size, one dot per request
fig, ax = figure(
    5,
    "Cold, the wait grows with the conversation. Warm, it mostly stays flat",
    "Time to first token for each of 536 requests, median of 3 trials",
)
for trials, label, colour in ((cold, "Cold", ORANGE), (warm, "Warm", BLUE)):
    x = [r["prompt_tokens"] for r in trials[0]]
    y = [statistics.median(t[i]["ttft_s"] for t in trials) for i in range(len(x))]
    ax.scatter(x, y, s=16, color=colour, edgecolor=SURFACE, linewidth=0.5, label=label)
ax.set_xlabel("Prompt size, tokens", color=MUTED)
ax.set_ylabel("Seconds to first token", color=MUTED)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}K"))
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left", labelcolor=INK)
fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.11)
save(fig, "ttft.png")

# 2. Where model time goes, cold and warm
first = [per_trial(t, lambda r: r["ttft_s"]) for t in (cold, warm)]
total = [per_trial(t, lambda r: r["total_s"]) for t in (cold, warm)]
rest = [t - f for t, f in zip(total, first)]
fig, ax = figure(
    3.2,
    "The cache cuts the wait, not the writing",
    "Model time summed over 20 tasks, seconds",
)
y = [1, 0]
ax.barh(y, first, height=0.55, color=ORANGE, edgecolor=SURFACE, linewidth=2,
        label="Before first token (mostly reading)")
ax.barh(y, rest, left=first, height=0.55, color=GREY, edgecolor=SURFACE, linewidth=2,
        label="After first token (mostly writing)")
for yy, f, r, t in zip(y, first, rest, total):
    inside = f > 80
    ax.text(f / 2 if inside else f + 12, yy, f"{f:.0f} s", color=INK,
            ha="center" if inside else "left", va="center")
    ax.text(f + r / 2, yy, f"{r:.0f} s", color=INK, ha="center", va="center")
    ax.text(t + 12, yy, f"{t:,.0f} s total", color=INK, va="center")
ax.set_yticks(y, ["Cold", "Warm"])
ax.set_xticks([])
ax.set_xlim(0, max(total) * 1.14)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.02), ncols=2, labelcolor=INK)
fig.subplots_adjust(left=0.07, right=0.98, top=0.76, bottom=0.17)
save(fig, "time.png")

# 3. Output tokens are a tiny share of tokens and a huge share of warm time
tokens_in = per_trial(warm, lambda r: r["prompt_tokens"])
tokens_out = per_trial(warm, lambda r: r["completion_tokens"])
out_share = tokens_out / (tokens_in + tokens_out)
time_share = rest[1] / total[1]
fig, ax = figure(
    3.2,
    f"Replies are {out_share:.0%} of the tokens and {time_share:.0%} of the warm model time",
    "Warm cache, 20 tasks",
)
for yy, share, part, other in (
    (1, out_share, "reply", "prompt"),
    (0, time_share, "writing", "before first token"),
):
    ax.barh(yy, share, height=0.55, color=ORANGE, edgecolor=SURFACE, linewidth=2)
    ax.barh(yy, 1 - share, left=share, height=0.55, color=GREY, edgecolor=SURFACE, linewidth=2)
    if share > 0.5:
        ax.text(share / 2, yy, f"{part} {share:.0%}", color=INK, ha="center", va="center")
        ax.text(1.01, yy, f"{other} {1 - share:.0%}", color=INK, va="center")
    else:
        ax.text(share + (1 - share) / 2, yy, f"{other} {1 - share:.0%}", color=INK,
                ha="center", va="center")
        ax.text(-0.008, yy, f"{part} {share:.0%}", color=INK, ha="right", va="center")
ax.set_yticks([])
ax.set_xticks([])
ax.text(-0.25, 1, "Tokens", color=MUTED, va="center")
ax.text(-0.25, 0, "Time", color=MUTED, va="center")
ax.set_xlim(-0.26, 1.24)
fig.subplots_adjust(left=0.02, right=0.98, top=0.76, bottom=0.05)
save(fig, "share.png")

print("wrote results/ttft.png, results/time.png, results/share.png")
