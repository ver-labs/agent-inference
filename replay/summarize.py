"""Turn the raw timings into results/gpu.md.

    python3 replay/summarize.py [results/gpu/20-tasks]

Standard library only.
"""
import collections
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/gpu/20-tasks"
repeated = {
    (r["task_id"], int(r["turn"])): int(r["repeated"])
    for r in csv.DictReader(open(ROOT / "results/tokens.csv"))
}


def load(path):
    return [json.loads(line) for line in open(path)]


def stats(rows):
    ttft = sorted(r["ttft_s"] for r in rows)
    total = sum(r["total_s"] for r in rows)
    first = sum(ttft)
    prompt = sum(r["prompt_tokens"] for r in rows)
    cached = sum(r["cached_tokens"] or 0 for r in rows)
    return {
        "requests": len(rows),
        "failed": sum(
            "error" in r
            or r["prompt_tokens"] != r["sent_tokens"]
            or r["completion_tokens"] != r["max_tokens"]
            for r in rows
        ),
        "p50": statistics.median(ttft),
        "p95": ttft[int(0.95 * (len(ttft) - 1))],
        "total": total,
        "first": first,
        "rest": total - first,
        "cached": cached / prompt,
        "first_turn_cached": sum(r["cached_tokens"] or 0 for r in rows if r["turn"] == 1),
        "later_cached": sum(r["cached_tokens"] or 0 for r in rows if r["turn"] > 1),
        "later_repeated": sum(repeated[r["task_id"], r["turn"]] for r in rows if r["turn"] > 1),
    }


runs = {
    mode: [stats(load(p)) for p in sorted(run_dir.glob(f"{mode}-*.jsonl"))]
    for mode in ("cold", "warm")
}
if not runs["cold"] or len(runs["cold"]) != len(runs["warm"]):
    sys.exit(f"need the same number of cold and warm runs in {run_dir}")


def mid(mode, key):
    return statistics.median(t[key] for t in runs[mode])


tasks = json.load(open(run_dir / "cold-1.meta.json"))["task_ids"]
models = collections.Counter(t.split("__")[3] for t in tasks)
projects = collections.Counter(t.split("__")[1] for t in tasks)
every = runs["cold"] + runs["warm"]
ttft_speedup = mid("cold", "p50") / mid("warm", "p50")
saved = 1 - mid("warm", "total") / mid("cold", "total")
hardware = (run_dir / "gpu.txt").read_text().splitlines()

out = [
    "# Warm versus cold cache",
    "",
    "Made by `python3 replay/summarize.py`. Do not edit by hand.",
    "",
    f"Llama 3.1 8B Instruct, {hardware[1].split(',')[0]}, {hardware[-1]}. "
    f"{len(tasks)} tasks, {runs['cold'][0]['requests']} requests per run, "
    f"{len(runs['cold'])} trials, one request at a time.",
    "",
    f"**The first token arrived {ttft_speedup:.0f}x sooner with a warm cache. "
    f"Total model time fell {saved:.0%}.**",
    "",
    "Each value is the median of the trials.",
    "",
    "| | Cold | Warm |",
    "| --- | --- | --- |",
]
for label, key, fmt in (
    ("Time to first token, median", "p50", "{:.3f} s"),
    ("Time to first token, p95", "p95", "{:.3f} s"),
    ("Total model time", "total", "{:.0f} s"),
    ("Time before first token, summed", "first", "{:.0f} s"),
    ("Time after first token, summed", "rest", "{:.0f} s"),
    ("Input tokens served from cache", "cached", "{:.1%}"),
):
    out.append(f"| {label} | {fmt.format(mid('cold', key))} | {fmt.format(mid('warm', key))} |")
out += [
    "",
    f"After the first token, which is mostly writing the reply, took "
    f"{mid('cold', 'rest') / mid('cold', 'total'):.0%} of model time cold and "
    f"{mid('warm', 'rest') / mid('warm', 'total'):.0%} warm.",
    "",
    "## Each trial",
    "",
    "| Run | Median TTFT | p95 TTFT | Total model time | Cached | Bad requests |",
    "| --- | --- | --- | --- | --- | --- |",
]
for mode in ("cold", "warm"):
    for i, t in enumerate(runs[mode], 1):
        out.append(
            f"| {mode}-{i} | {t['p50']:.3f} s | {t['p95']:.3f} s | {t['total']:.0f} s "
            f"| {t['cached']:.1%} | {t['failed']} |"
        )
warm = runs["warm"][0]
out += [
    "",
    f"{sum(t['requests'] for t in every)} requests in all, "
    f"{sum(t['failed'] for t in every)} with an error or a token count mismatch.",
    "",
    "## Where the cache hits came from",
    "",
    f"- First turn of each task: {warm['first_turn_cached']:,} cached tokens "
    "(text shared with an earlier task in the same run)",
    f"- Later turns: {warm['later_cached']:,} cached, out of "
    f"{warm['later_repeated']:,} repeated from the turn before",
    "",
    "## Tasks",
    "",
    "- Recorded with: " + ", ".join(f"{k} {v}" for k, v in models.most_common()),
    "- Projects: " + ", ".join(f"{k} {v}" for k, v in projects.most_common()),
    "",
    f"Raw timings: `{run_dir.resolve().relative_to(ROOT)}/`",
    "",
]
(ROOT / "results/gpu.md").write_text("\n".join(out))
print("\n".join(out))
