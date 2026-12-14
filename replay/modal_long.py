# /// script
# requires-python = ">=3.10"
# dependencies = ["modal", "matplotlib"]
# ///
"""Cache off versus on for long prompts, on one Modal H100.

    uv run replay/modal_long.py --dry-run                # plan and estimate, free
    uvx modal run replay/modal_long.py                   # same plan, via Modal, free
    uvx modal run --detach replay/modal_long.py --confirm    # rents the GPU
    uvx modal volume get agent-inference-results <run> results/modal
    uv run replay/modal_long.py --summarize results/modal/<run>

Needs a Modal secret called "huggingface" holding HF_TOKEN.

The server loads once, with prefix caching on. "Off" gives every request its own
cache salt, so nothing can be reused. "On" uses one salt per trial.
"""

import argparse
import csv
import json
import os
import random
import statistics
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path

try:
    import modal
except ImportError:  # the dry run and the summary do not need it
    modal = None

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
MODEL_REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
VLLM_VERSION = "0.34.0"

# Modal list prices per second, read from modal.com/pricing on 2026-12-14
GPU = "H100"
CPU_CORES, MEMORY_GIB = 4, 32
RATE = 0.001192 + CPU_CORES * 0.0000131 + MEMORY_GIB * 0.00000222

BUDGET = float(os.environ.get("BUDGET", "5"))
TIMEOUT = int(0.85 * BUDGET / RATE)  # hard stop for the GPU function, seconds
STARTUP_S = 420  # guess: image pull, model load, warmup
MARGIN = 1.35    # estimates above 32K tokens are extrapolated

BUCKETS = (("<16K", 0), ("16-32K", 16_000), ("32-64K", 32_000), ("64K+", 64_000))


def bucket(tokens):
    return [name for name, low in BUCKETS if tokens >= low][-1]


# ---------------------------------------------------------------- planning

def load_tokens():
    """task_id -> [(prompt, new, repeated) for each turn], from count_tokens.py."""
    tokens = defaultdict(list)
    with open(ROOT / "results" / "tokens.csv") as f:
        for r in csv.DictReader(f):
            tokens[r["task_id"]].append((int(r["total"]), int(r["new"]), int(r["repeated"])))
    return tokens


def choose(tokens, n_long, n_mid, n_short, max_turns, seed=0):
    """Pick tasks by their longest prompt. Returns [(task_id, turns_to_keep)]."""
    earlier = json.loads((ROOT / "results/gpu/20-tasks/cold-1.meta.json").read_text())["task_ids"]
    groups = {
        "64K+": [t for t, v in tokens.items() if max(x[0] for x in v) >= 64_000],
        "32-64K": [t for t, v in tokens.items() if 32_000 <= max(x[0] for x in v) < 64_000],
        # short references come from the earlier H100 run, so the two can be compared
        "ref": [t for t in earlier if t in tokens],
    }
    chosen, issues = [], set()
    for name, n in (("ref", n_short), ("64K+", n_long), ("32-64K", n_mid)):
        pool = sorted(groups[name])
        random.Random(seed).shuffle(pool)
        picked = 0
        for task_id in pool:
            if picked == n:
                break
            issue = "__".join(task_id.split("__")[:3])
            if issue in issues:
                continue
            issues.add(issue)
            picked += 1
            turns = tokens[task_id]
            keep = len(turns)
            if max_turns and name != "ref":
                # keep the first N turns, but never cut before the long ones appear
                low = dict(BUCKETS)[name]
                reached = next(i for i, x in enumerate(turns, 1) if x[0] >= low)
                keep = min(len(turns), max(max_turns, reached + 4))
            chosen.append((task_id, keep))
    return chosen


def fit(xs, ys):
    """Least squares line through (x, y)."""
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - slope * mx, slope


def speeds():
    """Per-token costs measured in the earlier H100 run."""
    rows = [json.loads(l) for l in open(ROOT / "results/gpu/20-tasks/cold-1.jsonl")]
    read = fit([r["prompt_tokens"] for r in rows], [r["ttft_s"] for r in rows])
    write = sum(r["total_s"] - r["ttft_s"] for r in rows) / sum(r["completion_tokens"] for r in rows)
    return read, write


def plan(args):
    tokens = load_tokens()
    chosen = choose(tokens, args.long, args.mid, args.short, args.max_turns)
    tasks = {}
    with open(ROOT / "data" / "tasks.jsonl") as f:
        keep = dict(chosen)
        for line in f:
            t = json.loads(line)
            if t["task_id"] in keep:
                t["turns"] = t["turns"][: keep[t["task_id"]]]
                t["messages"] = t["messages"][: t["turns"][-1]["n_messages"]]
                tasks[t["task_id"]] = t
    tasks = [tasks[task_id] for task_id, _ in chosen]

    (a, b), write_s = speeds()
    off = on = 0.0
    per_bucket = defaultdict(lambda: [0, 0])
    longest = 0
    print(f"{'task':58} {'turns':>5} {'longest prompt':>15} {'input tokens':>13}")
    for t in tasks:
        v = tokens[t["task_id"]][: len(t["turns"])]
        for (prompt, new, _), turn in zip(v, t["turns"]):
            reply_s = turn["max_tokens"] * write_s
            off += a + b * prompt + reply_s
            on += 0.04 + b * new + reply_s
            per_bucket[bucket(prompt)][0] += 1
            per_bucket[bucket(prompt)][1] += prompt
            longest = max(longest, prompt + turn["max_tokens"])
        print(f"{t['task_id'][:58]:58} {len(v):>5} {max(x[0] for x in v):>15,} {sum(x[0] for x in v):>13,}")

    print("\nprompt length   requests   input tokens (per run)")
    for name, _ in BUCKETS:
        n, total = per_bucket[name]
        print(f"{name:13} {n:>10} {total:>14,}")

    run_s = (off + on) * args.trials * MARGIN
    total_s = STARTUP_S + run_s
    print(f"\n{sum(n for n, _ in per_bucket.values())} requests, off and on, {args.trials} trial(s)")
    print(f"estimated GPU time: {total_s / 60:.0f} min "
          f"(off {off * args.trials / 60:.0f}, on {on * args.trials / 60:.0f}, "
          f"startup {STARTUP_S / 60:.0f}, x{MARGIN} margin on the runs)")
    print(f"estimated cost: ${total_s * RATE:.2f} on one {GPU} at ${RATE * 3600:.2f}/h")
    print(f"budget ${BUDGET:.2f}; hard timeout {TIMEOUT / 60:.0f} min (${TIMEOUT * RATE:.2f})")
    return tasks, total_s, longest


def add_plan_args(p):
    p.add_argument("--long", type=int, default=2, help="tasks reaching 64K+")
    p.add_argument("--mid", type=int, default=2, help="tasks reaching 32-64K")
    p.add_argument("--short", type=int, default=2, help="reference tasks under 32K")
    p.add_argument("--max-turns", type=int, default=0, help="cut long tasks to N turns")
    p.add_argument("--trials", type=int, default=1)


# ---------------------------------------------------------------- the run

def run_requests(Server, url, server, tasks, prompts, trials, path, done, deadline, commit):
    """Send every request off and on, saving each row as it arrives."""
    failures = 0
    with open(path, "a") as f:
        for trial in range(1, trials + 1):
            warm_salt = uuid.uuid4().hex
            for t in tasks:  # off then on per task, so a timeout leaves pairs
                for mode in ("off", "on"):
                    for turn, (ids, info) in enumerate(zip(prompts[t["task_id"]], t["turns"]), 1):
                        key = (t["task_id"], mode, trial, turn)
                        if key in done:
                            continue
                        if time.time() > deadline:
                            print("stopping before the hard timeout")
                            return
                        row = dict(zip(("task_id", "mode", "trial", "turn"), key))
                        if failures >= 5:
                            raise RuntimeError("five requests failed in a row; see rows.jsonl")
                        try:
                            r = server.complete(MODEL, ids, info["max_tokens"],
                                                uuid.uuid4().hex if mode == "off" else warm_salt)
                            row.update(
                                prompt_tokens=r["prompt_tokens"],
                                output_tokens=r["completion_tokens"],
                                ttft_s=r["ttft_s"], prefill_s=r["ttft_s"],
                                decode_s=r["total_s"] - r["ttft_s"],
                                total_s=r["total_s"], cached_tokens=r["cached_tokens"])
                        except Exception as error:  # keep going, record it
                            row["error"] = str(error)[:500]
                            server = Server(url)
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                        failures = failures + 1 if "error" in row else 0
                        if "error" not in row:
                            cached = row["cached_tokens"] or 0
                            if mode == "off" and cached:
                                commit()
                                raise RuntimeError(f"cache off reused {cached} tokens; stopping")
                            if mode == "on" and turn == 2 and not cached:
                                commit()
                                raise RuntimeError("cache on reused nothing on turn 2; stopping")
                    commit()
                    print(f"trial {trial} {mode:3} {t['task_id']}")


# ---------------------------------------------------------------- Modal

if modal:
    app = modal.App("agent-inference-long")
    hf_cache = modal.Volume.from_name("agent-inference-hf", create_if_missing=True)
    results = modal.Volume.from_name("agent-inference-results", create_if_missing=True)
    secret = modal.Secret.from_name("huggingface")
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(f"vllm=={VLLM_VERSION}")
        # the FlashInfer sampler compiles at startup and fails on this image
        .env({"HF_HOME": "/hf", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
        .add_local_file(HERE / "replay.py", "/root/replay.py")
        .add_local_file(HERE / "render.py", "/root/render.py")
    )

    @app.function(image=image, volumes={"/hf": hf_cache}, secrets=[secret], timeout=1800)
    def download():
        """Fetch the weights on a CPU machine, so the GPU does not wait for them."""
        from huggingface_hub import snapshot_download
        from render import MODEL as TOKENIZER, REVISION

        snapshot_download(MODEL, revision=MODEL_REVISION, ignore_patterns=["original/*"])
        snapshot_download(TOKENIZER, revision=REVISION,
                          allow_patterns=["tokenizer*", "special_tokens_map.json"])
        hf_cache.commit()

    @app.function(image=image, gpu=GPU, cpu=CPU_CORES, memory=MEMORY_GIB * 1024,
                  volumes={"/hf": hf_cache, "/out": results}, secrets=[secret],
                  timeout=TIMEOUT, retries=0, max_containers=1)
    def bench(run, tasks, trials, max_len, time_limit):
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        from render import MODEL as TOKENIZER, REVISION
        from replay import Server, tokenize_task

        out = Path("/out") / run
        out.mkdir(parents=True, exist_ok=True)
        path = out / "rows.jsonl"
        stamp = out / "started"
        if not stamp.exists():
            stamp.write_text(str(time.time()))
            results.commit()
        deadline = float(stamp.read_text()) + time_limit - 90
        if time.time() > deadline:
            print("time budget already used; not starting the server")
            return
        # if Modal restarts the container, skip what is already saved
        done = set()
        if path.exists():
            done = {(r["task_id"], r["mode"], r["trial"], r["turn"])
                    for r in map(json.loads, path.read_text().splitlines()) if "error" not in r}

        tokenizer = AutoTokenizer.from_pretrained(snapshot_download(
            TOKENIZER, revision=REVISION, local_files_only=True,
            allow_patterns=["tokenizer*", "special_tokens_map.json"]))
        prompts = {t["task_id"]: tokenize_task(tokenizer, t) for t in tasks}

        log = open(out / "server.log", "a")
        proc = subprocess.Popen(
            ["vllm", "serve", MODEL, "--revision", MODEL_REVISION,
             "--tokenizer-revision", MODEL_REVISION, "--port", "8000",
             "--max-model-len", str(max_len), "--enable-prefix-caching",
             "--enable-prompt-tokens-details"],
            stdout=log, stderr=subprocess.STDOUT)
        url = "http://127.0.0.1:8000"
        try:
            for _ in range(180):
                try:
                    if Server(url).request("GET", "/health").status == 200:
                        break
                except OSError:
                    pass
                if proc.poll() is not None:
                    print((out / "server.log").read_text()[-4000:])
                    raise RuntimeError("server exited; see server.log")
                time.sleep(5)
            server = Server(url)
            for _ in range(3):
                server.complete(MODEL, tokenizer("warmup " + uuid.uuid4().hex * 20)["input_ids"],
                                8, uuid.uuid4().hex)
            (out / "meta.json").write_text(json.dumps({
                "model": MODEL, "revision": MODEL_REVISION, "vllm": VLLM_VERSION, "gpu": GPU,
                "gpu_name": subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                           capture_output=True, text=True).stdout.strip(),
                "max_model_len": max_len, "trials": trials,
                "tasks": {t["task_id"]: len(t["turns"]) for t in tasks},
            }, indent=2) + "\n")
            results.commit()

            run_requests(Server, url, server, tasks, prompts, trials, path, done,
                         deadline, results.commit)
        finally:
            proc.terminate()
            log.close()
            results.commit()

    @app.local_entrypoint()
    def main(confirm: bool = False, long: int = 2, mid: int = 2, short: int = 2,
             max_turns: int = 0, trials: int = 1):
        args = argparse.Namespace(long=long, mid=mid, short=short,
                                  max_turns=max_turns, trials=trials)
        tasks, seconds, longest = plan(args)
        if seconds * RATE > 0.9 * BUDGET:
            sys.exit("estimate is too close to the budget; use fewer tasks or --max-turns")
        if not confirm:
            print("\nnothing was run. Add --confirm to rent the GPU.")
            return
        run = time.strftime("long-%Y%m%d-%H%M")
        print(f"\nrun name: {run}\n"
              f"uvx modal volume get agent-inference-results {run} results/modal\n"
              f"uv run replay/modal_long.py --summarize results/modal/{run}\n")
        download.remote()
        max_len = (longest // 4096 + 1) * 4096
        bench.remote(run, tasks, trials, max_len, TIMEOUT)


# ---------------------------------------------------------------- summary

def summarize(folder):
    folder = Path(folder)
    rows = [json.loads(l) for l in (folder / "rows.jsonl").read_text().splitlines() if l]
    good = {(r["task_id"], r["trial"], r["turn"], r["mode"]): r for r in rows if "error" not in r}
    # only requests that finished in both modes are compared
    pairs = [(r, good[k[:3] + ("on",)]) for k, r in good.items()
             if k[3] == "off" and k[:3] + ("on",) in good]
    if not pairs:
        sys.exit("no request finished in both modes")

    fields = ["task_id", "mode", "trial", "turn", "prompt_tokens", "output_tokens",
              "ttft_s", "prefill_s", "decode_s", "total_s", "cached_tokens", "error"]
    with open(folder / "requests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)

    summary = []
    for name, _ in BUCKETS:
        group = [(a, b) for a, b in pairs if bucket(a["prompt_tokens"]) == name]
        if not group:
            continue
        entry = {"bucket": name, "requests": len(group),
                 "median_prompt_tokens": statistics.median(a["prompt_tokens"] for a, _ in group)}
        entry["mean_output_tokens"] = round(statistics.fmean(a["output_tokens"] for a, _ in group))
        for label, side in (("off", 0), ("on", 1)):
            entry[f"median_ttft_{label}_s"] = statistics.median(p[side]["ttft_s"] for p in group)
            for key in ("prefill", "decode", "total"):
                entry[f"{key}_{label}_s"] = sum(p[side][f"{key}_s"] for p in group)
        entry["saved_pct"] = 100 * (1 - entry["total_on_s"] / entry["total_off_s"])
        summary.append(entry)

    (folder / "summary.json").write_text(json.dumps({
        "buckets": summary,
        "note": "prefill_s is time to first token, so an approximation of prefill. "
                "Off means a new cache salt per request, not caching disabled.",
        "errors": sum("error" in r for r in rows),
        "unpaired_requests": len(good) - 2 * len(pairs),
        "cached_tokens_in_off_runs": sum(a["cached_tokens"] or 0 for a, _ in pairs),
    }, indent=2) + "\n")
    with open(folder / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    print(f"{'bucket':8} {'n':>5} {'TTFT off':>9} {'TTFT on':>8} {'total off':>10} {'total on':>9} {'saved':>6}")
    for e in summary:
        print(f"{e['bucket']:8} {e['requests']:>5} {e['median_ttft_off_s']:>8.3f}s "
              f"{e['median_ttft_on_s']:>7.3f}s {e['total_off_s']:>9.0f}s {e['total_on_s']:>8.0f}s "
              f"{e['saved_pct']:>5.0f}%")

    earlier = {(r["task_id"], r["turn"]): r for r in map(
        json.loads, open(ROOT / "results/gpu/20-tasks/cold-1.jsonl"))}
    same = [(a, earlier[a["task_id"], a["turn"]]) for a, _ in pairs
            if (a["task_id"], a["turn"]) in earlier]
    if same:
        for key in ("ttft_s", "total_s"):
            ratio = sum(a[key] for a, _ in same) / sum(b[key] for _, b in same)
            print(f"reference tasks, cache off: {key} is {ratio:.2f}x the earlier H100 run "
                  f"({len(same)} requests)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160, facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    x = [e["median_prompt_tokens"] / 1000 for e in summary]
    y = [e["saved_pct"] for e in summary]
    ax.plot(x, y, color="#2a78d6", linewidth=2, marker="o", markersize=8)
    for xx, yy, e in zip(x, y, summary):
        ax.annotate(f"{e['bucket']}: {yy:.0f}%", (xx, yy), textcoords="offset points",
                    xytext=(0, 10), ha="center", color="#0b0b0b")
    ax.set_title("Model time saved by the cache, by prompt length", loc="left", color="#0b0b0b")
    ax.set_xlabel("Median prompt length, thousand tokens", color="#52514e")
    ax.set_ylabel("Saved, %", color="#52514e")
    ax.set_ylim(0, max(y) * 1.25)
    ax.set_xlim(0, max(x) * 1.15)
    ax.grid(axis="y", color="#e5e4e0", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors="#52514e", length=0)
    fig.tight_layout()
    fig.savefig(folder / "saving.png", facecolor="#fcfcfb")
    print(f"wrote requests.csv, summary.csv, summary.json, saving.png in {folder}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summarize", metavar="DIR")
    add_plan_args(p)
    a = p.parse_args()
    if a.summarize:
        summarize(a.summarize)
    elif a.dry_run:
        plan(a)
    else:
        p.error("use --dry-run or --summarize here; run the benchmark with `uvx modal run`")
