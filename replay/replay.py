# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub", "transformers", "jinja2"]
# ///
"""Replay agent traces against a Llama 3.1 8B server and time every request.

Usage (after replay/prepare.py and replay/count_tokens.py, with a server running):

    uv run replay/replay.py --label cold
    uv run replay/replay.py --label warm

The script sends the same requests whatever the label. Cold versus warm is
decided by how the server was started; check cached_tokens in the output.

--sessions N keeps N tasks running at once, each sending its own turns in order.
The default is one task, so one request in flight.

Writes results/timings/<label>.jsonl (one row per request) and <label>.meta.json.
"""

import argparse
import csv
import http.client
import json
import random
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from urllib.parse import urlsplit

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from render import MODEL, REVISION, render

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_DIR = ROOT / "data" / "tokenizer"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--label", help="name of this run, e.g. cold or warm-2")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default=MODEL, help="model name the server serves")
    p.add_argument("--traces", default="tasks", choices=["tasks", "tau2", "bfcl"],
                   help="which file in data/ to replay (tasks is SWE-bench)")
    p.add_argument("--tasks", type=int, default=5, help="how many tasks to replay")
    p.add_argument("--max-context", type=int, default=32768,
                   help="skip tasks whose largest prompt plus reply exceeds this")
    p.add_argument("--seed", type=int, default=0, help="which tasks get picked")
    p.add_argument("--sessions", type=int, default=1,
                   help="how many tasks to run at the same time")
    p.add_argument("--real-gaps", action="store_true",
                   help="wait for the recorded gap before each request")
    p.add_argument("--gap-cap", type=float, default=30.0, help="longest wait, seconds")
    p.add_argument("--reset-between-tasks", action="store_true",
                   help="empty the prefix cache before each task "
                        "(server needs VLLM_SERVER_DEV_MODE=1)")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "timings")
    p.add_argument("--dry-run", action="store_true",
                   help="pick and tokenize the tasks, send nothing")
    args = p.parse_args()
    if not args.dry_run and not args.label:
        p.error("--label is required unless --dry-run")
    if args.sessions < 1:
        p.error("--sessions must be at least 1")
    if args.sessions > 1 and args.reset_between_tasks:
        p.error("--reset-between-tasks would empty the cache under other sessions")
    return args


def largest_need(tasks, traces, tokenizer):
    """Most tokens any request of each task needs, prompt plus reply."""
    largest = {}
    if traces == "tasks":
        with open(ROOT / "results" / "tokens.csv") as f:
            for row in csv.DictReader(f):
                task = tasks[row["task_id"]]
                reply = task["turns"][int(row["turn"]) - 1]["max_tokens"]
                need = int(row["total"]) + reply
                largest[row["task_id"]] = max(need, largest.get(row["task_id"], 0))
        return largest
    for task_id, task in tasks.items():  # prompts only grow, so the last turn is the largest
        last = task["turns"][-1]
        prompt = render(tokenizer, task["messages"][: last["n_messages"]])
        largest[task_id] = len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) + max(
            t["max_tokens"] for t in task["turns"])
    return largest


def pick_tasks(n, max_context, seed, traces, tokenizer):
    """Choose tasks that fit the context, at most one per GitHub issue."""
    tasks = {}
    with open(ROOT / "data" / f"{traces}.jsonl") as f:
        for line in f:
            task = json.loads(line)
            tasks[task["task_id"]] = task

    largest = largest_need(tasks, traces, tokenizer)

    fitting = sorted(t for t in tasks if largest[t] <= max_context)
    random.Random(seed).shuffle(fitting)
    chosen, issues = [], set()
    for task_id in fitting:
        issue = "__".join(task_id.split("__")[:3])
        if issue not in issues:
            issues.add(issue)
            chosen.append(tasks[task_id])
        if len(chosen) == n:
            break
    return chosen, len(fitting)


def tokenize_task(tokenizer, task):
    return [
        tokenizer(render(tokenizer, task["messages"][: t["n_messages"]]),
                  add_special_tokens=False)["input_ids"]
        for t in task["turns"]
    ]


class Server:
    def __init__(self, url):
        parts = urlsplit(url)
        cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        self.conn = cls(parts.netloc, timeout=900)

    def reconnect(self):
        """vLLM drops idle connections after 5 s; open a new one before timing."""
        self.conn.close()
        self.conn.connect()

    def request(self, method, path, body=None):
        headers = {"Content-Type": "application/json"} if body else {}
        self.conn.request(method, path, json.dumps(body) if body else None, headers)
        return self.conn.getresponse()

    def get_json(self, path):
        response = self.request("GET", path)
        data = response.read()
        return json.loads(data) if response.status == 200 else None

    def complete(self, model, prompt_ids, max_tokens, cache_salt):
        """Stream one completion and time it."""
        body = {
            "model": model,
            "prompt": prompt_ids,
            "max_tokens": max_tokens,
            # force the recorded reply length so every run does the same work
            "min_tokens": max_tokens,
            "ignore_eos": True,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "cache_salt": cache_salt,
        }
        start = time.perf_counter()
        response = self.request("POST", "/v1/completions", body)
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read()[:500]!r}")
        first, usage = None, {}
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(str(chunk["error"]))
            if chunk.get("choices") and first is None:
                first = time.perf_counter()
            usage = chunk.get("usage") or usage
        end = time.perf_counter()
        response.read()  # finish the response so the connection can be reused
        if first is None:
            raise RuntimeError("stream ended without any output")
        details = usage.get("prompt_tokens_details") or {}
        return {
            "ttft_s": first - start,
            "total_s": end - start,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": details.get("cached_tokens"),
        }


def finished_rows(path, tasks):
    """Rows of tasks that completed without errors, so a rerun can skip them."""
    if not path.exists():
        return [], set()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    done = set()
    for task in tasks:
        ok = {r["turn"] for r in rows if r["task_id"] == task["task_id"] and "error" not in r}
        if len(ok) == len(task["turns"]):
            done.add(task["task_id"])
    return [r for r in rows if r["task_id"] in done], done


def replay_task(server, args, task, prompts, salt, run_start, record):
    """Send one task's turns in order. Returns the connection to use next."""
    if args.reset_between_tasks:
        response = server.request("POST", "/reset_prefix_cache")
        response.read()
        if response.status != 200:
            sys.exit("cache reset failed; start the server with VLLM_SERVER_DEV_MODE=1")
    for turn, (ids, t) in enumerate(zip(prompts, task["turns"]), start=1):
        wait = min(t["gap_s"], args.gap_cap) if args.real_gaps else 0
        time.sleep(wait)
        row = {"task_id": task["task_id"], "turn": turn,
               "sent_tokens": len(ids), "max_tokens": t["max_tokens"],
               "gap_s": t["gap_s"]}
        try:
            if wait:
                server.reconnect()
            row["sent_at_s"] = time.perf_counter() - run_start
            row.update(server.complete(args.model, ids, t["max_tokens"], salt))
        except (OSError, RuntimeError, http.client.HTTPException) as error:
            row["error"] = str(error)
            server = Server(args.url)
        record(row)
    return server


def run_sessions(args, jobs, salt, record):
    """Replay every (task, prompts) job, args.sessions tasks at a time."""
    waiting = deque(jobs)
    failures = []
    run_start = time.perf_counter()
    finished = 0

    def session():
        nonlocal finished
        server = Server(args.url)
        try:
            while waiting and not failures:
                try:
                    task, prompts = waiting.popleft()
                except IndexError:  # another session took the last one
                    return
                server = replay_task(server, args, task, prompts, salt, run_start, record)
                finished += 1
                print(f"[{finished}/{len(jobs)}] {task['task_id']}")
        except BaseException as error:  # hand it to the main thread
            failures.append(error)

    threads = [threading.Thread(target=session, daemon=True) for _ in range(args.sessions)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failures:
        raise failures[0]
    return time.perf_counter() - run_start


def reused_from_cache(rows):
    """For each follow-up request, how much of the previous prompt was still cached."""
    previous = {(r["task_id"], r["turn"] + 1): r["prompt_tokens"] for r in rows}
    return [(min(r["cached_tokens"], previous[key]), previous[key])
            for r in rows if (key := (r["task_id"], r["turn"])) in previous]


def main():
    args = parse_args()
    snapshot_download(MODEL, revision=REVISION, local_dir=TOKENIZER_DIR,
                      allow_patterns=["tokenizer*", "special_tokens_map.json"])
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    tasks, fitting = pick_tasks(args.tasks, args.max_context, args.seed, args.traces, tokenizer)
    if not tasks:
        sys.exit("no task fits --max-context")
    requests = sum(len(t["turns"]) for t in tasks)
    print(f"{fitting} tasks fit in {args.max_context} tokens; replaying "
          f"{len(tasks)} ({requests} requests)")

    if args.dry_run:
        prompt = sum(len(ids) for t in tasks for ids in tokenize_task(tokenizer, t))
        reply = sum(x["max_tokens"] for t in tasks for x in t["turns"])
        wait = sum(min(x["gap_s"], args.gap_cap) for t in tasks for x in t["turns"])
        for t in tasks:
            print(f"  {t['task_id']}  {len(t['turns'])} turns")
        print(f"input tokens: {prompt:,}\noutput tokens: {reply:,}\n"
              f"recorded gaps: {wait:,.0f} s")
        return

    server = Server(args.url)
    try:
        version = server.get_json("/version")
    except OSError as error:
        sys.exit(f"cannot reach a server at {args.url}: {error}")

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.label}.jsonl"
    rows, done = [], set()
    if args.sessions == 1:
        rows, done = finished_rows(path, tasks)
    elif path.exists():
        # resuming would run the remaining tasks under a lighter load
        sys.exit(f"{path} exists; pick a new --label")
    # new salt per run, so one run can never reuse another run's cache
    salt = uuid.uuid4().hex
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    (args.out / f"{args.label}.meta.json").write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(args).items()},
        "server_version": version,
        "server_models": server.get_json("/v1/models"),
        "commit": commit,
        "tokenizer_revision": REVISION,
        "task_ids": [t["task_id"] for t in tasks],
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }, indent=2) + "\n")

    # warmup with text unrelated to the tasks, so first-run setup is not timed
    for _ in range(3):
        ids = tokenizer("warmup " + uuid.uuid4().hex * 20)["input_ids"]
        server.complete(args.model, ids, 8, uuid.uuid4().hex)

    # tokenize before any timing
    jobs = [(task, tokenize_task(tokenizer, task))
            for task in tasks if task["task_id"] not in done]
    errors = mismatches = 0
    lock = threading.Lock()
    with open(path, "w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")

        def record(row):
            nonlocal errors, mismatches
            with lock:
                if "error" in row:
                    errors += 1
                else:
                    mismatches += (row["prompt_tokens"] != row["sent_tokens"]
                                   or row["completion_tokens"] != row["max_tokens"])
                out.write(json.dumps(row) + "\n")
                out.flush()

        wall = run_sessions(args, jobs, salt, record)

    ok = [r for r in map(json.loads, path.read_text().splitlines()) if "error" not in r]
    if ok:
        ttft = sorted(r["ttft_s"] for r in ok)
        cached = sum(r["cached_tokens"] or 0 for r in ok)
        print(f"requests: {len(ok)} ok, {errors} failed, {mismatches} token count mismatches")
        print(f"time to first token: median {ttft[len(ttft) // 2]:.3f} s, "
              f"p99 {ttft[int(len(ttft) * 0.99)]:.3f} s")
        print(f"sessions: {args.sessions}, wall time {wall:,.0f} s")
        if any(r["cached_tokens"] is not None for r in ok):
            print(f"cached: {cached / sum(r['prompt_tokens'] for r in ok):.1%} of input tokens")
            reuse = reused_from_cache(ok)
            if reuse:
                kept, had = map(sum, zip(*reuse))
                lost = sum(k < 0.95 * h for k, h in reuse)
                print(f"previous prompt still cached: {kept / had:.1%} "
                      f"({lost} of {len(reuse)} follow-ups lost more than 5%)")
        else:
            print("server did not report cached tokens "
                  "(start it with --enable-prompt-tokens-details)")
    print(f"wrote {path}")
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
