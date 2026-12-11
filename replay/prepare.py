# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub", "pyarrow"]
# ///
"""Turn SWE-bench agent traces into an ordered list of requests per task.

Usage: uv run replay/prepare.py

Writes data/tasks.jsonl, one task per line:
    {"task_id", "model", "messages": [...],
     "turns": [{"n_messages", "gap_s", "max_tokens"}, ...]}

Request i of a task is messages[:turns[i]["n_messages"]]. Each message is stored
once, which is only valid because every turn extends the previous one. Tasks
where that is not true are left out and counted.
"""

import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

DATASET = "sammshen/lmcache-agentic-traces"
REVISION = "6e043b9e89865df3aec19fd5679286b683bfd70e"
PREFIX = "swebench__"
DATA = Path(__file__).resolve().parent.parent / "data"


def drop_nulls(value):
    """Parquet fills absent message fields with null; remove them."""
    if isinstance(value, dict):
        return {k: drop_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [drop_nulls(v) for v in value]
    return value


def load_rows(folder):
    for path in sorted(folder.glob("data/*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=200):
            for row in batch.to_pylist():
                if row["session_id"].startswith(PREFIX):
                    row["input"] = drop_nulls(row["input"])
                    yield row


def to_task(task_id, rows):
    """Return the task, or None if a turn does not extend the one before it."""
    rows.sort(key=lambda r: len(r["input"]))
    for prev, cur in zip(rows, rows[1:]):
        n = len(prev["input"])
        if len(cur["input"]) <= n or cur["input"][:n] != prev["input"]:
            return None
    return {
        "task_id": task_id,
        "model": rows[0]["model"],
        "messages": rows[-1]["input"],
        "turns": [
            {
                "n_messages": len(r["input"]),
                "gap_s": r["pre_gap"],
                "max_tokens": r["output_length"],
            }
            for r in rows
        ],
    }


def main():
    folder = Path(
        snapshot_download(
            DATASET,
            repo_type="dataset",
            revision=REVISION,
            allow_patterns=["data/*.parquet"],
            local_dir=DATA / "lmcache",
        )
    )

    sessions = defaultdict(list)
    for row in load_rows(folder):
        sessions[row["session_id"]].append(row)

    kept = turns = 0
    skipped = []
    with open(DATA / "tasks.jsonl", "w") as out:
        for task_id in sorted(sessions):
            task = to_task(task_id, sessions[task_id])
            if task is None:
                skipped.append(task_id)
                continue
            out.write(json.dumps(task) + "\n")
            kept += 1
            turns += len(task["turns"])

    print(f"sessions found: {len(sessions)}")
    print(f"written: {kept} tasks, {turns} requests")
    print(f"skipped (turns not prefix-extending): {len(skipped)}")
    for task_id in skipped[:10]:
        print(f"  {task_id}")


if __name__ == "__main__":
    main()
