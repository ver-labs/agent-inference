"""Turn BFCL multi-turn results into the same task format as prepare.py.

Usage: uv run replay/prepare_bfcl.py

Writes data/bfcl.jsonl. Each multi-turn test case is one task. A request is sent
for every model step: the user's question, then each function call with its
result, in the order the log recorded them.

gap_s is always 0, because BFCL's tools are simulated Python classes that answer
at once. The log does not include the function documentation BFCL gives the
model, so these prompts are shorter than the ones in the original runs.
"""

import json
import urllib.request
from pathlib import Path

REPO = "HuanzhiMao/BFCL-Result"
COMMIT = "cadd76a8dc62984e7bf15ecaf358f070bae745cc"
RUN = "2025-12-16/result/claude-sonnet-4-5-20250929-FC/multi_turn"
CATEGORIES = ["base", "miss_func", "miss_param"]
MODEL = "claude-sonnet-4-5"
SYSTEM = "You are a helpful assistant that calls functions to complete the user's requests."
DATA = Path(__file__).resolve().parent.parent / "data"


def download(category):
    name = f"BFCL_v4_multi_turn_{category}_result.json"
    path = DATA / "bfcl" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{RUN}/{name}"
        urllib.request.urlretrieve(url, path)
    return path


def step_messages(step):
    """Turn one logged step into chat messages: the model's reply, then tool results."""
    out = []
    for entry in step:
        if entry["role"] == "assistant":
            calls = [c for c in entry["content"] if isinstance(c, dict)]
            text = "\n".join(c for c in entry["content"] if isinstance(c, str))
            message = {"role": "assistant", "content": text}
            if calls:
                message["tool_calls"] = [
                    {"type": "function", "function": {"name": name, "arguments": args}}
                    for call in calls for name, args in call.items()
                ]
            out.append(message)
        elif entry["role"] == "tool":
            out.append({"role": "tool", "content": entry["content"]})
    return out


def query_messages(query):
    """The user messages that open a turn."""
    return [
        {"role": m["role"], "content": "".join(part["text"] for part in m["content"])}
        for m in query
    ]


def to_task(task_id, row):
    """Return the task, or None if the log has no model steps."""
    logs = [e for e in row["inference_log"] if isinstance(e, dict)]
    messages = [{"role": "system", "content": SYSTEM}]
    turns = []
    for log, out_tokens in zip(logs, row["output_token_count"]):
        messages += query_messages(log["begin_of_turn_query"])
        for i, tokens in enumerate(out_tokens):
            step = log.get(f"step_{i}")
            if step is None:
                break
            turns.append({"n_messages": len(messages), "gap_s": 0.0,
                          "max_tokens": max(tokens, 1)})
            messages += step_messages(step)
    if not turns:
        return None
    return {"task_id": task_id, "model": MODEL, "messages": messages, "turns": turns}


def main():
    kept = requests = 0
    with open(DATA / "bfcl.jsonl", "w") as out:
        for category in CATEGORIES:
            for line in open(download(category)):
                row = json.loads(line)
                task = to_task(f"bfcl__{row['id']}__t0", row)
                if task is None:
                    continue
                out.write(json.dumps(task) + "\n")
                kept += 1
                requests += len(task["turns"])
    print(f"written: {kept} tasks, {requests} requests")


if __name__ == "__main__":
    main()
