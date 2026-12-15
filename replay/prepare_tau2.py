"""Turn tau2-bench results into the same task format as prepare.py.

Usage: uv run replay/prepare_tau2.py

Writes data/tau2.jsonl. Each simulation is one task. The agent's view is the
domain policy as the system message, then the conversation with the simulated
user and the tools. One request is sent for every agent reply after the opening
greeting.

gap_s is the time between the agent's previous reply and the message it is now
answering. For a tool result that is about 0. For a user message it is the time
the simulated user took to write it, standing in for a person typing.
"""

import json
import urllib.request
from datetime import datetime
from pathlib import Path

REPO = "sierra-research/tau2-bench"
COMMIT = "989d3285ae669e49503324bdb9981bf14fccedeb"
FILES = [
    "gpt-4.1-2025-04-14_airline_default_gpt-4.1-2025-04-14_4trials.json",
    "gpt-4.1-2025-04-14_retail_default_gpt-4.1-2025-04-14_4trials.json",
]
DEFAULT_MAX_TOKENS = 256
DATA = Path(__file__).resolve().parent.parent / "data"


def download(name):
    path = DATA / "tau2" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/data/tau2/results/final/{name}"
        urllib.request.urlretrieve(url, path)
    return path


def agent_view(message):
    """The message as the agent saw it, or None if the agent never saw it."""
    if message["role"] == "tool":
        if message.get("requestor") == "user":
            return None
        return {"role": "tool", "content": message["content"] or ""}
    if message["role"] == "user" and not message["content"]:
        return None  # the user made a tool call, which the agent does not see
    out = {"role": message["role"], "content": message["content"] or ""}
    if message.get("tool_calls"):
        out["tool_calls"] = [
            {"id": c["id"], "type": "function",
             "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
            for c in message["tool_calls"]
        ]
    return out


def to_task(task_id, model, policy, messages):
    """Return the task, or None if the agent made no request."""
    stamp = lambda m: datetime.fromisoformat(m["timestamp"])
    seen = [{"role": "system", "content": policy}]
    turns = []
    last_reply = None  # timestamp of the agent's latest reply
    last_seen = None  # timestamp of the latest message the agent saw
    for m in messages:
        view = agent_view(m)
        if view is None:
            continue
        if m["role"] == "assistant":
            if seen[1:]:  # not the opening greeting
                gap = max((last_seen - last_reply).total_seconds(), 0.0) if last_reply else 0.0
                usage = m.get("usage") or {}
                turns.append({
                    "n_messages": len(seen),
                    "gap_s": gap,
                    "max_tokens": usage.get("completion_tokens") or DEFAULT_MAX_TOKENS,
                })
            last_reply = stamp(m)
        seen.append(view)
        last_seen = stamp(m)
    if not turns:
        return None
    return {"task_id": task_id, "model": model, "messages": seen, "turns": turns}


def main():
    kept = requests = 0
    with open(DATA / "tau2.jsonl", "w") as out:
        for name in FILES:
            result = json.load(open(download(name)))
            domain = name.split("_")[1]
            policy = result["info"]["environment_info"]["policy"]
            model = result["info"]["agent_info"]["llm"]
            for sim in result["simulations"]:
                task_id = f"tau2__{domain}__{sim['task_id']}__t{sim['trial']}"
                task = to_task(task_id, model, policy, sim["messages"])
                if task is None:
                    continue
                out.write(json.dumps(task) + "\n")
                kept += 1
                requests += len(task["turns"])
    print(f"written: {kept} tasks, {requests} requests")


if __name__ == "__main__":
    main()
