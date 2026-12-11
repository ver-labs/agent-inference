"""Turn one request into the exact text Llama 3.1 8B would see.

Shared by token counting and (later) replay, so both use identical prompts.
"""

import json

MODEL = "mlx-community/Meta-Llama-3.1-8B-Instruct-8bit"
REVISION = "142d428004044c37c441272c91316251d9aecc58"
DATE = "26 Jul 2024"  # fixed, so the system header never changes between runs


def normalize(message):
    """Write tool calls as text.

    Llama 3.1's chat template rejects messages with more than one tool call,
    and some Claude sessions have two or three.
    """
    calls = message.get("tool_calls")
    if not calls:
        return {"role": message["role"], "content": message.get("content") or ""}
    parts = [message.get("content") or ""]
    for call in calls:
        f = call["function"]
        parts.append(f'{{"name": {json.dumps(f["name"])}, "parameters": {f["arguments"]}}}')
    return {"role": message["role"], "content": "\n".join(p for p in parts if p)}


def render(tokenizer, messages):
    return tokenizer.apply_chat_template(
        [normalize(m) for m in messages],
        tokenize=False,
        add_generation_prompt=True,
        date_string=DATE,
    )
