# replay

Trace conversion and replay scripts. Run in order:

```bash
uv run replay/prepare.py       # download traces, write data/tasks.jsonl
uv run replay/count_tokens.py  # count new and repeated tokens per turn
```

## Replay

Start a server, then run the script. Restart the server between cold and warm.
Tested with vllm-metal 0.34.0 on an M5 Mac with 24 GB.

```bash
# cold
vllm serve mlx-community/Meta-Llama-3.1-8B-Instruct-8bit --max-model-len 32768 --no-enable-prefix-caching --enable-prompt-tokens-details
uv run replay/replay.py --label cold

# warm
vllm serve mlx-community/Meta-Llama-3.1-8B-Instruct-8bit --max-model-len 32768 --enable-prefix-caching --enable-prompt-tokens-details
uv run replay/replay.py --label warm
```

`uv run replay/replay.py --dry-run` shows which tasks would run, without a server.
Recorded gaps are skipped by default; add `--real-gaps` to wait for them.
