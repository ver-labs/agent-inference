# replay

Trace conversion and replay scripts. Run in order:

```bash
uv run replay/prepare.py       # download traces, write data/tasks.jsonl
uv run replay/count_tokens.py  # count new and repeated tokens per turn
```
