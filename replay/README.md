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

### Many sessions at once

`--sessions N` keeps N tasks running together, each sending its turns in order.
When one task finishes, the next one starts. Use it with `--real-gaps`, so one
session's requests arrive while another is waiting on a tool and can push its
cache out. Waits longer than `--gap-cap` (30 s) are cut short.

```bash
uv run replay/replay.py --label sessions-8 --tasks 40 --sessions 8 --real-gaps
```

The summary shows how much of each task's previous prompt was still cached when
its next request arrived, which is what other sessions take away. A run with
more than one session cannot be resumed; use a new label.

## On a rented GPU

On a Linux machine with an NVIDIA GPU (tested on an H100 with 80 GB) and access
to `meta-llama/Llama-3.1-8B-Instruct`:

```bash
TASKS=1 TRIALS=1 bash replay/run_gpu.sh   # smoke test
bash replay/run_gpu.sh                    # 20 tasks, cold and warm, 3 trials
```

Results go to `results/gpu/`. The full run took about 1.5 hours on an H100.
Copy the results off and delete the machine as soon as it finishes.

Then make the table:

```bash
python3 replay/summarize.py
uv run replay/plot.py         # charts
```

## Longer prompts on Modal

```bash
uv run replay/modal_long.py --dry-run   # plan and cost estimate, free
```

The commands to run and summarize it are at the top of `modal_long.py`.
