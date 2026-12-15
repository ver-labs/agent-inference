# replay

Trace conversion and replay scripts. Run in order:

```bash
uv run replay/prepare.py       # download traces, write data/tasks.jsonl
uv run replay/count_tokens.py  # count new and repeated tokens per turn
```

### Other trace sets

Two more sets use the same task format. Convert one, then pass `--traces` to the
replay script (the default is the SWE-bench set above).

```bash
uv run replay/prepare_tau2.py   # tau2-bench airline and retail, GPT-4.1 agent, data/tau2.jsonl
uv run replay/prepare_bfcl.py   # BFCL v4 multi-turn, Claude Sonnet 4.5, data/bfcl.jsonl
uv run replay/replay.py --traces tau2 --label tau2-warm
```

| | SWE-bench | tau2-bench | BFCL multi-turn |
| --- | --- | --- | --- |
| What the agent does | edits code with shell tools | helps a customer, calls tools | calls functions on simulated systems |
| Recorded pause before a request | tool time, seconds to minutes | the simulated user's reply time, about 1.7 s on average | none, always 0 |
| Prompt size | large, grows to tens of thousands of tokens | policy plus conversation, about 3,000 tokens | short, no function docs in the log |

tau2-bench has no real tool time, since its tools answer at once. The pause is the
time the simulated user took to write back, a stand-in for a person typing. BFCL's
log has no pauses and does not include the function documentation the model was
given, so its prompts are shorter than in the original runs. Use these sets for
the shape of the conversation, and the SWE-bench set for real tool time.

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

On a GPU machine, `run_sessions_gpu.sh` repeats this for 1, 4, 8, 16 and 32 sessions
with the same tasks each time, and saves vLLM's `/metrics` after every run:

```bash
TASKS=4 SESSIONS="1 2" TRIALS=1 bash replay/run_sessions_gpu.sh   # smoke test
bash replay/run_sessions_gpu.sh                                   # full sweep
```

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
