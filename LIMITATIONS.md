# Limitations

Read these with any number from v0.

## What was run

- One model: Llama 3.1 8B Instruct
- One machine: one H100 80 GB, vLLM 0.34.0, default settings, client on the same machine
- One request at a time. With no other load, nothing competed for cache space
- Three trials, all on one day

## Which tasks

- 20 of the 271 tasks that fit in 32K tokens, out of 665. Longer sessions are left out of the main run
- 17 were recorded with MiniMax, 3 with Claude, none with DeepSeek
- 9 of the 20 are Django tasks
- The dataset stops sessions at 50 turns

## The longer-prompt run

- 6 tasks and one trial on an H100 rented through Modal, with prompts up to about 75K tokens
- Only 17 requests are above 64K
- "Cache off" means a new cache key per request, not caching switched off
- The FlashInfer sampler was turned off

## How the replay differs from a live agent

- The traces came from other models, not Llama
- Each reply is forced to the recorded length, so answer quality is not measured. The split between reading and writing time depends on these lengths
- Tool run time is skipped, so a whole agent would save less than 30%
- Tool calls are written as plain text, because Llama's chat template rejects more than one call in a turn
- "Cold" means prefix caching is switched off. It is not a test of a cache that was evicted
- Prompts are tokenized with the tokenizer from `mlx-community/Meta-Llama-3.1-8B-Instruct-8bit`. The server's prompt token counts matched on every request

## Not measured

- Many agents at once
- Other models or attention designs
- Other kinds of agents or trace sources
- Cost
