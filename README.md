# agent-inference

Making agents fast, cheap and reliable to run, from the serving engine down to the kernels.

Agents make many long model calls per task and wait on tools in between. This repo measures what that costs and then works on reducing it.

## Now: v0

**Question:** how much does a warm KV cache save on coding agent traces?

- One trace source: SWE-bench Verified agent sessions from [sammshen/lmcache-agentic-traces](https://huggingface.co/datasets/sammshen/lmcache-agentic-traces) (CC BY 4.0)
- One model: an 8B model with grouped-query attention
- One comparison: warm cache versus cold cache
- [Limitations](LIMITATIONS.md), stated up front

**Answer so far:** with a warm cache the first token arrived 15x sooner, but total model time fell only 30%. Llama 3.1 8B on one H100, 20 tasks, one request at a time.

- [Warm versus cold cache](results/gpu.md): the timings
- [Where the input tokens go](results/tokens.md): 96% of input tokens repeat the previous turn

## Later

- **Measure:** replay more trace sources and models, with tool-time gaps and concurrent load
- **Control:** agent lifecycle hints, and deciding whether to keep, offload or recompute the cache
- **Resume:** warm restarts after crashes and pauses, and routing sessions to their cache

## Layout

| Path | Contents |
| --- | --- |
| `replay/` | Trace conversion and replay scripts |
| `results/` | Raw timings and charts |

## License

[Apache 2.0](LICENSE)
