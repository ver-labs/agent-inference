# Warm versus cold cache

Made by `python3 replay/summarize.py`. Do not edit by hand.

Llama 3.1 8B Instruct, NVIDIA H100 80GB HBM3, vllm 0.34.0. 20 tasks, 536 requests per run, 3 trials, one request at a time.

**The first token arrived 15x sooner with a warm cache. Total model time fell 30%.**

Each value is the median of the trials.

| | Cold | Warm |
| --- | --- | --- |
| Time to first token, median | 0.616 s | 0.041 s |
| Time to first token, p95 | 1.057 s | 0.085 s |
| Total model time | 1028 s | 722 s |
| Time before first token, summed | 334 s | 27 s |
| Time after first token, summed | 694 s | 694 s |
| Input tokens served from cache | 0.0% | 96.1% |

After the first token, which is mostly writing the reply, took 68% of model time cold and 96% warm.

## Each trial

| Run | Median TTFT | p95 TTFT | Total model time | Cached | Bad requests |
| --- | --- | --- | --- | --- | --- |
| cold-1 | 0.617 s | 1.057 s | 1028 s | 0.0% | 0 |
| cold-2 | 0.616 s | 1.060 s | 1028 s | 0.0% | 0 |
| cold-3 | 0.616 s | 1.057 s | 1028 s | 0.0% | 0 |
| warm-1 | 0.041 s | 0.085 s | 722 s | 96.1% | 0 |
| warm-2 | 0.041 s | 0.088 s | 722 s | 96.1% | 0 |
| warm-3 | 0.041 s | 0.084 s | 721 s | 96.1% | 0 |

3216 requests in all, 0 with an error or a token count mismatch.

## Where the cache hits came from

- First turn of each task: 131,776 cached tokens (text shared with an earlier task in the same run)
- Later turns: 9,830,976 cached, out of 9,846,641 repeated from the turn before

## Tasks

- Recorded with: minimax 17, claude 3
- Projects: django 9, sympy 4, scikit-learn 2, pylint-dev 1, astropy 1, pytest-dev 1, matplotlib 1, psf 1

Raw timings: `results/gpu/20-tasks/`
