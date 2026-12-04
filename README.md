# Serving a 7B LLM under load: vLLM benchmarks on a single A5000

I load-tested [vLLM](https://github.com/vllm-project/vllm) serving Qwen2.5-7B-Instruct on one RTX A5000, sweeping from 1 to 128 concurrent users across three traffic shapes, in 16-bit and 4-bit (AWQ). The goal was to see where batching stops being free, what long prompts do to everyone else, and when quantization helps or hurts.

## TL;DR

- **Batching is nearly free for chat-style traffic.** Going from 1 to 128 concurrent users raised throughput ~90× (44 → ~3,950 tokens/s), while each user's generation speed only dropped from 44 to ~33 tokens/s.
- **Long prompts hit a compute wall.** With ~2,400-token prompts, throughput plateaued at ~6,200 tokens/s (~2.5 requests/s) by 32 users. Past that, median time-to-first-token went from 1.3 s to 35 s, and Little's Law predicted end-to-end latency almost exactly (51.1 s predicted vs 51.0 s measured at 128 users).
- **Long prompts slow down everyone's generation.** Per-user decode for long-prompt requests fell from 42 to 3 tokens/s, because decode steps share GPU passes with other requests' prefill.
- **4-bit AWQ is 2.8× faster when memory-bound, and slower when compute-bound.** The speedup shrinks to 1.1× at 128 users for short prompts, and drops *below* 1× (0.93×) for long prompts.

## Setup

| | |
|---|---|
| GPU | 1× NVIDIA RTX A5000, 24 GB (RunPod) |
| Engine | vLLM 0.33.0, prefix caching **disabled**, chunked prefill on (default) |
| Models | `Qwen/Qwen2.5-7B-Instruct` (BF16) and `Qwen/Qwen2.5-7B-Instruct-AWQ` (4-bit weights) |
| KV cache capacity | 527,904 tokens (BF16), 685,584 tokens (AWQ) |
| Client | async Python load generator on the same machine (`localhost`), so network latency is excluded |

**Workloads.** Every request is unique, and outputs are forced to a fixed length (`max_tokens` + `ignore_eos`) so every request does the same amount of work.

| Workload | Prompt | Output | Shape |
|---|---|---|---|
| `control` | 23 tokens | 200 tokens | chat-style baseline |
| `short_in` | ~40 tokens | 500 tokens | decode-heavy |
| `long_in` | ~2,420 tokens (synthetic server log + question) | 50 tokens | prefill-heavy (RAG/agent-like) |

## Method

`load.py` keeps exactly C requests in flight using an `asyncio.Semaphore`, for C = 1, 2, 4, …, 128. Each level sends `max(32, 4×C)` streaming requests, so the server spends most of the run at full load. A warm-up request runs before the sweep.

| Metric | Definition |
|---|---|
| TTFT | request sent → first token received (includes queueing + prefill) |
| End-to-end | request sent → last token received |
| Per-user decode | (output tokens − 1) ÷ (last token time − first token time) |
| Output throughput | total output tokens ÷ wall-clock time of that concurrency level |
| Total throughput | (prompt + output tokens) ÷ the same wall-clock time |

Latency is reported as p50 and p99, not averages. Token counts come from the server's `usage` field.

## Findings

### 1. Batching is nearly free for short prompts

![Throughput vs concurrency](charts/throughput.png)

| Workload | Throughput at 1 user | Throughput at 128 users | Gain | Per-user decode (1 → 128) |
|---|---|---|---|---|
| `control` | 44 tok/s | 3,991 tok/s | ~90× | 44 → ~33 tok/s |
| `short_in` | 44 tok/s | 3,936 tok/s | ~90× | 44 → ~32 tok/s |
| `long_in` (total tokens) | 1,689 tok/s | 6,184 tok/s | ~3.7×, flat from 32 | 42 → 3 tok/s |

Decode is memory-bound: each pass loads all the model weights to produce one token per user. Adding users means more rows ride along on the same weight load, so throughput scales almost linearly while each user barely slows down. The bend past 32 users is the GPU starting to become compute-bound.

Same GPU and model, but cost per token differs ~90× depending on how full the batches are.

### 2. Long prompts hit a compute wall, and Little's Law predicts the latency

![TTFT vs concurrency](charts/ttft.png)

Each `long_in` request is ~97% prefill, and a ~2,400-token prefill is compute-bound on its own. Total throughput stops rising at ~6,200 tokens/s from 32 users on, which works out to ~2.5 requests completed per second.

Below saturation, a new request joins the batch immediately, so median TTFT stays flat (~1.0–1.3 s from 4 to 32 users). Past saturation, new requests must wait for room, and time in the system follows Little's Law, **time ≈ requests in flight ÷ completion rate**:

| Users | Completion rate | Predicted end-to-end (C ÷ rate) | Measured p50 end-to-end | Measured p50 TTFT |
|---|---|---|---|---|
| 32 | 2.55 req/s | 12.6 s | 12.5 s | 1.3 s |
| 64 | 2.51 req/s | 25.5 s | 25.4 s | 9.2 s |
| 128 | 2.50 req/s | 51.1 s | 51.0 s | 34.8 s |

Short-prompt workloads never saturate this way: their p99 TTFT stays under 0.9 s even at 128 users.

### 3. Long prompts slow down everyone's generation

![Per-user decode vs concurrency](charts/decode.png)

For `long_in`, per-user decode roughly halves every time concurrency doubles from 4 to 32 (31 → 18 → 8.7 → 4.2 tok/s), then settles around 3 tok/s. vLLM mixes chunks of other requests' prefills into the same passes as decode steps, so each decode step waits on heavy prefill work. At 128 users, generating just 50 output tokens takes ~16 s.

This is the motivation for **disaggregated serving**: running prefill and decode on separate GPUs, at the cost of transferring each request's KV cache between them (~140 MB for a ~2,400-token request on this model).

### 4. Quantization helps memory-bound work and can hurt compute-bound work

![AWQ speedup vs concurrency](charts/awq_speedup.png)

AWQ ÷ BF16 throughput (the ratio is identical for output or total tokens, since both models process the same tokens):

| Workload | 1 user | 32 users | 128 users |
|---|---|---|---|
| `control` | 2.81× | 2.18× | 1.10× |
| `short_in` | 2.81× | 2.18× | 1.11× |
| `long_in` | 1.94× | **0.96×** | **0.93×** |

- At low load, decode is memory-bound, and AWQ's ~3× smaller weights translate almost directly into a 2.8× speedup.
- `long_in` starts lower because only its decode benefits. At 1 user, prefill took the same time on both models (0.345 s vs 0.356 s TTFT), while decode was 2.8× faster (1.12 s vs 0.40 s).
- Once compute is the bottleneck, AWQ is *slower*: the weights are stored in 4-bit but the math still runs in 16-bit, so weights are expanded on the fly every pass. That's free when memory is the limit and extra work when compute is.
- Bonus: smaller weights leave more room for KV cache (685,584 vs 527,904 tokens, +30%).

### 5. Quality check (rough)

GSM8K, first 50 test questions, temperature 0, 512 max tokens: **BF16 42%, AWQ 32%.**

Treat this as directional only. With 50 questions the noise is about ±7 points, so the gap isn't statistically meaningful, and the absolute scores are low for this model, which suggests the prompt format or answer parsing undercounts correct answers.

## Caveats

- One GPU, one model, one run per concurrency level (no repeats or error bars).
- Synthetic prompts, and `ignore_eos` forces fixed output lengths, which real traffic doesn't have.
- The BF16 `control` run at 128 users is missing its total-throughput value (output throughput was recorded).
- Earlier runs on an M1 Mac (llama.cpp) and an RTX 3090 used different engines, hardware, and precision, so they aren't compared here.

## Reproduce

```bash
pip install vllm datasets

# 16-bit
vllm serve Qwen/Qwen2.5-7B-Instruct --no-enable-prefix-caching
python load.py control Qwen/Qwen2.5-7B-Instruct     # also: short_in, long_in
python quality_check.py Qwen/Qwen2.5-7B-Instruct

# 4-bit AWQ (restart the server)
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --no-enable-prefix-caching
python load.py control Qwen/Qwen2.5-7B-Instruct-AWQ
python quality_check.py Qwen/Qwen2.5-7B-Instruct-AWQ
```

## Files

- `load.py`: async load generator (concurrency sweep, three workloads)
- `quality_check.py`: GSM8K accuracy check
- `plot.py`: charts and the quality summary
- `results/a5000/`: per-request CSVs and `a5000_sweep_summary.csv` (per-level percentiles and throughput)
- `results/earlier/`: earlier RTX 3090 run (different setup, not used above)
- `charts/`: figures above
