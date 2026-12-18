# Day 13: Speculative Decoding From Scratch on OLMo-2 (7B + 1B)

Built **exact greedy Speculative Decoding with KV-cache rollback** from scratch—no library magic—and benchmarked AllenAI's **`OLMo-2-7B-Instruct` (4-bit)** paired with **`OLMo-2-1B-Instruct` (`fp16`)** across **3 real standard benchmarks** (**OpenAI `HumanEval`**, **`CNN/DailyMail`**, and **`WritingPrompts`**) plus a **draft-length sweep (`K = 1, 3, 5, 8, 12`)**.

## How It Works

Decoding 1 token at a time (`GEMV`) wastes most of the GPU waiting for weights to stream from VRAM to SRAM. Speculative Decoding fills those empty bus seats:
1. **Junior Draft (`OLMo-2-1B`):** Quickly guesses `K` token IDs ahead.
2. **Senior Target (`OLMo-2-7B`):** Verifies all `K` guesses in **1 parallel pass** (`GEMM`), keeping every matching prefix plus Senior's correction (or a free `K+1` bonus token).
3. **KV-Cache Rollback (`Ctrl+Z`):** Crops both caches back to the exact accepted length so zero poisoned tokens linger.

![OLMo-2 Architecture and Speculative Pair](olmo2_architecture.png)

## 1. Three-Domain Showdown (`K = 5`, Tesla T4, 128 tokens/prompt)

Both models share the exact same `cl100k` tokenizer (`100,278` tokens verified).

| Benchmark Domain | 7B Alone | Speculative (`K=5`) | Speedup | Acceptance Rate | Tokens / Pass |
|---|---:|---:|---:|---:|---:|
| **Code (`HumanEval`)** | 12.1 tok/s | **17.4 tok/s** | **1.43×** *(peak 1.60×)* | **66.9%** | **4.20** |
| **Summarization (`CNN/DailyMail`)** | 11.7 tok/s | **12.7 tok/s** | **1.08×** *(peak 1.34×)* | 46.0% | 3.18 |
| **Creative (`WritingPrompts`)** | 12.5 tok/s | 11.4 tok/s | **0.91×** *(slower!)* | 32.9% | 2.60 |

## 2. Draft-Length Sweet Spot (`K = 1, 3, 5, 8, 12`)

| Draft Length `K` | Speed (`tok/s`) | Speedup vs. 7B Alone (`12.25 tok/s`) | Acceptance Rate | Tokens / Target Pass |
|---:|---:|---:|---:|---:|
| `K = 1` | 12.4 tok/s | 1.01× | 81.8% | 1.79 |
| `K = 3` | 15.4 tok/s | 1.25× | 72.1% | 3.07 |
| **`K = 5` (Peak)** | **15.7 tok/s** | **1.28×** | **60.1%** | **3.87** |
| `K = 8` | 15.0 tok/s | 1.22× | 50.6% | 4.78 |
| `K = 12` | 14.1 tok/s | 1.15× | 42.1% | 5.58 |

## Three Key Takeaways

1. **Acceptance rate rules everything:** Exact same models and GPU—predictable Python syntax (`66.9%` accept) sped up **1.43×** (peak **1.60×**), while unpredictable Creative Writing (`32.9%` accept) ran **0.91×** (slower than 7B alone because Junior's drafting time outweighed the saved bus trips).
2. **Why `K = 5` wins:** Smaller `K` leaves empty seats on Senior's bus; larger `K` wastes Junior's time writing drafts that get thrown away (`58%` wasted at `K = 12`).
3. **Real-world `GEMV` vs. `GEMM` precision nuance:** Local CPU tests passed `13/13` exact bit-for-bit matches. On T4 (`fp16` / 4-bit), `7/12` prompts matched 100% bit-for-bit across all 128 tokens, while `5/12` flipped a single near-tie logit late (tokens `90–127`) due to floating-point addition order differences between 1-row `GEMV` and 6-row `GEMM` kernels.

## Files

- `speculative.py` — Clean, readable greedy speculative decoding + exact KV-cache rollback (`DynamicCache.crop`).
- `test_speculative.py` — 13 local CPU unit tests (100% agree, 0% agree, partial rollback, mid-draft EOS, `K = 1, 3, 5, 8`).
- `run_benchmark.py` — Self-contained Colab GPU benchmark across `HumanEval`, `CNN/DailyMail`, and `WritingPrompts`.
- `results.html` & `results.json` — Interactive white-background dashboard with domain bars and the `K`-sweep curve.

## Try It

```bash
# 1. Run 13 local CPU unit tests (exact token identity + KV rollback)
python test_speculative.py

# 2. Run the full 3-domain OLMo-2 benchmark on GPU
python run_benchmark.py
```
