# Agent Replication Guide: `speculative-decoding-from-scratch`

Exact instructions to verify greedy speculative decoding + KV-cache rollback locally and reproduce the 3-domain + `K`-sweep `OLMo-2` (`7B` + `1B`) benchmark on GPU.

## Prerequisites & Hardware
- **Local unit tests:** Python 3.10+, PyTorch (CPU is sufficient).
- **GPU benchmark:** NVIDIA GPU with ≥16 GB VRAM (originally verified on Colab **NVIDIA Tesla T4**, running `allenai/OLMo-2-1124-7B-Instruct` in 4-bit + `allenai/OLMo-2-0425-1B-Instruct` in `fp16`).

## Environment Setup
```bash
pip install torch transformers datasets bitsandbytes accelerate
```

## 1. Local Verification (CPU)
```bash
python test_speculative.py
```
Runs `13/13` exact token-identity and KV-cache rollback tests (`100%` agree, `0%` agree, partial rollback, mid-draft EOS, and `K = 1, 3, 5, 8`).

## 2. Live 3-Domain & `K`-Sweep GPU Benchmark (CUDA)
```bash
python run_benchmark.py
```
Runs:
1. 3-domain showdown (`K = 5`, `128` tokens/prompt) across OpenAI `HumanEval`, `CNN/DailyMail`, and `WritingPrompts`.
2. Draft-length sweep across `K = 1, 3, 5, 8, 12`.
3. Writes structured results to `results.json`.

## Key File Map
- `speculative.py` — Clean greedy `speculative_decode` and `greedy_decode` with exact `DynamicCache.crop` rollback.
- `test_speculative.py` — `13/13` local CPU unit tests.
- `run_benchmark.py` — Self-contained GPU benchmark script for `OLMo-2` (`7B` + `1B`).
- `results.json` & `results.html` — Raw benchmark metrics and interactive white-background dashboard.
- `olmo2_architecture.png` — OLMo-2 speculative pair architecture diagram.
