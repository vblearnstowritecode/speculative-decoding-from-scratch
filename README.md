# Day 13: Speculative Decoding From Scratch on OLMo-2 (7B + 1B)

## For Humans

From-scratch greedy **Speculative Decoding with exact KV-cache rollback** benchmarked on `OLMo-2-7B-Instruct` (4-bit) + `OLMo-2-1B-Instruct` (`fp16`) across `HumanEval`, `CNN/DailyMail`, and `WritingPrompts`—reaching **`1.43×` speedup** on code while proving when drafting actually slows you down (`0.91×`).

### Core Intuition
- **Fill empty GPU bus seats:** Generating 1 token at a time (`GEMV`) leaves the GPU waiting on VRAM bandwidth.
- **Draft → Verify → Rollback:** Junior (`1B`) drafts `K` tokens fast; Senior (`7B`) verifies all `K` in **1 parallel pass** (`GEMM`), accepts every matching prefix + 1 correction/bonus token, and crops both KV caches back (`Ctrl+Z`) so zero rejected tokens linger.
- **Acceptance rate rules everything:** Predictable Python syntax (`66.9%` accept) wins big; creative fiction (`32.9%` accept) wastes Junior's time and runs slower than `7B` alone.

![OLMo-2 Architecture and Speculative Pair](olmo2_architecture.png)

> Interactive dashboard: open [`results.html`](results.html) in any browser.

### Headline Tesla T4 Results (`K = 5`, `128` tokens/prompt)

| Benchmark Domain | `7B` Alone | Speculative (`K=5`) | Speedup | Acceptance | Tokens / Pass |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Code (`HumanEval`)** | `12.1 tok/s` | **`17.4 tok/s`** | **`1.43×`** *(peak `1.60×`)* | **`66.9%`** | **`4.20`** |
| **Summarization (`CNN/DailyMail`)** | `11.7 tok/s` | **`12.7 tok/s`** | **`1.08×`** *(peak `1.34×`)* | `46.0%` | `3.18` |
| **Creative (`WritingPrompts`)** | `12.5 tok/s` | `11.4 tok/s` | **`0.91×`** *(slower!)* | `32.9%` | `2.60` |

- **Draft-length sweep (`K = 1, 3, 5, 8, 12`):** **`K = 5`** peaked at **`15.7 tok/s` (`1.28×`)**; `K = 12` wasted `58%` of drafts and fell back to `14.1 tok/s` (`1.15×`).
- **Exactness:** `13/13` bit-for-bit CPU unit tests passed; on T4 (`fp16`/4-bit), `7/12` prompts matched 100% bit-for-bit while `5/12` hit a late near-tie `GEMV` vs. `GEMM` float-order flip.

---

## For Agents

👉 Read **[AGENT_REPLICATE.md](./AGENT_REPLICATE.md)** for exact hardware prerequisites, install commands, local tests, GPU benchmark commands, and file layout.
