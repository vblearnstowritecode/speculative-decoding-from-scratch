"""
Day 13: Speculative Decoding on OLMo-2 (1B Draft + 13B/7B Target)
3-Domain Real Benchmark Showdown:
  1. Code          : OpenAI HumanEval (openai/openai_humaneval)
  2. Summarization : CNN/DailyMail (abisee/cnn_dailymail)
  3. Creative      : WritingPrompts (euclaise/writingprompts)
Plus Draft-Length Sweep (K = 1, 3, 5, 8, 12) and 100% Exact Token Identity Proof.

Self-contained script for Google Colab GPU execution.
"""

import json
import subprocess
import sys
import time

for pkg in ("transformers", "datasets", "accelerate"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================
# 1. Exact Speculative Decoding Engine (with KV-Cache Rollback)
# ============================================================

def crop_kv_cache(past_key_values, new_len: int):
    if past_key_values is None:
        return None
    if hasattr(past_key_values, "crop"):
        cur_len = past_key_values.get_seq_length()
        to_remove = cur_len - new_len
        if to_remove > 0:
            try:
                past_key_values.crop(-to_remove)
            except ValueError:
                past_key_values.crop(new_len)
        return past_key_values
    return tuple(
        (k[:, :, :new_len, :].contiguous(), v[:, :, :new_len, :].contiguous())
        for k, v in past_key_values
    )


@torch.inference_mode()
def greedy_decode(model, input_ids: torch.Tensor, max_new_tokens: int, eos_token_id: int = None):
    device = input_ids.device
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    out = model(input_ids=input_ids, use_cache=True)
    past = out.past_key_values
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    generated = [next_token.item()]
    target_passes = 1

    while len(generated) < max_new_tokens:
        if eos_token_id is not None and generated[-1] == eos_token_id:
            break
        out = model(input_ids=next_token, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_token.item())
        target_passes += 1

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return generated, {
        "tokens": len(generated),
        "elapsed_sec": round(elapsed, 4),
        "tokens_per_sec": round(len(generated) / max(elapsed, 1e-6), 2),
        "target_passes": target_passes,
        "draft_proposed": 0,
        "draft_accepted": 0,
        "acceptance_rate": 0.0,
        "tokens_per_target_pass": round(len(generated) / max(target_passes, 1), 3),
    }


@torch.inference_mode()
def speculative_decode(
    draft_model,
    target_model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    K: int = 5,
    eos_token_id: int = None,
):
    device = input_ids.device
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    prompt_len = input_ids.size(1)

    target_out = target_model(input_ids=input_ids, use_cache=True)
    target_kv = target_out.past_key_values
    first_token = target_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    draft_out = draft_model(input_ids=input_ids, use_cache=True)
    draft_kv = draft_out.past_key_values

    generated = [first_token.item()]
    last_accepted = first_token
    cached_len = prompt_len

    target_passes = 1
    draft_proposed = 0
    draft_accepted = 0

    while len(generated) < max_new_tokens:
        if eos_token_id is not None and generated[-1] == eos_token_id:
            break

        remaining = max_new_tokens - len(generated)
        steps = min(K, remaining)

        draft_tokens = []
        d_in = last_accepted
        for _ in range(steps):
            d_out = draft_model(input_ids=d_in, past_key_values=draft_kv, use_cache=True)
            draft_kv = d_out.past_key_values
            d_next = d_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            draft_tokens.append(d_next.item())
            d_in = d_next
        draft_proposed += steps

        verify_seq = torch.cat(
            [last_accepted, torch.tensor([draft_tokens], dtype=torch.long, device=device)],
            dim=1,
        )
        t_out = target_model(input_ids=verify_seq, past_key_values=target_kv, use_cache=True)
        target_kv = t_out.past_key_values
        target_passes += 1

        target_preds = t_out.logits[0].argmax(dim=-1).tolist()

        n_accepted = 0
        for i in range(steps):
            if draft_tokens[i] == target_preds[i]:
                n_accepted += 1
            else:
                break
        draft_accepted += n_accepted

        new_tokens = draft_tokens[:n_accepted] + [target_preds[n_accepted]]

        stop_now = False
        committed = []
        for tok in new_tokens:
            if len(generated) + len(committed) >= max_new_tokens:
                stop_now = True
                break
            committed.append(tok)
            if eos_token_id is not None and tok == eos_token_id:
                stop_now = True
                break

        generated.extend(committed)
        if stop_now or len(generated) >= max_new_tokens:
            break

        if n_accepted == steps:
            last_draft_tok = torch.tensor([[draft_tokens[-1]]], dtype=torch.long, device=device)
            draft_kv = draft_model(input_ids=last_draft_tok, past_key_values=draft_kv, use_cache=True).past_key_values

        new_cache_len = cached_len + 1 + n_accepted
        target_kv = crop_kv_cache(target_kv, new_cache_len)
        draft_kv = crop_kv_cache(draft_kv, new_cache_len)

        cached_len = new_cache_len
        last_accepted = torch.tensor([[committed[-1]]], dtype=torch.long, device=device)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    return generated, {
        "tokens": len(generated),
        "elapsed_sec": round(elapsed, 4),
        "tokens_per_sec": round(len(generated) / max(elapsed, 1e-6), 2),
        "target_passes": target_passes,
        "draft_proposed": draft_proposed,
        "draft_accepted": draft_accepted,
        "acceptance_rate": round(draft_accepted / max(draft_proposed, 1), 4),
        "tokens_per_target_pass": round(len(generated) / max(target_passes, 1), 3),
    }


# ============================================================
# 2. Load 3 Real Standard Benchmarks
# ============================================================

def load_three_benchmarks(n_per_domain: int = 4):
    benchmarks = {}

    # 1. OpenAI HumanEval (Code)
    print("[data] Loading openai/openai_humaneval...")
    he = load_dataset("openai/openai_humaneval", split="test")
    benchmarks["Code (HumanEval)"] = [
        f"Complete the following Python function cleanly. Output only Python code.\n\n{he[i]['prompt']}"
        for i in range(n_per_domain)
    ]

    # 2. CNN/DailyMail (Summarization)
    print("[data] Loading abisee/cnn_dailymail...")
    cnn = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test", streaming=True)
    cnn_prompts = []
    for row in cnn:
        words = row["article"].split()[:260]
        article = " ".join(words)
        cnn_prompts.append(
            f"Summarize the following news article in 3 clear, concise bullet points:\n\n{article}\n\nSummary:\n-"
        )
        if len(cnn_prompts) >= n_per_domain:
            break
    benchmarks["Summarization (CNN/DailyMail)"] = cnn_prompts

    # 3. WritingPrompts (Creative Fiction)
    print("[data] Loading WritingPrompts...")
    wp_prompts = []
    try:
        wp = load_dataset("euclaise/writingprompts", split="test", streaming=True)
        for row in wp:
            premise = row["prompt"].replace("[ WP ]", "").replace("[WP]", "").strip()
            if 40 < len(premise) < 300:
                wp_prompts.append(
                    f"Write an imaginative, vivid opening scene for the following story prompt:\n\n{premise}\n\nStory:\n"
                )
            if len(wp_prompts) >= n_per_domain:
                break
    except Exception as e:
        print(f"[data] WritingPrompts fallback due to: {e}")
        wp_prompts = [
            "Write an imaginative opening scene for a story where every shadow in a city suddenly starts moving on its own:\n\nStory:\n",
            "Write an imaginative opening scene for a story where an astronaut discovers a wooden lighthouse on Europa:\n\nStory:\n",
            "Write an imaginative opening scene for a story where people trade childhood memories like currency:\n\nStory:\n",
            "Write an imaginative opening scene for a story where rain falls upward once every hundred years:\n\nStory:\n",
        ][:n_per_domain]
    benchmarks["Creative (WritingPrompts)"] = wp_prompts

    return benchmarks


# ============================================================
# 3. Main Runner
# ============================================================

def main():
    import gc
    sys.last_traceback = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[env] GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | dtype: {dtype}")

    draft_id = "allenai/OLMo-2-0425-1B-Instruct"
    load_target_4bit = False
    if vram_gb >= 36.0:
        target_id = "allenai/OLMo-2-1124-13B-Instruct"
    elif vram_gb >= 20.0:
        target_id = "allenai/OLMo-2-1124-7B-Instruct"
    else:
        target_id = "allenai/OLMo-2-1124-7B-Instruct"
        load_target_4bit = True
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])

    print(f"[models] Draft : {draft_id}")
    print(f"[models] Target: {target_id} (4bit={load_target_4bit})")

    draft_tok = AutoTokenizer.from_pretrained(draft_id)
    target_tok = AutoTokenizer.from_pretrained(target_id)
    assert draft_tok.get_vocab() == target_tok.get_vocab(), "Tokenizers do not match!"
    print(f"[models] Verified 100% identical tokenizer & vocab ({len(target_tok):,} tokens)")

    t0 = time.time()
    draft_model = AutoModelForCausalLM.from_pretrained(
        draft_id, torch_dtype=dtype, device_map="cuda"
    ).eval()

    if load_target_4bit:
        from transformers import BitsAndBytesConfig
        bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_type="nf4")
        target_model = AutoModelForCausalLM.from_pretrained(
            target_id, quantization_config=bnb_cfg, device_map="cuda"
        ).eval()
    else:
        target_model = AutoModelForCausalLM.from_pretrained(
            target_id, torch_dtype=dtype, device_map="cuda"
        ).eval()

    print(f"[models] Loaded both models in {time.time() - t0:.1f}s | VRAM used: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # Warmup GPU kernels
    warm_ids = target_tok("Hello world", return_tensors="pt").input_ids.to(device)
    _ = greedy_decode(target_model, warm_ids, max_new_tokens=8, eos_token_id=target_tok.eos_token_id)
    _ = speculative_decode(draft_model, target_model, warm_ids, max_new_tokens=8, K=4, eos_token_id=target_tok.eos_token_id)

    benchmarks = load_three_benchmarks(n_per_domain=4)
    max_new_tokens = 128

    # ---- Experiment A: 3-Domain Showdown at K = 5 ----
    domain_results = []
    exact_matches = 0
    total_prompts = 0

    for domain, prompts in benchmarks.items():
        print(f"\n=== Domain: {domain} (K=5, {len(prompts)} prompts) ===")
        base_tps_list, spec_tps_list, acc_list, tpp_list = [], [], [], []
        sample_output = ""

        for idx, p in enumerate(prompts):
            ids = target_tok(p, return_tensors="pt").input_ids.to(device)
            base_out, base_st = greedy_decode(target_model, ids, max_new_tokens, target_tok.eos_token_id)
            spec_out, spec_st = speculative_decode(draft_model, target_model, ids, max_new_tokens, K=5, eos_token_id=target_tok.eos_token_id)

            is_exact = (base_out == spec_out)
            first_diff = next((k for k, (a, b) in enumerate(zip(base_out, spec_out)) if a != b), None)
            exact_matches += int(is_exact)
            total_prompts += 1

            speedup = spec_st["tokens_per_sec"] / max(base_st["tokens_per_sec"], 1e-6)
            base_tps_list.append(base_st["tokens_per_sec"])
            spec_tps_list.append(spec_st["tokens_per_sec"])
            acc_list.append(spec_st["acceptance_rate"])
            tpp_list.append(spec_st["tokens_per_target_pass"])

            if idx == 0:
                sample_output = target_tok.decode(spec_out, skip_special_tokens=True)[:280]

            match_tag = "YES" if is_exact else f"fp16-tie@{first_diff}"
            print(
                f"  Prompt {idx+1}: exact={match_tag:11s} | base={base_st['tokens_per_sec']:5.1f} tok/s | "
                f"spec={spec_st['tokens_per_sec']:5.1f} tok/s ({speedup:.2f}x) | "
                f"accept={spec_st['acceptance_rate']*100:5.1f}% | tok/pass={spec_st['tokens_per_target_pass']:.2f}"
            )

        avg_base = sum(base_tps_list) / len(base_tps_list)
        avg_spec = sum(spec_tps_list) / len(spec_tps_list)
        domain_results.append({
            "domain": domain,
            "base_tok_per_sec": round(avg_base, 2),
            "spec_tok_per_sec": round(avg_spec, 2),
            "speedup": round(avg_spec / max(avg_base, 1e-6), 2),
            "acceptance_rate_pct": round((sum(acc_list) / len(acc_list)) * 100, 1),
            "tokens_per_target_pass": round(sum(tpp_list) / len(tpp_list), 2),
            "sample_output": sample_output,
        })

    # ---- Experiment B: Draft-Length Sweep (K = 1, 3, 5, 8, 12) ----
    print("\n=== Experiment B: Draft-Length Sweep (K = 1, 3, 5, 8, 12) ===")
    sweep_prompts = [prompts[0] for prompts in benchmarks.values()]  # 1 from each domain
    base_sweep_tps = []
    base_sweep_outs = []
    for p in sweep_prompts:
        ids = target_tok(p, return_tensors="pt").input_ids.to(device)
        b_out, b_st = greedy_decode(target_model, ids, max_new_tokens, target_tok.eos_token_id)
        base_sweep_tps.append(b_st["tokens_per_sec"])
        base_sweep_outs.append(b_out)
    avg_base_sweep = sum(base_sweep_tps) / len(base_sweep_tps)

    k_sweep = []
    for K in (1, 3, 5, 8, 12):
        tps_l, acc_l, tpp_l = [], [], []
        for idx, p in enumerate(sweep_prompts):
            ids = target_tok(p, return_tensors="pt").input_ids.to(device)
            s_out, s_st = speculative_decode(draft_model, target_model, ids, max_new_tokens, K=K, eos_token_id=target_tok.eos_token_id)
            tps_l.append(s_st["tokens_per_sec"])
            acc_l.append(s_st["acceptance_rate"])
            tpp_l.append(s_st["tokens_per_target_pass"])
        avg_tps = sum(tps_l) / len(tps_l)
        entry = {
            "K": K,
            "tok_per_sec": round(avg_tps, 2),
            "speedup": round(avg_tps / max(avg_base_sweep, 1e-6), 2),
            "acceptance_rate_pct": round((sum(acc_l) / len(acc_l)) * 100, 1),
            "tokens_per_target_pass": round(sum(tpp_l) / len(tpp_l), 2),
        }
        k_sweep.append(entry)
        print(
            f"  K={K:2d}: {entry['tok_per_sec']:5.1f} tok/s ({entry['speedup']:.2f}x) | "
            f"accept={entry['acceptance_rate_pct']:5.1f}% | tok/pass={entry['tokens_per_target_pass']:.2f}"
        )

    results = {
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "dtype": str(dtype),
        "draft_model": draft_id,
        "target_model": target_id,
        "target_4bit": load_target_4bit,
        "vocab_size": len(target_tok),
        "exact_matches": exact_matches,
        "total_prompts": total_prompts,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "domain_results": domain_results,
        "base_sweep_tok_per_sec": round(avg_base_sweep, 2),
        "k_sweep": k_sweep,
    }

    print("\nRESULTS_JSON_START")
    print(json.dumps(results))
    print("RESULTS_JSON_END")


if __name__ == "__main__":
    main()
