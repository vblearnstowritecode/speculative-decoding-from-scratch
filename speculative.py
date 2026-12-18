"""
Day 13: Speculative Decoding From Scratch (Exact Greedy + KV-Cache Rollback).

Readable, self-contained implementation that works with any HuggingFace CausalLM
pair sharing the same tokenizer (e.g., OLMo-2-1B + OLMo-2-13B).

Core invariant:
    speculative_decode(draft, target, prompt, max_new_tokens, K)
    produces 100% BIT-FOR-BIT IDENTICAL token IDs to:
    greedy_decode(target, prompt, max_new_tokens)
"""

import time
import torch


def crop_kv_cache(past_key_values, new_len: int):
    """
    KV-cache rollback ("Ctrl+Z"):
    Slices a HuggingFace DynamicCache or legacy tuple cache back to `new_len` tokens.
    Supports both Transformers v5 (`crop(-to_remove)`) and v4 (`crop(new_len)`).
    """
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
    # Legacy tuple-of-tuples fallback: ((k, v), ...) with shape (B, H, T, D)
    return tuple(
        (k[:, :, :new_len, :].contiguous(), v[:, :, :new_len, :].contiguous())
        for k, v in past_key_values
    )


@torch.inference_mode()
def greedy_decode(model, input_ids: torch.Tensor, max_new_tokens: int, eos_token_id: int = None):
    """
    Standard 1-token-at-a-time greedy decoding with KV cache (our baseline).
    Returns: (generated_ids_list, stats_dict)
    """
    device = input_ids.device
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # 1. Prefill prompt once
    out = model(input_ids=input_ids, use_cache=True)
    past = out.past_key_values
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    generated = [next_token.item()]
    target_passes = 1

    # 2. Decode 1 token per forward pass
    while len(generated) < max_new_tokens:
        if eos_token_id is not None and generated[-1] == eos_token_id:
            break
        out = model(input_ids=next_token, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_token.item())
        target_passes += 1

    if device.type == "cuda":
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
    """
    Exact Greedy Speculative Decoding with KV-cache rollback on BOTH models.

    Loop:
      1. Junior (draft) guesses up to K tokens ahead using its own KV cache.
      2. Senior (target) verifies all K guesses in 1 parallel forward pass.
      3. Keep every matching prefix token, plus Senior's 1st correction (or bonus K+1 token).
      4. Roll back ("crop") BOTH KV caches to the exact accepted length.
    """
    device = input_ids.device
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    prompt_len = input_ids.size(1)

    # 1. Prefill BOTH models on the prompt (gets the exact 1st token from Target)
    target_out = target_model(input_ids=input_ids, use_cache=True)
    target_kv = target_out.past_key_values
    first_token = target_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    draft_out = draft_model(input_ids=input_ids, use_cache=True)
    draft_kv = draft_out.past_key_values

    generated = [first_token.item()]
    # Both KV caches currently hold `prompt_len` tokens; `last_accepted` is NOT in either cache yet.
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

        # ---- Step A: Junior (draft) guesses `steps` tokens ahead ----
        draft_tokens = []
        d_in = last_accepted
        for _ in range(steps):
            d_out = draft_model(input_ids=d_in, past_key_values=draft_kv, use_cache=True)
            draft_kv = d_out.past_key_values
            d_next = d_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            draft_tokens.append(d_next.item())
            d_in = d_next
        draft_proposed += steps

        # ---- Step B: Senior (target) verifies [last_accepted, d_0, ..., d_{steps-1}] in 1 pass ----
        verify_seq = torch.cat(
            [last_accepted, torch.tensor([draft_tokens], dtype=torch.long, device=device)],
            dim=1,
        )  # shape: (1, 1 + steps)
        t_out = target_model(input_ids=verify_seq, past_key_values=target_kv, use_cache=True)
        target_kv = t_out.past_key_values
        target_passes += 1

        # Target's greedy prediction at each position:
        # pos 0 (after last_accepted) predicts d_0
        # pos i (after d_{i-1})       predicts d_i
        # pos steps (after d_{steps-1}) predicts the BONUS (K+1)th token!
        target_preds = t_out.logits[0].argmax(dim=-1).tolist()  # length = steps + 1

        # ---- Step C: Accept matching prefix + Target's correction (or bonus token) ----
        n_accepted = 0
        for i in range(steps):
            if draft_tokens[i] == target_preds[i]:
                n_accepted += 1
            else:
                break

        draft_accepted += n_accepted

        # Tokens we commit this round:
        #   - all `n_accepted` matching draft tokens
        #   - PLUS target's exact next token at index `n_accepted`
        #     (which is either Target's fix for the first mismatch, OR the free bonus K+1 token!)
        new_tokens = draft_tokens[:n_accepted] + [target_preds[n_accepted]]

        # Trim if we hit max_new_tokens or EOS mid-round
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

        # ---- Step D: KV-Cache Rollback ("Ctrl+Z") on BOTH models ----
        # Invariant: at the end of every round, BOTH caches hold the exact same prefix:
        #   [prompt ... prev_last_accepted, d_0, ..., d_{n_accepted - 1}]
        # leaving `committed[-1]` (Target's fix or bonus token) as the next `last_accepted` input.
        # Note: if ALL `steps` drafts matched, `draft_kv` never processed `d_{steps-1}` yet,
        # so we advance `draft_kv` by that 1 token to keep both caches 100% aligned!
        if n_accepted == steps:
            last_draft_tok = torch.tensor([[draft_tokens[-1]]], dtype=torch.long, device=device)
            draft_kv = draft_model(input_ids=last_draft_tok, past_key_values=draft_kv, use_cache=True).past_key_values

        new_cache_len = cached_len + 1 + n_accepted
        target_kv = crop_kv_cache(target_kv, new_cache_len)
        draft_kv = crop_kv_cache(draft_kv, new_cache_len)

        cached_len = new_cache_len
        last_accepted = torch.tensor([[committed[-1]]], dtype=torch.long, device=device)

    if device.type == "cuda":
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
