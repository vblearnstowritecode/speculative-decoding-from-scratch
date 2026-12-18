"""
Exhaustive local CPU unit tests for speculative.py.

Uses deterministic dummy causal models with real KV-cache state (so any
KV-cache rollback bug immediately corrupts future predictions!) to test:
1. 100% agreement (every draft accepted + bonus K+1 token!)
2. 0% agreement (every draft rejected, rollback every step!)
3. Partial agreement (random mismatches at every position)
4. EOS stopping mid-draft
5. Sweep across K = 1, 3, 5, 8
"""

from types import SimpleNamespace
import torch
from speculative import greedy_decode, speculative_decode


class StatefulDummyLM:
    """
    A tiny causal LM whose next-token prediction depends on the FULL cached
    history (sum of all cached token IDs + position).
    If KV-cache rollback is off by even 1 slot, predictions immediately diverge!
    """

    def __init__(self, vocab_size: int = 32, offset: int = 0, disagree_every: int = None):
        self.vocab_size = vocab_size
        self.offset = offset
        self.disagree_every = disagree_every

    def __call__(self, input_ids: torch.Tensor, past_key_values=None, use_cache: bool = True):
        # Store token IDs inside a real 4D KV-cache tuple: (1, 1, T, 1)
        new_k = input_ids.unsqueeze(1).unsqueeze(-1).float()
        if past_key_values is None:
            full_k = new_k
        else:
            prev_k = past_key_values[0][0]
            full_k = torch.cat([prev_k, new_k], dim=2)

        B, T = input_ids.shape
        total_len = full_k.size(2)
        start_pos = total_len - T

        logits = torch.full((B, T, self.vocab_size), -10.0)
        hist = full_k[0, 0, :, 0].long().tolist()

        for i in range(T):
            pos = start_pos + i
            # Prediction depends on exact prefix history [0..pos]
            prefix_sum = sum(hist[: pos + 1])
            pred = (prefix_sum * 7 + pos * 3 + self.offset) % self.vocab_size
            if self.disagree_every is not None and (pos % self.disagree_every == 0):
                pred = (pred + 1) % self.vocab_size
            logits[0, i, pred] = 10.0

        return SimpleNamespace(logits=logits, past_key_values=((full_k, full_k),))


def run_tests():
    prompt = torch.tensor([[1, 4, 9, 2]], dtype=torch.long)
    target = StatefulDummyLM(vocab_size=32, offset=0)

    baseline, base_stats = greedy_decode(target, prompt, max_new_tokens=25)
    print(f"Baseline (25 tokens): {baseline[:10]}... | passes={base_stats['target_passes']}")
    assert len(baseline) == 25 and base_stats["target_passes"] == 25

    # Test 1: 100% agreement (Draft == Target) -> should take minimal passes with bonus K+1!
    perfect_draft = StatefulDummyLM(vocab_size=32, offset=0)
    for K in (1, 3, 5, 8):
        out, st = speculative_decode(perfect_draft, target, prompt, max_new_tokens=25, K=K)
        assert out == baseline, f"Mismatch at 100% agree K={K}: {out} != {baseline}"
        assert st["acceptance_rate"] == 1.0
        print(f"[PASS] 100% agree K={K}: exact match | passes={st['target_passes']} | tok/pass={st['tokens_per_target_pass']}")

    # Test 2: 0% agreement (Draft always wrong) -> rollback every step, STILL exact match!
    terrible_draft = StatefulDummyLM(vocab_size=32, offset=1)
    for K in (1, 3, 5, 8):
        out, st = speculative_decode(terrible_draft, target, prompt, max_new_tokens=25, K=K)
        assert out == baseline, f"Mismatch at 0% agree K={K}: {out} != {baseline}"
        assert st["acceptance_rate"] == 0.0
        print(f"[PASS]   0% agree K={K}: exact match | passes={st['target_passes']} | tok/pass={st['tokens_per_target_pass']}")

    # Test 3: Partial agreement (disagree every 3rd position) -> partial rollback, exact match!
    partial_draft = StatefulDummyLM(vocab_size=32, offset=0, disagree_every=3)
    for K in (1, 3, 5, 8):
        out, st = speculative_decode(partial_draft, target, prompt, max_new_tokens=25, K=K)
        assert out == baseline, f"Mismatch at partial agree K={K}: {out} != {baseline}"
        print(
            f"[PASS] Partial    K={K}: exact match | accept={st['acceptance_rate']*100:.1f}% | "
            f"passes={st['target_passes']} | tok/pass={st['tokens_per_target_pass']}"
        )

    # Test 4: EOS stopping mid-draft
    eos_id = baseline[11]
    base_eos, _ = greedy_decode(target, prompt, max_new_tokens=25, eos_token_id=eos_id)
    spec_eos, _ = speculative_decode(partial_draft, target, prompt, max_new_tokens=25, K=5, eos_token_id=eos_id)
    assert base_eos == spec_eos and len(spec_eos) < 25, f"EOS mismatch: {spec_eos} vs {base_eos}"
    print(f"[PASS] EOS stop mid-draft: exact match (stopped at token {len(spec_eos)}, id={eos_id})")

    print("\nALL STEP 1 SPECULATIVE DECODING UNIT TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
