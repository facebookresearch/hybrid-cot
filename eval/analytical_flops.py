# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Analytical FLOPs computation for Qwen3 models.

This computes FLOPs without running the model, purely from architecture parameters.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class Qwen3Config:
    """Configuration for Qwen3 model architecture."""
    hidden_size: int = 4096
    num_attention_heads: int = 32  # Q heads
    num_key_value_heads: int = 8   # KV heads (GQA)
    head_dim: int = 128
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    vocab_size: int = 151936
    
    @classmethod
    def from_hf_config(cls, config):
        """Create from HuggingFace config object."""
        return cls(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads),
            intermediate_size=config.intermediate_size,
            num_hidden_layers=config.num_hidden_layers,
            vocab_size=config.vocab_size,
        )


def compute_linear_flops(batch_size: int, seq_len: int, in_features: int, out_features: int) -> int:
    """
    Compute FLOPs for a linear layer.
    FLOPs = 2 * batch_size * seq_len * in_features * out_features
    (multiply-add counted as 2 ops)
    """
    macs = batch_size * seq_len * in_features * out_features
    return 2 * macs


def compute_attention_flops(
    batch_size: int,
    num_heads: int,
    seq_len_q: int,
    seq_len_kv: int,
    head_dim: int,
) -> int:
    """
    Compute FLOPs for scaled dot-product attention.
    
    Computes: softmax(Q @ K^T / sqrt(d)) @ V
    
    Components:
    - Q @ K^T: 2 * batch * heads * seq_q * seq_kv * head_dim
    - Scale: batch * heads * seq_q * seq_kv
    - Softmax: 5 * batch * heads * seq_q * seq_kv (approximation)
    - Attn @ V: 2 * batch * heads * seq_q * head_dim * seq_kv
    """
    # Q @ K^T
    qk_flops = 2 * batch_size * num_heads * seq_len_q * seq_len_kv * head_dim
    
    # Scale operation
    scale_flops = batch_size * num_heads * seq_len_q * seq_len_kv
    
    # Softmax (approximation: 5 ops per element)
    softmax_flops = 5 * batch_size * num_heads * seq_len_q * seq_len_kv
    
    # Attn @ V
    attn_v_flops = 2 * batch_size * num_heads * seq_len_q * head_dim * seq_len_kv
    
    return qk_flops + scale_flops + softmax_flops + attn_v_flops


def compute_qwen3_step_flops(
    config: Qwen3Config,
    query_len: int,
    cache_len: int,
    batch_size: int = 1,
) -> dict:
    """
    Compute FLOPs for a single forward pass step with variable query and cache lengths.
    
    This is a generalized version that handles:
    - (P, 0): prefill - process P tokens, no cache yet
    - (1, P): first decode - generate 1 token, P tokens in cache
    - (1, P+k): kth decode - generate 1 token, P+k tokens in cache
    - (n, m): generalized - generate n tokens, m tokens in cache
    
    Args:
        config: Model configuration
        query_len: Number of query tokens (tokens being processed this step)
        cache_len: Number of cached KV tokens (from previous steps)
        batch_size: Batch size
    
    Returns:
        Dictionary with total FLOPs and breakdown
    """
    h = config.hidden_size
    kv_dim = config.num_key_value_heads * config.head_dim  # 8 * 128 = 1024
    
    # Total KV sequence length = cache + current query tokens
    # During attention, Q attends to both cached KVs and current KVs
    kv_len = cache_len + query_len
    
    # Self-attention projections (computed for query tokens only)
    q_proj_flops = compute_linear_flops(batch_size, query_len, h, h)  # 4096 -> 4096
    k_proj_flops = compute_linear_flops(batch_size, query_len, h, kv_dim)  # 4096 -> 1024
    v_proj_flops = compute_linear_flops(batch_size, query_len, h, kv_dim)  # 4096 -> 1024
    o_proj_flops = compute_linear_flops(batch_size, query_len, h, h)  # 4096 -> 4096
    
    # Attention computation
    # Q (query_len) attends to K/V (cache_len + query_len with causal mask)
    # For causal attention with query_len > 1, we need to account for the triangular mask
    # Position i in query attends to cache_len + i + 1 positions
    # Total attention elements = sum_{i=0}^{query_len-1} (cache_len + i + 1)
    #                         = query_len * cache_len + query_len * (query_len + 1) / 2
    
    # However, the standard formulation uses seq_q x seq_kv for attention matrix shape
    # With causal masking, about half the attention weights are masked for the "new" tokens
    # For simplicity and consistency with typical profiling, we use:
    # - Q @ K^T: query_len x kv_len
    # - softmax: query_len x kv_len  
    # - Attn @ V: query_len x kv_len
    
    attn_flops = compute_attention_flops(
        batch_size=batch_size,
        num_heads=config.num_attention_heads,
        seq_len_q=query_len,
        seq_len_kv=kv_len,
        head_dim=config.head_dim,
    )
    
    total_attn_flops = q_proj_flops + k_proj_flops + v_proj_flops + o_proj_flops + attn_flops
    
    # MLP (computed for query tokens)
    gate_proj_flops = compute_linear_flops(batch_size, query_len, h, config.intermediate_size)  # 4096 -> 12288
    up_proj_flops = compute_linear_flops(batch_size, query_len, h, config.intermediate_size)    # 4096 -> 12288
    down_proj_flops = compute_linear_flops(batch_size, query_len, config.intermediate_size, h)  # 12288 -> 4096
    silu_flops = batch_size * query_len * config.intermediate_size
    
    total_mlp_flops = gate_proj_flops + up_proj_flops + down_proj_flops + silu_flops
    
    # RMSNorm (computed for query tokens)
    rmsnorm_flops = 2 * 5 * batch_size * query_len * h
    
    # Per-layer total
    layer_flops = total_attn_flops + total_mlp_flops + rmsnorm_flops
    
    # All layers
    all_layers_flops = layer_flops * config.num_hidden_layers
    
    # Final RMSNorm
    final_norm_flops = 5 * batch_size * query_len * config.hidden_size
    
    # LM head
    lm_head_flops = compute_linear_flops(batch_size, query_len, config.hidden_size, config.vocab_size)
    
    total_flops = all_layers_flops + final_norm_flops + lm_head_flops
    
    return {
        'query_len': query_len,
        'cache_len': cache_len,
        'kv_len': kv_len,
        'layers': all_layers_flops,
        'final_norm': final_norm_flops,
        'lm_head': lm_head_flops,
        'total': total_flops,
        'layer_breakdown': {
            'q_proj': q_proj_flops,
            'k_proj': k_proj_flops,
            'v_proj': v_proj_flops,
            'o_proj': o_proj_flops,
            'attention': attn_flops,
            'total_attn': total_attn_flops,
            'gate_proj': gate_proj_flops,
            'up_proj': up_proj_flops,
            'down_proj': down_proj_flops,
            'silu': silu_flops,
            'total_mlp': total_mlp_flops,
            'rmsnorm': rmsnorm_flops,
        },
    }

def compute_qwen3_prefill_flops(
    config: Qwen3Config,
    prompt_len: int,
    batch_size: int = 1,
) -> dict:
    """
    Compute FLOPs for prefill phase (processing the prompt).
    
    Args:
        config: Model configuration
        prompt_len: Length of the prompt in tokens
        batch_size: Batch size
    
    Returns:
        Dictionary with total FLOPs and breakdown
    """
    # Use the generalized step function with cache_len=0 (no KV cache during prefill)
    return compute_qwen3_step_flops(config, query_len=prompt_len, cache_len=0, batch_size=batch_size)


def compute_qwen3_decode_step_flops(
    config: Qwen3Config,
    cache_len: int,
    batch_size: int = 1,
) -> dict:
    """
    Compute FLOPs for a single decode step (generating 1 token with KV cache).
    
    Args:
        config: Model configuration
        cache_len: Length of the KV cache (number of previously generated tokens + prompt)
        batch_size: Batch size
    
    Returns:
        Dictionary with total FLOPs and breakdown
    """
    # Use the generalized step function with query_len=1 (generating one token)
    # cache_len represents how many tokens are in the KV cache
    # The attention will be query_len x (cache_len + query_len) but cache_len already
    # includes all tokens the query should attend to, so we pass cache_len-1 as the 
    # "previous cache" and query_len=1 as current
    # Actually, looking at compute_qwen3_step_flops, kv_len = cache_len + query_len
    # So if cache_len represents tokens to attend to (excluding current), we pass it directly
    return compute_qwen3_step_flops(config, query_len=1, cache_len=cache_len - 1 if cache_len > 0 else 0, batch_size=batch_size)


def compute_qwen3_autoregressive_generation_flops(
    config: Qwen3Config,
    prompt_len: int,
    generation_len: int,
    batch_size: int = 1,
) -> dict:
    """
    Compute total FLOPs for prefill + full generation.
    
    Args:
        config: Model configuration
        prompt_len: Length of the prompt in tokens
        generation_len: Number of tokens to generate
        batch_size: Batch size
    
    Returns:
        Dictionary with prefill, decode, and total FLOPs
    """
    # Prefill phase
    prefill_result = compute_qwen3_prefill_flops(config, prompt_len, batch_size)
    prefill_flops = prefill_result['total']
    
    # Decode phase - each step has increasing cache length
    decode_flops = 0
    for i in range(generation_len):
        cache_len = prompt_len + i + 1  # +1 because we include the token being generated
        step_result = compute_qwen3_decode_step_flops(config, cache_len, batch_size)
        decode_flops += step_result['total']
    
    total_flops = prefill_flops + decode_flops
    
    return {
        'prefill_flops': prefill_flops,
        'decode_flops': decode_flops,
        'total_flops': total_flops,
        'prefill_breakdown': prefill_result,
    }


def compute_qwen3_flops_from_steps(
    config: Qwen3Config,
    steps: list[tuple[int, int]],
    batch_size: int = 1,
) -> dict:
    """
    Compute total FLOPs from a list of (query_len, cache_len) steps.
    
    This is the most flexible API that can handle any sequence of operations.
    
    Example steps for standard autoregressive generation (prompt=100, gen=50):
        steps = [
            (100, 0),    # prefill: process 100 tokens, no cache
            (1, 100),    # decode 1: generate 1 token, 100 in cache
            (1, 101),    # decode 2: generate 1 token, 101 in cache
            ...
            (1, 149),    # decode 50: generate 1 token, 149 in cache
        ]
    
    Example steps for chunked prefill:
        steps = [
            (32, 0),     # chunk 1: process 32 tokens
            (32, 32),    # chunk 2: process 32 tokens, 32 in cache
            (32, 64),    # chunk 3: process 32 tokens, 64 in cache
            (4, 96),     # chunk 4: process 4 tokens, 96 in cache
            (1, 100),    # decode starts...
            ...
        ]
    
    Args:
        config: Model configuration
        steps: List of (query_len, cache_len) tuples
        batch_size: Batch size
    
    Returns:
        Dictionary with total FLOPs and per-step breakdown
    """
    total_flops = 0
    step_results = []
    
    for query_len, cache_len in steps:
        step_result = compute_qwen3_step_flops(config, query_len, cache_len, batch_size)
        total_flops += step_result['total']
        step_results.append(step_result)
    
    return {
        'total_flops': total_flops,
        'num_steps': len(steps),
        'steps': step_results,
    }


def compute_qwen3_decode_flops_sparse_general(
    config: Qwen3Config,
    prompt_len: int,
    decode_steps: list[tuple[int, int]],
    batch_size: int = 1,
) -> dict:
    """
    Compute FLOPs for sparse/gist attention decoding with variable query lengths.
    
    This is a generalized version where each decode step can have different
    (query_len, effective_cache_len) pairs.
    
    Args:
        config: Model configuration
        prompt_len: Length of the prompt in tokens (for prefill)
        decode_steps: List of (query_len, effective_cache_len) tuples for each decode step
                      - query_len: number of tokens being generated this step
                      - effective_cache_len: effective context length due to sparse attention
        batch_size: Batch size
    
    Returns:
        Dictionary with prefill, decode, and total FLOPs
    
    Example:
        # Standard dense decoding for 3 tokens after prompt of 100:
        decode_steps = [(1, 100), (1, 101), (1, 102)]
        
        # Sparse/gist decoding where effective context is always 32:
        decode_steps = [(1, 32), (1, 32), (1, 32)]
        
        # Mixed: first token dense, rest sparse:
        decode_steps = [(1, 100), (1, 32), (1, 32)]
        
        # Speculative decoding: verify 4 tokens at once:
        decode_steps = [(4, 100), (1, 104), ...]
    """
    # Prefill phase (full attention for prompt)
    prefill_result = compute_qwen3_step_flops(config, query_len=prompt_len, cache_len=0, batch_size=batch_size)
    prefill_flops = prefill_result['total']
    
    # Decode phase
    decode_flops = 0
    decode_step_results = []
    total_generated_tokens = 0
    
    for query_len, effective_cache_len in decode_steps:
        step_result = compute_qwen3_step_flops(config, query_len, effective_cache_len, batch_size)
        decode_flops += step_result['total']
        decode_step_results.append(step_result)
        total_generated_tokens += query_len
    
    total_flops = prefill_flops + decode_flops
    
    return {
        'prefill_flops': prefill_flops,
        'decode_flops': decode_flops,
        'total_flops': total_flops,
        'prompt_len': prompt_len,
        'generation_len': total_generated_tokens,
        'num_decode_steps': len(decode_steps),
        'prefill_breakdown': prefill_result,
        'decode_steps': decode_step_results,
    }


# Backwards-compatible wrapper for the original API
# def compute_qwen3_decode_flops_sparse(
#     config: Qwen3Config,
#     prompt_len: int,
#     effective_context_lengths: list[int],
#     batch_size: int = 1,
# ) -> dict:
#     """
#     Compute FLOPs for sparse/gist attention decoding (original API).
    
#     This is a convenience wrapper that assumes query_len=1 for each decode step.
    
#     Args:
#         config: Model configuration
#         prompt_len: Length of the prompt in tokens
#         effective_context_lengths: List of effective context lengths for each decode step
#         batch_size: Batch size
    
#     Returns:
#         Dictionary with prefill, decode, and total FLOPs
#     """
#     # Convert to (query_len=1, cache_len) format
#     decode_steps = [(1, ctx_len) for ctx_len in effective_context_lengths]
#     return compute_qwen3_decode_flops_sparse_general(config, prompt_len, decode_steps, batch_size)


# ============================================================================
# Helper functions to generate standard step sequences
# ============================================================================

def make_standard_decode_steps(prompt_len: int, generation_len: int) -> list[tuple[int, int]]:
    """
    Generate (query_len, cache_len) steps for standard autoregressive decoding.
    
    Returns:
        List of (1, cache_len) tuples where cache_len increases by 1 each step.
    """
    return [(1, prompt_len + i) for i in range(generation_len)]


def make_chunked_prefill_steps(prompt_len: int, chunk_size: int) -> list[tuple[int, int]]:
    """
    Generate steps for chunked prefill (useful for long prompts).
    
    Returns:
        List of (chunk_len, cache_len) tuples.
    """
    steps = []
    processed = 0
    while processed < prompt_len:
        chunk_len = min(chunk_size, prompt_len - processed)
        steps.append((chunk_len, processed))
        processed += chunk_len
    return steps


# Convenience function to format FLOPs nicely
def format_flops(flops: int) -> str:
    """Format FLOPs in human-readable format."""
    if flops >= 1e15:
        return f"{flops / 1e15:.2f} PFLOPS"
    elif flops >= 1e12:
        return f"{flops / 1e12:.2f} TFLOPS"
    elif flops >= 1e9:
        return f"{flops / 1e9:.2f} GFLOPS"
    elif flops >= 1e6:
        return f"{flops / 1e6:.2f} MFLOPS"
    elif flops >= 1e3:
        return f"{flops / 1e3:.2f} KFLOPS"
    else:
        return f"{flops} FLOPS"


# ============================================================================
# Example usage and validation
# ============================================================================

if __name__ == "__main__":
    # Qwen3-8B configuration (from the architecture you provided)
    config = Qwen3Config(
        hidden_size=4096,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=12288,
        num_hidden_layers=36,
        vocab_size=151936,
    )
    
    print("=" * 60)
    print("Qwen3-8B Analytical FLOPs Computation")
    print("=" * 60)
    
    # Test single decode step (batch=1, seq=1, cache_len=1)
    # This should match the ~15.14 GFLOPS from your model printout
    single_step = compute_qwen3_decode_step_flops(config, cache_len=1, batch_size=1)
    print(f"\nSingle decode step (cache_len=1):")
    print(f"  Total: {format_flops(single_step['total'])}")
    print(f"  Layers: {format_flops(single_step['layers'])}")
    print(f"  LM Head: {format_flops(single_step['lm_head'])}")
    
    # Per-layer breakdown
    layer = single_step['layer_breakdown']
    print(f"\n  Per-layer breakdown:")
    print(f"    Attention total: {format_flops(layer['total_attn'])}")
    print(f"      q_proj: {format_flops(layer['q_proj'])}")
    print(f"      k_proj: {format_flops(layer['k_proj'])}")
    print(f"      v_proj: {format_flops(layer['v_proj'])}")
    print(f"      o_proj: {format_flops(layer['o_proj'])}")
    print(f"      attention: {format_flops(layer['attention'])}")
    print(f"    MLP total: {format_flops(layer['total_mlp'])}")
    print(f"      gate_proj: {format_flops(layer['gate_proj'])}")
    print(f"      up_proj: {format_flops(layer['up_proj'])}")
    print(f"      down_proj: {format_flops(layer['down_proj'])}")
    
    # Test prefill
    prompt_len = 1000
    prefill = compute_qwen3_prefill_flops(config, prompt_len=prompt_len, batch_size=1)
    print(f"\nPrefill (prompt_len={prompt_len}):")
    print(f"  Total: {format_flops(prefill['total'])}")
    
    # Test full generation
    generation_len = 100
    full_gen = compute_qwen3_total_flops(config, prompt_len=prompt_len, generation_len=generation_len)
    print(f"\nFull generation (prompt={prompt_len}, gen={generation_len}):")
    print(f"  Prefill: {format_flops(full_gen['prefill_flops'])}")
    print(f"  Decode: {format_flops(full_gen['decode_flops'])}")
    print(f"  Total: {format_flops(full_gen['total_flops'])}")
    
    # Test sparse attention (original API)
    # Simulate a case where effective context is smaller due to gist tokens
    sparse_ctx_lengths = [32] * generation_len  # Each decode step only attends to 32 tokens
    sparse_gen = compute_qwen3_decode_flops_sparse(config, prompt_len=prompt_len, 
                                                    effective_context_lengths=sparse_ctx_lengths)
    print(f"\nSparse generation (gist with ctx=32) - Original API:")
    print(f"  Prefill: {format_flops(sparse_gen['prefill_flops'])}")
    print(f"  Decode: {format_flops(sparse_gen['decode_flops'])}")
    print(f"  Total: {format_flops(sparse_gen['total_flops'])}")
    print(f"  Savings vs full: {100 * (1 - sparse_gen['total_flops'] / full_gen['total_flops']):.1f}%")
    
    # Test generalized API with variable query lengths
    print(f"\n{'='*60}")
    print("Generalized API Examples")
    print("="*60)
    
    # Example 1: Using compute_qwen3_flops_from_steps
    # Standard generation as explicit steps
    steps = [(prompt_len, 0)]  # prefill
    steps += make_standard_decode_steps(prompt_len, generation_len)  # decode
    from_steps = compute_qwen3_flops_from_steps(config, steps)
    print(f"\nFrom explicit steps (should match full_gen):")
    print(f"  Total: {format_flops(from_steps['total_flops'])}")
    print(f"  Matches full_gen: {from_steps['total_flops'] == full_gen['total_flops']}")
    
    # Example 2: Chunked prefill
    chunk_size = 256
    chunked_steps = make_chunked_prefill_steps(prompt_len, chunk_size)
    print(f"\nChunked prefill (chunk_size={chunk_size}):")
    print(f"  Steps: {chunked_steps}")
    chunked_prefill = compute_qwen3_flops_from_steps(config, chunked_steps)
    print(f"  Total: {format_flops(chunked_prefill['total_flops'])}")
    
    # Example 3: Speculative decoding (verify multiple tokens at once)
    print(f"\nSpeculative decoding example:")
    spec_steps = [
        (4, prompt_len),      # verify 4 speculated tokens at once
        (1, prompt_len + 4),  # regular decode
        (4, prompt_len + 5),  # verify 4 more
        (1, prompt_len + 9),  # regular decode
    ]
    spec_result = compute_qwen3_flops_from_steps(config, [(prompt_len, 0)] + spec_steps)
    print(f"  Steps: {spec_steps}")
    print(f"  Total: {format_flops(spec_result['total_flops'])}")
    
    # Example 4: compute_qwen3_decode_flops_sparse_v2 with variable query lengths
    print(f"\nSparse V2 API with variable query lengths:")
    mixed_decode_steps = [
        (1, 100),  # first token, full context
        (1, 32),   # second token, sparse
        (4, 32),   # verify 4 speculated tokens with sparse attention
        (1, 32),   # continue sparse
    ]
    sparse_v2 = compute_qwen3_decode_flops_sparse_v2(config, prompt_len, mixed_decode_steps)
    print(f"  Decode steps: {mixed_decode_steps}")
    print(f"  Prefill: {format_flops(sparse_v2['prefill_flops'])}")
    print(f"  Decode: {format_flops(sparse_v2['decode_flops'])}")
    print(f"  Total: {format_flops(sparse_v2['total_flops'])}")
    print(f"  Generated tokens: {sparse_v2['generation_len']}")