# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
FLOPs computation for baseline and gist/sparse attention models.

This script computes FLOPs for:
1. Standard autoregressive decoding (baseline) - `compute_baseline_flops`
2. Sparse/gist attention models - `compute_gist_flops`

Supports two computation methods:
- "empirical": Uses calflops library to run actual forward passes
- "analytical": Uses analytical formulas based on model architecture (faster, no GPU needed)
"""

import json
import glob
import re
from pathlib import Path
from tqdm import tqdm
import typer
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

import sys
sys.path.insert(0, str(Path(__file__).parent / "calflops"))

# Empirical computation imports
from calflops import calculate_flops_structured, calculate_decoding_flops_sparse

# Analytical computation imports
from analytical_flops import (
    Qwen3Config,
    compute_qwen3_autoregressive_generation_flops,
    compute_qwen3_decode_flops_sparse_general,
    compute_qwen3_step_flops,
    compute_qwen3_prefill_flops,
)

# StreamLLM imports
from lm_eval.models.stream_llm import make_stream_attention_mask_efficient


def load_jsonl(filename):
    with open(filename) as f:
        return [json.loads(line) for line in f]


def get_dataset_name(filename):
    """Extract dataset name from filename like samples_aime24_nofigures_date.jsonl"""
    parts = filename.split('_')
    if len(parts) > 1:
        return parts[1]
    return None


def exit_if_no_examples(all_example_level_stats, base_path):
    """Stop before writing the stats CSV, so an existing one is not replaced by an empty file."""
    if not all_example_level_stats:
        raise SystemExit(
            f"No examples selected from {base_path}/samples_*.jsonl (aime24_nofigures files are "
            "skipped); check the path and --first-n. No stats CSV was written."
        )


def get_gist_tokens(num_tokens: int, gist_token_base: str) -> list[str]:
    """Generate numbered gist tokens starting from 1."""
    return [gist_token_base.format(i=i + 1) for i in range(num_tokens)]


def get_model_config(model_name: str) -> Qwen3Config:
    """Load HuggingFace config and convert to Qwen3Config for analytical computation."""
    hf_config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    return Qwen3Config.from_hf_config(hf_config)


# ============================================================================
# Unified FLOPs computation functions
# ============================================================================

def compute_flops_baseline_unified(
    prompt_len: int,
    generate_len: int,
    method: str = "analytical",
    model=None,
    tokenizer=None,
    config: Qwen3Config = None,
    batch_size: int = 1,
) -> dict:
    """
    Unified function to compute FLOPs for baseline autoregressive decoding.
    
    Args:
        prompt_len: Length of the prompt
        generate_len: Number of tokens to generate
        method: "analytical" or "empirical"
        model: PyTorch model (required for empirical)
        tokenizer: Tokenizer (required for empirical)
        config: Qwen3Config (required for analytical)
        batch_size: Batch size
    
    Returns:
        dict with 'total_flops', 'prefill_flops', 'decode_flops'
    """
    if method == "analytical":
        assert config is not None, "config required for analytical method"
        result = compute_qwen3_autoregressive_generation_flops(config, prompt_len, generate_len, batch_size)
        return {
            'total_flops': result['total_flops'],
            'prefill_flops': result['prefill_flops'],
            'decode_flops': result['decode_flops'],
            'total_macs': None,  # Not computed analytically
            'params': None,  # Not computed analytically
        }
    elif method == "empirical":
        assert model is not None and tokenizer is not None, "model and tokenizer required for empirical method"
        result = calculate_flops_structured(
            model,
            prompt_len=prompt_len,
            generate_len=generate_len,
            batch_size=batch_size,
            transformer_tokenizer=tokenizer,
            print_results=False,
        )
        return result
    else:
        raise ValueError(f"Unknown method: {method}. Use 'analytical' or 'empirical'")


def compute_flops_sparse_unified(
    prompt_len: int,
    decode_steps: list[tuple[int, int]] = None,
    effective_context_lengths: list[int] = None,
    method: str = "analytical",
    model=None,
    tokenizer=None,
    config: Qwen3Config = None,
    batch_size: int = 1,
) -> dict:
    """
    Unified function to compute FLOPs for sparse/gist attention decoding.
    
    Args:
        prompt_len: Length of the prompt
        decode_steps: List of (query_len, effective_cache_len) tuples for each decode step.
                      This is the more flexible API that supports variable query lengths.
        effective_context_lengths: List of effective context lengths per decode step.
                                   Legacy API that assumes query_len=1 for each step.
                                   If decode_steps is provided, this is ignored.
        method: "analytical" or "empirical"
        model: PyTorch model (required for empirical)
        tokenizer: Tokenizer (required for empirical)
        config: Qwen3Config (required for analytical)
        batch_size: Batch size
    
    Returns:
        dict with 'total_flops', 'prefill_flops', 'decode_flops'
    """
    # Convert effective_context_lengths to decode_steps if needed
    if decode_steps is None:
        assert effective_context_lengths is not None, "Either decode_steps or effective_context_lengths must be provided"
        decode_steps = [(1, ctx_len) for ctx_len in effective_context_lengths]
    
    if method == "analytical":
        assert config is not None, "config required for analytical method"
        result = compute_qwen3_decode_flops_sparse_general(
            config, prompt_len, decode_steps, batch_size
        )
        return {
            'total_flops': result['total_flops'],
            'prefill_flops': result['prefill_flops'],
            'decode_flops': result['decode_flops'],
            'generation_len': result['generation_len'],
            'total_macs': None,
            'params': None,
        }
    elif method == "empirical":
        assert model is not None and tokenizer is not None, "model and tokenizer required for empirical method"
        # For empirical, convert decode_steps back to effective_context_lengths
        # Note: empirical method currently only supports query_len=1
        effective_context_lengths = [cache_len for _, cache_len in decode_steps]
        result = calculate_decoding_flops_sparse(
            model,
            prompt_len=prompt_len,
            effective_context_lengths=effective_context_lengths,
            batch_size=batch_size,
            transformer_tokenizer=tokenizer,
            print_results=False,
        )
        return result
    else:
        raise ValueError(f"Unknown method: {method}. Use 'analytical' or 'empirical'")


app = typer.Typer()


@app.command()
def compute_gist_flops(
    base_path: str = typer.Argument(..., help="Base path containing result files"),
    model_name: str = typer.Option("weights/Qwen2.5-7B-Instruct", help="Name of model to use"),
    tokenizer_name: str = typer.Option(None, help="Name of tokenizer to use (defaults to model_name)"),
    attention_pattern: str = typer.Option("cross_gist+input", help="Attention pattern"),
    first_n: int = typer.Option(None, help="First n examples to compute stats for"),
    output_suffix: str = typer.Option("", help="Suffix to add to output filename"),
    method: str = typer.Option("analytical", help="Computation method: 'analytical' or 'empirical'"),
    progress: bool = typer.Option(False, help="Track per-step decoding progress with accumulated FLOPs"),
):
    """
    Compute FLOPs for gist/sparse attention models.
    
    This computes FLOPs accounting for the sparse attention pattern where each 
    token may attend to a variable number of previous tokens based on the 
    attention mask generated by the gist model.
    
    When --progress is enabled, tracks per-step progress including:
    - forward_step: Step number (1-indexed)
    - generation_length: Cumulative tokens generated
    - current_effective_context: Effective context length at this step
    - accumulated_flops: Total FLOPs accumulated so far (including prefill)
    - block_index: Block index (increments when a gist token sequence is detected)
    """
    # Import gist attention mask utilities
    from lm_eval.models.gist_fast import make_multi_block_multi_gist_mask_efficient_v2

    if tokenizer_name is None:
        tokenizer_name = model_name
    
    # Extract gist size from base path
    match = re.search(r"gz(\d+)", base_path)
    assert match is not None, "Gist size not found in base path (expected pattern like 'gz32')"
    gist_size = int(match.group(1))
    print(f"Detected gist size: {gist_size}")
    print(f"Using computation method: {method}")
    
    print(f"Loading tokenizer from {tokenizer_name}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    
    # Add gist special tokens
    GIST_TOKEN_BASE = "<|gist-{i}|>"
    BEGIN_GIST_TOKEN = "<gist>"
    END_GIST_TOKEN = "</gist>"
    math_start_token = "<math>"
    math_end_token = "</math>"
    
    gist_tokens = get_gist_tokens(gist_size, GIST_TOKEN_BASE)
    tokenizer.add_special_tokens({"additional_special_tokens": gist_tokens + [BEGIN_GIST_TOKEN, END_GIST_TOKEN]})
    tokenizer.add_special_tokens({"additional_special_tokens": [math_start_token, math_end_token]})
    
    gist_token_ids = [tokenizer.convert_tokens_to_ids(token) for token in gist_tokens]
    math_start_token_id = tokenizer.convert_tokens_to_ids(math_start_token)
    math_end_token_id = tokenizer.convert_tokens_to_ids(math_end_token)
    
    # Load model or config based on method
    model = None
    config = None
    
    # Detect GPU for attention mask computation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for attention mask computation: {device}")
    
    if method == "empirical":
        print(f"Loading model from {model_name}...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        # Resize embeddings for the new tokens
        model.resize_token_embeddings(len(tokenizer))
        model.eval()
    else:  # analytical
        print(f"Loading config from {model_name}...")
        config = get_model_config(model_name)
        print(f"  hidden_size: {config.hidden_size}")
        print(f"  num_layers: {config.num_hidden_layers}")
        print(f"  num_attention_heads: {config.num_attention_heads}")
        print(f"  num_key_value_heads: {config.num_key_value_heads}")
    
    all_example_level_stats = []
    
    files = glob.glob(str(Path(base_path) / "samples_*.jsonl"), recursive=True)
    print(f"Found {len(files)} sample files")
    
    for f in files:
        # Skip aime24_nofigures files
        if "aime24_nofigures" in Path(f).name:
            print(f"Skipping {Path(f).name} (aime24_nofigures)")
            continue
        
        eval_file = load_jsonl(f)
        dataset = get_dataset_name(Path(f).name)
        
        if first_n is not None:
            # Don't truncate gpqa if first_n >= 100
            if first_n >= 100 and "gpqa" in Path(f).name:
                pass  # Keep full dataset
            else:
                eval_file = eval_file[:first_n]
        
        print(f"Processing {dataset} ({len(eval_file)} examples)...")
        
        for example in tqdm(eval_file):
            context = example["arguments"]["gen_args_0"]["arg_0"]
            generation = example["resps"][0][0]
            
            # Tokenize
            input_ids = tokenizer.encode(context + generation, add_special_tokens=False, return_tensors="pt")
            input_length = tokenizer.encode(context, add_special_tokens=False, return_tensors="pt").shape[1]
            generation_length = input_ids.shape[1] - input_length
            
            if generation_length == 0:
                # Skip examples with no generation
                continue
            
            # Move input_ids to GPU for faster attention mask computation
            input_ids_device = input_ids.to(device)
            
            # Generate attention mask (on GPU if available)
            attention_mask = make_multi_block_multi_gist_mask_efficient_v2(
                input_ids_device,
                gist_token_ids,
                tokenizer.pad_token_id,
                attention_pattern=attention_pattern,
                gist_size=gist_size,
                input_context_positions=[input_length],
                dtype=torch.bool,
                keep_math_span=True,
                math_start_token=math_start_token_id,
                math_end_token=math_end_token_id,
            )
            
            # Compute effective context length for each decode position (vectorized on GPU)
            # attention_mask shape: [batch, num_heads, seq_len, seq_len]
            # For each decode position i, effective_ctx[i] = number of True values in attention_mask[0, 0, input_length + i, :]
            effective_context_lengths = attention_mask[0, 0, input_length:, :].sum(dim=-1).tolist()
            
            # Compute FLOPs using unified function
            flops_result = compute_flops_sparse_unified(
                prompt_len=input_length,
                effective_context_lengths=effective_context_lengths,
                method=method,
                model=model,
                tokenizer=tokenizer,
                config=config,
                batch_size=1,
            )
            
            # Compute additional metrics
            full_attention = torch.arange(input_ids.shape[1]) + 1
            default_total_context_length = full_attention[input_length:].sum().item()
            effective_total_context_length = sum(effective_context_lengths)
            
            # Build progress tracking data if enabled
            decoding_progress = None
            if progress:
                # Need config for analytical per-step FLOPs computation
                progress_config = config if config is not None else get_model_config(model_name)
                
                # Compute prefill FLOPs
                prefill_result = compute_qwen3_prefill_flops(progress_config, input_length, batch_size=1)
                accumulated_flops = prefill_result['total']
                
                decoding_progress = []
                block_index = 0
                
                for step_idx, eff_ctx in enumerate(effective_context_lengths):
                    pos = input_length + step_idx
                    
                    # Check if this is the start of a gist token sequence
                    if (step_idx + gist_size <= generation_length and
                        input_ids[0, pos].item() == gist_token_ids[0]):
                        candidate_tokens = input_ids[0, pos:pos+gist_size].tolist()
                        if candidate_tokens == gist_token_ids:
                            # This is a gist token sequence - increment block_index
                            block_index += 1
                    
                    # Compute step FLOPs (query_len=1 for non-SFT gist)
                    step_result = compute_qwen3_step_flops(progress_config, query_len=1, cache_len=int(eff_ctx), batch_size=1)
                    accumulated_flops += step_result['total']
                    
                    decoding_progress.append({
                        "forward_step": step_idx + 1,
                        "generation_length": step_idx + 1,
                        "current_effective_context": int(eff_ctx),
                        "accumulated_flops": accumulated_flops,
                        "block_index": block_index,
                    })
            
            # Build example stats
            example_level_stats = {
                "dataset_name": dataset,
                "doc_id": example["doc_id"],
                "exact_match": example.get("exact_match", None),
                "input_length": input_length,
                "generation_length": generation_length,
                "total_flops": flops_result["total_flops"],
                "prefill_flops": flops_result["prefill_flops"],
                "decode_flops": flops_result["decode_flops"],
                "total_macs": flops_result.get("total_macs"),
                "params": flops_result.get("params"),
                # Additional metrics
                "default_total_context_length": default_total_context_length,
                "default_average_context_length": default_total_context_length / generation_length,
                "effective_total_context_length": effective_total_context_length,
                "effective_average_context_length": effective_total_context_length / generation_length,
                "aggregated_sparsity": effective_total_context_length / default_total_context_length if default_total_context_length > 0 else 1.0,
            }
            
            # Add progress data if enabled
            if decoding_progress is not None:
                example_level_stats["decoding_progress"] = json.dumps(decoding_progress)
            
            all_example_level_stats.append(example_level_stats)
    
    # Save results
    exit_if_no_examples(all_example_level_stats, base_path)
    df = pd.DataFrame(all_example_level_stats)
    
    if first_n is not None:
        output_name = f"flops_stats-v2-{first_n}{output_suffix}.csv"
    else:
        output_name = f"flops_stats-v2{output_suffix}.csv"
    
    output_path = Path(base_path) / output_name
    df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"Summary ({len(df)} examples) - Method: {method}")
    print(f"{'='*60}")
    print(f"Total FLOPs (mean): {df['total_flops'].mean():.2e}")
    print(f"Prefill FLOPs (mean): {df['prefill_flops'].mean():.2e}")
    print(f"Decode FLOPs (mean): {df['decode_flops'].mean():.2e}")
    print(f"Effective context length (mean): {df['effective_total_context_length'].mean():.2f}")
    print(f"Default context length (mean): {df['default_total_context_length'].mean():.2f}")
    print(f"Aggregated sparsity (mean): {df['aggregated_sparsity'].mean():.4f}")
    print(f"{'='*60}")


@app.command()
def compute_gist_sft_flops(
    base_path: str = typer.Argument(..., help="Base path containing result files"),
    model_name: str = typer.Option("weights/Qwen2.5-7B-Instruct", help="Name of model to use"),
    tokenizer_name: str = typer.Option(None, help="Name of tokenizer to use (defaults to model_name)"),
    attention_pattern: str = typer.Option("cross_gist+input", help="Attention pattern"),
    first_n: int = typer.Option(None, help="First n examples to compute stats for"),
    output_suffix: str = typer.Option("", help="Suffix to add to output filename"),
    method: str = typer.Option("analytical", help="Computation method: 'analytical' or 'empirical'"),
    progress: bool = typer.Option(False, help="Track per-step decoding progress with accumulated FLOPs"),
):
    """
    Compute FLOPs for gist SFT models with batched gist token generation.
    
    Similar to compute_gist_flops, but treats gist token sequences as a single
    forward pass with query_size=gist_size, reflecting how the model actually
    generates gist tokens in parallel during SFT.
    
    When --progress is enabled, tracks per-step progress including:
    - forward_step: Step number (1-indexed, counts batched gist generation as single step)
    - generation_length: Cumulative tokens generated
    - current_effective_context: Effective context length at this step
    - accumulated_flops: Total FLOPs accumulated so far (including prefill)
    - block_index: Block index (increments when a gist token sequence is detected)
    """
    # Import gist attention mask utilities
    from lm_eval.models.gist_fast import make_multi_block_multi_gist_mask_efficient_v2

    if tokenizer_name is None:
        tokenizer_name = model_name
    
    # Extract gist size from base path
    match = re.search(r"gz(\d+)", base_path)
    assert match is not None, "Gist size not found in base path (expected pattern like 'gz32')"
    gist_size = int(match.group(1))
    print(f"Detected gist size: {gist_size}")
    print(f"Using computation method: {method}")
    
    print(f"Loading tokenizer from {tokenizer_name}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    
    # Add gist special tokens
    GIST_TOKEN_BASE = "<|gist-{i}|>"
    BEGIN_GIST_TOKEN = "<gist>"
    END_GIST_TOKEN = "</gist>"
    math_start_token = "<math>"
    math_end_token = "</math>"
    
    gist_tokens = get_gist_tokens(gist_size, GIST_TOKEN_BASE)
    tokenizer.add_special_tokens({"additional_special_tokens": gist_tokens + [BEGIN_GIST_TOKEN, END_GIST_TOKEN]})
    tokenizer.add_special_tokens({"additional_special_tokens": [math_start_token, math_end_token]})
    
    gist_token_ids = [tokenizer.convert_tokens_to_ids(token) for token in gist_tokens]
    math_start_token_id = tokenizer.convert_tokens_to_ids(math_start_token)
    math_end_token_id = tokenizer.convert_tokens_to_ids(math_end_token)
    
    # Load model or config based on method
    model = None
    config = None
    
    # Detect GPU for attention mask computation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for attention mask computation: {device}")
    
    if method == "empirical":
        print(f"Loading model from {model_name}...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        # Resize embeddings for the new tokens
        model.resize_token_embeddings(len(tokenizer))
        model.eval()
    else:  # analytical
        print(f"Loading config from {model_name}...")
        config = get_model_config(model_name)
        print(f"  hidden_size: {config.hidden_size}")
        print(f"  num_layers: {config.num_hidden_layers}")
        print(f"  num_attention_heads: {config.num_attention_heads}")
        print(f"  num_key_value_heads: {config.num_key_value_heads}")
    
    all_example_level_stats = []
    
    files = glob.glob(str(Path(base_path) / "samples_*.jsonl"), recursive=True)
    print(f"Found {len(files)} sample files")
    
    for f in files:
        # Skip aime24_nofigures files
        if "aime24_nofigures" in Path(f).name:
            print(f"Skipping {Path(f).name} (aime24_nofigures)")
            continue
        
        eval_file = load_jsonl(f)
        dataset = get_dataset_name(Path(f).name)
        
        if first_n is not None:
            # Don't truncate gpqa if first_n >= 100
            if first_n >= 100 and "gpqa" in Path(f).name:
                pass  # Keep full dataset
            else:
                eval_file = eval_file[:first_n]
        
        print(f"Processing {dataset} ({len(eval_file)} examples)...")
        
        for example in tqdm(eval_file):
            context = example["arguments"]["gen_args_0"]["arg_0"]
            generation = example["resps"][0][0]
            
            # Tokenize
            input_ids = tokenizer.encode(context + generation, add_special_tokens=False, return_tensors="pt")
            input_length = tokenizer.encode(context, add_special_tokens=False, return_tensors="pt").shape[1]
            generation_length = input_ids.shape[1] - input_length
            
            if generation_length == 0:
                # Skip examples with no generation
                continue
            
            # Move input_ids to GPU for faster attention mask computation
            input_ids_device = input_ids.to(device)
            
            # Generate attention mask (on GPU if available)
            attention_mask = make_multi_block_multi_gist_mask_efficient_v2(
                input_ids_device,
                gist_token_ids,
                tokenizer.pad_token_id,
                attention_pattern=attention_pattern,
                gist_size=gist_size,
                input_context_positions=[input_length],
                dtype=torch.bool,
                keep_math_span=True,
                math_start_token=math_start_token_id,
                math_end_token=math_end_token_id,
            )
            
            # Precompute all effective context lengths at once (vectorized on GPU)
            all_eff_ctx = attention_mask[0, 0, input_length:, :].sum(dim=-1).tolist()
            
            # Compute decode steps with batched gist token processing
            # For gist token sequences, we process all gist_size tokens in one forward pass
            # For regular tokens, we process one at a time
            decode_steps = []
            effective_context_lengths = []  # For computing sparsity metrics
            decode_step_metadata = []  # Track metadata for progress: (query_len, eff_ctx, is_gist_block)
            i = 0
            block_index = 0
            while i < generation_length:
                pos = input_length + i
                
                # Check if this is the start of a gist token sequence
                if (i + gist_size <= generation_length and
                    input_ids[0, pos].item() == gist_token_ids[0]):
                    # Check if the next gist_size tokens match gist_token_ids
                    candidate_tokens = input_ids[0, pos:pos+gist_size].tolist()
                    if candidate_tokens == gist_token_ids:
                        # This is a gist token sequence - process all gist_size tokens in one forward pass
                        # The cache length is the effective context before the first gist token
                        eff_ctx = all_eff_ctx[i]
                        decode_steps.append((gist_size, int(eff_ctx)))
                        block_index += 1
                        decode_step_metadata.append((gist_size, int(eff_ctx), True, block_index, i))
                        # DEBUG: 
                        # print(f"  [DEBUG] Gist sequence at pos={pos}, i={i}, query_len={gist_size}, cache_len={int(eff_ctx)}")
                        # For sparsity metrics, record each position's effective context
                        for j in range(gist_size):
                            effective_context_lengths.append(int(all_eff_ctx[i + j]))
                        i += gist_size
                        continue
                    
                
                # Regular token - process one at a time
                eff_ctx = all_eff_ctx[i]
                decode_steps.append((1, int(eff_ctx)))
                decode_step_metadata.append((1, int(eff_ctx), False, block_index, i))
                effective_context_lengths.append(int(eff_ctx))
                i += 1
            
            # DEBUG: 
            # gist_batches = sum(1 for q, _ in decode_steps if q == gist_size)
            # DEBUG: 
            # print(f"  [DEBUG] doc_id={example['doc_id']}: gen_len={generation_length}, decode_steps={len(decode_steps)}, gist_batches={gist_batches}")
            
            # Compute FLOPs using unified function with decode_steps
            flops_result = compute_flops_sparse_unified(
                prompt_len=input_length,
                decode_steps=decode_steps,
                method=method,
                model=model,
                tokenizer=tokenizer,
                config=config,
                batch_size=1,
            )
            
            # Compute additional metrics
            full_attention = torch.arange(input_ids.shape[1]) + 1
            default_total_context_length = full_attention[input_length:].sum().item()
            effective_total_context_length = sum(effective_context_lengths)
            
            # Build progress tracking data if enabled
            decoding_progress = None
            if progress:
                # Need config for analytical per-step FLOPs computation
                progress_config = config if config is not None else get_model_config(model_name)
                
                # Compute prefill FLOPs
                prefill_result = compute_qwen3_prefill_flops(progress_config, input_length, batch_size=1)
                accumulated_flops = prefill_result['total']
                
                decoding_progress = []
                cumulative_gen_length = 0
                
                for step_idx, (query_len, eff_ctx, is_gist_block, blk_idx, gen_start_idx) in enumerate(decode_step_metadata):
                    # Compute step FLOPs
                    step_result = compute_qwen3_step_flops(progress_config, query_len=query_len, cache_len=eff_ctx, batch_size=1)
                    accumulated_flops += step_result['total']
                    cumulative_gen_length += query_len
                    
                    decoding_progress.append({
                        "forward_step": step_idx + 1,
                        "generation_length": cumulative_gen_length,
                        "current_effective_context": eff_ctx,
                        "accumulated_flops": accumulated_flops,
                        "block_index": blk_idx,
                    })
            
            # Build example stats
            example_level_stats = {
                "dataset_name": dataset,
                "doc_id": example["doc_id"],
                "exact_match": example.get("exact_match", None),
                "input_length": input_length,
                "generation_length": generation_length,
                "total_flops": flops_result["total_flops"],
                "prefill_flops": flops_result["prefill_flops"],
                "decode_flops": flops_result["decode_flops"],
                "total_macs": flops_result.get("total_macs"),
                "params": flops_result.get("params"),
                # Additional metrics
                "default_total_context_length": default_total_context_length,
                "default_average_context_length": default_total_context_length / generation_length,
                "effective_total_context_length": effective_total_context_length,
                "effective_average_context_length": effective_total_context_length / generation_length,
                "aggregated_sparsity": effective_total_context_length / default_total_context_length if default_total_context_length > 0 else 1.0,
                "num_decode_steps": len(decode_steps),  # Track batching efficiency
            }
            
            # Add progress data if enabled
            if decoding_progress is not None:
                example_level_stats["decoding_progress"] = json.dumps(decoding_progress)
            
            all_example_level_stats.append(example_level_stats)
    
    # Save results
    exit_if_no_examples(all_example_level_stats, base_path)
    df = pd.DataFrame(all_example_level_stats)
    
    if first_n is not None:
        output_name = f"flops_stats-v2-{first_n}{output_suffix}.csv"
    else:
        output_name = f"flops_stats-v2{output_suffix}.csv"
    
    output_path = Path(base_path) / output_name
    df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"Summary ({len(df)} examples) - Method: {method}")
    print(f"{'='*60}")
    print(f"Total FLOPs (mean): {df['total_flops'].mean():.2e}")
    print(f"Prefill FLOPs (mean): {df['prefill_flops'].mean():.2e}")
    print(f"Decode FLOPs (mean): {df['decode_flops'].mean():.2e}")
    print(f"Effective context length (mean): {df['effective_total_context_length'].mean():.2f}")
    print(f"Default context length (mean): {df['default_total_context_length'].mean():.2f}")
    print(f"Aggregated sparsity (mean): {df['aggregated_sparsity'].mean():.4f}")
    print(f"Num decode steps (mean): {df['num_decode_steps'].mean():.2f}")
    print(f"Generation length (mean): {df['generation_length'].mean():.2f}")
    print(f"{'='*60}")


@app.command()
def compute_baseline_flops(
    base_path: str = typer.Argument(..., help="Base path containing result files"),
    model_name: str = typer.Option("weights/Qwen2.5-7B-Instruct", help="Name of model to use"),
    tokenizer_name: str = typer.Option(None, help="Name of tokenizer to use (defaults to model_name)"),
    first_n: int = typer.Option(None, help="First n examples to compute stats for"),
    output_suffix: str = typer.Option("", help="Suffix to add to output filename"),
    method: str = typer.Option("analytical", help="Computation method: 'analytical' or 'empirical'"),
    progress: bool = typer.Option(False, help="Track per-step decoding progress with accumulated FLOPs"),
):
    """
    Compute FLOPs for standard autoregressive decoding baseline.
    
    This computes FLOPs assuming full causal attention where each token 
    attends to all previous tokens.
    
    When --progress is enabled, tracks per-step progress including:
    - forward_step: Step number (1-indexed)
    - generation_length: Cumulative tokens generated
    - current_effective_context: Effective context length at this step
    - accumulated_flops: Total FLOPs accumulated so far (including prefill)
    """
    if tokenizer_name is None:
        tokenizer_name = model_name
    
    print(f"Using computation method: {method}")
    
    print(f"Loading tokenizer from {tokenizer_name}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    
    # Load model or config based on method
    model = None
    config = None
    
    if method == "empirical":
        print(f"Loading model from {model_name}...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        model.eval()
    else:  # analytical
        print(f"Loading config from {model_name}...")
        config = get_model_config(model_name)
        print(f"  hidden_size: {config.hidden_size}")
        print(f"  num_layers: {config.num_hidden_layers}")
        print(f"  num_attention_heads: {config.num_attention_heads}")
        print(f"  num_key_value_heads: {config.num_key_value_heads}")
    
    # Cache for FLOPs computation: (input_length, generation_length) -> flops_result
    flops_cache = {}
    
    all_example_level_stats = []
    
    files = glob.glob(str(Path(base_path) / "samples_*.jsonl"), recursive=True)
    print(f"Found {len(files)} sample files")
    
    for f in files:
        # Skip aime24_nofigures files
        if "aime24_nofigures" in Path(f).name:
            print(f"Skipping {Path(f).name} (aime24_nofigures)")
            continue
        
        eval_file = load_jsonl(f)
        dataset = get_dataset_name(Path(f).name)
        
        if first_n is not None:
            # Don't truncate gpqa if first_n >= 100
            if first_n >= 100 and "gpqa" in Path(f).name:
                pass  # Keep full dataset
            else:
                eval_file = eval_file[:first_n]
        
        print(f"Processing {dataset} ({len(eval_file)} examples)...")
        
        for example in tqdm(eval_file):
            context = example["arguments"]["gen_args_0"]["arg_0"]
            generation = example["resps"][0][0]
            
            # Compute lengths
            input_ids = tokenizer.encode(context + generation, add_special_tokens=False, return_tensors="pt")
            input_length = tokenizer.encode(context, add_special_tokens=False, return_tensors="pt").shape[1]
            generation_length = input_ids.shape[1] - input_length
            
            if generation_length == 0:
                # Skip examples with no generation
                continue
            
            # Check cache for this (input_length, generation_length) pair
            cache_key = (input_length, generation_length)
            if cache_key not in flops_cache:
                # Compute FLOPs using unified function
                flops_result = compute_flops_baseline_unified(
                    prompt_len=input_length,
                    generate_len=generation_length,
                    method=method,
                    model=model,
                    tokenizer=tokenizer,
                    config=config,
                    batch_size=1,
                )
                flops_cache[cache_key] = flops_result
            else:
                flops_result = flops_cache[cache_key]
            
            # Compute context length metrics
            full_attention = torch.arange(input_ids.shape[1]) + 1
            default_total_context_length = full_attention[input_length:].sum().item()
            
            # Build progress tracking data if enabled
            decoding_progress = None
            if progress:
                # Need config for analytical per-step FLOPs computation
                progress_config = config if config is not None else get_model_config(model_name)
                
                # Compute prefill FLOPs
                prefill_result = compute_qwen3_prefill_flops(progress_config, input_length, batch_size=1)
                accumulated_flops = prefill_result['total']
                
                decoding_progress = []
                
                for step_idx in range(generation_length):
                    # For baseline, effective context = input_length + step_idx (full causal attention)
                    eff_ctx = input_length + step_idx
                    
                    # Compute step FLOPs
                    step_result = compute_qwen3_step_flops(progress_config, query_len=1, cache_len=eff_ctx, batch_size=1)
                    accumulated_flops += step_result['total']
                    
                    decoding_progress.append({
                        "forward_step": step_idx + 1,
                        "generation_length": step_idx + 1,
                        "current_effective_context": eff_ctx,
                        "accumulated_flops": accumulated_flops,
                    })
            
            # Build example stats
            example_level_stats = {
                "dataset_name": dataset,
                "doc_id": example["doc_id"],
                "exact_match": example.get("exact_match", None),
                "input_length": input_length,
                "generation_length": generation_length,
                "total_flops": flops_result["total_flops"],
                "prefill_flops": flops_result["prefill_flops"],
                "decode_flops": flops_result["decode_flops"],
                "total_macs": flops_result.get("total_macs"),
                "params": flops_result.get("params"),
                # Context length metrics (effective = default for baseline)
                "default_total_context_length": default_total_context_length,
                "default_average_context_length": default_total_context_length / generation_length,
                "effective_total_context_length": default_total_context_length,
                "effective_average_context_length": default_total_context_length / generation_length,
                "aggregated_sparsity": 1.0,
            }
            
            # Add progress data if enabled
            if decoding_progress is not None:
                example_level_stats["decoding_progress"] = json.dumps(decoding_progress)
            
            all_example_level_stats.append(example_level_stats)
    
    # Save results
    exit_if_no_examples(all_example_level_stats, base_path)
    df = pd.DataFrame(all_example_level_stats)
    
    if first_n is not None:
        output_name = f"flops_stats-v2-{first_n}{output_suffix}.csv"
    else:
        output_name = f"flops_stats-v2{output_suffix}.csv"

    output_path = Path(base_path) / output_name
    df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"Summary ({len(df)} examples) - Method: {method}")
    print(f"{'='*60}")
    print(f"Total FLOPs (mean): {df['total_flops'].mean():.2e}")
    print(f"Prefill FLOPs (mean): {df['prefill_flops'].mean():.2e}")
    print(f"Decode FLOPs (mean): {df['decode_flops'].mean():.2e}")
    print(f"Default context length (mean): {df['default_total_context_length'].mean():.2f}")
    print(f"Cache hits: {len(all_example_level_stats) - len(flops_cache)} / {len(all_example_level_stats)}")
    print(f"{'='*60}")


@app.command()
def compute_streamllm_flops(
    base_path: str = typer.Argument(..., help="Base path containing result files"),
    model_name: str = typer.Option("weights/Qwen2.5-7B-Instruct", help="Name of model to use"),
    tokenizer_name: str = typer.Option(None, help="Name of tokenizer to use (defaults to model_name)"),
    sink_size: str = typer.Option(None, help="Number of sink tokens or 'input' (auto-detect from path if not provided)"),
    window_size: int = typer.Option(None, help="Size of sliding window (auto-detect from path if not provided)"),
    first_n: int = typer.Option(None, help="First n examples to compute stats for"),
    output_suffix: str = typer.Option("", help="Suffix to add to output filename"),
    method: str = typer.Option("analytical", help="Computation method: 'analytical' or 'empirical'"),
    progress: bool = typer.Option(False, help="Track per-step decoding progress with accumulated FLOPs"),
):
    """
    Compute FLOPs for StreamLLM models.
    
    StreamLLM uses a sparse attention pattern where each token attends to:
    1. First `sink_size` tokens (sink tokens)
    2. Last `window_size` tokens (sliding window)
    
    When --progress is enabled, tracks per-step progress including:
    - forward_step: Step number (1-indexed)
    - generation_length: Cumulative tokens generated
    - current_effective_context: Effective context length at this step
    - accumulated_flops: Total FLOPs accumulated so far (including prefill)
    """
    if tokenizer_name is None:
        tokenizer_name = model_name
    
    # Auto-detect sink_size and window_size from base path if not provided
    if sink_size is None:
        sink_match = re.search(r"sink-(\d+)", base_path)
        if sink_match:
            sink_size = sink_match.group(1)  # Keep as string initially
        else:
            # Check for "sink-input" pattern
            if "sink-input" in base_path:
                sink_size = "input"
            else:
                sink_size = "4"  # default as string
    
    # Convert sink_size to appropriate type
    if sink_size != "input":
        try:
            sink_size = int(sink_size)
        except ValueError:
            raise ValueError(f"Invalid sink_size: {sink_size}. Must be an integer or 'input'")
    
    if window_size is None:
        window_match = re.search(r"window-(\d+)", base_path)
        if window_match:
            window_size = int(window_match.group(1))
        else:
            window_size = 1024  # default
    
    print(f"StreamLLM parameters: sink_size={sink_size}, window_size={window_size}")
    print(f"Using computation method: {method}")
    
    print(f"Loading tokenizer from {tokenizer_name}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    
    # Load model or config based on method
    model = None
    config = None
    
    # Detect GPU for attention mask computation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for attention mask computation: {device}")
    
    if method == "empirical":
        print(f"Loading model from {model_name}...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        model.eval()
    else:  # analytical
        print(f"Loading config from {model_name}...")
        config = get_model_config(model_name)
        print(f"  hidden_size: {config.hidden_size}")
        print(f"  num_layers: {config.num_hidden_layers}")
        print(f"  num_attention_heads: {config.num_attention_heads}")
        print(f"  num_key_value_heads: {config.num_key_value_heads}")
    
    all_example_level_stats = []
    
    files = glob.glob(str(Path(base_path) / "samples_*.jsonl"), recursive=True)
    print(f"Found {len(files)} sample files")
    
    for f in files:
        # Skip aime24_nofigures files
        if "aime24_nofigures" in Path(f).name:
            print(f"Skipping {Path(f).name} (aime24_nofigures)")
            continue
        
        eval_file = load_jsonl(f)
        dataset = get_dataset_name(Path(f).name)
        
        if first_n is not None:
            # Don't truncate gpqa if first_n >= 100
            if first_n >= 100 and "gpqa" in Path(f).name:
                pass  # Keep full dataset
            else:
                eval_file = eval_file[:first_n]
        
        print(f"Processing {dataset} ({len(eval_file)} examples)...")
        
        for example in tqdm(eval_file):
            context = example["arguments"]["gen_args_0"]["arg_0"]
            generation = example["resps"][0][0]
            
            # Tokenize
            input_ids = tokenizer.encode(context + generation, add_special_tokens=False, return_tensors="pt")
            input_length = tokenizer.encode(context, add_special_tokens=False, return_tensors="pt").shape[1]
            generation_length = input_ids.shape[1] - input_length
            
            if generation_length == 0:
                # Skip examples with no generation
                continue
            
            # Move input_ids to GPU for faster attention mask computation
            input_ids_device = input_ids.to(device)
            
            # Create StreamLLM attention mask (on GPU if available)
            attention_mask = make_stream_attention_mask_efficient(
                input_ids_device,
                sink_size=sink_size,
                window_size=window_size,
                pad_token=tokenizer.pad_token_id,
                dtype=torch.bool,
                input_context_positions=[input_length],
            )
            
            # Compute effective context length for each decode position (vectorized on GPU)
            # attention_mask shape: [batch, num_heads, seq_len, seq_len]
            # For each decode position i, effective_ctx[i] = number of True values in attention_mask[0, 0, input_length + i, :]
            effective_context_lengths = attention_mask[0, 0, input_length:, :].sum(dim=-1).tolist()
            
            # Compute FLOPs using unified function
            flops_result = compute_flops_sparse_unified(
                prompt_len=input_length,
                effective_context_lengths=effective_context_lengths,
                method=method,
                model=model,
                tokenizer=tokenizer,
                config=config,
                batch_size=1,
            )
            
            # Compute additional metrics
            full_attention = torch.arange(input_ids.shape[1]) + 1
            default_total_context_length = full_attention[input_length:].sum().item()
            effective_total_context_length = sum(effective_context_lengths)
            
            # Build progress tracking data if enabled
            decoding_progress = None
            if progress:
                # Need config for analytical per-step FLOPs computation
                progress_config = config if config is not None else get_model_config(model_name)
                
                # Compute prefill FLOPs
                prefill_result = compute_qwen3_prefill_flops(progress_config, input_length, batch_size=1)
                accumulated_flops = prefill_result['total']
                
                decoding_progress = []
                
                for step_idx, eff_ctx in enumerate(effective_context_lengths):
                    # Compute step FLOPs
                    step_result = compute_qwen3_step_flops(progress_config, query_len=1, cache_len=eff_ctx, batch_size=1)
                    accumulated_flops += step_result['total']
                    
                    decoding_progress.append({
                        "forward_step": step_idx + 1,
                        "generation_length": step_idx + 1,
                        "current_effective_context": eff_ctx,
                        "accumulated_flops": accumulated_flops,
                    })
            
            # Build example stats
            example_level_stats = {
                "dataset_name": dataset,
                "doc_id": example["doc_id"],
                "exact_match": example.get("exact_match", None),
                "input_length": input_length,
                "generation_length": generation_length,
                "sink_size": sink_size,
                "window_size": window_size,
                "total_flops": flops_result["total_flops"],
                "prefill_flops": flops_result["prefill_flops"],
                "decode_flops": flops_result["decode_flops"],
                "total_macs": flops_result.get("total_macs"),
                "params": flops_result.get("params"),
                # Additional metrics
                "default_total_context_length": default_total_context_length,
                "default_average_context_length": default_total_context_length / generation_length,
                "effective_total_context_length": effective_total_context_length,
                "effective_average_context_length": effective_total_context_length / generation_length,
                "aggregated_sparsity": effective_total_context_length / default_total_context_length if default_total_context_length > 0 else 1.0,
            }
            
            # Add progress data if enabled
            if decoding_progress is not None:
                example_level_stats["decoding_progress"] = json.dumps(decoding_progress)
            
            all_example_level_stats.append(example_level_stats)
    
    # Save results
    exit_if_no_examples(all_example_level_stats, base_path)
    df = pd.DataFrame(all_example_level_stats)
    
    if first_n is not None:
        output_name = f"flops_stats-v2-{first_n}{output_suffix}.csv"
    else:
        output_name = f"flops_stats-v2{output_suffix}.csv"
    
    output_path = Path(base_path) / output_name
    df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"StreamLLM Summary ({len(df)} examples) - Method: {method}")
    print(f"{'='*60}")
    print(f"Sink size: {sink_size}, Window size: {window_size}")
    print(f"Total FLOPs (mean): {df['total_flops'].mean():.2e}")
    print(f"Prefill FLOPs (mean): {df['prefill_flops'].mean():.2e}")
    print(f"Decode FLOPs (mean): {df['decode_flops'].mean():.2e}")
    print(f"Effective context length (mean): {df['effective_total_context_length'].mean():.2f}")
    print(f"Default context length (mean): {df['default_total_context_length'].mean():.2f}")
    print(f"Aggregated sparsity (mean): {df['aggregated_sparsity'].mean():.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    app()
