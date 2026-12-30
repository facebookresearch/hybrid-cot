# Copyright (c) Meta Platforms, Inc. and affiliates.

from lm_eval.models.gist_fast import *
from lm_eval.models.gist import *
from lm_eval.models.monkey_patching_with_weight_modification import *
import lm_eval
import re
from tqdm import tqdm
import glob
from pathlib import Path
from transformers import AutoTokenizer
import typer
import torch
import json
import pandas as pd 


def load_json(filename):
    with open(filename) as f:
        return json.load(f)


def load_jsonl(filename):
    with open(filename) as f:
        return [json.loads(line) for line in f]


def get_gist_tokens(num_tokens: int, gist_token_base: str) -> list[str]:
    """Generate numbered gist tokens starting from 1."""
    return [gist_token_base.format(i=i + 1) for i in range(num_tokens)]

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
            f"No examples selected from {base_path}/samples_*.jsonl; check the path and "
            "--first-n. No stats CSV was written."
        )

app = typer.Typer()


@app.command()
def compute_gist_stats(
    base_path: str = typer.Argument(..., help="Base path containing result files"),
    tokenizer_name: str = typer.Option("weights/Qwen2.5-7B-Instruct", help="Name of tokenizer to use"),
    attention_pattern: str = typer.Option("cross_gist+input", help="Attention pattern"),
    first_n: int = typer.Option(None, help="First n examples to compute stats for"),
):
    """
    Compute efficiency metrics for gist results.
    """
    # Extract gist size from base path
    match = re.search(r"gz(\d+)", base_path)
    assert match is not None, "Gist size not found in base path"
    if match:
        gist_size = int(match.group(1))

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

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

    all_example_level_stats = []

    if "d-newlines" in base_path:
        delimiter = "newlines"
    elif "d-newline" in base_path:
        delimiter = "newline"
    else:
        delimiter = "sentence"

    files = glob.glob(str(Path(base_path) / "samples_*.jsonl"), recursive=True)
    for f in files:
        eval_file = load_jsonl(f)

        dataset = get_dataset_name(Path(f).name)

        # Taking at most examples for each dataset 
        if first_n is not None:
            eval_file = eval_file[:first_n]
        
        for example in tqdm(eval_file):

            example_level_stats = {
                "dataset_name": dataset,
                "doc_id": example["doc_id"],
                "exact_match": example["exact_match"],
            }

            context = example["arguments"]["gen_args_0"]["arg_0"]
            generation = example["resps"][0][0]

            input_ids = tokenizer.encode(context + generation, add_special_tokens=False, return_tensors="pt")
            input_length = tokenizer.encode(context, add_special_tokens=False, return_tensors="pt").shape[1]
            generation_length = input_ids.shape[1] - input_length
            generation_token_ids = input_ids[0, input_length:]

            attention_mask = make_multi_block_multi_gist_mask_efficient_v2(
                input_ids,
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

            attention_mask_no_math = make_multi_block_multi_gist_mask_efficient_v2(
                input_ids,
                gist_token_ids,
                tokenizer.pad_token_id,
                attention_pattern=attention_pattern,
                gist_size=gist_size,
                input_context_positions=[input_length],
                dtype=torch.bool,
                keep_math_span=False,
            )

            example_level_stats["input_length"] = input_length
            example_level_stats["generation_length"] = generation_length

            acutal_attention = attention_mask[0, 0].sum(dim=1)
            full_attention = torch.arange(input_ids.shape[1]) + 1

            effective_total_context_length = acutal_attention[input_length:].sum().item()
            default_total_context_length = full_attention[input_length:].sum().item()
            effective_average_context_length = effective_total_context_length / generation_length
            aggregated_sparsity = effective_total_context_length / default_total_context_length

            total_latent_tokens = (
                torch.logical_and(generation_token_ids >= gist_token_ids[0], generation_token_ids <= gist_token_ids[-1])
                .sum()
                .item()
            )

            example_level_stats["default_total_context_length"] = default_total_context_length
            example_level_stats["default_average_context_length"] = default_total_context_length / generation_length
            example_level_stats["effective_total_context_length"] = effective_total_context_length
            example_level_stats["effective_average_context_length"] = effective_average_context_length
            example_level_stats["aggregated_sparsity"] = aggregated_sparsity
            example_level_stats["total_forward_passes"] = generation_length
            example_level_stats["total_latent_tokens"] = total_latent_tokens
            example_level_stats["latent_token_ratio"] = total_latent_tokens / generation_length

            kept_math_tokens = (attention_mask[0, 0, -1, :] ^ attention_mask_no_math[0, 0, -1, :]).sum().item()
            example_level_stats["kept_math_tokens"] = kept_math_tokens

            all_example_level_stats.append(example_level_stats)

    exit_if_no_examples(all_example_level_stats, base_path)
    df = pd.DataFrame(all_example_level_stats)
    if first_n is not None:
        df.to_csv(f"{base_path}/flops_stats-{first_n}.csv", index=False)
    else:
        df.to_csv(f"{base_path}/flops_stats.csv", index=False)

    print("Effective total context length:", df['effective_total_context_length'].mean())
    print("Number of examples:", len(df))

@app.command()
def compute_sft_stats(
    base_path: str = typer.Argument(..., help="Base path containing result files"),
    tokenizer_name: str = typer.Option("weights/Qwen2.5-7B-Instruct", help="Name of tokenizer to use"),
    first_n: int = typer.Option(None, help="First n examples to compute stats for"),
):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    files = glob.glob(str(Path(base_path) / "samples_*.jsonl"), recursive=True)
    
    all_example_level_stats = []
    for f in files:
        eval_file = load_jsonl(f)

        dataset = get_dataset_name(Path(f).name)

        if first_n is not None:
            eval_file = eval_file[:first_n]

        for example in tqdm(eval_file):

            example_level_stats = {
                "dataset_name": dataset,
                "doc_id": example["doc_id"],
                "exact_match": example["exact_match"],
            }

            context = example["arguments"]["gen_args_0"]["arg_0"]
            generation = example["resps"][0][0]

            input_ids = tokenizer.encode(context + generation, add_special_tokens=False, return_tensors="pt")
            input_length = tokenizer.encode(context, add_special_tokens=False, return_tensors="pt").shape[1]
            generation_length = input_ids.shape[1] - input_length
            generation_token_ids = input_ids[0, input_length:]

            full_attention = torch.arange(input_ids.shape[1]) + 1

            effective_total_context_length = default_total_context_length = full_attention[input_length:].sum().item()


            example_level_stats["default_total_context_length"] = default_total_context_length
            example_level_stats["default_average_context_length"] = default_total_context_length / generation_length
            example_level_stats["effective_total_context_length"] = effective_total_context_length
            example_level_stats["effective_average_context_length"] = effective_total_context_length / generation_length
            example_level_stats["aggregated_sparsity"] = 1
            example_level_stats["total_forward_passes"] = generation_length
            example_level_stats["total_latent_tokens"] = 0
            example_level_stats["latent_token_ratio"] = 0
            example_level_stats["kept_math_tokens"] = 0

            all_example_level_stats.append(example_level_stats)

    exit_if_no_examples(all_example_level_stats, base_path)
    df = pd.DataFrame(all_example_level_stats)
    if first_n is not None:
        df.to_csv(f"{base_path}/flops_stats-{first_n}.csv", index=False)
    else:
        df.to_csv(f"{base_path}/flops_stats.csv", index=False)

    print("Effective total context length:", df['effective_total_context_length'].mean())
    print("Number of examples:", len(df))

if __name__ == "__main__":
    app()