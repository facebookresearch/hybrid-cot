# Copyright (c) Meta Platforms, Inc. and affiliates.

import copy
import types
import re
import os
import itertools
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple, Union

import nltk
import torch.nn.functional as F
import transformers
from transformers.generation.utils import *
from transformers import LogitsProcessor
from transformers.generation.logits_process import (
    RepetitionPenaltyLogitsProcessor,
    NoRepeatNGramLogitsProcessor,
    TemperatureLogitsWarper,
    LogitsProcessorList,
)

from lm_eval import utils
from lm_eval.api.instance import Instance
from lm_eval.api.model import TemplateLM
from lm_eval.api.registry import register_model
from lm_eval.models.utils import (
    Collator,
    clear_torch_cache,
    configure_pad_token,
    get_dtype,
    pad_and_concat,
    stop_sequences_criteria,
)
from lm_eval.models.huggingface import HFLM
from lm_eval.models.gist import (
    GISTLM,
    make_multi_block_multi_gist_mask_efficient,
    make_multi_block_multi_gist_mask_inference,
    GistTokenProcessor,
    GistRepetitionPenaltyLogitsProcessor,
    BEGIN_GIST_TOKEN,
    END_GIST_TOKEN,
)


def dprint(*args, **kwargs):
    if os.environ.get("DEBUG", "0") == "1":
        print(*args, **kwargs)

@torch.no_grad()
def reduce_cache(past_key_values, start: int, end: int):
    assert end <= past_key_values._seen_tokens
    assert past_key_values._seen_tokens == past_key_values.key_cache[0].shape[2]

    # 1. reduce the value of seen_tokens
    past_key_values._seen_tokens -= end - start

    # 2. reduce the key_cache and value_cache
    bsz, n_head, q_length, head_dim = past_key_values.key_cache[0].shape
    new_q_length = q_length - (end - start)
    assert past_key_values._seen_tokens == new_q_length
    for layer_id in range(len(past_key_values.key_cache)):
        if new_q_length > end:
            # overlap
            # start:end
            for i in range(new_q_length - start):
                past_key_values.key_cache[layer_id][:, :, start + i, :] = past_key_values.key_cache[layer_id][:, :, end + i, :]
                past_key_values.value_cache[layer_id][:, :, start + i, :] = past_key_values.value_cache[layer_id][
                    :, :, end + i, :
                ]
        else:
            past_key_values.key_cache[layer_id][:, :, start:new_q_length, :] = past_key_values.key_cache[layer_id][
                :, :, end:, :
            ]
            past_key_values.value_cache[layer_id][:, :, start:new_q_length, :] = past_key_values.value_cache[layer_id][
                :, :, end:, :
            ]

        past_key_values.key_cache[layer_id] = past_key_values.key_cache[layer_id][:, :, 0:new_q_length, :]
        past_key_values.value_cache[layer_id] = past_key_values.value_cache[layer_id][:, :, 0:new_q_length, :]
    return past_key_values


def obtain_gist_intervals(
    original_ids: torch.Tensor,
    gist_token_ids: List[int],
    initial_position: Optional[int] = None,
):
    gist_starting_point = torch.where(original_ids == gist_token_ids[0])[1].cpu().tolist()
    gist_ending_point = (torch.where(original_ids == gist_token_ids[-1])[1].cpu() + 1).tolist()
    assert len(gist_starting_point) == len(gist_ending_point)

    # Make sure the starting and ending points are not overlapping
    for i in range(len(gist_starting_point)):
        assert gist_starting_point[i] < gist_ending_point[i]
    for i in range(len(gist_starting_point) - 1):
        assert gist_ending_point[i] < gist_starting_point[i + 1]

    # If the initial position is not provided, we use the first position
    if initial_position is None:
        first_position = 0
    else:
        first_position = initial_position

    # Additional check: the first position should be before the first gist starting point
    assert 0 <= first_position < gist_starting_point[0]

    gist_intervals = list(zip([first_position] + gist_ending_point, gist_starting_point))
    return gist_intervals


def obtain_math_content_intervals(
    original_ids: torch.Tensor,
    math_start_token: int,
    math_end_token: int,
):
    math_starting_point = torch.where(original_ids == math_start_token)[1].cpu().tolist()
    math_ending_point = torch.where(original_ids == math_end_token)[1].cpu().tolist()

    # Ensure we have matching pairs and they are non-overlapping
    min_len = min(len(math_starting_point), len(math_ending_point))
    math_intervals = []

    for i in range(min_len):
        start = math_starting_point[i]
        end = math_ending_point[i]
        if start < end:
            math_intervals.append((start, end))

    # Sort intervals by start position and ensure non-overlapping
    math_intervals.sort()
    non_overlapping_intervals = []

    for start, end in math_intervals:
        if not non_overlapping_intervals or start >= non_overlapping_intervals[-1][1]:
            non_overlapping_intervals.append((start, end))

    if abs(len(math_starting_point) - len(math_ending_point)) not in [0, 1]:
        warnings.warn(
            f"The number of math start and end tokens are not the same: {len(math_starting_point)} and {len(math_ending_point)}"
        )

    return [(start + 1, end) for start, end in non_overlapping_intervals]


def cut_gist_spans_by_math_spans(gist_spans, math_intervals):
    result = []

    for start, end in gist_spans:
        # Find math intervals inside this gist span
        math_inside = [(m_start, m_end) for m_start, m_end in math_intervals if m_start >= start and m_end <= end]

        if not math_inside:
            # No math intervals inside, keep the original span
            result.append((start, end))
        else:
            # Cut the span based on math intervals
            current_pos = start
            for m_start, m_end in math_inside:
                if current_pos < m_start:
                    result.append((current_pos, m_start))
                current_pos = m_end

            # Add the final segment if there's remaining text
            if current_pos < end:
                result.append((current_pos, end))

    return result


def make_semi_causal_multi_block_multi_gist_mask_inference(
    inputs: torch.Tensor,
    gist_token_ids: list[int],
    pad_token: Optional[int] = None,
    begin_gist_token_id: Optional[int] = None,
    attention_pattern: Optional[str] = "gist",
    gist_size: Optional[int] = 1,
    input_context_positions: Optional[List[int]] = None,
    dtype=torch.int64,
    semi_causal_mode = False,
) -> torch.Tensor:
    if len(attention_pattern.split("+")) > 1:
        attention_pattern, modifier = attention_pattern.split("+")
        assert modifier in ["sink", "input"], "Modifier must be one of 'sink' or 'input'"
    else:
        modifier = None

    if modifier == "input":
        assert input_context_positions is not None, "Input context position must be provided"

    device = inputs.device
    batch_size, seq_len = inputs.shape

    # Start with causal mask for last token
    mask = torch.ones((batch_size, 1, 1, seq_len), dtype=torch.bool, device=device)

    # Find gist positions for all sequences at once
    # We assume all the gist tokens are consecutive in terms of token ids
    min_gist_token_id = min(gist_token_ids)
    max_gist_token_id = max(gist_token_ids)
    assert max_gist_token_id - min_gist_token_id + 1 == len(gist_token_ids)

    gist_mask = (inputs >= min_gist_token_id) & (inputs <= max_gist_token_id)

    for batch_index in range(batch_size):
        seq = inputs[batch_index]
        gist_positions = gist_mask[batch_index].nonzero().squeeze(-1)
        last_token_pos = seq_len - 1

        if len(gist_positions) == 0:
            continue

        # Step 0: Group consecutive gist tokens into blocks
        gist_blocks = []
        assert gist_size > 0
        for i in range(0, len(gist_positions), gist_size):
            # Handle incomplete blocks at the end
            end_index = min(i + gist_size, len(gist_positions))
            gist_block = gist_positions[i:end_index]
            gist_blocks.append(gist_block)

        # Gist token only encodes the current context
        if seq[last_token_pos] in gist_token_ids:
            if len(gist_blocks) > 1:
                mask[batch_index, 0, 0, : gist_blocks[-2][-1] + 1] = 0
                if semi_causal_mode:
                    # Determine the i-th gist step it is in
                    gist_step_index = gist_token_ids.index(seq[last_token_pos])

                    # In this case, we only add back a slice of gist positions
                    # print(gist_blocks)
                    gist_position_subset = torch.cat([
                        gist_block[:gist_step_index+1] for gist_block in gist_blocks
                    ])
                    mask[batch_index, 0, 0, gist_position_subset] = 1
                else:
                    if attention_pattern == "cross_gist": 
                        # In this case, the gist can also see previous gists
                        mask[batch_index, 0, 0, gist_positions] = 1
        else: 
            current_block_start = gist_blocks[-1][0] + 1
            if attention_pattern == "m1":
                mask[batch_index, 0, 0, :current_block_start] = 0
            else:
                # Otherwise we need to remove the gist block and add back gist dependencies
                prev_positions = torch.arange(current_block_start, device=device)
                non_gist_prev = ~gist_mask[batch_index, :current_block_start]
                mask[batch_index, 0, 0, prev_positions[non_gist_prev]] = 0

        if modifier == "sink":
            mask[batch_index, 0, 0, 0] = 1
        elif modifier == "input":
            mask[batch_index, 0, 0, :input_context_positions[batch_index]] = 1

    # Handle padding
    if pad_token is not None:
        pad_mask = (inputs != pad_token).unsqueeze(1).unsqueeze(1)
        mask = mask & pad_mask

    # Convert dtype
    if dtype == torch.bool:
        return mask
    elif dtype == torch.float32 or dtype == torch.float16 or dtype == torch.bfloat16:
        min_dtype = torch.finfo(dtype).min
        return torch.where(mask, 0.0, min_dtype)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")


def make_multi_block_multi_gist_mask_efficient_v2(
    inputs: torch.Tensor,
    gist_token_ids: list[int],
    pad_token: Optional[int] = None,
    attention_pattern: Optional[str] = "gist",
    gist_size: Optional[int] = 1,
    input_context_positions: Optional[List[int]] = None,
    keep_math_span: bool = False,
    math_start_token: Optional[int] = None,
    math_end_token: Optional[int] = None,
    dtype=torch.int64,
) -> torch.Tensor:
    """Enhanced version of make_multi_block_multi_gist_mask_efficient with math span support.

    Different from make_multi_block_gist_mask_efficient,
    this function can handle multiple numbered gist tokens in a single block.
    Now supports numbered gist tokens (<|gist-1|>, <|gist-2|>, etc.).

    New features:
    - Math span preservation: allows future blocks to attend to math content between
      paired math_start_token and math_end_token markers

    Args:
        inputs: tensor of shape (batch_size, seq_len)
        gist_token_ids: list of gist token IDs
        pad_token: if supplied, mask out where inputs == pad_token
        attention_pattern: attention pattern ("gist", "cross_gist", etc.)
        gist_size: number of consecutive gist tokens to treat as a single block
        input_context_positions: positions marking end of input context
        keep_math_span: whether to preserve attention to math spans
        math_start_token: token ID marking start of math expressions
        math_end_token: token ID marking end of math expressions
        dtype: the dtype of the mask

    Returns:
        The final mask of shape (batch_size, 1, seq_len, seq_len)
    """
    device = inputs.device
    batch_size, seq_len = inputs.shape

    if len(attention_pattern.split("+")) > 1:
        attention_pattern, modifier = attention_pattern.split("+")
        assert modifier in ["sink", "input"], "Modifier must be one of 'sink' or 'input'"
    else:
        modifier = None

    if modifier == "input":
        assert input_context_positions is not None, "Input context position must be provided"

    if keep_math_span:
        assert (
            math_start_token is not None and math_end_token is not None
        ), "Math start and end tokens must be provided when keep_math_span=True"

    # Firstly create a dummy causal mask
    mask = torch.full((seq_len, seq_len), 0, dtype=torch.bool, device=device)
    mask_cond = torch.arange(mask.size(-1), device=device)
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 1)
    mask = mask[None, None, :, :].expand(batch_size, 1, seq_len, seq_len)

    # Create math span mask if requested
    math_span_mask = None
    if keep_math_span:
        math_span_mask = torch.zeros((batch_size, 1, seq_len, seq_len), dtype=torch.bool, device=device)

    # Then modify the casual mask for the gist tokens
    for batch_index in range(batch_size):
        seq = inputs[batch_index]

        # Find all gist token positions (any of the numbered gist tokens)
        gist_positions = []
        for gist_id in gist_token_ids:
            positions = (seq == gist_id).nonzero().squeeze(-1).tolist()
            gist_positions.extend(positions)

        # Sort positions to maintain order
        gist_positions = sorted(gist_positions)

        if len(gist_positions) == 0:
            continue

        # Step 0: Group consecutive gist tokens into blocks
        gist_blocks = []
        assert gist_size > 0

        for i in range(0, len(gist_positions), gist_size):
            block = gist_positions[i : i + gist_size]
            gist_blocks.append(block)

        # Make sure the gist tokens are consecutive for all blocks except the last one
        for j, block in enumerate(gist_blocks[:-1]):  # All blocks except the last one
            assert len(block) == gist_size, f"Block {j} should have {gist_size} tokens, but has {len(block)}"
            assert block[-1] == block[0] + gist_size - 1, f"Gist tokens in block {j} {block} are not consecutive"

        # Handle math spans if requested
        math_spans = []
        if keep_math_span:
            # Find paired math start and end tokens
            start_positions = (seq == math_start_token).nonzero().squeeze(-1).tolist()
            end_positions = (seq == math_end_token).nonzero().squeeze(-1).tolist()

            # Pair up start and end tokens
            start_idx = 0
            end_idx = 0
            while start_idx < len(start_positions) and end_idx < len(end_positions):
                start_pos = start_positions[start_idx]
                # Find the next end position after this start
                while end_idx < len(end_positions) and end_positions[end_idx] <= start_pos:
                    end_idx += 1

                if end_idx < len(end_positions):
                    end_pos = end_positions[end_idx]
                    # Store span (excluding start and end tokens themselves)
                    if start_pos + 1 < end_pos:
                        math_spans.append((start_pos + 1, end_pos))
                    end_idx += 1
                start_idx += 1

            # Create math span mask: allow future tokens to attend to math spans
            for span_start, span_end in math_spans:
                # All positions after the span can attend to the span content
                math_span_mask[batch_index, 0, span_end:, span_start:span_end] = 1

            # Apply lower triangle constraint to math span mask
            math_span_mask[batch_index, 0] = torch.tril(math_span_mask[batch_index, 0], diagonal=0)

        # Step 1: Remove the gist block
        for start_block, end_block in zip(gist_blocks, gist_blocks[1:] + [(seq_len,)]):
            start_position = start_block[-1]
            end_position = end_block[-1]
            mask[
                batch_index,
                0,
                start_position + 1 : end_position + 1,
                : start_position + 1,
            ] = 0

        # Legacy patterns
        if attention_pattern == "m1":
            warnings.warn("The m1 pattern is deprecated and won't have effect.")

        # Step 2: Add back the text to gist dependencies
        for gist_block in gist_blocks:
            gist_pos = gist_block[0]
            block_size = len(gist_block)
            mask[batch_index, 0, gist_pos:, gist_pos : gist_pos + block_size] = 1

        if attention_pattern == "gist":
            # Step 3: Remove the cross gist dependencies
            for start_block, end_block in zip(gist_blocks[:-1], gist_blocks[1:]):
                cur_gist_pos = end_block[0]
                prev_gist_pos = start_block[0]
                mask[
                    batch_index,
                    0,
                    cur_gist_pos : cur_gist_pos + gist_size,
                    : prev_gist_pos + gist_size,
                ] = 0

        # Base case for debugging
        # if len(gist_positions) == 1:
        #     mask[batch_index, 0, gist_positions[0]:, :gist_positions[0]] = 0

        mask = torch.tril(mask, diagonal=0)

        if modifier == "sink":
            mask[batch_index, 0, :, 0] = 1
        elif modifier == "input":
            # Incorrect
            # mask[batch_index, 0, :, :input_context_positions[batch_index]] = 1
            # correct
            mask[batch_index, 0, input_context_positions[batch_index] :, : input_context_positions[batch_index]] = 1

    # Union with math span mask if created
    if keep_math_span and math_span_mask is not None:
        mask = mask | math_span_mask

    if pad_token is not None:
        pad_mask = (inputs != pad_token).unsqueeze(1).unsqueeze(1)
        mask = mask & pad_mask

    final_mask = mask

    if dtype == torch.bool:
        return final_mask
    elif dtype == torch.float32:
        min_dtype = torch.finfo(dtype).min
        return torch.where(final_mask, 0.0, min_dtype)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")


def make_semi_causal_multi_block_multi_gist_mask_inference_v2(
    inputs: torch.Tensor,
    gist_token_ids: list[int],
    pad_token: Optional[int] = None,
    begin_gist_token_id: Optional[int] = None,
    attention_pattern: Optional[str] = "gist",
    gist_size: Optional[int] = 1,
    input_context_positions: Optional[List[int]] = None,
    keep_math_span: bool = False,
    math_start_token: Optional[int] = None,
    math_end_token: Optional[int] = None,
    dtype=torch.int64,
    semi_causal_mode=False,
) -> torch.Tensor:

    device = inputs.device
    batch_size, seq_len = inputs.shape
    if len(attention_pattern.split("+")) > 1:
        attention_pattern, modifier = attention_pattern.split("+")
        assert modifier in ["sink", "input"], "Modifier must be one of 'sink' or 'input'"
    else:
        modifier = None

    if modifier == "input":
        assert input_context_positions is not None, "Input context position must be provided"

    if keep_math_span:
        assert (
            math_start_token is not None and math_end_token is not None
        ), "Math start and end tokens must be provided when keep_math_span=True"

    # Start with causal mask for last token
    mask = torch.ones((batch_size, 1, 1, seq_len), dtype=torch.bool, device=device)

    # Find gist positions for all sequences at once
    # We assume all the gist tokens are consecutive in terms of token ids
    min_gist_token_id = min(gist_token_ids)
    max_gist_token_id = max(gist_token_ids)
    assert max_gist_token_id - min_gist_token_id + 1 == len(gist_token_ids)

    gist_mask = (inputs >= min_gist_token_id) & (inputs <= max_gist_token_id)

    math_span_mask = None
    if keep_math_span:
        math_span_mask = torch.zeros((batch_size, 1, 1, seq_len), dtype=torch.bool, device=device)
    for batch_index in range(batch_size):
        seq = inputs[batch_index]
        gist_positions = gist_mask[batch_index].nonzero().squeeze(-1)
        last_token_pos = seq_len - 1

        if len(gist_positions) == 0:
            continue

        # Handle math spans if requested
        math_spans = []
        if keep_math_span:
            # Find paired math start and end tokens
            start_positions = (seq == math_start_token).nonzero().squeeze(-1).tolist()
            end_positions = (seq == math_end_token).nonzero().squeeze(-1).tolist()

            # Pair up start and end tokens
            start_idx = 0
            end_idx = 0
            while start_idx < len(start_positions) and end_idx < len(end_positions):
                start_pos = start_positions[start_idx]
                # Find the next end position after this start
                while end_idx < len(end_positions) and end_positions[end_idx] <= start_pos:
                    end_idx += 1

                if end_idx < len(end_positions):
                    end_pos = end_positions[end_idx]
                    # Store span (excluding start and end tokens themselves)
                    if start_pos + 1 < end_pos:
                        math_spans.append((start_pos + 1, end_pos))
                    end_idx += 1
                start_idx += 1

            # Create math span mask: allow future tokens to attend to math spans
            for span_start, span_end in math_spans:
                # All positions after the span can attend to the span content
                math_span_mask[batch_index, 0, 0, span_start:span_end] = 1

        # Step 0: Group consecutive gist tokens into blocks
        gist_blocks = []
        assert gist_size > 0
        for i in range(0, len(gist_positions), gist_size):
            # Handle incomplete blocks at the end
            end_index = min(i + gist_size, len(gist_positions))
            gist_block = gist_positions[i:end_index]
            gist_blocks.append(gist_block)

        # Gist token only encodes the current context
        if seq[last_token_pos] in gist_token_ids:
            if len(gist_blocks) > 1:
                mask[batch_index, 0, 0, : gist_blocks[-2][-1] + 1] = 0
                if semi_causal_mode:
                    # Determine the i-th gist step it is in
                    gist_step_index = gist_token_ids.index(seq[last_token_pos])

                    # In this case, we only add back a slice of gist positions
                    # print(gist_blocks)
                    gist_position_subset = torch.cat([gist_block[: gist_step_index + 1] for gist_block in gist_blocks])
                    mask[batch_index, 0, 0, gist_position_subset] = 1
                else:
                    if attention_pattern == "cross_gist":
                        # In this case, the gist can also see previous gists
                        mask[batch_index, 0, 0, gist_positions] = 1
        else:
            current_block_start = gist_blocks[-1][0] + 1
            if attention_pattern == "m1":
                mask[batch_index, 0, 0, :current_block_start] = 0
            else:
                # Otherwise we need to remove the gist block and add back gist dependencies
                prev_positions = torch.arange(current_block_start, device=device)
                non_gist_prev = ~gist_mask[batch_index, :current_block_start]
                mask[batch_index, 0, 0, prev_positions[non_gist_prev]] = 0

        if modifier == "sink":
            mask[batch_index, 0, 0, 0] = 1
        elif modifier == "input":
            mask[batch_index, 0, 0, : input_context_positions[batch_index]] = 1

    if math_span_mask is not None:
        mask = mask | math_span_mask

    # Handle padding
    if pad_token is not None:
        pad_mask = (inputs != pad_token).unsqueeze(1).unsqueeze(1)
        mask = mask & pad_mask

    # Convert dtype
    if dtype == torch.bool:
        return mask
    elif dtype == torch.float32 or dtype == torch.float16 or dtype == torch.bfloat16:
        min_dtype = torch.finfo(dtype).min
        return torch.where(mask, 0.0, min_dtype)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")


def create_gist_position_ids_v1_impl2(
    context: torch.Tensor,
    gist_token_ids: list[int],
    attention_pattern: str,
    gist_size: int,
    input_context_positions: Optional[List[int]] = None,
    pad_token: Optional[int] = None,
): 
    if len(attention_pattern.split("+")) > 1:
        _attention_pattern, modifier = attention_pattern.split("+")
        assert modifier in ["sink", "input"], "Modifier must be one of 'sink' or 'input'"
    else:
        modifier = None
        
    device = context.device
    batch_size, seq_len = context.shape

    position_ids = [] 

    for batch_index in range(batch_size):
        seq = context[batch_index]
        
        padding_offset = 0 
        pad_mask = None 
        if pad_token is not None:
            pad_mask = (seq == pad_token)
            non_pad_indices = torch.where(~pad_mask)[0]
            if len(non_pad_indices) > 0:
                # The first non-pad token is not at the beginning of the sequence
                # meaning it's left padding 
                # as a result we need to consider a padding offset 
                padding_offset = non_pad_indices[0].item()

        # Find all gist token positions (any of the numbered gist tokens)
        gist_positions = []
        for gist_id in gist_token_ids:
            positions = (seq == gist_id).nonzero().squeeze(-1).tolist()
            gist_positions.extend(positions)

        gist_positions = sorted(gist_positions)

        if len(gist_positions) == 0:
            seq_position_ids = torch.arange(seq_len, device=device)
            if padding_offset > 0:
                seq_position_ids = seq_position_ids - padding_offset
                seq_position_ids[:padding_offset] = 0 
            position_ids.append(seq_position_ids.unsqueeze(0))
            continue

        # Step 0: Group consecutive gist tokens into blocks
        gist_blocks = []
        assert gist_size > 0

        for i in range(0, len(gist_positions), gist_size):
            block = gist_positions[i : i + gist_size]
            gist_blocks.append(block)

        # Make sure the gist tokens are consecutive for all blocks except the last one
        for j, block in enumerate(gist_blocks[:-1]):  # All blocks except the last one
            assert len(block) == gist_size, f"Block {j} should have {gist_size} tokens, but has {len(block)}"
            assert (block[-1] == block[0] + gist_size - 1), f"Gist tokens in block {j} {block} are not consecutive"

        # Create the position_ids based on the attention pattern logic
        pos_ids = torch.arange(seq_len, dtype=torch.long, device=device) 
        mod_ids = torch.zeros(seq_len, dtype=torch.long, device=device)
        
        # create block spans 
        assert gist_blocks[0][0] > 0, "Gist tokens should not be at the beginning of the sequence"

        gist_spans = [(min(block), max(block)+1) for block in gist_blocks]
        gist_indices = list(itertools.chain(*gist_spans))
        block_spans = [(start, end) for start, end in zip([0]+gist_indices, gist_indices+[seq_len])]

        if modifier == "input":
            last_gist_end_position = input_context_positions[batch_index]
        elif modifier == "sink":
            last_gist_end_position = 1 
        else:
            last_gist_end_position = 0

        prev_span = block_spans[0]
        prev_offset = 0
        mod_ids[prev_span[0]:prev_span[1]] = padding_offset
        # We don't need to anything for the first block 
        for i, span in enumerate(block_spans[1:], start=1):
            
            if i % 2 == 1: 
                assert span in gist_spans, "Odd number must be a gist span"

            if i % 2 == 1:
                offset = prev_span[1] - last_gist_end_position + prev_offset
                # print(i, span, offset)
                mod_ids[span[0]:span[1]] = offset
                last_gist_end_position = span[1]
                prev_offset = offset 
            else:
                # print(i, span, prev_offset)
                mod_ids[span[0]:span[1]] = prev_offset
                prev_span = span

            prev_span = span

            seq_position_ids = pos_ids - mod_ids

        if pad_mask is not None:
            seq_position_ids[pad_mask] = 0 
        position_ids.append(seq_position_ids.unsqueeze(0))

    return torch.cat(position_ids, dim=0)


@torch.no_grad()
def fast_gist_generate(
    model,
    tokenizer,
    input_ids,
    attention_pattern,
    gist_size,
    max_new_tokens,
    gist_token_ids,
    temperature=1.0,
    repetition_penalty=1.0,
    no_repeat_ngram_size=0,
    return_dict_in_generate=False,
    output_logits=False,
    output_scores=False,
):
    """
    Generate text using GIST attention pattern with efficient KV cache management.

    Args:
        model: The language model
        tokenizer: The tokenizer
        input_ids: Tokenized input tensor of shape (batch_size, seq_len)
        attention_pattern: String pattern (e.g., "sink_gist", "input_gist") to determine behavior
        gist_size: Size of the gist tokens
        max_new_tokens: Maximum number of tokens to generate
        gist_token_ids: List of gist token IDs
        temperature: Temperature for sampling (1.0 = no change, < 1.0 = more deterministic, > 1.0 = more random)
        repetition_penalty: Penalty for repeating tokens (1.0 = no penalty, > 1.0 = penalty)
        no_repeat_ngram_size: Size of ngrams that cannot be repeated (0 = no restriction)
        return_dict_in_generate: Whether to return a dict with generation outputs
        output_logits: Whether to output logits for each generation step
        output_scores: Whether to output scores for each generation step

    Returns:
        If return_dict_in_generate=True:
            dict with keys: sequences, scores (if output_scores), logits (if output_logits)
        Else:
            generated_ids: Tensor of generated token IDs
            scores: List of logits for each generation step (if output_scores)
    """
    # Ensure input_ids is on the right device and has the right shape
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    input_ids = input_ids.to(model.device)

    current_input_length = [input_ids.size(1)] * input_ids.size(0)

    torch.cuda.empty_cache()
    scores = []
    logits = []
    removed_gist_intervals = set()
    gist_removal_offset = 0
    generated_ids = None

    if "sink" in attention_pattern:
        cache_removal_initial_position = 1
    elif "input" in attention_pattern:
        cache_removal_initial_position = current_input_length[0]
    else:
        raise ValueError(f"Invalid attention pattern: {attention_pattern}")

    # Initialize logits processors
    logits_processors = LogitsProcessorList()

    if temperature != 0.0:
        logits_processors.append(TemperatureLogitsWarper(temperature))

    if repetition_penalty != 1.0:
        logits_processors.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))

    if no_repeat_ngram_size > 0:
        logits_processors.append(NoRepeatNGramLogitsProcessor(no_repeat_ngram_size))

    # Main generation loop

    # 1. Initialize model inputs and attention mask
    original_ids = input_ids.clone()

    # 2. Instantiate DynamicCache
    past_key_values = DynamicCache()

    # 3. Generation loop
    for generation_step in range(max_new_tokens):
        # if generation_step > 0:
        #     print(
        #         past_key_values.key_cache[0].shape,
        #         past_key_values.value_cache[0].shape,
        #         attention_mask.shape,
        #     )
        #     # print(attention_mask.shape)
        #     # print(generated_ids)
        #     pass

        # 4. Create the attention mask for the next token
        if generation_step == 0:
            attention_mask = (
                make_multi_block_multi_gist_mask_efficient(
                    input_ids,
                    gist_token_ids,
                    tokenizer.pad_token_id,
                    attention_pattern=attention_pattern,
                    gist_size=gist_size,
                    input_context_positions=current_input_length,
                    dtype=torch.float32,
                )
                .to(model.device)
                .type(model.dtype)
            )
        else:
            attention_mask = (
                make_multi_block_multi_gist_mask_inference(
                    original_ids,
                    gist_token_ids,
                    tokenizer.pad_token_id,
                    attention_pattern=attention_pattern,
                    gist_size=gist_size,
                    input_context_positions=current_input_length,
                    dtype=torch.float32,
                )
                .to(model.device)
                .type(model.dtype)
            )
            # However, after the kvcache removal, we also need to cut the attention mask as well
            # Since attention mask is created every time, we can simply cut it every time
            # TODO This might not be the most efficient way,
            attention_mask_filter = torch.ones(attention_mask.shape[-1], dtype=torch.bool, device=attention_mask.device)
            for start, end in removed_gist_intervals:
                attention_mask_filter[start:end] = False
            attention_mask = attention_mask[:, :, :, attention_mask_filter]

        # 5. Forward pass with KV cache
        if generation_step == 0:
            # This is a prefill pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
        else:
            # This is a generation pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=torch.arange(
                    original_ids.size(1) - 1,
                    original_ids.size(1),
                    device=original_ids.device,
                ).unsqueeze(0),
                use_cache=True,
            )

        # 6. Get the next token
        next_token_logits = outputs.logits[:, -1, :]

        # Store original logits if requested
        if output_logits:
            logits.append(next_token_logits.clone())

        # Apply logits processors
        if len(logits_processors) > 0:
            input_ids_for_processors = original_ids.to(dtype=torch.long)
            next_token_logits = logits_processors(input_ids_for_processors, next_token_logits)

        # Sample next token
        if temperature == 0.0:
            # Deterministic generation
            next_token_id = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
        else:
            # Sampling
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token_id = torch.multinomial(probs, num_samples=1)

        # Store scores if requested
        if output_scores:
            scores.append(next_token_logits)

        # 7. The `past_key_values` are automatically updated by the model
        past_key_values = outputs.past_key_values

        # 8. Append the new token to the generated sequence
        if generated_ids is None:
            generated_ids = next_token_id
        else:
            generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)

        # Tracks the generation length as well
        original_ids = torch.cat([original_ids, next_token_id], dim=-1)

        # 9. Reduce the cache if needed:
        # If and only if the previous token is the last gist token:
        #
        # Consider the following cases:
        #
        # CASE 1: When the next token is the first gist token
        #         In this case, we still use the full attention
        #
        # CASE 2: When the next token is the last gist token
        #         Still, we are in the gist attention mode
        #
        # CASE 3: When the input token is the last gist token
        #         Still, we are in the gist attention mode;
        #         But, it's the last step of the gist attention mode and we can remove the context
        #         from the cache for the next step generation

        if generation_step == 0:
            # Check if both the first and last gist token are in the input_ids
            has_first_gist_in_input = torch.any(torch.isin(input_ids[0], gist_token_ids[0]))
            has_last_gist_in_input = torch.any(torch.isin(input_ids[0], gist_token_ids[-1]))
            has_gist_in_input = has_first_gist_in_input and has_last_gist_in_input

        if original_ids.size(1) > 1 and (
            input_ids[0, -1] == gist_token_ids[-1] or (generation_step == 0 and has_gist_in_input)
        ):

            gist_intervals = obtain_gist_intervals(
                original_ids,
                gist_token_ids,
                cache_removal_initial_position,
            )
            gist_intervals_to_remove = [ele for ele in gist_intervals if ele not in removed_gist_intervals]

            # We need to remove from the back
            for start, end in gist_intervals_to_remove:
                relative_start, relative_end = (
                    start - gist_removal_offset,
                    end - gist_removal_offset,
                )
                past_key_values = reduce_cache(past_key_values, relative_start, relative_end)
                # print(past_key_values.key_cache[0].shape, past_key_values.value_cache[0].shape)
                removed_gist_intervals.add((start, end))

                # We need to update the last removed gist interval after all the previous steps
                gist_removal_offset += end - start

        # 10. Update input_ids and attention_mask for the next iteration
        input_ids = next_token_id

        # 11. Stop if EOS token is generated
        if next_token_id.item() == tokenizer.eos_token_id:
            break

    torch.cuda.empty_cache()

    # Return the results based on configuration
    if return_dict_in_generate:
        result = GenerateDecoderOnlyOutput(
            sequences=original_ids,
            scores=scores if output_scores else None,
            logits=logits if output_logits else None,
        )
        return result
    else:
        if output_scores:
            return original_ids, scores
        else:
            return original_ids


@torch.no_grad()
def fast_gist_generate_with_manual_insert_gist_tokens(
    model,
    tokenizer,
    input_ids,
    attention_pattern,
    gist_size,
    gist_token_ids,
    begin_gist_token_id,
    end_gist_token_id,
    max_new_tokens=None,
    max_length=None,
    temperature=1.0,
    repetition_penalty=1.0,
    no_repeat_ngram_size=0,
    return_dict_in_generate=False,
    output_logits=False,
    output_scores=False,
    customize_position_ids=False,
    remove_intermediate_kvcache=True,
    keep_math_span=False,
    math_start_token=None,
    math_end_token=None,
):
    """
    Generate text using GIST attention pattern with efficient KV cache management.

    Args:
        model: The language model
        tokenizer: The tokenizer
        input_ids: Tokenized input tensor of shape (batch_size, seq_len)
        attention_pattern: String pattern (e.g., "sink_gist", "input_gist") to determine behavior
        gist_size: Size of the gist tokens
        max_new_tokens: Maximum number of tokens to generate
        gist_token_ids: List of gist token IDs
        temperature: Temperature for sampling (1.0 = no change, < 1.0 = more deterministic, > 1.0 = more random)
        repetition_penalty: Penalty for repeating tokens (1.0 = no penalty, > 1.0 = penalty)
        no_repeat_ngram_size: Size of ngrams that cannot be repeated (0 = no restriction)
        return_dict_in_generate: Whether to return a dict with generation outputs
        output_logits: Whether to output logits for each generation step
        output_scores: Whether to output scores for each generation step

    Returns:
        If return_dict_in_generate=True:
            dict with keys: sequences, scores (if output_scores), logits (if output_logits)
        Else:
            generated_ids: Tensor of generated token IDs
            scores: List of logits for each generation step (if output_scores)
    """
    # Ensure input_ids is on the right device and has the right shape
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    input_ids = input_ids.to(model.device)

    if max_new_tokens is None and max_length is None:
        raise ValueError("Either max_new_tokens or max_length must be provided")

    if max_new_tokens is not None:
        max_length = max_new_tokens + input_ids.shape[-1]
    else:
        max_new_tokens = max_length - input_ids.shape[-1]

    gist_token_tensor = torch.tensor(gist_token_ids).unsqueeze(0).to(model.device)

    current_input_length = [input_ids.size(1)] * input_ids.size(0)

    torch.cuda.empty_cache()
    scores = []
    logits = []
    removed_gist_intervals = set()
    encountered_gist_intervals = set()
    encountered_math_intervals = set()
    gist_removal_offset = 0
    generated_ids = None

    if "sink" in attention_pattern:
        cache_removal_initial_position = 1
    elif "input" in attention_pattern:
        cache_removal_initial_position = current_input_length[0]
    else:
        raise ValueError(f"Invalid attention pattern: {attention_pattern}")

    # Initialize logits processors
    logits_processors = LogitsProcessorList()

    if temperature != 0.0:
        logits_processors.append(TemperatureLogitsWarper(temperature))

    if repetition_penalty != 1.0:
        logits_processors.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))

    if no_repeat_ngram_size > 0:
        logits_processors.append(NoRepeatNGramLogitsProcessor(no_repeat_ngram_size))

    # Main generation loop

    # 1. Initialize model inputs and attention mask
    original_ids = input_ids.clone()

    # 2. Instantiate DynamicCache
    past_key_values = DynamicCache()

    # 3. Generation loop
    for generation_step in range(max_new_tokens):

        # 4. Create the attention mask for the next token
        if generation_step == 0 or (generation_step > 0 and input_ids.shape[-1] > 1):
            attention_mask = (
                make_multi_block_multi_gist_mask_efficient_v2(
                    original_ids,
                    gist_token_ids,
                    tokenizer.pad_token_id,
                    attention_pattern=attention_pattern,
                    gist_size=gist_size,
                    input_context_positions=current_input_length,
                    dtype=torch.float32,
                    keep_math_span=keep_math_span,
                    math_start_token=math_start_token,
                    math_end_token=math_end_token,
                )[:, :, -input_ids.shape[-1]:, :]
                .to(model.device)
                .type(model.dtype)
            )
        else:
            attention_mask = (
                make_semi_causal_multi_block_multi_gist_mask_inference_v2(
                    original_ids,
                    gist_token_ids,
                    tokenizer.pad_token_id,
                    attention_pattern=attention_pattern,
                    gist_size=gist_size,
                    input_context_positions=current_input_length,
                    dtype=torch.float32,
                    keep_math_span=keep_math_span,
                    math_start_token=math_start_token,
                    math_end_token=math_end_token,
                )
                .to(model.device)
                .type(model.dtype)
            )
        # print(attention_mask.shape, removed_gist_intervals)
        if generation_step > 0 and remove_intermediate_kvcache:
            # After the kvcache removal, we also need to cut the attention mask as well
            # Since attention mask is created every time, we can simply cut it every time
            # TODO This might not be the most efficient way,
            attention_mask_filter = torch.ones(attention_mask.shape[-1], dtype=torch.bool, device=attention_mask.device)
            for start, end in removed_gist_intervals:
                attention_mask_filter[start:end] = False
            attention_mask = attention_mask[:, :, :, attention_mask_filter]

        dprint(
            past_key_values.key_cache[0].shape if past_key_values.seen_tokens > 0 else None,
            past_key_values.value_cache[0].shape if past_key_values.seen_tokens > 0 else None,
            attention_mask.shape,
        )
        dprint(attention_mask.shape)
        dprint(generated_ids)

        if customize_position_ids:
            position_ids = create_gist_position_ids_v1_impl2(
                context=original_ids,
                gist_token_ids=gist_token_ids,
                attention_pattern=attention_pattern,
                gist_size=gist_size,
                input_context_positions=current_input_length,
                pad_token=tokenizer.pad_token_id,
            )
        else:
            if generation_step == 0:
                position_ids = None 
            else:
                position_ids = torch.arange(
                    original_ids.size(1) - input_ids.shape[-1],
                    original_ids.size(1),
                    device=original_ids.device,
                ).unsqueeze(0)


        # 5. Forward pass with KV cache
        if generation_step == 0:
            # This is a prefill pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
                use_cache=True,
            )
        else:
            # This is a decode pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids[:, -input_ids.shape[-1]:],
                use_cache=True,
            )

        # 6. Get the next token
        next_token_logits = outputs.logits[:, -1, :]

        # Store original logits if requested
        if output_logits:
            if input_ids.shape[-1] == 1 or generation_step == 0:
                logits.append(next_token_logits.clone())
            else:
                logits.extend(outputs.logits[:, -input_ids.shape[-1]:, :].clone().unbind(dim=1))

        # Apply logits processors
        if len(logits_processors) > 0:
            input_ids_for_processors = original_ids.to(dtype=torch.long)
            next_token_logits = logits_processors(input_ids_for_processors, next_token_logits)

        # Sample next token
        if temperature == 0.0:
            # Deterministic generation
            next_token_id = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
        else:
            # Sampling
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token_id = torch.multinomial(probs, num_samples=1)

        # Store scores if requested
        if output_scores:
            scores.append(next_token_logits)

        # 7. The `past_key_values` are automatically updated by the model
        past_key_values = outputs.past_key_values

        # 8. Append the new token to the generated sequence
        if generated_ids is None:
            generated_ids = next_token_id
        else:
            generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)

        # Tracks the generation length as well
        original_ids = torch.cat([original_ids, next_token_id], dim=-1)

        # 9. Reduce the cache if needed:
        # If and only if the previous token is the last gist token:
        #
        # Consider the following cases:
        #
        # CASE 1: When the next token is the first gist token
        #         In this case, we still use the full attention
        #
        # CASE 2: When the next token is the last gist token
        #         Still, we are in the gist attention mode
        #
        # CASE 3: When the input token is the last gist token
        #         Still, we are in the gist attention mode;
        #         But, it's the last step of the gist attention mode and we can remove the context
        #         from the cache for the next step generation

        if remove_intermediate_kvcache:
            if generation_step == 0:
                # Check if both the first and last gist token are in the input_ids
                has_first_gist_in_input = torch.any(torch.isin(input_ids[0], gist_token_ids[0]))
                has_last_gist_in_input = torch.any(torch.isin(input_ids[0], gist_token_ids[-1]))
                has_gist_in_input = has_first_gist_in_input and has_last_gist_in_input

            if original_ids.size(1) > 1 and (
                input_ids[0, -1] == gist_token_ids[-1] or (generation_step == 0 and has_gist_in_input)
            ):

                gist_intervals = obtain_gist_intervals(
                    original_ids,
                    gist_token_ids,
                    cache_removal_initial_position,
                )
                
                if keep_math_span:
                    # math_content_intervals = obtain_math_content_intervals(
                    #     original_ids,
                    #     math_start_token,
                    #     math_end_token,
                    # )
                    # gist_intervals_to_remove = cut_gist_spans_by_math_spans(gist_intervals_to_remove, math_content_intervals)

                    math_content_intervals = obtain_math_content_intervals(
                        original_ids,
                        math_start_token,
                        math_end_token,
                    )

                    new_gist_intervals = [interval for interval in gist_intervals if interval not in encountered_gist_intervals]
                    new_math_content_intervals = [interval for interval in math_content_intervals if interval not in encountered_math_intervals]
                    
                    encountered_gist_intervals.update(new_gist_intervals)
                    encountered_math_intervals.update(new_math_content_intervals)

                    gist_intervals = cut_gist_spans_by_math_spans(new_gist_intervals, new_math_content_intervals)

                    dprint(f"[{generation_step}] New gist intervals: {new_gist_intervals}")
                    dprint(f"[{generation_step}] New math content intervals: {new_math_content_intervals}")
                    dprint(f"[{generation_step}] Gist intervals: {gist_intervals}")
                
                gist_intervals_to_remove = [ele for ele in gist_intervals if ele not in removed_gist_intervals]


                # We need to remove from the back
                for start, end in gist_intervals_to_remove:
                    relative_start, relative_end = (
                        start - gist_removal_offset,
                        end - gist_removal_offset,
                    )
                    past_key_values = reduce_cache(past_key_values, relative_start, relative_end)
                    # print(past_key_values.key_cache[0].shape, past_key_values.value_cache[0].shape)
                    removed_gist_intervals.add((start, end))

                    # We need to update the last removed gist interval after all the previous steps
                    gist_removal_offset += end - start

        # 10. Update input_ids and attention_mask for the next iteration
        input_ids = next_token_id

        # 11. Stop if EOS token is generated
        if next_token_id.item() == tokenizer.eos_token_id:
            break

        # 12. Stop if the total length of the generated ids is greater than the max_new_tokens
        if generated_ids.size(1) > max_new_tokens:
            break

        # 13. Detect the begin gist token and change the next step input 
        if next_token_id.item() == begin_gist_token_id:
            input_ids = torch.cat([input_ids, gist_token_tensor], dim=-1)
            original_ids = torch.cat([original_ids, gist_token_tensor], dim=-1)
            generated_ids = torch.cat([generated_ids, gist_token_tensor], dim=-1)
            

    torch.cuda.empty_cache()

    # Return the results based on configuration
    if return_dict_in_generate:
        result = GenerateDecoderOnlyOutput(
            sequences=original_ids,
            scores=scores if output_scores else None,
            logits=logits if output_logits else None,
        )
        return result
    else:
        if output_scores:
            return original_ids, scores
        else:
            return original_ids


@torch.no_grad()
def fast_gist_generate_with_latent_gist_tokens(
    model,
    tokenizer,
    input_ids,
    attention_pattern,
    gist_size,
    gist_token_ids,
    begin_gist_token_id,
    end_gist_token_id,
    max_new_tokens=None,
    max_length=None,
    temperature=1.0,
    repetition_penalty=1.0,
    no_repeat_ngram_size=0,
    return_dict_in_generate=False,
    output_logits=False,
    output_scores=False,
):
    """
    Generate text using GIST attention pattern with efficient KV cache management.

    Args:
        model: The language model
        tokenizer: The tokenizer
        input_ids: Tokenized input tensor of shape (batch_size, seq_len)
        attention_pattern: String pattern (e.g., "sink_gist", "input_gist") to determine behavior
        gist_size: Size of the gist tokens
        max_new_tokens: Maximum number of tokens to generate
        gist_token_ids: List of gist token IDs
        temperature: Temperature for sampling (1.0 = no change, < 1.0 = more deterministic, > 1.0 = more random)
        repetition_penalty: Penalty for repeating tokens (1.0 = no penalty, > 1.0 = penalty)
        no_repeat_ngram_size: Size of ngrams that cannot be repeated (0 = no restriction)
        return_dict_in_generate: Whether to return a dict with generation outputs
        output_logits: Whether to output logits for each generation step
        output_scores: Whether to output scores for each generation step

    Returns:
        If return_dict_in_generate=True:
            dict with keys: sequences, scores (if output_scores), logits (if output_logits)
        Else:
            generated_ids: Tensor of generated token IDs
            scores: List of logits for each generation step (if output_scores)
    """
    # Ensure input_ids is on the right device and has the right shape
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    input_ids = input_ids.to(model.device)
    
    if max_new_tokens is None and max_length is None:
        raise ValueError("Either max_new_tokens or max_length must be provided")

    if max_new_tokens is not None:
        max_length = max_new_tokens + input_ids.shape[-1]
    else:
        max_new_tokens = max_length - input_ids.shape[-1]

    gist_token_tensor = torch.tensor(gist_token_ids + [end_gist_token_id]).unsqueeze(0).to(model.device)
    # The reason is that we also force model to think in the latent gist mode 
    # till the end of the gist token is generated. In this case, we effectively
    # added on more gist size. 
    # gist_token_tensor = torch.tensor(gist_token_ids).unsqueeze(0).to(model.device)

    current_input_length = [input_ids.size(1)] * input_ids.size(0)

    torch.cuda.empty_cache()
    scores = []
    logits = []
    latent_states = [] 
    removed_gist_intervals = set()
    gist_removal_offset = 0
    generated_ids = None

    if "sink" in attention_pattern:
        cache_removal_initial_position = 1
    elif "input" in attention_pattern:
        cache_removal_initial_position = current_input_length[0]
    else:
        raise ValueError(f"Invalid attention pattern: {attention_pattern}")

    # Initialize logits processors
    logits_processors = LogitsProcessorList()

    if temperature != 0.0:
        logits_processors.append(TemperatureLogitsWarper(temperature))

    if repetition_penalty != 1.0:
        logits_processors.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))

    if no_repeat_ngram_size > 0:
        logits_processors.append(NoRepeatNGramLogitsProcessor(no_repeat_ngram_size))

    # Main generation loop

    # 1. Initialize model inputs and generation mode
    original_ids = input_ids.clone()

    is_in_latent_gist_mode = False
    latent_gist_step = None 
    last_token_hidden_states = None

    # 2. Instantiate DynamicCache
    past_key_values = DynamicCache()

    # 3. Generation loop
    for generation_step in range(max_new_tokens):

        # 4. Create the attention mask for the next token
        if generation_step == 0:
            attention_mask = (
                make_multi_block_multi_gist_mask_efficient(
                    input_ids,
                    gist_token_ids,
                    tokenizer.pad_token_id,
                    attention_pattern=attention_pattern,
                    gist_size=gist_size,
                    input_context_positions=current_input_length,
                    dtype=model.dtype,
                )
                .to(model.device)
            )
        else:
            attention_mask = (
                make_multi_block_multi_gist_mask_inference(
                    original_ids,
                    gist_token_ids,
                    tokenizer.pad_token_id,
                    attention_pattern=attention_pattern,
                    gist_size=gist_size,
                    input_context_positions=current_input_length,
                    dtype=model.dtype,
                )
                .to(model.device)
            )
            # However, after the kvcache removal, we also need to cut the attention mask as well
            # Since attention mask is created every time, we can simply cut it every time
            # TODO This might not be the most efficient way,
            attention_mask_filter = torch.ones(attention_mask.shape[-1], dtype=torch.bool, device=attention_mask.device)
            for start, end in removed_gist_intervals:
                attention_mask_filter[start:end] = False
            attention_mask = attention_mask[:, :, :, attention_mask_filter]

        if not is_in_latent_gist_mode:
            # 5. Forward pass with KV cache
            if generation_step == 0:
                # This is a prefill pass
                # We assume that for the first forward pass we cannot be in the latent gist mode
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_hidden_states=True,
                )
            else:
                # This is a generation pass
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    position_ids=torch.arange(
                        original_ids.size(1) - 1,
                        original_ids.size(1),
                        device=original_ids.device,
                    ).unsqueeze(0),
                    use_cache=True,
                    output_hidden_states=True,
                )

            # 6. Get the next token
            next_token_logits = outputs.logits[:, -1, :]

            # Store original logits if requested
            if output_logits:
                logits.append(next_token_logits.clone())

            # Apply logits processors
            if len(logits_processors) > 0:
                input_ids_for_processors = original_ids.to(dtype=torch.long)
                next_token_logits = logits_processors(input_ids_for_processors, next_token_logits)

            # Sample next token
            if temperature == 0.0:
                # Deterministic generation
                next_token_id = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
            else:
                # Sampling
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token_id = torch.multinomial(probs, num_samples=1)

            # Store scores if requested
            if output_scores:
                scores.append(next_token_logits)

        else:
            # We assume that for the first forward pass we cannot be in the latent gist mode
            assert generation_step > 0, "For the first forward pass we cannot be in the latent gist mode"
            assert last_token_hidden_states is not None, "Last token hidden states cannot be None"
            print(f"[{generation_step}] Latent gist mode")
            print("Input:", last_token_hidden_states)

            outputs = model(
                input_ids=None,
                inputs_embeds=last_token_hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=torch.arange(
                    original_ids.size(1) - 1,
                    original_ids.size(1),
                    device=original_ids.device,
                ).unsqueeze(0),
                output_hidden_states=True,
                use_cache=True,
            )

            # 6.1 Get the next token
            next_token_logits = outputs.logits[:, -1, :]

            # These are just dummy scores b/c it won't matter for the latent gist mode
            # Store original logits if requested
            if output_logits:
                logits.append(next_token_logits.clone())
            
            # Store scores if requested
            if output_scores:
                # Apply logits processors
                if len(logits_processors) > 0:
                    input_ids_for_processors = original_ids.to(dtype=torch.long)
                    next_token_logits = logits_processors(input_ids_for_processors, next_token_logits)
                scores.append(next_token_logits)

            # For the next token, we actually just insert a placeholder token based
            # on the latent generation step 
            next_token_id = gist_token_tensor[:, latent_gist_step:latent_gist_step+1]

            # 6.2 State tracking 
            if latent_gist_step == gist_token_tensor.shape[1] - 1: 
                is_in_latent_gist_mode = False
                latent_gist_step = None
            else:
                latent_gist_step += 1

        # 7. The `past_key_values` are automatically updated by the model
        past_key_values = outputs.past_key_values

        # 8. Append the new token to the generated sequence
        if generated_ids is None:
            generated_ids = next_token_id
        else:
            generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)

        # Tracks the generation length as well
        original_ids = torch.cat([original_ids, next_token_id], dim=-1)

        # 9. Reduce the cache if needed:
        # If and only if the previous token is the last gist token:
        #
        # Consider the following cases:
        #
        # CASE 1: When the next token is the first gist token
        #         In this case, we still use the full attention
        #
        # CASE 2: When the next token is the last gist token
        #         Still, we are in the gist attention mode
        #
        # CASE 3: When the input token is the last gist token
        #         Still, we are in the gist attention mode;
        #         But, it's the last step of the gist attention mode and we can remove the context
        #         from the cache for the next step generation

        if generation_step == 0:
            # Check if both the first and last gist token are in the input_ids
            has_first_gist_in_input = torch.any(torch.isin(input_ids[0], gist_token_ids[0]))
            has_last_gist_in_input = torch.any(torch.isin(input_ids[0], gist_token_ids[-1]))
            has_gist_in_input = has_first_gist_in_input and has_last_gist_in_input

        if original_ids.size(1) > 1 and (
            input_ids[0, -1] == gist_token_ids[-1] or (generation_step == 0 and has_gist_in_input)
        ):

            gist_intervals = obtain_gist_intervals(
                original_ids,
                gist_token_ids,
                cache_removal_initial_position,
            )
            gist_intervals_to_remove = [ele for ele in gist_intervals if ele not in removed_gist_intervals]

            # We need to remove from the back
            for start, end in gist_intervals_to_remove:
                relative_start, relative_end = (
                    start - gist_removal_offset,
                    end - gist_removal_offset,
                )
                past_key_values = reduce_cache(past_key_values, relative_start, relative_end)
                # print(past_key_values.key_cache[0].shape, past_key_values.value_cache[0].shape)
                removed_gist_intervals.add((start, end))

                # We need to update the last removed gist interval after all the previous steps
                gist_removal_offset += end - start

        # 10. Update input_ids and attention_mask for the next iteration
        input_ids = next_token_id
        # (batch_size, max_pos_id, hidden_size)
        if hasattr(outputs, "last_hidden_state"):
            last_hidden_states = outputs.last_hidden_state
        else:
            last_hidden_states = outputs.hidden_states[-1]
        
        last_token_hidden_states = last_hidden_states[:, -1:, :] # (batch_size, 1, hidden_size)

        # 11. Stop if EOS token is generated
        if next_token_id.item() == tokenizer.eos_token_id:
            break

        # 12. Detect the begin gist token and change the generation mode 
        if next_token_id.item() == begin_gist_token_id:
            is_in_latent_gist_mode = True 
            latent_gist_step = 0
        

    torch.cuda.empty_cache()

    # Return the results based on configuration
    if return_dict_in_generate:
        result = GenerateDecoderOnlyOutput(
            sequences=original_ids,
            scores=scores if output_scores else None,
            logits=logits if output_logits else None,
        )
        return result
    else:
        if output_scores:
            return original_ids, scores
        else:
            return original_ids


@torch.no_grad()
def fast_gist_generate_with_latent_gist_tokens_v2(
    model,
    tokenizer,
    input_ids,
    attention_pattern,
    gist_size,
    gist_token_ids,
    begin_gist_token_id,
    end_gist_token_id,
    max_new_tokens=None,
    max_length=None,
    temperature=1.0,
    repetition_penalty=1.0,
    logit_mixing=False,
    logit_mixing_temperature=1.0,
    use_latent_gist_embedding=False,
    no_repeat_ngram_size=0,
    return_dict_in_generate=False,
    output_logits=False,
    output_scores=False,
):
    """
    Generate text using GIST attention pattern with efficient KV cache management.

    Args:
        model: The language model
        tokenizer: The tokenizer
        input_ids: Tokenized input tensor of shape (batch_size, seq_len)
        attention_pattern: String pattern (e.g., "sink_gist", "input_gist") to determine behavior
        gist_size: Size of the gist tokens
        max_new_tokens: Maximum number of tokens to generate
        gist_token_ids: List of gist token IDs
        temperature: Temperature for sampling (1.0 = no change, < 1.0 = more deterministic, > 1.0 = more random)
        repetition_penalty: Penalty for repeating tokens (1.0 = no penalty, > 1.0 = penalty)
        no_repeat_ngram_size: Size of ngrams that cannot be repeated (0 = no restriction)
        return_dict_in_generate: Whether to return a dict with generation outputs
        output_logits: Whether to output logits for each generation step
        output_scores: Whether to output scores for each generation step
        use_latent_gist_embedding: Whether to use latent gist embedding
    Returns:
        If return_dict_in_generate=True:
            dict with keys: sequences, scores (if output_scores), logits (if output_logits)
        Else:
            generated_ids: Tensor of generated token IDs
            scores: List of logits for each generation step (if output_scores)
    """
    # Ensure input_ids is on the right device and has the right shape
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    input_ids = input_ids.to(model.device)
    
    if max_new_tokens is None and max_length is None:
        raise ValueError("Either max_new_tokens or max_length must be provided")

    if max_new_tokens is not None:
        max_length = max_new_tokens + input_ids.shape[-1]
    else:
        max_new_tokens = max_length - input_ids.shape[-1]

    dprint("Model device:", model.device)
    dprint("Input ids device:", input_ids.device)
    
    gist_token_tensor = torch.tensor(gist_token_ids).unsqueeze(0).to(input_ids.device)
    end_gist_token_tensor = torch.tensor([end_gist_token_id]).unsqueeze(0).to(input_ids.device)

    current_input_length = [input_ids.size(1)] * input_ids.size(0)

    torch.cuda.empty_cache()
    scores = []
    logits = []
    latent_states = [] 
    removed_gist_intervals = set()
    gist_removal_offset = 0
    generated_ids = None

    if "sink" in attention_pattern:
        cache_removal_initial_position = 1
    elif "input" in attention_pattern:
        cache_removal_initial_position = current_input_length[0]
    else:
        raise ValueError(f"Invalid attention pattern: {attention_pattern}")

    # Initialize logits processors
    logits_processors = LogitsProcessorList()

    if temperature != 0.0:
        logits_processors.append(TemperatureLogitsWarper(temperature))

    if repetition_penalty != 1.0:
        logits_processors.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))

    if no_repeat_ngram_size > 0:
        logits_processors.append(NoRepeatNGramLogitsProcessor(no_repeat_ngram_size))

    # Main generation loop

    # 1. Initialize model inputs and generation mode
    original_ids = input_ids.clone()

    is_in_latent_gist_mode = False
    latent_gist_step = None 
    last_token_hidden_states = None

    # 2. Instantiate DynamicCache
    past_key_values = DynamicCache()

    # 3. Generation loop
    for generation_step in range(max_new_tokens):
        
        # print(f"[{generation_step}] is_in_latent_gist_mode: {is_in_latent_gist_mode}, latent_gist_step: {latent_gist_step}")
        # print(f"original_ids: {generated_ids}")

        # 4. Create the attention mask for the next token
        if generation_step == 0 or (generation_step > 0 and input_ids.shape[-1] > 1):
            attention_mask = (
                make_multi_block_multi_gist_mask_efficient(
                    original_ids,
                    gist_token_ids,
                    tokenizer.pad_token_id,
                    attention_pattern=attention_pattern,
                    gist_size=gist_size,
                    input_context_positions=current_input_length,
                    dtype=torch.float32,
                )[:, :, -input_ids.shape[-1]:, :]
                .to(model.device)
                .type(model.dtype)
            )
        else:
            attention_mask = (
                make_multi_block_multi_gist_mask_inference(
                    original_ids,
                    gist_token_ids,
                    tokenizer.pad_token_id,
                    attention_pattern=attention_pattern,
                    gist_size=gist_size,
                    input_context_positions=current_input_length,
                    dtype=torch.float32,
                )
                .to(model.device)
                .type(model.dtype)
            )
        # print(attention_mask.shape, removed_gist_intervals)
        if generation_step > 0:
            # After the kvcache removal, we also need to cut the attention mask as well
            # Since attention mask is created every time, we can simply cut it every time
            # TODO This might not be the most efficient way,
            attention_mask_filter = torch.ones(attention_mask.shape[-1], dtype=torch.bool, device=attention_mask.device)
            for start, end in removed_gist_intervals:
                attention_mask_filter[start:end] = False
            attention_mask = attention_mask[:, :, :, attention_mask_filter]

        if not is_in_latent_gist_mode:
            # 5. Forward pass with KV cache
            if generation_step == 0:
                # This is a prefill pass
                # We assume that for the first forward pass we cannot be in the latent gist mode
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_hidden_states=True,
                )
            else:
                # This is a generation pass
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    position_ids=torch.arange(
                        original_ids.size(1) - 1,
                        original_ids.size(1),
                        device=original_ids.device,
                    ).unsqueeze(0),
                    use_cache=True,
                    output_hidden_states=True,
                )

            # 6. Get the next token
            next_token_logits = outputs.logits[:, -1, :]

            # Store original logits if requested
            if output_logits:
                logits.append(next_token_logits.clone())

            # Apply logits processors
            if len(logits_processors) > 0:
                input_ids_for_processors = original_ids.to(dtype=torch.long)
                next_token_logits = logits_processors(input_ids_for_processors, next_token_logits)

            # Sample next token
            if temperature == 0.0:
                # Deterministic generation
                next_token_id = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
            else:
                # Sampling
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token_id = torch.multinomial(probs, num_samples=1)

            # Store scores if requested
            if output_scores:
                scores.append(next_token_logits)

        else:
            # We assume that for the first forward pass we cannot be in the latent gist mode
            assert generation_step > 0, "For the first forward pass we cannot be in the latent gist mode"
            assert last_token_hidden_states is not None, "Last token hidden states cannot be None"
            dprint(f"[{generation_step}] Latent gist mode")
            dprint("Input:", last_token_hidden_states)

            if logit_mixing: 
                # We project the last token hidden states to the token space,
                # Then we mix the embedding with the probability distribution of the next token
                
                last_token_hidden_states = last_token_hidden_states.squeeze(1) # (batch_size, hidden_size)
                additional_logits = model.lm_head(last_token_hidden_states) # (batch_size, vocab_size)
                dprint(f"[{generation_step}] Additional logits: {additional_logits}")
                
                vocab_probs = F.softmax(additional_logits / logit_mixing_temperature, dim=-1)

                embedding_matrix = model.model.embed_tokens.weight # (vocab_size, hidden_size)
                mixed_embeddings = torch.matmul(vocab_probs, embedding_matrix)
                last_token_hidden_states = mixed_embeddings.unsqueeze(1) # (batch_size, 1, hidden_size)
                
                dprint(f"[{generation_step}] Mixed embeddings: {last_token_hidden_states}")

            dprint(f"[{generation_step}] Input ids: {input_ids}, position ids: {torch.arange(original_ids.size(1) - input_ids.size(1), original_ids.size(1), device=original_ids.device).unsqueeze(0)}")
            outputs = model(
                input_ids=None,
                inputs_embeds=last_token_hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=torch.arange(
                    original_ids.size(1) - 1,
                    original_ids.size(1),
                    device=original_ids.device,
                ).unsqueeze(0),
                output_hidden_states=True,
                use_cache=True,
                use_latent_gist_embedding=use_latent_gist_embedding,
            )

            # 6.1 Get the next token
            next_token_logits = outputs.logits[:, -1, :]

            # These are just dummy scores b/c it won't matter for the latent gist mode
            # Store original logits if requested
            if output_logits:
                logits.append(next_token_logits.clone())
            
            # Store scores if requested
            if output_scores:
                # Apply logits processors
                if len(logits_processors) > 0:
                    input_ids_for_processors = original_ids.to(dtype=torch.long)
                    next_token_logits = logits_processors(input_ids_for_processors, next_token_logits)
                scores.append(next_token_logits)

            # For the next token, we actually just insert a placeholder token based
            # on the latent generation step 
            next_token_id = gist_token_tensor[:, latent_gist_step:latent_gist_step+1]

        # 7. The `past_key_values` are automatically updated by the model
        past_key_values = outputs.past_key_values

        # 8. Append the new token to the generated sequence
        if generated_ids is None:
            generated_ids = next_token_id
        else:
            generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)

        # Tracks the generation length as well
        original_ids = torch.cat([original_ids, next_token_id], dim=-1)

        # 9. Reduce the cache if needed:
        # If and only if the previous token is the last gist token:
        #
        # Consider the following cases:
        #
        # CASE 1: When the next token is the first gist token
        #         In this case, we still use the full attention
        #
        # CASE 2: When the next token is the last gist token
        #         Still, we are in the gist attention mode
        #
        # CASE 3: When the input token is the last gist token
        #         Still, we are in the gist attention mode;
        #         But, it's the last step of the gist attention mode and we can remove the context
        #         from the cache for the next step generation

        if generation_step == 0:
            # Check if both the first and last gist token are in the input_ids
            has_first_gist_in_input = torch.any(torch.isin(input_ids[0], gist_token_ids[0]))
            has_last_gist_in_input = torch.any(torch.isin(input_ids[0], gist_token_ids[-1]))
            has_gist_in_input = has_first_gist_in_input and has_last_gist_in_input

        if original_ids.size(1) > 1 and (
            input_ids[0, -1] == gist_token_ids[-1] or (generation_step == 0 and has_gist_in_input)
        ):

            gist_intervals = obtain_gist_intervals(
                original_ids,
                gist_token_ids,
                cache_removal_initial_position,
            )
            gist_intervals_to_remove = [ele for ele in gist_intervals if ele not in removed_gist_intervals]

            # We need to remove from the back
            for start, end in gist_intervals_to_remove:
                relative_start, relative_end = (
                    start - gist_removal_offset,
                    end - gist_removal_offset,
                )
                past_key_values = reduce_cache(past_key_values, relative_start, relative_end)
                # print(past_key_values.key_cache[0].shape, past_key_values.value_cache[0].shape)
                removed_gist_intervals.add((start, end))

                # We need to update the last removed gist interval after all the previous steps
                gist_removal_offset += end - start

        # 10. Update input_ids and attention_mask for the next iteration
        input_ids = next_token_id
        # (batch_size, max_pos_id, hidden_size)
        if hasattr(outputs, "last_hidden_state"):
            last_hidden_states = outputs.last_hidden_state
        else:
            last_hidden_states = outputs.hidden_states[-1]
        
        last_token_hidden_states = last_hidden_states[:, -1:, :] # (batch_size, 1, hidden_size)

        # 11. Stop if EOS token is generated
        if next_token_id.item() == tokenizer.eos_token_id:
            break

        # 12. Final state tracking and process the outputs 
        if is_in_latent_gist_mode:
            if latent_gist_step == gist_token_tensor.shape[1]-1: 
                dprint(f"[{generation_step}] Latent gist mode ended at token {tokenizer.decode(next_token_id.squeeze(-1))}")
                is_in_latent_gist_mode = False
                latent_gist_step = None
                
                input_ids = torch.cat([input_ids, end_gist_token_tensor], dim=-1)
                original_ids = torch.cat([original_ids, end_gist_token_tensor], dim=-1)
                generated_ids = torch.cat([generated_ids, end_gist_token_tensor], dim=-1)
            else:
                latent_gist_step += 1

        # 13. Detect the begin gist token and change the generation mode 
        if next_token_id.item() == begin_gist_token_id:
            is_in_latent_gist_mode = True 
            latent_gist_step = 0


    torch.cuda.empty_cache()

    # Return the results based on configuration
    if return_dict_in_generate:
        result = GenerateDecoderOnlyOutput(
            sequences=original_ids,
            scores=scores if output_scores else None,
            logits=logits if output_logits else None,
        )
        return result
    else:
        if output_scores:
            return original_ids, scores
        else:
            return original_ids


@torch.no_grad()
def fast_gist_generate_with_latent_gist_tokens_v3(
    model,
    tokenizer,
    input_ids,
    attention_pattern,
    gist_size,
    gist_token_ids,
    begin_gist_token_id,
    end_gist_token_id,
    max_new_tokens=None,
    max_length=None,
    temperature=1.0,
    repetition_penalty=1.0,
    logit_mixing=False,
    logit_mixing_temperature=1.0,
    use_latent_gist_embedding=False,
    no_repeat_ngram_size=0,
    return_dict_in_generate=False,
    output_logits=False,
    output_scores=False,
):
    """
    Generate text using GIST attention pattern with efficient KV cache management.

    Args:
        model: The language model
        tokenizer: The tokenizer
        input_ids: Tokenized input tensor of shape (batch_size, seq_len)
        attention_pattern: String pattern (e.g., "sink_gist", "input_gist") to determine behavior
        gist_size: Size of the gist tokens
        max_new_tokens: Maximum number of tokens to generate
        gist_token_ids: List of gist token IDs
        temperature: Temperature for sampling (1.0 = no change, < 1.0 = more deterministic, > 1.0 = more random)
        repetition_penalty: Penalty for repeating tokens (1.0 = no penalty, > 1.0 = penalty)
        no_repeat_ngram_size: Size of ngrams that cannot be repeated (0 = no restriction)
        return_dict_in_generate: Whether to return a dict with generation outputs
        output_logits: Whether to output logits for each generation step
        output_scores: Whether to output scores for each generation step
        use_latent_gist_embedding: Whether to use latent gist embedding
    Returns:
        If return_dict_in_generate=True:
            dict with keys: sequences, scores (if output_scores), logits (if output_logits)
        Else:
            generated_ids: Tensor of generated token IDs
            scores: List of logits for each generation step (if output_scores)
    """
    # Ensure input_ids is on the right device and has the right shape
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    input_ids = input_ids.to(model.device)
    
    if max_new_tokens is None and max_length is None:
        raise ValueError("Either max_new_tokens or max_length must be provided")

    if max_new_tokens is not None:
        max_length = max_new_tokens + input_ids.shape[-1]
    else:
        max_new_tokens = max_length - input_ids.shape[-1]

    dprint("Model device:", model.device)
    dprint("Input ids device:", input_ids.device)
    
    gist_token_tensor = torch.tensor(gist_token_ids).unsqueeze(0).to(input_ids.device)
    end_gist_token_tensor = torch.tensor([end_gist_token_id]).unsqueeze(0).to(input_ids.device)

    current_input_length = [input_ids.size(1)] * input_ids.size(0)

    torch.cuda.empty_cache()
    scores = []
    logits = []
    latent_states = [] 
    removed_gist_intervals = set()
    gist_removal_offset = 0
    generated_ids = None

    if "sink" in attention_pattern:
        cache_removal_initial_position = 1
    elif "input" in attention_pattern:
        cache_removal_initial_position = current_input_length[0]
    else:
        raise ValueError(f"Invalid attention pattern: {attention_pattern}")

    # Initialize logits processors
    logits_processors = LogitsProcessorList()

    if temperature != 0.0:
        logits_processors.append(TemperatureLogitsWarper(temperature))

    if repetition_penalty != 1.0:
        logits_processors.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))

    if no_repeat_ngram_size > 0:
        logits_processors.append(NoRepeatNGramLogitsProcessor(no_repeat_ngram_size))

    # Main generation loop

    # 1. Initialize model inputs and generation mode
    original_ids = input_ids.clone()

    is_in_latent_gist_mode = False
    latent_gist_step = None 
    last_token_hidden_states = None

    # 2. Instantiate DynamicCache
    past_key_values = DynamicCache()

    # 3. Generation loop
    for generation_step in range(max_new_tokens):
        
        # print(f"[{generation_step}] is_in_latent_gist_mode: {is_in_latent_gist_mode}, latent_gist_step: {latent_gist_step}")
        # print(f"original_ids: {generated_ids}")

        # 4. Create the attention mask for the next token
        if generation_step == 0 or (generation_step > 0 and input_ids.shape[-1] > 1):
            attention_mask = (
                make_multi_block_multi_gist_mask_efficient(
                    original_ids,
                    gist_token_ids,
                    tokenizer.pad_token_id,
                    attention_pattern=attention_pattern,
                    gist_size=gist_size,
                    input_context_positions=current_input_length,
                    dtype=torch.float32,
                )[:, :, -input_ids.shape[-1]:, :]
                .to(model.device)
                .type(model.dtype)
            )
        else:
            attention_mask = (
                make_multi_block_multi_gist_mask_inference(
                    original_ids,
                    gist_token_ids,
                    tokenizer.pad_token_id,
                    attention_pattern=attention_pattern,
                    gist_size=gist_size,
                    input_context_positions=current_input_length,
                    dtype=torch.float32,
                )
                .to(model.device)
                .type(model.dtype)
            )
        # print(attention_mask.shape, removed_gist_intervals)
        if generation_step > 0:
            # After the kvcache removal, we also need to cut the attention mask as well
            # Since attention mask is created every time, we can simply cut it every time
            # TODO This might not be the most efficient way,
            attention_mask_filter = torch.ones(attention_mask.shape[-1], dtype=torch.bool, device=attention_mask.device)
            for start, end in removed_gist_intervals:
                attention_mask_filter[start:end] = False
            attention_mask = attention_mask[:, :, :, attention_mask_filter]

        # if input_ids[0, -1] == gist_token_tensor[0, -1]:
        #     is_in_latent_gist_mode = False
        #     latent_gist_step = None 
        
        # 5. Forward pass with KV cache
        if not is_in_latent_gist_mode:
            
            if generation_step == 0:
                # This is a prefill pass
                # We assume that for the first forward pass we cannot be in the latent gist mode
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_hidden_states=True,
                )
            else:
                # This is a generation pass
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    position_ids=torch.arange(
                        original_ids.size(1) - input_ids.size(1),
                        original_ids.size(1),
                        device=original_ids.device,
                    ).unsqueeze(0),
                    use_cache=True,
                    output_hidden_states=True,
                )
            # 5.1 Check state transition 
            if input_ids[0, -1] == begin_gist_token_id:
                # dprint(f"[{generation_step}] Begin gist token detected")
                assert input_ids.shape[-1] == 1, "The input ids should be a single token"
                is_in_latent_gist_mode = True 
                latent_gist_step = 0
            else:
                # dprint(f"[{generation_step}] Not begin gist token detected: {input_ids}")
                pass 

        else:
            # We assume that for the first forward pass we cannot be in the latent gist mode
            assert generation_step > 0, "For the first forward pass we cannot be in the latent gist mode"
            assert last_token_hidden_states is not None, "Last token hidden states cannot be None"
            dprint(f"[{generation_step}] Latent gist mode")
            #dprint("Input:", last_token_hidden_states)

            if logit_mixing: 
                # We project the last token hidden states to the token space,
                # Then we mix the embedding with the probability distribution of the next token
                
                last_token_hidden_states = last_token_hidden_states.squeeze(1) # (batch_size, hidden_size)
                additional_logits = model.lm_head(last_token_hidden_states) # (batch_size, vocab_size)
                # dprint(f"[{generation_step}] Additional logits: {additional_logits}")
                
                vocab_probs = F.softmax(additional_logits / logit_mixing_temperature, dim=-1)

                embedding_matrix = model.model.embed_tokens.weight # (vocab_size, hidden_size)
                mixed_embeddings = torch.matmul(vocab_probs, embedding_matrix)
                last_token_hidden_states = mixed_embeddings.unsqueeze(1) # (batch_size, 1, hidden_size)
                
                # dprint(f"[{generation_step}] Mixed embeddings: {last_token_hidden_states}")

            outputs = model(
                input_ids=None,
                inputs_embeds=last_token_hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=torch.arange(
                    original_ids.size(1) - input_ids.size(1),
                    original_ids.size(1),
                    device=original_ids.device,
                ).unsqueeze(0),
                output_hidden_states=True,
                use_cache=True,
                use_latent_gist_embedding=use_latent_gist_embedding,
            )

        # 6. Get the next token and outputs 
        next_token_logits = outputs.logits[:, -1, :]
        if output_logits:
            logits.append(next_token_logits.clone())

        # Apply logits processors
        if len(logits_processors) > 0:
            input_ids_for_processors = original_ids.to(dtype=torch.long)
            next_token_logits = logits_processors(input_ids_for_processors, next_token_logits)

        if is_in_latent_gist_mode:
            # 5.1 State tracking
            if latent_gist_step >= gist_size:
                is_in_latent_gist_mode = False
                latent_gist_step = None
                next_token_id = end_gist_token_tensor
            else:
                next_token_id = gist_token_tensor[:, latent_gist_step:latent_gist_step+1]
                latent_gist_step += 1
        else:
            if temperature == 0.0:
                # Deterministic generation
                next_token_id = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
            else:
                # Sampling
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token_id = torch.multinomial(probs, num_samples=1)

        if output_scores:
            scores.append(next_token_logits)

        # 7. The `past_key_values` are automatically updated by the model
        past_key_values = outputs.past_key_values

        # 8. Append the new token to the generated sequence
        if generated_ids is None:
            generated_ids = next_token_id
        else:
            generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)

        # Tracks the generation length as well
        original_ids = torch.cat([original_ids, next_token_id], dim=-1)

        # 9. Reduce the cache if needed:
        # If and only if the previous token is the last gist token:
        #
        # Consider the following cases:
        #
        # CASE 1: When the next token is the first gist token
        #         In this case, we still use the full attention
        #
        # CASE 2: When the next token is the last gist token
        #         Still, we are in the gist attention mode
        #
        # CASE 3: When the input token is the last gist token
        #         Still, we are in the gist attention mode;
        #         But, it's the last step of the gist attention mode and we can remove the context
        #         from the cache for the next step generation

        if generation_step == 0:
            # Check if both the first and last gist token are in the input_ids
            has_first_gist_in_input = torch.any(torch.isin(input_ids[0], gist_token_ids[0]))
            has_last_gist_in_input = torch.any(torch.isin(input_ids[0], gist_token_ids[-1]))
            has_gist_in_input = has_first_gist_in_input and has_last_gist_in_input

        if original_ids.size(1) > 1 and (
            input_ids[0, -1] == gist_token_ids[-1] or (generation_step == 0 and has_gist_in_input)
        ):

            gist_intervals = obtain_gist_intervals(
                original_ids,
                gist_token_ids,
                cache_removal_initial_position,
            )
            gist_intervals_to_remove = [ele for ele in gist_intervals if ele not in removed_gist_intervals]

            # We need to remove from the back
            for start, end in gist_intervals_to_remove:
                relative_start, relative_end = (
                    start - gist_removal_offset,
                    end - gist_removal_offset,
                )
                past_key_values = reduce_cache(past_key_values, relative_start, relative_end)
                # print(past_key_values.key_cache[0].shape, past_key_values.value_cache[0].shape)
                removed_gist_intervals.add((start, end))

                # We need to update the last removed gist interval after all the previous steps
                gist_removal_offset += end - start

        dprint(f"[{generation_step}] Input ids: {input_ids}, next token: {next_token_id}")
        
        # 10. Update input_ids and attention_mask for the next iteration
        input_ids = next_token_id
        # (batch_size, max_pos_id, hidden_size)
        if hasattr(outputs, "last_hidden_state"):
            last_hidden_states = outputs.last_hidden_state
        else:
            last_hidden_states = outputs.hidden_states[-1]
        
        last_token_hidden_states = last_hidden_states[:, -1:, :] # (batch_size, 1, hidden_size)

        # 11. Stop if EOS token is generated
        if next_token_id.item() == tokenizer.eos_token_id:
            break

        dprint(f"[{generation_step}, {latent_gist_step}] Next token: {next_token_id}, token: {tokenizer.decode(next_token_id.squeeze(-1))}")
        

    torch.cuda.empty_cache()

    # Return the results based on configuration
    if return_dict_in_generate:
        result = GenerateDecoderOnlyOutput(
            sequences=original_ids,
            scores=scores if output_scores else None,
            logits=logits if output_logits else None,
        )
        return result
    else:
        if output_scores:
            return original_ids, scores
        else:
            return original_ids


def fast_gist_generate_with_latent_gist_tokens_v4(
    model,
    tokenizer,
    input_ids,
    attention_pattern,
    gist_size,
    gist_token_ids,
    begin_gist_token_id,
    end_gist_token_id,
    max_new_tokens=None,
    max_length=None,
    temperature=1.0,
    repetition_penalty=1.0,
    semi_causal_mode=False,
    logit_mixing=False,
    logit_mixing_topk=None,
    logit_mixing_temperature=1.0,
    logit_averaging=False,
    logit_averaging_weight=0.1,
    use_latent_gist_embedding=False,
    no_repeat_ngram_size=0,
    return_dict_in_generate=False,
    output_logits=False,
    output_scores=False,
    save_intermediate_embeddings=False,
    remove_intermediate_kvcache=False,
):
    """
    Generate text using GIST attention pattern with efficient KV cache management.

    Args:
        model: The language model
        tokenizer: The tokenizer
        input_ids: Tokenized input tensor of shape (batch_size, seq_len)
        attention_pattern: String pattern (e.g., "sink_gist", "input_gist") to determine behavior
        gist_size: Size of the gist tokens
        max_new_tokens: Maximum number of tokens to generate
        gist_token_ids: List of gist token IDs
        temperature: Temperature for sampling (1.0 = no change, < 1.0 = more deterministic, > 1.0 = more random)
        repetition_penalty: Penalty for repeating tokens (1.0 = no penalty, > 1.0 = penalty)
        no_repeat_ngram_size: Size of ngrams that cannot be repeated (0 = no restriction)
        return_dict_in_generate: Whether to return a dict with generation outputs
        output_logits: Whether to output logits for each generation step
        output_scores: Whether to output scores for each generation step
        use_latent_gist_embedding: Whether to use latent gist embedding
    Returns:
        If return_dict_in_generate=True:
            dict with keys: sequences, scores (if output_scores), logits (if output_logits)
        Else:
            generated_ids: Tensor of generated token IDs
            scores: List of logits for each generation step (if output_scores)
    """
    # Ensure input_ids is on the right device and has the right shape
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    input_ids = input_ids.to(model.device)
    
    if max_new_tokens is None and max_length is None:
        raise ValueError("Either max_new_tokens or max_length must be provided")

    if max_new_tokens is not None:
        max_length = max_new_tokens + input_ids.shape[-1]
    else:
        max_new_tokens = max_length - input_ids.shape[-1]

    dprint("Model device:", model.device)
    dprint("Input ids device:", input_ids.device)
    
    gist_token_tensor = torch.tensor(gist_token_ids).unsqueeze(0).to(input_ids.device)
    end_gist_token_tensor = torch.tensor([end_gist_token_id]).unsqueeze(0).to(input_ids.device)

    current_input_length = [input_ids.size(1)] * input_ids.size(0)

    torch.cuda.empty_cache()
    scores = []
    logits = []
    
    removed_gist_intervals = set()
    gist_removal_offset = 0
    generated_ids = None

    collected_embeddings = []

    if "sink" in attention_pattern:
        cache_removal_initial_position = 1
    elif "input" in attention_pattern:
        cache_removal_initial_position = current_input_length[0]
    else:
        raise ValueError(f"Invalid attention pattern: {attention_pattern}")

    # Initialize logits processors
    logits_processors = LogitsProcessorList()

    if temperature != 0.0:
        logits_processors.append(TemperatureLogitsWarper(temperature))

    if repetition_penalty != 1.0:
        logits_processors.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))

    if no_repeat_ngram_size > 0:
        logits_processors.append(NoRepeatNGramLogitsProcessor(no_repeat_ngram_size))

    # Main generation loop

    # 1. Initialize model inputs and generation mode
    original_ids = input_ids.clone()

    is_in_latent_gist_mode = False
    latent_gist_step = None 
    last_token_hidden_states = None

    # 2. Instantiate DynamicCache
    past_key_values = DynamicCache()

    # 3. Generation loop
    for generation_step in range(max_new_tokens):
        
        # 4. Create the attention mask for the next token
        if generation_step == 0 or (generation_step > 0 and input_ids.shape[-1] > 1):
            attention_mask = (
                make_multi_block_multi_gist_mask_efficient(
                    original_ids,
                    gist_token_ids,
                    tokenizer.pad_token_id,
                    attention_pattern=attention_pattern,
                    gist_size=gist_size,
                    input_context_positions=current_input_length,
                    dtype=torch.float32,
                )[:, :, -input_ids.shape[-1]:, :]
                .to(model.device)
                .type(model.dtype)
            )
        else:
            attention_mask = (
                make_semi_causal_multi_block_multi_gist_mask_inference(
                    original_ids,
                    gist_token_ids,
                    pad_token=tokenizer.pad_token_id,
                    begin_gist_token_id=begin_gist_token_id,
                    attention_pattern=attention_pattern,
                    gist_size=gist_size,
                    input_context_positions=current_input_length,
                    dtype=torch.float32,
                    semi_causal_mode=semi_causal_mode,
                )
                .to(model.device)
                .type(model.dtype)
            )
        
        # 4.1. Modify the attention mask given the removed gist intervals
        if generation_step > 0 and remove_intermediate_kvcache:
            # After the kvcache removal, we also need to cut the attention mask as well
            # Since attention mask is created every time, we can simply cut it every time
            # TODO This might not be the most efficient way,
            attention_mask_filter = torch.ones(attention_mask.shape[-1], dtype=torch.bool, device=attention_mask.device)
            for start, end in removed_gist_intervals:
                attention_mask_filter[start:end] = False
            attention_mask = attention_mask[:, :, :, attention_mask_filter]

        # 5. Forward pass using the current input embeds
        # 5.1. Obtain the current input embeds given the gist mode 
        if not is_in_latent_gist_mode:
            current_input_embeds = model.model.embed_tokens(input_ids)
        else:
            # print(f"[{generation_step}] collected_embeddings: {collected_embeddings[-1].shape}")
            current_input_embeds = collected_embeddings[-1].unsqueeze(1)
            if logit_averaging:
                original_input_embeds = model.model.embed_tokens(input_ids)
                current_input_embeds = original_input_embeds * logit_averaging_weight + current_input_embeds * (1 - logit_averaging_weight)

        # 5.2. After the forward pass, change the state if the last token is the begin gist token
        if input_ids[0, -1] == begin_gist_token_id:
            # dprint(f"[{generation_step}] Begin gist token detected")
            assert input_ids.shape[-1] == 1, "The input ids should be a single token"
            is_in_latent_gist_mode = True 
            latent_gist_step = 0

        if remove_intermediate_kvcache:
            position_ids = torch.arange(
                original_ids.size(1) - current_input_embeds.size(1),
                original_ids.size(1),
                device=original_ids.device,
            ).unsqueeze(0)
        else:
            position_ids = None

        # 5.3. Forward pass using the current input embeds
        with torch.no_grad():
            outputs = model(
                input_ids=None,
                inputs_embeds=current_input_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                output_hidden_states=True,
                past_key_values=past_key_values,
                use_cache=True,
            )

        # 6. Get the next token and outputs 
        next_token_logits = outputs.logits[:, -1, :]
        if output_logits:
            logits.append(next_token_logits.clone())

        if os.environ.get("DEBUG", "0") == "2":
            topk_vals = next_token_logits[0].topk(5)
            tokens = tokenizer.convert_ids_to_tokens(topk_vals.indices)
            token_ids = topk_vals.indices
            print(f"[{generation_step:02d}] " + "\t".join([f"{token:>15}({token_id:5d}): {val:.2f}" for token, token_id, val in zip(tokens, token_ids, topk_vals.values)]))
            
        # 6.1. Get the next latent states and store it if needed 
        if is_in_latent_gist_mode:
            if latent_gist_step >= gist_size:
                is_in_latent_gist_mode = False
                latent_gist_step = None
                next_token_id = end_gist_token_tensor
            else:
                next_token_id = gist_token_tensor[:, latent_gist_step:latent_gist_step+1]
                latent_gist_step += 1
                
                # Obtain latent gist embedding
                if hasattr(outputs, "last_hidden_state"):
                    last_hidden_states = outputs.last_hidden_state
                else:
                    last_hidden_states = outputs.hidden_states[-1]
                
                last_token_hidden_states = last_hidden_states[:, -1:, :] # (batch_size, 1, hidden_size)

                if logit_mixing:
                    if logit_mixing_topk is None:
                        last_token_hidden_states = F.softmax(next_token_logits / logit_mixing_temperature, dim=-1) @ model.model.embed_tokens.weight 
                    else:
                        top_k_logits = next_token_logits.clone()
                        top_k_values, top_k_indices = torch.topk(next_token_logits, logit_mixing_topk, dim=-1)
                        mask = torch.full_like(top_k_logits, float('-inf'))
                        mask.scatter_(-1, top_k_indices, top_k_values)
                        next_token_prob = F.softmax(mask / logit_mixing_temperature, dim=-1)
                        last_token_hidden_states = next_token_prob @ model.model.embed_tokens.weight 

                elif use_latent_gist_embedding:
                    embed_input = last_token_hidden_states.squeeze(1) # (batch_size, hidden_size)
                    projected_additional = model.model.additional_embed_projection(embed_input)
                    last_token_hidden_states = projected_additional # (batch_size, 1, hidden_size)

                if save_intermediate_embeddings:
                    collected_embeddings.append(last_token_hidden_states)
                else:
                    collected_embeddings = [last_token_hidden_states]

        else:
            # Apply logits processors
            if len(logits_processors) > 0:
                input_ids_for_processors = original_ids.to(dtype=torch.long)
                next_token_logits = logits_processors(input_ids_for_processors, next_token_logits)

            if temperature == 0.0:
                # Deterministic generation
                next_token_id = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
            else:
                # Sampling
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token_id = torch.multinomial(probs, num_samples=1)

        if output_scores:
            scores.append(next_token_logits)

        # 7. The `past_key_values` are automatically updated by the model
        past_key_values = outputs.past_key_values

        # 8. Append the new token to the generated sequence
        if generated_ids is None:
            generated_ids = next_token_id
        else:
            generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)

        # Tracks the generation length as well
        original_ids = torch.cat([original_ids, next_token_id], dim=-1)

        # 9. Reduce the cache if needed:
        # If and only if the previous token is the last gist token:
        #
        # Consider the following cases:
        #
        # CASE 1: When the next token is the first gist token
        #         In this case, we still use the full attention
        #
        # CASE 2: When the next token is the last gist token
        #         Still, we are in the gist attention mode
        #
        # CASE 3: When the input token is the last gist token
        #         Still, we are in the gist attention mode;
        #         But, it's the last step of the gist attention mode and we can remove the context
        #         from the cache for the next step generation
        if remove_intermediate_kvcache:
            if generation_step == 0:
                # Check if both the first and last gist token are in the input_ids
                has_first_gist_in_input = torch.any(torch.isin(input_ids[0], gist_token_ids[0]))
                has_last_gist_in_input = torch.any(torch.isin(input_ids[0], gist_token_ids[-1]))
                has_gist_in_input = has_first_gist_in_input and has_last_gist_in_input

            if original_ids.size(1) > 1 and (
                input_ids[0, -1] == gist_token_ids[-1] or (generation_step == 0 and has_gist_in_input)
            ):

                gist_intervals = obtain_gist_intervals(
                    original_ids,
                    gist_token_ids,
                    cache_removal_initial_position,
                )
                gist_intervals_to_remove = [ele for ele in gist_intervals if ele not in removed_gist_intervals]

                # We need to remove from the back
                for start, end in gist_intervals_to_remove:
                    relative_start, relative_end = (
                        start - gist_removal_offset,
                        end - gist_removal_offset,
                    )
                    past_key_values = reduce_cache(past_key_values, relative_start, relative_end)
                    # print(past_key_values.key_cache[0].shape, past_key_values.value_cache[0].shape)
                    removed_gist_intervals.add((start, end))

                    # We need to update the last removed gist interval after all the previous steps
                    gist_removal_offset += end - start

        dprint(f"[{generation_step}] Next token:{tokenizer.decode(next_token_id.squeeze(-1))}, removed gist intervals: {removed_gist_intervals}")
        
        # 10. Update input_ids and attention_mask for the next iteration
        input_ids = next_token_id

        # 11. Stop if EOS token is generated
        if next_token_id.item() == tokenizer.eos_token_id:
            break

    torch.cuda.empty_cache()

    # Return the results based on configuration
    if return_dict_in_generate:
        result = GenerateDecoderOnlyOutput(
            sequences=original_ids,
            scores=scores if output_scores else None,
            logits=logits if output_logits else None,
        )
        return result
    else:
        if output_scores:
            return original_ids, scores
        else:
            return original_ids


def fast_gist_generate_with_latent_gist_tokens_v5(
    model,
    tokenizer,
    input_ids,
    attention_pattern,
    gist_size,
    gist_token_ids,
    begin_gist_token_id,
    end_gist_token_id,
    max_new_tokens=None,
    max_length=None,
    temperature=1.0,
    repetition_penalty=1.0,
    semi_causal_mode=False,
    logit_mixing=False,
    logit_mixing_topk=None,
    logit_mixing_temperature=1.0,
    logit_averaging=False,
    logit_averaging_weight=0.1,
    use_latent_gist_embedding=False,
    no_repeat_ngram_size=0,
    return_dict_in_generate=False,
    output_logits=False,
    output_scores=False,
    save_intermediate_embeddings=False,
    remove_intermediate_kvcache=False,
    keep_math_span=False,
    math_start_token=None,
    math_end_token=None,
):
    """
    Generate text using GIST attention pattern with efficient KV cache management.

    Args:
        model: The language model
        tokenizer: The tokenizer
        input_ids: Tokenized input tensor of shape (batch_size, seq_len)
        attention_pattern: String pattern (e.g., "sink_gist", "input_gist") to determine behavior
        gist_size: Size of the gist tokens
        max_new_tokens: Maximum number of tokens to generate
        gist_token_ids: List of gist token IDs
        temperature: Temperature for sampling (1.0 = no change, < 1.0 = more deterministic, > 1.0 = more random)
        repetition_penalty: Penalty for repeating tokens (1.0 = no penalty, > 1.0 = penalty)
        no_repeat_ngram_size: Size of ngrams that cannot be repeated (0 = no restriction)
        return_dict_in_generate: Whether to return a dict with generation outputs
        output_logits: Whether to output logits for each generation step
        output_scores: Whether to output scores for each generation step
        use_latent_gist_embedding: Whether to use latent gist embedding
    Returns:
        If return_dict_in_generate=True:
            dict with keys: sequences, scores (if output_scores), logits (if output_logits)
        Else:
            generated_ids: Tensor of generated token IDs
            scores: List of logits for each generation step (if output_scores)
    """
    
    # Ensure input_ids is on the right device and has the right shape
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    input_ids = input_ids.to(model.device)
    
    if max_new_tokens is None and max_length is None:
        raise ValueError("Either max_new_tokens or max_length must be provided")

    if max_new_tokens is not None:
        max_length = max_new_tokens + input_ids.shape[-1]
    else:
        max_new_tokens = max_length - input_ids.shape[-1]

    dprint("Model device:", model.device)
    dprint("Input ids device:", input_ids.device)
    
    gist_token_tensor = torch.tensor(gist_token_ids).unsqueeze(0).to(input_ids.device)
    end_gist_token_tensor = torch.tensor([end_gist_token_id]).unsqueeze(0).to(input_ids.device)

    current_input_length = [input_ids.size(1)] * input_ids.size(0)

    torch.cuda.empty_cache()
    scores = []
    logits = []
    
    removed_gist_intervals = set()
    encountered_gist_intervals = set()
    encountered_math_intervals = set()
    gist_removal_offset = 0
    generated_ids = None

    collected_embeddings = []

    if "sink" in attention_pattern:
        cache_removal_initial_position = 1
    elif "input" in attention_pattern:
        cache_removal_initial_position = current_input_length[0]
    else:
        raise ValueError(f"Invalid attention pattern: {attention_pattern}")

    # Initialize logits processors
    logits_processors = LogitsProcessorList()

    if temperature != 0.0:
        logits_processors.append(TemperatureLogitsWarper(temperature))

    if repetition_penalty != 1.0:
        logits_processors.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))

    if no_repeat_ngram_size > 0:
        logits_processors.append(NoRepeatNGramLogitsProcessor(no_repeat_ngram_size))

    # Main generation loop

    # 1. Initialize model inputs and generation mode
    original_ids = input_ids.clone()

    is_in_latent_gist_mode = False
    latent_gist_step = None 
    last_token_hidden_states = None

    # 2. Instantiate DynamicCache
    past_key_values = DynamicCache()

    # 3. Generation loop
    for generation_step in range(max_new_tokens):
        
        # 4. Create the attention mask for the next token
        if generation_step == 0 or (generation_step > 0 and input_ids.shape[-1] > 1):
            attention_mask = (
                make_multi_block_multi_gist_mask_efficient_v2(
                    original_ids,
                    gist_token_ids,
                    tokenizer.pad_token_id,
                    attention_pattern=attention_pattern,
                    gist_size=gist_size,
                    input_context_positions=current_input_length,
                    dtype=torch.float32,
                    keep_math_span=keep_math_span,
                    math_start_token=math_start_token,
                    math_end_token=math_end_token,
                )[:, :, -input_ids.shape[-1]:, :]
                .to(model.device)
                .type(model.dtype)
            )
        else:
            attention_mask = (
                make_semi_causal_multi_block_multi_gist_mask_inference_v2(
                    original_ids,
                    gist_token_ids,
                    pad_token=tokenizer.pad_token_id,
                    begin_gist_token_id=begin_gist_token_id,
                    attention_pattern=attention_pattern,
                    gist_size=gist_size,
                    input_context_positions=current_input_length,
                    dtype=torch.float32,
                    semi_causal_mode=semi_causal_mode,
                    keep_math_span=keep_math_span,
                    math_start_token=math_start_token,
                    math_end_token=math_end_token,
                )
                .to(model.device)
                .type(model.dtype)
            )
        
        # 4.1. Modify the attention mask given the removed gist intervals
        if generation_step > 0 and remove_intermediate_kvcache:
            # After the kvcache removal, we also need to cut the attention mask as well
            # Since attention mask is created every time, we can simply cut it every time
            # TODO This might not be the most efficient way,
            attention_mask_filter = torch.ones(attention_mask.shape[-1], dtype=torch.bool, device=attention_mask.device)
            for start, end in removed_gist_intervals:
                attention_mask_filter[start:end] = False
            attention_mask = attention_mask[:, :, :, attention_mask_filter]

        # 5. Forward pass using the current input embeds
        # 5.1. Obtain the current input embeds given the gist mode 
        if not is_in_latent_gist_mode:
            current_input_embeds = model.model.embed_tokens(input_ids)
        else:
            # print(f"[{generation_step}] collected_embeddings: {collected_embeddings[-1].shape}")
            current_input_embeds = collected_embeddings[-1].unsqueeze(1)
            if logit_averaging:
                original_input_embeds = model.model.embed_tokens(input_ids)
                current_input_embeds = original_input_embeds * logit_averaging_weight + current_input_embeds * (1 - logit_averaging_weight)

        # 5.2. After the forward pass, change the state if the last token is the begin gist token
        if input_ids[0, -1] == begin_gist_token_id:
            # dprint(f"[{generation_step}] Begin gist token detected")
            assert input_ids.shape[-1] == 1, "The input ids should be a single token"
            is_in_latent_gist_mode = True 
            latent_gist_step = 0

        if remove_intermediate_kvcache:
            position_ids = torch.arange(
                original_ids.size(1) - current_input_embeds.size(1),
                original_ids.size(1),
                device=original_ids.device,
            ).unsqueeze(0)
        else:
            position_ids = None

        # 5.3. Forward pass using the current input embeds
        with torch.no_grad():
            outputs = model(
                input_ids=None,
                inputs_embeds=current_input_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                output_hidden_states=True,
                past_key_values=past_key_values,
                use_cache=True,
            )

        # 6. Get the next token and outputs 
        next_token_logits = outputs.logits[:, -1, :]
        if output_logits:
            logits.append(next_token_logits.clone())

        if os.environ.get("DEBUG", "0") == "2":
            topk_vals = next_token_logits[0].topk(5)
            tokens = tokenizer.convert_ids_to_tokens(topk_vals.indices)
            token_ids = topk_vals.indices
            print(f"[{generation_step:02d}] " + "\t".join([f"{token:>15}({token_id:5d}): {val:.2f}" for token, token_id, val in zip(tokens, token_ids, topk_vals.values)]))
            
        # 6.1. Get the next latent states and store it if needed 
        if is_in_latent_gist_mode:
            if latent_gist_step >= gist_size:
                is_in_latent_gist_mode = False
                latent_gist_step = None
                next_token_id = end_gist_token_tensor
            else:
                next_token_id = gist_token_tensor[:, latent_gist_step:latent_gist_step+1]
                latent_gist_step += 1
                
                # Obtain latent gist embedding
                if hasattr(outputs, "last_hidden_state"):
                    last_hidden_states = outputs.last_hidden_state
                else:
                    last_hidden_states = outputs.hidden_states[-1]
                
                last_token_hidden_states = last_hidden_states[:, -1:, :] # (batch_size, 1, hidden_size)

                if logit_mixing:
                    if logit_mixing_topk is None:
                        last_token_hidden_states = F.softmax(next_token_logits / logit_mixing_temperature, dim=-1) @ model.model.embed_tokens.weight 
                    else:
                        top_k_logits = next_token_logits.clone()
                        top_k_values, top_k_indices = torch.topk(next_token_logits, logit_mixing_topk, dim=-1)
                        mask = torch.full_like(top_k_logits, float('-inf'))
                        mask.scatter_(-1, top_k_indices, top_k_values)
                        next_token_prob = F.softmax(mask / logit_mixing_temperature, dim=-1)
                        last_token_hidden_states = next_token_prob @ model.model.embed_tokens.weight 

                elif use_latent_gist_embedding:
                    embed_input = last_token_hidden_states.squeeze(1) # (batch_size, hidden_size)
                    projected_additional = model.model.additional_embed_projection(embed_input)
                    last_token_hidden_states = projected_additional # (batch_size, 1, hidden_size)

                if save_intermediate_embeddings:
                    collected_embeddings.append(last_token_hidden_states)
                else:
                    collected_embeddings = [last_token_hidden_states]

        else:
            # Apply logits processors
            if len(logits_processors) > 0:
                input_ids_for_processors = original_ids.to(dtype=torch.long)
                next_token_logits = logits_processors(input_ids_for_processors, next_token_logits)

            if temperature == 0.0:
                # Deterministic generation
                next_token_id = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
            else:
                # Sampling
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token_id = torch.multinomial(probs, num_samples=1)

        if output_scores:
            scores.append(next_token_logits)

        # 7. The `past_key_values` are automatically updated by the model
        past_key_values = outputs.past_key_values

        # 8. Append the new token to the generated sequence
        if generated_ids is None:
            generated_ids = next_token_id
        else:
            generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)

        # Tracks the generation length as well
        original_ids = torch.cat([original_ids, next_token_id], dim=-1)

        # 9. Reduce the cache if needed:
        # If and only if the previous token is the last gist token:
        #
        # Consider the following cases:
        #
        # CASE 1: When the next token is the first gist token
        #         In this case, we still use the full attention
        #
        # CASE 2: When the next token is the last gist token
        #         Still, we are in the gist attention mode
        #
        # CASE 3: When the input token is the last gist token
        #         Still, we are in the gist attention mode;
        #         But, it's the last step of the gist attention mode and we can remove the context
        #         from the cache for the next step generation
        if remove_intermediate_kvcache:
            if generation_step == 0:
                # Check if both the first and last gist token are in the input_ids
                has_first_gist_in_input = torch.any(torch.isin(input_ids[0], gist_token_ids[0]))
                has_last_gist_in_input = torch.any(torch.isin(input_ids[0], gist_token_ids[-1]))
                has_gist_in_input = has_first_gist_in_input and has_last_gist_in_input

            if original_ids.size(1) > 1 and (
                input_ids[0, -1] == gist_token_ids[-1] or (generation_step == 0 and has_gist_in_input)
            ):

                gist_intervals = obtain_gist_intervals(
                    original_ids,
                    gist_token_ids,
                    cache_removal_initial_position,
                )
                
                if keep_math_span:  
                    math_content_intervals = obtain_math_content_intervals(
                        original_ids,
                        math_start_token,
                        math_end_token,
                    )

                    new_gist_intervals = [interval for interval in gist_intervals if interval not in encountered_gist_intervals]
                    new_math_content_intervals = [interval for interval in math_content_intervals if interval not in encountered_math_intervals]
                    
                    encountered_gist_intervals.update(new_gist_intervals)
                    encountered_math_intervals.update(new_math_content_intervals)

                    gist_intervals = cut_gist_spans_by_math_spans(new_gist_intervals, new_math_content_intervals)

                    dprint(f"[{generation_step}] New gist intervals: {new_gist_intervals}")
                    dprint(f"[{generation_step}] New math content intervals: {new_math_content_intervals}")
                    dprint(f"[{generation_step}] Gist intervals: {gist_intervals}")

                gist_intervals_to_remove = [ele for ele in gist_intervals if ele not in removed_gist_intervals]

                # We need to remove from the back
                for start, end in gist_intervals_to_remove:
                    relative_start, relative_end = (
                        start - gist_removal_offset,
                        end - gist_removal_offset,
                    )
                    past_key_values = reduce_cache(past_key_values, relative_start, relative_end)
                    # print(past_key_values.key_cache[0].shape, past_key_values.value_cache[0].shape)
                    removed_gist_intervals.add((start, end))

                    # We need to update the last removed gist interval after all the previous steps
                    gist_removal_offset += end - start

        dprint(f"[{generation_step}] Next token:{tokenizer.decode(next_token_id.squeeze(-1))}, removed gist intervals: {removed_gist_intervals}")
        
        # 10. Update input_ids and attention_mask for the next iteration
        input_ids = next_token_id

        # 11. Stop if EOS token is generated
        if next_token_id.item() == tokenizer.eos_token_id:
            break

    torch.cuda.empty_cache()

    # Return the results based on configuration
    if return_dict_in_generate:
        result = GenerateDecoderOnlyOutput(
            sequences=original_ids,
            scores=scores if output_scores else None,
            logits=logits if output_logits else None,
        )
        return result
    else:
        if output_scores:
            return original_ids, scores
        else:
            return original_ids

@register_model("gist_fast")
class GISTFastLM(GISTLM):
    """
    Inherited from GISTLM to support fast generation.
    """

    def __init__(self, latent_gist_mode=False, add_latent_gist_embedding=False, 
                 keep_math_span=False, math_start_token="<math>", math_end_token="</math>",
                 *args, **kwargs):
        self.add_latent_gist_embedding = add_latent_gist_embedding
        self.keep_math_span = keep_math_span
        self.math_start_token = math_start_token
        self.math_end_token = math_end_token
        
        pretrained = kwargs.get("pretrained", "")
        print(f"pretrained: {pretrained}")
        if add_latent_gist_embedding:
            if "qwen3" in pretrained.lower():
                from lm_eval.models.monkey_patching_with_weight_modification_with_Qwen3 import apply_qwen_latent_embedding_patch
                apply_qwen_latent_embedding_patch()
                dprint("Applied Qwen3 latent embedding patch")
            else:   
                from lm_eval.models.monkey_patching_with_weight_modification import apply_qwen_latent_embedding_patch
                apply_qwen_latent_embedding_patch()
            dprint("Applied Qwen latent embedding patch")
            
        self.latent_gist_mode = latent_gist_mode
        super().__init__(*args, **kwargs)
        
        # Convert math tokens to token IDs if math span is enabled
        if self.keep_math_span:
            self.math_start_token_id = self.tokenizer.convert_tokens_to_ids(self.math_start_token)
            self.math_end_token_id = self.tokenizer.convert_tokens_to_ids(self.math_end_token)
        else:
            self.math_start_token_id = None
            self.math_end_token_id = None

    def _model_generate(self, context, max_length, stop, **generation_kwargs):
        # temperature = 0.0 if not set
        # if do_sample is false and temp==0.0:
        # remove temperature, as do_sample=False takes care of this
        # and we don't want a warning from HF
        generation_kwargs["temperature"] = generation_kwargs.get("temperature", 0.0)
        do_sample = generation_kwargs.get("do_sample", None)

        # The temperature has to be a strictly positive float -- if it is 0.0, use greedy decoding strategies
        if generation_kwargs.get("temperature") == 0.0 and do_sample is None:
            generation_kwargs["do_sample"] = do_sample = False

        if do_sample is False and generation_kwargs.get("temperature") == 0.0:
            generation_kwargs.pop("temperature")

        if int(os.getenv("O1INFERENCE", 0)):
            print("O1INFERENCE is set")
            stopping_criteria = None
        else:
            stopping_criteria = stop_sequences_criteria(self.tokenizer, stop, context.shape[1], context.shape[0])

        logits_processors = [
            GistTokenProcessor(
                gist_token_ids=self.gist_token_ids,
                gist_size=self.gist_size,
                penalty=-float("inf"),
            )
        ]

        if (
            generation_kwargs.get("repetition_penalty", None) is not None
            or self.model.generation_config.repetition_penalty is not None
        ):
            repetition_penalty = generation_kwargs.get("repetition_penalty", self.model.generation_config.repetition_penalty)
            logits_processors.append(
                GistRepetitionPenaltyLogitsProcessor(
                    penalty=repetition_penalty,
                    gist_token_ids=self.gist_token_ids,
                )
            )
            if generation_kwargs.get("repetition_penalty"):
                generation_kwargs.pop("repetition_penalty")
            self.model.generation_config.repetition_penalty = None
            if self.is_first:
                print(f"Repetition penalty set to {repetition_penalty} and uses GistRepetitionPenaltyLogitsProcessor")

        self.model.current_input_length = [context.shape[1]] * context.shape[0]
        if context.shape[0] > 1:
            warnings.warn("Context length more than 1 may cause problems")

        # output = self.model.generate(
        #     input_ids=context,
        #     max_length=max_length,
        #     stopping_criteria=stopping_criteria,
        #     pad_token_id=self.tokenizer.pad_token_id,
        #     use_cache=True,
        #     logits_processor=logits_processors,
        #     **generation_kwargs,
        # )

        if self.manual_insert_gist_tokens:

            if self.latent_gist_mode:
                print("using fast_gist_generate_with_latent_gist_tokens_v5")
                output = fast_gist_generate_with_latent_gist_tokens_v5(
                    model=self.model,
                    tokenizer=self.tokenizer,
                    input_ids=context,
                    attention_pattern=self.attention_pattern,
                    gist_size=self.gist_size,
                    gist_token_ids=self.gist_token_ids,
                    max_length=max_length,
                    repetition_penalty=generation_kwargs.get("repetition_penalty", 1.0),
                    begin_gist_token_id=self.tokenizer.convert_tokens_to_ids(BEGIN_GIST_TOKEN),
                    end_gist_token_id=self.tokenizer.convert_tokens_to_ids(END_GIST_TOKEN),
                    temperature=generation_kwargs.get("temperature", 0.0),
                    semi_causal_mode=generation_kwargs.get("semi_causal_mode", False),
                    use_latent_gist_embedding=self.add_latent_gist_embedding,
                    logit_mixing=generation_kwargs.get("logit_mixing", False),
                    logit_averaging=generation_kwargs.get("logit_averaging", False),
                    logit_averaging_weight=generation_kwargs.get("logit_averaging_weight", 0.1),
                    logit_mixing_temperature=generation_kwargs.get("logit_mixing_temperature", 1.0),
                    logit_mixing_topk=generation_kwargs.get("logit_mixing_topk", None),
                    save_intermediate_embeddings=generation_kwargs.get("save_intermediate_embeddings", False),
                    remove_intermediate_kvcache=generation_kwargs.get("remove_intermediate_kvcache", False),
                    keep_math_span=self.keep_math_span,
                    math_start_token=self.math_start_token_id,
                    math_end_token=self.math_end_token_id,
                )
            else:
                print("using fast_gist_generate_with_manual_insert_gist_tokens")
                
                # Check any not used generation kwargs
                for key, value in generation_kwargs.items():
                    if key not in ["max_length", "no_repeat_ngram_size", "temperature", "repetition_penalty", "save_intermediate_embeddings", "customize_position_ids", "remove_intermediate_kvcache"]:
                        print(f"Warning: {key}: {value} is not used in fast_gist_generate_with_manual_insert_gist_tokens")

                output = fast_gist_generate_with_manual_insert_gist_tokens(
                    model=self.model,
                    tokenizer=self.tokenizer,
                    input_ids=context,
                    attention_pattern=self.attention_pattern,
                    gist_size=self.gist_size,
                    gist_token_ids=self.gist_token_ids,
                    begin_gist_token_id=self.tokenizer.convert_tokens_to_ids(BEGIN_GIST_TOKEN),
                    end_gist_token_id=self.tokenizer.convert_tokens_to_ids(END_GIST_TOKEN),
                    max_length=max_length,
                    temperature=generation_kwargs.get("temperature", 0.0),
                    repetition_penalty=generation_kwargs.get("repetition_penalty", 1.0),
                    no_repeat_ngram_size=generation_kwargs.get("no_repeat_ngram_size", 0),
                    customize_position_ids=generation_kwargs.get("customize_position_ids", False),
                    remove_intermediate_kvcache=generation_kwargs.get("remove_intermediate_kvcache", False),
                    keep_math_span=self.keep_math_span,
                    math_start_token=self.math_start_token_id,
                    math_end_token=self.math_end_token_id,
                )
        else:
            output = fast_gist_generate(
                model=self.model,
                tokenizer=self.tokenizer,
                input_ids=context,
                attention_pattern=self.attention_pattern,
                gist_size=self.gist_size,
                max_new_tokens=max_length,
                gist_token_ids=self.gist_token_ids,
                temperature=generation_kwargs.get("temperature", 1.0),
                repetition_penalty=generation_kwargs.get("repetition_penalty", 1.0),
                no_repeat_ngram_size=generation_kwargs.get("no_repeat_ngram_size", 0),
            )

        print("===" * 5 + "Generation" + "===" * 5)
        self.visualize_output(output[0])
        print("===" * 5 + "==========" + "===" * 5)

        return output
