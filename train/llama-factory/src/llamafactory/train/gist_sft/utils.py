# Copyright (c) Meta Platforms, Inc. and affiliates.

import random
import os 
import itertools
import warnings
from typing import Any, Dict, List, Optional, Union

import nltk
import numpy as np
import torch
from trl.trainer.utils import DataCollatorForCompletionOnlyLM

# Download required NLTK data (run once)
try:
    nltk.data.find("punkt")
except LookupError:
    nltk.download("punkt_tab")
    nltk.download("punkt")


def get_gist_tokens(num_tokens: int, gist_token_base: str) -> list[str]:
    """Generate numbered gist tokens starting from 1."""
    return [gist_token_base.format(i=i+1) for i in range(num_tokens)]


def format_func(
    example: Dict[str, Any],
    gist_tokens: list[str],
    instruction_template: str,
    response_template: str,
    eos_token: str,
    insert_gist_token_in_input: bool,
    wrap_space: bool = False,
    gist_size: int = 1,  # the number of consecutive gist tokens to treat as a single gist token
    split_delimiter: str = "sentence",
    wrap_gist_token: Optional[str] = None,
    insert_gist_token: bool = True,
):
    """
    The format function inserts the gist tokens at the sentence boundaries or newlines.
    Now supports numbered gist tokens (<|gist-1|>, <|gist-2|>, etc.) used in sequence.
    """
    gist_token = "".join(gist_tokens[:gist_size])

    if wrap_space:
        warnings.warn("wrap_space is deprecated. Use wrap_gist_token instead.")

    if wrap_gist_token:
        gist_token = wrap_gist_token.format(gist_token=gist_token)

    if split_delimiter == "newlines":
        gist_token = f"{gist_token.rstrip()}\n\n"
    elif split_delimiter == "newline":
        gist_token = f"{gist_token.rstrip()}\n"

    # Get the text from the example
    text = example["text"]

    # First split based on response template
    prompt, response = text.split(response_template)

    if insert_gist_token_in_input:
        instruction, user_query = prompt.split(instruction_template)

        if split_delimiter == "newline":
            sentences = user_query.split('\n')
        elif split_delimiter == "newlines":
            sentences = user_query.split('\n\n')
        else:
            sentences = nltk.sent_tokenize(user_query)

        # Join sentences with the gist boundary token
        modified_text = sentences[0]

        # Add gist tokens between sentences but not at the end
        for sentence in sentences[1:]:
            if insert_gist_token:
                modified_text += f"{gist_token}{sentence}"
            else:
                modified_text += f"{sentence}"

        prompt = instruction + instruction_template + modified_text

    prompt = prompt + response_template

    # Split into sentences or lines
    if split_delimiter == "newline":
        sentences = response.split('\n')
    elif split_delimiter == "newlines":
        sentences = response.split('\n\n')
    else:
        sentences = nltk.sent_tokenize(response)

    # Join sentences with the gist boundary token
    modified_text = prompt + f"{gist_token}".strip()

    for i, sentence in enumerate(sentences):
        modified_text += sentence
        if i < len(sentences) - 1:
            if len(sentence) >= 5:
                # we don't add gist token for super short sentence segments.
                # e.g., a bullet point "2."
                if insert_gist_token:
                    modified_text += f"{gist_token}"
        
        # For the last sentence, we should add the gist token before the eos token
        # if sentence.strip().endswith(eos_token):
        #     modified_text = modified_text.replace(eos_token, f"{gist_token}{eos_token}")

    # If there are any remaining new lines
    if split_delimiter == "sentence":
        segments = modified_text.split("\n")
        final_text = ""
        for segment in segments:
            # if the segment ends with something like ":", "$", ".", "?", "!", ";"
            # We insert the gist token at the end of the segment
            if insert_gist_token and segment.strip().endswith((":", "$", ".", "?", "!", ";")):
                final_text += segment + f"{gist_token.rstrip()}\n"
            else:
                final_text += segment + "\n"
    else:
        final_text = modified_text

    # Return formatted example
    return {"text": final_text}


## Utility functions for creating gist masks


# Start of legacy code
def make_local_gisting_mask_M1(
    inputs: torch.Tensor,
    gist_token: int,
    pad_token: Optional[int] = None,
    dtype=torch.int64,
) -> torch.Tensor:
    """Creates M1: Local gisting structure mask.
    Each token (including gist tokens) can attend causally within their block.
    A block is defined as all tokens from after the previous gist token up to and including the current gist token.
    Args:
        inputs: tensor of shape (batch_size, seq_len)
        gist_token: the integer id of the gist token
        pad_token: if supplied, mask out where inputs == pad_token
        dtype: the dtype of the mask, default int64
    Returns:
        The M1 mask of shape (batch_size, 1, seq_len, seq_len)
    """
    batch_size, seq_len = inputs.shape
    device = inputs.device
    # Initialize mask with zeros
    mask = torch.zeros((batch_size, seq_len, seq_len), dtype=torch.bool, device=device)
    # Process each sequence in the batch
    for b in range(batch_size):
        seq = inputs[b]
        gist_positions = (seq == gist_token).nonzero().squeeze(-1)
        if len(gist_positions) == 0:
            # No gist tokens - use causal mask
            mask[b] = torch.tril(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
            )
            continue
        # Process each position and determine what it can attend to
        for pos in range(seq_len):
            # Find the previous gist token (or start of sequence)
            prev_gists = gist_positions[gist_positions < pos]
            if len(prev_gists) > 0:
                block_start = prev_gists[-1] + 1  # After the last previous gist
            else:
                block_start = 0  # Start of sequence
            # Find the next gist token (or current position if it's a gist)
            next_gists = gist_positions[gist_positions >= pos]
            if len(next_gists) > 0:
                block_end = next_gists[0] + 1  # Include the gist token
            else:
                block_end = seq_len  # End of sequence
            # Current position can attend causally within its block
            for attend_pos in range(block_start, min(pos + 1, block_end)):
                mask[b, pos, attend_pos] = True
    # Add head dimension and handle padding
    mask = mask.unsqueeze(1)
    if pad_token is not None:
        pad_mask = (inputs != pad_token).unsqueeze(1).unsqueeze(1)
        mask = mask & pad_mask
    return mask.type(dtype)


def make_cross_gisting_mask_M2(
    inputs: torch.Tensor,
    gist_token: int,
    pad_token: Optional[int] = None,
    dtype=torch.int64,
) -> torch.Tensor:
    """Creates M2: Cross gisting structure mask.

    Tokens can attend to all previous gist tokens.

    Args:
        inputs: tensor of shape (batch_size, seq_len)
        gist_token: the integer id of the gist token
        pad_token: if supplied, mask out where inputs == pad_token
        dtype: the dtype of the mask, default int64

    Returns:
        The M2 mask of shape (batch_size, 1, seq_len, seq_len)
    """
    batch_size, seq_len = inputs.shape
    device = inputs.device

    # Find all gist positions
    is_gist = inputs == gist_token

    # Create position matrices
    positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)

    # For each position, create mask for all previous gist tokens
    # Use broadcasting: (batch, seq_len, 1) > (batch, 1, seq_len)
    row_pos = positions.unsqueeze(2)  # (batch, seq_len, 1)
    col_pos = positions.unsqueeze(1)  # (batch, 1, seq_len)

    # Mask where column is a gist token and comes before the row position
    mask = is_gist.unsqueeze(1) & (col_pos < row_pos)

    # Add head dimension and handle padding
    mask = mask.unsqueeze(1)
    if pad_token is not None:
        pad_mask = (inputs != pad_token).unsqueeze(1).unsqueeze(1)
        mask = mask & pad_mask

    return mask.type(dtype)


def make_previous_gist_mask_M3(
    inputs: torch.Tensor,
    gist_token: int,
    pad_token: Optional[int] = None,
    dtype=torch.int64,
) -> torch.Tensor:
    """Creates M3: Previous gist positions mask to be removed.

    Gist tokens can attend to previous gist tokens (to be subtracted from M2).

    Args:
        inputs: tensor of shape (batch_size, seq_len)
        gist_token: the integer id of the gist token
        pad_token: if supplied, mask out where inputs == pad_token
        dtype: the dtype of the mask, default int64

    Returns:
        The M3 mask of shape (batch_size, 1, seq_len, seq_len)
    """
    batch_size, seq_len = inputs.shape
    device = inputs.device

    # Find all gist positions
    is_gist = inputs == gist_token

    # Create position matrices
    positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)

    # For each position, create mask for all previous gist tokens
    row_pos = positions.unsqueeze(2)  # (batch, seq_len, 1)
    col_pos = positions.unsqueeze(1)  # (batch, 1, seq_len)

    # Mask where:
    # - Row is a gist token
    # - Column is a gist token
    # - Column comes before row
    mask = is_gist.unsqueeze(2) & is_gist.unsqueeze(1) & (col_pos < row_pos)

    # Add head dimension and handle padding
    mask = mask.unsqueeze(1)
    if pad_token is not None:
        pad_mask = (inputs != pad_token).unsqueeze(1).unsqueeze(1)
        mask = mask & pad_mask

    return mask.type(dtype)


def make_multi_block_gist_mask_decomposed(
    inputs: torch.Tensor,
    gist_token: int,
    pad_token: Optional[int] = None,
    dtype=torch.int64,
) -> torch.Tensor:
    """Creates the final multi-block gist mask using M1 & (M2 - M3).

    Args:
        inputs: tensor of shape (batch_size, seq_len)
        gist_token: the integer id of the gist token
        pad_token: if supplied, mask out where inputs == pad_token
        dtype: the dtype of the mask, default int64

    Returns:
        The final mask of shape (batch_size, 1, seq_len, seq_len)
    """
    M1 = make_local_gisting_mask_M1(inputs, gist_token, pad_token, torch.bool)
    M2 = make_cross_gisting_mask_M2(inputs, gist_token, pad_token, torch.bool)
    M3 = make_previous_gist_mask_M3(inputs, gist_token, pad_token, torch.bool)

    # Final mask: M1 | (M2 & ~M3)
    final_mask = M1 | (M2 & ~M3)

    if dtype == torch.bool:
        return final_mask
    elif dtype == torch.float32:
        min_dtype = torch.finfo(dtype).min
        return torch.where(final_mask, 0.0, min_dtype)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")


def make_multi_block_gist_mask_efficient(
    inputs: torch.Tensor,
    gist_token: int,
    pad_token: Optional[int] = None,
    attention_pattern: Optional[str] = "gist",
    dtype=torch.int64,
) -> torch.Tensor:
    """Creates M1: Local gisting structure mask.
    Each token (including gist tokens) can attend causally within their block.
    A block is defined as all tokens from after the previous gist token up to and including the current gist token.
    Args:
        inputs: tensor of shape (batch_size, seq_len)
        gist_token: the integer id of the gist token
        pad_token: if supplied, mask out where inputs == pad_token
        dtype: the dtype of the mask, default int64
    Returns:
        The M1 mask of shape (batch_size, 1, seq_len, seq_len)
    """
    device = inputs.device
    batch_size, seq_len = inputs.shape

    # Firstly create a dummy causal mask
    mask = torch.full((seq_len, seq_len), 0, dtype=torch.bool, device=device)
    mask_cond = torch.arange(mask.size(-1), device=device)
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 1)
    mask = mask[None, None, :, :].expand(batch_size, 1, seq_len, seq_len)

    # Then modify the casual mask for the gist tokens
    for batch_index in range(batch_size):
        seq = inputs[batch_index]
        gist_positions = (seq == gist_token).nonzero().squeeze(-1).tolist()

        if len(gist_positions) == 0:
            continue

        # Step 1: Remove the gist block
        for start, end in zip(gist_positions, gist_positions[1:] + [seq_len]):
            mask[batch_index, 0, start + 1 : end + 1, : start + 1] = 0

        if attention_pattern == "m1":
            continue

        # Step 2: Add back the text to gist dependencies
        for gist_pos in gist_positions:
            mask[batch_index, 0, gist_pos:, gist_pos] = 1

        # Step 3: Remove the cross gist dependencies
        for prev_gist_pos, cur_gist_pos in zip(gist_positions[:-1], gist_positions[1:]):
            mask[batch_index, 0, cur_gist_pos, : prev_gist_pos + 1] = 0

        # Base case for debugging
        # if len(gist_positions) == 1:
        #     mask[batch_index, 0, gist_positions[0]:, :gist_positions[0]] = 0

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

# End of legacy code


# Gist attention patterns
# Main patterns:
# 1. gist: the original gist attention pattern
# 2. cross_gist: the gist tokens can attend to all the previous gist tokens

# Pattern Modifiers:
# 1. sink: all the tokens can attend to the first token
# 2. input: all the tokens can attend to the input context tokens

def make_multi_block_multi_gist_mask_efficient(
    inputs: torch.Tensor,
    gist_token_ids: list[int],
    pad_token: Optional[int] = None,
    attention_pattern: Optional[str] = "gist",
    gist_size: Optional[int] = 1,
    input_context_positions: Optional[List[int]] = None,
    dtype=torch.int64,
) -> torch.Tensor:
    """Different from make_multi_block_gist_mask_efficient,
    this function can handle multiple numbered gist tokens in a single block.
    Now supports numbered gist tokens (<|gist-1|>, <|gist-2|>, etc.).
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

    # Firstly create a dummy causal mask
    mask = torch.full((seq_len, seq_len), 0, dtype=torch.bool, device=device)
    mask_cond = torch.arange(mask.size(-1), device=device)
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 1)
    mask = mask[None, None, :, :].expand(batch_size, 1, seq_len, seq_len)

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
            assert (block[-1] == block[0] + gist_size - 1), f"Gist tokens in block {j} {block} are not consecutive"

        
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
            mask[batch_index, 0, input_context_positions[batch_index]:, :input_context_positions[batch_index]] = 1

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
        assert math_start_token is not None and math_end_token is not None, \
            "Math start and end tokens must be provided when keep_math_span=True"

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
            assert (block[-1] == block[0] + gist_size - 1), f"Gist tokens in block {j} {block} are not consecutive"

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
            mask[batch_index, 0, input_context_positions[batch_index]:, :input_context_positions[batch_index]] = 1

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


## Data collator for gisting


class DataCollatorForGistingLM(DataCollatorForCompletionOnlyLM):
    """
    Enhanced data collator that extends DataCollatorForCompletionOnlyLM with sentence boundary token insertion
    and custom attention mask modification.

    Additional features:
    - Inserts special tokens at sentence boundaries (periods) in response text
    - Applies custom attention mask modifications
    - Uses NLTK for sentence boundary detection
    - Supports numbered gist tokens (<|gist-1|>, <|gist-2|>, etc.)

    Args:
        gist_tokens (`list[str]`): List of special tokens to insert at sentence boundaries
        gist_insert_strategy (`str`, defaults to `'nltk'`): Strategy for inserting gist tokens.
            Can be 'nltk' for NLTK sentence tokenizer or 'period' for simple period detection
        **kwargs: Arguments passed to parent DataCollatorForCompletionOnlyLM
    """

    def __init__(
        self,
        gist_tokens: list[str],
        attention_pattern: Optional[str] = "gist",
        gist_size: Optional[int] = 1,
        no_loss_on_gist_tokens: bool = False,
        use_gist_position_ids: Optional[str] = None,
        keep_math_span: bool = False,
        math_start_token: Optional[str] = None,
        math_end_token: Optional[str] = None,
        use_mask_version: str = "v1",
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.gist_tokens = gist_tokens
        self.attention_pattern = attention_pattern
        self.gist_size = gist_size
        # assert attention_pattern in [
        #     "gist",
        #     "m1",
        # ], "Attention pattern must be one of 'gist' or 'm1'"

        # Get the token IDs for the sentence boundary tokens
        # Add the tokens to tokenizer if they don't exist
        self.gist_token_ids = []
        for gist_token in gist_tokens:
            if gist_token not in self.tokenizer.get_vocab():
                self.tokenizer.add_tokens([gist_token])
                token_id = self.tokenizer.convert_tokens_to_ids(gist_token)
                self.gist_token_ids.append(token_id)
                warnings.warn(f"Adding gist token {gist_token} to the vocabulary")
            else:
                token_id = self.tokenizer.convert_tokens_to_ids(gist_token)
                self.gist_token_ids.append(token_id)

        self.gist_token_id_min = min(self.gist_token_ids)
        self.gist_token_id_max = max(self.gist_token_ids)
        assert self.gist_token_id_max - self.gist_token_id_min + 1 == len(
            self.gist_token_ids
        ), "Gist token IDs must be consecutive"

        # For backward compatibility, keep the first gist token ID as the main one
        self.gist_token_id = self.gist_token_ids[0] if self.gist_token_ids else None
        self.no_loss_on_gist_tokens = no_loss_on_gist_tokens
        self.use_gist_position_ids = use_gist_position_ids
        
        # Math span handling
        self.keep_math_span = keep_math_span
        self.use_mask_version = use_mask_version
        self.math_start_token_id = None
        self.math_end_token_id = None
        
        if keep_math_span: 
            assert use_mask_version == "v2", "Math span preservation is only supported for v2 mask version"

        if keep_math_span and use_mask_version == "v2":
            assert math_start_token is not None and math_end_token is not None, \
                "Math start and end tokens must be provided when keep_math_span=True"
            
            # Add math tokens to tokenizer if they don't exist
            for token in [math_start_token, math_end_token]:
                if token not in self.tokenizer.get_vocab():
                    self.tokenizer.add_tokens([token])
                    warnings.warn(f"Adding math token {token} to the vocabulary")
            
            self.math_start_token_id = self.tokenizer.convert_tokens_to_ids(math_start_token)
            self.math_end_token_id = self.tokenizer.convert_tokens_to_ids(math_end_token)

        self.is_first = True

    def _apply_gist_masks(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply gist masks to the batch.
        """
        segments = self.attention_pattern.split("+")
        if len(segments) > 1 and segments[1] == "input":
            if self.response_template is None:
                warnings.warn("Input context position is not provided, using the first token as the input context position")
                input_context_positions = [0] * len(batch["input_ids"])
            else: 
                input_context_positions = []
                for i in range(len(batch["input_ids"])):
                    current_input_context_position = 0
                    for assistant_idx in np.where(batch["input_ids"][i] == self.response_token_ids[0])[0]:
                        # find the indexes of the start of a response.
                        if (
                            self.response_token_ids
                            == batch["input_ids"][i][assistant_idx : assistant_idx + len(self.response_token_ids)].tolist()
                        ):
                            current_input_context_position = assistant_idx + len(self.response_token_ids)
                            break 
                    if current_input_context_position == 0:
                        warnings.warn(f"No response found in the input {i}, using the first token as the input context position")
                    input_context_positions.append(current_input_context_position)
        else:
            input_context_positions = None 

        if self.use_mask_version == "v2":
            batch["attention_mask"] = make_multi_block_multi_gist_mask_efficient_v2(
                batch["input_ids"],
                self.gist_token_ids,  # Pass all gist token IDs
                self.tokenizer.pad_token_id,
                attention_pattern=self.attention_pattern,
                gist_size=self.gist_size,
                input_context_positions=input_context_positions,
                keep_math_span=self.keep_math_span,
                math_start_token=self.math_start_token_id,
                math_end_token=self.math_end_token_id,
                dtype=torch.float32,
            )
        else:
            batch["attention_mask"] = make_multi_block_multi_gist_mask_efficient(
                batch["input_ids"],
                self.gist_token_ids,  # Pass all gist token IDs
                self.tokenizer.pad_token_id,
                attention_pattern=self.attention_pattern,
                gist_size=self.gist_size,
                input_context_positions=input_context_positions,
                dtype=torch.float32,
            )

        if self.use_gist_position_ids == "v1":
            batch["position_ids"] = create_gist_position_ids_v1_impl2(
                batch["input_ids"],
                self.gist_token_ids,
                self.attention_pattern,
                self.gist_size,
                input_context_positions,
                self.tokenizer.pad_token_id,
            )

        if self.no_loss_on_gist_tokens:
            gist_token_mask = torch.logical_and(
                (batch["labels"] >= self.gist_token_id_min), 
                (batch["labels"] <= self.gist_token_id_max)
            )
            batch["labels"] = torch.where(gist_token_mask, -100, batch["labels"])

        return batch

    def torch_call(
        self, examples: List[Union[List[int], Any, Dict[str, Any]]]
    ) -> Dict[str, Any]:
        """
        Enhanced torch_call that processes sentence boundaries and applies custom attention modifications.
        """
        # print(len(examples[0]['input_ids']))
        # Call parent's torch_call with modified examples
        batch = super().torch_call(examples)

        # Apply gist masks
        batch = self._apply_gist_masks(batch)

        # Printing only on the first rank 
        if (local_rank:=int(os.environ.get('LOCAL_RANK', 0))) == 0:
            if self.is_first:
                # Check if gist tokens are in the batch
                has_gist = any((batch["input_ids"] == gist_id).any() for gist_id in self.gist_token_ids)
                self.is_first = False
                print("has gist tokens", has_gist)

                if self.use_gist_position_ids == "v1":
                    print("using gist position ids v1")
                    print(batch["input_ids"][:, :500])
                    print(batch["position_ids"][:, :500])

        if self.is_first:
            if self.no_loss_on_gist_tokens:
                # Make sure none of the labels are in the range between gist_token_id_min and gist_token_id_max
                assert torch.all(
                    (batch["labels"] < self.gist_token_id_min) | (batch["labels"] > self.gist_token_id_max)
                ), "Gist tokens should not be in the labels"

        return batch


def visualize_attention_mask(
    inputs: torch.Tensor,
    mask: torch.Tensor,
    gist_tokens: list[int],
    tokens: Optional[List[str]] = None,
    title: str = "",
) -> str:
    """Visualize the attention mask for debugging.
    Args:
        inputs: input tensor of shape (seq_len,) or (1, seq_len)
        mask: attention mask of shape (1, 1, seq_len, seq_len) or (seq_len, seq_len)
        gist_token: the gist token id
        tokens: optional list of token strings for display
        title: optional title for the visualization
    Returns:
        String representation of the mask
    """
    if inputs.dim() == 2:
        inputs = inputs[0]
    if mask.dim() == 4:
        mask = mask[0, 0]
    elif mask.dim() == 3:
        mask = mask[0]
    seq_len = len(inputs)
    if tokens is None:
        tokens = []
        for i, token_id in enumerate(inputs):
            if token_id in gist_tokens:
                tokens.append("G")
            else:
                tokens.append(chr(ord("a") + i % 26))
    # Create header
    result = ""
    if title:
        result += f"{title}\n"
    result += "  " + " ".join(f"{t:1}" for t in tokens) + "\n"
    # Create rows
    for i in range(seq_len):
        row = f"{tokens[i]} "
        for j in range(seq_len):
            symbol = "■" if mask[i, j] else "⬚"
            row += f"{symbol} "
        result += row + "\n"
    return result


def visualize_attention_mask_image(
    attention_mask: torch.Tensor,
    tokens: List[str],
    output_path: Optional[str] = None,
):
    """
    Visualize the attention mask as an image.
    """
    import seaborn as sns
    import matplotlib.pyplot as plt

    length = attention_mask.shape[0]
    transformed_tokens = []
    for token in tokens:
        if token == "\n":
            transformed_tokens.append("\\n")
        elif token == " ":
            transformed_tokens.append("[_]")
        else:
            transformed_tokens.append(token)
    tokens = transformed_tokens

    fig, ax = plt.subplots(figsize=(15, 15), dpi=220)
    sns.heatmap(attention_mask, cbar=False, ax=ax)
    plt.xticks(range(length), tokens, rotation=270, fontsize=6)
    plt.yticks(range(length), tokens, rotation=0, fontsize=6)

    if output_path is not None:
        plt.savefig(output_path)
    else:
        plt.show()


def test_mask_equivalence(
    sample_data,
    tokenizer,
    gist_token_id,
    mode="gist",
    pad_token_id=None,
    num_tests=5,
    batch_sizes=[1, 5, 10],
):
    """
    Test whether make_multi_block_gist_mask_decomposed and make_multi_block_gist_mask_efficient
    produce equivalent results.

    Args:
        sample_data: Dataset or list of samples with 'text' field
        tokenizer: Tokenizer to process text
        gist_token_id: ID of the gist token
        pad_token_id: ID of the pad token (optional)
        num_tests: Number of random samples to test
        batch_sizes: List of batch sizes to test

    Returns:
        bool: True if all tests pass, False otherwise
    """

    all_tests_passed = True

    for test_idx in range(num_tests):
        # Get a random sample
        if hasattr(sample_data, "__getitem__"):
            sample = sample_data[random.randint(0, len(sample_data) - 1)]
        else:
            sample = random.choice(sample_data)

        # Tokenize the sample
        tokenizer_sample = tokenizer(sample["text"])
        inputs = torch.LongTensor(tokenizer_sample["input_ids"]).unsqueeze(0)

        print(f"\nTest {test_idx + 1}:")
        print(f"Sequence length: {inputs.shape[1]}")
        print(f"Number of gist tokens: {(inputs == gist_token_id).sum().item()}")

        # Test different batch sizes
        for batch_size in batch_sizes:
            print(f"  Testing batch size {batch_size}...")

            # Repeat inputs for batch testing
            batch_inputs = inputs.repeat(batch_size, 1)

            try:
                if mode == "gist":
                    # Generate masks using both methods
                    mask_decomposed = make_multi_block_multi_gist_mask_efficient(
                        batch_inputs, gist_token_id, pad_token_id, "gist", 1, torch.bool,
                    )
                    mask_efficient = make_multi_block_gist_mask_efficient(
                        batch_inputs, gist_token_id, pad_token_id, "gist", dtype=torch.bool
                    )
                elif mode == "m1":
                    mask_decomposed = make_local_gisting_mask_M1(
                        batch_inputs, gist_token_id, pad_token_id, torch.bool
                    )
                    mask_efficient = make_multi_block_gist_mask_efficient(
                        batch_inputs,
                        gist_token_id,
                        pad_token_id,
                        attention_pattern="m1",
                        dtype=torch.bool,
                    )

                # Check equivalence
                are_equal = torch.all(mask_decomposed == mask_efficient)

                if are_equal:
                    print(f"    ✓ PASS - Masks are equivalent")
                else:
                    print(f"    ✗ FAIL - Masks differ!")
                    print(f"    Decomposed shape: {mask_decomposed.shape}")
                    print(f"    Efficient shape: {mask_efficient.shape}")

                    # Find where they differ
                    diff_mask = mask_decomposed != mask_efficient
                    diff_count = diff_mask.sum().item()
                    print(f"    Number of differing positions: {diff_count}")

                    # Show a few examples of differences
                    if diff_count > 0:
                        diff_positions = diff_mask.nonzero()[
                            :5
                        ]  # Show first 5 differences
                        print(
                            f"    First few differing positions: {diff_positions.tolist()}"
                        )

                    all_tests_passed = False

            except Exception as e:
                print(f"    ✗ ERROR - Exception occurred: {str(e)}")
                all_tests_passed = False

    print(f"\n{'='*50}")
    if all_tests_passed:
        print("🎉 ALL TESTS PASSED - Functions are equivalent!")
    else:
        print("❌ SOME TESTS FAILED - Functions are NOT equivalent!")
    print(f"{'='*50}")

    return all_tests_passed


def create_gist_position_ids_v1_impl1(
    context: torch.Tensor,
    gist_token_ids: list[int],
    attention_pattern: str,
    gist_size: int,
    input_context_positions: Optional[List[int]] = None,
    pad_token: Optional[int] = None,
): 
    """
    For input tokens that look like the following: 

    [1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0]
    It has a bit of zeros (special gist tokens) inserted between 1s (denoting regular tokens)
    
    It will produce position ids like the following:

    [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 7, 8, 6]
    
    The idea is: 
    1. we break down the inputs into blocks (those which are attended 1s or removed 0s) 
    2. for the attended part, we naturally increment the number 
    3. when we encounter any 0 blocks, we reset the counter of the positions ids to be based on the previous block, and continue the counting for the next block.
    """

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
        
        # create block spans 
        assert gist_blocks[0][0] > 0, "Gist tokens should not be at the beginning of the sequence"

        gist_spans = [(min(block), max(block)+1) for block in gist_blocks]

        gist_indices = list(itertools.chain(*gist_spans))
        block_spans = [(start, end) for start, end in zip([0]+gist_indices, gist_indices+[seq_len])]
        block_position_ids = [
            torch.arange(0, end-start, device=device) for start, end in block_spans
        ]

        if modifier == "input":
            last_gist_end_position = input_context_positions[batch_index]
        elif modifier == "sink":
            last_gist_end_position = 1 
        else:
            last_gist_end_position = 0


        block_position_ids[0] = block_position_ids[0] - padding_offset
        for i, span in enumerate(block_spans[1:], start=1):
            if i % 2 == 1: 
                assert span in gist_spans, "Odd number must be a gist span"

            if i % 2 == 1:
                block_position_ids[i] = block_position_ids[i] + last_gist_end_position 
                last_gist_end_position = block_position_ids[i][-1] + 1 
            else:
                block_position_ids[i] = block_position_ids[i] + last_gist_end_position
        seq_position_ids = torch.cat(block_position_ids)
        if pad_mask is not None:
            seq_position_ids[pad_mask] = 0 
        position_ids.append(seq_position_ids.unsqueeze(0))

    return torch.cat(position_ids, dim=0)
    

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


if __name__ == "__main__":
    import transformers
    from datasets import load_dataset

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        "Qwen/Qwen2.5-1.5B-Instruct", use_fast=True
    )
    gist_token = GIST_TOKEN = "<|gist|>"
    if gist_token not in tokenizer.get_vocab():
        tokenizer.add_tokens([gist_token])
        gist_token_id = tokenizer.convert_tokens_to_ids(gist_token)
    else:
        gist_token_id = tokenizer.convert_tokens_to_ids(gist_token)
    pad_token_id = tokenizer.pad_token_id

    dataset = load_dataset("simplescaling/s1K_tokenized")
    response_template = "<|im_start|>assistant\n"
    instruction_template = "<|im_start|>user"

    mapped_ds = (
        dataset["train"]
        .select(range(10))
        .map(
            format_func,
            fn_kwargs={
                "gist_token": gist_token,
                "instruction_template": instruction_template,
                "response_template": response_template,
                "eos_token": tokenizer.eos_token,
                "insert_gist_token_in_input": True,
            },
        )
    )

    test_result = test_mask_equivalence(
        sample_data=mapped_ds,
        tokenizer=tokenizer,
        gist_token_id=gist_token_id,
        pad_token_id=pad_token_id,
        num_tests=10,
        mode="gist",
        batch_sizes=[1, 3, 5],
    )

    test_result = test_mask_equivalence(
        sample_data=mapped_ds,
        tokenizer=tokenizer,
        gist_token_id=gist_token_id,
        pad_token_id=pad_token_id,
        num_tests=10,
        mode="m1",
        batch_sizes=[1, 3, 5],
    )
