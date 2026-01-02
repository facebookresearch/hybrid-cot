# Copyright (c) Meta Platforms, Inc. and affiliates.

from typing import Optional, Tuple, List, Dict
from collections import defaultdict
from tqdm import tqdm
import os

import torch
from transformers import DynamicCache


def find_latent_token_positions(
    input_ids: torch.LongTensor, special_token_ids: List[int]
) -> Tuple[List[int], List[int]]:
    """
    Find positions of latent tokens using torch.where.

    Args:
        input_ids: Input token IDs of shape (batch_size, seq_len)
        special_token_ids: Set of token IDs that represent latent tokens

    Returns:
        batch_ids: List of batch indices where latent tokens are found
        pos_ids: List of position indices where latent tokens are found
    """
    # Create a mask for special tokens
    special_token_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for token_id in special_token_ids:
        special_token_mask |= input_ids == token_id

    # Find positions using torch.where
    batch_ids, pos_ids = torch.where(special_token_mask)

    return batch_ids.tolist(), pos_ids.tolist()


@torch.no_grad()
def mixed_forward_pass(
    model,
    input_ids: torch.LongTensor,
    special_token_ids: List[int],
    attention_mask: Optional[torch.Tensor] = None,
    track_all_intermediate_states: bool = False,
    **kwargs,
):
    """
    Performs multiple forward passes to mix token and latent spaces.

    This streamlined version uses batch_ids and pos_ids to efficiently handle
    latent token positions across the entire batch.

    Args:
        model: The Qwen2Model instance (must be patched with override capability)
        input_ids: Input token IDs of shape (batch_size, seq_len)
        special_token_ids: Set of token IDs that represent latent tokens placeholders
        attention_mask: Optional attention mask
        return_all_states: Whether to return intermediate states from each pass
        **kwargs: Additional arguments to pass to the model

    Returns:
        Dict containing:
            - 'final_hidden_states': The final hidden states after all passes
            - 'intermediate_states': List of hidden states from each pass (if return_all_states=True)
            - 'latent_updates': List of (batch_ids, pos_ids, embeddings) for each pass
    """
    batch_size, seq_len = input_ids.shape
    device = input_ids.device

    # Find all latent token positions
    batch_ids, pos_ids = find_latent_token_positions(input_ids, special_token_ids)
    assert all(
        0 < pos_id < seq_len for pos_id in pos_ids
    ), "Position ids must be within the sequence length"

    if not batch_ids:
        output = {
            "override_embeddings": None,
            "override_positions": None,
        }
        if track_all_intermediate_states:
            output["intermediate_states"] = None
        return output

    # Group positions by order of appearance
    # This ensures we process <t1> before <t2>, etc.
    position_order = sorted(zip(batch_ids, pos_ids), key=lambda x: (x[1], x[0]))

    # Group positions by batch
    batch_to_pos_ids = defaultdict(list)
    for batch_id, pos_id in position_order:
        batch_to_pos_ids[batch_id].append(pos_id)
    max_steps = max(len(pos_ids) for pos_ids in batch_to_pos_ids.values())

    # Initialize tracking
    intermediate_states = []
    collected_batch_ids = []
    collected_pos_ids = []
    collected_embeddings = []

    for step in range(max_steps):
        # Get the current batch ids and pos ids
        batches_hit_this_step = []
        current_batch_ids = []
        current_pos_ids = []
        for batch_id, pos_ids in batch_to_pos_ids.items():
            if step < len(pos_ids):
                current_batch_ids.append(batch_id)
                current_pos_ids.append(pos_ids[step])
                batches_hit_this_step.append(batch_id)

        max_pos_id = max(current_pos_ids)

        # Run the model till the max position id
        output = model(
            input_ids=input_ids[:, :max_pos_id],
            attention_mask=(
                attention_mask[:, :, :max_pos_id, :max_pos_id]
                if attention_mask is not None
                else None
            ),
            override_embeddings=(
                collected_embeddings if len(collected_embeddings) > 0 else None
            ),
            override_positions=(
                (collected_batch_ids, collected_pos_ids)
                if len(collected_batch_ids) > 0
                else None
            ),
            output_hidden_states=True,
        )

        # (batch_size, max_pos_id, hidden_size)
        if hasattr(output, "last_hidden_state"):
            last_hidden_states = output.last_hidden_state
        else:
            last_hidden_states = output.hidden_states[-1]

        # Collect the embeddings
        for local_batch_id, batch_id in enumerate(current_batch_ids):
            collected_batch_ids.append(batch_id)
            collected_pos_ids.append(current_pos_ids[local_batch_id])
            collected_embeddings.append(
                last_hidden_states[
                    local_batch_id, current_pos_ids[local_batch_id] - 1, :
                ].unsqueeze(0)
            )
            # -1 because we are using the prediction of the previous position

    if track_all_intermediate_states:
        intermediate_states.append(last_hidden_states.clone())

    output = {
        "override_embeddings": collected_embeddings,
        "override_positions": (collected_batch_ids, collected_pos_ids),
    }

    if track_all_intermediate_states:
        output["intermediate_states"] = intermediate_states

    return output


@torch.no_grad()
def mixed_forward_pass_relatively_efficient(
    model,
    input_ids: torch.LongTensor,
    special_token_ids: List[int],
    attention_mask: Optional[torch.Tensor] = None,
    track_all_intermediate_states: bool = False,
    **kwargs,
):
    """
    Performs multiple forward passes to mix token and latent spaces.

    This streamlined version uses batch_ids and pos_ids to efficiently handle
    latent token positions across the entire batch.

    Args:
        model: The Qwen2Model instance (must be patched with override capability)
        input_ids: Input token IDs of shape (batch_size, seq_len)
        special_token_ids: Set of token IDs that represent latent tokens placeholders
        attention_mask: Optional attention mask
        return_all_states: Whether to return intermediate states from each pass
        **kwargs: Additional arguments to pass to the model

    Returns:
        Dict containing:
            - 'final_hidden_states': The final hidden states after all passes
            - 'intermediate_states': List of hidden states from each pass (if return_all_states=True)
            - 'latent_updates': List of (batch_ids, pos_ids, embeddings) for each pass
    """
    batch_size, seq_len = input_ids.shape
    device = input_ids.device

    # Find all latent token positions
    batch_ids, pos_ids = find_latent_token_positions(input_ids, special_token_ids)
    assert all(
        0 < pos_id < seq_len for pos_id in pos_ids
    ), "Position ids must be within the sequence length"

    if not batch_ids:
        output = {
            "override_embeddings": None,
            "override_positions": None,
        }
        if track_all_intermediate_states:
            output["intermediate_states"] = None
        return output

    # Group positions by order of appearance
    # This ensures we process <t1> before <t2>, etc.
    position_order = sorted(zip(batch_ids, pos_ids), key=lambda x: (x[1], x[0]))

    # Group positions by batch
    batch_to_pos_ids = defaultdict(list)
    for batch_id, pos_id in position_order:
        batch_to_pos_ids[batch_id].append(pos_id)
    max_steps = max(len(pos_ids) for pos_ids in batch_to_pos_ids.values())

    # Initialize tracking
    intermediate_states = []
    collected_batch_ids = []
    collected_pos_ids = []
    collected_embeddings = []

    for step in range(max_steps):
        # Get the current batch ids and pos ids
        batches_hit_this_step = []
        current_batch_ids = []
        current_pos_ids = []
        for batch_id, pos_ids in batch_to_pos_ids.items():
            if step < len(pos_ids):
                current_batch_ids.append(batch_id)
                current_pos_ids.append(pos_ids[step])
                batches_hit_this_step.append(batch_id)

        max_pos_id = max(current_pos_ids)

        # We need to also filter the non-existing positions due to the selection of the batch_ids
        # TLDR: We need to (1) remove the collected_batch_ids and embedding ids that are not present
        # in the current_batch_ids, and (2) modify the batch_ids to be in the order of the current_batch_ids
        original_batch_id_to_current_batch_id = {
            batch_id: current_batch_ids.index(batch_id)
            for batch_id in current_batch_ids
        }
        model_input_override_embeddings = []
        model_input_batch_ids = []
        model_input_pos_ids = []
        for batch_id, pos_id, embedding in zip(
            collected_batch_ids, collected_pos_ids, collected_embeddings, strict=True
        ):
            if batch_id in current_batch_ids:
                model_input_override_embeddings.append(embedding)
                model_input_batch_ids.append(
                    original_batch_id_to_current_batch_id[batch_id]
                )
                model_input_pos_ids.append(pos_id)

        # Run the model till the max position id
        output = model(
            input_ids=input_ids[current_batch_ids, :max_pos_id],
            attention_mask=(
                attention_mask[current_batch_ids, :, :max_pos_id, :max_pos_id]
                if attention_mask is not None
                else None
            ),
            override_embeddings=(
                collected_embeddings if len(collected_embeddings) > 0 else None
            ),
            override_positions=(
                (collected_batch_ids, collected_pos_ids)
                if len(collected_batch_ids) > 0
                else None
            ),
            output_hidden_states=True,
        )

        # (batch_size, max_pos_id, hidden_size)
        if hasattr(output, "last_hidden_state"):
            last_hidden_states = output.last_hidden_state
        else:
            last_hidden_states = output.hidden_states[-1]

        # Collect the embeddings
        for local_batch_id, batch_id in enumerate(current_batch_ids):
            collected_batch_ids.append(batch_id)
            collected_pos_ids.append(current_pos_ids[local_batch_id])
            collected_embeddings.append(
                last_hidden_states[
                    local_batch_id, current_pos_ids[local_batch_id] - 1, :
                ].unsqueeze(0)
            )
            # -1 because we are using the prediction of the previous position

    if track_all_intermediate_states:
        intermediate_states.append(last_hidden_states.clone())

    output = {
        "override_embeddings": collected_embeddings,
        "override_positions": (collected_batch_ids, collected_pos_ids),
    }

    if track_all_intermediate_states:
        output["intermediate_states"] = intermediate_states

    return output


# fmt: off
def remove_last_n_batches_from_cache(past_key_values: DynamicCache, n_batches: int):
    """Remove the last n_batches from the past key values cache."""
    if n_batches <= 0:
        return
    
    current_batch_size = past_key_values.key_cache[0].size(0) if len(past_key_values.key_cache) > 0 and past_key_values.key_cache[0] is not None else 0
    if current_batch_size <= n_batches:
        # Clear all batches
        for idx in range(len(past_key_values.key_cache)):
            if past_key_values.key_cache[idx] is not None:
                past_key_values.key_cache[idx] = past_key_values.key_cache[idx][:0]
                past_key_values.value_cache[idx] = past_key_values.value_cache[idx][:0]
    else:
        # Remove last n_batches
        new_batch_size = current_batch_size - n_batches
        for idx in range(len(past_key_values.key_cache)):
            if past_key_values.key_cache[idx] is not None:
                past_key_values.key_cache[idx] = past_key_values.key_cache[idx][:new_batch_size]
                past_key_values.value_cache[idx] = past_key_values.value_cache[idx][:new_batch_size]
# fmt: on


@torch.no_grad()
def mixed_forward_pass_efficient_kv_cache(
    model,
    input_ids: torch.LongTensor,
    special_token_ids: List[int],
    attention_mask: Optional[torch.Tensor] = None,
    track_all_intermediate_states: bool = False,
    **kwargs,
):
    """
    Performs multiple forward passes to mix token and latent spaces.

    This streamlined version uses batch_ids and pos_ids to efficiently handle
    latent token positions across the entire batch.

    Args:
        model: The Qwen2Model instance (must be patched with override capability)
        input_ids: Input token IDs of shape (batch_size, seq_len)
        special_token_ids: Set of token IDs that represent latent tokens placeholders
        attention_mask: Optional attention mask
        return_all_states: Whether to return intermediate states from each pass
        **kwargs: Additional arguments to pass to the model

    Returns:
        Dict containing:
            - 'final_hidden_states': The final hidden states after all passes
            - 'intermediate_states': List of hidden states from each pass (if return_all_states=True)
            - 'latent_updates': List of (batch_ids, pos_ids, embeddings) for each pass
    """
    batch_size, seq_len = input_ids.shape
    device = input_ids.device

    # Find all latent token positions
    batch_ids, pos_ids = find_latent_token_positions(input_ids, special_token_ids)
    assert all(
        0 < pos_id < seq_len for pos_id in pos_ids
    ), "Position ids must be within the sequence length"

    if not batch_ids:
        output = {
            "override_embeddings": None,
            "override_positions": None,
        }
        if track_all_intermediate_states:
            output["intermediate_states"] = None
        return output

    # Group positions by order of appearance
    # This ensures we process <t1> before <t2>, etc.
    position_order = sorted(zip(batch_ids, pos_ids), key=lambda x: (x[1], x[0]))

    # Group positions by batch
    batch_to_pos_ids = defaultdict(list)
    for batch_id, pos_id in position_order:
        batch_to_pos_ids[batch_id].append(pos_id)
    max_steps = max(len(pos_ids) for pos_ids in batch_to_pos_ids.values())

    batch_ids_ordered = list(batch_to_pos_ids.keys())
    batch_ids_ordered.sort(key=lambda x: len(batch_to_pos_ids[x]), reverse=True)

    # Initialize tracking
    intermediate_states = []
    collected_batch_ids = []
    collected_pos_ids = []
    collected_embeddings = []

    past_key_values = DynamicCache()
    previous_min_pos_id = 0
    previous_input_batch_size = len(batch_ids_ordered)

    for step in range(max_steps):
        # Get the current batch ids and pos ids
        batches_hit_this_step = []
        current_batch_ids = []
        current_pos_ids = []
        for batch_id, pos_ids in batch_to_pos_ids.items():
            if step < len(pos_ids):
                current_batch_ids.append(batch_id)
                current_pos_ids.append(pos_ids[step])
                batches_hit_this_step.append(batch_id)

        max_pos_id = max(current_pos_ids)

        # We need to filter the non-existing positions due to the selection of the batch_ids
        # TLDR: We need to (1) remove the collected_batch_ids and embedding ids that are not present
        # in the current_batch_ids, and (2) modify the batch_ids to be in the order of the current_batch_ids
        original_batch_id_to_current_batch_id = {
            batch_id: current_batch_ids.index(batch_id)
            for batch_id in current_batch_ids
        }
        model_input_override_embeddings = []
        model_input_batch_ids = []
        model_input_pos_ids = []
        for batch_id, pos_id, embedding in zip(
            collected_batch_ids, collected_pos_ids, collected_embeddings, strict=True
        ):
            if (
                batch_id in current_batch_ids and pos_id >= previous_min_pos_id
            ):  # We need to handle kvcahing for the first step
                model_input_override_embeddings.append(embedding)
                model_input_batch_ids.append(
                    original_batch_id_to_current_batch_id[batch_id]
                )
                model_input_pos_ids.append(pos_id - previous_min_pos_id)

        # We also need to update the past_key_values
        if step > 0:
            # First, we need to crop the past_key_values to the previous min position id
            past_key_values.crop(previous_min_pos_id)

            # Then we need to detect if there's a change in the number of batch_ids in this step
            if len(current_batch_ids) != previous_input_batch_size:
                assert (
                    len(current_batch_ids) < previous_input_batch_size
                ), "The number of batch_ids should not increase"
                batch_size_change = previous_input_batch_size - len(current_batch_ids)

                # We can remove the last batch_size_change batch_ids from the past_key_values
                remove_last_n_batches_from_cache(past_key_values, batch_size_change)
                # The reason why we can do that is because the batch_ids are ordered in a decreasing order of the len(pos_ids)

        # Run the model till the max position id
        print(
            f"[MixedForwardPassEfficientKVCache] Running model for step {step} of {max_steps}"
        )
        output = model(
            input_ids=input_ids[current_batch_ids, previous_min_pos_id:max_pos_id],
            attention_mask=(
                attention_mask[
                    current_batch_ids, :, previous_min_pos_id:max_pos_id, :max_pos_id
                ]
                if attention_mask is not None
                else None
            ),
            override_embeddings=(
                model_input_override_embeddings
                if len(model_input_override_embeddings) > 0
                else None
            ),
            override_positions=(
                (model_input_batch_ids, model_input_pos_ids)
                if len(model_input_batch_ids) > 0
                else None
            ),
            output_hidden_states=True,
            past_key_values=past_key_values,
        )

        # (batch_size, max_pos_id, hidden_size)
        if hasattr(output, "last_hidden_state"):
            last_hidden_states = output.last_hidden_state
        else:
            last_hidden_states = output.hidden_states[-1]

        # Collect the embeddings
        for local_batch_id, batch_id in enumerate(current_batch_ids):
            collected_batch_ids.append(batch_id)
            collected_pos_ids.append(current_pos_ids[local_batch_id])
            collected_embeddings.append(
                last_hidden_states[
                    local_batch_id,
                    (current_pos_ids[local_batch_id] - previous_min_pos_id) - 1,
                    :,
                ].unsqueeze(0)
            )
            # -1 because we are using the prediction of the previous position

        previous_min_pos_id = min(current_pos_ids)
        previous_input_batch_size = len(current_batch_ids)

    if track_all_intermediate_states:
        intermediate_states.append(last_hidden_states.clone())

    output = {
        "override_embeddings": collected_embeddings,
        "override_positions": (collected_batch_ids, collected_pos_ids),
    }

    if track_all_intermediate_states:
        output["intermediate_states"] = intermediate_states

    return output


def find_and_group_latent_tokens(
    input_ids: torch.LongTensor, special_token_ids: List[int]
) -> Tuple[List[int], List[int], Dict[int, List[Tuple[int, int]]]]:
    """
    Find positions of latent tokens using torch.where.

    Args:
        input_ids: Input token IDs of shape (batch_size, seq_len)
        special_token_ids: Set of token IDs that represent latent tokens

    Returns:
        batch_ids: List of batch indices where latent tokens are found
        pos_ids: List of position indices where latent tokens are found
        consecutive_blocks: Dict mapping batch_id to list of (start, end) tuples for consecutive blocks
    """
    # Create a mask for special tokens
    special_token_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for token_id in special_token_ids:
        special_token_mask |= input_ids == token_id

    # Find positions using torch.where
    batch_ids, pos_ids = torch.where(special_token_mask)

    # Group positions by batch
    batch_to_positions = {}
    for batch_id, pos_id in zip(batch_ids.tolist(), pos_ids.tolist()):
        if batch_id not in batch_to_positions:
            batch_to_positions[batch_id] = []
        batch_to_positions[batch_id].append(pos_id)

    # Find consecutive blocks for each batch
    consecutive_blocks = {}
    for batch_id, positions in batch_to_positions.items():
        positions = sorted(positions)
        blocks = []
        
        if positions:
            start = positions[0]
            end = positions[0]
            
            for i in range(1, len(positions)):
                if positions[i] == end + 1:
                    # Consecutive position, extend current block
                    end = positions[i]
                else:
                    # Gap found, close current block and start new one
                    blocks.append((start, end+1))
                    start = positions[i]
                    end = positions[i]
            
            # Add the last block
            blocks.append((start, end+1))
        
        consecutive_blocks[batch_id] = blocks

    return batch_ids.tolist(), pos_ids.tolist(), consecutive_blocks


def create_mask_copies(
    mask: torch.Tensor,
    gist_blocks_per_batch: Dict[int, List[Tuple[int, int]]],
    gist_size: int,
    device: Optional[torch.device] = None,
):

    if device is None:
        device = mask.device

    mask_copy = mask.clone()
    regional_block = torch.tril(
        torch.ones(gist_size, gist_size, dtype=torch.bool, device=device)
    )

    if mask.dtype == torch.bool:
        regional_block = regional_block.bool()
    elif (
        (dtype := mask.dtype) == torch.float32
        or dtype == torch.float16
        or dtype == torch.bfloat16
    ):
        min_dtype = torch.finfo(dtype).min
        regional_block = torch.where(regional_block, 0.0, min_dtype)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")

    for batch_index, gist_blocks in gist_blocks_per_batch.items():
        for row_idx, row_block in enumerate(gist_blocks[1:-1], start=1):
            for col_idx, col_block in enumerate(gist_blocks[:row_idx]):
                mask_copy[
                    batch_index,
                    0,
                    row_block[0] : row_block[0] + gist_size,
                    col_block[0] : col_block[0] + gist_size,
                ] = regional_block

    return mask_copy.contiguous()


@torch.no_grad()
def mixed_forward_pass_with_causal_gist(
    model,
    input_ids: torch.LongTensor,
    special_token_ids: List[int],
    attention_mask: torch.Tensor,
    gist_size: int,
    track_all_intermediate_states: bool = False,
    **kwargs,
):
    """
    Performs multiple forward passes to mix token and latent spaces.

    This streamlined version uses batch_ids and pos_ids to efficiently handle
    latent token positions across the entire batch.

    Args:
        model: The Qwen2Model instance (must be patched with override capability)
        input_ids: Input token IDs of shape (batch_size, seq_len)
        special_token_ids: Set of token IDs that represent latent tokens placeholders
        attention_mask: Optional attention mask
        return_all_states: Whether to return intermediate states from each pass
        **kwargs: Additional arguments to pass to the model

    Returns:
        Dict containing:
            - 'final_hidden_states': The final hidden states after all passes
            - 'intermediate_states': List of hidden states from each pass (if return_all_states=True)
            - 'latent_updates': List of (batch_ids, pos_ids, embeddings) for each pass
    """
    batch_size, seq_len = input_ids.shape
    device = input_ids.device

    # Detect consecutive gist token blocks 
    batch_ids, pos_ids, consecutive_blocks = find_and_group_latent_tokens(input_ids, special_token_ids)
    if int(os.getenv("LOCAL_RANK", "0")) == 0 and int(os.getenv("DEBUG_TRAINING", "0")) == 1:
        print(f"[mixed_forward_pass_with_causal_gist] batch_ids: {batch_ids}")
        print(f"[mixed_forward_pass_with_causal_gist] pos_ids: {pos_ids}")
        print(f"[mixed_forward_pass_with_causal_gist] consecutive_blocks: {consecutive_blocks}")

    if not batch_ids:
        output = {
            "override_embeddings": None,
            "override_positions": None,
        }
        if track_all_intermediate_states:
            output["intermediate_states"] = None
        return output

    # Make sure till the last-1 block has the gist_size 
    for batch_index, blocks in consecutive_blocks.items():
        for i in range(len(blocks) - 1):
            assert blocks[i][1] - blocks[i][0] == gist_size
        
        # Drop the last block as well if it's not of size gist_size
        # Which means that last block is truncated and it won't have 
        # any impacts in the final output 
        # Dropping it here will simplify the logic of the next steps 
        if blocks[-1][1] - blocks[-1][0] < gist_size:
            del consecutive_blocks[batch_index][-1]

    # Create n-copies of the attention mask, based on the number of step id 
    # The idea is that we should progressively the cross-gist dependencies 
    converted_mask = create_mask_copies(attention_mask, consecutive_blocks, gist_size)

    collected_batch_ids = []
    collected_pos_ids = []
    collected_embeddings = []

    print_flag = True
    for step in range(gist_size):

        output = model(
            input_ids=input_ids,
            attention_mask=converted_mask,
            override_embeddings=(
                collected_embeddings if len(collected_embeddings) > 0 else None
            ),
            override_positions=(
                (collected_batch_ids, collected_pos_ids)
                if len(collected_batch_ids) > 0
                else None
            ),
            output_hidden_states=True,
        )

        # (batch_size, max_pos_id, hidden_size)
        if hasattr(output, "last_hidden_state"):
            last_hidden_states = output.last_hidden_state
        else:
            last_hidden_states = output.hidden_states[-1]

        for batch_id, gist_blocks in consecutive_blocks.items():
            for (start_pos, end_pos) in gist_blocks:
                if start_pos + step < end_pos:
                    if print_flag:
                        print_flag = False
                        if int(os.getenv("LOCAL_RANK", "0")) == 0 and int(os.getenv("DEBUG_TRAINING", "0")) == 1:
                            print(f"[mixed_forward_pass_with_casual_gist] batch_id: {batch_id}, start_pos: {start_pos}, end_pos: {end_pos}, step: {step}")
                    collected_batch_ids.append(batch_id)
                    collected_pos_ids.append(start_pos + step)
                    collected_embeddings.append(
                        last_hidden_states[batch_id, start_pos + step - 1, :].unsqueeze(0)
                    )
                    # -1 because we are using the prediction of the previous position

    output = {
        "override_embeddings": collected_embeddings,
        "override_positions": (collected_batch_ids, collected_pos_ids),
    }

    if track_all_intermediate_states:
        output["intermediate_states"] = None

    return output


@torch.no_grad()
def mixed_forward_pass_with_latent_ema(
    model,
    input_ids: torch.LongTensor,
    special_token_ids: List[int],
    attention_mask: torch.Tensor,
    gist_size: int,
    latent_averaging_weight: float,
    iteration_number: int = 1,
    save_all_intermediate_states: bool = False,
    **kwargs,
):
    """
    Performs multiple forward passes to mix token and latent spaces.

    This streamlined version uses batch_ids and pos_ids to efficiently handle
    latent token positions across the entire batch.

    Args:
        model: The Qwen2Model instance (must be patched with override capability)
        input_ids: Input token IDs of shape (batch_size, seq_len)
        special_token_ids: Set of token IDs that represent latent tokens placeholders
        attention_mask: Optional attention mask
        return_all_states: Whether to return intermediate states from each pass
        **kwargs: Additional arguments to pass to the model

    Returns:
        Dict containing:
            - 'final_hidden_states': The final hidden states after all passes
            - 'intermediate_states': List of hidden states from each pass (if return_all_states=True)
            - 'latent_updates': List of (batch_ids, pos_ids, embeddings) for each pass
    """
    batch_size, seq_len = input_ids.shape
    device = input_ids.device

    # Detect consecutive gist token blocks
    batch_ids, pos_ids, consecutive_blocks = find_and_group_latent_tokens(input_ids, special_token_ids)
    if int(os.getenv("LOCAL_RANK", "0")) == 0 and int(os.getenv("DEBUG_TRAINING", "0")) == 1:
        print(f"[mixed_forward_pass_with_causal_gist] batch_ids: {batch_ids}")
        print(f"[mixed_forward_pass_with_causal_gist] pos_ids: {pos_ids}")
        print(f"[mixed_forward_pass_with_causal_gist] consecutive_blocks: {consecutive_blocks}")

    if not batch_ids:
        return defaultdict(list)

    # Make sure till the last-1 block has the gist_size
    for batch_index, blocks in consecutive_blocks.items():
        for i in range(len(blocks) - 1):
            assert blocks[i][1] - blocks[i][0] == gist_size

        # Drop the last block as well if it's not of size gist_size
        # Which means that last block is truncated and it won't have
        # any impacts in the final output
        # Dropping it here will simplify the logic of the next steps
        if blocks[-1][1] - blocks[-1][0] < gist_size:
            del consecutive_blocks[batch_index][-1]

    # It seems we cannot send a default dict to model forward directly
    # collected_embeddings_map = defaultdict(list)
    collected_embeddings_map = {}

    for iteration in range(iteration_number):

        print_flag = True
        for step in range(gist_size):

            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                override_embeddings=collected_embeddings_map,
                output_hidden_states=True,
                in_ema_sampling_stage=True,
                latent_averaging_weight=latent_averaging_weight,
            )

            # (batch_size, max_pos_id, hidden_size)
            if hasattr(output, "last_hidden_state"):
                last_hidden_states = output.last_hidden_state
            else:
                last_hidden_states = output.hidden_states[-1]

            for batch_id, gist_blocks in consecutive_blocks.items():
                for (start_pos, end_pos) in gist_blocks:
                    if start_pos + step < end_pos:
                        if print_flag:
                            print_flag = False
                            if int(os.getenv("LOCAL_RANK", "0")) == 0 and int(os.getenv("DEBUG_TRAINING", "0")) == 1:
                                print(f"[mixed_forward_pass_with_casual_gist] batch_id: {batch_id}, start_pos: {start_pos}, end_pos: {end_pos}, step: {step}")
                        pos_key = batch_id, start_pos + step
                        if pos_key not in collected_embeddings_map:
                            collected_embeddings_map[pos_key] = []

                        collected_embeddings_map[pos_key].append(last_hidden_states[batch_id, start_pos + step - 1, :].unsqueeze(0))
                        if not save_all_intermediate_states:
                            # We will pop the first embeddings if the length is more than 2
                            if iteration >= 2:
                                collected_embeddings_map[batch_id, start_pos + step].pop(0)

    # output = {
    #     "collected_embeddings_map": collected_embeddings_map,
    # }
    num_forward_passes = iteration_number * gist_size
    return collected_embeddings_map, num_forward_passes


@torch.no_grad()
def mixed_forward_pass_gt(
    model,
    input_ids: torch.LongTensor,
    gist_token_ids: List[int],
    attention_mask: torch.Tensor,
    gist_size: int,
    latent_averaging_weight: float,
    **kwargs,
):
    """
    Performs multiple forward passes to mix token and latent spaces.

    This streamlined version uses batch_ids and pos_ids to efficiently handle
    latent token positions across the entire batch.

    Args:
        model: The Qwen2Model instance (must be patched with override capability)
        input_ids: Input token IDs of shape (batch_size, seq_len)
        special_token_ids: Set of token IDs that represent latent tokens placeholders
        attention_mask: Optional attention mask
        **kwargs: Additional arguments to pass to the model

    Returns:
        Dict containing:
            - 'final_hidden_states': The final hidden states after all passes
            - 'intermediate_states': List of hidden states from each pass (if return_all_states=True)
            - 'latent_updates': List of (batch_ids, pos_ids, embeddings) for each pass
    """
    batch_size, seq_len = input_ids.shape
    device = input_ids.device
    original_dtype = model.dtype
    
    if (
        int(os.getenv("LOCAL_RANK", "0")) == 0
        and int(os.getenv("DEBUG_TRAINING", "0")) == 1
    ):
        print(f"[mixed_forward_pass_gt] model.dtype: {model.dtype}")
        print(f"[mixed_forward_pass_gt] model.device: {model.device}")
        print(f"[mixed_forward_pass_gt] model.gradient_checkpointing: {model.gradient_checkpointing}")
        print(f"[mixed_forward_pass_gt] model.training: {model.training}")

    # Detect consecutive gist token blocks
    batch_ids, pos_ids, consecutive_blocks = find_and_group_latent_tokens(
        input_ids, gist_token_ids
    )
    if (
        int(os.getenv("LOCAL_RANK", "0")) == 0
        and int(os.getenv("DEBUG_TRAINING", "0")) == 1
    ):
        print(f"[mixed_forward_pass_with_causal_gist] batch_ids: {batch_ids}")
        print(f"[mixed_forward_pass_with_causal_gist] pos_ids: {pos_ids}")
        print(
            f"[mixed_forward_pass_with_causal_gist] consecutive_blocks: {consecutive_blocks}"
        )

    if not batch_ids:
        return defaultdict(list)

    # Make sure till the last-1 block has the gist_size
    for batch_index, blocks in consecutive_blocks.items():
        for i in range(len(blocks) - 1):
            assert blocks[i][1] - blocks[i][0] == gist_size

        # Drop the last block as well if it's not of size gist_size
        # Which means that last block is truncated and it won't have
        # any impacts in the final output
        # Dropping it here will simplify the logic of the next steps
        if blocks[-1][1] - blocks[-1][0] < gist_size:
            del consecutive_blocks[batch_index][-1]

    gt_collected_embeddings_map_kvcache = {}

    num_forward_passes = 0
    # model.type(torch.float32)
    for batch_id in range(batch_size):
        input_ids_for_this_batch = input_ids[batch_id : batch_id + 1]
        attention_mask_for_this_batch = attention_mask[batch_id : batch_id + 1].type(model.dtype)
        all_gist_positions = torch.where(
            torch.logical_and(
                input_ids_for_this_batch >= gist_token_ids[0],
                input_ids_for_this_batch <= gist_token_ids[-1],
            )
        )[1]

        past_key_values = DynamicCache()
        prev_pos = 0

        num_forward_passes = max(num_forward_passes, len(all_gist_positions))
        for gist_position_index in tqdm(range(len(all_gist_positions))):
            input_ids_for_this_step = input_ids_for_this_batch[
                :, prev_pos : all_gist_positions[gist_position_index]
            ]
            attention_mask_for_this_step = attention_mask_for_this_batch[
                :,
                :,
                prev_pos : all_gist_positions[gist_position_index],
                : all_gist_positions[gist_position_index],
            ]

            position_ids = torch.arange(
                prev_pos,
                all_gist_positions[gist_position_index],
                device=input_ids.device,
            ).unsqueeze(0)

            current_override_embeddings = {}
            for batch_id, pos_id in gt_collected_embeddings_map_kvcache:
                if batch_id == 0 and pos_id >= prev_pos:
                    current_override_embeddings[batch_id, pos_id - prev_pos] = (
                        gt_collected_embeddings_map_kvcache[batch_id, pos_id]
                    )

            with torch.no_grad():
                output = model(
                    input_ids=input_ids_for_this_step,
                    attention_mask=attention_mask_for_this_step,
                    position_ids=position_ids,
                    override_embeddings=current_override_embeddings,
                    output_hidden_states=True,
                    in_ema_sampling_stage=False,
                    latent_averaging_weight=latent_averaging_weight,
                    past_key_values=past_key_values,
                    use_cache=True,
                )

            if hasattr(output, "last_hidden_state"):
                last_hidden_states = output.last_hidden_state
            else:
                last_hidden_states = output.hidden_states[-1]

            prev_pos = all_gist_positions[gist_position_index]
            past_key_values = output.past_key_values

            pos_key = batch_id, all_gist_positions[gist_position_index].item()
            if pos_key not in gt_collected_embeddings_map_kvcache:
                gt_collected_embeddings_map_kvcache[pos_key] = []
            gt_collected_embeddings_map_kvcache[pos_key].append(
                last_hidden_states[0, -1, :].unsqueeze(0)
            )

    # model.type(original_dtype)

    return gt_collected_embeddings_map_kvcache, num_forward_passes

