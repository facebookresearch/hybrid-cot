# Copyright (c) Meta Platforms, Inc. and affiliates.

import copy
import types
import re 
import os
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple, Union
import warnings

import transformers
import torch
from transformers.generation.utils import *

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

eval_logger = utils.eval_logger


def make_stream_attention_mask_efficient(
    inputs: torch.Tensor,
    sink_size: int = 4,
    window_size: int = 1024,
    pad_token: Optional[int] = None,
    dtype=torch.float32,
    input_context_positions: Optional[List[int]] = None,
) -> torch.Tensor:
    """
    Create attention mask for StreamLLM pattern.
    Each token can attend to:
    1. First `sink_size` tokens (sink tokens)
    2. Last `window_size` tokens (sliding window)
    """
    device = inputs.device
    batch_size, seq_len = inputs.shape

    assert sink_size == "input" or isinstance(sink_size, int), "Sink size must be either 'input' or an integer"

    if sink_size == "input":
        assert input_context_positions is not None, "Input context position must be provided"

    # Create base causal mask
    mask = torch.full((seq_len, seq_len), 0, dtype=torch.bool, device=device)
    mask_cond = torch.arange(mask.size(-1), device=device)
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 1)
    mask = mask[None, None, :, :].expand(batch_size, 1, seq_len, seq_len)

    # Apply StreamLLM pattern for each sequence
    for batch_index in range(batch_size):
        # Reset to zeros (no attention by default)
        mask[batch_index, 0, :, :] = 0
        
        # 1. Always attend to sink tokens (first sink_size tokens)
        if sink_size == "input":
            mask[batch_index, 0, :, :input_context_positions[batch_index]] = 1
        elif sink_size > 0:
            mask[batch_index, 0, :, :min(sink_size, seq_len)] = 1
        else:
            raise ValueError(f"Unsupported sink size: {sink_size}")

        for i in range(seq_len):
            # 2. Attend to recent tokens within window_size
            window_start = max(0, i + 1 - window_size)
            mask[batch_index, 0, i, window_start:i+1] = 1

    # Handle padding
    if pad_token is not None:
        pad_mask = (inputs != pad_token).unsqueeze(1).unsqueeze(1)
        mask = mask & pad_mask

    mask = torch.tril(mask, diagonal=0) # remove things in the lower diagonal 

    # Convert dtype
    if dtype == torch.bool:
        return mask
    elif dtype == torch.float32 or dtype == torch.float16 or dtype == torch.bfloat16:
        min_dtype = torch.finfo(dtype).min
        return torch.where(mask, 0.0, min_dtype)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")


def make_stream_attention_mask_inference(
    inputs: torch.Tensor,
    sink_size: int = 4,
    window_size: int = 1024,
    pad_token: Optional[int] = None,
    dtype=torch.float32,
    input_context_positions: Optional[List[int]] = None,
) -> torch.Tensor:
    """
    Create attention mask for StreamLLM pattern during inference (single token generation).
    """
    device = inputs.device
    batch_size, seq_len = inputs.shape

    assert sink_size == "input" or isinstance(sink_size, int), "Sink size must be either 'input' or an integer"

    if sink_size == "input":
        assert input_context_positions is not None, "Input context position must be provided"

    # Start with attention mask for last token
    mask = torch.ones((batch_size, 1, 1, seq_len), dtype=torch.bool, device=device)

    for batch_index in range(batch_size):
        # Reset to zeros
        mask[batch_index, 0, 0, :] = 0
        
        # 1. Attend to sink tokens (first sink_size tokens)
        if sink_size == "input":
            mask[batch_index, 0, 0, :min(input_context_positions[batch_index], seq_len)] = 1
        elif sink_size > 0:
            mask[batch_index, 0, 0, :min(sink_size, seq_len)] = 1
        
        # 2. Attend to recent tokens within window_size
        window_start = max(0, seq_len - window_size)
        mask[batch_index, 0, 0, window_start:] = 1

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


@register_model("stream_llm")
class StreamLLM(HFLM):
    """
    StreamLLM implementation with windowed attention plus sink tokens.
    Each token attends to:
    1. First `sink_size` tokens (sink tokens)
    2. Last `window_size` tokens (sliding window)
    """

    AUTO_MODEL_CLASS = None
    _DEFAULT_MAX_LENGTH = 2048

    def __init__(
        self,
        sink_size: int = 4,
        window_size: int = 1024,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.sink_size = sink_size
        self.window_size = window_size

        pretrained = kwargs.get("pretrained", "")
        pretrained_name = pretrained if isinstance(pretrained, str) else pretrained.__class__.__name__
        
        # Set instruction templates based on model type
        if "llama" in pretrained_name.lower():
            self.instruction_template = "<|start_header_id|>user<|end_header_id|>"
            self.response_template = "<|start_header_id|>assistant<|end_header_id|>\n\n"
        elif any([
            "qwen" in pretrained_name.lower(),
            "openthinker" in pretrained_name.lower(),
        ]):
            self.instruction_template = "<|im_start|>user"
            self.response_template = "<|im_start|>assistant\n"
        else:
            raise ValueError(f"Unknown template for model: {pretrained_name}")

        self.patch_prepare_inputs_for_generation()

        eval_logger.info(f"StreamLLM initialized with sink_size={self.sink_size}, window_size={self.window_size}")
        eval_logger.info(f"instruction_template {self.instruction_template}")
        eval_logger.info(f"response_template {self.response_template}")

        self.is_first = True

    def patch_prepare_inputs_for_generation(self):
        """
        Patch the prepare_inputs_for_generation function to use StreamLLM attention mask.
        """
        eval_logger.info(f"Patching prepare_inputs_for_generation for StreamLLM")

        sink_size = self.sink_size
        window_size = self.window_size

        def prepare_inputs_for_generation(
            self,
            input_ids: torch.LongTensor,
            past_key_values: Optional[Cache] = None,
            attention_mask: Optional[torch.LongTensor] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            cache_position: Optional[torch.LongTensor] = None,
            **kwargs,
        ):
            original_input_ids = input_ids

            # 1. Handle BC (same as in gist.py)
            model_inputs = {}
            if self._supports_cache_class:
                model_inputs["cache_position"] = cache_position
            elif cache_position is None:
                past_length = (
                    past_key_values[0][0].shape[2] if past_key_values is not None else 0
                )
                cache_position = torch.arange(
                    past_length,
                    input_ids.shape[1],
                    dtype=torch.long,
                    device=input_ids.device,
                )

            # 2. Generic cache-dependent input preparation (same as in gist.py)
            if past_key_values is not None:
                model_inputs["past_key_values"] = past_key_values
                if inputs_embeds is not None or (
                    (cache_position is not None and cache_position.numel() > 0 and cache_position[-1] >= input_ids.shape[1])
                ):
                    input_ids = input_ids[:, -cache_position.shape[0] :]
                elif (
                    input_ids.shape[1] != cache_position.shape[0]
                ):
                    input_ids = input_ids[:, cache_position]

            # 3. Prepare base model inputs (same as in gist.py)
            input_ids_key = (
                "decoder_input_ids" if self.config.is_encoder_decoder else "input_ids"
            )
            if not self.config.is_encoder_decoder:
                if inputs_embeds is not None and cache_position[0] == 0:
                    model_inputs[input_ids_key] = None
                    model_inputs["inputs_embeds"] = inputs_embeds
                else:
                    model_inputs[input_ids_key] = input_ids.clone(
                        memory_format=torch.contiguous_format
                    )
                    model_inputs["inputs_embeds"] = None
            else:
                model_inputs[input_ids_key] = input_ids.clone(
                    memory_format=torch.contiguous_format
                )

            # 4. Create missing position_ids (same as in gist.py)
            if (
                attention_mask is not None
                and kwargs.get("position_ids") is None
                and "position_ids"
                in set(inspect.signature(self.forward).parameters.keys())
            ):
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 1)
                kwargs["position_ids"] = position_ids

            # 5. Slice model inputs (same as in gist.py)
            for model_input_name in ["position_ids", "token_type_ids"]:
                model_input = kwargs.get(model_input_name)
                if model_input is not None:
                    if past_key_values is not None:
                        current_input_length = (
                            model_inputs["inputs_embeds"].shape[1]
                            if model_inputs["inputs_embeds"] is not None
                            else model_inputs[input_ids_key].shape[1]
                        )
                        model_input = model_input[:, -current_input_length:]
                        model_input = model_input.clone(
                            memory_format=torch.contiguous_format
                        )
                    model_inputs[model_input_name] = model_input

            # 6. Create StreamLLM attention mask
            if cache_position.size(-1) > 1:
                # Prefill phase
                attention_mask = make_stream_attention_mask_efficient(
                    original_input_ids,
                    sink_size=sink_size,
                    window_size=window_size,
                    pad_token=self.generation_config.pad_token_id,
                    dtype=torch.float32,
                    input_context_positions=self.current_input_length,
                )[:, :, -cache_position.size(0):, :].to(original_input_ids.device).type(self.model.dtype)
            else:
                # Generation phase (single token)
                attention_mask = make_stream_attention_mask_inference(
                    original_input_ids,
                    sink_size=sink_size,
                    window_size=window_size,
                    pad_token=self.generation_config.pad_token_id,
                    dtype=torch.float32,
                    input_context_positions=self.current_input_length,
                ).to(original_input_ids.device).type(self.model.dtype)

            model_inputs["attention_mask"] = attention_mask

            # 7. Forward ALL kwargs (same as in gist.py)
            for key, value in kwargs.items():
                if key not in model_inputs:
                    model_inputs[key] = value

            # 8. Remove unexpected inputs (same as in gist.py)
            model_inputs.pop("labels", None)

            return model_inputs

        self.model.prepare_inputs_for_generation = types.MethodType(
            prepare_inputs_for_generation, self.model
        )

    def _model_generate(self, context, max_length, stop, **generation_kwargs):
        """Generate text using StreamLLM attention pattern."""
        # Handle temperature and sampling (same as in gist.py)
        generation_kwargs["temperature"] = generation_kwargs.get("temperature", 0.0)
        do_sample = generation_kwargs.get("do_sample", None)

        if generation_kwargs.get("temperature") == 0.0 and do_sample is None:
            generation_kwargs["do_sample"] = do_sample = False

        if do_sample is False and generation_kwargs.get("temperature") == 0.0:
            generation_kwargs.pop("temperature")

        stopping_criteria = stop_sequences_criteria(
            self.tokenizer, stop, context.shape[1], context.shape[0]
        )

        self.model.current_input_length = [context.shape[1]]*context.shape[0]
        if context.shape[0] > 1:
            warnings.warn("Context length more than 1 may cause problems")

        output = self.model.generate(
            input_ids=context,
            max_length=max_length,
            stopping_criteria=stopping_criteria,
            pad_token_id=self.tokenizer.pad_token_id,
            use_cache=True,
            **generation_kwargs,
        )

        if self.is_first:
            print("===" * 5 + "StreamLLM Generation" + "===" * 5)
            print(self.tokenizer.decode(output[0], skip_special_tokens=False))
            print("===" * 5 + "===================" + "===" * 5)
            self.is_first = False

        return output


if __name__ == "__main__":
    def test_stream_attention_mask():
        """Test the StreamLLM attention mask creation."""
        # Test basic functionality
        inputs = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
        
        # Test with sink_size=2, window_size=3
        mask = make_stream_attention_mask_efficient(
            inputs, sink_size=2, window_size=3, dtype=torch.bool
        )
        
        print("Input shape:", inputs.shape)
        print("Mask shape:", mask.shape)
        print("Mask for first sequence:")
        print(mask[0, 0].int())
        
        # Verify pattern: each token should attend to first 2 tokens + last 3 tokens
        seq_len = inputs.shape[1]
        for i in range(seq_len):
            attention_positions = mask[0, 0, i].nonzero().squeeze(-1).tolist()
            print(f"Token {i} attends to positions: {attention_positions}")
            
            # Check sink tokens (first 2)
            expected_sink = list(range(min(2, seq_len)))
            # Check window tokens
            window_start = max(0, i + 1 - 3)
            expected_window = list(range(window_start, i + 1))
            expected = sorted(list(set(expected_sink + expected_window)))
            
            assert attention_positions == expected, f"Mismatch at position {i}: got {attention_positions}, expected {expected}"
        
        print("All tests passed!")

    test_stream_attention_mask()





