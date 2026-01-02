# Copyright (c) Meta Platforms, Inc. and affiliates.

import copy
import types
import re 
import os
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple, Union

import transformers
import nltk
import time 
from transformers.generation.utils import *
from transformers import LogitsProcessor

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

# Download required NLTK data (run once)
try:
    nltk.data.find("punkt")
except LookupError:
    nltk.download("punkt_tab")
    nltk.download("punkt")


# fmt: off
if int(os.getenv("O1INFERENCE", 0)):
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
    from tot.o1_reabse_text import o1
# fmt: on

eval_logger = utils.eval_logger


def find_trailing_spaces(input_string:str) -> str:
    # Use regular expression to find one or more trailing spaces
    trailing_spaces = re.search(r'\s+$', input_string)
    
    if trailing_spaces:
        return trailing_spaces.group()
    else:
        return ""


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
            continue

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
            # The previous buggy version; fixed on 2025-07-27
            # mask[batch_index, 0, :, :input_context_positions[batch_index]] = 1
            # correct 
            mask[batch_index, 0, input_context_positions[batch_index]:, :input_context_positions[batch_index]] = 1

    if pad_token is not None:
        pad_mask = (inputs != pad_token).unsqueeze(1).unsqueeze(1)
        mask = mask & pad_mask

    final_mask = mask

    if dtype == torch.bool:
        return final_mask
    elif dtype == torch.float32 or dtype == torch.float16 or dtype == torch.bfloat16:
        min_dtype = torch.finfo(dtype).min
        return torch.where(final_mask, 0.0, min_dtype)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")


def make_multi_block_multi_gist_mask_inference(
    inputs: torch.Tensor,
    gist_token_ids: list[int],
    pad_token: Optional[int] = None,
    attention_pattern: Optional[str] = "gist",
    gist_size: Optional[int] = 1,
    input_context_positions: Optional[List[int]] = None,
    dtype=torch.int64,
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


class GistTokenProcessor(LogitsProcessor):
    
    def __init__(self, gist_token_ids: list[int], gist_size: int, penalty: float = -float('inf')):
        self.gist_token_ids = gist_token_ids
        self.gist_size = gist_size
        self.penalty = penalty
        
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        
        # Assume all the gist tokens are consecutive in terms of token ids
        min_gist_token_id = min(self.gist_token_ids)    
        max_gist_token_id = max(self.gist_token_ids)
        assert max_gist_token_id - min_gist_token_id + 1 == len(self.gist_token_ids)

        is_gist = (input_ids >= min_gist_token_id) & (input_ids <= max_gist_token_id)
        gist_mask = (is_gist[:, -self.gist_size:]).sum(dim=-1) >= self.gist_size
        if gist_mask.any():
            scores[gist_mask, self.gist_token_ids] = self.penalty

        return scores


class GistRepetitionPenaltyLogitsProcessor(LogitsProcessor):
    def __init__(self, penalty: float, gist_token_ids: list[int]):
        if not isinstance(penalty, float) or not (penalty > 0):
            raise ValueError(f"`penalty` has to be a strictly positive float, but is {penalty}")

        self.gist_token_ids = gist_token_ids
        self.penalty = penalty

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        score = torch.gather(scores, 1, input_ids)

        # if score < 0 then repetition penalty has to be multiplied to reduce the token probabilities
        score = torch.where(score < 0, score * self.penalty, score / self.penalty)

        scores_processed = scores.scatter(1, input_ids, score)
        # Restore original scores for gist token
        scores_processed[:, self.gist_token_ids] = scores[:, self.gist_token_ids]
        return scores_processed

GIST_TOKEN_BASE = "<|gist-{i}|>"
BEGIN_GIST_TOKEN = "<gist>"
END_GIST_TOKEN = "</gist>"

@register_model("gist")
class GISTLM(HFLM):
    """
    Inherited from HFLM to support gist generation.
    """

    AUTO_MODEL_CLASS = None
    _DEFAULT_MAX_LENGTH = 2048

    def __init__(
        self,
        attention_pattern: str,
        delimiter: str, 
        gist_token_base: str = GIST_TOKEN_BASE,
        insert_gist_token_in_input: bool = True,
        gist_size: int = 1,
        wrap_gist_token_with_space: bool = False,
        manual_insert_gist_tokens: bool = False,
        manual_insert_gist_tokens_stop_strings: Optional[List[str]] = None,
        add_gist_wrap_token_to_special_tokens: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.gist_size = gist_size
        self.gist_tokens = self.get_gist_tokens(gist_size, gist_token_base)
        self.attention_pattern = attention_pattern
        self.delimiter = delimiter
        self.gist_token_ids = [self.tokenizer.convert_tokens_to_ids(gist_token) for gist_token in self.gist_tokens]

        self.insert_gist_token_in_input = insert_gist_token_in_input
        self.wrap_gist_token_with_space = wrap_gist_token_with_space

        self.manual_insert_gist_tokens = manual_insert_gist_tokens
        if manual_insert_gist_tokens and manual_insert_gist_tokens_stop_strings is None:
            if isinstance(manual_insert_gist_tokens_stop_strings, str):
                if manual_insert_gist_tokens_stop_strings.startswith("["):
                    try: 
                        manual_insert_gist_tokens_stop_strings = eval(manual_insert_gist_tokens_stop_strings)
                    except:
                        print("Failed to eval the manual_insert_gist_tokens_stop_strings, use default value")
                        manual_insert_gist_tokens_stop_strings = [BEGIN_GIST_TOKEN] 
                else:
                    manual_insert_gist_tokens_stop_strings = [manual_insert_gist_tokens_stop_strings]
            else:
                manual_insert_gist_tokens_stop_strings = [BEGIN_GIST_TOKEN] 
        print(f"manual_insert_gist_tokens_stop_strings: {manual_insert_gist_tokens_stop_strings}")
        
        self.manual_insert_gist_tokens_stop_strings = manual_insert_gist_tokens_stop_strings
        
        if add_gist_wrap_token_to_special_tokens:
            self.tokenizer.add_special_tokens({"additional_special_tokens": [BEGIN_GIST_TOKEN, END_GIST_TOKEN]})
            print(f"add_gist_wrap_token_to_special_tokens is {add_gist_wrap_token_to_special_tokens}.Added {BEGIN_GIST_TOKEN} and {END_GIST_TOKEN} to the tokenizer")
            print(f"The stop strings are: {self.manual_insert_gist_tokens_stop_strings} and the token ids are: {self.tokenizer.convert_tokens_to_ids(self.manual_insert_gist_tokens_stop_strings)}")

        pretrained = kwargs.get("pretrained", "")
        pretrained_name = pretrained if isinstance(pretrained, str) else pretrained.__class__.__name__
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

        self.patch_prepare_inputs_for_generation(self.gist_token_ids)

        # fmt: off
        eval_logger.info(f"insert_gist_token_in_input {self.insert_gist_token_in_input}")
        eval_logger.info(f"instruction_template {self.instruction_template}")
        eval_logger.info(f"response_template {self.response_template}")
        eval_logger.info(f"gist_size {self.gist_size}")
        eval_logger.info(f"wrap_gist_token_with_space {self.wrap_gist_token_with_space}")
        # fmt: on

        self.is_first = True 

    def patch_prepare_inputs_for_generation(self, gist_token_ids: list[int]):
        """
        This function is a monkey patch for the prepare_inputs_for_generation function.
        It is used to add the gist token to the attention mask.
        """

        eval_logger.info(
            f"Patching prepare_inputs_for_generation for gist token {gist_token_ids}"
        )

        gist_size = self.gist_size
        attention_pattern = self.attention_pattern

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

            # 1. Handle BC:
            model_inputs = {}
            # - some models don't have `Cache` support (which implies they don't expect `cache_position` in `forward`)
            if self._supports_cache_class:
                model_inputs["cache_position"] = cache_position
            # - `cache_position` was not a mandatory input in `prepare_inputs_for_generation` for those models, and this
            #   function may be called outside of `generate`. Handle most use cases by creating `cache_position` on the fly
            #   (this alternative is not as robust as calling `generate` and letting it create `cache_position`)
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

            # 2. Generic cache-dependent input preparation
            # If we have cache: let's slice `input_ids` through `cache_position`, to keep only the unprocessed tokens
            # Exception 1: when passing input_embeds, input_ids may be missing entries
            # Exception 2: some generation methods do special slicing of input_ids, so we don't need to do it here
            # Exception 3: with synced GPUs cache_position may go out of bounds, but we only want dummy token in that case.
            #              (we can't check exception 3 while compiling)
            if past_key_values is not None:
                # print(past_key_values)
                model_inputs["past_key_values"] = past_key_values
                if inputs_embeds is not None or (  # Exception 1
                    is_torchdynamo_compiling()
                    or (cache_position is not None and cache_position.numel() > 0 and cache_position[-1] >= input_ids.shape[1])
                ):  # Exception 3
                    input_ids = input_ids[:, -cache_position.shape[0] :]
                elif (
                    input_ids.shape[1] != cache_position.shape[0]
                ):  # Default case (the "else", a no op, is Exception 2)
                    input_ids = input_ids[:, cache_position]

            # 3. Prepare base model inputs
            input_ids_key = (
                "decoder_input_ids" if self.config.is_encoder_decoder else "input_ids"
            )
            # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
            if not self.config.is_encoder_decoder:
                if inputs_embeds is not None and cache_position[0] == 0:
                    model_inputs[input_ids_key] = None
                    model_inputs["inputs_embeds"] = inputs_embeds
                else:
                    # `clone` calls in this function ensure a consistent stride. See #32227
                    model_inputs[input_ids_key] = input_ids.clone(
                        memory_format=torch.contiguous_format
                    )
                    model_inputs["inputs_embeds"] = None
            else:
                model_inputs[input_ids_key] = input_ids.clone(
                    memory_format=torch.contiguous_format
                )

            # 4. Create missing `position_ids` on the fly
            if (
                attention_mask is not None
                and kwargs.get("position_ids") is None
                and "position_ids"
                in set(inspect.signature(self.forward).parameters.keys())
            ):
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 1)
                kwargs["position_ids"] = (
                    position_ids  # placed in kwargs for further processing (see below)
                )

            # 5. Slice model inputs if it's an input that should have the same length as `input_ids`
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

            # 6. Create the proper attention_mask
            # Check the cache position
            # print(f"current_input_length: {self.current_input_length}")
            # print(cache_position)
            if cache_position.size(-1) > 1:
                # Prefille
                # print("prefill")
                attention_mask = make_multi_block_multi_gist_mask_efficient(
                    original_input_ids,
                    gist_token_ids,
                    self.generation_config.pad_token_id,
                    attention_pattern=attention_pattern,
                    gist_size=gist_size,
                    input_context_positions=self.current_input_length,
                    dtype=torch.float32,
                )[:, :, -cache_position.size(0):, :].to(original_input_ids.device).type(self.model.dtype)
                # Explanation here: 
                # cache_position returns a 1D tensor in terms of the positions to cache 
                # If there are more than 1 cache positions, we can use this to slice the attention mask
            else:
                # print("extend")
                attention_mask = make_multi_block_multi_gist_mask_inference(
                    original_input_ids,
                    gist_token_ids,
                    self.generation_config.pad_token_id,
                    attention_pattern=attention_pattern,
                    gist_size=gist_size,
                    input_context_positions=self.current_input_length,
                    dtype=torch.float32,
                ).to(original_input_ids.device).type(self.model.dtype)

            model_inputs["attention_mask"] = attention_mask

            # 7. Forward ALL kwargs that are uninitialized (e.g. `use_cache`).
            for key, value in kwargs.items():
                if key not in model_inputs:
                    model_inputs[key] = value

            # 8. Remove unexpected `generate` inputs (TODO @joao: fix trainer and examples)
            model_inputs.pop("labels", None)

            return model_inputs

        self.model.prepare_inputs_for_generation = types.MethodType(
            prepare_inputs_for_generation, self.model
        )

    @staticmethod
    def get_gist_tokens(num_tokens: int, gist_token_base: str) -> list[str]:
        """Generate numbered gist tokens starting from 1."""
        return [gist_token_base.format(i=i+1) for i in range(num_tokens)]

    @staticmethod
    def insert_gist_tokens(
        string: str,
        gist_tokens: list[str],
        instruction_template: str,
        gist_size: int,
        wrap_space: bool = False,
        split_delimiter: str = "sentence",
    ) -> str:
        gist_token = "".join(gist_tokens[:gist_size])

        if gist_size > 1:
            gist_token = f"{gist_token}"

        if wrap_space:
            gist_token = f" {gist_token} "

        if split_delimiter == "newlines":
            gist_token = f"{gist_token.rstrip()}\n\n"
        elif split_delimiter == "newline":
            gist_token = f"{gist_token.rstrip()}\n"

        # The nltk sentencizer will remove the trailing spaces after a period,
        # which may causes problems for certain generation prompts.
        trailing_spaces = find_trailing_spaces(string)
        string = string.rstrip()

        instruction, user_query = string.split(instruction_template)

        # Join sentences with the gist boundary token
        # Add gist tokens between sentences but not at the end
        if split_delimiter == "newline":
            sentences = user_query.split('\n')
        elif split_delimiter == "newlines":
            sentences = user_query.split('\n\n')
        else:
            sentences = nltk.sent_tokenize(user_query)

        modified_text = sentences[0]
        for sentence in sentences[1:]:
            modified_text += f"{gist_token}{sentence}"

        if split_delimiter == "sentence":
            # Deal with potential newlines but not end with a period
            segments = modified_text.split("\n")
            final_text = ""
            for segment in segments[:-1]:
                # if the segment ends with something like ":", "$", ".", "?", "!", ";"
                # We insert the gist token at the end of the segment
                if segment.strip().endswith((":", "$", ".", "?", "!", ";")):
                    final_text += segment + f"{gist_token.rstrip()}\n"
                else:
                    final_text += segment + "\n"
            final_text += segments[-1]
        else:
            final_text = modified_text

        final_text = instruction + instruction_template + final_text + trailing_spaces
        return final_text

    def visualize_output(self, output):
        output = self.tokenizer.decode(output, skip_special_tokens=False)
        print(output.replace("".join(self.gist_tokens[:self.gist_size]), "📝"))

    def tok_encode(
        self, string: str, left_truncate_len=None, add_special_tokens=None
    ) -> List[int]:
        """ """
        if self.insert_gist_token_in_input:
            string = self.insert_gist_tokens(
                string,
                gist_tokens=self.gist_tokens,
                instruction_template=self.instruction_template,
                gist_size=self.gist_size,
                wrap_space=self.wrap_gist_token_with_space,
                split_delimiter=self.delimiter,
            )

        # default for None - empty dict, use predefined tokenizer param
        # used for all models except for CausalLM or predefined value
        special_tokens_kwargs = {}

        # by default for CausalLM - false or self.add_bos_token is set
        if add_special_tokens is None:
            if self.AUTO_MODEL_CLASS == transformers.AutoModelForCausalLM:
                special_tokens_kwargs = {
                    "add_special_tokens": False or self.add_bos_token
                }
        # otherwise the method explicitly defines the value
        else:
            special_tokens_kwargs = {"add_special_tokens": add_special_tokens}

        encoding = self.tokenizer.encode(string, **special_tokens_kwargs)

        # left-truncate the encoded context to be at most `left_truncate_len` tokens long
        if left_truncate_len:
            encoding = encoding[-left_truncate_len:]

        return encoding

    def tok_batch_encode(
        self,
        strings: List[str],
        padding_side: str = "left",
        left_truncate_len: int = None,
        truncation: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # encode a batch of strings. converts to tensors and pads automatically, unlike tok_encode.
        old_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = padding_side

        add_special_tokens = {}
        if self.AUTO_MODEL_CLASS == transformers.AutoModelForCausalLM:
            add_special_tokens = {"add_special_tokens": False or self.add_bos_token}

        if self.insert_gist_token_in_input:
            strings = [
                self.insert_gist_tokens(
                    string,
                    gist_tokens=self.gist_tokens,
                    instruction_template=self.instruction_template,
                    gist_size=self.gist_size,
                    wrap_space=self.wrap_gist_token_with_space,
                    split_delimiter=self.delimiter,
                )
                for string in strings
            ]

        if self.is_first:
            print("The first input example is:", strings[0].replace("\n","[newline]\n"))

        encoding = self.tokenizer(
            strings,
            truncation=truncation,
            padding="longest",
            return_tensors="pt",
            **add_special_tokens,
        )
        if left_truncate_len:
            encoding["input_ids"] = encoding["input_ids"][:, -left_truncate_len:]
            encoding["attention_mask"] = encoding["attention_mask"][
                :, -left_truncate_len:
            ]
        self.tokenizer.padding_side = old_padding_side

        return encoding["input_ids"], encoding["attention_mask"]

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
            stopping_criteria = stop_sequences_criteria(
                self.tokenizer, stop, context.shape[1], context.shape[0]
            )

        logits_processors = []
        if not self.manual_insert_gist_tokens:
            logits_processors.append(
                GistTokenProcessor(
                    gist_token_ids=self.gist_token_ids,
                    gist_size=self.gist_size,
                    penalty=-float("inf"),
                )
            )

        if generation_kwargs.get("repetition_penalty", None) is not None or self.model.generation_config.repetition_penalty is not None:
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

        self.model.current_input_length = [context.shape[1]]*context.shape[0]
        if context.shape[0] > 1:
            warnings.warn("Context length more than 1 may cause problems")

        if self.manual_insert_gist_tokens:
            output = self._generate_with_manual_insert_gist_tokens(
                input_ids=context,
                max_length=max_length,
                stopping_criteria=stopping_criteria,
                pad_token_id=self.tokenizer.pad_token_id,
                use_cache=True,
                logits_processors=logits_processors,
                **generation_kwargs,
            )
        else:
            output = self.model.generate(
                input_ids=context,
                max_length=max_length,
                stopping_criteria=stopping_criteria,
                pad_token_id=self.tokenizer.pad_token_id,
                use_cache=True,
                logits_processor=logits_processors,
                **generation_kwargs,
            )

        print("===" * 5 + "Generation" + "===" * 5)
        self.visualize_output(output[0])
        print("===" * 5 + "==========" + "===" * 5)
        self.is_first = False 

        return output

    def _generate_with_manual_insert_gist_tokens(
        self,
        input_ids,
        max_length,
        stopping_criteria,
        pad_token_id,
        use_cache,
        logits_processors,
        **generation_kwargs,
    ):
        stop_strings = self.manual_insert_gist_tokens_stop_strings

        with torch.no_grad():
            initial_time = time.time()

            gist_token_tensor = torch.tensor(self.gist_token_ids).unsqueeze(0).to(self.model.device)
            generation_length = 0
            current_input_ids = input_ids
            stop_token_ids = [self.tokenizer.encode(stop_string, add_special_tokens=False) for stop_string in stop_strings]
            past_key_values = None
            
            while current_input_ids.size(1) < max_length:
                start_time = time.time()
                output = self.model.generate(
                    input_ids=current_input_ids,
                    max_length=max_length,
                    stopping_criteria=stopping_criteria,
                    pad_token_id=self.tokenizer.pad_token_id,
                    logits_processor=logits_processors,
                    stop_strings=stop_strings,
                    tokenizer=self.tokenizer,
                    use_cache=True,
                    output_scores=True,
                    past_key_values=past_key_values,
                    return_dict_in_generate=True,
                    **generation_kwargs,
                )

                # print("stop string found")
                # Get the newly generated tokens (excluding the input)
                new_tokens = output.sequences[:, current_input_ids.size(1) :]
                new_string = self.tokenizer.decode(new_tokens[0], skip_special_tokens=False)

                generation_length += new_tokens.size(1)
                current_input_ids = output.sequences
                past_key_values = output.past_key_values
                # print(type(past_key_values))
                # print(past_key_values[0][0].shape)

                # Check if the last token is EOS token
                if current_input_ids[0, -1] in self.model.generation_config.eos_token_id:
                    break

                # Modify the current input_ids when we hit the stop string
                if any(
                    current_input_ids[0, -len(stop_token_id) :].tolist() == stop_token_id for stop_token_id in stop_token_ids
                ) or any(new_string.endswith(stop_string) for stop_string in stop_strings):
                    # print("Concatenating gist token tensor")
                    current_input_ids = torch.cat([current_input_ids, gist_token_tensor], dim=-1)
                else:
                    print("Cannot find stop string")
                    print(new_string)
                    print(any(new_string.endswith(stop_string) for stop_string in stop_strings))

                if generation_length > 0:
                    finish_time = time.time()
                    current_speed = new_tokens.size(1) / (finish_time - start_time)
                    overall_speed = generation_length / (finish_time - initial_time)
                    if self.is_first:
                        print(f"[Instance {hash(input_ids):3d}] speed: {current_speed:.2f} tokens/second, overall speed: {overall_speed:.2f} tokens/second")
                        print(self.tokenizer.decode(new_tokens[0]))
                        print("~~~")

                # The issue is that the model will truncate the input lengths or whatever 
                # based on the computation of the attention mask length. 
                # 
                # PS: the inclusion of the attention mask is won't actually affect the 
                # model forward pass. 
                if "attention_mask" in generation_kwargs:
                    generation_kwargs.pop("attention_mask")
                    if self.is_first:
                        print("there is an attention mask in the generation kwargs and it will be ignored")

        return output.sequences


if __name__ == "__main__":

    def test_gist_token_processor():
        # Test GistTokenProcessor with different scenarios
        gist_processor = GistTokenProcessor(gist_token_id=42, gist_size=3)

        # Test 1: Single batch, short input (< gist_size)
        input_ids_1 = torch.tensor([[0, 1]])  # length 2 < gist_size 3
        scores_1 = torch.randn(1, 100)
        scores_1_processed = gist_processor(input_ids_1, scores_1.clone())
        assert torch.allclose(scores_1, scores_1_processed), "Short input should not be modified"

        # Test 2: Single batch, with consecutive gist tokens at limit
        input_ids_2 = torch.tensor([[0, 1, 42, 42, 42]])  # 3 consecutive 42s (at limit)
        scores_2 = torch.randn(1, 100)
        scores_2_processed = gist_processor(input_ids_2, scores_2.clone())
        assert scores_2_processed[0, 42] == -float('inf'), "Should penalize gist token"

        # Test 3: Multiple batches
        input_ids_3 = torch.tensor([
            [0, 1, 42, 42, 42],  # should be penalized
            [0, 1, 2, 3, 4],     # should not be penalized
            [42, 42, 42, 0, 1],  # should not be penalized
        ])
        scores_3 = torch.randn(3, 100)
        scores_3_processed = gist_processor(input_ids_3, scores_3.clone())

        # Verify results
        assert scores_3_processed[0, 42] == -float('inf'), "First sequence should be penalized"
        assert scores_3_processed[1, 42] == scores_3[1, 42], "Second sequence should not be modified"
        assert scores_3_processed[2, 42] != -float('inf'), "Third sequence should not be penalized"


        # Test 3: Single batch, with disjoint gist tokens
        input_ids_4 = torch.tensor([[0, 1, 42, 42, 42, 1, 42]])  # 3 consecutive 42s (at limit)
        scores_4 = torch.randn(1, 100)
        scores_4_processed = gist_processor(input_ids_4, scores_4.clone())
        assert scores_4_processed[0, 42] != -float('inf'), "Should not penalize disjoint gist tokens"

        print("All tests passed!")

    test_gist_token_processor()
