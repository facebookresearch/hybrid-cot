# Copyright (c) Meta Platforms, Inc. and affiliates.

from typing import Dict
import os 

import torch
import torch.nn as nn
from transformers import Qwen2Model, Qwen2ForCausalLM, Qwen2Config
from transformers import Qwen3Model, Qwen3ForCausalLM, Qwen3Config
from transformers.cache_utils import Cache, DynamicCache
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from typing import Optional, Tuple, Union, List

from .monkey_patching import check_and_convert_position_embedding_format

def dprint(*args, **kwargs):
    if os.environ.get("DEBUG", "0") == "1":
        print(*args, **kwargs)

def flatten_embedding_dict(embedding_dict: Dict[Tuple[int, int], torch.FloatTensor]) -> Tuple[List[int], List[int], torch.FloatTensor]:
    
    collected_embeddings_past = []
    collected_embeddings_current = [] 
    collected_batch_ids = []
    collected_pos_ids = []
    empty_past_batch_ids = [] 
    empty_past_pos_ids = []
    empty_past_list_indices = []

    if len(embedding_dict.keys()) == 0:
        return [], [], [], [], [], [], []

    first_entry_key = list(embedding_dict.keys())[0]
    dummy_embedding = torch.zeros_like(embedding_dict[first_entry_key][0])
    
    for list_index, ((batch_id, pos_id), embedding_list) in enumerate(embedding_dict.items()):
        collected_embeddings_current.append(embedding_list[-1]) 
        if len(embedding_list) > 1:
            collected_embeddings_past.append(embedding_list[-2])
        else:
            collected_embeddings_past.append(dummy_embedding)
            empty_past_batch_ids.append(batch_id)
            empty_past_pos_ids.append(pos_id)
            empty_past_list_indices.append(list_index)
        collected_batch_ids.append(batch_id)
        collected_pos_ids.append(pos_id)
    
    return (collected_embeddings_current, 
            collected_embeddings_past, 
            collected_batch_ids, 
            collected_pos_ids, 
            empty_past_batch_ids, 
            empty_past_pos_ids, 
            empty_past_list_indices)

# Store original classes
OriginalQwen2Model = Qwen2Model
OriginalQwen2ForCausalLM = Qwen2ForCausalLM

class PatchedQwen2Model(OriginalQwen2Model):
    def __init__(self, config: Qwen2Config):
        super().__init__(config)
        # Add linear layer for additional embeddings
        self.additional_embed_projection = nn.Linear(
            config.hidden_size, 
            config.hidden_size, 
            bias=False
        )

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        # New parameters for embedding override
        override_embeddings: Optional[Dict[Tuple[int, int], List[torch.FloatTensor]]] = None,
        in_ema_sampling_stage: bool = False,
        latent_averaging_weight: float = 0.1,
        **flash_attn_kwargs,
    ) -> Union[Tuple, BaseModelOutputWithPast]:

        # Get the original embeddings
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training and use_cache:
            use_cache = False

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        # Override embeddings at specified positions
        assert override_embeddings is not None, "override_embeddings is required"

        inputs_embeds = inputs_embeds.clone()
        (
            collected_embeddings_current,
            collected_embeddings_previous,
            current_batch_ids,
            current_pos_ids,
            empty_previous_batch_ids,
            empty_previous_pos_ids,
            empty_previous_list_indices,
        ) = flatten_embedding_dict(override_embeddings)

        if len(collected_embeddings_current) > 0:
            if not in_ema_sampling_stage:
                embeddings_to_scatter = torch.cat(collected_embeddings_current, dim=0)
                projected_additional = self.additional_embed_projection(embeddings_to_scatter)
                inputs_embeds[current_batch_ids, current_pos_ids] = \
                    latent_averaging_weight * inputs_embeds[current_batch_ids, current_pos_ids] + (1-latent_averaging_weight) * projected_additional 
            else:
                dprint("[PatchedQwen2Model] in_ema_sampling_stage")
                dprint(f"[PatchedQwen2Model] {override_embeddings.keys()}")
                assert len(collected_embeddings_current) == len(
                    collected_embeddings_previous
                ), "collected_embeddings_current and collected_embeddings_previous must have the same length"
                
                embeddings_to_scatter = torch.cat(collected_embeddings_current+collected_embeddings_previous, dim=0)
                project_combined = self.additional_embed_projection(embeddings_to_scatter)

                # Split the projected embeddings into current and previous parts
                num_current = len(collected_embeddings_current)
                projected_current = project_combined[:num_current]
                projected_previous = project_combined[num_current:]
                
                # It should all be dummy embeddings 
                assert not torch.any(projected_previous[empty_previous_list_indices, :])

                # For empty previous embeddings, we will use the actual embeddings 
                projected_previous[empty_previous_list_indices, :] = inputs_embeds[empty_previous_batch_ids, empty_previous_pos_ids]

                # Apply EMA: current = alpha * previous + (1-alpha) * current
                # ema_embeddings = latent_averaging_weight * projected_previous + (1-latent_averaging_weight) * projected_current
                ema_embeddings = \
                    latent_averaging_weight * inputs_embeds[current_batch_ids, current_pos_ids] + (1-latent_averaging_weight) * projected_current

                inputs_embeds[current_batch_ids, current_pos_ids] = ema_embeddings

            # Ensure inputs_embeds is contiguous for efficient processing
            inputs_embeds = inputs_embeds.contiguous()

        # Continue with the rest of the forward pass
        return super().forward(
            input_ids=None,  # We already computed inputs_embeds
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

class PatchedQwen2ForCausalLM(OriginalQwen2ForCausalLM):
    def __init__(self, config):
        # Initialize parent but don't call super().__init__ yet
        nn.Module.__init__(self)
        self.config = config
        # Create patched model
        self.model = PatchedQwen2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Initialize weights and apply final processing
        self.post_init()


OriginalQwen3Model = Qwen3Model
OriginalQwen3ForCausalLM = Qwen3ForCausalLM

class PatchedQwen3Model(OriginalQwen3Model):
    def __init__(self, config: Qwen3Config):
        super().__init__(config)
        # Add linear layer for additional embeddings
        self.additional_embed_projection = nn.Linear(
            config.hidden_size, 
            config.hidden_size, 
            bias=False
        )

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        # New parameters for embedding override
        override_embeddings: Optional[Dict[Tuple[int, int], List[torch.FloatTensor]]] = None,
        in_ema_sampling_stage: bool = False,
        latent_averaging_weight: float = 0.1,
        **flash_attn_kwargs,
    ) -> Union[Tuple, BaseModelOutputWithPast]:

        dprint(f"[PatchedQwen3Model] latent_averaging_weight: {latent_averaging_weight}")
        dprint(f"[PatchedQwen3Model] in_ema_sampling_stage: {in_ema_sampling_stage}")
        dprint(f"[PatchedQwen3Model] override_embeddings: {sorted(list(override_embeddings.keys()))[:20]}...")

        # Get the original embeddings
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training and use_cache:
            use_cache = False

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        # Override embeddings at specified positions
        assert override_embeddings is not None, "override_embeddings is required"

        inputs_embeds = inputs_embeds.clone()
        (
            collected_embeddings_current,
            collected_embeddings_previous,
            current_batch_ids,
            current_pos_ids,
            empty_previous_batch_ids,
            empty_previous_pos_ids,
            empty_previous_list_indices,
        ) = flatten_embedding_dict(override_embeddings)

        if len(collected_embeddings_current) > 0:
            if not in_ema_sampling_stage:
                embeddings_to_scatter = torch.cat(collected_embeddings_current, dim=0)
                projected_additional = self.additional_embed_projection(embeddings_to_scatter)

                inputs_embeds[current_batch_ids, current_pos_ids] = \
                    latent_averaging_weight * inputs_embeds[current_batch_ids, current_pos_ids] + (1-latent_averaging_weight) * projected_additional 
            else:
                dprint("[PatchedQwen3Model] in_ema_sampling_stage")
                dprint(f"[PatchedQwen3Model] {override_embeddings.keys()}")
                assert len(collected_embeddings_current) == len(
                    collected_embeddings_previous
                ), "collected_embeddings_current and collected_embeddings_previous must have the same length"
                
                embeddings_to_scatter = torch.cat(collected_embeddings_current+collected_embeddings_previous, dim=0)
                project_combined = self.additional_embed_projection(embeddings_to_scatter)

                # Split the projected embeddings into current and previous parts
                num_current = len(collected_embeddings_current)
                projected_current = project_combined[:num_current]
                projected_previous = project_combined[num_current:]
                
                # It should all be dummy embeddings 
                assert not torch.any(projected_previous[empty_previous_list_indices, :])

                # For empty previous embeddings, we will use the actual embeddings 
                projected_previous[empty_previous_list_indices, :] = inputs_embeds[empty_previous_batch_ids, empty_previous_pos_ids]

                # Apply EMA: current = alpha * previous + (1-alpha) * current
                # ema_embeddings = latent_averaging_weight * projected_previous + (1-latent_averaging_weight) * projected_current
                ema_embeddings = \
                    latent_averaging_weight * inputs_embeds[current_batch_ids, current_pos_ids] + (1-latent_averaging_weight) * projected_current

                inputs_embeds[current_batch_ids, current_pos_ids] = ema_embeddings

            # Ensure inputs_embeds is contiguous for efficient processing
            inputs_embeds = inputs_embeds.contiguous()

        # Continue with the rest of the forward pass
        return super().forward(
            input_ids=None,  # We already computed inputs_embeds
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

class PatchedQwen3ForCausalLM(OriginalQwen3ForCausalLM):
    def __init__(self, config):
        # Initialize parent but don't call super().__init__ yet
        nn.Module.__init__(self)
        self.config = config
        # Create patched model
        self.model = PatchedQwen3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Initialize weights and apply final processing
        self.post_init()


def apply_qwen_latent_ema_patch_v2():
    """Apply monkey patch to Qwen2 models"""
    import transformers.models.qwen2.modeling_qwen2 as qwen2_module
    
    # Monkey patch the classes
    qwen2_module.Qwen2Model = PatchedQwen2Model
    qwen2_module.Qwen2ForCausalLM = PatchedQwen2ForCausalLM
    
    import transformers.models.qwen3.modeling_qwen3 as qwen3_module
    qwen3_module.Qwen3Model = PatchedQwen3Model
    qwen3_module.Qwen3ForCausalLM = PatchedQwen3ForCausalLM
    
    # Also patch in the transformers main namespace if imported
    import transformers
    if hasattr(transformers, 'Qwen2Model'):
        transformers.Qwen2Model = PatchedQwen2Model
    if hasattr(transformers, 'Qwen2ForCausalLM'):
        transformers.Qwen2ForCausalLM = PatchedQwen2ForCausalLM

    if hasattr(transformers, 'Qwen3Model'):
        transformers.Qwen3Model = PatchedQwen3Model
    if hasattr(transformers, 'Qwen3ForCausalLM'):
        transformers.Qwen3ForCausalLM = PatchedQwen3ForCausalLM

    print("Qwen 2 and 3 models have been patched to support additional embeddings and latent ema")
