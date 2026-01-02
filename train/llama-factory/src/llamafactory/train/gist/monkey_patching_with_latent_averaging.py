# Copyright (c) Meta Platforms, Inc. and affiliates.

import torch
import torch.nn as nn
from transformers import Qwen2Model, Qwen2ForCausalLM, Qwen2Config
from transformers.cache_utils import Cache, DynamicCache
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from typing import Optional, Tuple, Union, List

from .monkey_patching import check_and_convert_position_embedding_format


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
        override_embeddings: Optional[
            Union[List[torch.FloatTensor], torch.FloatTensor]
        ] = None,
        override_positions: Optional[
            Union[List[List[int]], Tuple[List[int], List[int]]]
        ] = None,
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
        if override_embeddings is not None and override_positions is not None:
            inputs_embeds = inputs_embeds.clone()

            if isinstance(override_positions, tuple) and len(override_positions) == 2:
                batch_indices, position_indices = override_positions
                assert len(batch_indices) == len(
                    position_indices
                ), "batch_indices and position_indices must have the same length"

                if isinstance(override_embeddings, list):
                    assert (
                        override_embeddings[0].ndim == 2
                    ), "override_embeddings must be a list of 2D tensors"
                    embeddings_to_scatter = torch.cat(override_embeddings, dim=0)
                else:
                    embeddings_to_scatter = override_embeddings

                assert embeddings_to_scatter.shape[0] == len(
                    batch_indices
                ), "override_embeddings must have the same number of rows as the number of batch indices"

            else:
                batch_size = inputs_embeds.shape[0]
                batch_indices, position_indices, embeddings_to_scatter = (
                    check_and_convert_position_embedding_format(
                        override_positions, override_embeddings, batch_size
                    )
                )

            projected_additional = self.additional_embed_projection(embeddings_to_scatter)
            
            inputs_embeds[batch_indices, position_indices] = (
                (1-latent_averaging_weight) * inputs_embeds[batch_indices, position_indices]
                + latent_averaging_weight * projected_additional
            )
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

def apply_qwen_latent_averaging_patch():
    """Apply monkey patch to Qwen2 models"""
    import transformers.models.qwen2.modeling_qwen2 as qwen2_module
    
    # Monkey patch the classes
    qwen2_module.Qwen2Model = PatchedQwen2Model
    qwen2_module.Qwen2ForCausalLM = PatchedQwen2ForCausalLM
    
    # Also patch in the transformers main namespace if imported
    import transformers
    if hasattr(transformers, 'Qwen2Model'):
        transformers.Qwen2Model = PatchedQwen2Model
    if hasattr(transformers, 'Qwen2ForCausalLM'):
        transformers.Qwen2ForCausalLM = PatchedQwen2ForCausalLM

    print("Qwen2 models have been patched to support additional embeddings")
