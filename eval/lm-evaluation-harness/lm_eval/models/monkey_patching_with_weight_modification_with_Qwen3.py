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


def dprint(*args, **kwargs):
    if os.environ.get("DEBUG", "0") == "1":
        print(*args, **kwargs)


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
        dprint("Initialized PatchedQwen2Model with latent gist embedding")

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
        use_latent_gist_embedding: Optional[bool] = False,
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

        if use_latent_gist_embedding:
            assert inputs_embeds is not None, "inputs_embeds must be provided when use_latent_gist_embedding is True"
            assert input_ids is None, "input_ids must be None when use_additional_embeddings is True"

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        else:
            if use_latent_gist_embedding:
                dprint("Using latent gist embedding")
                dprint(f"inputs_embeds: {inputs_embeds[:, 0, :20]}...")
                embed_input = inputs_embeds.squeeze(1) # (batch_size, hidden_size)
                projected_additional = self.additional_embed_projection(embed_input)
                inputs_embeds = projected_additional.unsqueeze(1) # (batch_size, 1, hidden_size)
                dprint(f"latent gist embedding: {inputs_embeds[:, 0, :20]}...")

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
        use_latent_gist_embedding: Optional[bool] = False,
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

        if use_latent_gist_embedding:
            assert inputs_embeds is not None, "inputs_embeds must be provided when use_latent_gist_embedding is True"
            assert input_ids is None, "input_ids must be None when use_additional_embeddings is True"

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        else:
            if use_latent_gist_embedding:
                dprint("Using latent gist embedding")
                dprint(f"inputs_embeds: {inputs_embeds[:, 0, :20]}...")
                embed_input = inputs_embeds.squeeze(1) # (batch_size, hidden_size)
                projected_additional = self.additional_embed_projection(embed_input)
                inputs_embeds = projected_additional.unsqueeze(1) # (batch_size, 1, hidden_size)
                dprint(f"latent gist embedding: {inputs_embeds[:, 0, :20]}...")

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


def apply_qwen_latent_embedding_patch():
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

    print("Qwen2 and Qwen3 models have been patched to support additional embeddings and latent ema")
