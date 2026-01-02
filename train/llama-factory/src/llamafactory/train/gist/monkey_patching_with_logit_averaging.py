# Copyright (c) Meta Platforms, Inc. and affiliates.

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen2Model, Qwen2ForCausalLM, Qwen2Config
from transformers.cache_utils import Cache, DynamicCache
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast, CausalLMOutput
from typing import Optional, Tuple, Union, List

from .monkey_patching import check_and_convert_position_embedding_format


# Store original classes
OriginalQwen2Model = Qwen2Model
OriginalQwen2ForCausalLM = Qwen2ForCausalLM

class PatchedQwen2ForCausalLM(OriginalQwen2ForCausalLM):
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        num_logits_to_keep: int = 0,
        # New parameters for embedding override
        override_embeddings: Optional[
            Union[List[torch.FloatTensor], torch.FloatTensor]
        ] = None,
        override_positions: Optional[
            Union[List[List[int]], Tuple[List[int], List[int]]]
        ] = None,
        mixing_temperature: float = 1.0,
        averaging_weight: float = 0.1,
        **kwargs,
    ): 
        # If additional_embeddings are provided, create mixed embeddings
        if override_embeddings is not None and override_positions is not None:
            inputs_embeds = self.model.embed_tokens(input_ids)

            batch_indices, position_indices = override_positions
            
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
            
            # Pass additional_embeddings through lm_head to get logits
            # Shape: [*, hidden_size] -> [*, vocab_size]
            additional_logits = self.lm_head(embeddings_to_scatter)
            
            # Apply temperature scaling and softmax to get distribution
            # Shape: [*, vocab_size]
            vocab_probs = F.softmax(additional_logits / mixing_temperature, dim=-1)
            
            # Get the embedding matrix from the model
            # Shape: [vocab_size, hidden_size]
            embedding_matrix = self.model.embed_tokens.weight
            
            # Compute mixed embeddings using the probability distribution
            # Result: [*, hidden_size]
            mixed_embeddings = torch.matmul(vocab_probs, embedding_matrix)
            
            # Combine original embeddings with mixed embeddings
            # You can adjust this combination strategy
            inputs_embeds[batch_indices, position_indices] = averaging_weight * mixed_embeddings + (1 - averaging_weight) * inputs_embeds[batch_indices, position_indices]
            
            # Ensure inputs_embeds is contiguous for efficient processing
            inputs_embeds = inputs_embeds.contiguous()
            
            # Set input_ids to None since we're using inputs_embeds
            input_ids = None
        
        # Call the parent forward method with potentially modified inputs
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            **kwargs,
        ) 


def apply_qwen_logit_averaging_patch():
    """Apply monkey patch to Qwen2 models"""
    import transformers.models.qwen2.modeling_qwen2 as qwen2_module
    
    qwen2_module.Qwen2ForCausalLM = PatchedQwen2ForCausalLM
    
    # Also patch in the transformers main namespace if imported
    import transformers
    if hasattr(transformers, 'Qwen2ForCausalLM'):
        transformers.Qwen2ForCausalLM = PatchedQwen2ForCausalLM

    print("Qwen2 models have been patched to support logit mixing")
