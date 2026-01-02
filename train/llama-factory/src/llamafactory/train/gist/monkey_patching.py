# Copyright (c) Meta Platforms, Inc. and affiliates.

import types
from typing import Optional, Tuple, Union, List

import torch
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.cache_utils import Cache, DynamicCache


def check_and_convert_position_embedding_format(
    override_positions: List[List[int]],
    override_embeddings: Union[List[torch.FloatTensor], torch.Tensor],
    batch_size: int,
):
    batch_indices = []
    position_indices = []

    # Check if the number of embeddings matches the batch size
    assert (
        len(override_positions) == batch_size
    ), f"Length of override_positions ({len(override_positions)}) must match batch size ({batch_size})"
    if isinstance(override_embeddings, list):
        assert (
            len(override_embeddings) == batch_size
        ), f"Length of override_embeddings ({len(override_embeddings)}) must match batch size ({batch_size})"
        embeddings_to_scatter = torch.cat(override_embeddings, dim=0)
    else:
        embeddings_to_scatter = override_embeddings

    # Check if the number of embeddings matches the number of positions
    num_embeddings = embeddings_to_scatter.shape[0]
    num_positions = sum(len(positions) for positions in override_positions)
    assert (
        num_embeddings == num_positions
    ), f"Number of embeddings ({num_embeddings}) must match number of positions ({num_positions})"

    for batch_idx in range(batch_size):
        batch_positions = override_positions[batch_idx]

        if len(batch_positions) > 0:
            # Collect all indices and embeddings
            batch_indices.extend([batch_idx] * len(batch_positions))
            position_indices.extend(batch_positions)

    return batch_indices, position_indices, embeddings_to_scatter


def forward_with_embedding_override(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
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
    **flash_attn_kwargs,
) -> Union[Tuple, BaseModelOutputWithPast]:
    """
    Forward pass with the ability to override specific embeddings at given positions per batch.

    Args:
        override_embeddings: List of tensors, one per batch item. Each tensor has shape
                           (num_overrides_for_this_batch, hidden_size). Can also be a single
                           tensor of shape (batch_size, max_overrides, hidden_size) with padding.
        override_positions: List of lists, one per batch item. Each inner list contains
                          the positions to override for that batch item.
        ... (other args remain the same)
    """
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
        logger.warning_once(
            "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
        )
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
        inputs_embeds[batch_indices, position_indices] = embeddings_to_scatter
        # Ensure inputs_embeds is contiguous for efficient processing
        inputs_embeds = inputs_embeds.contiguous()

    if use_cache and past_key_values is None:
        past_key_values = DynamicCache()

    if cache_position is None:
        past_seen_tokens = (
            past_key_values.get_seq_length() if past_key_values is not None else 0
        )
        cache_position = torch.arange(
            past_seen_tokens,
            past_seen_tokens + inputs_embeds.shape[1],
            device=inputs_embeds.device,
        )

    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)

    causal_mask = self._update_causal_mask(
        attention_mask,
        inputs_embeds,
        cache_position,
        past_key_values,
        output_attentions,
    )

    hidden_states = inputs_embeds

    # create position embeddings to be shared across the decoder layers
    position_embeddings = self.rotary_emb(hidden_states, position_ids)

    # decoder layers
    all_hidden_states = () if output_hidden_states else None
    all_self_attns = () if output_attentions else None

    for decoder_layer in self.layers[: self.config.num_hidden_layers]:
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if self.gradient_checkpointing and self.training:
            layer_outputs = self._gradient_checkpointing_func(
                decoder_layer.__call__,
                hidden_states,
                causal_mask,
                position_ids,
                past_key_values,
                output_attentions,
                use_cache,
                cache_position,
                position_embeddings,
            )
        else:
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **flash_attn_kwargs,
            )

        hidden_states = layer_outputs[0]

        if output_attentions:
            all_self_attns += (layer_outputs[1],)

    hidden_states = self.norm(hidden_states)

    # add hidden states from the last decoder layer
    if output_hidden_states:
        all_hidden_states += (hidden_states,)

    output = BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=past_key_values if use_cache else None,
        hidden_states=all_hidden_states,
        attentions=all_self_attns,
    )
    return output if return_dict else output.to_tuple()


# Monkey patching example:
def apply_embedding_override_patch(model_class):
    """
    Apply the embedding override patch to a Qwen2Model class or instance.

    Usage:
        # For the class
        apply_embedding_override_patch(Qwen2Model)

        # Or for a specific instance
        model = Qwen2Model(config)
        apply_embedding_override_patch(model)
    """
    # Display a sanity check
    if hasattr(model_class, "model"):
        print(
            "Did you pass a correct model class? Please note we should pass to the base model rather than ModelForXX wrapper classes."
        )
        print(
            f"The passed model class is {model_class} and it has a model attribute: {getattr(model_class, 'model', None)}"
        )

    if hasattr(model_class, "forward") and not isinstance(model_class, type):
        # Another version recommended by Claude ...
        # model_class.forward = forward_with_embedding_override.__get__(
        #    model_class, model_class.__class__
        # )
        print(f"Monkey Patching the forward method of the instance {model_class}")
        model_class.forward = types.MethodType(
            forward_with_embedding_override, model_class
        )
    else:
        print(f"Monkey Patching the forward method of the class {model_class}")
        model_class.forward = forward_with_embedding_override

    return model_class
