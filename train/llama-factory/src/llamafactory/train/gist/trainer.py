# Copyright (c) Meta Platforms, Inc. and affiliates.

from typing import TYPE_CHECKING, Any, Optional
import time 
import os 
import hashlib

from typing_extensions import override
import torch
import torch.distributed as dist

from transformers.trainer import _is_peft_model, MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from ...extras import logging
from ..gist_sft.trainer import GistSFTTrainer
from .utils import mixed_forward_pass_with_latent_ema, mixed_forward_pass_with_causal_gist, mixed_forward_pass_gt

if TYPE_CHECKING:
    from transformers import ProcessorMixin

    from ...hparams import FinetuningArguments

logger = logging.get_logger(__name__)

def sync_workers():
    """Force all workers to wait at this point"""
    if dist.is_initialized():
        dist.barrier()

class GistTrainer(GistSFTTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.is_first = True
        self._current_iteration_number = None
        
        self._num_forward_passes = None
        self._time_spent_on_gt_initialization = None

    def _compute_iteration_number(self):
        """Compute the current iteration number based on training progress."""
        if self.finetuning_args.latent_ema_iterations_end is None:
            return self.finetuning_args.latent_ema_iterations
        
        start_iterations = self.finetuning_args.latent_ema_iterations
        end_iterations = self.finetuning_args.latent_ema_iterations_end
        
        current_step = self.state.global_step
        total_steps = self.state.max_steps
        
        if total_steps == 0:
            return start_iterations
        
        progress = min(1.0, current_step / total_steps)
        
        schedule = self.finetuning_args.latent_ema_iterations_schedule
        if schedule == "linear":
            scaled_progress = progress
        elif schedule == "quadratic":
            scaled_progress = progress ** 2
        elif schedule == "sqrt":
            scaled_progress = progress ** 0.5
        else:
            scaled_progress = progress
        
        current_iterations = int(start_iterations + (end_iterations - start_iterations) * scaled_progress)
        
        return current_iterations
    
    @override
    def log(self, logs: dict[str, float], *args, **kwargs) -> None:
        """Override log to include iteration number when using latent EMA."""
        if self.finetuning_args.use_latent_ema and self._current_iteration_number is not None:
            logs["latent_ema_iterations"] = self._current_iteration_number
        
        if self._num_forward_passes is not None:
            logs["num_forward_passes"] = self._num_forward_passes
        
        if self._time_spent_on_gt_initialization is not None:
            logs["time_spent_on_gt_initialization"] = self._time_spent_on_gt_initialization

        return super().log(logs, *args, **kwargs) 

    @override
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Modified compute_loss that first runs mixed_forward_pass to obtain mixed inputs,
        then runs the final gradient forward pass.
        """
        if (self.label_smoother is not None or self.compute_loss_func is not None) and "labels" in inputs:
            labels = inputs.pop("labels")
        else:
            labels = None
        if self.model_accepts_loss_kwargs:
            loss_kwargs = {}
            if num_items_in_batch is not None:
                loss_kwargs["num_items_in_batch"] = num_items_in_batch
            inputs = {**inputs, **loss_kwargs}
        
        with torch.no_grad():
            input_ids = inputs.get("input_ids")
            attention_mask = inputs.get("attention_mask")
            
            if self.finetuning_args.use_latent_ema:
                input_hash = hashlib.sha256(input_ids.to("cpu").numpy().tobytes()).hexdigest()[:8]
                
                if self.finetuning_args.latent_ema_version in ["v1", "v2", "v3"]:
                    print(f"[trainer] started latent ema {self.finetuning_args.latent_ema_version} initialization for input {input_hash}")
                    iteration_number = self._compute_iteration_number()
                    self._current_iteration_number = iteration_number

                    start_time = time.time()
                    collected_embeddings_map, num_forward_passes = mixed_forward_pass_with_latent_ema(
                        model=model,
                        input_ids=input_ids,
                        special_token_ids=self.gist_token_ids,
                        attention_mask=attention_mask.type(model.dtype),
                        gist_size=self.gist_size,
                        iteration_number=iteration_number,
                        latent_averaging_weight=self.finetuning_args.latent_averaging_weight,
                        save_all_intermediate_states=False,
                    )
                    end_time = time.time()
                    
                    self._num_forward_passes = num_forward_passes
                    self._time_spent_on_gt_initialization = end_time - start_time

                    print(f"[trainer] finished latent ema {self.finetuning_args.latent_ema_version} initialization for input {input_hash} in {end_time - start_time} seconds")
                    
                    inputs["override_embeddings"] = collected_embeddings_map
                    inputs["in_ema_sampling_stage"] = False 
                    inputs["latent_averaging_weight"] = self.finetuning_args.latent_averaging_weight
                    # This should work for all three versions of latent ema forward (v1, v2 and v3)
                    
                elif self.finetuning_args.latent_ema_version == "gt":
                    print(f"[trainer] started gt initialization for input {input_hash}")
                    start_time = time.time()
                    collected_embeddings_map, num_forward_passes = mixed_forward_pass_gt(
                        model=model,
                        input_ids=input_ids,
                        gist_token_ids=self.gist_token_ids,
                        attention_mask=attention_mask.type(model.dtype),
                        gist_size=self.gist_size,
                        latent_averaging_weight=self.finetuning_args.latent_averaging_weight,
                    )
                    end_time = time.time()
                    self._num_forward_passes = num_forward_passes
                    self._time_spent_on_gt_initialization = end_time - start_time

                    print(f"[trainer] finished gt initialization for input {input_hash} in {end_time - start_time} seconds")
                    
                    inputs["override_embeddings"] = collected_embeddings_map    
                    inputs["in_ema_sampling_stage"] = False 

                if self.is_first:
                    self.is_first = False
                    print("[trainer] override_embeddings", collected_embeddings_map)
                    print("[trainer] input_ids", inputs["input_ids"])
                    print("[trainer] attention_mask", inputs["attention_mask"])
                    print("[trainer] inputs", inputs.keys())

            else:
                mixed_result = mixed_forward_pass_with_causal_gist(
                    model=model,
                    input_ids=input_ids,
                    special_token_ids=self.gist_token_ids,
                    attention_mask=attention_mask,
                    gist_size=self.gist_size,
                    track_all_intermediate_states=False
                )
                inputs["override_embeddings"] = mixed_result["override_embeddings"]
                inputs["override_positions"] = mixed_result["override_positions"]

                if self.is_first:
                    self.is_first = False
                    print("[trainer] override_embeddings", mixed_result["override_embeddings"])
                    print("[trainer] override_positions", mixed_result["override_positions"])
                    print("[trainer] input_ids", inputs["input_ids"])
                    print("[trainer] attention_mask", inputs["attention_mask"])
                    print("[trainer] inputs", inputs.keys())
        
        sync_workers()        
        outputs = model(**inputs)
        # Save past state if it exists
        # TODO: this needs to be fixed and made cleaner later.
        if self.args.past_index >= 0:
            self._past = outputs[self.args.past_index]

        if labels is not None:
            unwrapped_model = self.accelerator.unwrap_model(model)
            if _is_peft_model(unwrapped_model):
                model_name = unwrapped_model.base_model.model._get_name()
            else:
                model_name = unwrapped_model._get_name()
            # User-defined compute_loss function
            if self.compute_loss_func is not None:
                loss = self.compute_loss_func(outputs, labels, num_items_in_batch=num_items_in_batch)
            elif model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
                loss = self.label_smoother(outputs, labels, shift_labels=True)
            else:
                loss = self.label_smoother(outputs, labels)
        else:
            if isinstance(outputs, dict) and "loss" not in outputs:
                raise ValueError(
                    "The model did not return a loss from the inputs, only the following keys: "
                    f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
                )
            # We don't use .loss here since the model may return tuples instead of ModelOutput.
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]

        if self.args.average_tokens_across_devices and self.model_accepts_loss_kwargs:
            loss *= self.accelerator.num_processes

        return (loss, outputs) if return_outputs else loss
