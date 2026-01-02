# Copyright (c) Meta Platforms, Inc. and affiliates.

from typing import TYPE_CHECKING, Optional
import os 
from ...extras import logging
from ..gist_sft.workflow import shared_gist_training_workflow
from .trainer import GistTrainer
from transformers import Qwen2Model

if TYPE_CHECKING:
    from transformers import Seq2SeqTrainingArguments, TrainerCallback

    from ...hparams import DataArguments, FinetuningArguments, GeneratingArguments, ModelArguments

logger = logging.get_logger(__name__)

def run_gist(
    model_args: "ModelArguments",
    data_args: "DataArguments", 
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    generating_args: "GeneratingArguments",
    callbacks: Optional[list["TrainerCallback"]] = None,
):
    # All the monkey patching should be happen within this function; 
    # otherwise because the workflow is imported in the main script, 
    # the monkey patching will be applied when running other scripts as well. 

    # Check for mutually exclusive options
    if finetuning_args.add_latent_gist_layer and finetuning_args.use_logit_mixing:
        raise ValueError("add_latent_gist_layer and use_logit_mixing are mutually exclusive options")

    # Monkey patch the Qwen2Model to support embedding override before we load the models 
    if finetuning_args.add_latent_gist_layer:
        # assert "Qwen2".lower() in model_args.model_name.lower(), "Latent gist layer is only supported for Qwen2 models"
        from .monkey_patching_with_weight_modification import apply_qwen_latent_embedding_patch
        apply_qwen_latent_embedding_patch()
    elif finetuning_args.use_logit_mixing:
        from .monkey_patching_with_logit_mixing import apply_qwen_logit_mixing_patch
        apply_qwen_logit_mixing_patch()
    elif finetuning_args.use_logit_averaging:
        from .monkey_patching_with_logit_averaging import apply_qwen_logit_averaging_patch
        apply_qwen_logit_averaging_patch()
    elif finetuning_args.use_latent_averaging:
        from .monkey_patching_with_latent_averaging import apply_qwen_latent_averaging_patch
        apply_qwen_latent_averaging_patch()
    elif finetuning_args.use_latent_ema:
        if finetuning_args.latent_ema_version == "v1":
            from .monkey_patching_with_latent_ema import apply_qwen_latent_ema_patch
            print("Applying latent ema patch v1")
            apply_qwen_latent_ema_patch()
        elif finetuning_args.latent_ema_version == "v2":
            from .monkey_patching_with_latent_ema_v2 import apply_qwen_latent_ema_patch_v2
            print("Applying latent ema patch v2")
            apply_qwen_latent_ema_patch_v2()
        elif finetuning_args.latent_ema_version == "v3":
            from .monkey_patching_with_latent_ema_v3 import apply_qwen_latent_ema_patch_v3
            print("Applying latent ema patch v3")
            apply_qwen_latent_ema_patch_v3()
    else:
        from .monkey_patching import apply_embedding_override_patch
        apply_embedding_override_patch(Qwen2Model)

    shared_gist_training_workflow(
        model_args=model_args,
        data_args=data_args,
        training_args=training_args,
        finetuning_args=finetuning_args,
        generating_args=generating_args,
        callbacks=callbacks,
        gist_training_class=GistTrainer,
    )