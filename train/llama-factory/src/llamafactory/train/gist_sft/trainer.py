# Copyright (c) Meta Platforms, Inc. and affiliates.

from typing import TYPE_CHECKING, Any, Optional
import inspect

from typing_extensions import override
import torch 
from transformers import PreTrainedTokenizer
from ...extras import logging
from ...extras.packages import is_transformers_version_greater_than
from ..callbacks import SaveProcessorCallback
from ..sft.trainer import create_custom_optimizer, create_custom_scheduler
import trl 

if TYPE_CHECKING:
    from transformers import ProcessorMixin

    from ...hparams import FinetuningArguments

logger = logging.get_logger(__name__)


class GistSFTTrainer(trl.SFTTrainer):
    r"""Inherits CustomSeq2SeqTrainer to support gist token training with custom attention patterns."""

    def __init__(
        self,
        finetuning_args: "FinetuningArguments",
        gist_tokens: list[str],
        gen_kwargs: Optional[dict[str, Any]] = None,
        processor: Optional["ProcessorMixin"] = None,
        **kwargs,
    ) -> None:
        if is_transformers_version_greater_than("4.46"):
            kwargs["processing_class"] = kwargs.pop("tokenizer")
        else:
            self.processing_class: PreTrainedTokenizer = kwargs.get("tokenizer")

        # Need to update the args to only include parameters that SFTTrainer.__init__ accepts
        filtered_kwargs = kwargs.copy()
        if kwargs.get("args") is not None:
            self._training_args = filtered_kwargs["args"]
            sft_init_signature = inspect.signature(trl.SFTConfig.__init__)
            valid_params = set(sft_init_signature.parameters.keys())

            # Filter kwargs to only include parameters that SFTTrainer.__init__ accepts
            filtered_kwargs["args"] = trl.SFTConfig(
                **{
                    k: v
                    for k, v in filtered_kwargs["args"].to_dict().items()
                    if k in valid_params
                }
            )

        # Initialize parent class
        super().__init__(**filtered_kwargs)

        self.finetuning_args = finetuning_args
        if gen_kwargs is not None:
            # https://github.com/huggingface/transformers/blob/v4.45.0/src/transformers/trainer_seq2seq.py#L287
            self._gen_kwargs = gen_kwargs

        if processor is not None:
            # avoid wrong loss under gradient accumulation
            # https://github.com/huggingface/transformers/pull/36044#issuecomment-2746657112
            self.model_accepts_loss_kwargs = False

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        self.gist_tokens = gist_tokens

        logger.info(f"GistSFTTrainer initialized with gist tokens: {self.gist_tokens}")

    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    def _get_train_sampler(self, *args, **kwargs) -> Optional["torch.utils.data.Sampler"]:
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset)

        return super()._get_train_sampler(*args, **kwargs)

    def _prepare_non_packed_dataloader(self, *args, **kwargs):
        with self._training_args.main_process_first():
            logger.info("Preparing non-packed dataloader")
            return super()._prepare_non_packed_dataloader(*args, **kwargs)

    @property
    def gist_size(self) -> int:
        return len(self.gist_tokens)

    @property 
    def gist_token_ids(self) -> list[int]:
        if getattr(self, '_gist_token_ids', None) is not None:
            return self._gist_token_ids
        
        if is_transformers_version_greater_than("4.46"):
            tokenizer = self.processing_class
        else:
            tokenizer = getattr(self, 'tokenizer', None)
        self._gist_token_ids = [tokenizer.convert_tokens_to_ids(token) for token in self.gist_tokens]
        
        return self._gist_token_ids

    def get_gist_token_info(self) -> dict[str, Any]:
        """Get information about gist tokens for debugging/monitoring."""
        if is_transformers_version_greater_than("4.46"):
            tokenizer = self.processing_class
        else:
            tokenizer = getattr(self, 'tokenizer', None)

        if tokenizer is None:
            return {}

        gist_token_ids = [tokenizer.convert_tokens_to_ids(token) for token in self.gist_tokens]
        return {
            "gist_tokens": self.gist_tokens,
            "gist_token_ids": gist_token_ids,
            "vocab_size": len(tokenizer),
            "attention_pattern": getattr(self.data_collator, 'attention_pattern', 'unknown'),
            "gist_size": getattr(self.data_collator, 'gist_size', 1),
        } 
