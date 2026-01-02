# Copyright (c) Meta Platforms, Inc. and affiliates.

from typing import TYPE_CHECKING, Optional
import os 
from pathlib import Path

from datasets import Dataset, load_dataset

from ...data import get_dataset, get_template_and_fix_tokenizer
from ...extras.constants import IGNORE_INDEX
from ...extras.logging import get_logger
from ...extras.misc import calculate_tps
from ...extras.ploting import plot_loss
from ...model import load_model, load_tokenizer
from ..trainer_utils import create_modelcard_and_push
from ..sft.metric import ComputeAccuracy, ComputeSimilarity, eval_logit_processor
from .trainer import GistSFTTrainer
from .utils import format_func, get_gist_tokens, DataCollatorForGistingLM, visualize_attention_mask_image

if TYPE_CHECKING:
    from transformers import Seq2SeqTrainingArguments, TrainerCallback

    from ...hparams import DataArguments, FinetuningArguments, GeneratingArguments, ModelArguments

logger = get_logger(__name__)

BEGIN_GIST_TOKEN = "<gist>"
END_GIST_TOKEN = "</gist>"
BEGIN_MATH_TOKEN = "<math>"
END_MATH_TOKEN = "</math>"

def process_gist_dataset(
    config: "FinetuningArguments",
    dataset: Dataset,
    tokenizer,
) -> Dataset:
    """Process dataset for gist training with specific dataset handling."""
    
    train_file_path = getattr(config, 'train_file_path', None)
    if train_file_path in ["bespokelabs/Bespoke-Stratos-17k"]:
        def process_bs17k_example(example):
            # Convert conversations to chat format
            conversations = example["conversations"]
            if conversations[0].get("role") is not None:
                # Already in correct format
                formatted_conversations = conversations
            elif conversations[0].get("from") is not None:
                # Convert ShareGPT format
                formatted_conversations = [
                    {"role": chat["from"], "content": chat["value"]}
                    for chat in conversations
                ]
            else:
                raise ValueError("Unknown conversation format")
            
            text = tokenizer.apply_chat_template(
                formatted_conversations,
                tokenize=False,
            )
            
            tokenization_length = len(tokenizer.encode(text))
            return {"text": text, "tokenization_length": tokenization_length}

        dataset = dataset.map(
            process_bs17k_example,
            num_proc=20,
        )
        # Filter out examples that are too long
        previous_length = len(dataset)
        dataset = dataset.filter(
            lambda x: len(x["text"]) > 0 and x["tokenization_length"] <= 12800
        )
        logger.info(f"Filtered out {previous_length - len(dataset)} examples")
        
    elif train_file_path in ["simplescaling/data_ablation_full59K"]:
        def process_s1k_example(example):
            thinking_trajectory = example["thinking_trajectories"]
            question = example["question"]
            answer = example["attempt"]
            
            prompt = f"{question}".strip()
            answer = "Answer: " + answer if "Answer:" not in answer else answer
            
            text = tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": prompt},
                    {
                        "role": "assistant",
                        "content": "<|im_start|>think\n"
                        + "\n".join(thinking_trajectory).strip()
                        + "\n<|im_start|>answer\n"
                        + answer.strip(),
                    },
                ],
                tokenize=False,
            )
            return {"text": text}

        dataset = dataset.map(
            process_s1k_example,
            num_proc=20,
        )
    elif train_file_path in ["simplescaling/s1K_tokenized"]:
        # We don't need to process the dataset for s1K_tokenized
        pass

    return dataset


def add_gist_tokens_to_vocabulary(tokenizer, model, gist_tokens: list[str]) -> None:
    """Add gist tokens to the tokenizer vocabulary if they don't exist."""
    tokens_to_add = []
    for gist_token in gist_tokens:
        if gist_token not in tokenizer.get_vocab():
            tokens_to_add.append(gist_token)
    
    if tokens_to_add:
        logger.info(f"Adding gist tokens to vocabulary: {tokens_to_add}")
        tokenizer.add_tokens(tokens_to_add)
        
        # Resize model embeddings to accommodate new tokens
        # if hasattr(model, 'resize_token_embeddings'):
        #     model.resize_token_embeddings(len(tokenizer))
        #     logger.info(f"Resized model embeddings to {len(tokenizer)} tokens")


def create_gist_data_collator(
    gist_tokens: list[str],
    instruction_template: str,
    response_template: str,
    tokenizer,
    finetuning_args: "FinetuningArguments",
) -> DataCollatorForGistingLM:
    """Create the custom data collator for gist training."""
    # Get gist-specific parameters with defaults
    attention_pattern = getattr(finetuning_args, 'gist_attention_pattern', 'gist')
    gist_size = getattr(finetuning_args, 'gist_size', 1)
    no_loss_on_gist_tokens = getattr(finetuning_args, 'no_loss_on_gist_tokens', False)
    
    # Create custom data collator
    data_collator = DataCollatorForGistingLM(
        gist_tokens=gist_tokens,
        instruction_template=instruction_template,
        response_template=response_template,
        tokenizer=tokenizer,
        mlm=False,
        attention_pattern=attention_pattern,
        gist_size=gist_size,
        no_loss_on_gist_tokens=no_loss_on_gist_tokens,
        use_gist_position_ids=finetuning_args.use_gist_position_ids,
        use_mask_version=finetuning_args.use_mask_version,
        keep_math_span=finetuning_args.keep_math_span,
        math_start_token=finetuning_args.math_start_token,
        math_end_token=finetuning_args.math_end_token,
    )
    
    logger.info(f"Gist data collator configured with attention_pattern='{attention_pattern}', gist_size={gist_size}")
    return data_collator


def shared_gist_training_workflow(
    model_args: "ModelArguments",
    data_args: "DataArguments", 
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    generating_args: "GeneratingArguments",
    gist_training_class: type[GistSFTTrainer],
    callbacks: Optional[list["TrainerCallback"]] = None,
):
    """Run gist training workflow."""

    # Load tokenizer and template
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    # template = get_template_and_fix_tokenizer(tokenizer, data_args)

    # Load model
    model = load_model(tokenizer, model_args, finetuning_args, training_args.do_train)

    if getattr(model, "is_quantized", False) and not training_args.do_train:
        setattr(model, "_hf_peft_config_loaded", True)  # hack here: make model compatible with prediction

    # Determine instruction and response templates based on model
    if "Llama" in model_args.model_name_or_path:
        instruction_template = "<|start_header_id|>user<|end_header_id|>"
        response_template = "<|start_header_id|>assistant<|end_header_id|>\n\n"
        # Use a token that is never used
        tokenizer.pad_token = "<|reserved_special_token_5|>"

    elif any(model_name in model_args.model_name_or_path for model_name in ["Qwen", "OpenThinker"]):
        instruction_template = "<|im_start|>user"
        response_template = "<|im_start|>assistant\n"

        # Use a token that is never used
        tokenizer.pad_token = "<|fim_pad|>"
    else:

        raise ValueError(f"Unknown template for model: {model_args.model_name_or_path}")

    # Generate gist tokens
    gist_tokens = get_gist_tokens(finetuning_args.gist_size, finetuning_args.gist_token_base)
    if (local_rank:=int(os.environ.get('LOCAL_RANK', 0))) == 0:
        logger.info(f"Using gist tokens: {gist_tokens}")

    # Create the wrap gist token pattern
    if finetuning_args.wrap_gist_token:
        wrap_gist_token_pattern = BEGIN_GIST_TOKEN + "{gist_token}" + END_GIST_TOKEN
    else:
        wrap_gist_token_pattern = None

    # Add gist tokens to vocabulary
    add_gist_tokens_to_vocabulary(tokenizer, model, gist_tokens)

    # Additionally, add the wrap gist token to the special tokens
    if finetuning_args.add_gist_wrap_token_to_special_tokens:
        add_gist_tokens_to_vocabulary(tokenizer, model, [BEGIN_GIST_TOKEN, END_GIST_TOKEN])
    
    # Add math tokens to vocabulary if using math span preservation
    if finetuning_args.keep_math_span and finetuning_args.use_mask_version == "v2":
        math_tokens = [finetuning_args.math_start_token, finetuning_args.math_end_token]
        add_gist_tokens_to_vocabulary(tokenizer, model, math_tokens)

    # Load dataset
    # Right now we temporarily do not use the standard dataset loading function but instead
    # dataset_module = get_dataset(template, model_args, data_args, training_args, stage="sft", **tokenizer_module)
    # Process dataset if needed
    dataset_module = {}
    train_file_path = getattr(finetuning_args, 'train_file_path', None)
    if train_file_path:
        with training_args.main_process_first(desc="load dataset", local=(not data_args.data_shared_file_system)):
            dataset = load_dataset(train_file_path)
            logger.info(f"Processing dataset {train_file_path}")
            dataset_module["train_dataset"] = process_gist_dataset(
                finetuning_args,
                dataset["train"],
                tokenizer,
            )

    # Create data collator
    data_collator = create_gist_data_collator(
        gist_tokens=gist_tokens,
        instruction_template=instruction_template,
        response_template=response_template,
        tokenizer=tokenizer,
        finetuning_args=finetuning_args,
    )

    # Metric utils
    metric_module = {}
    if training_args.predict_with_generate:
        metric_module["compute_metrics"] = ComputeSimilarity(tokenizer=tokenizer)
    elif finetuning_args.compute_accuracy:
        metric_module["compute_metrics"] = ComputeAccuracy()
        metric_module["preprocess_logits_for_metrics"] = eval_logit_processor

    # Keyword arguments for `model.generate`
    gen_kwargs = generating_args.to_dict(obey_generation_config=True)
    gen_kwargs["eos_token_id"] = [tokenizer.eos_token_id] + tokenizer.additional_special_tokens_ids
    gen_kwargs["pad_token_id"] = tokenizer.pad_token_id

    # Apply gist formatting to datasets
    def apply_gist_formatting(dataset):
        """Apply gist token formatting to dataset."""
        def format_example(example):
            formatted_example = format_func(
                example={"text": example["text"]},
                gist_tokens=gist_tokens,
                instruction_template=instruction_template,
                response_template=response_template,
                eos_token=tokenizer.eos_token,
                insert_gist_token_in_input=finetuning_args.insert_gist_token_in_input,
                wrap_gist_token=wrap_gist_token_pattern,
                gist_size=finetuning_args.gist_size,
                split_delimiter=finetuning_args.split_delimiter,
            )
            return {"text": formatted_example["text"]}

        return dataset.map(format_example, num_proc=data_args.preprocessing_num_workers, remove_columns=dataset.column_names)

    # Apply formatting to training dataset
    logger.info("Applying gist token formatting to datasets...")
    with training_args.main_process_first(desc="pre-process dataset", local=(not data_args.data_shared_file_system)):
        dataset_module["train_dataset"] = apply_gist_formatting(dataset_module["train_dataset"])
        if "eval_dataset" in dataset_module and dataset_module["eval_dataset"] is not None:
            dataset_module["eval_dataset"] = apply_gist_formatting(dataset_module["eval_dataset"])

    if (local_rank:=int(os.environ.get('LOCAL_RANK', 0))) == 0:
        # Try to apply the attention mask to the first example
        sample = dataset_module["train_dataset"][0].copy()
        tokenized_sample = tokenizer(sample['text'])
        input_length = len(tokenizer(sample['text'].split(response_template)[0])['input_ids'])

        collated_output = data_collator([{
            'input_ids': tokenized_sample['input_ids'],
            'attention_mask': tokenized_sample['attention_mask']
        }])

        print("================================================")
        # attention_mask = collated_output['attention_mask']
        print(collated_output)

        if (debug_attention_save_path:=os.environ.get("DEBUG_ATTENTION_SAVE_PATH")) is not None:
            debug_attention_save_path = Path(debug_attention_save_path)
            if not debug_attention_save_path.parent.exists():
                debug_attention_save_path.parent.mkdir(parents=True)
            if not debug_attention_save_path.is_file() or debug_attention_save_path.suffix != ".png":
                # change the name to .png
                debug_attention_save_path = debug_attention_save_path.with_suffix(".png")

            intervals = slice(input_length-5, input_length+150)
            attention_mask = collated_output['attention_mask'][0, 0, intervals, intervals]
            tokens = [tokenizer.decode(token) for token in collated_output['input_ids'][0, intervals]]

            visualize_attention_mask_image(
                attention_mask,
                tokens,
                output_path=debug_attention_save_path
            )

    # Initialize our Trainer
    training_args.dataset_text_field = "text"
    with training_args.main_process_first(desc="initialize trainer class", local=(not data_args.data_shared_file_system)):
        trainer = gist_training_class(
            model=model,
            args=training_args,
            finetuning_args=finetuning_args,
            gist_tokens=gist_tokens,
            data_collator=data_collator,
            callbacks=callbacks,
            gen_kwargs=gen_kwargs,
            max_seq_length = data_args.cutoff_len,
            dataset_num_proc = data_args.preprocessing_num_workers,
            **dataset_module,
            **tokenizer_module,
            **metric_module,
        )

    # Log gist token information
    gist_info = trainer.get_gist_token_info()
    logger.info(f"Gist token info: {gist_info}")

    # Training
    if training_args.do_train:
        train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        trainer.save_model()
        if finetuning_args.include_effective_tokens_per_second:
            train_result.metrics["effective_tokens_per_sec"] = calculate_tps(
                dataset_module["train_dataset"], train_result.metrics, stage="gist_sft"
            )

        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()
        if trainer.is_world_process_zero() and finetuning_args.plot_loss:
            keys = ["loss"]
            if isinstance(dataset_module.get("eval_dataset"), dict):
                keys += sum(
                    [[f"eval_{key}_loss", f"eval_{key}_accuracy"] for key in dataset_module["eval_dataset"].keys()], []
                )
            else:
                keys += ["eval_loss", "eval_accuracy"]

            plot_loss(training_args.output_dir, keys=keys)

    if training_args.predict_with_generate:
        tokenizer.padding_side = "left"  # use left-padding in generation

    # Evaluation
    if training_args.do_eval:
        metrics = trainer.evaluate(metric_key_prefix="eval", **gen_kwargs)
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    # Predict
    if training_args.do_predict:
        logger.warning_rank0_once("Batch generation can be very slow. Consider using `scripts/vllm_infer.py` instead.")
        predict_results = trainer.predict(dataset_module["eval_dataset"], metric_key_prefix="predict", **gen_kwargs)
        trainer.log_metrics("predict", predict_results.metrics)
        trainer.save_metrics("predict", predict_results.metrics)
        trainer.save_predictions(dataset_module["eval_dataset"], predict_results, generating_args.skip_special_tokens)

    # Create model card
    create_modelcard_and_push(trainer, model_args, data_args, training_args, finetuning_args) 


def run_gist_sft(
    model_args: "ModelArguments",
    data_args: "DataArguments", 
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    generating_args: "GeneratingArguments",
    callbacks: Optional[list["TrainerCallback"]] = None,
):
    shared_gist_training_workflow(
        model_args=model_args,
        data_args=data_args,
        training_args=training_args,
        finetuning_args=finetuning_args,
        generating_args=generating_args,
        callbacks=callbacks,
        gist_training_class=GistSFTTrainer,
    )