#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.

# Set training parameters
uid="$(date +%Y%m%d_%H%M%S)"

# Datasets 
train_dataset_name="simplescaling/s1K_tokenized"
model_name="Qwen/Qwen2.5-32B-Instruct"

# Training args 
lr=1e-5
epochs=5
batch_size=16
weight_decay=1e-4

# Gist configurations 
gist_size=1
delimiter=sentence
attention_pattern="gist"
wrap_gist_token_with_space=False
insert_gist_token_in_input=True
process_dataset=False
no_loss_on_gist_tokens=False
wrap_gist_token=False
add_gist_wrap_token_to_special_tokens=False

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --uid) uid="$2"; shift 2 ;;
        --train_dataset_name) train_dataset_name="$2"; shift 2 ;;
        --model_name) model_name="$2"; shift 2 ;;
        --lr) lr="$2"; shift 2 ;;
        --epochs) epochs="$2"; shift 2 ;;
        --batch_size) batch_size="$2"; shift 2 ;;
        --weight_decay) weight_decay="$2"; shift 2 ;;
        --gist_size) gist_size="$2"; shift 2 ;;
        --delimiter) delimiter="$2"; shift 2 ;;
        --attention_pattern) attention_pattern="$2"; shift 2 ;;
        --wrap_gist_token_with_space) wrap_gist_token_with_space="$2"; shift 2 ;;
        --insert_gist_token_in_input) insert_gist_token_in_input="$2"; shift 2 ;;
        --process_dataset) process_dataset="$2"; shift 2 ;;
        --no_loss_on_gist_tokens) no_loss_on_gist_tokens="$2"; shift 2 ;;
        --wrap_gist_token) wrap_gist_token="$2"; shift 2 ;;
        --add_gist_wrap_token_to_special_tokens) add_gist_wrap_token_to_special_tokens="$2"; shift 2 ;;
        *) echo "Unknown parameter: $1"; exit 1 ;;
    esac
done

# Get node information
node_array=$(scontrol show hostnames $SLURM_JOB_NODELIST)
nnodes=$(echo $node_array | wc -w)
head_node=($node_array)
# head_node_ip=$(ssh -o StrictHostKeyChecking=no $head_node hostname --ip-address)
head_node_ip=$head_node
export NCCL_DEBUG=INFO
export NCCL_TIMEOUT=3600
export WANDB_PROJECT="gist-exps-deepspeed"
export DISABLE_VERSION_CHECK=1

# Calculate gradient accumulation steps
gpu_count=$(nvidia-smi -L | wc -l)
grad_acc=$((batch_size/(gpu_count * nnodes)))

echo "Number of nodes: $nnodes"
echo "Number of GPUs per node: $gpu_count"
echo "Node array: $node_array"
echo "Head node: $head_node"
echo "Head node IP: $head_node_ip"
# Launch distributed training using srun
run_name="${uid}~$(basename ${model_name})~$(basename ${train_dataset_name})~bs${batch_size}~lr${lr}~epoch${epochs}~wd${weight_decay}~gz${gist_size}+d-${delimiter}+${attention_pattern}"

if [ $wrap_gist_token == True ]; then
    run_name="${run_name}+wrap_gist_token"
fi

if [ $add_gist_wrap_token_to_special_tokens == True ]; then
    run_name="${run_name}+wrap_gist_token_to_special_tokens"
fi

deepspeed --num_gpus $gpu_count --num_nodes $nnodes \
    --master_addr $head_node_ip --master_port=9901 \
    src/train.py \
    --deepspeed train/ds_config/zero3.json \
    --model_name=${model_name} \
    --stage gist_sft \
    --do_train \
    --finetuning_type full \
    --packing false \
    --neat_packing false \
    --gist_token_base="<|gist-{i}|>" \
    --gist_attention_pattern=${attention_pattern} \
    --gist_size=${gist_size} \
    --insert_gist_token_in_input=${insert_gist_token_in_input} \
    --no_loss_on_gist_tokens=${no_loss_on_gist_tokens} \
    --split_delimiter=${delimiter} \
    --wrap_gist_token=${wrap_gist_token} \
    --add_gist_wrap_token_to_special_tokens=${add_gist_wrap_token_to_special_tokens} \
    --train_file_path="${train_dataset_name}" \
    --dataset="${train_dataset_name}" \
    --remove_unused_columns true \
    --cutoff_len=32768 \
    --overwrite_cache true \
    --preprocessing_num_workers 16 \
    --dataloader_persistent_workers true \
    --dataloader_pin_memory true \
    --dataloader_num_workers 4 \
    --per_device_train_batch_size=1 \
    --gradient_accumulation_steps=$grad_acc \
    --learning_rate=${lr} \
    --num_train_epochs=${epochs} \
    --lr_scheduler_type "cosine" \
    --warmup_ratio 0.05 \
    --bf16 \
    --ddp_timeout 180000000 \
    --weight_decay=${weight_decay} \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --gradient_checkpointing \
    --logging_steps 2 \
    --eval_strategy no \
    --save_strategy no \
    --save_only_model=True \
    --output_dir="ckpts-w${WEEK_NUMBER:-0}/${run_name}" \
    --push_to_hub=false \
    --plot_loss true \
    --report_to wandb \
    --accelerator_config='{"gradient_accumulation_kwargs": {"sync_each_batch": true}}'