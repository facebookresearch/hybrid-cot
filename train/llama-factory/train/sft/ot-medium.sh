#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.

# Set training parameters
uid="$(date +%Y%m%d_%H%M%S)"

# Datasets 
train_dataset_name="simplescaling/s1K_tokenized"
model_name="Qwen/Qwen2.5-32B-Instruct"

# Training args 
lr=4e-5
epochs=5
batch_size=128
weight_decay=1e-4 # It won't have effect as they don't set it 
sequence_length=16384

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
        --sequence_length) sequence_length="$2"; shift 2 ;;
        *) echo "Unknown parameter: $1"; exit 1 ;;
    esac
done

# Get node information
node_array=$(scontrol show hostnames $SLURM_JOB_NODELIST)
nnodes=$(echo $node_array | wc -w)
head_node=($node_array)
# head_node_ip=$(ssh -o StrictHostKeyChecking=no $head_node hostname --ip-address)
head_node_ip=$head_node
export CUDA_LAUNCH_BLOCKING=1
export NCCL_DEBUG=INFO
export NCCL_TIMEOUT=3600
export WANDB_PROJECT="memr-sft-deepspeed"
export DISABLE_VERSION_CHECK=1

# Select deepspeed config based on node type
if [[ $head_node == *"h200"* ]]; then
    deepspeed_config="train/ds_config/zero3.json"
else
    deepspeed_config="train/ds_config/zero3.json"
fi

# Calculate gradient accumulation steps
gpu_count=$(nvidia-smi -L | wc -l)
grad_acc=$((batch_size/(gpu_count * nnodes)))

echo "Number of nodes: $nnodes"
echo "Number of GPUs per node: $gpu_count"
echo "Node array: $node_array"
echo "Head node: $head_node"
echo "Head node IP: $head_node_ip"
echo "Deepspeed config: $deepspeed_config"

run_name="${uid}~sft~$(basename ${model_name})~$(basename ${train_dataset_name})~bs${batch_size}~lr${lr}~epoch${epochs}~l${sequence_length}"

torchrun \
    --nnodes=$nnodes \
    --nproc_per_node=$gpu_count \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$head_node_ip:29500 \
    src/train.py \
    --deepspeed $deepspeed_config \
    --enable_liger_kernel false \
    --model_name_or_path=${model_name} \
    --stage sft \
    --do_train \
    --finetuning_type full \
    --packing false \
    --neat_packing false \
    --dataset="${train_dataset_name}" \
    --template=qwen \
    --cutoff_len=${sequence_length} \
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
    --warmup_ratio 0.1 \
    --bf16 \
    --ddp_timeout 180000000 \
    --adam_beta1 0.9 \
    --adam_beta2 0.999 \
    --gradient_checkpointing \
    --logging_steps 2 \
    --eval_strategy no \
    --save_strategy "no" \
    --save_total_limit 2 \
    --save_only_model=True \
    --output_dir="ckpts-w${WEEK_NUMBER:-0}/${run_name}" \
    --push_to_hub=false \
    --plot_loss true \
    --report_to wandb \
    --accelerator_config='{"gradient_accumulation_kwargs": {"sync_each_batch": true}}'