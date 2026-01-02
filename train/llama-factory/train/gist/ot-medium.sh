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
add_latent_gist_layer=False
use_logit_mixing=False
use_logit_averaging=False
use_gist_position_ids=
use_latent_averaging=False
use_latent_ema=False
latent_ema_iterations=1
latent_ema_iterations_end=
latent_ema_iterations_schedule="linear"
latent_averaging_weight=0.1
keep_math_span=False
use_mask_version="v1"
latent_ema_version="v1"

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
        --sequence_length) sequence_length="$2"; shift 2 ;;
        --add_latent_gist_layer) add_latent_gist_layer="$2"; shift 2 ;;
        --use_logit_mixing) use_logit_mixing="$2"; shift 2 ;;
        --use_logit_averaging) use_logit_averaging="$2"; shift 2 ;;
        --use_gist_position_ids) use_gist_position_ids="$2"; shift 2 ;;
        --use_latent_averaging) use_latent_averaging="$2"; shift 2 ;;
        --use_latent_ema) use_latent_ema="$2"; shift 2 ;;
        --latent_ema_iterations) latent_ema_iterations="$2"; shift 2 ;;
        --latent_ema_iterations_end) latent_ema_iterations_end="$2"; shift 2 ;;
        --latent_ema_iterations_schedule) latent_ema_iterations_schedule="$2"; shift 2 ;;
        --latent_averaging_weight) latent_averaging_weight="$2"; shift 2 ;;
        --keep_math_span) keep_math_span="$2"; shift 2 ;;
        --latent_ema_version) latent_ema_version="$2"; shift 2 ;;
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
export CUDA_LAUNCH_BLOCKING=1
export NCCL_TIMEOUT=3600
export WANDB_PROJECT="memr-gist-deepspeed"
export DISABLE_VERSION_CHECK=1

save_strategy=$([ "${SLURM_REQUEUE:-false}" = "true" ] && echo "epoch" || echo "no")
save_only_model=$([ "${SLURM_REQUEUE:-false}" = "true" ] && echo "False" || echo "True")
save_steps=$([ "${SLURM_REQUEUE:-false}" = "true" ] && echo "10" || echo "0")

# Select deepspeed config based on node type
if [[ $head_node == *"h200"* ]]; then
    deepspeed_config="train/ds_config/zero3.json"
else
    deepspeed_config="train/ds_config/zero3_offload.json"
fi

# Calculate gradient accumulation steps
gpu_count=$(nvidia-smi -L | wc -l)
grad_acc=$((batch_size/(gpu_count * nnodes)))

echo "Number of nodes: $nnodes"
echo "Number of GPUs per node: $gpu_count"
echo "Node array: $node_array"
echo "Head node: $head_node"
echo "Head node IP: $head_node_ip"
echo "In slurm requeue mode? SLURM_REQUEUE: $SLURM_REQUEUE"
echo "Save strategy: $save_strategy"
echo "Save only model: $save_only_model"
echo "Deepspeed config: $deepspeed_config"


run_name="${uid}~${EXPERIMENT_TYPE:-gist}~$(basename ${model_name})~$(basename ${train_dataset_name})~bs${batch_size}~lr${lr}~epoch${epochs}~l${sequence_length}~gz${gist_size}+d-${delimiter}+${attention_pattern}"

if [ $wrap_gist_token == True ]; then
    run_name="${run_name}+wrap_gist_token"
fi

if [ $add_gist_wrap_token_to_special_tokens == True ]; then
    run_name="${run_name}+wrap_gist_token_to_special_tokens"
fi

if [ $add_latent_gist_layer == True ]; then
    run_name="${run_name}+add_latent_gist_layer"
fi

if [ $use_logit_mixing == True ]; then
    run_name="${run_name}+use_logit_mixing"
fi

if [ $use_logit_averaging == True ]; then
    run_name="${run_name}+use_logit_averaging"
fi

if [ -n "$use_gist_position_ids" ]; then
    run_name="${run_name}+gist_position_ids_${use_gist_position_ids}"
fi

if [ $use_latent_averaging == True ]; then
    run_name="${run_name}+use_latent_averaging"
fi

if [ $use_latent_ema == True ]; then
    if [ -n "$latent_ema_iterations_end" ]; then
        run_name="${run_name}+use_latent_ema+iter${latent_ema_iterations}-${latent_ema_iterations_end}+${latent_ema_iterations_schedule}+weight${latent_averaging_weight}"
    else
        run_name="${run_name}+use_latent_ema+iter${latent_ema_iterations}+weight${latent_averaging_weight}"
    fi
    
    run_name="${run_name}+latent_ema_version_${latent_ema_version}"
fi

if [ $keep_math_span == True ]; then
    # Also we run another check for the name of the dataset 
    use_mask_version="v2"
    run_name="${run_name}+mask-v2+keep_math_span"
fi

torchrun \
    --nnodes=$nnodes \
    --nproc_per_node=$gpu_count \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$head_node_ip:29500 \
    src/train.py \
    --deepspeed $deepspeed_config \
    --model_name=${model_name} \
    --stage gist \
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
    --add_latent_gist_layer=${add_latent_gist_layer} \
    --use_logit_mixing=${use_logit_mixing} \
    --use_logit_averaging=${use_logit_averaging} \
    --use_gist_position_ids=${use_gist_position_ids} \
    --use_latent_averaging=${use_latent_averaging} \
    --use_latent_ema=${use_latent_ema} \
    --latent_ema_iterations=${latent_ema_iterations} \
    --latent_ema_iterations_end=${latent_ema_iterations_end} \
    --latent_ema_iterations_schedule=${latent_ema_iterations_schedule} \
    --latent_ema_version=${latent_ema_version} \
    --latent_averaging_weight=${latent_averaging_weight} \
    --use_mask_version=${use_mask_version} \
    --keep_math_span=${keep_math_span} \
    --train_file_path="${train_dataset_name}" \
    --dataset="${train_dataset_name}" \
    --remove_unused_columns true \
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
    --save_strategy $save_strategy \
    --save_steps $save_steps \
    --save_total_limit 1 \
    --save_only_model $save_only_model \
    --output_dir="ckpts-w${WEEK_NUMBER:-0}/${run_name}" \
    --push_to_hub=false \
    --plot_loss true \
    --report_to wandb \
    --accelerator_config='{"gradient_accumulation_kwargs": {"sync_each_batch": true}}'