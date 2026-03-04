# RL script for thinking mode for Dr. SCI RL post training
# - Unified RL with both verifiable and open-ended samples in Dr. SCI dataset
# - SciRubric-Guided RL for open-neded samples: Rubric-based rewards with model-based final answer verification
# - Dynamic Difficulty Curriculum throughout RL
set -ex

### cluster parameters.
# This part needs modification according to environment variables in your cluster.
export NODE_RANK=${NODE_RANK:=${CURRENT_TASK_INDEX}} 
export MASTER_ADDR=${MASTER_ADDR:=${IP_worker_0}}
export MASTER_PORT=${MASTER_PORT:=${PORT_LIST_worker_0_http}}
export GPU_PER_NODE_COUNT=${GPU_PER_NODE_COUNT:=8}

### Keys.
# Change accordingly
export WANDB_API_KEY="" 
export WANDB_PROJECT=verl_DR_SCI
export HF_TOKEN=""

# can make training faster or stable, depends on your infrastructure
export NCCL_IB_TIMEOUT=32
export TORCH_NCCL_ENABLE_MONITORING=0
export NCCL_IBEXT_DISABLE=1
export NCCL_NVLS_ENABLE=1
export NCCL_IB_HCA=mlx5
export UCX_NET_DEVICES=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1,mlx5_4:1,mlx5_5:1,mlx5_6:1,mlx5_7:1
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export RAY_memory_monitor_refresh_ms=0
export RAY_LOGGING_LEVEL=DEBUG
export HYDRA_FULL_ERROR=1
export RAY_NUM_NODES=$AZUREML_NODE_COUNT

### Experiment hyperparameters
export BS=${BS:=2} 
export DATA_ROOT=${DATA_ROOT:-./processed_data}
export TEST_DATA_ROOT=${TEST_DATA_ROOT:-test_data}
export LLM_PATH=${LLM_PATH:-Qwen/Qwen3-4B-Base}
export LLM_NAME=${LLM_NAME:-$(basename "$LLM_PATH")}
export VERIFIER_PATH=${VERIFIER_PATH:-Qwen/Qwen3-4B}
export REQUIRES_ANSWER_VERIFY=${REQUIRES_ANSWER_VERIFY:-False}
export SERIOUS_ESSENTIAL_RUBRICS=${SERIOUS_ESSENTIAL_RUBRICS:-False}
if [[ "$LLM_PATH" == *"checkpoints/"* ]]; then # if we use start from a checkpoint, the EXP_NAME is relative path of checkpoint
    export EXP_NAME=$(echo "$LLM_PATH" | sed 's|.*/checkpoints/||')
else # else EXP_NAME is the LLM's name
    export EXP_NAME=$LLM_NAME
fi
export CHAT_TEMPLATE_PATH=${CHAT_TEMPLATE_PATH:-examples/chat_templates/Qwen3_self.jinja}
export RAND_NUMBER=${RAND_NUMBER:-$((RANDOM % 1000000))}  # A random number to discriminate different runs. setting "export RAND_NUMBER=xxxxx" will force the value of this number and can be used to resume experiments
export OUTPUT_ROOT=${OUTPUT_ROOT:-verl_results/checkpoints}
wandb login

sleep 10

if [ "$NODE_RANK" -eq 0 ]; then
    ray start --head --port=6379 --include-dashboard=false --block  &
    
    # Wait for all nodes to join the Ray cluster
    echo "Waiting for all $RAY_NUM_NODES nodes to join the Ray cluster..."
    
    max_wait_time=1200  # 20 minutes timeout
    check_interval=10   # Check every 10 seconds
    elapsed_time=0
    
    while [ $elapsed_time -lt $max_wait_time ]; do
        if ray status >/dev/null 2>&1; then
            # Count alive nodes from ray status output
            available_nodes=$(ray status 2>/dev/null | sed -n '/^Active:/,/^Pending:/p' | grep -E '^[[:space:]]*[0-9]' | wc -l)
            echo "Available nodes: $available_nodes/$RAY_NUM_NODES"
            
            if [ "$available_nodes" -ge "$RAY_NUM_NODES" ]; then
                echo "All nodes are ready!"
                break
            fi
        else
            echo "Ray cluster not ready yet..."
        fi
        
        sleep $check_interval
        elapsed_time=$((elapsed_time + check_interval))
    done
    
    if [ $elapsed_time -ge $max_wait_time ]; then
        echo "Timeout: Ray cluster not fully ready after ${max_wait_time}s"
        echo "Proceeding anyway..."
    fi
    # data.max_validation_length=28672 \
    python3 -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        +data.train_dataset.name=RLHFDiffDataset \
        data.train_files=$DATA_ROOT/DR_SCI_combined_with_diff.parquet \
        data.val_files="['${TEST_DATA_ROOT}/aime/aime2024_test.parquet','${TEST_DATA_ROOT}/gpqa/gpqa_diamond_test.parquet','${TEST_DATA_ROOT}/gpqa/gpqa_diamond_general_rewriteq.parquet']" \
        data.train_batch_size=1024 \
        data.max_prompt_length=2048 \
        data.max_response_length=14336 \
        data.max_validation_length=30720 \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        data.chat_template_path=$CHAT_TEMPLATE_PATH \
        '+data.apply_chat_template_kwargs={'enable_thinking':True}' \
        reward_model.enable=True \
        reward_model.model.path=${VERIFIER_PATH} \
        reward_model.strategy=rubric_verifier \
        reward_model.reward_manager=naive \
        reward_model.micro_batch_size=0 \
        +reward_model.gpu_memory_utilization=0.30 \
        +reward_model.always_rubrics=False \
        +reward_model.explicit_rubrics=True \
        +reward_model.serious_essential_rubrics=${SERIOUS_ESSENTIAL_RUBRICS} \
        +reward_model.requires_answer_verify=${REQUIRES_ANSWER_VERIFY} \
        actor_rollout_ref.model.path=$LLM_PATH \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
        actor_rollout_ref.actor.optim.warmup_style=cosine \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.ppo_mini_batch_size=256 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$BS\
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.001 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.actor.entropy_coeff=0 \
        actor_rollout_ref.actor.clip_ratio_low=0.2 \
        actor_rollout_ref.actor.clip_ratio_high=0.28 \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$((4 * BS)) \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
        actor_rollout_ref.rollout.n=8 \
        actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$((4 * BS)) \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
        actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
        actor_rollout_ref.rollout.val_kwargs.n=1 \
        actor_rollout_ref.rollout.val_kwargs.do_sample=True \
        algorithm.use_kl_in_reward=False \
        trainer.critic_warmup=0 \
        trainer.logger='["console","wandb"]' \
        trainer.project_name=$WANDB_PROJECT \
        trainer.experiment_name="${LLM_NAME}_${RAND_NUMBER}_Dr_SCI_FINAL_FULL" \
        trainer.default_local_dir=$OUTPUT_ROOT/$LLM_NAME/Dr_SCI_FINAL_FULL/${RAND_NUMBER} \
        trainer.resume_mode=auto \
        trainer.val_before_train=True \
        trainer.validation_data_dir=$OUTPUT_ROOT/$LLM_NAME/Dr_SCI_FINAL_FULL/${RAND_NUMBER}/val_data \
        trainer.n_gpus_per_node=$GPU_PER_NODE_COUNT \
        trainer.nnodes=$AZUREML_NODE_COUNT \
        trainer.save_freq=50 \
        trainer.test_freq=10 \
        trainer.total_epochs=10 $@
else
    ray start --address=${MASTER_ADDR}:6379 --num-gpus=$GPU_PER_NODE_COUNT --block
fi