export BACKEND=${BACKEND:-fsdp}
export LOCAL_DIR=${LOCAL_DIR:-checkpoints/verl}
export TARGET_DIR=${TARGET_DIR:-$LOCAL_DIR/huggingface}

python -m verl.model_merger merge \
    --backend $BACKEND \
    --local_dir $LOCAL_DIR \
    --target_dir $TARGET_DIR