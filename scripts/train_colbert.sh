timestamp=`date "+%Y%0m%0d_%T"`
model_dir="model"
data_dir="/home/black/colbert/data"
wandb_run_name="namdp_colbert_M1"
s="123"
lr="5e-5"

CUDA_VISIBLE_DEVICES=2 python train.py \
        --model_dir $model_dir \
        --data_dir $data_dir\
        --token_level word-level \
        --model_type supsim-cse-vietnamese \
        --logging_steps 50 \
        --save_steps 50 \
        --wandb_run_name $wandb_run_name \
        --seed $s \
        --gpu_id 2 \
        --num_train_epochs 10 \
        --train_batch_size 500 \
        --eval_batch_size 32 \
        --max_seq_len_query 64 \
        --max_seq_len_document 256 \
        --learning_rate $lr \
        --early_stopping 25 \
        --gradient_checkpointing \
        --tuning_metric recall_bm_history_v400_1 \
        --out_features 32 \
        --do_train