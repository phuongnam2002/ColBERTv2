timestamp=`date "+%Y%0m%0d_%T"`
model_dir="model"
data_dir="/home/black/colbert/data"
wandb_run_name="namdp_colbert_M1"
s="123"
lr="5e-5"

CUDA_VISIBLE_DEVICES=0 python evaluate.py \
        --token_level word-level \
        --model_type supsim-cse-vietnamese \
        --seed $s \
        --gpu_id 0 \
        --max_seq_len_query 64 \
        --max_seq_len_document 256 \
        --out_features 32 \
        --pretrained \
        --pretrained_path /home/black/saturn/models