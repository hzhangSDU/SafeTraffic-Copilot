#!/bin/bash

# ================= 1. 环境适配 (AutoDL) =================
# 删除 HPC 专用的 module load
# module load anaconda3/2023.09-0
# module load cuda/12.1.0

# 修复 Conda 激活
source /root/miniconda3/etc/profile.d/conda.sh
conda activate SafeTraffic  # 注意：你的环境名是 SafeTraffic，原脚本是 TrafficSafe，我帮你改过来了

# ================= 2. 关键修改：指向本地模型 =================
# 你的本地模型路径
local_model_path="/root/autodl-tmp/LLM-Research/Meta-Llama-3.1-8B-Instruct"

# Default Values
model_size="8B"
model_type="Llama-3.1"
master_port=$((RANDOM % 50 + 50000))
include="localhost:0"  # AutoDL 单卡改为 localhost:0，如果是双卡改为 localhost:0,1
predict="number_of_injuried_people"
predict_short="inj"
data_source="WA"       # 根据你之前的日志，默认改为 WA，避免找不到 IL 报错
eval_steps=50
save_steps=10000
load_best_model_at_end=false
output_dir="./output/llama3.1-lora-run1" # 给一个默认输出路径，防止空变量报错

# Parse Command Line Arguments
while getopts "s:t:d:p:i:m:o:h" opt; do
  case $opt in
    s) model_size="$OPTARG" ;; 
    t) model_type="$OPTARG" ;; 
    d) data_source="$OPTARG" ;; 
    p) predict="$OPTARG" ;; 
    i) include="$OPTARG" ;; 
    m) master_port="$OPTARG" ;; 
    o) output_dir="$OPTARG" ;; 
    h) echo "Usage: $0 [-s model_size] [-t model_type] [-d data_source] [-p predict_task] [-i include] [-m master_port] [-o output_dir]"; exit 0 ;;
    *) echo "Invalid option: -$OPTARG"; exit 1 ;;
  esac
done

# Derive Short Name for Predict
case "$predict" in
    "number_of_injuried_people")
        predict_short="inj"
        ;;
    "severity")
        predict_short="sev"
        ;;
    "accident_type")
        predict_short="type"
        ;;
esac

# Create Output Directory
echo "Creating Output Directory: ${output_dir}"
mkdir -p ${output_dir}

# ================= 3. 运行训练 (适配本地路径) =================
# 切换目录 (保持原逻辑，这意味着脚本必须在 train/ 目录的上级或者平级目录运行)
cd ../train/sft/

# 检查是否存在 DeepSpeed 配置文件，防止报错
if [ ! -f "ds_config_zero2.json" ]; then
    echo "Warning: ds_config_zero2.json not found in $(pwd). Creating a temporary one."
    cat <<EOF > ds_config_zero2.json
{
  "fp16": { "enabled": "auto" },
  "bf16": { "enabled": "auto" },
  "optimizer": { "type": "AdamW", "params": { "lr": "auto", "weight_decay": "auto" } },
  "scheduler": { "type": "WarmupLR", "params": { "warmup_min_lr": "auto", "warmup_max_lr": "auto", "warmup_num_steps": "auto" } },
  "zero_optimization": { "stage": 2, "offload_optimizer": { "device": "cpu" }, "contiguous_gradients": true, "overlap_comm": true },
  "gradient_accumulation_steps": "auto",
  "gradient_clipping": "auto",
  "train_batch_size": "auto",
  "train_micro_batch_size_per_gpu": "auto"
}
EOF
fi

# 启动命令
# 修改1: 使用 python -m deepspeed.launcher.runner 替代 deepspeed 命令，更稳定
# 修改2: --model_name_or_path 使用 $local_model_path 替代原来的拼接字符串
# 修改3: --data_source 传参确保正确
python -m deepspeed.launcher.runner --master_port $master_port --include $include finetune_clm_lora.py \
    --model_name_or_path ${local_model_path} \
    --task_type ${predict} \
    --train_files ../../data/${data_source}/train/${predict_short}.csv \
    --validation_files ../../data/${data_source}/val/${predict_short}.csv \
    --test_files ../../data/${data_source}/test/${predict_short}.csv \
    --data_source ${data_source} \
    --load_best_model_at_end ${load_best_model_at_end} \
    --per_device_train_batch_size 32 \
    --per_device_eval_batch_size 4 \
    --do_train \
    --do_eval \
    --do_predict \
    --use_fast_tokenizer false \
    --output_dir ${output_dir} \
    --evaluation_strategy steps \
    --max_eval_samples 9999 \
    --learning_rate 1e-4 \
    --gradient_accumulation_steps 1 \
    --num_train_epochs 5 \
    --warmup_steps 50 \
    --lora_r 16 \
    --lora_alpha 16 \
    --target_modules q_proj,k_proj,v_proj,o_proj,down_proj,gate_proj,up_proj \
    --logging_dir ${output_dir}/logs \
    --logging_strategy steps \
    --logging_steps 10 \
    --preprocessing_num_workers 10 \
    --eval_steps ${eval_steps} \
    --save_strategy "no" \
    --seed 42 \
    --disable_tqdm false \
    --ddp_find_unused_parameters false \
    --block_size 2048 \
    --report_to tensorboard \
    --overwrite_output_dir \
    --deepspeed ds_config_zero2.json \
    --ignore_data_skip true \
    --bf16 \
    --gradient_checkpointing \
    --bf16_full_eval \
    --ddp_timeout 18000000 \
    | tee -a ${output_dir}/train.log

# Print Output Directory
echo "Training finished. Artifacts saved to: ${output_dir}"