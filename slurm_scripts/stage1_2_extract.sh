#!/bin/bash
#SBATCH --job-name=ss_extract
#SBATCH --partition=base_suma_rtx3090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --chdir=/home/yerincho04/llm_finalproject
#SBATCH --output=slurm_logs/extract_%A_%a.out
#SBATCH --error=slurm_logs/extract_%A_%a.err
#SBATCH --array=0-5   # 2 models x 3 splits = 6 tasks

# Task index -> (config, split) mapping
CONFIGS=(
  "configs/llama_1b.yaml"
  "configs/llama_1b.yaml"
  "configs/llama_1b.yaml"
  "configs/qwen_1_5b.yaml"
  "configs/qwen_1_5b.yaml"
  "configs/qwen_1_5b.yaml"
)
SPLITS=("harmful" "jailbreak" "benign" "harmful" "jailbreak" "benign")

CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}
SPLIT=${SPLITS[$SLURM_ARRAY_TASK_ID]}

cd /home/yerincho04/llm_finalproject
source /home/yerincho04/gpu_env/bin/activate
mkdir -p slurm_logs results/activations results/responses

echo "============================================"
echo "Task:    $SLURM_ARRAY_TASK_ID"
echo "Config:  $CONFIG"
echo "Split:   $SPLIT"
echo "Node:    $SLURMD_NODENAME"
echo "GPU:     $CUDA_VISIBLE_DEVICES"
echo "============================================"

python extract_and_generate.py \
    --config  "$CONFIG" \
    --split   "$SPLIT" \
    --out_dir results

echo "Done — task $SLURM_ARRAY_TASK_ID"
