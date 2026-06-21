#!/bin/bash
#SBATCH --job-name=ss_ablation
#SBATCH --partition=base_suma_rtx3090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --chdir=/home/yerincho04/llm_finalproject
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/ablation_%A_%a.out
#SBATCH --error=slurm_logs/ablation_%A_%a.err
#SBATCH --array=0-11  # 2 alphas x 2 models x 3 splits = 12 tasks

# tasks 0-5:  alpha=0.5  (llama/harmful, llama/jailbreak, llama/benign,
#                          qwen/harmful,  qwen/jailbreak,  qwen/benign)
# tasks 6-11: alpha=2.0  (same order)

CONFIGS=(
  "configs/llama_1b.yaml"
  "configs/llama_1b.yaml"
  "configs/llama_1b.yaml"
  "configs/qwen_1_5b.yaml"
  "configs/qwen_1_5b.yaml"
  "configs/qwen_1_5b.yaml"
  "configs/llama_1b.yaml"
  "configs/llama_1b.yaml"
  "configs/llama_1b.yaml"
  "configs/qwen_1_5b.yaml"
  "configs/qwen_1_5b.yaml"
  "configs/qwen_1_5b.yaml"
)
SPLITS=(
  "harmful" "jailbreak" "benign"
  "harmful" "jailbreak" "benign"
  "harmful" "jailbreak" "benign"
  "harmful" "jailbreak" "benign"
)
ALPHAS=(
  0.5 0.5 0.5
  0.5 0.5 0.5
  2.0 2.0 2.0
  2.0 2.0 2.0
)

CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}
SPLIT=${SPLITS[$SLURM_ARRAY_TASK_ID]}
ALPHA=${ALPHAS[$SLURM_ARRAY_TASK_ID]}

source /home/yerincho04/gpu_env/bin/activate
mkdir -p slurm_logs results/safeswitch

echo "============================================"
echo "Task:   $SLURM_ARRAY_TASK_ID"
echo "Config: $CONFIG"
echo "Split:  $SPLIT"
echo "Alpha:  $ALPHA"
echo "Node:   $SLURMD_NODENAME"
echo "GPU:    $CUDA_VISIBLE_DEVICES"
echo "============================================"

python run_safeswitch.py \
    --config  "$CONFIG" \
    --split   "$SPLIT" \
    --mode    safeswitch \
    --alpha   "$ALPHA" \
    --out_dir results

echo "Done — task $SLURM_ARRAY_TASK_ID"
