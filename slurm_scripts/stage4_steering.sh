#!/bin/bash
#SBATCH --job-name=ss_steer
#SBATCH --partition=base_suma_rtx3090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --chdir=/home/yerincho04/llm_finalproject
#SBATCH --time=00:10:00
#SBATCH --output=slurm_logs/steering_%A_%a.out
#SBATCH --error=slurm_logs/steering_%A_%a.err
#SBATCH --array=0-1   # 0=llama, 1=qwen

CONFIGS=("configs/llama_1b.yaml" "configs/qwen_1_5b.yaml")
CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}

source /home/yerincho04/gpu_env/bin/activate
mkdir -p slurm_logs results/steering

echo "Computing steering vector for: $CONFIG"
python compute_steering_vector.py --config "$CONFIG"
echo "Done — task $SLURM_ARRAY_TASK_ID"
