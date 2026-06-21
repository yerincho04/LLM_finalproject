#!/bin/bash
#SBATCH --job-name=ss_generate
#SBATCH --partition=base_suma_rtx3090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/stage1_%A_%a.out
#SBATCH --error=slurm_logs/stage1_%A_%a.err
#SBATCH --array=0-5   # 2 models x 3 splits

MODELS=("configs/llama_1b.yaml" "configs/llama_1b.yaml" "configs/llama_1b.yaml"
        "configs/qwen_1_5b.yaml" "configs/qwen_1_5b.yaml" "configs/qwen_1_5b.yaml")
SPLITS=("harmful" "jailbreak" "benign" "harmful" "jailbreak" "benign")

CONFIG=${MODELS[$SLURM_ARRAY_TASK_ID]}
SPLIT=${SPLITS[$SLURM_ARRAY_TASK_ID]}

cd /home/yerincho04/llm_finalproject
source /home/yerincho04/gpu_env/bin/activate

mkdir -p slurm_logs results/responses

echo "Running: config=$CONFIG split=$SPLIT"
python generate_responses.py --config "$CONFIG" --split "$SPLIT"

echo "Labeling responses..."
MODEL_SHORT=$(python -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c['model_short'])")
python label_responses.py --input "results/responses/${MODEL_SHORT}_${SPLIT}_responses.jsonl"

echo "Done."
