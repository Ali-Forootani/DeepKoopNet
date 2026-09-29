#!/bin/bash -l
#SBATCH -J deepkoopnet_l40s
#SBATCH -p s.geany.gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=168:00:00
#SBATCH --array=0-39%8

#SBATCH -D /u/alfo/cross_hybrid_deepkoopformer/source
#SBATCH -o /u/alfo/cross_hybrid_deepkoopformer/source/logs/%x-%A_%a.out
#SBATCH -e /u/alfo/cross_hybrid_deepkoopformer/source/logs/%x-%A_%a.err

set -euo pipefail

module purge
module load cuda/12.2 || module load cuda || true
module load gcc/14 || true
source /u/alfo/dnn_env/bin/activate

mkdir -p logs
mkdir -p results/deepkoopnet_ablation

SEEDS=(7 42 123 2025 2026)
BACKBONES=(dlinear ssm gatedssm patchtst autoformer informer itransformer timesnet)

IDX=${SLURM_ARRAY_TASK_ID}

SEED_IDX=$(( IDX / 8 ))
BACKBONE_IDX=$(( IDX % 8 ))

SEED=${SEEDS[$SEED_IDX]}
BACKBONE=${BACKBONES[$BACKBONE_IDX]}

echo "DeepKoopNet task ${IDX}: seed=${SEED}, backbone=${BACKBONE}"
echo "Node=${SLURM_NODELIST}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

srun python deepkoopnet_kalman.py \
  --simulate lorenz \
  --save_dir /u/alfo/cross_hybrid_deepkoopformer/source/results/deepkoopnet_ablation/seed${SEED}_${BACKBONE} \
  --seed "${SEED}" \
  --backbone "${BACKBONE}" \
  --koop_kind permode \
  --feature_window 32 \
  --patch_len 4 \
  --d_model 96 \
  --num_heads 4 \
  --num_layers 3 \
  --dim_ff 96 \
  --rho_max 0.99 \
  --epochs 4000 \
  --batch_size 32 \
  --lr 0.0003 \
  --weight_decay 1e-5 \
  --train_frac 0.8 \
  --lyap_weight 0.1 \
  --gain_weight 0.0 \
  --grad_clip 1.0 \
  --print_every 10
