#!/bin/bash -l
#SBATCH -J gru_kalmannet_l40s
#SBATCH -p s.geany.gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=168:00:00
#SBATCH --array=0-2%3

#SBATCH -D /u/alfo/cross_hybrid_deepkoopformer/source
#SBATCH -o /u/alfo/cross_hybrid_deepkoopformer/source/logs/%x-%A_%a.out
#SBATCH -e /u/alfo/cross_hybrid_deepkoopformer/source/logs/%x-%A_%a.err

set -euo pipefail

module purge
module load cuda/12.2 || module load cuda || true
module load gcc/14 || true
source /u/alfo/dnn_env/bin/activate

mkdir -p logs
mkdir -p results/gru_kalmannet_ablation

SEEDS=(4 44 444)

IDX=${SLURM_ARRAY_TASK_ID}
SEED=${SEEDS[$IDX]}

OUTDIR="/u/alfo/cross_hybrid_deepkoopformer/source/results/gru_kalmannet_ablation/seed${SEED}_gru"

echo "GRU-KalmanNet task ${IDX}: seed=${SEED}"
echo "Node=${SLURM_NODELIST}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "Output directory: ${OUTDIR}"

srun python deepkoopnet_GRU.py \
  --model_type gru \
  --simulate lorenz \
  --num_traj 10 \
  --traj_len 500 \
  --dt 0.005 \
  --physical_model lorenz \
  --save_dir "${OUTDIR}" \
  --seed "${SEED}" \
  --d_model 32 \
  --gru_layers 1 \
  --epochs 500 \
  --batch_size 8 \
  --lr 0.00003 \
  --weight_decay 1e-5 \
  --train_frac 0.8 \
  --lyap_weight 0.0 \
  --gain_weight 1e-3 \
  --grad_clip 0.5 \
  --print_every 10 \
  --save_predictions \
  --use_minmax_scaling \
  --prediction_max_batches 5
