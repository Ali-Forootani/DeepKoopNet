#!/bin/bash -l
#SBATCH -J deepkoopnet_l40s
#SBATCH -p s.geany.gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=168:00:00
#SBATCH --array=0-95%8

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

SEEDS=(4 44 444)
BACKBONES=(dlinear ssm gatedssm patchtst autoformer informer itransformer timesnet)
KOOP_KINDS=(scalar permode mlp lowrank4)

IDX=${SLURM_ARRAY_TASK_ID}

NUM_BACKBONES=8
NUM_KOOP=4

SEED_IDX=$(( IDX / (NUM_BACKBONES * NUM_KOOP) ))
REM=$(( IDX % (NUM_BACKBONES * NUM_KOOP) ))

BACKBONE_IDX=$(( REM / NUM_KOOP ))
KOOP_IDX=$(( REM % NUM_KOOP ))

SEED=${SEEDS[$SEED_IDX]}
BACKBONE=${BACKBONES[$BACKBONE_IDX]}
KOOP_KIND=${KOOP_KINDS[$KOOP_IDX]}

OUTDIR="/u/alfo/cross_hybrid_deepkoopformer/source/results/deepkoopnet_ablation/seed${SEED}_${BACKBONE}_${KOOP_KIND}"

echo "DeepKoopNet task ${IDX}: seed=${SEED}, backbone=${BACKBONE}, koop_kind=${KOOP_KIND}"
echo "Node=${SLURM_NODELIST}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "Output directory: ${OUTDIR}"

srun python deepkoopnet_GRU.py \
 --simulate lorenz \
 --num_traj 10 \
 --traj_len 500 \
 --dt 0.005 \
 --physical_model lorenz \
 --save_dir "${OUTDIR}" \
 --seed "${SEED}" \
 --backbone "${BACKBONE}" \
 --koop_kind "${KOOP_KIND}" \
 --feature_window 32 \
 --patch_len 4 \
 --d_model 32 \
 --num_heads 2 \
 --num_layers 1 \
 --dim_ff 64 \
 --rho_max 0.95 \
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
 --rho_min 0.50 \
 --rho_max 0.95 \
 --eig_weight 1e-4 \
 --rho_target 0.85 \
 --prediction_max_batches 5



srun python deepkoopnet_kalman_GRU.py \
  --model_type gru \
  --simulate lorenz \
  --physical_model lorenz \
  --d_model 32 \
  --gru_layers 1 \
  --epochs 500 \
  --use_minmax_scaling
