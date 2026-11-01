#!/bin/bash -l
#SBATCH -J dkoop_fc_pairs
#SBATCH -p s.geany.gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=168:00:00
#SBATCH --array=0-3839%6
#SBATCH -D /u/alfo/cross_hybrid_deepkoopformer/source
#SBATCH -o /geany/fs/scratch/alfo/DeepKoopForecasting/results/logs/%x-%A_%a.out
#SBATCH -e /geany/fs/scratch/alfo/DeepKoopForecasting/results/logs/%x-%A_%a.err

set -euo pipefail
# SETUP BEFORE sbatch (SLURM must open log paths before this script runs):
# mkdir -p /geany/fs/scratch/alfo/DeepKoopForecasting/results/logs

module purge
module load cuda/12.2 || module load cuda || true
module load gcc/14 || true
source /u/alfo/dnn_env/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1

WORKDIR=/u/alfo/cross_hybrid_deepkoopformer/source
PYTHON_SCRIPT="$WORKDIR/deepkoopnet_forecasting_multichannel.py"
DATA_DIR="$WORKDIR"
RESULT_ROOT=/geany/fs/scratch/alfo/DeepKoopForecasting/results

DATASETS=(pressure_surface_2020.npy crypto_coins.npy t2m_2016_2d.npy wind_speeds_2020.npy df_cleaned_numeric_2.npy)
BACKBONES=(dlinear gatedssm patchtst autoformer informer itransformer timesnet)
KOOP_KINDS=(scalar permode mlp lowrank4)
SEEDS=(12 122 1254)
HORIZONS=(4 8 16 24)
FILTER_MODES=(none deepkoop)

ND=${#DATASETS[@]}; NB=${#BACKBONES[@]}; NK=${#KOOP_KINDS[@]}
NS=${#SEEDS[@]}; NH=${#HORIZONS[@]}; NM=${#FILTER_MODES[@]}
TOTAL=$((ND*NB*NK*NS*NH*NM))
IDX=${SLURM_ARRAY_TASK_ID:?Launch with sbatch --array}
(( IDX >= 0 && IDX < TOTAL )) || { echo "Invalid array index $IDX / $TOTAL" >&2; exit 1; }

tmp=$IDX
mode_idx=$((tmp%NM));tmp=$((tmp/NM))
backbone_idx=$((tmp%NB));tmp=$((tmp/NB))
koop_idx=$((tmp%NK));tmp=$((tmp/NK))
horizon_idx=$((tmp%NH));tmp=$((tmp/NH))
seed_idx=$((tmp%NS));tmp=$((tmp/NS))
dataset_idx=$((tmp%ND))

DATASET=${DATASETS[$dataset_idx]}
BACKBONE=${BACKBONES[$backbone_idx]}
KOOP_KIND=${KOOP_KINDS[$koop_idx]}
HORIZON=${HORIZONS[$horizon_idx]}
SEED=${SEEDS[$seed_idx]}
FILTER_MODE=${FILTER_MODES[$mode_idx]}
case "$DATASET" in
  pressure_surface_2020.npy|t2m_2016_2d.npy|wind_speeds_2020.npy) FEATURES=0,1,2,3,4 ;;
  crypto_coins.npy) FEATURES=0,1 ;;
  df_cleaned_numeric_2.npy) FEATURES=0,1,2,3,4,5 ;;
  *) echo "Unsupported dataset: $DATASET" >&2; exit 1 ;;
esac
DATA_PATH="$DATA_DIR/$DATASET"
[[ -f "$PYTHON_SCRIPT" ]] || { echo "Missing python: $PYTHON_SCRIPT" >&2; exit 1; }
[[ -f "$DATA_PATH" ]] || { echo "Missing data: $DATA_PATH" >&2; exit 1; }

# Filter backbone fixed for a controlled filter/no-filter comparison.
FILTER_BACKBONE=dlinear
LOOKBACK=256
FEATURE_WINDOW=16
PATCH_LEN=8
D_MODEL=64
HEADS=4
LAYERS=2
DIM_FF=128
EPOCHS=150
BATCH_SIZE=32
LR=0.0003
WEIGHT_DECAY=0.0001
PATIENCE=20
RHO_MIN=0.05
RHO_MAX=0.99
MAX_ROWS=0

DATASET_NAME=${DATASET%.npy}
RUN_DIR="$RESULT_ROOT/$FILTER_MODE/$DATASET_NAME/$BACKBONE/$KOOP_KIND/horizon_${HORIZON}/seed_${SEED}"
mkdir -p "$RUN_DIR"

printf 'task=%s/%s pair=%s dataset=%s channels=%s backbone=%s Koopman=%s filter=%s H=%s seed=%s\n' \
 "$IDX" "$TOTAL" "$((IDX/2))" "$DATASET" "$FEATURES" "$BACKBONE" "$KOOP_KIND" "$FILTER_MODE" "$HORIZON" "$SEED"

srun python -u "$PYTHON_SCRIPT" \
  --data "$DATA_PATH" --features "$FEATURES" --max-rows "$MAX_ROWS" \
  --output "$RUN_DIR" --backbone "$BACKBONE" --filter-backbone "$FILTER_BACKBONE" \
  --filter-mode "$FILTER_MODE" --koop-kind "$KOOP_KIND" \
  --lookback "$LOOKBACK" --horizon "$HORIZON" --feature-window "$FEATURE_WINDOW" \
  --patch-len "$PATCH_LEN" --d-model "$D_MODEL" --num-heads "$HEADS" \
  --num-layers "$LAYERS" --dim-ff "$DIM_FF" \
  --rho-min "$RHO_MIN" --rho-max "$RHO_MAX" \
  --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" \
  --lr "$LR" --weight-decay "$WEIGHT_DECAY" --grad-clip 1.0 \
  --patience "$PATIENCE" --train-frac 0.70 --val-frac 0.15 \
  --init-alpha 0.2 --seed "$SEED" --log-every 5

echo "COMPLETED $RUN_DIR"
