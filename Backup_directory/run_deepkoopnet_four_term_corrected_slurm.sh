#!/bin/bash -l
#SBATCH -J dkoop_4loss
#SBATCH -p s.geany.gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=168:00:00
#SBATCH --array=0-8%3
#SBATCH -D /u/alfo/cross_hybrid_deepkoopformer/source
#SBATCH -o /u/alfo/cross_hybrid_deepkoopformer/source/logs/%x-%A_%a.out
#SBATCH -e /u/alfo/cross_hybrid_deepkoopformer/source/logs/%x-%A_%a.err

set -euo pipefail

module purge
module load cuda/12.2 || module load cuda || true
module load gcc/14 || true
source /u/alfo/dnn_env/bin/activate

WORKDIR="/u/alfo/cross_hybrid_deepkoopformer/source"
PYTHON_SCRIPT="${WORKDIR}/deepkoopnet_koopman_ablation_corrected.py"
RESULT_ROOT="${WORKDIR}/results/koopman_ablation_four_term_loss"

mkdir -p "${RESULT_ROOT}" "${WORKDIR}/logs"
[[ -f "${PYTHON_SCRIPT}" ]] || { echo "Missing Python file: ${PYTHON_SCRIPT}" >&2; exit 1; }

SYSTEMS=(vdp duffing lorenz)
SEEDS=(12 122 1254)
IDX=${SLURM_ARRAY_TASK_ID:?Must run through SLURM array}
(( IDX >= 0 && IDX < 9 )) || { echo "Invalid array index ${IDX}" >&2; exit 1; }

SYSTEM=${SYSTEMS[$((IDX / 3))]}
SEED=${SEEDS[$((IDX % 3))]}

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1

# Loss selection is implemented INSIDE the corrected Python script:
# - identity / unconstrained: state MSE + gain regularization
# - permode (full eigenvalue-constrained DeepKoopNet):
#   state MSE + innovation + temporal consistency + gain regularization
LAMBDA_INNOVATION=0.001
LAMBDA_TEMPORAL=0.001
LAMBDA_GAIN=0.001

printf 'SLURM job=%s array_task=%s host=%s GPU=%s\n' \
  "${SLURM_JOB_ID:-unknown}" "$IDX" "$(hostname)" "${CUDA_VISIBLE_DEVICES:-none}"
printf 'System=%s seed=%s variants=identity,unconstrained,permode\n' "$SYSTEM" "$SEED"
printf 'Loss weights: innovation=%s temporal=%s gain=%s\n' \
  "$LAMBDA_INNOVATION" "$LAMBDA_TEMPORAL" "$LAMBDA_GAIN"

srun python -u "${PYTHON_SCRIPT}" \
  --simulate "${SYSTEM}" \
  --seed "${SEED}" \
  --variants identity,unconstrained,permode \
  --backbone patchtst \
  --num_traj 30 \
  --traj_len 512 \
  --dt 0.02 \
  --obs_noise 0.05 \
  --process_noise 0.001 \
  --physical_model auto \
  --feature_window 32 \
  --patch_len 4 \
  --d_model 8 \
  --num_heads 4 \
  --num_layers 1 \
  --dim_ff 96 \
  --epochs 1000 \
  --batch_size 128 \
  --lr 0.001 \
  --weight_decay 1e-5 \
  --train_frac 0.7 \
  --val_frac 0.15 \
  --innovation_weight "${LAMBDA_INNOVATION}" \
  --temporal_weight "${LAMBDA_TEMPORAL}" \
  --gain_weight "${LAMBDA_GAIN}" \
  --grad_clip 0.5 \
  --print_every 10 \
  --rho_min 0.5 \
  --rho_max 0.95 \
  --use_minmax_scaling \
  --save_predictions \
  --save_dir "${RESULT_ROOT}"

echo "COMPLETED system=${SYSTEM} seed=${SEED}"
