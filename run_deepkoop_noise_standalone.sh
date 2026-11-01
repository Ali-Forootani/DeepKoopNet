#!/bin/bash -l
# DeepKoopNet vs GRU-KalmanNet: observation-noise sensitivity (0.10, 0.20)
#SBATCH --job-name=deepkoop_noise
#SBATCH --partition=s.geany
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=168:00:00
#SBATCH --array=0-29%70
#SBATCH --chdir=/u/alfo/cross_hybrid_deepkoopformer/source
#SBATCH --output=/u/alfo/cross_hybrid_deepkoopformer/source/logs/%x-%A_%a.out
#SBATCH --error=/u/alfo/cross_hybrid_deepkoopformer/source/logs/%x-%A_%a.err

set -euo pipefail
module purge
module load gcc/14 || true
source /u/alfo/dnn_env/bin/activate

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export PYTHONUNBUFFERED=1

WORKDIR="/u/alfo/cross_hybrid_deepkoopformer/source"
PYTHON_SCRIPT="${WORKDIR}/deepkoopnet_gru_consistent.py"
RESULTS_ROOT="${WORKDIR}/results/noise_sensitivity"
mkdir -p "${RESULTS_ROOT}" "${WORKDIR}/logs"
[[ -f "${PYTHON_SCRIPT}" ]] || { echo "ERROR: Missing ${PYTHON_SCRIPT}" >&2; exit 1; }

SYSTEMS=(linear pendulum vdp duffing lorenz)
SEEDS=(12 122 1254)
NOISES=(0.10 0.20)

# 5 systems x 3 seeds x 2 noise levels = 30 tasks.
# Map task ID to system, seed, noise (noise varies fastest).
IDX=${SLURM_ARRAY_TASK_ID:?SLURM array task ID is required}
(( IDX >= 0 && IDX < 30 )) || { echo "Invalid array index ${IDX}" >&2; exit 1; }
NOISE_IDX=$(( IDX % 2 ))
SEED_IDX=$(( (IDX / 2) % 3 ))
SYSTEM_IDX=$(( IDX / 6 ))
SYSTEM=${SYSTEMS[$SYSTEM_IDX]}
SEED=${SEEDS[$SEED_IDX]}
NOISE=${NOISES[$NOISE_IDX]}

# Fixed configurations chosen from the manuscript's best test-MSE table.
# NOTE: this is exploratory selection, not independent validation.
case "${SYSTEM}" in
    linear)   BACKBONE=informer;  KOOP_KIND=permode ;;
    pendulum) BACKBONE=patchtst;  KOOP_KIND=permode ;;
    vdp)      BACKBONE=patchtst;  KOOP_KIND=permode ;;
    duffing)  BACKBONE=gatedssm;  KOOP_KIND=lowrank4 ;;
    lorenz)   BACKBONE=informer;  KOOP_KIND=lowrank4 ;;
esac

OUTDIR="${RESULTS_ROOT}/obs_noise_${NOISE}/${SYSTEM}"
mkdir -p "${OUTDIR}/gru" "${OUTDIR}/deepkoopnet"

# Shared flags. The original Python simulation is deterministic for a fixed
# system, seed and noise level, so the two runs see matching simulated data.
COMMON=(
    --simulate "${SYSTEM}"
    --num_traj 15
    --traj_len 512
    --dt 0.02
    --obs_noise "${NOISE}"
    --process_noise 0.001
    --physical_model auto
    --seed "${SEED}"
    --d_model 8
    --num_layers 1
    --epochs 1000
    --batch_size 128
    --lr 0.001
    --weight_decay 1e-5
    --train_frac 0.8
    --lyap_weight 0.0
    --gain_weight 1e-3
    --grad_clip 0.5
    --print_every 10
    --save_predictions
    --use_minmax_scaling
    --prediction_max_batches 5
    --force_cpu
)

echo "============================================================"
echo "Job=${SLURM_JOB_ID:-unset}, array task=${IDX}, node=${SLURM_NODELIST:-unset}"
echo "System=${SYSTEM}, seed=${SEED}, obs_noise=${NOISE}"
echo "DeepKoopNet backbone=${BACKBONE}, koop=${KOOP_KIND}"
echo "Results=${OUTDIR}"
echo "============================================================"

# Model 1: GRU-KalmanNet
srun python -u "${PYTHON_SCRIPT}" \
    "${COMMON[@]}" \
    --model_type gru \
    --gru_layers 1 \
    --save_dir "${OUTDIR}/gru"

# Model 2: DeepKoopNet
srun python -u "${PYTHON_SCRIPT}" \
    "${COMMON[@]}" \
    --model_type deepkoopnet \
    --backbone "${BACKBONE}" \
    --koop_kind "${KOOP_KIND}" \
    --save_dir "${OUTDIR}/deepkoopnet"

echo "DONE: system=${SYSTEM} seed=${SEED} obs_noise=${NOISE}"
