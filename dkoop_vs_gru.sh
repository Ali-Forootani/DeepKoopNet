#!/bin/bash -l

# ============================================================
# SLURM configuration
# ============================================================
#SBATCH -J grukalmannet_multi_dyn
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


# ============================================================
# Strict Bash behavior
# ============================================================
set -euo pipefail


# ============================================================
# Environment
# ============================================================
module purge
module load cuda/12.2 || module load cuda || true
module load gcc/14 || true

source /u/alfo/dnn_env/bin/activate


# ============================================================
# Paths
# ============================================================
WORKDIR="/u/alfo/cross_hybrid_deepkoopformer/source"

# Change this only if your GRU/DeepKoopNet comparison Python
# file has a different filename.
PYTHON_SCRIPT="${WORKDIR}/deepkoopnet_gru_consistent.py"

RESULTS_ROOT="${WORKDIR}/results/deepkoopnet_gru_consistent"
LOGDIR="${WORKDIR}/logs"

mkdir -p "${LOGDIR}"
mkdir -p "${RESULTS_ROOT}"


# ============================================================
# Verify Python script
# ============================================================
if [[ ! -f "${PYTHON_SCRIPT}" ]]; then
    echo "ERROR: Python script does not exist:"
    echo "       ${PYTHON_SCRIPT}"
    exit 1
fi


# ============================================================
# Experiment grid
# ============================================================
# GRU has no backbone and no Koopman parameterization.
# Therefore, only one GRU experiment is required per seed.
SEEDS=(12 122 1254)

# Lorenz was already completed.
SYSTEMS=(linear pendulum vdp duffing lorenz)

IDX=${SLURM_ARRAY_TASK_ID}


# ============================================================
# Validate SLURM array index
# ============================================================
NUM_SEEDS=${#SEEDS[@]}

if (( IDX < 0 || IDX >= NUM_SEEDS )); then
    echo "ERROR: Invalid SLURM_ARRAY_TASK_ID=${IDX}"
    echo "Expected an index between 0 and $((NUM_SEEDS - 1))."
    exit 1
fi

SEED=${SEEDS[$IDX]}


# ============================================================
# GRU architecture
# ============================================================
# DeepKoopNet uses d_model=8.
# For the GRU baseline, d_model becomes the GRU hidden size.
GRU_HIDDEN_DIM=8
GRU_LAYERS=1


# ============================================================
# Print task configuration
# ============================================================
echo "============================================================"
echo "GRU-KalmanNet multi-dynamical-system experiment"
echo "============================================================"
echo "SLURM task ID       : ${IDX}"
echo "Seed                : ${SEED}"
echo "GRU hidden dimension: ${GRU_HIDDEN_DIM}"
echo "GRU layers          : ${GRU_LAYERS}"
echo "Node                : ${SLURM_NODELIST:-unset}"
echo "CUDA device         : ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Systems             : ${SYSTEMS[*]}"
echo "Python script       : ${PYTHON_SCRIPT}"
echo "Results root        : ${RESULTS_ROOT}"
echo "============================================================"


# ============================================================
# Run the systems sequentially
# ============================================================
for SYSTEM in "${SYSTEMS[@]}"; do

    # The Python code automatically adds:
    #
    # model_gru_hidden_8_layers_1_seed_<seed>
    #
    # below this directory.
    OUTDIR="${RESULTS_ROOT}/${SYSTEM}"

    mkdir -p "${OUTDIR}"

    echo ""
    echo "############################################################"
    echo "Starting GRU-KalmanNet experiment"
    echo "System       : ${SYSTEM}"
    echo "Seed         : ${SEED}"
    echo "Hidden size  : ${GRU_HIDDEN_DIM}"
    echo "GRU layers   : ${GRU_LAYERS}"
    echo "Save base dir: ${OUTDIR}"
    echo "############################################################"
    echo ""

    srun python -u "${PYTHON_SCRIPT}" \
        --model_type gru \
        --simulate "${SYSTEM}" \
        --num_traj 15 \
        --traj_len 512 \
        --dt 0.02 \
        --obs_noise 0.05 \
        --process_noise 0.001 \
        --physical_model auto \
        --save_dir "${OUTDIR}" \
        --seed "${SEED}" \
        --d_model "${GRU_HIDDEN_DIM}" \
        --num_layers "${GRU_LAYERS}" \
        --gru_layers "${GRU_LAYERS}" \
        --epochs 1000 \
        --batch_size 128 \
        --lr 0.001 \
        --weight_decay 1e-5 \
        --train_frac 0.8 \
        --lyap_weight 0.0 \
        --gain_weight 1e-3 \
        --grad_clip 0.5 \
        --print_every 10 \
        --save_predictions \
        --use_minmax_scaling \
        --prediction_max_batches 5

    EXIT_CODE=$?

    if [[ ${EXIT_CODE} -ne 0 ]]; then
        echo ""
        echo "ERROR: GRU experiment failed."
        echo "System: ${SYSTEM}"
        echo "Seed  : ${SEED}"
        echo "Code  : ${EXIT_CODE}"
        exit "${EXIT_CODE}"
    fi

    echo ""
    echo "Finished GRU-KalmanNet experiment"
    echo "System: ${SYSTEM}"
    echo "Seed  : ${SEED}"
    echo ""

done


# ============================================================
# Finished
# ============================================================
echo "============================================================"
echo "All GRU-KalmanNet systems finished successfully"
echo "SLURM task ID: ${IDX}"
echo "Seed          : ${SEED}"
echo "Systems       : ${SYSTEMS[*]}"
echo "============================================================"
