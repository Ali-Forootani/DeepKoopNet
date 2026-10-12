#!/bin/bash -l
#SBATCH -J deepkoopnet_multi_dyn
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
mkdir -p results/deepkoopnet_ablation_sing_cont

# ============================================================
# Grid
# ============================================================
SEEDS=(12 122 1254)
BACKBONES=(dlinear gatedssm patchtst autoformer informer itransformer timesnet)
KOOP_KINDS=(scalar permode mlp lowrank4)

# Lorenz already done, so here we run the other systems sequentially.
#SYSTEMS=(linear pendulum vdp duffing)
SYSTEMS=(lorenz)

IDX=${SLURM_ARRAY_TASK_ID}

NUM_BACKBONES=${#BACKBONES[@]}
NUM_KOOP=${#KOOP_KINDS[@]}

SEED_IDX=$(( IDX / (NUM_BACKBONES * NUM_KOOP) ))
REM=$(( IDX % (NUM_BACKBONES * NUM_KOOP) ))

BACKBONE_IDX=$(( REM / NUM_KOOP ))
KOOP_IDX=$(( REM % NUM_KOOP ))

SEED=${SEEDS[$SEED_IDX]}
BACKBONE=${BACKBONES[$BACKBONE_IDX]}
KOOP_KIND=${KOOP_KINDS[$KOOP_IDX]}

echo "============================================================"
echo "DeepKoopNet multi-dynamical-system task ${IDX}"
echo "seed=${SEED}, backbone=${BACKBONE}, koop_kind=${KOOP_KIND}"
echo "Node=${SLURM_NODELIST}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "Systems: ${SYSTEMS[*]}"
echo "============================================================"

# ============================================================
# Run systems one after another inside the same SLURM task
# ============================================================
for SYSTEM in "${SYSTEMS[@]}"; do

    OUTDIR="/u/alfo/cross_hybrid_deepkoopformer/source/results/deepkoopnet_ablation_sing_cont/${SYSTEM}/seed${SEED}_${BACKBONE}_${KOOP_KIND}"

    echo ""
    echo "############################################################"
    echo "Running system=${SYSTEM}"
    echo "seed=${SEED}, backbone=${BACKBONE}, koop_kind=${KOOP_KIND}"
    echo "Output directory: ${OUTDIR}"
    echo "############################################################"
    echo ""

    mkdir -p "${OUTDIR}"

    srun python deepkoopnet_kalman_sing_cont.py \
     --simulate "${SYSTEM}" \
     --num_traj 15 \
     --traj_len 512 \
     --dt 0.02 \
     --physical_model auto \
     --save_dir "${OUTDIR}" \
     --seed "${SEED}" \
     --backbone "${BACKBONE}" \
     --koop_kind "${KOOP_KIND}" \
     --feature_window 32 \
     --patch_len 4 \
     --d_model 8 \
     --num_heads 2 \
     --num_layers 1 \
     --dim_ff 32 \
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
     --rho_min 0.50 \
     --rho_max 0.95 \
     --eig_weight 1e-5 \
     --rho_target 0.8 \
     --prediction_max_batches 5

    echo ""
    echo "Finished system=${SYSTEM}, seed=${SEED}, backbone=${BACKBONE}, koop_kind=${KOOP_KIND}"
    echo ""

done

echo "============================================================"
echo "All systems finished for task ${IDX}"
echo "seed=${SEED}, backbone=${BACKBONE}, koop_kind=${KOOP_KIND}"
echo "============================================================"
