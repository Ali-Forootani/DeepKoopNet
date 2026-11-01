# DeepKoopNet: Physics-Informed Koopman Learning for Neural State Estimation

**DeepKoopNet** is a research implementation of a physics-informed neural state estimator that combines a known (or approximate) dynamical model with data-driven measurement correction. It uses **KalmanNet-style innovation features**, configurable **time-series feature extractors**, **learnable spectrally constrained Koopman operators**, and a neural gain network to estimate partially observed dynamical states.

The repository also contains a **GRU-KalmanNet baseline** implemented in a shared experimental pipeline, enabling controlled comparisons across multiple dynamical systems and observation-noise levels.

**Author:** Ali Forootani  
**Research code:** Python / PyTorch  
**Evaluation:** Synthetic dynamical systems, state-estimation errors, Koopman spectral diagnostics, and observation-noise sensitivity  
**Execution:** Local CPU/GPU or SLURM-managed HPC clusters

> **Scope.** This README documents the two supplied Python implementations and the three supplied SLURM configurations. It does not claim publication results or benchmark outcomes that were not provided. The filenames below are those invoked in the supplied job scripts; name your local copies accordingly.

## Contents

1. [Overview](#overview)
2. [Method](#method)
3. [Available models and backbones](#available-models-and-backbones)
4. [Supported dynamical systems](#supported-dynamical-systems)
5. [Repository layout](#repository-layout)
6. [Installation](#installation)
7. [Quick start](#quick-start)
8. [Custom datasets](#custom-datasets)
9. [Experimental protocol](#experimental-protocol)
10. [SLURM experiments](#slurm-experiments)
11. [Command-line arguments](#command-line-arguments)
12. [Output files and diagnostics](#output-files-and-diagnostics)
13. [Reproducing and analyzing experiments](#reproducing-and-analyzing-experiments)
14. [Important methodological notes](#important-methodological-notes)
15. [Troubleshooting](#troubleshooting)
16. [Citation and licensing](#citation-and-licensing)

## Overview

Classical state estimation corrects a dynamical-model prediction using information from noisy measurements. DeepKoopNet retains this **predict–correct** structure, but learns the measurement-update gain from a rolling window of informative features.

Its processing pipeline is:

```text
 Noisy observations y_t              Optional controls u_t
          |                                     |
          v                                     v
  Physical state predictor:  x_t^- = f(x_{t-1}^+, u_t)
          |
          v
  Predicted observation:     y_t^- = h(x_t^-)
          |
          +---- Innovation: y_t - y_t^-
          +---- Observation and state differences
          |
          v
  Rolling feature window Phi_t (length W)
          |
          v
  Selectable time-series backbone
          |
          v
  Latent representation h_t
          |
          v
  Learnable Koopman operator: z_t = K_theta h_t
          |
          +---- concatenate with current feature phi_t
          v
  Neural gain head: G_theta(z_t, phi_t)
          |
          v
  Estimated correction gain K_t
          |
          v
  Corrected estimate: x_t^+ = x_t^- + eta K_t (y_t - y_t^-)
          |
          v
  Next filtering step
```

**DeepKoopNet is a neural filter/state estimator, not simply a free-running sequence forecaster.** The provided training and evaluation code reconstructs hidden state trajectories from observations and a physical transition model. In the supplied code, the true initial state is passed to the model during training and evaluation (see [Important methodological notes](#important-methodological-notes)).

### Research questions supported

- How do different sequence-processing backbones affect state-estimation accuracy?
- What is the effect of the parameterization of the Koopman spectrum?
- How does DeepKoopNet compare against a GRU-based KalmanNet implementation with a common training and simulation pipeline?
- How does the comparison change when observation noise increases?
- How do gain regularization and bounded Koopman eigenvalues affect training and diagnostic spectra?

## Method

### State-space formulation

For hidden state $x_t\in\mathbb{R}^{n_x}$, observation $y_t\in\mathbb{R}^{n_y}$, and optional control $u_t\in\mathbb{R}^{n_u}$, the filtering framework uses physical transition and observation mappings:

$$
 x_t=f(x_{t-1},u_t)+w_t,\qquad
 y_t=h(x_t)+v_t.
$$

The supplied implementations perform a physics-based prediction followed by a learned measurement correction:

$$
 \widehat x_t^- = f(\widehat x_{t-1}^+,u_t),
 \qquad \widehat y_t^-=h(\widehat x_t^-),
$$

$$
 e_t=y_t-\widehat y_t^-,\qquad
 \widehat x_t^+=\widehat x_t^-+\eta\,K_t e_t,
 \quad\eta=\sigma(a),
$$

where $K_t\in\mathbb{R}^{n_x\times n_y}$ is the learned update gain and $\eta$ is a learnable scalar damping factor. The code initializes the damping logit at `-2.0`.

### KalmanNet-style feature construction

At each time step, the feature vector concatenates:

$$
 \phi_t=\Big[
 y_t-y_{t-1},\;
 y_t-h(\widehat x_t^-),\;
 \widehat x_t^--\widehat x_{t-1}^+,\;
 \widehat x_{t-1}^+-\widehat x_{t-2}^+,\;
 u_t\ \text{(when enabled)}
 \Big].
$$

A layer-normalization module processes this feature vector. A rolling window of length $W$ forms $\Phi_t$, which is passed to a selectable backbone.

### Backbone, Koopman transformation, and gain

The backbone produces a latent feature $h_t\in\mathbb R^d$. A learned Koopman matrix transforms that representation:

$$
 \widetilde h_t=\mathrm{LayerNorm}(\mathrm{Backbone}(\Phi_t)),
 \qquad z_t=K_\theta\widetilde h_t.
$$

The update gain comes from a feed-forward network applied to $[z_t,\phi_t]$. The neural gain component is bounded with `0.1 * tanh(...)`; optionally, a learned nominal gain matrix is added:

$$
 K_t=\mathrm{reshape}\!\left(0.1\tanh[G_\theta(z_t,\phi_t)]\right)
 +K_{\mathrm{nom}}.
$$

The $K_{\mathrm{nom}}$ term is omitted when `--no_residual_gain` is specified. In the implementation the Koopman transformation is applied **once per time step to the backbone output**; it is **not** used as a repeatedly applied recurrent latent transition. Consequently, stability of the learned Koopman matrix should not be interpreted as a proof of global nonlinear filtering stability.

### Eigenvalue-controlled Koopman operators

The implementation constructs

$$
 K_\theta=Q\,\mathrm{diag}(\lambda_1,\ldots,\lambda_d)\,Q^\top,
 \qquad Q^\top Q=I,
$$

with $Q$ obtained using a QR factorization. Eigenvalues are parameterized by a sigmoid mapping:

$$
 \lambda_i=\rho_{\min}+(\rho_{\max}-\rho_{\min})\sigma(a_i).
$$

For the benchmark settings, $\rho_{\min}=0.50$ and $\rho_{\max}=0.95$. Thus, the modeled real eigenvalues are constrained inside that positive interval, up to floating-point effects.

| `--koop_kind` | Parameterization | Interpretation |
|---|---|---|
| `scalar` | Shared $\lambda$ across all latent dimensions | Isotropic latent scaling |
| `permode` | Independent bounded eigenvalue per latent dimension | Mode-specific decay factors |
| `mlp` | Small MLP generates the bounded eigenvalue profile | Nonlinear spectrum parameterization |
| `lowrank4` | Eigenvalue logits of the form $\beta+Bc$, with rank 4 | Low-rank **spectrum parameterization** |

**Important:** `lowrank4` does **not** mean that the full Koopman matrix $K_\theta$ has rank 4. The low-rank constraint applies to the **parameterization of the eigenvalue logits**. The constructed matrix is not intentionally rank-deficient.

### Training objective

The shared comparison implementation uses the objective

$$
\begin{aligned}
\mathcal{L} ={}& \mathcal{L}_{\mathrm{state}}
+ \lambda_g \mathcal{L}_{\mathrm{gain}}
+ \lambda_e \mathcal{L}_{\mathrm{eig}}
+ \lambda_{\mathrm{lyap}} \mathcal{L}_{\mathrm{lyap}}, \\
\mathcal{L}_{\mathrm{state}} ={}& \mathrm{MSE}(\widehat{X},X), \\
\mathcal{L}_{\mathrm{gain}} ={}& \mathrm{mean}(K_t^2), \\
\mathcal{L}_{\mathrm{eig}} ={}& \mathrm{mean}\left[(|\lambda_i|-\rho_{\mathrm{target}})^2\right].
\end{aligned}
$$

In the supplied **one-shot** implementation, the Lyapunov residual term is explicitly set to **zero** for both DeepKoopNet and GRU-KalmanNet. Therefore, setting `--lyap_weight` to a nonzero value does not activate a nontrivial Lyapunov regularizer in this code version.

Benchmark jobs use `gain_weight=1e-3`. The initial full DeepKoopNet grid also uses `eig_weight=1e-5` and `rho_target=0.8`; the unified GRU comparison/noise scripts leave `eig_weight` at its default of zero unless explicitly added. Training uses **AdamW**, gradient-norm clipping, and trajectory-level train/test splitting.

## Available models and backbones

### Python entry points

| Script | Purpose | Supported models |
|---|---|---|
| `deepkoopnet_kalman_sing_cont.py` | Standalone DeepKoopNet experiments and backbone sweeps | DeepKoopNet |
| `deepkoopnet_gru_consistent.py` | Shared-pipeline architecture comparison and noise experiments | DeepKoopNet, GRU-KalmanNet |

The supplied code uses corresponding output-directory naming conventions that differ between these scripts; see [Output files and diagnostics](#output-files-and-diagnostics).

### Backbones

| CLI value | Implemented family | Notes |
|---|---|---|
| `dlinear` | DLinear-inspired temporal projection and feature mixing | Compact linear backbone |
| `ssm` | State-space-model-inspired recurrence | Available in Python, not included in the main seven-backbone SLURM grid |
| `gatedssm` | Gated state-space-model-inspired recurrence | Included in main grid |
| `patchtst` | Patch-based Transformer encoder | Uses patches and a learned class token |
| `autoformer` | Autoformer-inspired decomposition/Transformer | Simplified implementation, not a claim of a full reference reproduction |
| `informer` | Informer-inspired encoder | Uses the repository's simplified Transformer implementation |
| `itransformer` | iTransformer-inspired encoder | Uses the repository's implemented temporal encoding/pooling |
| `timesnet` | TimesNet-inspired convolutional blocks | Simplified multiscale convolutional feature extractor |

> The CLI supports **eight** backbone names, including `ssm`. The supplied main SLURM sweep uses **seven**: `dlinear`, `gatedssm`, `patchtst`, `autoformer`, `informer`, `itransformer`, and `timesnet`.

### GRU-KalmanNet baseline

The unified script constructs a GRU-based gain estimator using `--model_type gru`. The baseline shares the simulation, physical prediction model, training optimizer, data split, and major loss settings with DeepKoopNet. It has **no Koopman operator**, no `--koop_kind`, and no selectable time-series backbone. Under the provided scripts, the GRU hidden dimension is 8 with one GRU layer. Matching hidden dimension does **not**, by itself, establish matched parameter count or runtime.

## Supported dynamical systems

Five simulation environments are implemented. The dimensions and controls below are based on the supplied simulator, not on generic definitions of the systems.

| System (`--simulate`) | State dimension | Observation dimension | Control dimension | Simulator details |
|---|---:|---:|---:|---|
| `linear` | 4 | 2 | 0 | Four-dimensional discrete linear model; observes the first two states |
| `pendulum` | 2 | 1 | 1 | Controlled, damped nonlinear pendulum; observes angle |
| `vdp` | 2 | 1 | 0 | Van der Pol oscillator with $\mu=2$; observes position |
| `duffing` | 2 | 1 | 1 | Forced Duffing oscillator with $\delta=0.2$, $\alpha=-1$, $\beta=1$, forcing amplitude `0.3`, and forcing frequency `1.2` |
| `lorenz` | 3 | 3 | 0 | Lorenz system with $\sigma=10$, $\rho=28$, $\beta=8/3$; observes all three states |

The simulator includes additive process noise and observation noise. The supplied SLURM configurations use `--dt 0.02` for **all five systems**, including Lorenz. Pendulum integration uses a semi-implicit update; Van der Pol, Duffing, and Lorenz use explicit time stepping in the supplied code.

`--physical_model auto` chooses the corresponding physical transition/observation model when `--simulate` specifies one of these systems. For custom `.npz` datasets, `auto` resolves to `identity` unless a simulation name is supplied; select an appropriate physical model explicitly when necessary.

## Repository layout

The following tree reflects the **files and outputs referenced by the supplied materials**. SLURM filenames are suggested names for the three pasted batch scripts; adjust them to match your checkout.

```text
source/
├── README.md
├── deepkoopnet_kalman_sing_cont.py       # Standalone DeepKoopNet
├── deepkoopnet_gru_consistent.py        # Unified DeepKoopNet/GRU comparison
├── slurm_deepkoopnet_grid.sh            # Suggested name: 96-task grid
├── slurm_gru_baseline.sh                # Suggested name: 3-task GRU baseline
├── slurm_noise_sensitivity.sh           # Suggested name: 30-task CPU study
├── logs/                                # SLURM stdout/stderr
└── results/
    ├── deepkoopnet_ablation_sing_cont/  # Backbone × Koopman × seed × system
    ├── deepkoopnet_gru_consistent/      # GRU system/seed runs
    └── noise_sensitivity/               # Observation-noise comparison
```

The `.sh` files above are **not asserted to exist under those names**; the three batch-script contents were supplied without filenames. Save them using the suggested names (or update the commands below).

## Installation

### Requirements

- Linux or another operating system with a working PyTorch installation.
- Python 3 with `numpy`, `pandas`, and `torch`.
- A CUDA-enabled PyTorch environment for GPU jobs; CPU execution is also supported.
- SLURM only for HPC job-array execution.

The imported third-party runtime packages in the supplied Python scripts are **NumPy, pandas, and PyTorch**; no additional pip package is imported for the core implementation.

### Local installation example

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas torch
```

For CUDA, install a PyTorch build compatible with the actual GPU drivers and environment. The batch scripts attempt to load a CUDA module but do not themselves install PyTorch.

### HPC environment used in the provided scripts

```bash
module purge
module load cuda/12.2 || module load cuda || true
module load gcc/14 || true
source /u/alfo/dnn_env/bin/activate
```

The supplied scripts reference the project path:

```text
/u/alfo/cross_hybrid_deepkoopformer/source
```

Change this path, the virtual environment, partition names, and GPU resource requests when running on another cluster. Create the `logs` directory **before** submitting jobs, because SLURM may need to open log files before the script begins:

```bash
mkdir -p /u/alfo/cross_hybrid_deepkoopformer/source/logs
```

### Verify command-line options

```bash
python deepkoopnet_kalman_sing_cont.py --help
python deepkoopnet_gru_consistent.py --help
```

## Quick start

All commands below run from the directory containing the two Python scripts.

### 1. Small DeepKoopNet smoke test

```bash
python deepkoopnet_gru_consistent.py \
  --model_type deepkoopnet \
  --simulate pendulum \
  --physical_model auto \
  --num_traj 15 --traj_len 128 --dt 0.02 \
  --obs_noise 0.05 --process_noise 0.001 \
  --backbone patchtst --koop_kind permode \
  --feature_window 32 --patch_len 4 \
  --d_model 8 --num_heads 2 --num_layers 1 --dim_ff 32 \
  --epochs 5 --batch_size 8 --train_frac 0.8 \
  --gain_weight 1e-3 --use_minmax_scaling \
  --save_predictions --prediction_max_batches 2 \
  --seed 12 --force_cpu --save_dir results/smoke_test
```

This is a quick functional check, **not** a benchmark-quality experiment.

### 2. Standalone DeepKoopNet benchmark-style run

```bash
python deepkoopnet_kalman_sing_cont.py \
  --simulate lorenz \
  --num_traj 15 --traj_len 512 --dt 0.02 \
  --physical_model auto \
  --seed 12 \
  --backbone informer --koop_kind lowrank4 \
  --feature_window 32 --patch_len 4 \
  --d_model 8 --num_heads 2 --num_layers 1 --dim_ff 32 \
  --epochs 1000 --batch_size 128 --lr 0.001 \
  --weight_decay 1e-5 --train_frac 0.8 \
  --lyap_weight 0.0 --gain_weight 1e-3 \
  --grad_clip 0.5 --print_every 10 \
  --use_minmax_scaling \
  --rho_min 0.50 --rho_max 0.95 \
  --eig_weight 1e-5 --rho_target 0.8 \
  --save_predictions --prediction_max_batches 5 \
  --save_dir results/manual_deepkoopnet
```

### 3. GRU-KalmanNet baseline

```bash
python deepkoopnet_gru_consistent.py \
  --model_type gru \
  --simulate lorenz \
  --num_traj 15 --traj_len 512 --dt 0.02 \
  --obs_noise 0.05 --process_noise 0.001 \
  --physical_model auto \
  --seed 12 \
  --d_model 8 --num_layers 1 --gru_layers 1 \
  --epochs 1000 --batch_size 128 --lr 0.001 \
  --weight_decay 1e-5 --train_frac 0.8 \
  --lyap_weight 0.0 --gain_weight 1e-3 \
  --grad_clip 0.5 --print_every 10 \
  --use_minmax_scaling \
  --save_predictions --prediction_max_batches 5 \
  --save_dir results/manual_gru
```

### 4. Multiple backbones in one process

Both Python scripts support `--backbones`, with `all` selecting all eight implemented backbones:

```bash
python deepkoopnet_kalman_sing_cont.py \
  --simulate linear --num_traj 15 --traj_len 128 \
  --backbones dlinear,gatedssm,patchtst \
  --koop_kind permode \
  --d_model 8 --num_heads 2 --num_layers 1 --dim_ff 32 \
  --epochs 5 --batch_size 8 --force_cpu \
  --save_dir results/backbone_demo
```

This mode writes `all_backbones_summary.csv` and `all_backbones_summary.json` in the chosen **base** output directory in addition to run-specific outputs. It is sequential, not a SLURM array.

## Custom datasets

Use `--data` to load an `.npz` file containing:

| Array | Expected shape | Meaning |
|---|---|---|
| `X` | `(N, T, state_dim)` | Ground-truth state trajectories |
| `Y` | `(N, T, obs_dim)` | Measured/observed trajectories |
| `U` | `(N, T, control_dim)`, optional | Control inputs |

`N` is the number of independent trajectories and `T` is the trajectory length. `X` and `Y` must agree on `N` and `T`. The code trains against **known target states** `X`; it is not an unsupervised state estimator.

Create an input file:

```python
import numpy as np

# Replace the example arrays with actual trajectories.
X = np.zeros((20, 128, 2), dtype=np.float32)
Y = np.zeros((20, 128, 1), dtype=np.float32)
np.savez("my_dataset.npz", X=X, Y=Y)
```

Run with an appropriate physical model:

```bash
python deepkoopnet_gru_consistent.py \
  --model_type deepkoopnet \
  --data my_dataset.npz \
  --physical_model identity \
  --backbone gatedssm --koop_kind permode \
  --d_model 8 --num_layers 1 \
  --epochs 100 --train_frac 0.8 \
  --save_dir results/custom_data
```

`identity` is only an example fallback: for a meaningful physics-informed experiment, the transition `f` and observation mapping `h` must match the data. The implementation provides built-in physical models but not a generic CLI for arbitrary user-defined dynamics. Also, the identity observation model may be unsuitable when state and observation dimensions differ; adapt the model code as necessary.

To save simulation data for reuse, use `--save_data path/to/data.npz` together with `--simulate ...`. Simulation is reproducible for fixed code, seed, parameters, and environment, subject to numerical and hardware effects.

### Normalization

`--use_minmax_scaling` independently rescales each state/observation/control channel to `[-1, 1]`, using **training-trajectory statistics only**. The fitted scaling metadata is saved as `minmax_scaler.npz`. Do not compare normalized-space error values directly against physical-unit error values without transforming predictions and targets consistently.

## Experimental protocol

### Main DeepKoopNet grid

The first supplied SLURM script defines the following values:

| Component | Setting |
|---|---|
| Seeds | `12, 122, 1254` |
| Backbones in the SLURM grid | `dlinear, gatedssm, patchtst, autoformer, informer, itransformer, timesnet` |
| Koopman parameterizations | `scalar, permode, mlp, lowrank4` |
| Systems currently enabled in the pasted script | `lorenz` |
| Other systems shown commented out | `linear, pendulum, vdp, duffing` |
| Trajectories / steps | `15 / 512` |
| Time step | `0.02` |
| Optimizer | AdamW |
| Epochs | `1000` |
| Batch size | `128` |
| Learning rate | `0.001` |
| Weight decay | `1e-5` |
| Train fraction | `0.8` |
| Feature window / patch length | `32 / 4` |
| Latent width / layers / heads / FF width | `8 / 1 / 2 / 32` |
| Gain weight | `1e-3` |
| Eigenvalue penalty weight / target | `1e-5 / 0.8` |
| Eigenvalue interval | `[0.50, 0.95]` |
| Gradient clipping | `0.5` |
| Lyapunov weight | `0.0` |
| Prediction saving | Enabled; at most 5 batches per split |

There are **3 × 7 × 4 = 84 distinct (seed, backbone, Koopman) combinations per system** in this pasted script, **not 96**. However, the SLURM header specifies `--array=0-95%8` (96 task IDs) while the grid maps indices using 7 backbones. **Task IDs 84–95 index outside the three-element `SEEDS` array and will fail with `set -u`.** Change the header to:

```bash
#SBATCH --array=0-83%8
```

If instead an **eight-backbone sweep** is intended, add `ssm` to `BACKBONES=(...)`; then `0-95` correctly covers `3 × 8 × 4 = 96` combinations. **Do not silently change the grid or array bound when reporting reproducibility.**

With all five systems uncommented in the seven-backbone configuration, the full grid comprises **420 model–system runs** (84 per system). For the single active Lorenz system, it comprises **84** runs. The batch script executes each enabled system **sequentially inside an array task**; the number of SLURM array tasks does not multiply by the number of systems.

### GRU baseline

The second supplied job script sets one array element per seed:

- `#SBATCH --array=0-2%3` → 3 seed tasks.
- `SYSTEMS=(linear pendulum vdp duffing lorenz)` → 5 systems per task, executed sequentially.
- GRU hidden size `8`, GRU layers `1`, and 1000 epochs.
- Fixed observation noise `0.05` and process noise `0.001`.

Total requested experiments: **3 seeds × 5 systems = 15 GRU fits**.

The `--model_type gru` flag is available only in `deepkoopnet_gru_consistent.py`.

### Observation-noise sensitivity

The third supplied job script uses a separate CPU-only comparison, with one SLURM array task per (system, seed, noise) tuple:

- Five systems: `linear`, `pendulum`, `vdp`, `duffing`, `lorenz`.
- Three seeds: `12`, `122`, `1254`.
- Observation-noise standard deviations: `0.10`, `0.20`.
- Process-noise standard deviation: `0.001`.
- Two models per task: **GRU-KalmanNet first, DeepKoopNet second**.
- Common architecture/training settings, including latent/hidden width 8 and 1000 epochs.
- `--force_cpu` and `CUDA_VISIBLE_DEVICES=""`.

The script schedules **5 × 3 × 2 = 30 tasks**, each training two models, for **60 model fits**. Its `--array=0-29%70` permits all 30 tasks to run simultaneously if resources allow; it does not mean 70 actual tasks.

The fixed DeepKoopNet configurations in the noise study are:

| System | Backbone | Koopman kind |
|---|---|---|
| `linear` | `informer` | `permode` |
| `pendulum` | `patchtst` | `permode` |
| `vdp` | `patchtst` | `permode` |
| `duffing` | `gatedssm` | `lowrank4` |
| `lorenz` | `informer` | `lowrank4` |

These settings were selected from a previous best-test-MSE table, as the supplied batch-script comments explicitly state. Therefore, this noise experiment is an **exploratory sensitivity analysis** rather than independently validated, test-agnostic architecture selection.

### Matching configuration considerations

The standalone main grid and unified comparison script are not identical out of the box. In particular, the main grid **explicitly** supplies a Koopman eigenvalue penalty (`--eig_weight 1e-5 --rho_target 0.8`), whereas the GRU and observation-noise scripts do not. Furthermore, the first DeepKoopNet grid does not explicitly provide `--obs_noise`/`--process_noise`, so it relies on the Python defaults (`0.05` and `0.001`). Report these distinctions when comparing checkpoints.

## SLURM experiments

The example commands below assume the three pasted scripts have been saved under the suggested filenames in [Repository layout](#repository-layout).

### GPU backbone × Koopman sweep

The supplied DeepKoopNet sweep requests an NVIDIA L40S GPU:

```bash
#SBATCH -p s.geany.gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=168:00:00
```

**Fix the array size first** as described above (`0-83%8` for the seven configured backbones), then submit:

```bash
mkdir -p logs
sbatch slurm_deepkoopnet_grid.sh
```

To execute all five systems inside each array task, set:

```bash
SYSTEMS=(linear pendulum vdp duffing lorenz)
```

To restrict a run to Lorenz, use `SYSTEMS=(lorenz)` (as in the pasted script). The job output path has an additional run-name directory created automatically by the Python script.

### GPU GRU baseline

```bash
mkdir -p logs
sbatch slurm_gru_baseline.sh
```

Three GPU jobs are scheduled, one per seed. Each job trains the five systems sequentially.

### CPU noise-sensitivity study

```bash
mkdir -p logs
sbatch slurm_noise_sensitivity.sh
```

The third script requests the CPU partition `s.geany` and no GPU resource. It forces CPU execution inside Python. Choose an appropriate array concurrency limit for cluster policy and available capacity; for example, use `%8` instead of `%70` to limit concurrent tasks to eight.

### Job monitoring

```bash
squeue -u "$USER"
sacct -j <JOB_ID> --format=JobID,JobName,State,Elapsed,ExitCode
scancel <JOB_ID>
```

SLURM standard output and standard error are written into `logs/` with names derived from `%x`, `%A`, and `%a` (job name, array job ID, array task ID).

## Command-line arguments

The options below are implemented in the Python entry points. `--model_type` and `--gru_layers` are **unified-script only**.

| Option | Meaning | Python default |
|---|---|---|
| `--data` | Load `X`, `Y`, optional `U` from `.npz` | None |
| `--simulate` | Generate a named simulation instead of loading a file | Lorenz if neither `--data` nor `--simulate` is provided |
| `--save_data` | Save generated trajectories to `.npz` | None |
| `--save_dir` | Base output directory | `results_deepkoopnet` |
| `--seed` | NumPy/PyTorch seed | `7` |
| `--force_cpu` | Disable GPU execution in the model | Off |
| `--num_traj` | Number of simulated trajectories | `512` |
| `--traj_len` | Time steps per trajectory | `100` |
| `--dt` | Simulation/physical-model time step | `0.02` |
| `--obs_noise` | Observation-noise scale | `0.05` |
| `--process_noise` | Process-noise scale | `0.001` |
| `--physical_model` | `auto`, `identity`, `linear`, `pendulum`, `vdp`, `lorenz`, `duffing` | `auto` |
| `--model_type` | `deepkoopnet` or `gru` (**unified only**) | `deepkoopnet` |
| `--gru_layers` | Number of GRU layers (**unified only**) | `--num_layers` if omitted |
| `--backbone` | Single backbone | `gatedssm` |
| `--backbones` | Comma-separated backbones or `all` | None |
| `--koop_kind` | `scalar`, `permode`, `mlp`, `lowrank<N>` | `permode` |
| `--feature_window` | Rolling history window | `32` |
| `--patch_len` | Patch size for relevant backbones | `4` |
| `--d_model` | Latent/feature width (GRU hidden size in GRU mode) | `96` |
| `--num_heads` | Transformer attention heads | `4` |
| `--num_layers` | Backbone layers | `3` |
| `--dim_ff` | Transformer feed-forward width | `96` |
| `--no_residual_gain` | Disable additive nominal gain | Off |
| `--no_controls_in_features` | Exclude control from feature vector | Off |
| `--epochs` | Number of training epochs | `500` |
| `--batch_size` | DataLoader batch size | `32` |
| `--lr` | AdamW learning rate | `3e-4` |
| `--weight_decay` | AdamW weight decay | `1e-5` |
| `--train_frac` | Fraction of trajectories used for training | `0.8` |
| `--lyap_weight` | Weight of zero-valued one-shot Lyapunov term in supplied code | `0.1` |
| `--gain_weight` | Penalty on gain magnitudes | `0.0` |
| `--grad_clip` | Gradient-norm clipping threshold | `1.0` |
| `--print_every` | Evaluation/checkpoint interval in epochs | `10` |
| `--save_predictions` | Save compressed train/test predictions | Off |
| `--save_gains` | Also include gain tensors in saved prediction archives | Off |
| `--prediction_max_batches` | Maximum batches saved per split; `0` = all | `0` |
| `--use_minmax_scaling` | Scale each channel using training statistics | Off |
| `--rho_min` | Lower Koopman eigenvalue bound | `0.50` |
| `--rho_max` | Upper Koopman eigenvalue bound | `0.95` |
| `--eig_weight` | Koopman eigenvalue-target loss weight | `0.0` |
| `--rho_target` | Target modulus for eigenvalue penalty | `0.85` |

`--num_heads` must be compatible with `--d_model` for Transformer-based backbones; for instance, `d_model=8` and `num_heads=2` is valid.

## Output files and diagnostics

Each fit creates a run-specific subdirectory beneath `--save_dir`.

### Run names

The standalone script uses:

```text
<save_dir>/backbone_<backbone>_koop_<koop_kind>_seed_<seed>/
```

The unified script uses:

```text
<save_dir>/model_deepkoopnet_backbone_<backbone>_koop_<koop_kind>_seed_<seed>/
<save_dir>/model_gru_hidden_<hidden>_layers_<layers>_seed_<seed>/
```

For example, the GRU batch script passes `--save_dir results/deepkoopnet_gru_consistent/lorenz`, and the unified Python program appends `model_gru_hidden_8_layers_1_seed_12`.

### Main artifacts

| Filename | Description |
|---|---|
| `config.json` | Serialized CLI configuration |
| `best_deepkoopnet.pt` / `best_grukalmannet.pt` | Checkpoint with lowest **observed test MSE** across evaluation checkpoints |
| `last_deepkoopnet.pt` / `last_grukalmannet.pt` | Checkpoint from the final training epoch |
| `epoch_losses_and_spectral.csv` | Per-epoch loss and spectral diagnostics |
| `evaluation_log.csv` | Training/test MSE and MAE at evaluation intervals |
| `final_summary.json` | Final metrics, best MSE, dimensions, seed, and spectral summary |
| `final_summary.csv` | CSV-serialized summary (some nested values may appear as strings) |
| `minmax_scaler.npz` | Scaling parameters, when scaling is enabled |
| `train_predictions.npz` | Saved training predictions, observations, states, and innovations |
| `test_predictions.npz` | Corresponding saved test predictions |
| `train_error_by_time_state.csv` | Error summaries by time index and state component |
| `test_error_by_time_state.csv` | Corresponding test error summaries |

Saved prediction arrays have keys `X_true`, `Y_obs`, `X_pred`, `innovations`, and optionally `gains`. With `--prediction_max_batches 5`, only the first five batches **from each DataLoader iteration used when saving** are included. Because the training loader is shuffled, saved train predictions may correspond to a subset in shuffled order.

### Koopman spectral diagnostics

DeepKoopNet runs also save, for `best` and `final` prefixes:

```text
best_K_latent.npy
best_eigenvalues.npy
best_eigenvalues.csv
best_singular_values.npy
best_singular_values.csv
best_sigma_parameterization.npy
best_sigma_parameterization.csv
best_spectral_summary.csv
best_spectral_summary.json

final_K_latent.npy
final_eigenvalues.npy
final_eigenvalues.csv
final_singular_values.npy
final_singular_values.csv
final_sigma_parameterization.npy
final_sigma_parameterization.csv
final_spectral_summary.csv
final_spectral_summary.json
```

The diagnostics include the eigenvalue spectral radius, a spectral proxy, matrix Frobenius norm, operator 2-norm, and latent dimension. The GRU model has **no Koopman matrix**; GRU spectral diagnostics in the unified workflow are absent or represented by not-applicable values rather than physically interpretable Koopman spectra.

### Reading prediction files

```python
import numpy as np

p = np.load("results/path/to/run/test_predictions.npz")
print(p.files)

X_true = p["X_true"]
X_pred = p["X_pred"]
Y_obs = p["Y_obs"]
innovation = p["innovations"]

print("Test MSE on saved predictions:", np.mean((X_pred - X_true)**2))
```

The saved predictions can be in **normalized units** when `--use_minmax_scaling` was enabled. If reporting state errors in physical units, apply the inverse `X` scaling first.

## Reproducing and analyzing experiments

### Recommended run order

1. Verify environment imports, then run a small CPU smoke test.
2. Run one DeepKoopNet configuration with the desired physical system and noise settings.
3. Run a GRU-KalmanNet baseline on the same system, seed, observation/process noise, and data split using `deepkoopnet_gru_consistent.py`.
4. Run the backbone × Koopman × seed sweep after correcting the SLURM array bounds.
5. Run the fixed-architecture observation-noise study and report the results as exploratory sensitivity analysis.
6. Aggregate `final_summary.json` or `evaluation_log.csv` by `(system, seed, backbone, koop_kind, noise)`; report variability across the three seeds instead of inferring performance from a single run.

### Metric definitions

For true state array $X$ and estimate $\widehat X$, the code computes:

$$
 \mathrm{MSE}=\frac{1}{NTn_x}\sum_{i=1}^{N}\sum_{t=1}^{T}\sum_{j=1}^{n_x}
 (\widehat X_{itj}-X_{itj})^2,
$$

$$
 \mathrm{MAE}=\frac{1}{NTn_x}\sum_{i=1}^{N}\sum_{t=1}^{T}\sum_{j=1}^{n_x}
 |\widehat X_{itj}-X_{itj}|.
$$

The code additionally exports time-/state-resolved MSE, MAE, bias, and RMSE for the saved prediction subset. **The primary evaluation and checkpoint logs are MSE/MAE based, not a stand-alone forecasting-horizon benchmark.**

### Suggested reporting table

| System | Model | Backbone | Koopman kind | Noise | Seeds | Mean test MSE ± SD | Mean test MAE ± SD |
|---|---|---|---|---|---|---|---|
| Lorenz | DeepKoopNet | Informer | lowrank4 | 0.05 | 3 | *from results* | *from results* |
| Lorenz | GRU-KalmanNet | — | — | 0.05 | 3 | *from results* | *from results* |

For a scientifically clean comparison, fix the architecture-selection protocol **before** accessing final test performance. When comparing runs, indicate whether `final_test.mse`, the best recorded `test_mse`, or a separate validation-selected checkpoint is being reported; they are not necessarily equal.

## Important methodological notes

These are implementation-specific details that matter when interpreting and publishing results.

1. **Test-based checkpoint selection.** Both supplied training loops select `best_*.pt` using test-set MSE evaluated during training. Therefore, `best_mse` is **not** an unbiased final held-out performance estimate after model selection. Introduce a separate validation split for checkpoint/architecture selection and reserve the test set for a single final evaluation before making confirmatory claims.
2. **Known initial state at evaluation.** The training and evaluation loops invoke the model with `x0=X[:, 0, :]`, i.e., the **ground-truth initial state**. This setting is appropriate when initial states are assumed known, but the reported results should not be described as unknown-initial-state filtering. Evaluate estimated or observation-derived initial conditions separately if that deployment scenario matters.
3. **One-shot Koopman mapping.** The code applies the Koopman operator to the current backbone representation. There is no repeated Koopman recurrence in the forward filter; do not describe it as multi-step latent Koopman propagation.
4. **Lyapunov term disabled in practice.** Although `--lyap_weight` exists, the loss code explicitly constructs a zero Lyapunov term. A claim of active Lyapunov regularization would require a code change and supporting experiments.
5. **Cross-script comparability.** The standalone DeepKoopNet script and the unified comparison script have similar but not perfectly interchangeable result structures and experiment defaults. For head-to-head comparisons, prefer the shared unified entry point and retain its exact arguments.
6. **Exploratory architecture selection.** The noise-sensitivity script's per-system backbone/Koopman configurations were chosen from test MSE in prior experiments (per its own comments). This limits independent confirmatory interpretation.
7. **Very small trajectory sample.** The supplied SLURM jobs use 15 trajectories per system and an 80/20 split (12 train, 3 test trajectories). Repeated seeds help characterize variability but do not substitute for larger held-out datasets when broader statistical conclusions are desired.
8. **Scaling and evaluation units.** When enabled, per-channel scaling is fitted only on training trajectories, which reduces leakage. However, MSE/MAE saved during training are for the scaled states. Clearly state whether reported metrics are normalized or in physical units.
9. **System-dependent observation structure.** Linear and Lorenz have higher-dimensional observations; the pendulum, Van der Pol, and Duffing examples observe only one component. Absolute MSE values across different systems or normalizations are not automatically comparable.
10. **Integrator, model mismatch, and `dt`.** The supplied scripts use `dt=0.02` for every system. Any changes to integration method, time step, noise injection, or physical-model approximation produce a new experimental protocol and should be reported.
11. **Numerical and hardware reproducibility.** Seeding NumPy and PyTorch does not guarantee bitwise reproducibility across GPU kernels, CUDA versions, or hardware. Record software versions and, if necessary, enable deterministic operations while accepting possible performance trade-offs.
12. **SLURM grid mismatch.** The first posted SLURM script requests 96 jobs but supplies only 84 valid seven-backbone combinations. Fix to `0-83` or include the eighth `ssm` backbone explicitly, and record which configuration generated the published artifacts.
13. **Sequential systems per task.** Enabling five systems in one GPU array task can greatly increase wall-clock consumption. The configured 168-hour limit applies to the *entire task*, not independently to each system.
14. **Shared initial data and fair simulation.** In the noise sensitivity script, both models receive the same simulator seed and noise arguments and regenerate the corresponding trajectories. This makes model comparisons paired by simulation settings, although exact numerical reproducibility still depends on environment and implementation.

## Troubleshooting

### `SLURM_ARRAY_TASK_ID` causes an unbound variable or invalid seed

The main GPU script has a 96-index array but only `3 × 7 × 4 = 84` valid combinations. Correct `--array=0-83%8` or include `ssm` in the backbone array.

### Logs directory cannot be opened

Run `mkdir -p logs` **before** `sbatch`, since `#SBATCH -o` / `-e` are interpreted prior to execution of the shell script.

### CUDA device not available

Check `nvidia-smi`, `CUDA_VISIBLE_DEVICES`, the installed PyTorch build, and cluster module compatibility. For a diagnostic run use `--force_cpu`. The CPU-only observation-noise script intentionally empties `CUDA_VISIBLE_DEVICES`.

### CUDA out-of-memory / long runtime

Reduce `--batch_size`, `--traj_len`, `--feature_window`, `--d_model`, `--num_layers`, or the number of array jobs running simultaneously. Runtime depends strongly on the chosen backbone and the per-time-step filtering loop. `--prediction_max_batches` limits **saved predictions**, not training data.

### Nonfinite losses

Check whether simulation arrays contain `NaN`/`Inf` (the training code explicitly checks this), numerical stability of the physical model, the selected time step, normalization, and gradient clipping. Try a shorter trajectory, lower learning rate, or smaller `dt` after recording that the protocol changed.

### Results appear in an unexpected directory

The Python programs **append run-name folders** underneath `--save_dir`. Search for `final_summary.json` rather than expecting files directly in the base directory:

```bash
find results -name final_summary.json
```

### GRU rejects `--model_type` or `--gru_layers`

Use `deepkoopnet_gru_consistent.py`; the standalone DeepKoopNet program does not support these flags.

### Koopman diagnostics are missing for GRU

Expected: GRU has no learned Koopman operator. Compare GRU and DeepKoopNet on state errors, not on a purported GRU Koopman spectral radius.

## Citation and licensing

**Author:** Ali Forootani.

If this repository supports an article, use the article's confirmed bibliographic details and any repository DOI when available. No manuscript title, DOI, or BibTeX entry is fabricated here. A citation template to fill in after publication is:

```bibtex
@article{forootani_deepkoopnet,
  author  = {Forootani, Ali and others},
  title   = {<Official publication title>},
  journal = {<Journal or conference>},
  year    = {<Year>},
  doi     = {<DOI>}
}
```

**License:** No license file was supplied in the provided materials. Do not assume that the repository is MIT/Apache/GPL licensed unless a `LICENSE` file is added by the rights holder.

---

*Documentation is based on the supplied DeepKoopNet standalone implementation, shared DeepKoopNet/GRU implementation, and corresponding SLURM experiment scripts. Verify the exact script version, parameters, and output paths before using results in a manuscript.*
