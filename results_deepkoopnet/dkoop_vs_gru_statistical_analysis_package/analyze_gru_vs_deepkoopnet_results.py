#!/usr/bin/env python3
"""Statistical analysis for GRU-KalmanNet and optional DeepKoopNet comparison.

This script recursively discovers runs saved by ``deepkoopnet_gru_consistent.py``
and the earlier DeepKoopNet multi-dynamics script. It writes standalone GRU
statistics across seeds and, when a DeepKoopNet root is supplied, paired
GRU-vs-DeepKoopNet comparisons on matched ``(system, seed)`` blocks.

Typical usage
-------------
python analyze_gru_vs_deepkoopnet_results.py \
    --gru-root results/deepkoopnet_gru_consistent \
    --deepkoop-root results/deepkoopnet_ablation_sing_cont \
    --output results/deepkoopnet_gru_consistent/statistical_analysis

Required packages: numpy, pandas, scipy
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import integrate, stats


DEFAULT_SYSTEMS = ["duffing", "linear", "lorenz", "pendulum", "vdp"]
DEFAULT_SEEDS = [12, 122, 1254]
DEFAULT_BACKBONES = [
    "dlinear",
    "gatedssm",
    "patchtst",
    "autoformer",
    "informer",
    "itransformer",
    "timesnet",
]
DEFAULT_KOOP_KINDS = ["scalar", "permode", "mlp", "lowrank4"]

GRU_RUN_RE = re.compile(
    r"model_gru_hidden_(?P<hidden>\d+)_layers_(?P<layers>\d+)_seed_(?P<seed>-?\d+)$"
)
DEEPKOOP_RUN_RE = re.compile(
    r"(?:model_deepkoopnet_)?backbone_(?P<backbone>.+?)_koop_(?P<koop>.+?)_seed_(?P<seed>-?\d+)$"
)
DEEPKOOP_OUTER_RE = re.compile(
    r"seed(?P<seed>-?\d+)_(?P<backbone>.+?)_(?P<koop>scalar|permode|mlp|lowrank\d+)$"
)


@dataclass(frozen=True)
class RunIdentity:
    system: str
    seed: int
    model_type: str
    method: str
    method_label: str
    hidden_dim: Optional[int] = None
    gru_layers: Optional[int] = None
    backbone: str = ""
    koop_kind: str = ""

    @property
    def metadata(self) -> Dict[str, Any]:
        return {
            "system": self.system,
            "seed": self.seed,
            "model_type": self.model_type,
            "method": self.method,
            "method_label": self.method_label,
            "hidden_dim": self.hidden_dim,
            "gru_layers": self.gru_layers,
            "backbone": self.backbone,
            "koop_kind": self.koop_kind,
        }


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        value = json.load(f)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def safe_float(value: Any, default: float = np.nan) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def normalise_system(value: Any) -> str:
    key = str(value or "").strip().lower()
    aliases = {
        "vandepol": "vdp",
        "vanderpol": "vdp",
        "van_der_pol": "vdp",
        "van-de-pol": "vdp",
    }
    return aliases.get(key, key)


def write_csv(
    frame: pd.DataFrame,
    path: Path,
    *,
    float_format: Optional[str] = "%.12g",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format=float_format)


def t_interval(values: Sequence[float], confidence: float = 0.95) -> Tuple[float, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return np.nan, np.nan
    mean = float(np.mean(x))
    sem = float(stats.sem(x, ddof=1))
    critical = float(stats.t.ppf((1.0 + confidence) / 2.0, df=x.size - 1))
    half = critical * sem
    return mean - half, mean + half


def descriptive_stats(values: Sequence[float], confidence: float = 0.95) -> Dict[str, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "std": np.nan,
            "sem": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "median": np.nan,
            "q25": np.nan,
            "q75": np.nan,
            "iqr": np.nan,
            "min": np.nan,
            "max": np.nan,
            "cv_abs": np.nan,
        }
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1)) if n > 1 else np.nan
    sem = float(std / math.sqrt(n)) if n > 1 else np.nan
    low, high = t_interval(x, confidence)
    q25, median, q75 = [float(v) for v in np.quantile(x, [0.25, 0.50, 0.75])]
    cv_abs = std / abs(mean) if n > 1 and mean != 0 else np.nan
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "sem": sem,
        "ci95_low": low,
        "ci95_high": high,
        "median": median,
        "q25": q25,
        "q75": q75,
        "iqr": q75 - q25,
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "cv_abs": float(cv_abs),
    }


def flatten_group_statistics(
    frame: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str],
    confidence: float,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if frame.empty:
        return pd.DataFrame()
    for keys, group in frame.groupby(list(group_cols), dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        for metric in metric_cols:
            if metric not in group.columns:
                continue
            values = pd.to_numeric(group[metric], errors="coerce").to_numpy(dtype=float)
            rows.append({**base, "metric": metric, **descriptive_stats(values, confidence)})
    return pd.DataFrame(rows)


def wide_group_statistics(
    long_stats: pd.DataFrame,
    group_cols: Sequence[str],
    metrics: Sequence[str],
) -> pd.DataFrame:
    if long_stats.empty:
        return pd.DataFrame()
    stat_cols = [
        "n", "mean", "std", "sem", "ci95_low", "ci95_high", "median",
        "q25", "q75", "iqr", "min", "max", "cv_abs",
    ]
    result = long_stats[list(group_cols)].drop_duplicates().reset_index(drop=True)
    for metric in metrics:
        sub = long_stats[long_stats["metric"] == metric]
        if sub.empty:
            continue
        renamed = sub[list(group_cols) + stat_cols].rename(
            columns={col: f"{metric}_{col}" for col in stat_cols}
        )
        result = result.merge(renamed, on=list(group_cols), how="left")
    return result


def mean_std_string(mean: Any, std: Any) -> str:
    m = safe_float(mean)
    s = safe_float(std)
    if not np.isfinite(m):
        return ""
    if not np.isfinite(s):
        return f"{m:.6e}"
    return f"{m:.6e} ± {s:.2e}"


def discover_run_dirs(root: Path) -> List[Path]:
    candidates: set[Path] = set()
    for filename in (
        "final_summary.json",
        "config.json",
        "evaluation_log.csv",
        "epoch_losses_and_spectral.csv",
        "test_predictions.npz",
    ):
        for path in root.rglob(filename):
            candidates.add(path.parent.resolve())
    return sorted(candidates)


def infer_system(run_dir: Path, root: Path, config: Mapping[str, Any]) -> str:
    system = normalise_system(config.get("simulate", ""))
    if system:
        return system
    try:
        for part in run_dir.relative_to(root).parts:
            candidate = normalise_system(part)
            if candidate in DEFAULT_SYSTEMS:
                return candidate
    except ValueError:
        pass
    return ""


def infer_gru_identity(
    run_dir: Path,
    root: Path,
    config: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> Optional[RunIdentity]:
    match = GRU_RUN_RE.match(run_dir.name)
    model_type = str(summary.get("model_type") or config.get("model_type") or "").lower()
    if model_type and model_type != "gru" and match is None:
        return None

    hidden_raw: Any = summary.get("d_model", config.get("d_model", None))
    layers_raw: Any = config.get("gru_layers", None)
    if layers_raw is None:
        layers_raw = config.get("num_layers", None)
    seed_raw: Any = summary.get("seed", config.get("seed", None))
    if match:
        hidden_raw = hidden_raw if hidden_raw is not None else match.group("hidden")
        layers_raw = layers_raw if layers_raw is not None else match.group("layers")
        seed_raw = seed_raw if seed_raw is not None else match.group("seed")

    try:
        hidden = int(hidden_raw)
        layers = int(layers_raw)
        seed = int(seed_raw)
    except (TypeError, ValueError):
        return None

    system = infer_system(run_dir, root, config)
    if not system:
        return None
    method = f"gru_h{hidden}_l{layers}"
    return RunIdentity(
        system=system,
        seed=seed,
        model_type="gru",
        method=method,
        method_label=f"GRU-KalmanNet (h={hidden}, L={layers})",
        hidden_dim=hidden,
        gru_layers=layers,
    )


def infer_deepkoop_identity(
    run_dir: Path,
    root: Path,
    config: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> Optional[RunIdentity]:
    model_type = str(summary.get("model_type") or config.get("model_type") or "deepkoopnet").lower()
    if model_type not in {"", "deepkoopnet"}:
        return None
    backbone = str(summary.get("backbone") or config.get("backbone") or "").strip().lower()
    koop = str(summary.get("koop_kind") or config.get("koop_kind") or "").strip().lower()
    seed_raw: Any = summary.get("seed", config.get("seed", None))

    match = DEEPKOOP_RUN_RE.match(run_dir.name)
    if match:
        backbone = backbone or match.group("backbone").lower()
        koop = koop or match.group("koop").lower()
        seed_raw = seed_raw if seed_raw is not None else match.group("seed")

    if not (backbone and koop and seed_raw is not None):
        for parent in [run_dir, *run_dir.parents]:
            match = DEEPKOOP_OUTER_RE.match(parent.name)
            if match:
                backbone = backbone or match.group("backbone").lower()
                koop = koop or match.group("koop").lower()
                seed_raw = seed_raw if seed_raw is not None else match.group("seed")
                break

    try:
        seed = int(seed_raw)
    except (TypeError, ValueError):
        return None
    system = infer_system(run_dir, root, config)
    if not system or not backbone or not koop:
        return None
    method = f"{backbone}__{koop}"
    return RunIdentity(
        system=system,
        seed=seed,
        model_type="deepkoopnet",
        method=method,
        method_label=f"DeepKoopNet: {backbone}/{koop}",
        hidden_dim=int(config.get("d_model", summary.get("d_model", 0)) or 0),
        gru_layers=None,
        backbone=backbone,
        koop_kind=koop,
    )


def load_run_metrics(
    run_dir: Path,
    identity: RunIdentity,
    config: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> Dict[str, Any]:
    best_row = summary.get("best_row") if isinstance(summary.get("best_row"), Mapping) else {}
    final_train = summary.get("final_train") if isinstance(summary.get("final_train"), Mapping) else {}
    final_test = summary.get("final_test") if isinstance(summary.get("final_test"), Mapping) else {}
    final_spectral = summary.get("final_spectral") if isinstance(summary.get("final_spectral"), Mapping) else {}

    best_test_mse = safe_float(summary.get("best_mse", best_row.get("test_mse")))
    final_test_mse = safe_float(final_test.get("mse"))
    final_train_mse = safe_float(final_train.get("mse"))
    rho = safe_float(final_spectral.get("spectral_radius_eig", final_test.get("spectral_radius_eig")))
    spectral_applicable = identity.model_type == "deepkoopnet"

    row: Dict[str, Any] = {
        **identity.metadata,
        "run_dir": str(run_dir),
        "status": "complete" if np.isfinite(final_test_mse) else "incomplete",
        "best_epoch": safe_float(best_row.get("epoch")),
        "best_test_mse": best_test_mse,
        "best_test_mae": safe_float(best_row.get("test_mae")),
        "best_train_mse": safe_float(best_row.get("train_mse")),
        "best_train_mae": safe_float(best_row.get("train_mae")),
        "best_loss": safe_float(best_row.get("loss")),
        "best_state_loss": safe_float(best_row.get("state_loss")),
        "final_train_mse": final_train_mse,
        "final_train_mae": safe_float(final_train.get("mae")),
        "final_test_mse": final_test_mse,
        "final_test_mae": safe_float(final_test.get("mae")),
        "spectral_metrics_applicable": spectral_applicable,
        "final_spectral_radius_eig": rho if spectral_applicable else np.nan,
        "final_spectral_proxy": safe_float(final_spectral.get("spectral_proxy")) if spectral_applicable else np.nan,
        "final_operator_2norm": safe_float(final_spectral.get("operator_2norm")) if spectral_applicable else np.nan,
        "final_frobenius_norm": safe_float(final_spectral.get("frobenius_norm")) if spectral_applicable else np.nan,
        "latent_dim": safe_float(final_spectral.get("latent_dim")),
        "state_dim": safe_float(summary.get("state_dim")),
        "obs_dim": safe_float(summary.get("obs_dim")),
        "control_dim": safe_float(summary.get("control_dim")),
        "num_train": safe_float(summary.get("num_train")),
        "num_test": safe_float(summary.get("num_test")),
    }

    config_fields = [
        "num_traj", "traj_len", "dt", "obs_noise", "process_noise",
        "physical_model", "epochs", "batch_size", "lr", "weight_decay",
        "train_frac", "lyap_weight", "gain_weight", "grad_clip",
        "print_every", "use_minmax_scaling", "prediction_max_batches",
        "d_model", "num_layers", "gru_layers", "feature_window", "patch_len",
        "rho_min", "rho_max", "eig_weight", "rho_target",
    ]
    for field in config_fields:
        row[f"config_{field}"] = config.get(field, np.nan)

    row["generalization_gap_mse"] = final_test_mse - final_train_mse
    row["generalization_ratio_mse"] = (
        final_test_mse / final_train_mse
        if np.isfinite(final_test_mse) and np.isfinite(final_train_mse) and final_train_mse != 0
        else np.nan
    )
    row["final_vs_best_mse_increase"] = final_test_mse - best_test_mse
    row["final_vs_best_mse_ratio"] = (
        final_test_mse / best_test_mse
        if np.isfinite(final_test_mse) and np.isfinite(best_test_mse) and best_test_mse != 0
        else np.nan
    )
    row["schur_stable"] = (
        bool(np.isfinite(rho) and rho < 1.0) if spectral_applicable else np.nan
    )
    row["stability_margin"] = 1.0 - rho if spectral_applicable and np.isfinite(rho) else np.nan
    return row


def load_prediction_metrics(
    run_dir: Path,
    identity: RunIdentity,
    expected_num_test: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    path = run_dir / "test_predictions.npz"
    if not path.exists():
        return {}, [], [], []
    with np.load(path, allow_pickle=False) as data:
        if not {"X_true", "X_pred"}.issubset(data.files):
            warnings.warn(f"Malformed predictions file: {path}")
            return {}, [], [], []
        x_true = np.asarray(data["X_true"], dtype=np.float64)
        x_pred = np.asarray(data["X_pred"], dtype=np.float64)
        innovations = (
            np.asarray(data["innovations"], dtype=np.float64)
            if "innovations" in data.files else None
        )
    if x_true.shape != x_pred.shape or x_true.ndim != 3:
        warnings.warn(f"Unexpected prediction shapes in {path}: {x_true.shape}, {x_pred.shape}")
        return {}, [], [], []

    error = x_pred - x_true
    absolute = np.abs(error)
    squared = error ** 2
    n_traj, n_time, n_state = error.shape
    flat_true = x_true.reshape(-1)
    sst = float(np.sum((flat_true - np.mean(flat_true)) ** 2))
    sse = float(np.sum(error.reshape(-1) ** 2))
    base = identity.metadata

    run_metrics: Dict[str, Any] = {
        "prediction_num_trajectories": n_traj,
        "prediction_num_time_steps": n_time,
        "prediction_num_states": n_state,
        "prediction_coverage": n_traj / expected_num_test if expected_num_test > 0 else np.nan,
        "prediction_test_mse": float(np.mean(squared)),
        "prediction_test_rmse": float(np.sqrt(np.mean(squared))),
        "prediction_test_mae": float(np.mean(absolute)),
        "prediction_test_bias": float(np.mean(error)),
        "prediction_test_error_std": float(np.std(error, ddof=1)) if error.size > 1 else np.nan,
        "prediction_test_median_ae": float(np.median(absolute)),
        "prediction_test_q95_ae": float(np.quantile(absolute, 0.95)),
        "prediction_test_max_ae": float(np.max(absolute)),
        "prediction_test_r2": 1.0 - sse / sst if sst > 0 else np.nan,
    }

    trajectory_rows: List[Dict[str, Any]] = []
    for index in range(n_traj):
        e = error[index]
        ae = np.abs(e)
        truth = x_true[index].reshape(-1)
        sst_i = float(np.sum((truth - np.mean(truth)) ** 2))
        sse_i = float(np.sum(e.reshape(-1) ** 2))
        trajectory_rows.append({
            **base,
            "trajectory_index": index,
            "mse": float(np.mean(e ** 2)),
            "rmse": float(np.sqrt(np.mean(e ** 2))),
            "mae": float(np.mean(ae)),
            "bias": float(np.mean(e)),
            "median_ae": float(np.median(ae)),
            "q95_ae": float(np.quantile(ae, 0.95)),
            "max_ae": float(np.max(ae)),
            "r2": 1.0 - sse_i / sst_i if sst_i > 0 else np.nan,
        })

    state_rows: List[Dict[str, Any]] = []
    for state_index in range(n_state):
        e = error[:, :, state_index]
        ae = np.abs(e)
        truth = x_true[:, :, state_index].reshape(-1)
        sst_j = float(np.sum((truth - np.mean(truth)) ** 2))
        sse_j = float(np.sum(e.reshape(-1) ** 2))
        state_rows.append({
            **base,
            "state_index": state_index,
            "mse": float(np.mean(e ** 2)),
            "rmse": float(np.sqrt(np.mean(e ** 2))),
            "mae": float(np.mean(ae)),
            "bias": float(np.mean(e)),
            "median_ae": float(np.median(ae)),
            "q95_ae": float(np.quantile(ae, 0.95)),
            "max_ae": float(np.max(ae)),
            "r2": 1.0 - sse_j / sst_j if sst_j > 0 else np.nan,
        })

    innovation_rows: List[Dict[str, Any]] = []
    if innovations is not None and innovations.ndim == 3:
        for obs_index in range(innovations.shape[2]):
            inv = innovations[:, :, obs_index]
            innovation_rows.append({
                **base,
                "observation_index": obs_index,
                "innovation_mean": float(np.mean(inv)),
                "innovation_std": float(np.std(inv, ddof=1)) if inv.size > 1 else np.nan,
                "innovation_mae": float(np.mean(np.abs(inv))),
                "innovation_rmse": float(np.sqrt(np.mean(inv ** 2))),
                "innovation_q95_abs": float(np.quantile(np.abs(inv), 0.95)),
            })
        run_metrics.update({
            "innovation_mean": float(np.mean(innovations)),
            "innovation_std": float(np.std(innovations, ddof=1)) if innovations.size > 1 else np.nan,
            "innovation_mae": float(np.mean(np.abs(innovations))),
            "innovation_rmse": float(np.sqrt(np.mean(innovations ** 2))),
        })

    scaler_path = run_dir / "minmax_scaler.npz"
    if scaler_path.exists():
        try:
            with np.load(scaler_path, allow_pickle=False) as scaler:
                x_min = np.asarray(scaler["X_min"], dtype=np.float64)
                x_max = np.asarray(scaler["X_max"], dtype=np.float64)
            scale = np.maximum(x_max - x_min, 1e-12)
            true_phys = 0.5 * (x_true + 1.0) * scale + x_min
            pred_phys = 0.5 * (x_pred + 1.0) * scale + x_min
            physical_error = pred_phys - true_phys
            run_metrics.update({
                "physical_test_mse": float(np.mean(physical_error ** 2)),
                "physical_test_rmse": float(np.sqrt(np.mean(physical_error ** 2))),
                "physical_test_mae": float(np.mean(np.abs(physical_error))),
                "physical_test_bias": float(np.mean(physical_error)),
                "physical_test_q95_ae": float(np.quantile(np.abs(physical_error), 0.95)),
                "physical_test_max_ae": float(np.max(np.abs(physical_error))),
            })
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"Could not compute physical-scale metrics for {run_dir}: {exc}")

    return run_metrics, trajectory_rows, state_rows, innovation_rows


def convergence_metrics(
    run_dir: Path,
    identity: RunIdentity,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    metrics: Dict[str, Any] = {}
    eval_frame = pd.DataFrame()
    epoch_frame = pd.DataFrame()
    metadata = identity.metadata

    eval_path = run_dir / "evaluation_log.csv"
    if eval_path.exists():
        try:
            eval_frame = pd.read_csv(eval_path)
            for key, value in reversed(list(metadata.items())):
                eval_frame.insert(0, key, value)
            local = eval_frame.sort_values("epoch") if "epoch" in eval_frame else eval_frame
            if not local.empty and "test_mse" in local:
                y = pd.to_numeric(local["test_mse"], errors="coerce").to_numpy(dtype=float)
                epochs = pd.to_numeric(
                    local.get("epoch", pd.Series(np.arange(len(local)))), errors="coerce"
                ).to_numpy(dtype=float)
                finite = np.isfinite(y) & np.isfinite(epochs)
                y, epochs = y[finite], epochs[finite]
                if y.size:
                    best_idx = int(np.argmin(y))
                    first, best, final = float(y[0]), float(y[best_idx]), float(y[-1])
                    threshold = best + 0.05 * (first - best)
                    reached = np.where(y <= threshold)[0]
                    log_y = np.log10(np.maximum(y, np.finfo(float).tiny))
                    auc = (
                        float(integrate.trapezoid(log_y, epochs) / (epochs[-1] - epochs[0]))
                        if y.size > 1 and epochs[-1] > epochs[0] else np.nan
                    )
                    tail_n = min(5, y.size)
                    tail_slope = (
                        float(stats.linregress(epochs[-tail_n:], log_y[-tail_n:]).slope)
                        if tail_n >= 2 and np.ptp(epochs[-tail_n:]) > 0 else np.nan
                    )
                    metrics.update({
                        "logged_first_test_mse": first,
                        "logged_best_test_mse": best,
                        "logged_best_epoch": float(epochs[best_idx]),
                        "logged_final_test_mse": final,
                        "logged_relative_improvement": (first - best) / first if first != 0 else np.nan,
                        "logged_final_degradation_from_best": (final - best) / best if best != 0 else np.nan,
                        "epoch_to_within_5pct_of_best": float(epochs[reached[0]]) if reached.size else np.nan,
                        "log10_test_mse_auc": auc,
                        "last5_log10_test_mse_slope": tail_slope,
                    })
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"Could not parse {eval_path}: {exc}")
            eval_frame = pd.DataFrame()

    epoch_path = run_dir / "epoch_losses_and_spectral.csv"
    if epoch_path.exists():
        try:
            epoch_frame = pd.read_csv(epoch_path)
            for key, value in reversed(list(metadata.items())):
                epoch_frame.insert(0, key, value)
            local = epoch_frame.sort_values("epoch") if "epoch" in epoch_frame else epoch_frame
            if not local.empty:
                for col in ["loss", "state_loss"]:
                    if col not in local:
                        continue
                    values = pd.to_numeric(local[col], errors="coerce").to_numpy(dtype=float)
                    values = values[np.isfinite(values)]
                    if values.size:
                        metrics[f"initial_{col}"] = float(values[0])
                        metrics[f"final_{col}_history"] = float(values[-1])
                        metrics[f"change_{col}"] = float(values[-1] - values[0])
                if "loss" in local:
                    values = pd.to_numeric(local["loss"], errors="coerce").to_numpy(dtype=float)
                    values = values[np.isfinite(values)]
                    if values.size and values[0] != 0:
                        metrics["relative_training_loss_reduction"] = float(
                            (values[0] - values[-1]) / values[0]
                        )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"Could not parse {epoch_path}: {exc}")
            epoch_frame = pd.DataFrame()

    return metrics, eval_frame, epoch_frame


def load_results_root(
    root: Path,
    kind: str,
    systems: Sequence[str],
    seeds: Sequence[int],
    hidden_dim: int,
    gru_layers: int,
    backbones: Sequence[str],
    koop_kinds: Sequence[str],
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[pd.DataFrame], List[pd.DataFrame]]:
    rows: List[Dict[str, Any]] = []
    trajectory_rows: List[Dict[str, Any]] = []
    state_rows: List[Dict[str, Any]] = []
    innovation_rows: List[Dict[str, Any]] = []
    eval_frames: List[pd.DataFrame] = []
    epoch_frames: List[pd.DataFrame] = []

    for run_dir in discover_run_dirs(root):
        try:
            config = read_json(run_dir / "config.json") if (run_dir / "config.json").exists() else {}
            summary = read_json(run_dir / "final_summary.json") if (run_dir / "final_summary.json").exists() else {}
            identity = (
                infer_gru_identity(run_dir, root, config, summary)
                if kind == "gru" else infer_deepkoop_identity(run_dir, root, config, summary)
            )
            if identity is None:
                continue
            if identity.system not in systems or identity.seed not in seeds:
                continue
            if kind == "gru" and (identity.hidden_dim != hidden_dim or identity.gru_layers != gru_layers):
                continue
            if kind == "deepkoopnet" and (
                identity.backbone not in backbones or identity.koop_kind not in koop_kinds
            ):
                continue

            if summary:
                row = load_run_metrics(run_dir, identity, config, summary)
            else:
                row = {
                    **identity.metadata,
                    "run_dir": str(run_dir),
                    "status": "incomplete",
                }
                for field in [
                    "num_traj", "traj_len", "dt", "obs_noise", "process_noise",
                    "epochs", "batch_size", "lr", "weight_decay", "train_frac",
                    "use_minmax_scaling", "d_model", "num_layers", "gru_layers",
                ]:
                    row[f"config_{field}"] = config.get(field, np.nan)

            convergence, eval_frame, epoch_frame = convergence_metrics(run_dir, identity)
            row.update(convergence)
            if not eval_frame.empty:
                eval_frames.append(eval_frame)
            if not epoch_frame.empty:
                epoch_frames.append(epoch_frame)

            prediction, trajectory, state, innovation = load_prediction_metrics(
                run_dir, identity, safe_float(row.get("num_test"), 0.0)
            )
            row.update(prediction)
            rows.append(row)
            trajectory_rows.extend(trajectory)
            state_rows.extend(state)
            innovation_rows.extend(innovation)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"Could not load run {run_dir}: {exc}")

    return (
        pd.DataFrame(rows), trajectory_rows, state_rows, innovation_rows,
        eval_frames, epoch_frames,
    )


# ---------------------------------------------------------------------------
# Completeness and duplicate handling
# ---------------------------------------------------------------------------

def deduplicate_runs(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if frame.empty:
        return frame.copy(), pd.DataFrame()
    key_cols = ["system", "seed", "method"]
    counts = frame.groupby(key_cols, as_index=False).size().rename(columns={"size": "count"})
    duplicate_keys = counts[counts["count"] > 1]
    duplicates = frame.merge(duplicate_keys[key_cols], on=key_cols, how="inner")
    ranked = frame.copy()
    ranked["_complete_rank"] = (ranked["status"] == "complete").astype(int)
    ranked["_finite_rank"] = np.isfinite(pd.to_numeric(ranked.get("final_test_mse"), errors="coerce")).astype(int)
    ranked = ranked.sort_values(
        key_cols + ["_complete_rank", "_finite_rank", "run_dir"],
        ascending=[True, True, True, False, False, True],
        kind="stable",
    )
    unique = ranked.drop_duplicates(key_cols, keep="first").drop(
        columns=["_complete_rank", "_finite_rank"]
    )
    return unique.reset_index(drop=True), duplicates.reset_index(drop=True)


def build_completeness(
    frame: pd.DataFrame,
    expected_rows: List[Dict[str, Any]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    expected = pd.DataFrame(expected_rows)
    if frame.empty:
        expected["observed_count"] = 0
        expected["complete_count"] = 0
        expected["status"] = "missing"
        return expected, expected.copy()
    counts = frame.groupby(["system", "seed", "method"], as_index=False).agg(
        observed_count=("run_dir", "count"),
        complete_count=("status", lambda x: int(np.sum(np.asarray(x) == "complete"))),
        run_dirs=("run_dir", lambda x: " | ".join(map(str, x))),
    )
    result = expected.merge(counts, on=["system", "seed", "method"], how="left")
    result["observed_count"] = result["observed_count"].fillna(0).astype(int)
    result["complete_count"] = result["complete_count"].fillna(0).astype(int)
    result["status"] = np.select(
        [
            result["observed_count"] == 0,
            result["complete_count"] == 0,
            result["observed_count"] > 1,
        ],
        ["missing", "incomplete", "duplicate"],
        default="complete",
    )
    missing = result[result["status"].isin(["missing", "incomplete"])].copy()
    return result, missing


# ---------------------------------------------------------------------------
# Curves and statistical tests
# ---------------------------------------------------------------------------

def aggregate_curve(
    curve: pd.DataFrame,
    group_cols: Sequence[str],
    value_cols: Sequence[str],
    confidence: float,
) -> pd.DataFrame:
    if curve.empty:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    values = [col for col in value_cols if col in curve.columns]
    for keys, group in curve.groupby(list(group_cols), dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        for col in values:
            rows.append({
                **base,
                "metric": col,
                **descriptive_stats(pd.to_numeric(group[col], errors="coerce"), confidence),
            })
    return pd.DataFrame(rows)


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p, np.nan)
    finite_idx = np.where(np.isfinite(p))[0]
    if finite_idx.size == 0:
        return adjusted
    order = finite_idx[np.argsort(p[finite_idx])]
    m = len(order)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (m - rank) * p[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted


def wilcoxon_paired(x: np.ndarray, y: np.ndarray, tie_tol: float) -> Tuple[float, float]:
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    if diff.size < 2:
        return np.nan, np.nan
    if not np.any(np.abs(diff) > tie_tol):
        return 0.0, 1.0
    kwargs = dict(zero_method="wilcox", correction=False, alternative="two-sided")
    try:
        result = stats.wilcoxon(x, y, method="auto", **kwargs)
    except TypeError:
        result = stats.wilcoxon(x, y, mode="auto", **kwargs)
    except ValueError:
        return np.nan, np.nan
    return float(result.statistic), float(result.pvalue)


def rank_biserial_positive_diff_is_better(diff: np.ndarray, tie_tol: float) -> float:
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d) & (np.abs(d) > tie_tol)]
    if d.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d), method="average")
    positive = float(np.sum(ranks[d > 0]))
    negative = float(np.sum(ranks[d < 0]))
    denominator = positive + negative
    return (positive - negative) / denominator if denominator > 0 else 0.0


def rank_biserial_lower_a_is_better(diff_a_minus_b: np.ndarray, tie_tol: float) -> float:
    return rank_biserial_positive_diff_is_better(-np.asarray(diff_a_minus_b), tie_tol)


def friedman_result(pivot: pd.DataFrame, scope: str, alpha: float) -> Dict[str, Any]:
    complete = pivot.dropna(axis=0, how="any")
    n_blocks, n_methods = complete.shape
    row: Dict[str, Any] = {
        "scope": scope,
        "n_complete_blocks": n_blocks,
        "n_methods": n_methods,
        "friedman_chi2": np.nan,
        "friedman_df": n_methods - 1 if n_methods else np.nan,
        "friedman_p": np.nan,
        "kendall_w": np.nan,
        "iman_davenport_f": np.nan,
        "iman_davenport_df1": n_methods - 1 if n_methods else np.nan,
        "iman_davenport_df2": (n_methods - 1) * (n_blocks - 1) if n_methods and n_blocks else np.nan,
        "iman_davenport_p": np.nan,
        "reject_equal_performance": False,
    }
    if n_blocks < 2 or n_methods < 3:
        return row
    arrays = [complete[col].to_numpy(dtype=float) for col in complete.columns]
    try:
        chi2, p_value = stats.friedmanchisquare(*arrays)
    except ValueError:
        return row
    row["friedman_chi2"] = float(chi2)
    row["friedman_p"] = float(p_value)
    row["kendall_w"] = float(chi2 / (n_blocks * (n_methods - 1)))
    denominator = n_blocks * (n_methods - 1) - chi2
    if denominator > 0:
        f_stat = ((n_blocks - 1) * chi2) / denominator
        df1 = n_methods - 1
        df2 = (n_methods - 1) * (n_blocks - 1)
        row["iman_davenport_f"] = float(f_stat)
        row["iman_davenport_p"] = float(stats.f.sf(f_stat, df1, df2))
    row["reject_equal_performance"] = bool(p_value < alpha)
    return row


def generic_rank_tables(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    valid = frame[np.isfinite(pd.to_numeric(frame["final_test_mse"], errors="coerce"))].copy()
    if valid.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    per_system = valid.groupby(
        ["system", "model_type", "method", "method_label"], as_index=False
    )["final_test_mse"].agg(mean_test_mse="mean", std_test_mse="std", n_seeds="count")
    per_system["rank_within_system"] = per_system.groupby("system")["mean_test_mse"].rank(
        method="average", ascending=True
    )
    per_system["best_mean_in_system"] = per_system.groupby("system")["mean_test_mse"].transform("min")
    per_system["ratio_to_system_best"] = per_system["mean_test_mse"] / per_system["best_mean_in_system"]
    per_system = per_system.sort_values(["system", "rank_within_system", "method"])

    pivot = valid.pivot_table(
        index=["system", "seed"], columns="method", values="final_test_mse", aggfunc="mean"
    )
    ranks = pivot.rank(axis=1, method="average", ascending=True)
    ranks_long = ranks.rename_axis(columns="method").reset_index().melt(
        id_vars=["system", "seed"], var_name="method", value_name="rank"
    )
    values_long = pivot.rename_axis(columns="method").reset_index().melt(
        id_vars=["system", "seed"], var_name="method", value_name="final_test_mse"
    )
    block_ranks = ranks_long.merge(values_long, on=["system", "seed", "method"], how="left")
    labels = valid[["method", "method_label", "model_type"]].drop_duplicates("method")
    block_ranks = block_ranks.merge(labels, on="method", how="left")
    overall = block_ranks.groupby(
        ["model_type", "method", "method_label"], as_index=False
    ).agg(
        average_rank=("rank", "mean"),
        rank_std=("rank", "std"),
        median_rank=("rank", "median"),
        n_blocks=("rank", "count"),
        mean_test_mse=("final_test_mse", "mean"),
    )
    ratio_summary = per_system.groupby(
        ["model_type", "method", "method_label"], as_index=False
    ).agg(
        geometric_mean_ratio_to_best=(
            "ratio_to_system_best",
            lambda x: float(stats.gmean(np.asarray(x, dtype=float))),
        ),
        mean_rank_across_system_means=("rank_within_system", "mean"),
        system_wins=("rank_within_system", lambda x: int(np.sum(np.isclose(x, 1.0)))),
        systems_top3=("rank_within_system", lambda x: int(np.sum(np.asarray(x) <= 3.0))),
        n_systems=("system", "nunique"),
    )
    overall = overall.merge(
        ratio_summary, on=["model_type", "method", "method_label"], how="left"
    ).sort_values(["average_rank", "geometric_mean_ratio_to_best", "method"])
    return per_system, block_ranks, overall, pivot


def pairwise_wilcoxon_all(pivot: pd.DataFrame, alpha: float, tie_tol: float) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    methods = list(pivot.columns)
    for index, method_a in enumerate(methods):
        for method_b in methods[index + 1:]:
            pair = pivot[[method_a, method_b]].dropna()
            x = pair[method_a].to_numpy(dtype=float)
            y = pair[method_b].to_numpy(dtype=float)
            diff = x - y
            statistic, p_value = wilcoxon_paired(x, y, tie_tol)
            rows.append({
                "method_a": method_a,
                "method_b": method_b,
                "n_blocks": int(diff.size),
                "wins_a": int(np.sum(diff < -tie_tol)),
                "ties": int(np.sum(np.abs(diff) <= tie_tol)),
                "wins_b": int(np.sum(diff > tie_tol)),
                "mean_difference_a_minus_b": float(np.mean(diff)) if diff.size else np.nan,
                "median_difference_a_minus_b": float(np.median(diff)) if diff.size else np.nan,
                "paired_rank_biserial_positive_means_a_better": (
                    rank_biserial_lower_a_is_better(diff, tie_tol) if diff.size else np.nan
                ),
                "wilcoxon_statistic": statistic,
                "p_raw": p_value,
            })
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["p_holm"] = holm_adjust(result["p_raw"])
    result["significant_holm"] = result["p_holm"] < alpha
    result["better_method"] = np.where(
        result["median_difference_a_minus_b"] < -tie_tol,
        result["method_a"],
        np.where(result["median_difference_a_minus_b"] > tie_tol, result["method_b"], "tie"),
    )
    return result.sort_values(["p_holm", "p_raw", "method_a", "method_b"], na_position="last")


def compare_gru_to_methods(
    combined: pd.DataFrame,
    gru_method: str,
    alpha: float,
    tie_tol: float,
    by_system: bool,
) -> pd.DataFrame:
    scopes: Iterable[Tuple[str, pd.DataFrame]]
    if by_system:
        scopes = ((system, group) for system, group in combined.groupby("system"))
    else:
        scopes = [("all_system_seed_blocks", combined)]

    rows: List[Dict[str, Any]] = []
    for scope, group in scopes:
        pivot = group.pivot_table(
            index=["system", "seed"] if not by_system else ["seed"],
            columns="method", values="final_test_mse", aggfunc="mean"
        )
        if gru_method not in pivot.columns:
            continue
        for method in pivot.columns:
            if method == gru_method:
                continue
            pair = pivot[[gru_method, method]].dropna()
            gru = pair[gru_method].to_numpy(dtype=float)
            candidate = pair[method].to_numpy(dtype=float)
            improvement = gru - candidate  # Positive means candidate DeepKoopNet is better.
            statistic, p_value = wilcoxon_paired(gru, candidate, tie_tol)
            low, high = t_interval(improvement, 0.95)
            relative = 100.0 * improvement / np.maximum(np.abs(gru), np.finfo(float).tiny)
            rows.append({
                "scope": scope,
                "gru_method": gru_method,
                "deepkoop_method": method,
                "n_pairs": int(improvement.size),
                "gru_mean_mse": float(np.mean(gru)) if gru.size else np.nan,
                "deepkoop_mean_mse": float(np.mean(candidate)) if candidate.size else np.nan,
                "mean_mse_improvement_gru_minus_deepkoop": float(np.mean(improvement)) if improvement.size else np.nan,
                "std_mse_improvement": float(np.std(improvement, ddof=1)) if improvement.size > 1 else np.nan,
                "ci95_improvement_low": low,
                "ci95_improvement_high": high,
                "median_mse_improvement_gru_minus_deepkoop": float(np.median(improvement)) if improvement.size else np.nan,
                "mean_relative_improvement_percent": float(np.mean(relative)) if relative.size else np.nan,
                "median_relative_improvement_percent": float(np.median(relative)) if relative.size else np.nan,
                "deepkoop_wins": int(np.sum(improvement > tie_tol)),
                "ties": int(np.sum(np.abs(improvement) <= tie_tol)),
                "gru_wins": int(np.sum(improvement < -tie_tol)),
                "paired_rank_biserial_positive_means_deepkoop_better": (
                    rank_biserial_positive_diff_is_better(improvement, tie_tol)
                    if improvement.size else np.nan
                ),
                "wilcoxon_statistic": statistic,
                "p_raw": p_value,
            })
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["p_holm_global"] = holm_adjust(result["p_raw"])
    if by_system:
        result["p_holm_within_system"] = np.nan
        for scope, indices in result.groupby("scope").groups.items():
            result.loc[indices, "p_holm_within_system"] = holm_adjust(
                result.loc[indices, "p_raw"].to_numpy(dtype=float)
            )
        result["significant_holm_within_system"] = result["p_holm_within_system"] < alpha
    result["significant_holm_global"] = result["p_holm_global"] < alpha
    result["winner_by_median"] = np.where(
        result["median_mse_improvement_gru_minus_deepkoop"] > tie_tol,
        "deepkoopnet",
        np.where(
            result["median_mse_improvement_gru_minus_deepkoop"] < -tie_tol,
            "gru",
            "tie",
        ),
    )
    return result.sort_values(
        ["scope", "p_holm_global", "mean_relative_improvement_percent"],
        ascending=[True, True, False], na_position="last"
    )


def protocol_audit(gru: pd.DataFrame, deepkoop: pd.DataFrame) -> pd.DataFrame:
    fields = [
        "config_num_traj", "config_traj_len", "config_dt", "config_obs_noise",
        "config_process_noise", "config_train_frac", "config_batch_size", "config_lr",
        "config_weight_decay", "config_use_minmax_scaling", "config_epochs",
        "config_gain_weight", "config_grad_clip", "config_d_model", "config_num_layers",
    ]
    rows: List[Dict[str, Any]] = []
    for field in fields:
        gru_values = sorted({str(v) for v in gru.get(field, pd.Series(dtype=object)).dropna().unique()})
        deep_values = sorted({str(v) for v in deepkoop.get(field, pd.Series(dtype=object)).dropna().unique()})
        rows.append({
            "field": field,
            "gru_unique_values": " | ".join(gru_values),
            "deepkoop_unique_values": " | ".join(deep_values),
            "values_match": gru_values == deep_values and bool(gru_values),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def analyse(args: argparse.Namespace) -> None:
    gru_root = Path(args.gru_root).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if not gru_root.exists():
        raise FileNotFoundError(f"GRU results root does not exist: {gru_root}")
    output.mkdir(parents=True, exist_ok=True)

    (
        gru_all, gru_trajectories, gru_states, gru_innovations,
        gru_eval_frames, gru_epoch_frames,
    ) = load_results_root(
        gru_root, "gru", args.systems, args.seeds, args.hidden_dim, args.gru_layers,
        args.backbones, args.koop_kinds,
    )
    gru_unique, gru_duplicates = deduplicate_runs(gru_all)
    gru_complete = gru_unique[
        (gru_unique.get("status") == "complete")
        & np.isfinite(pd.to_numeric(gru_unique.get("final_test_mse"), errors="coerce"))
    ].copy()

    gru_method = f"gru_h{args.hidden_dim}_l{args.gru_layers}"
    gru_expected = [
        {
            "system": system,
            "seed": seed,
            "method": gru_method,
            "model_type": "gru",
            "hidden_dim": args.hidden_dim,
            "gru_layers": args.gru_layers,
        }
        for system in args.systems for seed in args.seeds
    ]
    gru_completeness, gru_missing = build_completeness(gru_all, gru_expected)

    write_csv(gru_all, output / "gru_all_discovered_runs.csv")
    write_csv(gru_complete, output / "gru_run_level_metrics.csv")
    write_csv(gru_completeness, output / "gru_run_completeness.csv")
    write_csv(gru_missing, output / "gru_missing_or_incomplete_runs.csv")
    write_csv(gru_duplicates, output / "gru_duplicate_runs.csv")

    metric_cols = [
        "best_test_mse", "best_test_mae", "final_train_mse", "final_train_mae",
        "final_test_mse", "final_test_mae", "generalization_gap_mse",
        "generalization_ratio_mse", "final_vs_best_mse_increase",
        "final_vs_best_mse_ratio", "prediction_test_mse", "prediction_test_rmse",
        "prediction_test_mae", "prediction_test_bias", "prediction_test_error_std",
        "prediction_test_median_ae", "prediction_test_q95_ae", "prediction_test_max_ae",
        "prediction_test_r2", "physical_test_mse", "physical_test_rmse",
        "physical_test_mae", "physical_test_bias", "innovation_mean",
        "innovation_std", "innovation_mae", "innovation_rmse",
        "logged_first_test_mse", "logged_best_test_mse", "logged_final_test_mse",
        "logged_relative_improvement", "logged_final_degradation_from_best",
        "epoch_to_within_5pct_of_best", "log10_test_mse_auc",
        "last5_log10_test_mse_slope", "relative_training_loss_reduction",
    ]
    group_cols = [
        "system", "model_type", "method", "method_label", "hidden_dim", "gru_layers"
    ]
    gru_long = flatten_group_statistics(gru_complete, group_cols, metric_cols, args.confidence)
    gru_wide = wide_group_statistics(gru_long, group_cols, metric_cols)
    write_csv(gru_long, output / "gru_seed_aggregated_statistics_long.csv")
    write_csv(gru_wide, output / "gru_seed_aggregated_statistics_wide.csv")

    publication = gru_wide.copy()
    for metric in ["final_test_mse", "final_test_mae", "final_train_mse", "best_test_mse"]:
        mean_col, std_col = f"{metric}_mean", f"{metric}_std"
        if mean_col in publication:
            publication[f"{metric}_mean_pm_std"] = [
                mean_std_string(m, s) for m, s in zip(publication[mean_col], publication[std_col])
            ]
    publication_cols = [
        col for col in [
            "system", "method_label", "hidden_dim", "gru_layers",
            "final_test_mse_n", "final_test_mse_mean", "final_test_mse_std",
            "final_test_mse_sem", "final_test_mse_ci95_low", "final_test_mse_ci95_high",
            "final_test_mse_median", "final_test_mse_iqr", "final_test_mse_mean_pm_std",
            "final_test_mae_mean", "final_test_mae_std", "final_test_mae_mean_pm_std",
            "final_train_mse_mean", "final_train_mse_std", "final_train_mse_mean_pm_std",
            "best_test_mse_mean", "best_test_mse_std", "best_test_mse_mean_pm_std",
        ] if col in publication.columns
    ]
    write_csv(publication[publication_cols], output / "gru_publication_summary_mean_std.csv", float_format=None)

    pooled = flatten_group_statistics(
        gru_complete.assign(scope="all_system_seed_runs"),
        ["scope", "method", "method_label"], metric_cols, args.confidence,
    )
    write_csv(pooled, output / "gru_pooled_statistics_all_system_seed_runs.csv")

    trajectories = pd.DataFrame(gru_trajectories)
    states = pd.DataFrame(gru_states)
    innovations = pd.DataFrame(gru_innovations)
    if not trajectories.empty:
        write_csv(trajectories, output / "gru_test_trajectory_metrics.csv")
        write_csv(
            flatten_group_statistics(
                trajectories, group_cols,
                ["mse", "rmse", "mae", "bias", "median_ae", "q95_ae", "max_ae", "r2"],
                args.confidence,
            ),
            output / "gru_test_trajectory_statistics.csv",
        )
    if not states.empty:
        write_csv(states, output / "gru_test_state_metrics_by_run.csv")
        write_csv(
            flatten_group_statistics(
                states, group_cols + ["state_index"],
                ["mse", "rmse", "mae", "bias", "median_ae", "q95_ae", "max_ae", "r2"],
                args.confidence,
            ),
            output / "gru_test_state_statistics_across_seeds.csv",
        )
    if not innovations.empty:
        write_csv(innovations, output / "gru_innovation_metrics_by_run.csv")
        write_csv(
            flatten_group_statistics(
                innovations, group_cols + ["observation_index"],
                ["innovation_mean", "innovation_std", "innovation_mae", "innovation_rmse", "innovation_q95_abs"],
                args.confidence,
            ),
            output / "gru_innovation_statistics_across_seeds.csv",
        )

    gru_eval = pd.concat(gru_eval_frames, ignore_index=True) if gru_eval_frames else pd.DataFrame()
    gru_epoch = pd.concat(gru_epoch_frames, ignore_index=True) if gru_epoch_frames else pd.DataFrame()
    curve_groups = group_cols + ["epoch"]
    if not gru_eval.empty:
        write_csv(
            aggregate_curve(
                gru_eval, curve_groups,
                ["loss", "state_loss", "train_mse", "train_mae", "test_mse", "test_mae"],
                args.confidence,
            ),
            output / "gru_evaluation_curves_aggregated_across_seeds.csv",
        )
        if args.save_combined_curves:
            write_csv(gru_eval, output / "gru_evaluation_log_all_runs.csv")
    if not gru_epoch.empty:
        write_csv(
            aggregate_curve(
                gru_epoch, curve_groups, ["loss", "state_loss"], args.confidence
            ),
            output / "gru_epoch_curves_aggregated_across_seeds.csv",
        )
        if args.save_combined_curves:
            write_csv(gru_epoch, output / "gru_epoch_history_all_runs.csv")

    convergence_cols = [
        col for col in gru_complete.columns
        if col.startswith(("logged_", "epoch_to_", "log10_", "last5_", "initial_", "final_", "change_", "relative_training_"))
    ]
    convergence_keep = list(dict.fromkeys(group_cols + ["seed", "run_dir"] + convergence_cols))
    write_csv(gru_complete[convergence_keep], output / "gru_convergence_metrics_by_run.csv")

    deepkoop_root: Optional[Path] = None
    deep_all = pd.DataFrame()
    deep_complete = pd.DataFrame()
    comparison_done = False
    if args.deepkoop_root:
        candidate = Path(args.deepkoop_root).expanduser().resolve()
        if candidate.exists():
            deepkoop_root = candidate
            (
                deep_all, _, _, _, _, _,
            ) = load_results_root(
                candidate, "deepkoopnet", args.systems, args.seeds,
                args.hidden_dim, args.gru_layers, args.backbones, args.koop_kinds,
            )
            deep_unique, deep_duplicates = deduplicate_runs(deep_all)
            deep_complete = deep_unique[
                (deep_unique.get("status") == "complete")
                & np.isfinite(pd.to_numeric(deep_unique.get("final_test_mse"), errors="coerce"))
            ].copy()
            deep_expected = [
                {
                    "system": system,
                    "seed": seed,
                    "method": f"{backbone}__{koop}",
                    "model_type": "deepkoopnet",
                    "backbone": backbone,
                    "koop_kind": koop,
                }
                for system in args.systems for seed in args.seeds
                for backbone in args.backbones for koop in args.koop_kinds
            ]
            deep_completeness, deep_missing = build_completeness(deep_all, deep_expected)
            write_csv(deep_all, output / "comparison_deepkoopnet_all_discovered_runs.csv")
            write_csv(deep_complete, output / "comparison_deepkoopnet_run_level_metrics.csv")
            write_csv(deep_completeness, output / "comparison_deepkoopnet_completeness.csv")
            write_csv(deep_missing, output / "comparison_deepkoopnet_missing_or_incomplete_runs.csv")
            write_csv(deep_duplicates, output / "comparison_deepkoopnet_duplicate_runs.csv")

            combined = pd.concat([gru_complete, deep_complete], ignore_index=True, sort=False)
            write_csv(combined, output / "gru_vs_deepkoopnet_combined_run_level_metrics.csv")
            write_csv(protocol_audit(gru_complete, deep_complete), output / "gru_vs_deepkoopnet_protocol_audit.csv")

            comparison_group_cols = ["system", "model_type", "method", "method_label"]
            comparison_long = flatten_group_statistics(
                combined, comparison_group_cols,
                ["final_test_mse", "final_test_mae", "final_train_mse", "final_train_mae", "best_test_mse"],
                args.confidence,
            )
            comparison_wide = wide_group_statistics(
                comparison_long, comparison_group_cols,
                ["final_test_mse", "final_test_mae", "final_train_mse", "final_train_mae", "best_test_mse"],
            )
            for metric in ["final_test_mse", "final_test_mae"]:
                mean_col, std_col = f"{metric}_mean", f"{metric}_std"
                comparison_wide[f"{metric}_mean_pm_std"] = [
                    mean_std_string(m, s)
                    for m, s in zip(comparison_wide[mean_col], comparison_wide[std_col])
                ]
            comparison_wide = comparison_wide.sort_values(
                ["system", "final_test_mse_mean", "method"], kind="stable"
            )
            write_csv(
                comparison_wide,
                output / "gru_vs_deepkoopnet_publication_summary_mean_std.csv",
                float_format=None,
            )

            per_system_ranking, block_ranks, overall_ranks, pivot = generic_rank_tables(combined)
            write_csv(per_system_ranking, output / "gru_vs_deepkoopnet_rankings_by_system.csv")
            write_csv(block_ranks, output / "gru_vs_deepkoopnet_ranks_by_system_seed.csv")
            write_csv(overall_ranks, output / "gru_vs_deepkoopnet_overall_average_ranks.csv")

            omnibus_rows = [friedman_result(pivot, "all_system_seed_blocks", args.alpha)]
            for system in args.systems:
                system_pivot = combined[combined["system"] == system].pivot_table(
                    index="seed", columns="method", values="final_test_mse", aggfunc="mean"
                )
                omnibus_rows.append(friedman_result(system_pivot, system, args.alpha))
            write_csv(pd.DataFrame(omnibus_rows), output / "gru_vs_deepkoopnet_friedman_iman_davenport.csv")
            write_csv(
                pairwise_wilcoxon_all(pivot, args.alpha, args.tie_tol),
                output / "gru_vs_deepkoopnet_all_pairwise_wilcoxon_holm.csv",
            )
            write_csv(
                compare_gru_to_methods(combined, gru_method, args.alpha, args.tie_tol, False),
                output / "gru_vs_each_deepkoopnet_paired_tests_overall.csv",
            )
            write_csv(
                compare_gru_to_methods(combined, gru_method, args.alpha, args.tie_tol, True),
                output / "gru_vs_each_deepkoopnet_paired_tests_by_system.csv",
            )

            # Family-level descriptive/paired comparisons. Each family value is the
            # mean MSE over the other DeepKoopNet factor within the same block.
            family_frames: List[pd.DataFrame] = []
            for factor in ["backbone", "koop_kind"]:
                collapsed = deep_complete.groupby(
                    ["system", "seed", factor], as_index=False
                )["final_test_mse"].mean()
                collapsed["model_type"] = "deepkoopnet_family_mean"
                collapsed["method"] = factor + "_mean__" + collapsed[factor].astype(str)
                collapsed["method_label"] = factor + " family mean: " + collapsed[factor].astype(str)
                family_frames.append(collapsed[[
                    "system", "seed", "model_type", "method", "method_label", "final_test_mse"
                ]])
                family_combined = pd.concat([
                    gru_complete[["system", "seed", "model_type", "method", "method_label", "final_test_mse"]],
                    family_frames[-1],
                ], ignore_index=True)
                write_csv(
                    compare_gru_to_methods(
                        family_combined, gru_method, args.alpha, args.tie_tol, False
                    ),
                    output / f"gru_vs_{factor}_family_mean_paired_tests.csv",
                )

            best_deep_by_system = (
                deep_complete.groupby(
                    ["system", "method", "method_label"], as_index=False
                )["final_test_mse"].agg(mean_test_mse="mean", std_test_mse="std", n_seeds="count")
                .sort_values(["system", "mean_test_mse", "method"], kind="stable")
                .groupby("system", as_index=False).head(1)
            )
            write_csv(best_deep_by_system, output / "best_deepkoopnet_method_by_system_descriptive.csv")
            comparison_done = True
        else:
            warnings.warn(f"DeepKoopNet root does not exist; standalone GRU analysis only: {candidate}")

    manifest = pd.DataFrame([{
        "gru_results_root": str(gru_root),
        "deepkoop_results_root": str(deepkoop_root) if deepkoop_root else "",
        "output_directory": str(output),
        "expected_gru_runs": len(args.systems) * len(args.seeds),
        "discovered_gru_run_directories": len(gru_all),
        "complete_unique_gru_runs_used": len(gru_complete),
        "missing_or_incomplete_gru_runs": len(gru_missing),
        "duplicate_gru_run_rows": len(gru_duplicates),
        "comparison_completed": comparison_done,
        "expected_deepkoop_runs": (
            len(args.systems) * len(args.seeds) * len(args.backbones) * len(args.koop_kinds)
            if deepkoop_root else 0
        ),
        "complete_unique_deepkoop_runs_used": len(deep_complete),
        "systems": ",".join(args.systems),
        "seeds": ",".join(map(str, args.seeds)),
        "gru_hidden_dim": args.hidden_dim,
        "gru_layers": args.gru_layers,
        "backbones": ",".join(args.backbones),
        "koop_kinds": ",".join(args.koop_kinds),
        "confidence": args.confidence,
        "alpha": args.alpha,
        "primary_metric": "final_test_mse",
        "standard_deviation_definition": "sample SD (ddof=1) across seeds",
        "confidence_interval_definition": "two-sided Student-t CI across seeds",
        "paired_comparison_blocks": "matched (system, seed) pairs",
        "gru_spectral_analysis": "not applicable: GRU model has no Koopman operator",
    }])
    write_csv(manifest, output / "analysis_manifest.csv", float_format=None)

    print("\nGRU-KalmanNet statistical analysis complete")
    print(f"  GRU results root:          {gru_root}")
    print(f"  Output directory:          {output}")
    print(f"  Expected GRU runs:         {len(args.systems) * len(args.seeds)}")
    print(f"  Complete GRU runs used:    {len(gru_complete)}")
    print(f"  Missing/incomplete GRU:    {len(gru_missing)}")
    print(f"  Comparison completed:      {comparison_done}")
    if comparison_done:
        print(f"  DeepKoopNet runs used:     {len(deep_complete)}")
    print("  Main GRU table:            gru_publication_summary_mean_std.csv")
    if comparison_done:
        print("  Main comparison table:     gru_vs_deepkoopnet_publication_summary_mean_std.csv")
        print("  Paired tests:              gru_vs_each_deepkoopnet_paired_tests_overall.csv")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate GRU-KalmanNet experiments and optionally compare with DeepKoopNet."
    )
    parser.add_argument(
        "--gru-root", default="results/deepkoopnet_gru_consistent",
        help="Root containing system/model_gru_hidden_* run directories.",
    )
    parser.add_argument(
        "--deepkoop-root", default="results/deepkoopnet_ablation_sing_cont",
        help="Optional DeepKoopNet root. Pass an empty string to disable comparison.",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output directory. Default: <gru-root>/statistical_analysis",
    )
    parser.add_argument("--systems", nargs="+", default=DEFAULT_SYSTEMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--gru-layers", type=int, default=1)
    parser.add_argument("--backbones", nargs="+", default=DEFAULT_BACKBONES)
    parser.add_argument("--koop-kinds", nargs="+", default=DEFAULT_KOOP_KINDS)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--tie-tol", type=float, default=1e-12)
    parser.add_argument(
        "--save-combined-curves", action="store_true",
        help="Also save raw concatenated epoch/evaluation CSVs.",
    )
    args = parser.parse_args(argv)
    args.systems = [normalise_system(value) for value in args.systems]
    args.backbones = [str(value).lower() for value in args.backbones]
    args.koop_kinds = [str(value).lower() for value in args.koop_kinds]
    if args.deepkoop_root is not None and not str(args.deepkoop_root).strip():
        args.deepkoop_root = None
    if args.output is None:
        args.output = str(Path(args.gru_root) / "statistical_analysis")
    if not (0.0 < args.confidence < 1.0):
        parser.error("--confidence must be between 0 and 1")
    if not (0.0 < args.alpha < 1.0):
        parser.error("--alpha must be between 0 and 1")
    return args


if __name__ == "__main__":
    try:
        analyse(parse_args())
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
