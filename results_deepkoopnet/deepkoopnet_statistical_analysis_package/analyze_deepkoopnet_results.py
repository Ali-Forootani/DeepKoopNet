#!/usr/bin/env python3
"""Statistical analysis for DeepKoopNet multi-dynamical-system experiments.

The script recursively discovers DeepKoopNet run folders below a results root,
loads final_summary.json, evaluation_log.csv, epoch_losses_and_spectral.csv,
and test_predictions.npz, then writes CSV summaries suitable for tables and
statistical comparison.

Typical usage
-------------
python analyze_deepkoopnet_results.py \
    --root results/deepkoopnet_ablation_sing_cont \
    --output results/deepkoopnet_ablation_sing_cont/statistical_analysis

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

RUN_RE = re.compile(
    r"backbone_(?P<backbone>.+?)_koop_(?P<koop>.+?)_seed_(?P<seed>-?\d+)$"
)
OUTER_RE = re.compile(
    r"seed(?P<seed>-?\d+)_(?P<backbone>.+?)_(?P<koop>scalar|permode|mlp|lowrank\d+)$"
)


@dataclass(frozen=True)
class RunIdentity:
    system: str
    seed: int
    backbone: str
    koop_kind: str

    @property
    def method(self) -> str:
        return f"{self.backbone}__{self.koop_kind}"


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return obj


def safe_float(value: Any, default: float = np.nan) -> float:
    if value is None:
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else out


def nested_get(mapping: Mapping[str, Any], *keys: str, default: Any = np.nan) -> Any:
    cur: Any = mapping
    for key in keys:
        if not isinstance(cur, Mapping) or key not in cur:
            return default
        cur = cur[key]
    return cur


def normalise_system(name: Any) -> str:
    key = str(name or "").strip().lower()
    aliases = {
        "vandepol": "vdp",
        "vanderpol": "vdp",
        "van_der_pol": "vdp",
        "van-de-pol": "vdp",
    }
    return aliases.get(key, key)


def infer_identity(
    run_dir: Path,
    root: Path,
    config: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> Optional[RunIdentity]:
    system = normalise_system(config.get("simulate", ""))
    if not system:
        try:
            for part in run_dir.relative_to(root).parts:
                p = normalise_system(part)
                if p in DEFAULT_SYSTEMS:
                    system = p
                    break
        except ValueError:
            pass

    backbone = str(summary.get("backbone") or config.get("backbone") or "").strip().lower()
    koop_kind = str(summary.get("koop_kind") or config.get("koop_kind") or "").strip().lower()
    seed_raw = summary.get("seed", config.get("seed", None))

    match = RUN_RE.match(run_dir.name)
    if match:
        backbone = backbone or match.group("backbone").lower()
        koop_kind = koop_kind or match.group("koop").lower()
        seed_raw = seed_raw if seed_raw is not None else match.group("seed")

    if not (backbone and koop_kind and seed_raw is not None):
        for parent in [run_dir, *run_dir.parents]:
            match = OUTER_RE.match(parent.name)
            if match:
                backbone = backbone or match.group("backbone").lower()
                koop_kind = koop_kind or match.group("koop").lower()
                seed_raw = seed_raw if seed_raw is not None else match.group("seed")
                break

    try:
        seed = int(seed_raw)
    except (TypeError, ValueError):
        return None

    if not system or not backbone or not koop_kind:
        return None
    return RunIdentity(system, seed, backbone, koop_kind)


def method_sort_key(method: str, backbones: Sequence[str], koop_kinds: Sequence[str]) -> Tuple[int, int, str]:
    if "__" in method:
        backbone, koop = method.split("__", 1)
    else:
        backbone, koop = method, ""
    try:
        b_idx = list(backbones).index(backbone)
    except ValueError:
        b_idx = len(backbones)
    try:
        k_idx = list(koop_kinds).index(koop)
    except ValueError:
        k_idx = len(koop_kinds)
    return b_idx, k_idx, method


def write_csv(df: pd.DataFrame, path: Path, *, float_format: Optional[str] = "%.12g") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format=float_format)


def t_interval(values: Sequence[float], confidence: float = 0.95) -> Tuple[float, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n == 0:
        return np.nan, np.nan
    mean = float(np.mean(x))
    if n == 1:
        return np.nan, np.nan
    sem = float(stats.sem(x, ddof=1))
    critical = float(stats.t.ppf((1.0 + confidence) / 2.0, df=n - 1))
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
    q25, median, q75 = [float(v) for v in np.quantile(x, [0.25, 0.5, 0.75])]
    cv_abs = std / abs(mean) if n > 1 and abs(mean) > 0 else np.nan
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
    df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str],
    confidence: float,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if df.empty:
        return pd.DataFrame()
    for group_values, group in df.groupby(list(group_cols), dropna=False, sort=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        base = dict(zip(group_cols, group_values))
        for metric in metric_cols:
            if metric not in group.columns:
                continue
            values = pd.to_numeric(group[metric], errors="coerce").to_numpy(dtype=float)
            row = {**base, "metric": metric}
            row.update(descriptive_stats(values, confidence))
            rows.append(row)
    return pd.DataFrame(rows)


def wide_group_statistics(
    long_stats: pd.DataFrame,
    group_cols: Sequence[str],
    metrics: Sequence[str],
) -> pd.DataFrame:
    if long_stats.empty:
        return pd.DataFrame()
    stat_cols = [
        "n",
        "mean",
        "std",
        "sem",
        "ci95_low",
        "ci95_high",
        "median",
        "q25",
        "q75",
        "iqr",
        "min",
        "max",
        "cv_abs",
    ]
    base = long_stats[list(group_cols)].drop_duplicates().reset_index(drop=True)
    for metric in metrics:
        sub = long_stats[long_stats["metric"] == metric]
        if sub.empty:
            continue
        renamed = sub[list(group_cols) + stat_cols].rename(
            columns={c: f"{metric}_{c}" for c in stat_cols}
        )
        base = base.merge(renamed, on=list(group_cols), how="left")
    return base


def mean_std_string(mean: Any, std: Any, scientific: bool = True) -> str:
    m = safe_float(mean)
    s = safe_float(std)
    if not np.isfinite(m):
        return ""
    if not np.isfinite(s):
        return f"{m:.6e}" if scientific else f"{m:.6g}"
    return f"{m:.6e} ± {s:.2e}" if scientific else f"{m:.6g} ± {s:.3g}"


# ---------------------------------------------------------------------------
# Per-run loading
# ---------------------------------------------------------------------------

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


def load_final_metrics(run_dir: Path, identity: RunIdentity) -> Dict[str, Any]:
    summary_path = run_dir / "final_summary.json"
    summary = read_json(summary_path)
    best_row = summary.get("best_row") if isinstance(summary.get("best_row"), Mapping) else {}
    final_train = summary.get("final_train") if isinstance(summary.get("final_train"), Mapping) else {}
    final_test = summary.get("final_test") if isinstance(summary.get("final_test"), Mapping) else {}
    final_spectral = summary.get("final_spectral") if isinstance(summary.get("final_spectral"), Mapping) else {}

    best_test_mse = safe_float(summary.get("best_mse", best_row.get("test_mse")))
    final_test_mse = safe_float(final_test.get("mse"))
    final_train_mse = safe_float(final_train.get("mse"))
    rho = safe_float(
        final_spectral.get(
            "spectral_radius_eig",
            final_test.get("spectral_radius_eig", np.nan),
        )
    )
    spectral_proxy = safe_float(
        final_spectral.get("spectral_proxy", final_test.get("spectral_proxy", np.nan))
    )
    op_norm = safe_float(
        final_spectral.get("operator_2norm", final_test.get("operator_2norm", np.nan))
    )

    row: Dict[str, Any] = {
        "system": identity.system,
        "seed": identity.seed,
        "backbone": identity.backbone,
        "koop_kind": identity.koop_kind,
        "method": identity.method,
        "run_dir": str(run_dir),
        "status": "complete",
        "best_epoch": safe_float(best_row.get("epoch")),
        "best_test_mse": best_test_mse,
        "best_test_mae": safe_float(best_row.get("test_mae")),
        "best_train_mse": safe_float(best_row.get("train_mse")),
        "best_train_mae": safe_float(best_row.get("train_mae")),
        "best_loss": safe_float(best_row.get("loss")),
        "best_state_loss": safe_float(best_row.get("state_loss")),
        "best_spectral_radius_eig": safe_float(best_row.get("spectral_radius_eig")),
        "best_spectral_proxy": safe_float(best_row.get("spectral_proxy")),
        "final_train_mse": final_train_mse,
        "final_train_mae": safe_float(final_train.get("mae")),
        "final_test_mse": final_test_mse,
        "final_test_mae": safe_float(final_test.get("mae")),
        "final_spectral_radius_eig": rho,
        "final_spectral_proxy": spectral_proxy,
        "final_operator_2norm": op_norm,
        "final_frobenius_norm": safe_float(final_spectral.get("frobenius_norm")),
        "latent_dim": safe_float(final_spectral.get("latent_dim")),
        "state_dim": safe_float(summary.get("state_dim")),
        "obs_dim": safe_float(summary.get("obs_dim")),
        "control_dim": safe_float(summary.get("control_dim")),
        "num_train": safe_float(summary.get("num_train")),
        "num_test": safe_float(summary.get("num_test")),
    }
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
    row["schur_stable"] = bool(np.isfinite(rho) and rho < 1.0)
    row["stability_margin"] = 1.0 - rho if np.isfinite(rho) else np.nan
    row["spectral_proxy_gap"] = spectral_proxy - rho if np.isfinite(spectral_proxy) and np.isfinite(rho) else np.nan
    return row


def load_prediction_metrics(
    run_dir: Path,
    identity: RunIdentity,
    expected_num_test: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return run-level, trajectory, state, and innovation summaries."""
    path = run_dir / "test_predictions.npz"
    if not path.exists():
        return {}, [], [], []

    with np.load(path, allow_pickle=False) as data:
        required = {"X_true", "X_pred"}
        if not required.issubset(data.files):
            warnings.warn(f"Skipping malformed prediction file: {path}")
            return {}, [], [], []
        x_true = np.asarray(data["X_true"], dtype=np.float64)
        x_pred = np.asarray(data["X_pred"], dtype=np.float64)
        innovations = np.asarray(data["innovations"], dtype=np.float64) if "innovations" in data.files else None

    if x_true.shape != x_pred.shape or x_true.ndim != 3:
        warnings.warn(f"Unexpected prediction shapes in {path}: {x_true.shape} vs {x_pred.shape}")
        return {}, [], [], []

    error = x_pred - x_true
    abs_error = np.abs(error)
    sq_error = error ** 2
    n_traj, n_time, n_state = error.shape
    flat_true = x_true.reshape(-1)
    flat_error = error.reshape(-1)
    sst = float(np.sum((flat_true - np.mean(flat_true)) ** 2))
    sse = float(np.sum(flat_error ** 2))
    r2 = 1.0 - sse / sst if sst > 0 else np.nan

    run_metrics: Dict[str, Any] = {
        "prediction_num_trajectories": n_traj,
        "prediction_num_time_steps": n_time,
        "prediction_num_states": n_state,
        "prediction_coverage": (
            n_traj / expected_num_test
            if np.isfinite(expected_num_test) and expected_num_test > 0
            else np.nan
        ),
        "prediction_test_mse": float(np.mean(sq_error)),
        "prediction_test_rmse": float(np.sqrt(np.mean(sq_error))),
        "prediction_test_mae": float(np.mean(abs_error)),
        "prediction_test_bias": float(np.mean(error)),
        "prediction_test_error_std": float(np.std(error, ddof=1)) if error.size > 1 else np.nan,
        "prediction_test_median_ae": float(np.median(abs_error)),
        "prediction_test_q95_ae": float(np.quantile(abs_error, 0.95)),
        "prediction_test_max_ae": float(np.max(abs_error)),
        "prediction_test_r2": r2,
    }

    trajectory_rows: List[Dict[str, Any]] = []
    for idx in range(n_traj):
        e = error[idx]
        ae = abs_error[idx]
        se = sq_error[idx]
        truth = x_true[idx].reshape(-1)
        sst_i = float(np.sum((truth - np.mean(truth)) ** 2))
        sse_i = float(np.sum(e.reshape(-1) ** 2))
        trajectory_rows.append(
            {
                "system": identity.system,
                "seed": identity.seed,
                "backbone": identity.backbone,
                "koop_kind": identity.koop_kind,
                "method": identity.method,
                "trajectory_index": idx,
                "mse": float(np.mean(se)),
                "rmse": float(np.sqrt(np.mean(se))),
                "mae": float(np.mean(ae)),
                "bias": float(np.mean(e)),
                "median_ae": float(np.median(ae)),
                "q95_ae": float(np.quantile(ae, 0.95)),
                "max_ae": float(np.max(ae)),
                "r2": 1.0 - sse_i / sst_i if sst_i > 0 else np.nan,
            }
        )

    state_rows: List[Dict[str, Any]] = []
    for state_idx in range(n_state):
        e = error[:, :, state_idx]
        ae = np.abs(e)
        se = e ** 2
        truth = x_true[:, :, state_idx].reshape(-1)
        sst_j = float(np.sum((truth - np.mean(truth)) ** 2))
        sse_j = float(np.sum(e.reshape(-1) ** 2))
        state_rows.append(
            {
                "system": identity.system,
                "seed": identity.seed,
                "backbone": identity.backbone,
                "koop_kind": identity.koop_kind,
                "method": identity.method,
                "state_index": state_idx,
                "mse": float(np.mean(se)),
                "rmse": float(np.sqrt(np.mean(se))),
                "mae": float(np.mean(ae)),
                "bias": float(np.mean(e)),
                "median_ae": float(np.median(ae)),
                "q95_ae": float(np.quantile(ae, 0.95)),
                "max_ae": float(np.max(ae)),
                "r2": 1.0 - sse_j / sst_j if sst_j > 0 else np.nan,
            }
        )

    innovation_rows: List[Dict[str, Any]] = []
    if innovations is not None and innovations.ndim == 3:
        for obs_idx in range(innovations.shape[2]):
            inv = innovations[:, :, obs_idx]
            innovation_rows.append(
                {
                    "system": identity.system,
                    "seed": identity.seed,
                    "backbone": identity.backbone,
                    "koop_kind": identity.koop_kind,
                    "method": identity.method,
                    "observation_index": obs_idx,
                    "innovation_mean": float(np.mean(inv)),
                    "innovation_std": float(np.std(inv, ddof=1)) if inv.size > 1 else np.nan,
                    "innovation_mae": float(np.mean(np.abs(inv))),
                    "innovation_rmse": float(np.sqrt(np.mean(inv ** 2))),
                    "innovation_q95_abs": float(np.quantile(np.abs(inv), 0.95)),
                }
            )
        run_metrics.update(
            {
                "innovation_mean": float(np.mean(innovations)),
                "innovation_std": float(np.std(innovations, ddof=1)) if innovations.size > 1 else np.nan,
                "innovation_mae": float(np.mean(np.abs(innovations))),
                "innovation_rmse": float(np.sqrt(np.mean(innovations ** 2))),
            }
        )

    # Physical-scale errors, when MinMax scaler was saved.
    scaler_path = run_dir / "minmax_scaler.npz"
    if scaler_path.exists():
        try:
            with np.load(scaler_path, allow_pickle=False) as scaler:
                x_min = np.asarray(scaler["X_min"], dtype=np.float64)
                x_max = np.asarray(scaler["X_max"], dtype=np.float64)
            scale = np.maximum(x_max - x_min, 1e-12)
            x_true_phys = 0.5 * (x_true + 1.0) * scale + x_min
            x_pred_phys = 0.5 * (x_pred + 1.0) * scale + x_min
            e_phys = x_pred_phys - x_true_phys
            run_metrics.update(
                {
                    "physical_test_mse": float(np.mean(e_phys ** 2)),
                    "physical_test_rmse": float(np.sqrt(np.mean(e_phys ** 2))),
                    "physical_test_mae": float(np.mean(np.abs(e_phys))),
                    "physical_test_bias": float(np.mean(e_phys)),
                    "physical_test_q95_ae": float(np.quantile(np.abs(e_phys), 0.95)),
                    "physical_test_max_ae": float(np.max(np.abs(e_phys))),
                }
            )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"Could not compute physical-scale metrics for {run_dir}: {exc}")

    return run_metrics, trajectory_rows, state_rows, innovation_rows


def convergence_metrics(run_dir: Path, identity: RunIdentity) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    metrics: Dict[str, Any] = {}
    eval_path = run_dir / "evaluation_log.csv"
    epoch_path = run_dir / "epoch_losses_and_spectral.csv"
    eval_df = pd.DataFrame()
    epoch_df = pd.DataFrame()

    metadata = {
        "system": identity.system,
        "seed": identity.seed,
        "backbone": identity.backbone,
        "koop_kind": identity.koop_kind,
        "method": identity.method,
    }

    if eval_path.exists():
        try:
            eval_df = pd.read_csv(eval_path)
            for key, value in reversed(list(metadata.items())):
                eval_df.insert(0, key, value)
            local = eval_df.sort_values("epoch") if "epoch" in eval_df else eval_df
            if not local.empty and "test_mse" in local:
                y = pd.to_numeric(local["test_mse"], errors="coerce").to_numpy(dtype=float)
                epochs = pd.to_numeric(local.get("epoch", pd.Series(np.arange(len(local)))), errors="coerce").to_numpy(dtype=float)
                finite = np.isfinite(y) & np.isfinite(epochs)
                y, epochs = y[finite], epochs[finite]
                if y.size:
                    best_idx = int(np.argmin(y))
                    first, best, final = float(y[0]), float(y[best_idx]), float(y[-1])
                    threshold = best + 0.05 * (first - best)
                    reached = np.where(y <= threshold)[0]
                    log_y = np.log10(np.maximum(y, np.finfo(float).tiny))
                    auc = float(integrate.trapezoid(log_y, epochs) / (epochs[-1] - epochs[0])) if y.size > 1 and epochs[-1] > epochs[0] else np.nan
                    tail_n = min(5, y.size)
                    tail_slope = (
                        float(stats.linregress(epochs[-tail_n:], log_y[-tail_n:]).slope)
                        if tail_n >= 2 and np.ptp(epochs[-tail_n:]) > 0
                        else np.nan
                    )
                    metrics.update(
                        {
                            "logged_first_test_mse": first,
                            "logged_best_test_mse": best,
                            "logged_best_epoch": float(epochs[best_idx]),
                            "logged_final_test_mse": final,
                            "logged_relative_improvement": (first - best) / first if first != 0 else np.nan,
                            "logged_final_degradation_from_best": (final - best) / best if best != 0 else np.nan,
                            "epoch_to_within_5pct_of_best": float(epochs[reached[0]]) if reached.size else np.nan,
                            "log10_test_mse_auc": auc,
                            "last5_log10_test_mse_slope": tail_slope,
                        }
                    )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"Could not parse {eval_path}: {exc}")
            eval_df = pd.DataFrame()

    if epoch_path.exists():
        try:
            epoch_df = pd.read_csv(epoch_path)
            for key, value in reversed(list(metadata.items())):
                epoch_df.insert(0, key, value)
            local = epoch_df.sort_values("epoch") if "epoch" in epoch_df else epoch_df
            if not local.empty:
                for col in ["loss", "state_loss", "spectral_radius_eig", "spectral_proxy", "operator_2norm", "frobenius_norm"]:
                    if col not in local:
                        continue
                    arr = pd.to_numeric(local[col], errors="coerce").to_numpy(dtype=float)
                    arr = arr[np.isfinite(arr)]
                    if arr.size:
                        metrics[f"initial_{col}"] = float(arr[0])
                        metrics[f"final_{col}_history"] = float(arr[-1])
                        metrics[f"change_{col}"] = float(arr[-1] - arr[0])
                if "loss" in local:
                    arr = pd.to_numeric(local["loss"], errors="coerce").to_numpy(dtype=float)
                    arr = arr[np.isfinite(arr)]
                    if arr.size and arr[0] != 0:
                        metrics["relative_training_loss_reduction"] = float((arr[0] - arr[-1]) / arr[0])
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"Could not parse {epoch_path}: {exc}")
            epoch_df = pd.DataFrame()

    return metrics, eval_df, epoch_df


# ---------------------------------------------------------------------------
# Statistical comparisons
# ---------------------------------------------------------------------------

def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p, np.nan)
    finite_idx = np.where(np.isfinite(p))[0]
    if finite_idx.size == 0:
        return adjusted
    order = finite_idx[np.argsort(p[finite_idx])]
    m = len(order)
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = (m - rank) * p[idx]
        running = max(running, candidate)
        adjusted[idx] = min(1.0, running)
    return adjusted


def paired_rank_biserial(diff: np.ndarray, tol: float) -> float:
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d) & (np.abs(d) > tol)]
    if d.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d), method="average")
    # Positive value means method A (x) is better because x-y < 0.
    better = float(np.sum(ranks[d < 0]))
    worse = float(np.sum(ranks[d > 0]))
    denom = better + worse
    return (better - worse) / denom if denom > 0 else 0.0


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


def make_rank_tables(
    runs: pd.DataFrame,
    backbones: Sequence[str],
    koop_kinds: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    valid = runs[np.isfinite(pd.to_numeric(runs["final_test_mse"], errors="coerce"))].copy()
    if valid.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    per_config = (
        valid.groupby(["system", "backbone", "koop_kind", "method"], as_index=False)["final_test_mse"]
        .agg(mean_test_mse="mean", std_test_mse="std", n_seeds="count")
    )
    per_config["rank_within_system"] = per_config.groupby("system")["mean_test_mse"].rank(method="average", ascending=True)
    per_config["best_mean_in_system"] = per_config.groupby("system")["mean_test_mse"].transform("min")
    per_config["ratio_to_system_best"] = per_config["mean_test_mse"] / per_config["best_mean_in_system"]
    per_config = per_config.sort_values(["system", "rank_within_system", "method"])

    block = valid.pivot_table(index=["system", "seed"], columns="method", values="final_test_mse", aggfunc="mean")
    rank_block = block.rank(axis=1, method="average", ascending=True)
    rank_block_long = (
        rank_block.rename_axis(columns="method")
        .reset_index()
        .melt(id_vars=["system", "seed"], var_name="method", value_name="rank")
    )
    value_long = (
        block.rename_axis(columns="method")
        .reset_index()
        .melt(id_vars=["system", "seed"], var_name="method", value_name="final_test_mse")
    )
    block_ranks = rank_block_long.merge(value_long, on=["system", "seed", "method"], how="left")
    split = block_ranks["method"].str.split("__", n=1, expand=True)
    block_ranks["backbone"] = split[0]
    block_ranks["koop_kind"] = split[1]

    overall = (
        block_ranks.groupby(["backbone", "koop_kind", "method"], as_index=False)
        .agg(
            average_rank=("rank", "mean"),
            rank_std=("rank", "std"),
            median_rank=("rank", "median"),
            n_blocks=("rank", "count"),
            mean_test_mse=("final_test_mse", "mean"),
        )
    )
    ratio_summary = (
        per_config.groupby(["backbone", "koop_kind", "method"], as_index=False)
        .agg(
            geometric_mean_ratio_to_best=("ratio_to_system_best", lambda x: float(stats.gmean(np.asarray(x, dtype=float)))),
            mean_rank_across_system_means=("rank_within_system", "mean"),
            median_rank_across_system_means=("rank_within_system", "median"),
            system_wins=("rank_within_system", lambda x: int(np.sum(np.isclose(x, 1.0)))),
            systems_top3=("rank_within_system", lambda x: int(np.sum(np.asarray(x) <= 3.0))),
            n_systems=("system", "nunique"),
        )
    )
    overall = overall.merge(ratio_summary, on=["backbone", "koop_kind", "method"], how="left")
    overall = overall.sort_values(["average_rank", "geometric_mean_ratio_to_best", "method"])

    method_order = sorted(block.columns, key=lambda m: method_sort_key(m, backbones, koop_kinds))
    block = block.reindex(columns=method_order)
    return per_config, block_ranks, overall, block


def pairwise_wilcoxon(
    pivot: pd.DataFrame,
    alpha: float,
    tie_tol: float,
) -> pd.DataFrame:
    methods = list(pivot.columns)
    rows: List[Dict[str, Any]] = []
    if pivot.shape[0] < 2 or len(methods) < 2:
        return pd.DataFrame()

    for i, method_a in enumerate(methods):
        for method_b in methods[i + 1 :]:
            pair = pivot[[method_a, method_b]].dropna(axis=0, how="any")
            x = pair[method_a].to_numpy(dtype=float)
            y = pair[method_b].to_numpy(dtype=float)
            diff = x - y
            nonzero = np.abs(diff) > tie_tol
            try:
                if len(diff) < 2:
                    statistic, p_value = np.nan, np.nan
                elif not np.any(nonzero):
                    statistic, p_value = 0.0, 1.0
                else:
                    kwargs = dict(
                        zero_method="wilcox",
                        correction=False,
                        alternative="two-sided",
                    )
                    try:
                        result = stats.wilcoxon(x, y, method="auto", **kwargs)
                    except TypeError:  # Compatibility with older SciPy.
                        result = stats.wilcoxon(x, y, mode="auto", **kwargs)
                    statistic, p_value = float(result.statistic), float(result.pvalue)
            except ValueError:
                statistic, p_value = np.nan, np.nan

            wins_a = int(np.sum(diff < -tie_tol))
            ties = int(np.sum(np.abs(diff) <= tie_tol))
            wins_b = int(np.sum(diff > tie_tol))
            rows.append(
                {
                    "method_a": method_a,
                    "method_b": method_b,
                    "n_blocks": len(diff),
                    "wins_a": wins_a,
                    "ties": ties,
                    "wins_b": wins_b,
                    "mean_difference_a_minus_b": float(np.mean(diff)) if len(diff) else np.nan,
                    "median_difference_a_minus_b": float(np.median(diff)) if len(diff) else np.nan,
                    "mean_relative_difference": float(np.mean(diff / np.maximum(np.abs(y), np.finfo(float).tiny))) if len(diff) else np.nan,
                    "paired_rank_biserial_positive_means_a_better": paired_rank_biserial(diff, tie_tol) if len(diff) else np.nan,
                    "wilcoxon_statistic": statistic,
                    "p_raw": p_value,
                }
            )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_holm"] = holm_adjust(out["p_raw"].to_numpy(dtype=float))
    out["significant_holm"] = out["p_holm"] < alpha
    out["better_method"] = np.where(
        out["median_difference_a_minus_b"] < -tie_tol,
        out["method_a"],
        np.where(out["median_difference_a_minus_b"] > tie_tol, out["method_b"], "tie"),
    )
    return out.sort_values(["p_holm", "p_raw", "method_a", "method_b"], na_position="last")


def win_tie_loss_matrix(pivot: pd.DataFrame, tie_tol: float) -> pd.DataFrame:
    methods = list(pivot.columns)
    rows: List[Dict[str, Any]] = []
    for method_a in methods:
        for method_b in methods:
            if method_a == method_b:
                continue
            pair = pivot[[method_a, method_b]].dropna(axis=0, how="any")
            diff = pair[method_a].to_numpy(dtype=float) - pair[method_b].to_numpy(dtype=float)
            rows.append(
                {
                    "method_a": method_a,
                    "method_b": method_b,
                    "wins_a": int(np.sum(diff < -tie_tol)),
                    "ties": int(np.sum(np.abs(diff) <= tie_tol)),
                    "losses_a": int(np.sum(diff > tie_tol)),
                    "n_blocks": int(diff.size),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main analysis workflow
# ---------------------------------------------------------------------------

def aggregate_curve(
    curve: pd.DataFrame,
    group_cols: Sequence[str],
    value_cols: Sequence[str],
    confidence: float,
) -> pd.DataFrame:
    if curve.empty:
        return pd.DataFrame()
    use_values = [col for col in value_cols if col in curve.columns]
    rows: List[Dict[str, Any]] = []
    for keys, group in curve.groupby(list(group_cols), dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        for col in use_values:
            summary = descriptive_stats(pd.to_numeric(group[col], errors="coerce"), confidence)
            rows.append({**base, "metric": col, **summary})
    return pd.DataFrame(rows)


def build_completeness(
    run_df: pd.DataFrame,
    systems: Sequence[str],
    seeds: Sequence[int],
    backbones: Sequence[str],
    koop_kinds: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    expected_rows = [
        {
            "system": system,
            "seed": seed,
            "backbone": backbone,
            "koop_kind": koop,
            "method": f"{backbone}__{koop}",
        }
        for system in systems
        for seed in seeds
        for backbone in backbones
        for koop in koop_kinds
    ]
    expected = pd.DataFrame(expected_rows)
    if run_df.empty:
        expected["observed_count"] = 0
        expected["status"] = "missing"
        return expected, expected.copy(), pd.DataFrame()

    counts = (
        run_df.groupby(["system", "seed", "backbone", "koop_kind", "method"], as_index=False)
        .agg(
            observed_count=("run_dir", "count"),
            complete_count=("status", lambda x: int(np.sum(np.asarray(x) == "complete"))),
            run_dirs=("run_dir", lambda x: " | ".join(map(str, x))),
        )
    )
    completeness = expected.merge(
        counts,
        on=["system", "seed", "backbone", "koop_kind", "method"],
        how="left",
    )
    completeness["observed_count"] = completeness["observed_count"].fillna(0).astype(int)
    completeness["complete_count"] = completeness["complete_count"].fillna(0).astype(int)
    completeness["status"] = np.select(
        [
            completeness["observed_count"] == 0,
            completeness["complete_count"] == 0,
            completeness["observed_count"] > 1,
        ],
        ["missing", "incomplete", "duplicate"],
        default="complete",
    )
    missing = completeness[completeness["status"].isin(["missing", "incomplete"])].copy()
    duplicates = completeness[completeness["observed_count"] > 1].copy()
    return completeness, missing, duplicates


def analyse(args: argparse.Namespace) -> None:
    root = Path(args.root).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Results root does not exist: {root}")
    output.mkdir(parents=True, exist_ok=True)

    run_dirs = discover_run_dirs(root)
    if not run_dirs:
        raise RuntimeError(f"No DeepKoopNet result files found below {root}")

    run_rows: List[Dict[str, Any]] = []
    trajectory_rows: List[Dict[str, Any]] = []
    state_rows: List[Dict[str, Any]] = []
    innovation_rows: List[Dict[str, Any]] = []
    eval_frames: List[pd.DataFrame] = []
    epoch_frames: List[pd.DataFrame] = []
    discovery_errors: List[Dict[str, Any]] = []

    for run_dir in run_dirs:
        config: Dict[str, Any] = {}
        summary: Dict[str, Any] = {}
        try:
            if (run_dir / "config.json").exists():
                config = read_json(run_dir / "config.json")
            if (run_dir / "final_summary.json").exists():
                summary = read_json(run_dir / "final_summary.json")
            identity = infer_identity(run_dir, root, config, summary)
            if identity is None:
                discovery_errors.append({"run_dir": str(run_dir), "error": "Could not infer system/seed/backbone/koop_kind"})
                continue
            # Limit to the requested experiment grid, while still discovering nested paths.
            if identity.system not in args.systems:
                continue
            if identity.seed not in args.seeds:
                continue
            if identity.backbone not in args.backbones:
                continue
            if identity.koop_kind not in args.koop_kinds:
                continue

            if (run_dir / "final_summary.json").exists():
                row = load_final_metrics(run_dir, identity)
            else:
                row = {
                    "system": identity.system,
                    "seed": identity.seed,
                    "backbone": identity.backbone,
                    "koop_kind": identity.koop_kind,
                    "method": identity.method,
                    "run_dir": str(run_dir),
                    "status": "incomplete",
                }

            conv_metrics, eval_df, epoch_df = convergence_metrics(run_dir, identity)
            row.update(conv_metrics)
            if not eval_df.empty:
                eval_frames.append(eval_df)
            if not epoch_df.empty:
                epoch_frames.append(epoch_df)

            pred_metrics, traj, states, innovations = load_prediction_metrics(
                run_dir,
                identity,
                safe_float(row.get("num_test")),
            )
            row.update(pred_metrics)
            trajectory_rows.extend(traj)
            state_rows.extend(states)
            innovation_rows.extend(innovations)
            run_rows.append(row)
        except Exception as exc:  # noqa: BLE001
            discovery_errors.append({"run_dir": str(run_dir), "error": repr(exc)})

    runs_all = pd.DataFrame(run_rows)
    if runs_all.empty:
        raise RuntimeError("Run folders were found, but none matched the requested grid or could be parsed.")

    # Keep every discovered run in completeness reports, but choose one complete run per identity
    # for statistics. Prefer complete, then newest final_summary.json modification time.
    runs_all["final_summary_mtime"] = runs_all["run_dir"].map(
        lambda p: (Path(p) / "final_summary.json").stat().st_mtime if (Path(p) / "final_summary.json").exists() else -np.inf
    )
    sort_cols = ["system", "seed", "backbone", "koop_kind", "status", "final_summary_mtime"]
    runs_all = runs_all.sort_values(sort_cols, ascending=[True, True, True, True, True, False])
    complete = runs_all[runs_all["status"] == "complete"].copy()
    complete = complete.drop_duplicates(["system", "seed", "backbone", "koop_kind"], keep="first")
    complete = complete.sort_values(["system", "backbone", "koop_kind", "seed"])

    write_csv(runs_all, output / "all_discovered_runs.csv")
    write_csv(complete, output / "run_level_metrics.csv")
    if discovery_errors:
        write_csv(pd.DataFrame(discovery_errors), output / "parsing_warnings.csv", float_format=None)

    completeness, missing, duplicates = build_completeness(
        runs_all,
        args.systems,
        args.seeds,
        args.backbones,
        args.koop_kinds,
    )
    write_csv(completeness, output / "run_completeness.csv", float_format=None)
    write_csv(missing, output / "missing_or_incomplete_runs.csv", float_format=None)
    write_csv(duplicates, output / "duplicate_runs.csv", float_format=None)

    if complete.empty:
        raise RuntimeError("No completed runs with final_summary.json were found.")

    # Seed aggregation.
    primary_metrics = [
        "final_test_mse",
        "final_test_mae",
        "best_test_mse",
        "best_test_mae",
        "final_train_mse",
        "final_train_mae",
        "generalization_gap_mse",
        "generalization_ratio_mse",
        "final_vs_best_mse_increase",
        "final_vs_best_mse_ratio",
        "final_spectral_radius_eig",
        "final_spectral_proxy",
        "final_operator_2norm",
        "final_frobenius_norm",
        "stability_margin",
        "spectral_proxy_gap",
        "best_epoch",
        "logged_relative_improvement",
        "logged_final_degradation_from_best",
        "epoch_to_within_5pct_of_best",
        "log10_test_mse_auc",
        "last5_log10_test_mse_slope",
        "relative_training_loss_reduction",
        "prediction_test_mse",
        "prediction_test_rmse",
        "prediction_test_mae",
        "prediction_test_bias",
        "prediction_test_q95_ae",
        "prediction_test_max_ae",
        "prediction_test_r2",
        "innovation_rmse",
        "physical_test_mse",
        "physical_test_rmse",
        "physical_test_mae",
    ]
    primary_metrics = [m for m in primary_metrics if m in complete.columns]
    group_cols = ["system", "backbone", "koop_kind", "method"]
    long_stats = flatten_group_statistics(complete, group_cols, primary_metrics, args.confidence)
    wide_stats = wide_group_statistics(long_stats, group_cols, primary_metrics)

    stable_stats = (
        complete.groupby(group_cols, as_index=False)
        .agg(
            n_runs=("seed", "count"),
            n_stable=("schur_stable", lambda x: int(np.sum(pd.Series(x).fillna(False).astype(bool)))),
            stability_rate=("schur_stable", lambda x: float(np.mean(pd.Series(x).fillna(False).astype(bool)))),
            seeds_present=("seed", lambda x: ",".join(map(str, sorted(set(map(int, x))))))
        )
    )
    wide_stats = wide_stats.merge(stable_stats, on=group_cols, how="left")
    write_csv(long_stats, output / "seed_aggregated_statistics_long.csv")
    write_csv(wide_stats, output / "seed_aggregated_statistics_wide.csv")

    publication = wide_stats.copy()
    for metric in ["final_test_mse", "final_test_mae", "best_test_mse", "final_spectral_radius_eig", "stability_margin"]:
        mean_col, std_col = f"{metric}_mean", f"{metric}_std"
        if mean_col in publication and std_col in publication:
            publication[f"{metric}_mean_pm_std"] = [
                mean_std_string(m, s, scientific=True)
                for m, s in zip(publication[mean_col], publication[std_col])
            ]
    keep_cols = group_cols + [
        c for c in [
            "n_runs",
            "seeds_present",
            "final_test_mse_mean_pm_std",
            "final_test_mse_ci95_low",
            "final_test_mse_ci95_high",
            "final_test_mae_mean_pm_std",
            "best_test_mse_mean_pm_std",
            "final_spectral_radius_eig_mean_pm_std",
            "stability_margin_mean_pm_std",
            "stability_rate",
        ] if c in publication.columns
    ]
    sort_metric = publication.get("final_test_mse_mean", pd.Series(np.nan, index=publication.index))
    publication = publication.assign(_sort_final_test_mse=sort_metric)
    publication = publication.sort_values(["system", "_sort_final_test_mse", "method"], kind="stable")
    publication = publication[keep_cols]
    write_csv(publication, output / "publication_summary_mean_std.csv", float_format=None)

    # Prediction-level tables.
    trajectories = pd.DataFrame(trajectory_rows)
    states = pd.DataFrame(state_rows)
    innovations = pd.DataFrame(innovation_rows)
    if not trajectories.empty:
        write_csv(trajectories, output / "test_trajectory_metrics.csv")
        traj_stats = flatten_group_statistics(
            trajectories,
            group_cols,
            ["mse", "rmse", "mae", "bias", "median_ae", "q95_ae", "max_ae", "r2"],
            args.confidence,
        )
        write_csv(traj_stats, output / "test_trajectory_statistics_by_configuration.csv")
    if not states.empty:
        write_csv(states, output / "test_state_metrics_by_run.csv")
        state_stats = flatten_group_statistics(
            states,
            group_cols + ["state_index"],
            ["mse", "rmse", "mae", "bias", "median_ae", "q95_ae", "max_ae", "r2"],
            args.confidence,
        )
        write_csv(state_stats, output / "test_state_statistics_across_seeds.csv")
    if not innovations.empty:
        write_csv(innovations, output / "innovation_metrics_by_run.csv")
        innovation_stats = flatten_group_statistics(
            innovations,
            group_cols + ["observation_index"],
            ["innovation_mean", "innovation_std", "innovation_mae", "innovation_rmse", "innovation_q95_abs"],
            args.confidence,
        )
        write_csv(innovation_stats, output / "innovation_statistics_across_seeds.csv")

    # Curves and convergence.
    evaluation_all = pd.concat(eval_frames, ignore_index=True) if eval_frames else pd.DataFrame()
    epoch_all = pd.concat(epoch_frames, ignore_index=True) if epoch_frames else pd.DataFrame()
    if not evaluation_all.empty:
        eval_agg = aggregate_curve(
            evaluation_all,
            group_cols + ["epoch"],
            ["loss", "state_loss", "lyap_loss", "lyap_active", "train_mse", "train_mae", "test_mse", "test_mae", "spectral_radius_eig", "spectral_proxy", "operator_2norm", "frobenius_norm"],
            args.confidence,
        )
        write_csv(eval_agg, output / "evaluation_curves_aggregated_across_seeds.csv")
        if args.save_combined_curves:
            write_csv(evaluation_all, output / "evaluation_log_all_runs.csv")
    if not epoch_all.empty:
        epoch_agg = aggregate_curve(
            epoch_all,
            group_cols + ["epoch"],
            ["loss", "state_loss", "lyap_loss", "lyap_active", "spectral_radius_eig", "spectral_proxy", "operator_2norm", "frobenius_norm"],
            args.confidence,
        )
        write_csv(epoch_agg, output / "epoch_curves_aggregated_across_seeds.csv")
        if args.save_combined_curves:
            write_csv(epoch_all, output / "epoch_history_all_runs.csv")

    convergence_cols = [
        c for c in complete.columns
        if c.startswith(("logged_", "epoch_to_", "log10_", "last5_", "initial_", "final_", "change_", "relative_training_"))
    ]
    convergence_keep = list(dict.fromkeys(group_cols + ["seed", "run_dir"] + convergence_cols))
    write_csv(complete[convergence_keep], output / "convergence_metrics_by_run.csv")

    # Ranking and statistical tests.
    per_system_ranking, block_ranks, overall_ranking, pivot = make_rank_tables(
        complete,
        args.backbones,
        args.koop_kinds,
    )
    write_csv(per_system_ranking, output / "rankings_by_system.csv")
    write_csv(block_ranks, output / "ranks_by_system_seed.csv")
    write_csv(overall_ranking, output / "overall_average_ranks.csv")

    omnibus_rows: List[Dict[str, Any]] = []
    omnibus_rows.append(friedman_result(pivot, "all_system_seed_blocks", args.alpha))
    for system in args.systems:
        system_pivot = complete[complete["system"] == system].pivot_table(
            index="seed", columns="method", values="final_test_mse", aggfunc="mean"
        )
        omnibus_rows.append(friedman_result(system_pivot, system, args.alpha))
    omnibus = pd.DataFrame(omnibus_rows)
    write_csv(omnibus, output / "friedman_iman_davenport_tests.csv")

    pairwise = pairwise_wilcoxon(pivot, args.alpha, args.tie_tol)
    write_csv(pairwise, output / "pairwise_wilcoxon_holm.csv")
    wtl = win_tie_loss_matrix(pivot, args.tie_tol)
    write_csv(wtl, output / "pairwise_win_tie_loss.csv")

    # Backbones and Koopman families collapsed over the other factor.
    factor_rows: List[Dict[str, Any]] = []
    for factor, other in [("backbone", "koop_kind"), ("koop_kind", "backbone")]:
        collapsed = complete.groupby(["system", "seed", factor], as_index=False)["final_test_mse"].mean()
        factor_pivot = collapsed.pivot_table(index=["system", "seed"], columns=factor, values="final_test_mse", aggfunc="mean")
        factor_rows.append(friedman_result(factor_pivot, f"factor_{factor}", args.alpha))
        factor_ranks = factor_pivot.rank(axis=1, method="average", ascending=True)
        factor_summary = (
            factor_ranks.stack().rename("rank").reset_index()
            .groupby(factor, as_index=False)
            .agg(average_rank=("rank", "mean"), rank_std=("rank", "std"), n_blocks=("rank", "count"))
            .sort_values("average_rank")
        )
        write_csv(factor_summary, output / f"overall_{factor}_average_ranks.csv")
        factor_pairwise = pairwise_wilcoxon(factor_pivot, args.alpha, args.tie_tol)
        write_csv(factor_pairwise, output / f"pairwise_{factor}_wilcoxon_holm.csv")
    write_csv(pd.DataFrame(factor_rows), output / "factor_level_friedman_tests.csv")

    # Concise analysis manifest.
    expected_total = len(args.systems) * len(args.seeds) * len(args.backbones) * len(args.koop_kinds)
    manifest = pd.DataFrame(
        [
            {
                "results_root": str(root),
                "output_directory": str(output),
                "expected_runs": expected_total,
                "discovered_matching_run_directories": len(runs_all),
                "unique_complete_runs_used": len(complete),
                "missing_or_incomplete_runs": len(missing),
                "duplicate_grid_entries": len(duplicates),
                "systems": ",".join(args.systems),
                "seeds": ",".join(map(str, args.seeds)),
                "backbones": ",".join(args.backbones),
                "koop_kinds": ",".join(args.koop_kinds),
                "confidence": args.confidence,
                "alpha": args.alpha,
                "primary_metric": "final_test_mse",
                "standard_deviation_definition": "sample SD (ddof=1) across seeds",
                "confidence_interval_definition": "two-sided Student-t CI across seeds",
                "overall_test_blocks": "system-seed pairs with all methods present",
            }
        ]
    )
    write_csv(manifest, output / "analysis_manifest.csv", float_format=None)

    print("\nDeepKoopNet statistical analysis complete")
    print(f"  Results root:              {root}")
    print(f"  Output directory:          {output}")
    print(f"  Expected grid runs:        {expected_total}")
    print(f"  Complete unique runs used: {len(complete)}")
    print(f"  Missing/incomplete:        {len(missing)}")
    print(f"  Duplicate grid entries:    {len(duplicates)}")
    if not overall_ranking.empty:
        best = overall_ranking.iloc[0]
        print(f"  Best average rank:         {best['method']} ({best['average_rank']:.3f})")
    print("  Main table: publication_summary_mean_std.csv")
    print("  Statistical tests: friedman_iman_davenport_tests.csv, pairwise_wilcoxon_holm.csv")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate DeepKoopNet experiments across systems and random seeds."
    )
    parser.add_argument(
        "--root",
        default="results/deepkoopnet_ablation_sing_cont",
        help="Root containing system folders such as duffing, linear, lorenz, pendulum, and vdp.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output folder. Default: <root>/statistical_analysis",
    )
    parser.add_argument("--systems", nargs="+", default=DEFAULT_SYSTEMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--backbones", nargs="+", default=DEFAULT_BACKBONES)
    parser.add_argument("--koop-kinds", nargs="+", default=DEFAULT_KOOP_KINDS)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument(
        "--tie-tol",
        type=float,
        default=1e-12,
        help="Absolute tolerance used to call two MSE values tied in win/tie/loss counts.",
    )
    parser.add_argument(
        "--save-combined-curves",
        action="store_true",
        help="Also save very large CSVs containing every raw epoch/evaluation row from every run.",
    )
    args = parser.parse_args(argv)
    args.systems = [normalise_system(x) for x in args.systems]
    args.backbones = [str(x).lower() for x in args.backbones]
    args.koop_kinds = [str(x).lower() for x in args.koop_kinds]
    if args.output is None:
        args.output = str(Path(args.root) / "statistical_analysis")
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
