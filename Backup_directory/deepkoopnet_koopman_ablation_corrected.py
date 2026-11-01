#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jul 10 08:00:59 2026

@author: forootani
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  8 06:56:10 2026

@author: forootani
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  7 20:44:16 2026

@author: forootani
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepKoopNet / 
=============================================



Author: Ali Forootani / generated research helper
"""

import os
import json
import argparse
import copy
from pathlib import Path
from typing import Optional, Tuple, Dict, List

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


# --------------------------------------------------------------------------- #
# 0) Utilities
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(force_cpu: bool = False):
    if force_cpu:
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_tuple_int(s: str) -> Tuple[int, ...]:
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def available_backbones() -> List[str]:
    """Backbones supported by this script."""
    return [
        "dlinear",
        "ssm",
        "gatedssm",
        "patchtst",
        "autoformer",
        "informer",
        "itransformer",
        "timesnet",
    ]


def parse_backbone_list(backbones: str) -> List[str]:
    """Parse --backbones. Use 'all' for every supported backbone."""
    if backbones is None or str(backbones).strip() == "":
        return []
    key = str(backbones).strip().lower()
    if key == "all":
        return available_backbones()
    items = [b.strip().lower() for b in key.split(",") if b.strip()]
    valid = set(available_backbones())
    bad = [b for b in items if b not in valid]
    if bad:
        raise ValueError(f"Unknown backbone(s): {bad}. Valid choices: {sorted(valid)}")
    # Keep order while removing duplicates.
    out = []
    for b in items:
        if b not in out:
            out.append(b)
    return out


def json_safe(obj):
    """Convert common numpy/torch values into JSON-safe Python objects."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def save_json(path: Path, payload: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_safe(payload), f, indent=2, sort_keys=True)


def complex_array_to_dataframe(values: np.ndarray, name: str = "eigenvalue") -> pd.DataFrame:
    values = np.asarray(values).reshape(-1)
    return pd.DataFrame({
        "index": np.arange(values.size),
        f"{name}_real": values.real,
        f"{name}_imag": values.imag,
        f"{name}_abs": np.abs(values),
        f"{name}_angle": np.angle(values),
    })



def koopman_numpy_diagnostics(model: nn.Module) -> Dict[str, np.ndarray]:
    """Return spectral diagnostics; GRU has no Koopman operator."""
    model.eval()

    if not hasattr(model, "koop"):
        return {
            "K_latent": np.empty((0, 0), dtype=np.float32),
            "eigenvalues": np.array([], dtype=np.complex64),
            "eigenvalue_abs": np.array([], dtype=np.float32),
            "singular_values": np.array([], dtype=np.float32),
            "sigma_parameterization": np.array([], dtype=np.float32),
            "spectral_radius_eig": float("nan"),
            "spectral_proxy": float("nan"),
            "frobenius_norm": float("nan"),
            "operator_2norm": float("nan"),
        }

    with torch.no_grad():
        K = model.koop.matrix().detach().cpu().numpy()
        sigma = model.koop._sigma().detach().cpu().numpy()
        spectral_proxy = float(model.koop.spectral_value().detach().cpu().item())

    eigvals = np.linalg.eigvals(K)
    singular_values = np.linalg.svd(K, compute_uv=False)

    return {
        "K_latent": K,
        "eigenvalues": eigvals,
        "eigenvalue_abs": np.abs(eigvals),
        "singular_values": singular_values,
        "sigma_parameterization": sigma,
        "spectral_radius_eig": float(np.max(np.abs(eigvals))) if eigvals.size else float("nan"),
        "spectral_proxy": spectral_proxy,
        "frobenius_norm": float(np.linalg.norm(K, ord="fro")),
        "operator_2norm": float(singular_values[0]) if singular_values.size else float("nan"),
    }



def save_koopman_diagnostics(model: nn.Module, out_dir: Path, prefix: str):
    """Save Koopman matrix, eigenvalues, singular values, and spectral metrics."""
    diag = koopman_numpy_diagnostics(model)
    np.save(out_dir / f"{prefix}_K_latent.npy", diag["K_latent"])
    np.save(out_dir / f"{prefix}_eigenvalues.npy", diag["eigenvalues"])
    np.save(out_dir / f"{prefix}_singular_values.npy", diag["singular_values"])
    np.save(out_dir / f"{prefix}_sigma_parameterization.npy", diag["sigma_parameterization"])

    complex_array_to_dataframe(diag["eigenvalues"], "eig").to_csv(
        out_dir / f"{prefix}_eigenvalues.csv", index=False
    )
    pd.DataFrame({
        "index": np.arange(len(diag["singular_values"])),
        "singular_value": diag["singular_values"],
    }).to_csv(out_dir / f"{prefix}_singular_values.csv", index=False)
    pd.DataFrame({
        "index": np.arange(len(diag["sigma_parameterization"])),
        "sigma": diag["sigma_parameterization"],
    }).to_csv(out_dir / f"{prefix}_sigma_parameterization.csv", index=False)

    summary = {
        "spectral_radius_eig": diag["spectral_radius_eig"],
        "spectral_proxy": diag["spectral_proxy"],
        "frobenius_norm": diag["frobenius_norm"],
        "operator_2norm": diag["operator_2norm"],
        "latent_dim": int(diag["K_latent"].shape[0]),
    }
    pd.DataFrame([summary]).to_csv(out_dir / f"{prefix}_spectral_summary.csv", index=False)
    save_json(out_dir / f"{prefix}_spectral_summary.json", summary)
    return summary


@torch.no_grad()
def collect_predictions(model, loader, device, save_gains: bool = False, max_batches: int = 0):
    """Collect X, Y, Xhat, innovations, and optionally gains for a loader."""
    model.eval()
    X_all, Y_all, Xhat_all, innov_all, gains_all = [], [], [], [], []
    for batch_idx, batch in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        if len(batch) == 3:
            X, Y, U = batch
            U = U.to(device)
        else:
            X, Y = batch
            U = None
        X, Y = X.to(device), Y.to(device)
        Xhat, diag = model(Y, U, x0=X[:, 0, :], return_diagnostics=True)
        X_all.append(X.detach().cpu().numpy())
        Y_all.append(Y.detach().cpu().numpy())
        Xhat_all.append(Xhat.detach().cpu().numpy())
        innov_all.append(diag["innovations"].detach().cpu().numpy())
        if save_gains:
            gains_all.append(diag["gains"].detach().cpu().numpy())
    out = {
        "X_true": np.concatenate(X_all, axis=0),
        "Y_obs": np.concatenate(Y_all, axis=0),
        "X_pred": np.concatenate(Xhat_all, axis=0),
        "innovations": np.concatenate(innov_all, axis=0),
    }
    if save_gains and gains_all:
        out["gains"] = np.concatenate(gains_all, axis=0)
    return out


def save_prediction_artifacts(model, train_loader, test_loader, device, out_dir: Path, args):
    """Save compressed predictions and optional gain tensors."""
    if not args.save_predictions:
        return
    max_batches = int(args.prediction_max_batches)
    train_pred = collect_predictions(model, train_loader, device, args.save_gains, max_batches)
    test_pred = collect_predictions(model, test_loader, device, args.save_gains, max_batches)
    np.savez_compressed(out_dir / "train_predictions.npz", **train_pred)
    np.savez_compressed(out_dir / "test_predictions.npz", **test_pred)

    # Compact per-time/per-state error summaries in CSV.
    for split_name, payload in [("train", train_pred), ("test", test_pred)]:
        err = payload["X_pred"] - payload["X_true"]
        rows = []
        for t in range(err.shape[1]):
            for j in range(err.shape[2]):
                e = err[:, t, j]
                rows.append({
                    "split": split_name,
                    "time_index": t,
                    "state_index": j,
                    "mse": float(np.mean(e ** 2)),
                    "mae": float(np.mean(np.abs(e))),
                    "bias": float(np.mean(e)),
                    "rmse": float(np.sqrt(np.mean(e ** 2))),
                })
        pd.DataFrame(rows).to_csv(out_dir / f"{split_name}_error_by_time_state.csv", index=False)

# --------------------------------------------------------------------------- #
# 1) Eigenvalue-controlled learnable Koopman operators
# --------------------------------------------------------------------------- #

def _orth(w: torch.Tensor) -> torch.Tensor:
    q, _ = torch.linalg.qr(w)
    return q


def _interval_from_raw(raw: torch.Tensor, rho_min: float, rho_max: float) -> torch.Tensor:
    return rho_min + (rho_max - rho_min) * torch.sigmoid(raw)


class LearnableKoopmanBase(nn.Module):
    def eigvals_param(self) -> torch.Tensor:
        raise NotImplementedError

    def _sigma(self) -> torch.Tensor:
        # Keep old diagnostics compatible.
        return self.eigvals_param()

    def spectral_value(self) -> torch.Tensor:
        return self.eigvals_param().abs().max()

    def matrix(self) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, z):
        K = self.matrix()
        return z @ K.T, K, self.eigvals_param()


class EigenKoopmanScalar(LearnableKoopmanBase):
    """
    True scalar eigenvalue:
        K = lambda Q Q^T = lambda I approximately if Q is orthogonal.
    All eigenvalues are the same lambda in [rho_min, rho_max].
    """
    def __init__(self, latent_dim: int, rho_min: float = 0.50, rho_max: float = 0.95):
        super().__init__()
        self.latent_dim = latent_dim
        self.Q_raw = nn.Parameter(torch.randn(latent_dim, latent_dim) * 0.05)
        self.raw = nn.Parameter(torch.zeros(1))
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)

    def eigvals_param(self):
        lam = _interval_from_raw(self.raw, self.rho_min, self.rho_max)
        return lam.expand(self.latent_dim)

    def matrix(self):
        Q = _orth(self.Q_raw)
        lam = self.eigvals_param()
        return Q @ torch.diag(lam) @ Q.T


class EigenKoopmanPerMode(LearnableKoopmanBase):
    """
    One bounded real eigenvalue per latent mode.
    """
    def __init__(self, latent_dim: int, rho_min: float = 0.50, rho_max: float = 0.95):
        super().__init__()
        self.latent_dim = latent_dim
        self.Q_raw = nn.Parameter(torch.randn(latent_dim, latent_dim) * 0.05)
        self.raw = nn.Parameter(torch.zeros(latent_dim))
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)

    def eigvals_param(self):
        return _interval_from_raw(self.raw, self.rho_min, self.rho_max)

    def matrix(self):
        Q = _orth(self.Q_raw)
        lam = self.eigvals_param()
        return Q @ torch.diag(lam) @ Q.T


class EigenKoopmanMLP(LearnableKoopmanBase):
    """
    MLP-generated bounded eigenvalues.
    """
    def __init__(self, latent_dim: int, rho_min: float = 0.50, rho_max: float = 0.95, hidden_dim: int = 16):
        super().__init__()
        self.latent_dim = latent_dim
        self.Q_raw = nn.Parameter(torch.randn(latent_dim, latent_dim) * 0.05)
        self.S_raw = nn.Parameter(torch.randn(latent_dim) * 0.05)
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)

        self.mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def eigvals_param(self):
        raw = self.mlp(self.S_raw.view(-1, 1)).view(-1)
        return _interval_from_raw(raw, self.rho_min, self.rho_max)

    def matrix(self):
        Q = _orth(self.Q_raw)
        lam = self.eigvals_param()
        return Q @ torch.diag(lam) @ Q.T


class EigenKoopmanLowRankSpectrum(LearnableKoopmanBase):
    """
    Corrected low-rank version.

    Important:
    This is NOT a rank-deficient matrix.
    Instead, it uses a low-rank parameterization of the eigenvalue profile:

        raw_lambda = beta + B c

    so all latent directions still receive eigenvalues in [rho_min, rho_max].
    This avoids the nullspace collapse of your old low-rank K.
    """
    def __init__(self, latent_dim: int, rank: int = 16, rho_min: float = 0.50, rho_max: float = 0.95):
        super().__init__()
        self.latent_dim = latent_dim
        self.rank = max(1, min(rank, latent_dim))
        self.Q_raw = nn.Parameter(torch.randn(latent_dim, latent_dim) * 0.05)

        self.B_raw = nn.Parameter(torch.randn(latent_dim, self.rank) * 0.05)
        self.c_raw = nn.Parameter(torch.zeros(self.rank))
        self.beta = nn.Parameter(torch.zeros(1))

        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)

    def eigvals_param(self):
        B = self.B_raw
        c = self.c_raw
        raw = self.beta + B @ c
        return _interval_from_raw(raw, self.rho_min, self.rho_max)

    def matrix(self):
        Q = _orth(self.Q_raw)
        lam = self.eigvals_param()
        return Q @ torch.diag(lam) @ Q.T


def make_learnable_koopman(kind: str, latent_dim: int, rho_min: float = 0.50, rho_max: float = 0.95):
    key = kind.lower()

    if key == "scalar":
        return EigenKoopmanScalar(latent_dim, rho_min, rho_max)

    if key == "permode":
        return EigenKoopmanPerMode(latent_dim, rho_min, rho_max)

    if key == "mlp":
        return EigenKoopmanMLP(latent_dim, rho_min, rho_max)

    if key.startswith("lowrank"):
        suffix = key.replace("lowrank", "")
        rank = latent_dim // 2
        if suffix.strip():
            try:
                rank = int(suffix)
            except ValueError:
                rank = latent_dim // 2
        return EigenKoopmanLowRankSpectrum(latent_dim, rank, rho_min, rho_max)

    raise ValueError(f"Unknown koop_kind={kind}")


# --------------------------------------------------------------------------- #
# 2) Backbone modules from Learnable DeepKoopFormer family
# --------------------------------------------------------------------------- #
class SinCosPosEnc(nn.Module):
    def __init__(self, d_model: int, max_len: int = 10000):
        super().__init__()
        pos = torch.arange(max_len).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:x.size(1)]


class PatchEmbed1D(nn.Module):
    def __init__(self, in_ch: int, d_model: int, patch_len: int, stride: int):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, d_model, kernel_size=patch_len, stride=stride)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        return x.permute(0, 2, 1)


class PatchTST_Backbone(nn.Module):
    def __init__(self, input_dim, seq_len, patch_len, d_model=64, num_layers=1, num_heads=4, dim_ff=96):
        super().__init__()
        p = max(1, min(patch_len, seq_len))
        self.patch = PatchEmbed1D(input_dim, d_model, p, p)
        n_patches = max(1, int(np.floor((seq_len - p) / p) + 1))
        self.pos = SinCosPosEnc(d_model, n_patches + 2)
        layer = nn.TransformerEncoderLayer(d_model, num_heads, dim_ff, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(self, x):
        z = self.patch(x)
        cls = self.cls.expand(x.size(0), -1, -1)
        z = torch.cat([cls, z], dim=1)
        z = self.encoder(self.pos(z))
        return z[:, 0]


class SeriesDecomp(nn.Module):
    def __init__(self, k: int = 3):
        super().__init__()
        if k % 2 == 0:
            k += 1
        self.avg = nn.AvgPool1d(k, stride=1, padding=k // 2)

    def forward(self, x):
        trend = self.avg(x.transpose(1, 2)).transpose(1, 2)
        trend = trend[:, :x.size(1)]
        return trend, x - trend


class SimpleAutoformerBackbone(nn.Module):
    def __init__(self, input_dim, seq_len, patch_len, d_model=64, num_layers=1, num_heads=4, dim_ff=96):
        super().__init__()
        k = max(1, min(patch_len, seq_len))
        self.dec = SeriesDecomp(k)
        self.embed = nn.Linear(input_dim, d_model)
        self.pos = SinCosPosEnc(d_model, seq_len + 1)
        layer = nn.TransformerEncoderLayer(d_model, num_heads, dim_ff, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.trend_fc = nn.Linear(seq_len * input_dim, d_model)
        self.mix = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.LayerNorm(d_model))

    def forward(self, x):
        trend, seas = self.dec(x)
        seas_z = self.encoder(self.pos(self.embed(seas))).mean(1)
        trend_z = self.trend_fc(trend.reshape(trend.size(0), -1))
        return self.mix(torch.cat([seas_z, trend_z], dim=-1))


class InformerSparse_Backbone(nn.Module):
    def __init__(self, input_dim, seq_len, patch_len, d_model=64, num_layers=1, num_heads=4, dim_ff=96):
        super().__init__()
        self.use_patch = patch_len > 1
        if self.use_patch:
            p = max(1, min(patch_len, seq_len))
            self.patch = PatchEmbed1D(input_dim, d_model, p, p)
            n_tokens = max(1, int(np.floor((seq_len - p) / p) + 1))
        else:
            self.embed = nn.Linear(input_dim, d_model)
            n_tokens = seq_len
        self.pos = SinCosPosEnc(d_model, n_tokens + 2)
        layer = nn.TransformerEncoderLayer(d_model, num_heads, dim_ff, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)

    def forward(self, x):
        z = self.patch(x) if self.use_patch else self.embed(x)
        return self.encoder(self.pos(z)).mean(1)


class ITransformer_Backbone(nn.Module):
    def __init__(self, input_dim, seq_len, patch_len, d_model=64, num_layers=1, num_heads=4, dim_ff=96):
        super().__init__()
        self.value_proj = nn.Linear(input_dim, d_model)
        self.pos = SinCosPosEnc(d_model, seq_len + 1)
        layer = nn.TransformerEncoderLayer(d_model, num_heads, dim_ff, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        z = self.encoder(self.pos(self.value_proj(x)))
        return self.pool(z.transpose(1, 2)).squeeze(-1)


class TimesBlockSimple(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(d_model, d_model, 3, padding=1), nn.GELU(),
            nn.Conv1d(d_model, d_model, 5, padding=2), nn.GELU(),
            nn.Conv1d(d_model, d_model, 3, padding=1),
        )
        self.norm = nn.BatchNorm1d(d_model)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.norm(x + self.block(x)))


class TimesNet_Backbone(nn.Module):
    def __init__(self, input_dim, seq_len, patch_len, d_model=64, num_layers=1, num_heads=4, dim_ff=96):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList([TimesBlockSimple(d_model) for _ in range(num_layers)])
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        z = self.input_proj(x).transpose(1, 2)
        for blk in self.blocks:
            z = blk(z)
        return self.pool(z).squeeze(-1)



class DLinear_Backbone(nn.Module):
    def __init__(self, input_dim, seq_len, patch_len, d_model=64, num_layers=1, num_heads=4, dim_ff=96):
        super().__init__()
        self.seq_len = seq_len
        self.temporal = nn.Linear(seq_len, d_model)
        self.recent = nn.Linear(input_dim, d_model)
        self.feature_mixer = nn.Sequential(
            nn.Linear(input_dim * d_model + d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        

    def forward(self, x):
        B, T, F = x.shape
        if T != self.seq_len:
            raise ValueError(f"Expected seq_len={self.seq_len}, got {T}")
        z = self.temporal(x.permute(0, 2, 1)).reshape(B, -1)
        r = self.recent(x[:, -1, :])
        return self.feature_mixer(torch.cat([z, r], dim=-1))



class SSM_Backbone(nn.Module):
    def __init__(self, input_dim, seq_len, patch_len, d_model=64,
                 num_layers=1, num_heads=4, dim_ff=96):
        super().__init__()
        self.hidden_dim = d_model
        self.in_proj = nn.Linear(input_dim, d_model)
        self.A_raw = nn.Parameter(torch.randn(d_model, d_model) * 0.01)
        self.B = nn.Linear(d_model, d_model)
        self.gate = nn.Linear(2 * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        Bsz, T, _ = x.shape
        h = torch.zeros(Bsz, self.hidden_dim, device=x.device, dtype=x.dtype)

        #A = 0.95 * torch.tanh(self.A_raw)
        
        A = torch.tanh(self.A_raw)
        A = 0.95 * A / (torch.linalg.matrix_norm(A, ord=2) + 1e-6)

        for t in range(T):
            u = self.in_proj(x[:, t, :])
            proposal = torch.tanh(h @ A.T + self.B(u))
            g = torch.sigmoid(self.gate(torch.cat([u, h], dim=-1)))
            h = g * proposal + (1.0 - g) * h

        return self.norm(h)





class GatedSSM_Backbone(nn.Module):
    def __init__(self, input_dim, seq_len, patch_len, d_model=64, num_layers=1, num_heads=4, dim_ff=96):
        super().__init__()
        self.hidden_dim = d_model
        self.in_proj = nn.Linear(input_dim, d_model)
        self.A_raw = nn.Parameter(torch.randn(d_model, d_model) * 0.01)
        self.B = nn.Linear(d_model, d_model)
        self.gate = nn.Linear(2 * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        Bsz, T, _ = x.shape
        h = torch.zeros(Bsz, self.hidden_dim, device=x.device, dtype=x.dtype)

        A = torch.tanh(self.A_raw)
        A = 0.95 * A / (torch.linalg.matrix_norm(A, ord=2) + 1e-6)

        for t in range(T):
            u = self.in_proj(x[:, t, :])
            proposal = torch.tanh(h @ A.T + self.B(u))
            g = torch.sigmoid(self.gate(torch.cat([u, h], dim=-1)))
            h = g * proposal + (1.0 - g) * h

        return self.norm(h)





def make_backbone(backbone_type, input_dim, seq_len, patch_len, d_model, num_heads, num_layers, dim_ff):
    key = backbone_type.lower()
    table = {
        "patchtst": PatchTST_Backbone,
        "autoformer": SimpleAutoformerBackbone,
        "informer": InformerSparse_Backbone,
        "itransformer": ITransformer_Backbone,
        "timesnet": TimesNet_Backbone,
        "dlinear": DLinear_Backbone,
        "ssm": SSM_Backbone,
        "gatedssm": GatedSSM_Backbone,
    }
    if key not in table:
        raise ValueError(f"Unknown backbone={backbone_type}. Use {list(table.keys())}")
    return table[key](input_dim, seq_len, patch_len, d_model, num_layers, num_heads, dim_ff), d_model


# --------------------------------------------------------------------------- #
# 3) Physical models f and h
# --------------------------------------------------------------------------- #


class BasePhysicalModel(nn.Module):
    def __init__(self, state_dim, obs_dim, control_dim=0, dt=0.02, scalers=None):
        super().__init__()
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.control_dim = control_dim
        self.dt = dt
        self.scalers = scalers

        if scalers is not None:
            self.register_buffer("X_min", torch.tensor(scalers["X_min"].reshape(-1), dtype=torch.float32))
            self.register_buffer("X_max", torch.tensor(scalers["X_max"].reshape(-1), dtype=torch.float32))
            self.register_buffer("Y_min", torch.tensor(scalers["Y_min"].reshape(-1), dtype=torch.float32))
            self.register_buffer("Y_max", torch.tensor(scalers["Y_max"].reshape(-1), dtype=torch.float32))

            if "U_min" in scalers and "U_max" in scalers:
                self.register_buffer("U_min", torch.tensor(scalers["U_min"].reshape(-1), dtype=torch.float32))
                self.register_buffer("U_max", torch.tensor(scalers["U_max"].reshape(-1), dtype=torch.float32))
            else:
                self.U_min = None
                self.U_max = None
        else:
            self.X_min = None
            self.X_max = None
            self.Y_min = None
            self.Y_max = None
            self.U_min = None
            self.U_max = None

    def _torch_safe_range(self, xmin, xmax):
        eps = 1e-8
        return torch.clamp(xmax - xmin, min=eps)

    def x_to_phys(self, x):
        if self.scalers is None:
            return x
        denom = self._torch_safe_range(self.X_min, self.X_max)
        return 0.5 * (x + 1.0) * denom + self.X_min
    
    def x_to_scaled(self, x):
        if self.scalers is None:
            return x
        denom = self._torch_safe_range(self.X_min, self.X_max)
        return 2.0 * (x - self.X_min) / denom - 1.0
    
    def y_to_phys(self, y):
        if self.scalers is None:
            return y
        denom = self._torch_safe_range(self.Y_min, self.Y_max)
        return 0.5 * (y + 1.0) * denom + self.Y_min
    
    def y_to_scaled(self, y):
        if self.scalers is None:
            return y
        denom = self._torch_safe_range(self.Y_min, self.Y_max)
        return 2.0 * (y - self.Y_min) / denom - 1.0
    
    def u_to_phys(self, u):
        if self.scalers is None or u is None or self.U_min is None:
            return u
        denom = self._torch_safe_range(self.U_min, self.U_max)
        return 0.5 * (u + 1.0) * denom + self.U_min

    def f_phys(self, x, u=None):
        return x

    def h_phys(self, x):
        return x[..., :self.obs_dim]

    def f(self, x_scaled, u=None):
        x_phys = self.x_to_phys(x_scaled)
        u_phys = self.u_to_phys(u)
        x_next_phys = self.f_phys(x_phys, u_phys)
        return self.x_to_scaled(x_next_phys)

    def h(self, x_scaled):
        x_phys = self.x_to_phys(x_scaled)
        y_phys = self.h_phys(x_phys)
        return self.y_to_scaled(y_phys)
    



class IdentityPhysicalModel(BasePhysicalModel):
    """x^-_t = x_{t-1}; y^-_t = first obs_dim components."""
    pass




class LinearPhysicalModel(BasePhysicalModel):
    """
    Linear constant-velocity system used by simulate_system("linear").

    State:
        state[..., 0] = position 1
        state[..., 1] = position 2
        state[..., 2] = velocity 1
        state[..., 3] = velocity 2

    Dynamics:
        p1_next = p1 + dt * v1
        p2_next = p2 + dt * v2
        v1_next = velocity_decay * v1
        v2_next = velocity_decay * v2

    Observation:
        y = [p1, p2]
    """

    def __init__(
        self,
        obs_dim: int = 2,
        dt: float = 0.02,
        velocity_decay: float = 0.98,
        scalers=None,
    ):
        super().__init__(
            state_dim=4,
            obs_dim=obs_dim,
            control_dim=0,
            dt=dt,
            scalers=scalers,
        )
        self.velocity_decay = float(velocity_decay)

    def f_phys(self, state, u=None):
        p1 = state[..., 0]
        p2 = state[..., 1]
        v1 = state[..., 2]
        v2 = state[..., 3]

        p1_next = p1 + self.dt * v1
        p2_next = p2 + self.dt * v2
        v1_next = self.velocity_decay * v1
        v2_next = self.velocity_decay * v2

        return torch.stack(
            [p1_next, p2_next, v1_next, v2_next],
            dim=-1,
        )

    def h_phys(self, state):
        return state[..., :self.obs_dim]





class LorenzPhysicalModel(BasePhysicalModel):
    def __init__(self, obs_dim=3, dt=0.01, sigma=10.0, rho=28.0, beta=8.0 / 3.0, scalers=None):
        super().__init__(3, obs_dim, 0, dt, scalers=scalers)
        self.sigma = sigma
        self.rho = rho
        self.beta = beta

    def f_phys(self, x, u=None):
        x1, x2, x3 = x[..., 0], x[..., 1], x[..., 2]

        dx1 = self.sigma * (x2 - x1)
        dx2 = x1 * (self.rho - x3) - x2
        dx3 = x1 * x2 - self.beta * x3

        return torch.stack([
            x1 + self.dt * dx1,
            x2 + self.dt * dx2,
            x3 + self.dt * dx3,
        ], dim=-1)

    def h_phys(self, x):
        return x[..., :self.obs_dim]



class PendulumPhysicalModel(BasePhysicalModel):
    def __init__(
        self,
        obs_dim=1,
        dt=0.02,
        g_over_l=9.81,
        damping=0.05,
        scalers=None,
    ):
        super().__init__(2, obs_dim, 1, dt, scalers=scalers)
        self.g_over_l = float(g_over_l)
        self.damping = float(damping)

    def f_phys(self, state, u=None):
        theta = state[..., 0]
        omega = state[..., 1]

        if u is None or u.numel() == 0:
            torque = torch.zeros_like(theta)
        else:
            torque = u[..., 0]

        acceleration = (
            -self.g_over_l * torch.sin(theta)
            - self.damping * omega
            + torque
        )

        # Semi-implicit Euler
        omega_next = omega + self.dt * acceleration
        theta_next = theta + self.dt * omega_next

        return torch.stack([theta_next, omega_next], dim=-1)

    def h_phys(self, state):
        return state[..., :self.obs_dim]




class DuffingPhysicalModel(BasePhysicalModel):
    """
    Forced Duffing oscillator.

    State:
        x[..., 0] = position
        x[..., 1] = velocity

    Control:
        u[..., 0] = external forcing

    Dynamics:
        dx/dt = v
        dv/dt = -delta*v - alpha*x - beta*x^3 + u
    """

    def __init__(
        self,
        obs_dim: int = 1,
        dt: float = 0.02,
        delta: float = 0.2,
        alpha: float = -1.0,
        beta: float = 1.0,
        scalers=None,
    ):
        super().__init__(
            state_dim=2,
            obs_dim=obs_dim,
            control_dim=1,
            dt=dt,
            scalers=scalers,
        )

        self.delta = float(delta)
        self.alpha = float(alpha)
        self.beta = float(beta)

    def f_phys(self, x, u=None):
        position = x[..., 0]
        velocity = x[..., 1]

        if u is None or u.numel() == 0:
            force = torch.zeros_like(position)
        else:
            force = u[..., 0]

        acceleration = (
            -self.delta * velocity
            - self.alpha * position
            - self.beta * position.pow(3)
            + force
        )

        position_next = position + self.dt * velocity
        velocity_next = velocity + self.dt * acceleration

        return torch.stack(
            [position_next, velocity_next],
            dim=-1,
        )

    def h_phys(self, x):
        # Only position is observed.
        return x[..., :self.obs_dim]



class VanDerPolPhysicalModel(BasePhysicalModel):
    """
    Van der Pol oscillator.

    State:
        x[..., 0] = position
        x[..., 1] = velocity

    Dynamics:
        dx/dt = v
        dv/dt = mu * (1 - x^2) * v - x
    """

    def __init__(
        self,
        obs_dim: int = 1,
        dt: float = 0.02,
        mu: float = 2.0,
        scalers=None,
    ):
        super().__init__(
            state_dim=2,
            obs_dim=obs_dim,
            control_dim=0,
            dt=dt,
            scalers=scalers,
        )
        self.mu = float(mu)

    def f_phys(self, state, u=None):
        x = state[..., 0]
        v = state[..., 1]

        acceleration = self.mu * (1.0 - x.pow(2)) * v - x

        x_next = x + self.dt * v
        v_next = v + self.dt * acceleration

        return torch.stack([x_next, v_next], dim=-1)

    def h_phys(self, state):
        return state[..., :self.obs_dim]





def make_physical_model(
    name: str,
    state_dim: int,
    obs_dim: int,
    control_dim: int,
    dt: float,
    scalers=None,
):
    key = name.lower()

    if key == "identity":
        return IdentityPhysicalModel(
            state_dim=state_dim,
            obs_dim=obs_dim,
            control_dim=control_dim,
            dt=dt,
            scalers=scalers,
        )

    if key == "linear":
        if state_dim != 4 or obs_dim != 2 or control_dim != 0:
            raise ValueError(
                "LinearPhysicalModel expects "
                "state_dim=4, obs_dim=2, control_dim=0, "
                f"but received state_dim={state_dim}, "
                f"obs_dim={obs_dim}, control_dim={control_dim}."
            )

        return LinearPhysicalModel(
            obs_dim=obs_dim,
            dt=dt,
            velocity_decay=0.98,
            scalers=scalers,
        )

    if key == "pendulum":
        if state_dim != 2 or obs_dim != 1 or control_dim != 1:
            raise ValueError(
                "PendulumPhysicalModel expects "
                "state_dim=2, obs_dim=1, control_dim=1, "
                f"but received state_dim={state_dim}, "
                f"obs_dim={obs_dim}, control_dim={control_dim}."
            )

        return PendulumPhysicalModel(
            obs_dim=obs_dim,
            dt=dt,
            g_over_l=9.81,
            damping=0.05,
            scalers=scalers,
        )

    if key == "lorenz":
        if state_dim != 3 or obs_dim != 3 or control_dim != 0:
            raise ValueError(
                "LorenzPhysicalModel expects "
                "state_dim=3, obs_dim=3, control_dim=0, "
                f"but received state_dim={state_dim}, "
                f"obs_dim={obs_dim}, control_dim={control_dim}."
            )

        return LorenzPhysicalModel(
            obs_dim=obs_dim,
            dt=dt,
            sigma=10.0,
            rho=28.0,
            beta=8.0 / 3.0,
            scalers=scalers,
        )

    if key == "duffing":
        if state_dim != 2 or obs_dim != 1 or control_dim != 1:
            raise ValueError(
                "DuffingPhysicalModel expects "
                "state_dim=2, obs_dim=1, control_dim=1, "
                f"but received state_dim={state_dim}, "
                f"obs_dim={obs_dim}, control_dim={control_dim}."
            )

        return DuffingPhysicalModel(
            obs_dim=obs_dim,
            dt=dt,
            delta=0.2,
            alpha=-1.0,
            beta=1.0,
            scalers=scalers,
        )

    if key in {
        "vdp",
        "vandepol",
        "vanderpol",
        "van_der_pol",
    }:
        if state_dim != 2 or obs_dim != 1 or control_dim != 0:
            raise ValueError(
                "VanDerPolPhysicalModel expects "
                "state_dim=2, obs_dim=1, control_dim=0, "
                f"but received state_dim={state_dim}, "
                f"obs_dim={obs_dim}, control_dim={control_dim}."
            )

        return VanDerPolPhysicalModel(
            obs_dim=obs_dim,
            dt=dt,
            mu=2.0,
            scalers=scalers,
        )

    raise ValueError(
        "physical_model must be one of: "
        "identity, linear, pendulum, vdp, lorenz, duffing."
    )






# --------------------------------------------------------------------------- #
# 4) DeepKoopNet: Learnable DeepKoopman KalmanNet
# --------------------------------------------------------------------------- #
class DeepKoopNet(nn.Module):
    def __init__(self,
                 state_dim: int,
                 obs_dim: int,
                 control_dim: int = 0,
                 feature_window: int = 32,
                 patch_len: int = 4,
                 backbone_type: str = "gatedssm",
                 koop_kind: str = "permode",
                 d_model: int = 96,
                 num_heads: int = 4,
                 num_layers: int = 1,
                 dim_ff: int = 96,
                 rho_min: float = 0.50,
                 rho_max: float = 0.95,
                 physical_model: Optional[BasePhysicalModel] = None,
                 residual_gain: bool = True,
                 use_controls_in_features: bool = True):
        super().__init__()

        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.control_dim = control_dim
        self.feature_window = feature_window
        self.residual_gain = residual_gain
        self.use_controls_in_features = use_controls_in_features

        self.phys = physical_model or IdentityPhysicalModel(
            state_dim=state_dim,
            obs_dim=obs_dim,
            control_dim=control_dim,
        )

        # phi_t = [dy_t, innovation_t, dx_prior_t, dx_update_prev_t, optional u_t]
        phi_dim = obs_dim + obs_dim + state_dim + state_dim
        if use_controls_in_features and control_dim > 0:
            phi_dim += control_dim

        self.phi_dim = phi_dim
        self.phi_norm = nn.LayerNorm(phi_dim)

        # One-shot DeepKoopFormer:
        # Phi_t -> backbone -> h_t -> Koopman -> z_t
        self.backbone, latent_dim = make_backbone(
            backbone_type=backbone_type,
            input_dim=phi_dim,
            seq_len=feature_window,
            patch_len=patch_len,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            dim_ff=dim_ff,
        )

        self.latent_dim = latent_dim
        #self.koop = make_learnable_koopman(koop_kind, latent_dim, rho_max)
        
        if koop_kind == "identity":
            self.koop = IdentityLatentMap(latent_dim, rho_min, rho_max)
        elif koop_kind == "unconstrained":
            self.koop = UnconstrainedLinearLatentMap(latent_dim, rho_min, rho_max)
        else:
            self.koop = make_learnable_koopman(koop_kind, latent_dim, rho_min, rho_max)
        
        self.latent_norm = nn.LayerNorm(latent_dim)

        gain_out = state_dim * obs_dim
        hidden = max(64, d_model)

        self.gain_head = nn.Sequential(
            nn.Linear(latent_dim + phi_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, gain_out),
        )

        if residual_gain:
            self.K_nom = nn.Parameter(torch.zeros(state_dim, obs_dim))
        else:
            self.register_parameter("K_nom", None)

        # Learnable damping:
        # eta = sigmoid(update_scale)
        # x_post = x_prior + eta * K_t * innovation
        self.update_scale = nn.Parameter(torch.tensor(-2.0))

        self.reset_stable_initialization()

    def _make_phi(self,
                  y_t: torch.Tensor,
                  y_prev: torch.Tensor,
                  x_prior: torch.Tensor,
                  x_post_prev: torch.Tensor,
                  x_prevprev: torch.Tensor,
                  u_t: Optional[torch.Tensor] = None):
        """
        KalmanNet-style feature vector.

        dy_t              = y_t - y_{t-1}
        innovation_t      = y_t - h(x_t^-)
        dx_prior_t        = x_t^- - x_{t-1}^+
        dx_update_prev_t  = x_{t-1}^+ - x_{t-2}^+
        """

        dy = y_t - y_prev
        innovation = y_t - self.phys.h(x_prior)
        dx_prior = x_prior - x_post_prev
        dx_update_prev = x_post_prev - x_prevprev

        parts = [dy, innovation, dx_prior, dx_update_prev]

        if self.use_controls_in_features and self.control_dim > 0:
            if u_t is None:
                u_t = torch.zeros(
                    y_t.shape[0],
                    self.control_dim,
                    device=y_t.device,
                    dtype=y_t.dtype,
                )
            parts.append(u_t)

        phi_t = torch.cat(parts, dim=-1)
        return self.phi_norm(phi_t)

    def forward(self,
                Y: torch.Tensor,
                U: Optional[torch.Tensor] = None,
                x0: Optional[torch.Tensor] = None,
                return_diagnostics: bool = False):
        """
        One-shot DeepKoopFormer-Kalman.

        Prediction:
            x_t^- = f(x_{t-1}^+, u_{t-1})
            y_t^- = h(x_t^-)

        Features:
            phi_t = [dy_t, innovation_t, dx_prior_t, dx_update_prev_t]

        Window:
            Phi_t = [phi_{t-W+1}, ..., phi_t]

        One-shot DeepKoopFormer:
            h_t = Backbone(Phi_t)
            z_t = K_theta h_t

        Gain:
            K_t = G_theta(z_t, phi_t)

        Correction:
            x_t^+ = x_t^- + eta K_t (y_t - y_t^-)
        """

        B, T, n = Y.shape
        assert n == self.obs_dim, f"Expected obs_dim={self.obs_dim}, got {n}"

        device = Y.device
        dtype = Y.dtype

        if U is None and self.control_dim > 0:
            U = torch.zeros(
                B,
                T,
                self.control_dim,
                device=device,
                dtype=dtype,
            )

        # Initial posterior estimate x_0^+
        if x0 is None:
            x_post_prev = torch.zeros(
                B,
                self.state_dim,
                device=device,
                dtype=dtype,
            )
            x_post_prev[:, :self.obs_dim] = Y[:, 0, :]
        else:
            x_post_prev = x0

        x_prevprev = x_post_prev.clone()
        y_prev = Y[:, 0, :]

        # Rolling feature window Phi_t
        phi_hist = torch.zeros(
            B,
            self.feature_window,
            self.phi_dim,
            device=device,
            dtype=dtype,
        )

        xs = []
        gains = []
        innovations = []
        h_list = []
        z_list = []

        
        for t in range(T):

            # --------------------------------------------------
            # 1) Physical prediction
            # --------------------------------------------------
            if t == 0:
                # x0 already represents X[:, 0].
                # Do not propagate it again.
                x_prior = x_post_prev
        
            else:
                u_for_f = None
        
                if U is not None and self.control_dim > 0:
                    # By construction of the simulated data,
                    # U[:, t] is the input used for the transition
                    # from X[:, t-1] to X[:, t].
                    u_for_f = U[:, t, :]
        
                x_prior = self.phys.f(
                    x_post_prev,
                    u_for_f,
                )
        
            y_prior = self.phys.h(x_prior)
        
            # --------------------------------------------------
            # 2) KalmanNet-style feature construction
            # --------------------------------------------------
            u_t = None
        
            if U is not None and self.control_dim > 0:
                # Current control is also included in phi_t.
                u_t = U[:, t, :]
        
            phi_t = self._make_phi(
                y_t=Y[:, t, :],
                y_prev=y_prev,
                x_prior=x_prior,
                x_post_prev=x_post_prev,
                x_prevprev=x_prevprev,
                u_t=u_t,
            )
        
            # --------------------------------------------------
            # 3) Update rolling feature window
            # --------------------------------------------------
            phi_hist = torch.cat(
                [phi_hist[:, 1:, :], phi_t.unsqueeze(1)],
                dim=1,
            )
        
            
            

            # --------------------------------------------------
            # 4) One-shot DeepKoopFormer
            # --------------------------------------------------
            h_t = self.backbone(phi_hist)

            # Koopman applied once to backbone representation.
            # This replaces the recurrent latent memory.
            
            h_t = self.latent_norm(h_t)
            z_t, Kmat, sigma = self.koop(h_t)

            # --------------------------------------------------
            # 5) Gain estimation
            # --------------------------------------------------
            gain_input = torch.cat([z_t, phi_t], dim=-1)
            gain_vec = self.gain_head(gain_input)

            # Bound neural gain contribution.
            gain_vec = 0.1 * torch.tanh(gain_vec)

            K_gain = gain_vec.view(
                B,
                self.state_dim,
                self.obs_dim,
            )

            if self.residual_gain:
                K_gain = K_gain + self.K_nom.unsqueeze(0)

            # --------------------------------------------------
            # 6) Kalman correction
            # --------------------------------------------------
            innovation = Y[:, t, :] - y_prior

            dx = torch.bmm(
                K_gain,
                innovation.unsqueeze(-1),
            ).squeeze(-1)

            eta = torch.sigmoid(self.update_scale)
            x_post = x_prior + eta * dx

            # --------------------------------------------------
            # 7) Save outputs and update recursion
            # --------------------------------------------------
            xs.append(x_post)
            gains.append(K_gain)
            innovations.append(innovation)
            h_list.append(h_t)
            z_list.append(z_t)

            x_prevprev = x_post_prev
            x_post_prev = x_post
            y_prev = Y[:, t, :]

        Xhat = torch.stack(xs, dim=1)

        if not return_diagnostics:
            return Xhat

        h_stack = torch.stack(h_list, dim=1)
        z_stack = torch.stack(z_list, dim=1)

        diag = {
            "gains": torch.stack(gains, dim=1),
            "innovations": torch.stack(innovations, dim=1),

            # For compatibility with old logging/loss functions.
            # Here z is one-shot, not recurrent.
            "h": h_stack,
            "z": h_stack,
            "z_next": z_stack,

            "one_shot_z": z_stack,
            "K_latent": self.koop.matrix(),
            "sigma": self.koop._sigma(),
            "spectral_proxy": self.koop.spectral_value(),
            "eta": torch.sigmoid(self.update_scale),
        }

        return Xhat, diag

    def reset_stable_initialization(self):
        """
        Stable initialization for one-shot DeepKoopFormer-Kalman.
        """

        # --------------------------------------------------
        # 1) Initialize gain head near zero
        # --------------------------------------------------
        for m in self.gain_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Last gain layer exactly zero
        last = self.gain_head[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

        # --------------------------------------------------
        # 2) Small nominal Kalman gain
        # --------------------------------------------------
        if self.residual_gain and self.K_nom is not None:
            with torch.no_grad():
                self.K_nom.zero_()
                d = min(self.state_dim, self.obs_dim)
                self.K_nom[:d, :d] = 0.05 * torch.eye(
                    d,
                    device=self.K_nom.device,
                    dtype=self.K_nom.dtype,
                )

        # --------------------------------------------------
        # 3) Small initial damping
        # sigmoid(-2) ≈ 0.119
        # --------------------------------------------------
        with torch.no_grad():
            self.update_scale.fill_(-2.0)
            
                    
        # --------------------------------------------------
        # 4) Eigenvalue-controlled Koopman initialization
        # --------------------------------------------------
        with torch.no_grad():
            target = 0.75
            rho_min = self.koop.rho_min
            rho_max = self.koop.rho_max

            p = (target - rho_min) / (rho_max - rho_min)
            p = min(max(p, 1e-4), 1.0 - 1e-4)
            beta_init = torch.logit(torch.tensor(p)).item()

            if hasattr(self.koop, "raw"):
                self.koop.raw.fill_(beta_init)

            if hasattr(self.koop, "beta"):
                self.koop.beta.fill_(beta_init)

            if hasattr(self.koop, "c_raw"):
                self.koop.c_raw.normal_(0.0, 0.02)

            if hasattr(self.koop, "mlp"):
                self.koop.mlp[-1].weight.zero_()
                self.koop.mlp[-1].bias.fill_(beta_init)

            for name, p in self.koop.named_parameters():
                if "Q_raw" in name or "B_raw" in name or "S_raw" in name:
                    p.mul_(0.1)


class GRUKalmanNet(nn.Module):
    def __init__(self,
                 state_dim: int,
                 obs_dim: int,
                 control_dim: int = 0,
                 hidden_dim: int = 96,
                 num_layers: int = 1,
                 physical_model: Optional[BasePhysicalModel] = None,
                 residual_gain: bool = True,
                 use_controls_in_features: bool = True):
        super().__init__()

        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.control_dim = control_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.residual_gain = residual_gain
        self.use_controls_in_features = use_controls_in_features

        self.phys = physical_model or IdentityPhysicalModel(
            state_dim=state_dim,
            obs_dim=obs_dim,
            control_dim=control_dim,
        )

        phi_dim = obs_dim + obs_dim + state_dim + state_dim
        if use_controls_in_features and control_dim > 0:
            phi_dim += control_dim

        self.phi_dim = phi_dim
        self.phi_norm = nn.LayerNorm(phi_dim)

        self.gru = nn.GRU(
            input_size=phi_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

        gain_out = state_dim * obs_dim
        hidden = max(64, hidden_dim)

        self.gain_head = nn.Sequential(
            nn.Linear(hidden_dim + phi_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, gain_out),
        )

        if residual_gain:
            self.K_nom = nn.Parameter(torch.zeros(state_dim, obs_dim))
        else:
            self.register_parameter("K_nom", None)

        self.update_scale = nn.Parameter(torch.tensor(-2.0))
        self.reset_stable_initialization()

    def _make_phi(self, y_t, y_prev, x_prior, x_post_prev, x_prevprev, u_t=None):
        dy = y_t - y_prev
        innovation = y_t - self.phys.h(x_prior)
        dx_prior = x_prior - x_post_prev
        dx_update_prev = x_post_prev - x_prevprev

        parts = [dy, innovation, dx_prior, dx_update_prev]

        if self.use_controls_in_features and self.control_dim > 0:
            if u_t is None:
                u_t = torch.zeros(
                    y_t.shape[0],
                    self.control_dim,
                    device=y_t.device,
                    dtype=y_t.dtype,
                )
            parts.append(u_t)

        return self.phi_norm(torch.cat(parts, dim=-1))

    def forward(self, Y, U=None, x0=None, return_diagnostics=False):
        B, T, n = Y.shape
        assert n == self.obs_dim

        device = Y.device
        dtype = Y.dtype

        if U is None and self.control_dim > 0:
            U = torch.zeros(B, T, self.control_dim, device=device, dtype=dtype)

        if x0 is None:
            x_post_prev = torch.zeros(B, self.state_dim, device=device, dtype=dtype)
            x_post_prev[:, :self.obs_dim] = Y[:, 0, :]
        else:
            x_post_prev = x0

        x_prevprev = x_post_prev.clone()
        y_prev = Y[:, 0, :]

        h_gru = torch.zeros(
            self.num_layers,
            B,
            self.hidden_dim,
            device=device,
            dtype=dtype,
        )

        xs, gains, innovations, h_list = [], [], [], []

        for t in range(T):
            # Match the corrected Duffing indexing used by DeepKoopNet.
            if t == 0:
                # x0 already represents X[:, 0]; do not propagate it again.
                x_prior = x_post_prev
            else:
                u_for_f = None
                if U is not None and self.control_dim > 0:
                    # U[:, t] generated the transition X[:, t-1] -> X[:, t].
                    u_for_f = U[:, t, :]
                x_prior = self.phys.f(x_post_prev, u_for_f)

            y_prior = self.phys.h(x_prior)

            u_t = None
            if U is not None and self.control_dim > 0:
                # Include the current forcing/control in the GRU feature vector.
                u_t = U[:, t, :]

            phi_t = self._make_phi(
                y_t=Y[:, t, :],
                y_prev=y_prev,
                x_prior=x_prior,
                x_post_prev=x_post_prev,
                x_prevprev=x_prevprev,
                u_t=u_t,
            )

            gru_out, h_gru = self.gru(phi_t.unsqueeze(1), h_gru)
            h_t = gru_out[:, -1, :]

            gain_input = torch.cat([h_t, phi_t], dim=-1)
            gain_vec = self.gain_head(gain_input)
            gain_vec = 0.1 * torch.tanh(gain_vec)

            K_gain = gain_vec.view(B, self.state_dim, self.obs_dim)

            if self.residual_gain:
                K_gain = K_gain + self.K_nom.unsqueeze(0)

            innovation = Y[:, t, :] - y_prior
            dx = torch.bmm(K_gain, innovation.unsqueeze(-1)).squeeze(-1)

            eta = torch.sigmoid(self.update_scale)
            x_post = x_prior + eta * dx

            xs.append(x_post)
            gains.append(K_gain)
            innovations.append(innovation)
            h_list.append(h_t)

            x_prevprev = x_post_prev
            x_post_prev = x_post
            y_prev = Y[:, t, :]

        Xhat = torch.stack(xs, dim=1)

        if not return_diagnostics:
            return Xhat

        h_stack = torch.stack(h_list, dim=1)

        diag = {
            "gains": torch.stack(gains, dim=1),
            "innovations": torch.stack(innovations, dim=1),
            "h": h_stack,
            "z": h_stack,
            "z_next": h_stack,
            "spectral_proxy": torch.tensor(0.0, device=device, dtype=dtype),
            "eta": torch.sigmoid(self.update_scale),
        }

        return Xhat, diag

    def reset_stable_initialization(self):
        for m in self.gain_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        last = self.gain_head[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

        if self.residual_gain and self.K_nom is not None:
            with torch.no_grad():
                self.K_nom.zero_()
                d = min(self.state_dim, self.obs_dim)
                self.K_nom[:d, :d] = 0.05 * torch.eye(
                    d,
                    device=self.K_nom.device,
                    dtype=self.K_nom.dtype,
                )

        with torch.no_grad():
            self.update_scale.fill_(-2.0)



# --------------------------------------------------------------------------- #
# 4b) Controlled latent-map ablations (same backbone and gain head)
# --------------------------------------------------------------------------- #
class IdentityLatentMap(nn.Module):
    """No Koopman transformation: z=h. Not a spectral-constraint model."""
    def __init__(self, latent_dim, rho_min=0.50, rho_max=0.95):
        super().__init__()
        self.latent_dim = latent_dim
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)
        self.register_buffer("identity", torch.eye(latent_dim))

    def matrix(self):
        return self.identity

    def eigvals_param(self):
        return torch.ones(self.latent_dim, device=self.identity.device)

    def _sigma(self):
        return self.eigvals_param()

    def spectral_value(self):
        return self.eigvals_param().max()

    def forward(self, h):
        return h, self.identity, self.eigvals_param()


class UnconstrainedLinearLatentMap(nn.Module):
    """Unconstrained, learned square linear map: z=A h."""
    def __init__(self, latent_dim, rho_min=0.50, rho_max=0.95):
        super().__init__()
        self.latent_dim = latent_dim
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)
        self.A = nn.Parameter(0.75 * torch.eye(latent_dim))

    def matrix(self):
        return self.A

    def eigvals_param(self):
        # Diagnostics only: may be complex, unconstrained and outside unit disk.
        return torch.linalg.eigvals(self.A)

    def _sigma(self):
        return self.eigvals_param().abs()

    def spectral_value(self):
        return self.eigvals_param().abs().max()

    def forward(self, h):
        return h @ self.A.T, self.A, self._sigma()

# --------------------------------------------------------------------------- #
# 5) Losses and evaluation
# --------------------------------------------------------------------------- #
def lyapunov_residual(z: torch.Tensor, z_next: torch.Tensor):
    return (z_next ** 2).sum(dim=-1) - (z ** 2).sum(dim=-1)



def compute_loss(model: nn.Module,
                 X: torch.Tensor,
                 Y: torch.Tensor,
                 U: Optional[torch.Tensor],
                 lyap_weight: float = 0.0,
                 gain_weight: float = 1e-3,
                 eig_weight: float = 0.0,
                 rho_target: float = 0.85,
                 innovation_weight: float = 1e-3,
                 temporal_weight: float = 1e-3,
                 loss_mode: str = "baseline"):
    """Variant-specific objective.

    loss_mode='four_term' is permitted ONLY for a genuine eigenvalue-controlled
    DeepKoopNet Koopman operator (scalar, permode, mlp, lowrankN).
    loss_mode='baseline' is used for identity and unconstrained ablations.

    The observation loss is a POST-update consistency residual. The temporal
    loss penalizes differences of state-estimation errors, not state dynamics.
    All four terms are computed in the same (optionally scaled) coordinates.
    """
    if loss_mode not in ("four_term", "baseline"):
        raise ValueError(f"Unknown loss_mode: {loss_mode}")
    is_constrained = isinstance(model, DeepKoopNet) and isinstance(
        model.koop, LearnableKoopmanBase)
    if loss_mode == "four_term" and not is_constrained:
        raise ValueError(
            "The four-term objective is reserved for the complete "
            "eigenvalue-constrained DeepKoopNet; identity and unconstrained "
            "variants must use loss_mode='baseline'.")

    Xhat, diag = model(Y, U, x0=X[:, 0, :], return_diagnostics=True)
    error = Xhat - X
    state_loss = error.square().mean()
    gain_loss = diag["gains"].square().mean()
    zero = state_loss.new_zeros(())
    innovation_loss = zero
    temporal_loss = zero
    eig_loss = zero
    lyap_loss = zero

    if loss_mode == "four_term":
        y_post = model.phys.h(Xhat)
        if y_post.shape != Y.shape:
            raise ValueError(
                f"Observation prediction {y_post.shape} != observed {Y.shape}")
        innovation_loss = (Y - y_post).square().mean()
        if error.size(1) > 1:
            temporal_loss = (error[:, 1:] - error[:, :-1]).square().mean()
        total = (state_loss + innovation_weight * innovation_loss
                 + temporal_weight * temporal_loss + gain_weight * gain_loss)
    else:
        # Original two-term objective for the ablation baselines.
        # No innovation or temporal penalty, and no Koopman spectral penalty.
        total = state_loss + gain_weight * gain_loss

    spectral_proxy = diag.get("spectral_proxy", zero)
    if not torch.is_tensor(spectral_proxy):
        spectral_proxy = torch.as_tensor(
            spectral_proxy, device=X.device, dtype=X.dtype)
    return total, {
        "state_loss": state_loss.detach(),
        "innovation_loss": innovation_loss.detach(),
        "temporal_loss": temporal_loss.detach(),
        "gain_loss": gain_loss.detach(),
        "eig_loss": eig_loss.detach(),
        "lyap_loss": lyap_loss.detach(),
        "lyap_active": zero.detach(),
        "spectral_proxy": spectral_proxy.detach(),
    }



@torch.no_grad()
def evaluate(model, loader, device, lyap_weight=0.0, gain_weight=0.0):
    model.eval()
    total_mse, total_mae, total_n = 0.0, 0.0, 0
    spec = 0.0
    for batch in loader:
        if len(batch) == 3:
            X, Y, U = batch
            U = U.to(device)
        else:
            X, Y = batch
            U = None
        X, Y = X.to(device), Y.to(device)
        Xhat, diag = model(Y, U, x0=X[:, 0, :], return_diagnostics=True)
        err = Xhat - X
        bs = X.shape[0]
        total_mse += float((err ** 2).mean().cpu()) * bs
        total_mae += float(err.abs().mean().cpu()) * bs
        total_n += bs
        spec = float(diag["spectral_proxy"].cpu())
    # True eigenvalue spectral radius is computed once outside the batch loop.
    try:
        koop_diag = koopman_numpy_diagnostics(model)
        spectral_radius_eig = koop_diag["spectral_radius_eig"]
        operator_2norm = koop_diag["operator_2norm"]
    except Exception:
        spectral_radius_eig = float("nan")
        operator_2norm = float("nan")
    return {
        "mse": total_mse / total_n,
        "mae": total_mae / total_n,
        "spectral_proxy": spec,
        "spectral_radius_eig": spectral_radius_eig,
        "operator_2norm": operator_2norm,
    }


# --------------------------------------------------------------------------- #
# 6) Data loading / simulation
# --------------------------------------------------------------------------- #
def load_npz_data(path: str):
    data = np.load(path)
    if "X" not in data or "Y" not in data:
        raise ValueError(".npz must contain arrays X [N,T,m] and Y [N,T,n]. U [N,T,p] is optional.")
    X = data["X"].astype(np.float32)
    Y = data["Y"].astype(np.float32)
    U = data["U"].astype(np.float32) if "U" in data else None
    return X, Y, U



#################


def safe_range(xmin, xmax, eps=1e-8):
    return np.maximum(xmax - xmin, eps)


def minmax_scale_np(x, xmin, xmax, eps=1e-8):
    denom = safe_range(xmin, xmax, eps)
    return 2.0 * (x - xmin) / denom - 1.0


def minmax_inverse_np(x_scaled, xmin, xmax, eps=1e-8):
    denom = safe_range(xmin, xmax, eps)
    return 0.5 * (x_scaled + 1.0) * denom + xmin

# remove the first minmax_scale_train_test definition
# keep only this one:
def minmax_scale_train_test(X, Y, U=None, train_frac=0.8, eps=1e-8):
    N = X.shape[0]
    n_train = int(N * train_frac)

    X_min = X[:n_train].min(axis=(0, 1), keepdims=True).astype(np.float32)
    X_max = X[:n_train].max(axis=(0, 1), keepdims=True).astype(np.float32)
    Y_min = Y[:n_train].min(axis=(0, 1), keepdims=True).astype(np.float32)
    Y_max = Y[:n_train].max(axis=(0, 1), keepdims=True).astype(np.float32)

    Xs = minmax_scale_np(X, X_min, X_max, eps)
    Ys = minmax_scale_np(Y, Y_min, Y_max, eps)

    scalers = {
        "X_min": X_min,
        "X_max": X_max,
        "Y_min": Y_min,
        "Y_max": Y_max,
        "eps": float(eps),
    }

    if U is not None:
        U_min = U[:n_train].min(axis=(0, 1), keepdims=True).astype(np.float32)
        U_max = U[:n_train].max(axis=(0, 1), keepdims=True).astype(np.float32)
        Us = minmax_scale_np(U, U_min, U_max, eps).astype(np.float32)
        scalers["U_min"] = U_min
        scalers["U_max"] = U_max
    else:
        Us = None

    return Xs.astype(np.float32), Ys.astype(np.float32), Us, scalers



#################







def make_loaders(X, Y, U, train_frac=0.8, batch_size=32):
    N = X.shape[0]
    n_train = int(N * train_frac)
    tensors_train = [torch.tensor(X[:n_train]), torch.tensor(Y[:n_train])]
    tensors_test = [torch.tensor(X[n_train:]), torch.tensor(Y[n_train:])]
    if U is not None:
        tensors_train.append(torch.tensor(U[:n_train]))
        tensors_test.append(torch.tensor(U[n_train:]))
    train_ds = TensorDataset(*tensors_train)
    test_ds = TensorDataset(*tensors_test)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, drop_last=False),
    )


def simulate_system(kind: str, N=512, T=100, dt=0.02, obs_noise=0.05, process_noise=0.001,
                    seed=42, save_path: Optional[str] = None):
    rng = np.random.default_rng(seed)
    key = kind.lower()

    if key == "linear":
        m, n, p = 4, 2, 0
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 0.98, 0], [0, 0, 0, 0.98]], dtype=np.float32)
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        X = np.zeros((N, T, m), dtype=np.float32)
        Y = np.zeros((N, T, n), dtype=np.float32)
        for i in range(N):
            x = rng.normal(0, 1, size=m).astype(np.float32)
            for t in range(T):
                x = F @ x + rng.normal(0, process_noise, size=m)
                y = H @ x + rng.normal(0, obs_noise, size=n)
                X[i, t] = x
                Y[i, t] = y
        U = None

    
    elif key == "pendulum":
        m, n, p = 2, 1, 1
    
        X = np.zeros((N, T, m), dtype=np.float32)
        Y = np.zeros((N, T, n), dtype=np.float32)
        U = np.zeros((N, T, p), dtype=np.float32)
    
        for i in range(N):
            theta = rng.uniform(-np.pi, np.pi)
            omega = rng.normal(0, 0.5)
    
            for t in range(T):
                # Control applied during the transition that produces X[i, t].
                u = 0.2 * rng.normal()
    
                domega = (
                    -9.81 * np.sin(theta)
                    - 0.05 * omega
                    + u
                )
    
                # Semi-implicit Euler:
                # first update velocity, then update angle using new velocity.
                omega_next = (
                    omega
                    + dt * domega
                    + rng.normal(0.0, process_noise)
                )
    
                theta_next = (
                    theta
                    + dt * omega_next
                    + rng.normal(0.0, process_noise)
                )
    
                theta, omega = theta_next, omega_next
    
                X[i, t] = [theta, omega]
    
                Y[i, t] = [
                    theta + rng.normal(0.0, obs_noise)
                ]
    
                U[i, t, 0] = u
        
    
    elif key in {"vdp", "vandepol", "vanderpol", "van_der_pol"}:
        
        m, n, p = 2, 1, 0
        mu = 2.0
    
        X = np.zeros((N, T, m), dtype=np.float32)
        Y = np.zeros((N, T, n), dtype=np.float32)
    
        for i in range(N):
            x, v = rng.normal(0.0, 1.0, size=2)
    
            for t in range(T):
                acceleration = mu * (1.0 - x**2) * v - x
    
                # Explicit Euler; both updates use the old state.
                x_next = (
                    x
                    + dt * v
                    + rng.normal(0.0, process_noise)
                )
    
                v_next = (
                    v
                    + dt * acceleration
                    + rng.normal(0.0, process_noise)
                )
    
                x, v = x_next, v_next
    
                X[i, t] = [x, v]
                Y[i, t] = [
                    x + rng.normal(0.0, obs_noise)
                ]
    
        U = None
        

    elif key == "duffing":
        # State: [position, velocity]
        # Observation: position
        # Control: periodic external force
        m, n, p = 2, 1, 1
    
        delta = 0.2
        alpha = -1.0
        beta = 1.0
        gamma = 0.3
        omega_f = 1.2
    
        X = np.zeros((N, T, m), dtype=np.float32)
        Y = np.zeros((N, T, n), dtype=np.float32)
        U = np.zeros((N, T, p), dtype=np.float32)
    
        for i in range(N):
            x, v = rng.normal(0.0, 1.0, size=2)
            phase = rng.uniform(0.0, 2.0 * np.pi)
    
            for t in range(T):
                # Forcing applied during the transition producing X[:, t].
                force = gamma * np.cos(
                    omega_f * t * dt + phase
                )
    
                acceleration = (
                    -delta * v
                    - alpha * x
                    - beta * x**3
                    + force
                )
    
                # Use temporary variables so both updates use the old state.
                x_next = (
                    x
                    + dt * v
                    + rng.normal(0.0, process_noise)
                )
    
                v_next = (
                    v
                    + dt * acceleration
                    + rng.normal(0.0, process_noise)
                )
    
                x, v = x_next, v_next
    
                X[i, t] = [x, v]
                Y[i, t] = [
                    x + rng.normal(0.0, obs_noise)
                ]
                U[i, t, 0] = force

    elif key == "lorenz":
        m, n, p = 3, 3, 0
        sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
        X = np.zeros((N, T, m), dtype=np.float32)
        Y = np.zeros((N, T, n), dtype=np.float32)
        for i in range(N):
            x = rng.normal(0, 3, size=3)
            for t in range(T):
                dx = np.array([
                    sigma * (x[1] - x[0]),
                    x[0] * (rho - x[2]) - x[1],
                    x[0] * x[1] - beta * x[2],
                ])
                x = x + dt * dx + rng.normal(0, process_noise, size=3)
                X[i, t] = x
                Y[i, t] = x + rng.normal(0, obs_noise, size=3)
        U = None
    else:
        raise ValueError("simulate must be one of: linear, pendulum, vdp, duffing, lorenz")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        if U is None:
            np.savez(save_path, X=X, Y=Y)
        else:
            np.savez(save_path, X=X, Y=Y, U=U)
        print(f"Saved simulated data to {save_path}")
    return X, Y, U



# --------------------------------------------------------------------------- #
# 7) Independent train/validation/test protocol for the ablation
# --------------------------------------------------------------------------- #
def ablation_loaders(X, Y, U, seed, train_frac, val_frac, batch_size):
    N = len(X)
    n_train = int(N * train_frac)
    n_val = int(N * val_frac)
    n_test = N - n_train - n_val
    if min(n_train, n_val, n_test) < 1:
        raise ValueError(f"At least one trajectory per split required: got {n_train}/{n_val}/{n_test}.")
    order = np.random.default_rng(seed + 98761).permutation(N)
    idx = dict(train=order[:n_train], val=order[n_train:n_train+n_val],
               test=order[n_train+n_val:])
    return idx


def fit_ablation_scalers(X, Y, U, train_indices):
    scalers = {}
    for name, arr in (("X", X), ("Y", Y), ("U", U)):
        if arr is None:
            continue
        scalers[name + "_min"] = arr[train_indices].min(axis=(0, 1), keepdims=True).astype(np.float32)
        scalers[name + "_max"] = arr[train_indices].max(axis=(0, 1), keepdims=True).astype(np.float32)
    return scalers


def scale_ablation_data(X, Y, U, scalers):
    return (
        minmax_scale_np(X, scalers["X_min"], scalers["X_max"]).astype(np.float32),
        minmax_scale_np(Y, scalers["Y_min"], scalers["Y_max"]).astype(np.float32),
        None if U is None else minmax_scale_np(U, scalers["U_min"], scalers["U_max"]).astype(np.float32),
    )


def build_ablation_loader(X, Y, U, indices, batch_size, shuffle, seed):
    ts = [torch.from_numpy(X[indices]), torch.from_numpy(Y[indices])]
    if U is not None:
        ts.append(torch.from_numpy(U[indices]))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(*ts), batch_size=batch_size,
                      shuffle=shuffle, drop_last=False, generator=generator)


@torch.no_grad()
def evaluate_ablation(model, loader, device, scalers=None):
    model.eval()
    mse_sum = mae_sum = original_mse_sum = original_mae_sum = 0.0
    n_elements = 0
    x_range = None
    if scalers is not None:
        x_range = torch.as_tensor(
            (scalers["X_max"] - scalers["X_min"]).reshape(1, 1, -1),
            dtype=torch.float32, device=device,
        ).clamp(min=1e-8) / 2.0
    for batch in loader:
        X, Y = batch[0].to(device), batch[1].to(device)
        U = batch[2].to(device) if len(batch) == 3 else None
        estimate = model(Y, U, x0=X[:, 0, :])
        err = estimate - X
        if not torch.isfinite(err).all():
            raise FloatingPointError("Non-finite estimate during evaluation")
        count = err.numel()
        mse_sum += err.square().sum().item()
        mae_sum += err.abs().sum().item()
        err_phys = err if x_range is None else err * x_range
        original_mse_sum += err_phys.square().sum().item()
        original_mae_sum += err_phys.abs().sum().item()
        n_elements += count
    if not n_elements:
        raise ValueError("Empty evaluation split")
    return dict(mse=mse_sum/n_elements, mae=mae_sum/n_elements,
                physical_mse=original_mse_sum/n_elements,
                physical_mae=original_mae_sum/n_elements)


def run_ablation(args):
    if not (0 < args.train_frac < 1 and 0 < args.val_frac < 1 and
            args.train_frac + args.val_frac < 1):
        raise ValueError("Require train_frac + val_frac < 1, both strictly positive")
    if not (0 < args.rho_min < args.rho_max < 1):
        raise ValueError("Require 0 < rho_min < rho_max < 1")
    for name in ("gain_weight", "innovation_weight", "temporal_weight"):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name} must be nonnegative")
    set_seed(args.seed)
    device = get_device(args.force_cpu)
    print(f"Device={device}; system={args.simulate}; seed={args.seed}", flush=True)
    if args.data:
        X, Y, U = load_npz_data(args.data)
    else:
        X, Y, U = simulate_system(args.simulate, N=args.num_traj, T=args.traj_len,
                                  dt=args.dt, obs_noise=args.obs_noise,
                                  process_noise=args.process_noise, seed=args.seed,
                                  save_path=args.save_data)
    if not np.isfinite(X).all() or not np.isfinite(Y).all() or (U is not None and not np.isfinite(U).all()):
        raise ValueError("Input trajectories contain NaN or Inf")
    idx = ablation_loaders(X, Y, U, args.seed, args.train_frac,
                           args.val_frac, args.batch_size)
    print("Split sizes:", {k: len(v) for k,v in idx.items()}, flush=True)
    scalers = fit_ablation_scalers(X, Y, U, idx["train"]) if args.use_minmax_scaling else None
    if scalers is not None:
        X, Y, U = scale_ablation_data(X, Y, U, scalers)
    m, n, p = X.shape[-1], Y.shape[-1], 0 if U is None else U.shape[-1]
    physical_name = args.simulate if args.physical_model == "auto" else args.physical_model
    if args.data and args.physical_model == "auto":
        raise ValueError("Provide --physical_model explicitly for --data inputs")
    output_root = Path(args.save_dir) / args.simulate / args.backbone / f"seed_{args.seed}"
    output_root.mkdir(parents=True, exist_ok=True)
    save_json(output_root / "experiment_config.json", vars(args))
    save_json(output_root / "split_indices.json", {k: v.tolist() for k,v in idx.items()})
    if scalers is not None:
        np.savez(output_root / "train_only_minmax_scaler.npz", **scalers)
    loaders = {name: build_ablation_loader(X, Y, U, indices, args.batch_size,
                                          name=="train", args.seed+1)
               for name, indices in idx.items()}
    variants = [x.strip().lower() for x in args.variants.split(",") if x.strip()]
    valid_variants = {"identity", "unconstrained", "scalar", "permode", "mlp", "lowrank4"}
    if not variants or any(v not in valid_variants for v in variants):
        raise ValueError(f"Variants must be a subset of {sorted(valid_variants)}")
    summaries=[]
    for variant in variants:
        loss_mode = ("baseline" if variant in {"identity", "unconstrained"}
                     else "four_term")
        # Same initial backbone and gain head when possible: reset seeds for each variant.
        set_seed(args.seed)
        phys = make_physical_model(physical_name, m, n, p, args.dt, scalers=scalers)
        model = DeepKoopNet(
            state_dim=m, obs_dim=n, control_dim=p,
            feature_window=args.feature_window, patch_len=args.patch_len,
            backbone_type=args.backbone, koop_kind=variant,
            d_model=args.d_model, num_heads=args.num_heads,
            num_layers=args.num_layers, dim_ff=args.dim_ff,
            rho_min=args.rho_min, rho_max=args.rho_max,
            physical_model=phys,
            residual_gain=not args.no_residual_gain,
            use_controls_in_features=not args.no_controls_in_features,
        ).to(device)
        parameters = sum(w.numel() for w in model.parameters() if w.requires_grad)
        optimizer = optim.AdamW(model.parameters(), lr=args.lr,
                                weight_decay=args.weight_decay)
        out_dir = output_root / variant
        out_dir.mkdir(exist_ok=True)
        history=[]
        best_val=float("inf")
        best_epoch=-1
        checkpoint=out_dir / "best_validation.pt"
        print(f"\n>>> {variant}: {parameters} trainable parameters; loss={loss_mode}", flush=True)
        for ep in range(1, args.epochs+1):
            model.train()
            running=0.0
            running_parts={k: 0.0 for k in (
                "state_loss", "innovation_loss", "temporal_loss", "gain_loss")}
            batches=0
            for batch in loaders["train"]:
                Xb,Yb = batch[0].to(device), batch[1].to(device)
                Ub=batch[2].to(device) if len(batch)==3 else None
                optimizer.zero_grad(set_to_none=True)
                total, parts = compute_loss(
                    model, Xb, Yb, Ub, lyap_weight=0.0,
                    gain_weight=args.gain_weight,
                    eig_weight=0.0,  # four-term objective exclusively
                    rho_target=args.rho_target,
                    innovation_weight=args.innovation_weight,
                    temporal_weight=args.temporal_weight,
                    loss_mode=loss_mode)
                if not torch.isfinite(total):
                    raise FloatingPointError(f"Non-finite loss: {variant}, epoch {ep}")
                total.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                running+=float(total.detach())
                for name in running_parts:
                    running_parts[name] += float(parts[name])
                batches+=1
            if ep==1 or ep % args.print_every==0 or ep==args.epochs:
                validation=evaluate_ablation(model, loaders["val"], device, scalers)
                item={"epoch":ep,"train_loss":running/max(batches,1),
                      "val_mse":validation["mse"],"val_mae":validation["mae"],
                      "val_physical_mse":validation["physical_mse"]}
                item.update({"train_" + name: value/max(batches,1)
                             for name, value in running_parts.items()})
                history.append(item)
                print(f"[{variant}] epoch={ep:4d} loss={item['train_loss']:.5e} "
                      f"val_mse={item['val_mse']:.5e}", flush=True)
                if validation["mse"] < best_val:
                    best_val=validation["mse"]
                    best_epoch=ep
                    torch.save({"model_state_dict":model.state_dict(),
                                "config":vars(args), "variant":variant, "loss_mode":loss_mode,
                                "best_epoch":best_epoch,"best_val_mse":best_val}, checkpoint)
        pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
        # Crucially: test is evaluated ONCE, after selection on validation.
        try:
            ckpt=torch.load(checkpoint, map_location=device, weights_only=True)
        except TypeError:
            ckpt=torch.load(checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        train_metric=evaluate_ablation(model, loaders["train"], device, scalers)
        val_metric=evaluate_ablation(model, loaders["val"], device, scalers)
        test_metric=evaluate_ablation(model, loaders["test"], device, scalers)
        spectral=save_koopman_diagnostics(model, out_dir, "best")
        summary=dict(system=args.simulate, seed=args.seed, backbone=args.backbone,
                     variant=variant, loss_mode=loss_mode, parameters=parameters,
                     best_epoch=best_epoch, best_val_mse=best_val,
                     train_mse=train_metric["mse"],train_mae=train_metric["mae"],
                     val_mse=val_metric["mse"],val_mae=val_metric["mae"],
                     test_mse=test_metric["mse"],test_mae=test_metric["mae"],
                     test_physical_mse=test_metric["physical_mse"],
                     test_physical_mae=test_metric["physical_mae"],
                     spectral_radius=spectral["spectral_radius_eig"],
                     operator_norm=spectral["operator_2norm"],
                     train_count=len(idx["train"]),val_count=len(idx["val"]),
                     test_count=len(idx["test"]))
        save_json(out_dir / "summary.json", summary)
        if args.save_predictions:
            # Existing helper saves predictions with true x0, matching current protocol.
            class PredictionOptions:
                save_predictions=True
                save_gains=args.save_gains
                prediction_max_batches=0
            save_prediction_artifacts(model, loaders["train"], loaders["test"],
                                      device, out_dir, PredictionOptions())
        summaries.append(summary)
        print(f"[{variant}] test_MSE={test_metric['mse']:.6e}, "
              f"physical_MSE={test_metric['physical_mse']:.6e}", flush=True)
        del model, optimizer
        if device.type=="cuda":
            torch.cuda.empty_cache()
    result=pd.DataFrame(summaries)
    identity=result[result.variant=="identity"]
    if len(identity):
        reference=float(identity.iloc[0].test_mse)
        result["improvement_vs_identity_pct"]=(reference-result.test_mse)/reference*100.0
    result.to_csv(output_root / "ablation_summary.csv", index=False)
    save_json(output_root / "ablation_summary.json", {"runs":summaries})
    print("Saved:", output_root / "ablation_summary.csv", flush=True)


# --------------------------------------------------------------------------- #
# 8) CLI: run three architectures on exactly the same trajectories and splits
# --------------------------------------------------------------------------- #
def main():
    parser=argparse.ArgumentParser(description="DeepKoopNet Koopman-block ablation (four-term loss only for constrained DeepKoopNet)")
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--simulate", default=None,
                       choices=["linear","pendulum","vdp","duffing","lorenz"])
    group.add_argument("--data", default=None)
    parser.add_argument("--save_data",default=None)
    parser.add_argument("--save_dir",default="results/koopman_ablation")
    parser.add_argument("--seed",type=int,default=12)
    parser.add_argument("--force_cpu",action="store_true")
    parser.add_argument("--num_traj",type=int,default=30)
    parser.add_argument("--traj_len",type=int,default=512)
    parser.add_argument("--dt",type=float,default=0.02)
    parser.add_argument("--obs_noise",type=float,default=0.05)
    parser.add_argument("--process_noise",type=float,default=0.001)
    parser.add_argument("--physical_model",default="auto",
                        choices=["auto","identity","linear","pendulum","vdp","lorenz","duffing"])
    parser.add_argument("--variants",default="identity,unconstrained,permode")
    parser.add_argument("--backbone",default="patchtst",
                        choices=available_backbones())
    parser.add_argument("--feature_window",type=int,default=32)
    parser.add_argument("--patch_len",type=int,default=4)
    parser.add_argument("--d_model",type=int,default=8)
    parser.add_argument("--num_heads",type=int,default=4)
    parser.add_argument("--num_layers",type=int,default=1)
    parser.add_argument("--dim_ff",type=int,default=96)
    parser.add_argument("--no_residual_gain",action="store_true")
    parser.add_argument("--no_controls_in_features",action="store_true")
    parser.add_argument("--epochs",type=int,default=1000)
    parser.add_argument("--batch_size",type=int,default=128)
    parser.add_argument("--lr",type=float,default=0.001)
    parser.add_argument("--weight_decay",type=float,default=1e-5)
    parser.add_argument("--train_frac",type=float,default=0.7)
    parser.add_argument("--val_frac",type=float,default=0.15)
    parser.add_argument("--gain_weight",type=float,default=1e-3,
                        help="Gain regularization for all variants (lambda_G)")
    parser.add_argument("--innovation_weight", "--lambda_innovation", type=float,
                        default=1e-3, dest="innovation_weight",
                        help="DeepKoopNet post-correction observation consistency weight")
    parser.add_argument("--temporal_weight", "--lambda_temporal", type=float,
                        default=1e-3, dest="temporal_weight",
                        help="DeepKoopNet estimation-error temporal consistency weight")
    parser.add_argument("--grad_clip",type=float,default=0.5)
    parser.add_argument("--print_every",type=int,default=10)
    parser.add_argument("--save_predictions",action="store_true")
    parser.add_argument("--save_gains",action="store_true")
    parser.add_argument("--use_minmax_scaling",action="store_true")
    parser.add_argument("--rho_min",type=float,default=0.5)
    parser.add_argument("--rho_max",type=float,default=0.95)
    parser.add_argument("--eig_weight",type=float,default=0.0,
                        help="Legacy option retained for CLI compatibility; not used")
    parser.add_argument("--rho_target",type=float,default=0.85)
    args=parser.parse_args()
    if args.print_every < 1:
        parser.error("--print_every must be positive")
    if args.simulate is None and args.data is None:
        args.simulate="vdp"
    if args.data is not None:
        args.simulate=Path(args.data).stem
    run_ablation(args)


if __name__=="__main__":
    main()