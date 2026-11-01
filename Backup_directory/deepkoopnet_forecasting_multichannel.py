#!/usr/bin/env python3
"""DeepKoopNet forecasting for multichannel chronological .npy/.npz/.csv datasets.
Causal observation filtering + direct multi-horizon prediction.
Derived from deepkoopnet_gru_consistent(3).py. See --help.
Only historical samples enter the learned innovation filter. No ground-truth state x0.
"""
import os, json, argparse, copy, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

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



class ObservationDeepKoopFilter(nn.Module):
    """Observation space identity h(x)=x; trainable prior, one-shot Koopman gain.
    xminus(t)=xplus(t-1)+learned_delta(xplus(t-1), recent differences).
    innovation(t)=y(t)-xminus(t), posterior=xminus+eta*G(t)*innovation.
    Returns residual blend with raw observations for robust forecasting.
    """
    def __init__(self, channels, feature_window=16, d_model=32, backbone='dlinear',
                 koop_kind='permode', rho_min=.5, rho_max=.95, patch_len=4,
                 num_heads=4, num_layers=1, dim_ff=96, gain_bound=.1,
                 init_alpha=.2):
        super().__init__()
        self.channels=channels; self.window=feature_window; self.gain_bound=gain_bound
        # phi_t = [delta_y, innovation, delta_prior, previous_update]
        self.phi_dim=4*channels
        self.phi_norm=nn.LayerNorm(self.phi_dim)
        self.backbone,_=make_backbone(backbone,self.phi_dim,feature_window,patch_len,
                                     d_model,num_heads,num_layers,dim_ff)
        self.koop=make_learnable_koopman(koop_kind,d_model,rho_min,rho_max)
        self.latent_norm=nn.LayerNorm(d_model)
        self.prior=nn.Sequential(nn.Linear(2*channels, d_model),nn.Tanh(),
                                 nn.Linear(d_model,channels))
        self.gain_head=nn.Sequential(nn.Linear(d_model+self.phi_dim,d_model),nn.GELU(),
                                     nn.Linear(d_model,channels))
        # Diagonal channelwise gain: computationally feasible for large multivariate data.
        self.nominal_gain=nn.Parameter(torch.ones(channels)*.5)
        self.eta_logit=nn.Parameter(torch.tensor(0.0))
        self.alpha_logit=nn.Parameter(torch.tensor(float(np.log(init_alpha/(1-init_alpha)))))
        # Begin with a persistence prior and zero learned prior correction.
        nn.init.zeros_(self.prior[-1].weight); nn.init.zeros_(self.prior[-1].bias)
        nn.init.zeros_(self.gain_head[-1].weight); nn.init.zeros_(self.gain_head[-1].bias)

    def forward(self,y,diagnostics=False):
        B,T,C=y.shape
        assert C==self.channels
        # The first observation is not a ground truth latent state; it is only a
        # causal measurement-based initialization.
        posterior=y[:,0,:]
        prevprev=posterior
        prevobs=y[:,0,:]
        history=y.new_zeros((B,self.window,self.phi_dim))
        corrected=[posterior]
        gains=[]; innovations=[]
        K=self.koop.matrix()  # only once per entire sequence
        alpha=torch.sigmoid(self.alpha_logit)
        eta=torch.sigmoid(self.eta_logit)
        for t in range(1,T):
            obs=y[:,t,:]
            delta=obs-prevobs
            # No dependence on future data or latent ground-truth states.
            prior=posterior+self.prior(torch.cat([posterior, posterior-prevprev],-1))
            innov=obs-prior
            phi=self.phi_norm(torch.cat([delta,innov,prior-posterior,posterior-prevprev],-1))
            history=torch.cat([history[:,1:,:],phi[:,None,:]],dim=1)
            representation=self.latent_norm(self.backbone(history))
            z=representation @ K.T  # ONE-SHOT Koopman transformation
            adjustment=self.gain_bound*torch.tanh(self.gain_head(torch.cat([z,phi],dim=-1)))
            gain=self.nominal_gain[None,:]+adjustment
            new_post=prior+eta*gain*innov
            corrected.append(obs+alpha*(new_post-obs))
            if diagnostics:
                gains.append(gain);innovations.append(innov)
            prevprev,posterior,prevobs=posterior,new_post,obs
        result=torch.stack(corrected,dim=1)
        if diagnostics:
            return result, {'gains':torch.stack(gains,dim=1),
                            'innovations':torch.stack(innovations,dim=1),
                            'alpha':alpha,'eta':eta,'K':K}
        return result

class DeepKoopForecaster(nn.Module):
    """Causal filter front end -> forecast representation -> one-shot Koopman -> direct H x C."""
    def __init__(self,channels,lookback,horizon,forecast_backbone='dlinear',
                 filter_backbone='dlinear',koop_kind='permode',d_model=32,
                 feature_window=16,patch_len=4,num_heads=4,num_layers=1,
                 dim_ff=96,filter_mode='deepkoop',rho_min=.5,rho_max=.95,
                 init_alpha=.2):
        super().__init__()
        self.channels=channels;self.horizon=horizon;self.filter_mode=filter_mode
        self.filter = ObservationDeepKoopFilter(channels,feature_window,d_model,
                           filter_backbone,koop_kind,rho_min,rho_max,patch_len,
                           num_heads,num_layers,dim_ff,init_alpha=init_alpha) if filter_mode=='deepkoop' else None
        self.encoder,_=make_backbone(forecast_backbone,channels,lookback,patch_len,
                                     d_model,num_heads,num_layers,dim_ff)
        self.koop=make_learnable_koopman(koop_kind,d_model,rho_min,rho_max)
        self.norm=nn.LayerNorm(d_model)
        self.head=nn.Sequential(nn.Linear(d_model,d_model),nn.GELU(),
                                nn.Linear(d_model,horizon*channels))
        # Use a direct normalized residual forecast in observation space.
        self.residual=nn.Linear(lookback,horizon)
        nn.init.zeros_(self.residual.weight); nn.init.zeros_(self.residual.bias)
    def forward(self,x,diagnostics=False):
        if self.filter is not None:
            if diagnostics: history, fdiag=self.filter(x,True)
            else: history=self.filter(x)
        else: history=x;fdiag={}
        h=self.norm(self.encoder(history))
        z=h @ self.koop.matrix().T  # one-shot, NOT recursive future rollout
        learned=self.head(z).view(x.shape[0],self.horizon,self.channels)
        skip=self.residual(history.transpose(1,2)).transpose(1,2)
        # Forecast changes relative to last available observation.
        out=x[:,-1:,:]+learned+skip
        return (out,{'filter':fdiag,'history':history}) if diagnostics else out

class Windows(Dataset):
    def __init__(self,series,lookback,horizon,starts):
        self.series=torch.from_numpy(np.asarray(series,dtype=np.float32))
        self.lookback=lookback;self.horizon=horizon;self.starts=np.asarray(starts,dtype=np.int64)
    def __len__(self): return len(self.starts)
    def __getitem__(self,index):
        i=int(self.starts[index]);L=self.lookback;H=self.horizon
        return self.series[i:i+L],self.series[i+L:i+L+H]

def prepare_data(args):
    if args.data:
        path=Path(args.data)
        if path.suffix.lower()=='.npy':
            raw=np.load(path, allow_pickle=False)
        elif path.suffix.lower()=='.npz':
            with np.load(path, allow_pickle=False) as archive:
                key=args.npz_key if args.npz_key in archive else archive.files[0]
                raw=archive[key]
        elif path.suffix.lower()=='.csv':
            df=pd.read_csv(path)
            raw=df.select_dtypes(include=[np.number]).to_numpy()
        else:
            raise ValueError(f'Unsupported input extension: {path.suffix}')
        if raw.ndim!=2:
            raise ValueError(f'Expected one chronological [time, channels] array, received {raw.shape}')
        if args.max_rows>0:
            raw=raw[:args.max_rows]
        if args.features:
            indices=[int(i.strip()) for i in args.features.split(',') if i.strip()]
            if not indices or len(set(indices))!=len(indices) or min(indices)<0 or max(indices)>=raw.shape[1]:
                raise ValueError(f'Invalid feature indices {indices} for {raw.shape[1]} channels')
            raw=raw[:,indices]
            cols=[f'channel_{i}' for i in indices]
        else:
            cols=[f'channel_{i}' for i in range(raw.shape[1])]
        raw=np.asarray(raw,dtype=np.float32)
    elif args.csv:
        df=pd.read_csv(args.csv)
        if args.columns:
            cols=[c.strip() for c in args.columns.split(',') if c.strip()]
        else:
            cols=list(df.select_dtypes(include=[np.number]).columns)
        if not cols: raise ValueError('No numeric columns selected')
        raw=df[cols].to_numpy(dtype=np.float32)
    elif args.npz:
        data=np.load(args.npz)
        key=args.npz_key
        if key not in data: raise ValueError(f'Missing npz array {key}')
        raw=np.asarray(data[key],dtype=np.float32)
        if raw.ndim==3:
            raise ValueError('Expected one chronological [T,C] series; sequence batches [N,T,C] require explicit per-sequence splitting.')
        cols=[f'var_{i}' for i in range(raw.shape[-1])]
    else:
        # Self-contained demo: oscillations, trend, correlated channels, observation noise.
        rng=np.random.default_rng(args.seed)
        t=np.arange(args.demo_points)
        raw=np.stack([np.sin(.034*t)+.35*np.sin(.006*t)+.0005*t,
                      np.cos(.018*t+.4)+.25*np.sin(.063*t)],axis=1).astype(np.float32)
        raw+=rng.normal(0,args.demo_noise,raw.shape).astype(np.float32)
        cols=['demo_a','demo_b']
    if raw.ndim==1: raw=raw[:,None]
    if not np.isfinite(raw).all(): raise ValueError('NaN/Inf detected: clean time series first')
    T,C=raw.shape;L=args.lookback;H=args.horizon
    boundary_train=int(T*args.train_frac);boundary_val=int(T*(args.train_frac+args.val_frac))
    if not (0<args.train_frac<1 and 0<args.val_frac<1 and args.train_frac+args.val_frac<1):
        raise ValueError('train_frac + val_frac must be < 1')
    # Scale on training time region only.
    mu=raw[:boundary_train].mean(axis=0); sd=raw[:boundary_train].std(axis=0)
    sd=np.maximum(sd,1e-6)
    scaled=(raw-mu)/sd
    # Assign samples by their forecast target interval. Validation/test may use
    # preceding historical context, but no sample targets cross split boundaries.
    starts=np.arange(0,T-L-H+1,args.stride)
    target_first=starts+L;target_end=starts+L+H
    tr=starts[target_end<=boundary_train]
    va=starts[(target_first>=boundary_train)&(target_end<=boundary_val)]
    te=starts[target_first>=boundary_val]
    if min(len(tr),len(va),len(te))==0:
        raise ValueError(f'Split too small (train={len(tr)},val={len(va)},test={len(te)}) for lookback={L}, horizon={H}')
    return scaled,raw,mu,sd,cols,(tr,va,te)

def metrics(model,loader,device,mu,sd,save_path=None):
    model.eval();SSE=SAE=COUNT=0; forecasts=[];truth=[]
    mu=np.asarray(mu);sd=np.asarray(sd)
    with torch.no_grad():
        for X,Y in loader:
            P=model(X.to(device)).cpu().numpy()*sd+mu
            A=Y.numpy()*sd+mu
            SSE+=float(np.square(P-A).sum());SAE+=float(np.abs(P-A).sum());COUNT+=A.size
            if save_path is not None: forecasts.append(P);truth.append(A)
    if save_path is not None: np.savez_compressed(save_path,pred=np.concatenate(forecasts),true=np.concatenate(truth))
    return {'mse':SSE/COUNT,'mae':SAE/COUNT,'rmse':(SSE/COUNT)**.5}

def train(args):
    set_seed(args.seed)
    device=torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    scaled,raw,mu,sd,cols,(tr,va,te)=prepare_data(args)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    loaders=[DataLoader(Windows(scaled,args.lookback,args.horizon,starts),batch_size=args.batch_size,
                        shuffle=(i==0),num_workers=0) for i,starts in enumerate((tr,va,te))]
    model=DeepKoopForecaster(len(cols),args.lookback,args.horizon,args.backbone,
        args.filter_backbone,args.koop_kind,args.d_model,args.feature_window,
        args.patch_len,args.num_heads,args.num_layers,args.dim_ff,args.filter_mode,
        args.rho_min,args.rho_max,args.init_alpha).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    best=float('inf');bad=0;history=[]
    mu_t=torch.as_tensor(mu,device=device);sd_t=torch.as_tensor(sd,device=device)
    for epoch in range(1,args.epochs+1):
        model.train();loss_sum=0.;n=0
        for X,Y in loaders[0]:
            X=X.to(device);Y=Y.to(device)
            opt.zero_grad(set_to_none=True)
            P,diag=model(X,True)
            forecast_loss=(P-Y).square().mean()
            penalty=torch.zeros_like(forecast_loss)
            if args.gain_weight and model.filter is not None:
                penalty=penalty+args.gain_weight*diag['filter']['gains'].square().mean()
            if args.eig_weight:
                penalty=penalty+args.eig_weight*((model.koop.eigvals_param()-args.rho_target)**2).mean()
            loss=forecast_loss+penalty
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),args.grad_clip);opt.step()
            loss_sum+=forecast_loss.item()*len(X);n+=len(X)
        # Validation in original scale; never optimize on test split.
        val=metrics(model,loaders[1],device,mu,sd)
        history.append({'epoch':epoch,'train_mse_scaled':loss_sum/n,'val_mse':val['mse'],'val_mae':val['mae']})
        if epoch==1 or epoch%args.log_every==0: print(f'epoch={epoch} train_scaled={loss_sum/n:.6g} val_mse={val["mse"]:.6g}',flush=True)
        if val['mse'] < best-args.min_delta:
            best=val['mse'];bad=0
            torch.save({'model':model.state_dict(),'config':vars(args),'columns':cols,'mu':mu,'sd':sd},out/'best.pt')
        else:
            bad+=1
            if bad>=args.patience:
                print('Early stopping',flush=True);break
    ckpt=torch.load(out/'best.pt',map_location=device,weights_only=False)
    model.load_state_dict(ckpt['model'])
    results={name:metrics(model,loader,device,mu,sd,out/f'{name}_forecasts.npz')
             for name,loader in zip(['train','val','test'],loaders)}
    results.update({'best_val_mse':best,'epochs_run':len(history),'n_windows':list(map(len,(tr,va,te))),
                    'columns':cols,'parameter_count':sum(p.numel() for p in model.parameters()),
                    'spectral_radius_forecaster':float(model.koop.eigvals_param().max().detach().cpu()),
                    'spectral_radius_filter':(float(model.filter.koop.eigvals_param().max().detach().cpu()) if model.filter else None),
                    'alpha':(float(torch.sigmoid(model.filter.alpha_logit).detach().cpu()) if model.filter else None)})
    results.update({'dataset':args.data or args.csv or args.npz or 'demo',
                    'selected_channels':len(cols),'filter_mode':args.filter_mode,
                    'forecast_backbone':args.backbone,'filter_backbone':args.filter_backbone,
                    'koop_kind':args.koop_kind,'horizon':args.horizon,
                    'seed':args.seed})
    (out/'config.json').write_text(json.dumps(vars(args),indent=2))
    (out/'metrics.json').write_text(json.dumps(results,indent=2))
    pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
    (out/'scaler.json').write_text(json.dumps({'columns':cols,'mean':mu.tolist(),'std':sd.tolist()},indent=2))
    print(json.dumps(results,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--data',help='Chronological [T,C] .npy/.npz/.csv; preferred for multichannel experiments')
    p.add_argument('--features',default='',help='Comma-separated zero-based channel indices, e.g. 0,1,2')
    p.add_argument('--max-rows',type=int,default=0,help='Limit rows before the chronological split; 0 means all')
    p.add_argument('--csv');p.add_argument('--columns',help='Comma-separated feature columns; targets are all selected columns')
    p.add_argument('--npz');p.add_argument('--npz-key',default='Y')
    p.add_argument('--demo-points',type=int,default=1200);p.add_argument('--demo-noise',type=float,default=.05)
    p.add_argument('--lookback',type=int,default=64);p.add_argument('--horizon',type=int,default=8)
    p.add_argument('--stride',type=int,default=1)
    p.add_argument('--train-frac',type=float,default=.7);p.add_argument('--val-frac',type=float,default=.15)
    p.add_argument('--backbone',choices=['dlinear','ssm','gatedssm','patchtst','autoformer','informer','itransformer','timesnet'],default='dlinear')
    p.add_argument('--filter-backbone',choices=['dlinear','ssm','gatedssm','patchtst','autoformer','informer','itransformer','timesnet'],default='dlinear')
    p.add_argument('--filter-mode',choices=['deepkoop','none'],default='deepkoop')
    p.add_argument('--koop-kind',default='permode',help='scalar/permode/mlp/lowrank4 etc')
    p.add_argument('--d-model',type=int,default=32);p.add_argument('--feature-window',type=int,default=16)
    p.add_argument('--patch-len',type=int,default=4);p.add_argument('--num-heads',type=int,default=4)
    p.add_argument('--num-layers',type=int,default=1);p.add_argument('--dim-ff',type=int,default=96)
    p.add_argument('--rho-min',type=float,default=.5);p.add_argument('--rho-max',type=float,default=.95)
    p.add_argument('--rho-target',type=float,default=.8);p.add_argument('--init-alpha',type=float,default=.2)
    p.add_argument('--gain-weight',type=float,default=0.);p.add_argument('--eig-weight',type=float,default=0.)
    p.add_argument('--epochs',type=int,default=100);p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--grad-clip',type=float,default=1.);p.add_argument('--patience',type=int,default=15)
    p.add_argument('--min-delta',type=float,default=0.);p.add_argument('--seed',type=int,default=12)
    p.add_argument('--output',default='results/deepkoop_forecasting');p.add_argument('--log-every',type=int,default=5)
    p.add_argument('--cpu',action='store_true');args=p.parse_args()
    if not (0<args.rho_min<args.rho_max<1): p.error('Need 0 < rho-min < rho-max < 1')
    if not (0<args.init_alpha<1): p.error('init-alpha must be in (0,1)')
    if args.d_model%args.num_heads: p.error('d-model must be divisible by num-heads')
    if args.max_rows<0: p.error('--max-rows must be nonnegative')
    if args.data and (args.csv or args.npz): p.error('Provide --data OR --csv/--npz, not both')
    train(args)
if __name__=='__main__':main()
