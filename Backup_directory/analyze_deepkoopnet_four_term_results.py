#!/usr/bin/env python3
"""Publication-oriented analysis of DeepKoopNet identity/unconstrained/permode ablations.

Reads corrected script layout:
 ROOT/<system>/patchtst/seed_<seed>/ablation_summary.csv
 ROOT/<system>/patchtst/seed_<seed>/<variant>/summary.json
 ROOT/<system>/patchtst/seed_<seed>/<variant>/training_history.csv
 ROOT/<system>/patchtst/seed_<seed>/<variant>/best_K_latent.npy

Does not select the best variant using its test performance. Three seeds permit
only descriptive paired comparisons; inferential p-values are intentionally omitted.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

VARIANTS = ('identity', 'unconstrained', 'permode')
SYSTEMS = ('vdp', 'duffing', 'lorenz')
SEEDS = (12, 122, 1254)
METRICS = ('test_mse', 'test_mae', 'test_physical_mse', 'test_physical_mae',
           'train_mse', 'val_mse', 'best_val_mse')


def fmt(x):
    if pd.isna(x):
        return 'NA'
    return f'{x:.4e}'


def fmt_sd(mean, sd, n):
    return f'{fmt(mean)} ± {fmt(sd) if n > 1 else "NA"}'


def safe_read_json(path):
    try:
        with path.open() as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        warnings.warn(f'Cannot read {path}: {e}')
        return None


def gather(root):
    files = sorted(root.rglob('ablation_summary.csv'))
    if not files:
        files = sorted(root.rglob('summary.json'))
        if not files:
            raise SystemExit(f'No ablation_summary.csv or summary.json found beneath {root}')
        chunks = []
        for path in files:
            obj = safe_read_json(path)
            if isinstance(obj, dict):
                chunks.append(pd.DataFrame([obj]))
    else:
        chunks = []
        for path in files:
            try:
                df = pd.read_csv(path)
            except Exception as e:
                warnings.warn(f'Unreadable {path}: {e}')
                continue
            df['source_csv'] = str(path)
            chunks.append(df)
    if not chunks:
        raise SystemExit('No valid result files found.')
    df = pd.concat(chunks, ignore_index=True)
    for field in ('system', 'backbone', 'variant', 'seed'):
        if field not in df.columns:
            raise SystemExit(f'Required field {field!r} is missing. Columns: {df.columns.tolist()}')
    df['variant'] = df['variant'].astype(str).str.strip().str.lower()
    df['system'] = df['system'].astype(str).str.strip().str.lower()
    df['backbone'] = df['backbone'].astype(str).str.strip().str.lower()
    df['seed'] = pd.to_numeric(df['seed'], errors='coerce')
    for col in METRICS + ('parameters', 'best_epoch', 'spectral_radius', 'operator_norm'):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    key = ['system', 'backbone', 'seed', 'variant']
    dup = df.duplicated(key, keep=False)
    if dup.any():
        print('WARNING: duplicate run keys were found; keeping the last record:')
        print(df.loc[dup, key].to_string(index=False))
        df = df.drop_duplicates(key, keep='last')
    return df.sort_values(key).reset_index(drop=True)


def expected_grid(df, systems, seeds, backbone):
    present = set(tuple(row) for row in df[['system', 'backbone', 'seed', 'variant']].itertuples(index=False, name=None))
    rows = []
    for system in systems:
        for seed in seeds:
            for variant in VARIANTS:
                rows.append({'system':system, 'backbone':backbone, 'seed':seed,
                             'variant':variant,
                             'status':'found' if (system, backbone, seed, variant) in present else 'MISSING'})
    return pd.DataFrame(rows)


def summaries(df, metrics):
    records=[]
    groupcols=['system','backbone','variant']
    for keys, group in df.groupby(groupcols, sort=True):
        out=dict(zip(groupcols,keys))
        out['n_seeds']=int(group['seed'].nunique())
        out['seeds']=','.join(str(int(x)) for x in sorted(group['seed'].dropna().unique()))
        for metric in metrics:
            if metric not in group: continue
            arr = group[metric].dropna().to_numpy(dtype=float)
            out[metric+'_mean']=float(np.mean(arr)) if len(arr) else np.nan
            out[metric+'_std']=float(np.std(arr,ddof=1)) if len(arr)>1 else np.nan
        for metric in ('parameters','best_epoch','spectral_radius','operator_norm'):
            if metric in group:
                out[metric+'_mean']=group[metric].mean()
                out[metric+'_std']=group[metric].std(ddof=1)
        records.append(out)
    return pd.DataFrame(records)


def pairwise(df, metric, baseline='identity'):
    if metric not in df:
        return pd.DataFrame(), pd.DataFrame()
    pivot = df.pivot_table(index=['system','backbone','seed'], columns='variant',values=metric,aggfunc='first')
    detail=[]; result=[]
    for competitor in VARIANTS:
        if competitor == baseline or competitor not in pivot.columns or baseline not in pivot.columns:
            continue
        pairs = pivot[[baseline,competitor]].dropna()
        for (system, backbone), g in pairs.groupby(level=['system','backbone']):
            b=g[baseline].to_numpy(float); v=g[competitor].to_numpy(float)
            # Positive means the competitor improves over identity.
            improvement=np.where(b!=0, 100*(b-v)/b, np.nan)
            for (sys_,back_,seed), bi, vi, imp in zip(g.index,b,v,improvement):
                detail.append(dict(system=sys_,backbone=back_,seed=seed,
                                   metric=metric,baseline=baseline,comparison=competitor,
                                   baseline_value=bi,comparison_value=vi,improvement_pct=imp))
            result.append(dict(system=system,backbone=backbone,metric=metric,
                               baseline=baseline,comparison=competitor,n_pairs=len(g),
                               wins=int(np.sum(v<b)),ties=int(np.sum(v==b)),losses=int(np.sum(v>b)),
                               baseline_mean=float(np.mean(b)),comparison_mean=float(np.mean(v)),
                               mean_pairwise_improvement_pct=float(np.nanmean(improvement)),
                               median_pairwise_improvement_pct=float(np.nanmedian(improvement)),
                               improvement_from_mean_pct=100*(np.mean(b)-np.mean(v))/np.mean(b) if np.mean(b) else np.nan))
    return pd.DataFrame(detail),pd.DataFrame(result)


def matrix_diagnostics(root, df):
    out=[]
    for row in df.itertuples(index=False):
        folder=root/str(row.system)/str(row.backbone)/f'seed_{int(row.seed)}'/str(row.variant)
        file=folder/'best_K_latent.npy'
        if not file.exists(): continue
        try:
            K=np.load(file,allow_pickle=False)
            if K.ndim!=2 or K.shape[0]!=K.shape[1]: continue
            eig=np.linalg.eigvals(K)
            sing=np.linalg.svd(K,compute_uv=False)
            off=K-np.diag(np.diag(K))
            out.append(dict(system=row.system, backbone=row.backbone,seed=int(row.seed),variant=row.variant,
                            latent_dim=K.shape[0],spectral_radius=float(np.max(np.abs(eig))),
                            spectral_norm=float(np.max(sing)),frobenius_norm=float(np.linalg.norm(K,'fro')),
                            offdiag_fraction=float(np.linalg.norm(off,'fro')/(np.linalg.norm(K,'fro')+1e-15)),
                            singular_value_spread=float(np.max(sing)-np.min(sing)),
                            min_singular=float(np.min(sing)),max_singular=float(np.max(sing)),
                            condition_number=float(np.linalg.cond(K))))
        except Exception as exc:
            warnings.warn(f'Cannot analyze {file}: {exc}')
    return pd.DataFrame(out)


def plot_per_system(df,out,metric):
    if metric not in df: return
    for system,g in df.groupby('system'):
        fig,ax=plt.subplots(figsize=(7,4.5))
        for variant in VARIANTS:
            s=g[g.variant==variant].sort_values('seed')
            if s.empty:continue
            ax.scatter(s['seed'].astype(str),s[metric],label=variant,s=55)
            ax.plot(s['seed'].astype(str),s[metric],alpha=.5)
        ax.set_title(f'{system.upper()} | {metric} (each seed)')
        ax.set_xlabel('Seed');ax.set_ylabel(metric)
        ax.grid(alpha=.3);ax.legend()
        fig.tight_layout();fig.savefig(out/f'{system}_{metric}_by_seed.png',dpi=180);plt.close(fig)


def plot_learning_curves(root,df,out):
    for system in sorted(df.system.unique()):
        for seed in sorted(df.loc[df.system==system,'seed'].dropna().unique()):
            fig,ax=plt.subplots(figsize=(8,4.5)); plotted=False
            for variant in VARIANTS:
                p=root/system/'patchtst'/f'seed_{int(seed)}'/variant/'training_history.csv'
                if not p.exists():continue
                try:
                    d=pd.read_csv(p)
                    if {'epoch','val_mse'}.issubset(d.columns):
                        ax.plot(d.epoch,d.val_mse,label=variant);plotted=True
                except Exception as exc: warnings.warn(f'{p}: {exc}')
            if plotted:
                ax.set_xlabel('Epoch');ax.set_ylabel('Validation MSE')
                ax.set_title(f'{system.upper()} seed={int(seed)} | validation curves')
                ax.set_yscale('log');ax.grid(alpha=.3);ax.legend();fig.tight_layout()
                fig.savefig(out/f'{system}_seed_{int(seed)}_validation.png',dpi=180)
            plt.close(fig)


def make_report(df,agg,pair_summary,checks,out,metric,diag):
    lines=['# DeepKoopNet Koopman Ablation Results','',
           '**Protocol:** paired seeds; the identity model is the reference. Positive improvement means lower error than identity. '
           'Run selection is based on validation MSE (per the corrected training script); statistical significance is not inferred from three seeds.','',
           '**Important design caveat:** the corrected Python script uses `isinstance(model, DeepKoopNet)` inside `compute_loss`. '
           'Consequently, if all variants instantiate `DeepKoopNet` as in the supplied code, the four-term loss is applied to identity, unconstrained and permode, '
           'despite the different wording in the shell-script comment. Verify the exact Python file used on HPC.','',
           '## Completeness','',f"{(checks.status=='found').sum()}/{len(checks)} expected system/seed/variant results found.",'']
    missing=checks[checks.status=='MISSING']
    if len(missing):
        lines+=['Missing:']+[f"- {x.system}, seed={x.seed}, {x.variant}" for x in missing.itertuples()]
    lines+=['','## Test performance by system (mean ± sample SD over seeds)','',
            '| System | Variant | N seeds | '+metric+' |','|---|---|---:|---:|']
    for x in agg.itertuples(index=False):
        m=getattr(x,metric+'_mean',np.nan);s=getattr(x,metric+'_std',np.nan)
        lines.append(f'| {x.system} | {x.variant} | {x.n_seeds} | {fmt_sd(m,s,x.n_seeds)} |')
    lines+=['','## Matched comparisons against identity','',
            '| System | Comparison | Pairs | Wins/ties/losses | Mean paired improvement (%) | Improvement of group means (%) |',
            '|---|---|---:|---:|---:|---:|']
    for x in pair_summary.itertuples(index=False):
        lines.append(f'| {x.system} | {x.comparison} | {x.n_pairs} | {x.wins}/{x.ties}/{x.losses} | '
                     f'{x.mean_pairwise_improvement_pct:+.2f} | {x.improvement_from_mean_pct:+.2f} |')
    lines+=['','**Interpretation:** these are descriptive results with only three matched random seeds, not evidence of statistical significance. '
            'A favorable test MSE after retrospectively choosing the best variant must not be treated as an unbiased model-selection result.','']
    if len(diag):
        lines+=['## Operator diagnostics','',
                'The CSV `koopman_matrix_diagnostics.csv` reports spectral radius, operator norm, off-diagonal coupling ratio and singular-value spread. '
                'For general nonsymmetric ODO operators, singular values are not necessarily eigenvalues.','']
    (out/'analysis_report.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('koopman_ablation_four_term_loss'))
    p.add_argument('--out',type=Path,default=None)
    p.add_argument('--backbone',default='patchtst')
    p.add_argument('--systems',nargs='+',default=list(SYSTEMS))
    p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS))
    p.add_argument('--metric',default='test_mse',choices=METRICS)
    p.add_argument('--no-plots',action='store_true')
    a=p.parse_args()
    root=a.root.expanduser().resolve()
    out=(a.out or root/'analysis').expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)
    df=gather(root)
    df=df[(df.backbone==a.backbone)&df.system.isin(a.systems)&df.seed.isin(a.seeds)&df.variant.isin(VARIANTS)].copy()
    if df.empty: raise SystemExit('No matching runs after filtering systems/backbone/seeds/variants.')
    df.to_csv(out/'all_runs.csv',index=False)
    checks=expected_grid(df,a.systems,a.seeds,a.backbone)
    checks.to_csv(out/'expected_run_check.csv',index=False)
    agg=summaries(df,METRICS)
    agg.to_csv(out/'summary_mean_std.csv',index=False)
    pair_details=[];pair_summaries=[]
    for m in ('test_mse','test_mae','test_physical_mse'):
        d,s=pairwise(df,m)
        if len(d): pair_details.append(d)
        if len(s): pair_summaries.append(s)
    pairs=pd.concat(pair_details,ignore_index=True) if pair_details else pd.DataFrame()
    ps=pd.concat(pair_summaries,ignore_index=True) if pair_summaries else pd.DataFrame()
    pairs.to_csv(out/'paired_seed_details.csv',index=False)
    ps.to_csv(out/'paired_comparison_summary.csv',index=False)
    matrix=matrix_diagnostics(root,df)
    matrix.to_csv(out/'koopman_matrix_diagnostics.csv',index=False)
    if not a.no_plots:
        plot_per_system(df,out,a.metric)
        plot_learning_curves(root,df,out)
    make_report(df,agg,ps[ps.metric==a.metric] if len(ps) else ps,checks,out,a.metric,matrix)
    print(f'Loaded {len(df)} variants from {df[["system","seed"]].drop_duplicates().shape[0]} system-seed tasks.')
    print(f'Completeness: {(checks.status=="found").sum()}/{len(checks)}')
    if a.metric+'_mean' in agg: print(agg[['system','variant','n_seeds',a.metric+'_mean',a.metric+'_std']].to_string(index=False))
    if len(ps): print('\nPAIRED '+a.metric+' (positive improvement = better):\n'+ps[ps.metric==a.metric].to_string(index=False))
    print(f'\nSaved results to: {out}')

if __name__=='__main__':
    main()
