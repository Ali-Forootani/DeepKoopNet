#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Publication tables for DeepKoopNet configurations versus GRU-KalmanNet.

Input: gru_vs_deepkoopnet_publication_summary_mean_std.csv
Outputs: detailed CSVs for 5 systems x 7 backbones x 4 Koopman kinds,
         plus one GRU baseline per system; rankings and projections.

This script does NOT rerun experiments or recompute statistical tests.
The best configurations are selected retrospectively using test MSE.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

SYSTEMS = ['linear', 'pendulum', 'vdp', 'duffing', 'lorenz']
BACKBONES = ['dlinear', 'gatedssm', 'patchtst', 'autoformer', 'informer', 'itransformer', 'timesnet']
KOOPS = ['scalar', 'permode', 'mlp', 'lowrank4']
SYSTEM_LATEX = dict(zip(SYSTEMS, ['Linear', 'Pendulum', 'Van der Pol', 'Duffing', 'Lorenz']))
BACKBONE_LATEX = {b: '\\' + b for b in BACKBONES}
KOOP_LATEX = {k: r'\texttt{' + k + '}' for k in KOOPS}

KOOP_LATEX = {
    "scalar":    r"\texttt{scalar}",
    "permode":   r"\texttt{permode}",
    "mlp":       r"\texttt{mlp}",
    "lowrank4":  r"\texttt{lowrank}",
}



BACKBONE_LATEX = {
    "dlinear":       r"\dlinear",
    "gatedssm":      r"\gatedssm",
    "patchtst":      r"\patchtst",
    "autoformer":    r"\autoformer",
    "informer":      r"\informer",
    "itransformer":  r"\itransformer",
    "timesnet":      r"\timesnet",
}

KOOP_LATEX = {
    "scalar":    r"\texttt{scalar}",
    "permode":   r"\texttt{permode}",
    "mlp":       r"\texttt{mlp}",
    "lowrank4":  r"\texttt{lowrank}",
}

SYSTEM_LATEX = {
    "linear":    r"Linear",
    "pendulum":  r"Pendulum",
    "vdp":       r"Van der Pol",
    "duffing":   r"Duffing",
    "lorenz":    r"Lorenz",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=Path('.'))
    parser.add_argument('--input-csv', default='gru_vs_deepkoopnet_publication_summary_mean_std.csv')
    parser.add_argument('--output-dir', type=Path, default=Path('reduced_gru_vs_deepkoopnet_tables'))
    return parser.parse_args()


def as_number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def get_metric(frame, metric, part):
    # Prefer exact numeric columns; fall back to combined mean ± std representation.
    numeric = pd.to_numeric(frame.get(f'{metric}_{part}', pd.Series(np.nan, index=frame.index)), errors='coerce')
    combined = frame.get(f'{metric}_mean_pm_std', pd.Series(np.nan, index=frame.index))
    pieces = combined.astype(str).str.replace('+/-', '±', regex=False).str.split('±')
    offset = 0 if part == 'mean' else 1
    fallback = pieces.map(lambda p: as_number(p[offset].strip()) if len(p) > offset else np.nan)
    return numeric.fillna(fallback)


def load_data(path):
    df = pd.read_csv(path)
    for col in ['system', 'method']:
        if col not in df:
            raise ValueError(f'Missing required column: {col}; available: {list(df.columns)}')
        df[col] = df[col].astype(str).str.strip().str.lower()
    if 'model_type' not in df:
        df['model_type'] = ''
    df['is_gru'] = (df['model_type'].astype(str).str.lower().str.strip().eq('gru')
                    | df['method'].str.startswith('gru_') | df['method'].eq('gru'))
    df['backbone'] = df.get('backbone', pd.Series('', index=df.index)).fillna('').astype(str).str.lower().str.strip()
    df['koop_kind'] = df.get('koop_kind', pd.Series('', index=df.index)).fillna('').astype(str).str.lower().str.strip()
    parts = df['method'].str.split('__', n=1, expand=True)
    if 1 in parts:
        missing_bb = df['backbone'].isin(['', 'nan', 'none'])
        missing_koop = df['koop_kind'].isin(['', 'nan', 'none'])
        df.loc[missing_bb & ~df['is_gru'], 'backbone'] = parts.loc[missing_bb & ~df['is_gru'], 0]
        df.loc[missing_koop & ~df['is_gru'], 'koop_kind'] = parts.loc[missing_koop & ~df['is_gru'], 1]
    for metric in ['final_test_mse', 'final_test_mae', 'final_spectral_radius_eig']:
        for part in ['mean', 'std']:
            df[f'{metric}_{part}'] = get_metric(df, metric, part)
    if not df['final_test_mse_mean'].notna().any():
        raise ValueError('No valid final_test_mse_mean values found.')
    unknown = df.loc[~df['is_gru'] & (~df['backbone'].isin(BACKBONES) | ~df['koop_kind'].isin(KOOPS)),
                     ['system', 'method', 'backbone', 'koop_kind']]
    if len(unknown):
        raise ValueError(f'Unrecognized DeepKoopNet configurations:\n{unknown.to_string(index=False)}')
    if df.duplicated(['system', 'method']).any():
        raise ValueError('Repeated system/method entries in publication summary: expected aggregated seed rows.')
    for system in SYSTEMS:
        n = df.loc[(df.system == system) & df.is_gru].shape[0]
        if n != 1:
            raise ValueError(f'{system}: expected exactly one GRU row, found {n}')
    return df


def add_comparison(df):
    df = df.copy()
    baseline = (df[df.is_gru].set_index('system')
                [['final_test_mse_mean', 'final_test_mse_std', 'final_test_mae_mean', 'final_test_mae_std']]
                .rename(columns=lambda c: 'gru_' + c))
    df = df.join(baseline, on='system', validate='many_to_one')
    df['improvement_percent_from_mean_mse'] = np.where(
        df['gru_final_test_mse_mean'] > 0,
        100 * (df['gru_final_test_mse_mean'] - df['final_test_mse_mean']) / df['gru_final_test_mse_mean'], np.nan)
    # Within-system ranking of DeepKoopNet only, consistent with original scripts.
    df['configuration_rank'] = np.nan
    mask = ~df.is_gru
    df.loc[mask, 'configuration_rank'] = df.loc[mask].groupby('system')['final_test_mse_mean'].rank(
        method='average', ascending=True)
    df['system_latex'] = df.system.map(SYSTEM_LATEX).fillna(df.system)
    df['backbone_latex'] = df.backbone.map(BACKBONE_LATEX).fillna('GRU-KalmanNet')
    df['koop_kind_latex'] = df.koop_kind.map(KOOP_LATEX).fillna('--')
    df['configuration_latex'] = np.where(df.is_gru, 'GRU-KalmanNet',
                                          df.backbone_latex + ' / ' + df.koop_kind_latex)
    df['_system_order'] = pd.Categorical(df.system, categories=SYSTEMS, ordered=True)
    df['_backbone_order'] = pd.Categorical(df.backbone, categories=BACKBONES, ordered=True)
    df['_koop_order'] = pd.Categorical(df.koop_kind, categories=KOOPS, ordered=True)
    return df.sort_values(['_system_order', 'is_gru', '_backbone_order', '_koop_order'],
                          ascending=[True, False, True, True]).drop(columns=['_system_order', '_backbone_order', '_koop_order'])


def save_projections(deep, out):
    # The GRU is a single reference baseline; it has no backbone/Koopman variants.
    for family, feature, labels, order, group_name, mean_name in [
        ('backbone', 'backbone', BACKBONE_LATEX, BACKBONES, 'koop', 'mean_mse_over_koop'),
        ('koopman', 'koop_kind', KOOP_LATEX, KOOPS, 'backbones', 'mean_mse_over_backbones'),
    ]:
        projection = (deep.groupby(['system', 'system_latex', feature], as_index=False)
                      .agg(**{mean_name: ('final_test_mse_mean', 'mean'),
                              'median_mse': ('final_test_mse_mean', 'median'),
                              'std_mse': ('final_test_mse_mean', 'std'),
                              'average_rank': ('configuration_rank', 'mean'),
                              'best_rank': ('configuration_rank', 'min'),
                              'worst_rank': ('configuration_rank', 'max'),
                              'mean_improvement_percent_vs_gru': ('improvement_percent_from_mean_mse', 'mean'),
                              'n_variants': (feature, 'size')}))
        projection[feature + '_latex'] = projection[feature].map(labels)
        projection = projection.sort_values(['system', 'average_rank'])
        projection.to_csv(out / f'{family}_projection_long.csv', index=False)
        for suffix, val, fmt in [('rank', 'average_rank', '%.3f'),
                                  ('mse', mean_name, '%.6e'),
                                  ('improvement', 'mean_improvement_percent_vs_gru', '%.3f')]:
            wide = projection.pivot(index='system', columns=feature, values=val)
            wide = wide.reindex(index=SYSTEMS, columns=order)
            wide.index = [SYSTEM_LATEX[s] for s in wide.index]
            wide.index.name = 'system_latex'
            wide.columns = [labels[c] for c in wide.columns]
            wide.reset_index().to_csv(out / f'{family}_projection_{suffix}_wide.csv', index=False, float_format=fmt)
    for suffix, val, fmt in [('rank', 'configuration_rank', '%.3f'),
                              ('mse', 'final_test_mse_mean', '%.6e'),
                              ('improvement', 'improvement_percent_from_mean_mse', '%.3f')]:
        deep = deep.copy()
        deep['interaction'] = deep.backbone + '__' + deep.koop_kind
        wide = deep.pivot(index='system', columns='interaction', values=val)
        order = [f'{b}__{k}' for b in BACKBONES for k in KOOPS]
        wide = wide.reindex(index=SYSTEMS, columns=order)
        wide.index = [SYSTEM_LATEX[s] for s in wide.index]
        wide.index.name = 'system_latex'
        wide.columns = [f'{BACKBONE_LATEX[b]}--{KOOP_LATEX[k]}' for b in BACKBONES for k in KOOPS]
        wide.reset_index().to_csv(out / f'interaction_{suffix}_wide.csv', index=False, float_format=fmt)


def sci(x, sig=3):
    if pd.isna(x):
        return r'\mathrm{--}'
    mantissa, exponent = f'{float(x):.{sig-1}e}'.split('e')
    return f'{mantissa}\\times 10^{{{int(exponent)}}}'


def mean_std_latex(m, sd):
    if pd.isna(m):
        return r'$\mathrm{--}$'
    if pd.isna(sd):
        return f'${sci(m)}$'
    return f'${sci(m)}\\pm {sci(sd)}$'


def save_ieee(df, out):
    # Exactly 9 fields, NO HEADER, compatible with csvsimple head=false.
    # System, Backbone, Koopman, DeepKoopNet MSE, DeepKoopNet MAE,
    # GRU MSE, improvement %, spectral radius, DeepKoopNet rank.
    # GRU baseline rows are stored separately; each DeepKoopNet row repeats its GRU reference.
    deep = df[~df.is_gru]
    table = pd.DataFrame({
        'system': deep.system_latex,
        'backbone': deep.backbone_latex,
        'koopman': deep.koop_kind_latex,
        'deep_mse': [mean_std_latex(m, s) for m, s in zip(deep.final_test_mse_mean, deep.final_test_mse_std)],
        'deep_mae': [mean_std_latex(m, s) for m, s in zip(deep.final_test_mae_mean, deep.final_test_mae_std)],
        'gru_mse': [mean_std_latex(m, s) for m, s in zip(deep.gru_final_test_mse_mean, deep.gru_final_test_mse_std)],
        'improvement_percent': deep.improvement_percent_from_mean_mse.map(lambda v: '--' if pd.isna(v) else f'{v:+.2f}'),
        'spectral_radius': deep.final_spectral_radius_eig_mean.map(lambda v: '--' if pd.isna(v) else f'{v:.3f}'),
        'rank': deep.configuration_rank.map(lambda v: '--' if pd.isna(v) else f'{v:g}'),
    })
    table.to_csv(out / 'gru_vs_deepkoopnet_publication_summary_latex_ready.csv', index=False, header=False)
    # Separate baseline table: 5 rows, NO HEADER: system, MSE, MAE
    gru = df[df.is_gru]
    pd.DataFrame({'system': gru.system_latex,
                  'mse': [mean_std_latex(m, s) for m, s in zip(gru.final_test_mse_mean, gru.final_test_mse_std)],
                  'mae': [mean_std_latex(m, s) for m, s in zip(gru.final_test_mae_mean, gru.final_test_mae_std)]}
                ).to_csv(out / 'gru_baseline_latex_ready.csv', header=False, index=False)


def run(input_dir, input_csv, output_dir, ieee=True):
    path = input_dir / input_csv
    if not path.exists():
        raise FileNotFoundError(f'Missing analyzer output: {path.resolve()}')
    out = output_dir
    out.mkdir(parents=True, exist_ok=True)
    df = add_comparison(load_data(path))
    deep = df[~df.is_gru].copy()
    expected = len(SYSTEMS) * len(BACKBONES) * len(KOOPS)
    if len(deep) != expected:
        print(f'WARNING: {len(deep)} DeepKoopNet configurations; expected {expected}.')
    if ieee:
        save_ieee(df, out)
    else:
        df.to_csv(out / 'gru_vs_deepkoopnet_publication_summary_latex_ready.csv', index=False)
        df[df.is_gru].to_csv(out / 'gru_baseline_by_system.csv', index=False)
    best = deep.loc[deep.groupby('system')['final_test_mse_mean'].idxmin()]
    cols = ['system', 'system_latex', 'method', 'backbone', 'backbone_latex', 'koop_kind', 'koop_kind_latex',
            'final_test_mse_mean', 'final_test_mse_std', 'gru_final_test_mse_mean', 'gru_final_test_mse_std',
            'improvement_percent_from_mean_mse', 'configuration_rank']
    best[cols].to_csv(out / 'best_configuration_by_system.csv', index=False)
    save_projections(deep, out)
    print(f'Loaded {len(deep)} DeepKoopNet configuration rows and {len(df[df.is_gru])} GRU baselines.')
    print('Publication mode:', 'IEEE (headerless, 9 columns)' if ieee else 'detailed (headered)')
    print('Files written to:', out.resolve())
    print(best[['system', 'method', 'final_test_mse_mean', 'improvement_percent_from_mean_mse']].to_string(index=False))


def main():
    args = parse_args()
    run(args.input_dir, args.input_csv, args.output_dir)


if __name__ == '__main__':
    main()
