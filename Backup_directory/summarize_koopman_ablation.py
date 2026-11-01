#!/usr/bin/env python3
"""Aggregate completed Koopman ablations into mean±std, excluding missing runs."""
import argparse
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='results/koopman_ablation')
    a=p.parse_args()
    root=Path(a.root)
    files=sorted(root.glob('*/**/seed_*/ablation_summary.csv'))
    if not files:
        raise SystemExit(f'No ablation_summary.csv files found below {root}')
    data=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    data.to_csv(root/'all_ablation_runs.csv',index=False)
    agg=data.groupby(['system','backbone','variant'],as_index=False).agg(
        seeds=('seed','nunique'),
        mse_mean=('test_mse','mean'),
        mse_std=('test_mse','std'),
        mae_mean=('test_mae','mean'),
        mae_std=('test_mae','std'),
        physical_mse_mean=('test_physical_mse','mean'),
        physical_mse_std=('test_physical_mse','std'),
        params=('parameters','first'),
    )
    baseline=agg.loc[agg.variant=='identity', ['system','backbone','mse_mean']].rename(columns={'mse_mean':'identity_mse_mean'})
    agg=agg.merge(baseline,on=['system','backbone'],how='left')
    agg['improvement_vs_identity_pct']=100*(agg.identity_mse_mean-agg.mse_mean)/agg.identity_mse_mean
    agg.to_csv(root/'publication_ablation_summary.csv',index=False)
    print(agg.to_string(index=False))
    print('\nSaved:',root/'publication_ablation_summary.csv')
if __name__=='__main__':
    main()
