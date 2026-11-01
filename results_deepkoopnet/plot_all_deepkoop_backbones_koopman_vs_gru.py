#!/usr/bin/env python3
"""Plot saved DeepKoopNet and GRU-KalmanNet test trajectories (no retraining)."""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path('/home/forootani/Documents/Koopformer/DeepKoopNet/results_deepkoopnet')
DEEP_ROOT = BASE_DIR / 'deepkoopnet_ablation_sing_cont'
GRU_ROOT = BASE_DIR / 'deepkoopnet_gru_consistent'
OUTPUT_ROOT = BASE_DIR / 'trajectory_figures'

SYSTEMS = ('linear', 'pendulum', 'vdp', 'duffing', 'lorenz')
LABELS = {
    'linear': ('position 1', 'position 2', 'velocity 1', 'velocity 2'),
    'pendulum': ('angle θ', 'angular velocity ω'),
    'vdp': ('position x', 'velocity v'),
    'duffing': ('position x', 'velocity v'),
    'lorenz': ('x', 'y', 'z'),
}
COLORS = {'truth': 'black', 'deep': 'tab:blue', 'gru': 'tab:orange', 'obs': '0.65'}


def load_run(path):
    with np.load(path / 'test_predictions.npz') as dat:
        data = {k: dat[k].astype(float) for k in ('X_true', 'X_pred', 'Y_obs')}
    scaler_path = path / 'minmax_scaler.npz'
    if scaler_path.is_file():
        with np.load(scaler_path) as sc:
            for k, lo, hi in [('X_true', 'X_min', 'X_max'),
                              ('X_pred', 'X_min', 'X_max'),
                              ('Y_obs', 'Y_min', 'Y_max')]:
                if lo in sc and hi in sc:
                    data[k] = .5 * (data[k] + 1) * (sc[hi] - sc[lo]) + sc[lo]
    return data


def run_seed(run):
    cfg = run / 'config.json'
    if cfg.exists():
        try:
            return int(json.loads(cfg.read_text())['seed'])
        except (KeyError, TypeError, ValueError):
            pass
    m = re.search(r'_seed_(\d+)', run.name)
    return int(m.group(1)) if m else None


def score(run):
    """Saved predictions use final model weights, so rank by final_test MSE."""
    p = run / 'final_summary.json'
    if p.exists():
        try:
            return float(json.loads(p.read_text())['final_test']['mse'])
        except (ValueError, KeyError, TypeError):
            pass
    with np.load(run / 'test_predictions.npz') as dat:
        return float(np.mean((dat['X_pred'] - dat['X_true']) ** 2))


def find_runs(root, system, seed, prefix):
    folder = root / system
    if not folder.is_dir():
        return []
    runs = []
    for pred in folder.rglob('test_predictions.npz'):
        run = pred.parent
        if ((prefix == 'deep' and run.name.startswith('backbone_')) or
            (prefix == 'gru' and run.name.startswith('model_gru_'))) and run_seed(run) == seed:
            runs.append(run)
    return sorted(runs, key=score)


def plot_states(system, t, truth, deep, gru, obs, dest, dpi):
    dim = truth.shape[-1]
    fig, axes = plt.subplots(dim, 1, figsize=(11, 2.6 * dim + 1.0), sharex=True,
                             squeeze=False, constrained_layout=True)
    for j, ax in enumerate(axes[:, 0]):
        ax.plot(t, truth[:, j], color=COLORS['truth'], lw=1.9, label='Ground truth')
        ax.plot(t, deep[:, j], color=COLORS['deep'], lw=1.35, label='DeepKoopNet')
        ax.plot(t, gru[:, j], color=COLORS['gru'], lw=1.35, ls='--', label='GRU-KalmanNet')
        if j < obs.shape[-1]:
            ax.plot(t[::4], obs[::4, j], '.', ms=2.1, alpha=.45,
                    color=COLORS['obs'], label='Noisy observation')
        ax.set_ylabel(LABELS[system][j]); ax.grid(alpha=.2)
        if j == 0:
            ax.legend(loc='best', ncol=2, fontsize=9)
    axes[-1, 0].set_xlabel('Time')
    fig.suptitle(f'{system.upper()} — test state estimates', fontweight='bold')
    fig.savefig(dest / 'state_trajectories.png', dpi=dpi)
    fig.savefig(dest / 'state_trajectories.pdf')
    plt.close(fig)


def plot_phase(system, truth, deep, gru, dest, dpi):
    if truth.shape[1] < 2:
        return
    fig, ax = plt.subplots(figsize=(7.5, 6.3), constrained_layout=True)
    for a, lbl, clr, style in [(truth, 'Ground truth', 'truth', '-'),
                                (deep, 'DeepKoopNet', 'deep', '-'),
                                (gru, 'GRU-KalmanNet', 'gru', '--')]:
        ax.plot(a[:, 0], a[:, 1], style, color=COLORS[clr], lw=1.4, label=lbl)
    ax.set_xlabel(LABELS[system][0]); ax.set_ylabel(LABELS[system][1]);
    ax.set_title(f'{system.upper()} — phase portrait')
    ax.grid(alpha=.2); ax.legend()
    fig.savefig(dest / 'phase_portrait.png', dpi=dpi)
    fig.savefig(dest / 'phase_portrait.pdf')
    plt.close(fig)


def plot_errors(system, t, truth, deep, gru, dest, dpi):
    e_deep = np.linalg.norm(deep - truth, axis=-1)
    e_gru = np.linalg.norm(gru - truth, axis=-1)
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    ax.plot(t, e_deep, color=COLORS['deep'], label=f'DeepKoopNet (MSE={np.mean((deep-truth)**2):.3g})')
    ax.plot(t, e_gru, color=COLORS['gru'], ls='--', label=f'GRU-KalmanNet (MSE={np.mean((gru-truth)**2):.3g})')
    ax.set(xlabel='Time', ylabel='State error L2 norm', title=f'{system.upper()} — estimation errors')
    ax.grid(alpha=.2); ax.legend()
    fig.savefig(dest / 'estimation_errors.png', dpi=dpi)
    fig.savefig(dest / 'estimation_errors.pdf')
    plt.close(fig)


def plot_lorenz_3d(truth, deep, gru, dest, dpi):
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    for data, label, clr, sty in [(truth, 'Ground truth', 'truth', '-'),
                                   (deep, 'DeepKoopNet', 'deep', '-'),
                                   (gru, 'GRU-KalmanNet', 'gru', '--')]:
        ax.plot(data[:, 0], data[:, 1], data[:, 2], sty,
                color=COLORS[clr], lw=1.0, label=label)
    ax.set(xlabel='x', ylabel='y', zlabel='z', title='Lorenz — 3D state trajectory')
    ax.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(dest / 'lorenz_3d.png', dpi=dpi)
    fig.savefig(dest / 'lorenz_3d.pdf')
    plt.close(fig)


def model_identity(run):
    """Identify the actual backbone and Koopman family from saved metadata."""
    for name in ('config.json', 'final_summary.json'):
        path = run / name
        if path.exists():
            try:
                cfg = json.loads(path.read_text())
                b = cfg.get('backbone')
                k = cfg.get('koop_kind')
                if b and k:
                    return str(b), str(k)
            except (ValueError, OSError):
                pass
    match = re.search(r'backbone_(.+?)_koop_(.+?)_seed_\d+', run.name)
    if match:
        return match.group(1), match.group(2)
    return 'unknown', 'unknown'


def main():
    # Hardcoded input/output directories: no CLI arguments needed in Spyder.
    deep_root = DEEP_ROOT
    gru_root = GRU_ROOT
    output_root = OUTPUT_ROOT / 'all_backbones_all_koopman'
    seeds = (12, 122, 1254)
    trajectory = 1
    dt = 0.02
    dpi = 220

    print(f'[INFO] DeepKoopNet: {deep_root}')
    print(f'[INFO] GRU-KalmanNet: {gru_root}')
    print(f'[INFO] Figures: {output_root}')
    rows = []
    plotted = 0
    for system in SYSTEMS:
        for seed in seeds:
            druns = find_runs(deep_root, system, seed, 'deep')
            gruns = find_runs(gru_root, system, seed, 'gru')
            if not gruns:
                print(f'[SKIP] {system} seed={seed}: no GRU predictions')
                continue
            if not druns:
                print(f'[SKIP] {system} seed={seed}: no DeepKoopNet predictions')
                continue
            grun = gruns[0]
            g = load_run(grun)
            for drun in druns:
                backbone, koop = model_identity(drun)
                d = load_run(drun)
                k = trajectory
                if not 0 <= k < min(len(d['X_true']), len(g['X_true'])):
                    print(f'[SKIP] {system}/{backbone}/{koop}/seed{seed}: no trajectory {k}')
                    continue
                truth_d = d['X_true'][k]
                truth_g = g['X_true'][k]
                if truth_d.shape != truth_g.shape or not np.allclose(truth_d, truth_g, atol=1e-4, rtol=1e-4):
                    print(f'[MISMATCH] {system}/{backbone}/{koop}/seed{seed}: ground truth differs; not overlaying')
                    continue
                truth, deep, gru, obs = truth_d, d['X_pred'][k], g['X_pred'][k], d['Y_obs'][k]
                if truth.shape != deep.shape or truth.shape != gru.shape:
                    print(f'[MISMATCH] {system}/{backbone}/{koop}/seed{seed}: dimensions differ')
                    continue
                target = output_root / system / f'seed_{seed}' / f'{backbone}__{koop}' / f'trajectory_{k}'
                target.mkdir(parents=True, exist_ok=True)
                t = np.arange(len(truth)) * dt
                plot_states(system, t, truth, deep, gru, obs, target, dpi)
                plot_phase(system, truth, deep, gru, target, dpi)
                plot_errors(system, t, truth, deep, gru, target, dpi)
                if system == 'lorenz' and truth.shape[1] == 3:
                    plot_lorenz_3d(truth, deep, gru, target, dpi)
                md = float(np.mean((deep - truth) ** 2))
                mg = float(np.mean((gru - truth) ** 2))
                rows.append(dict(system=system, seed=seed, backbone=backbone,
                                 koop_kind=koop, trajectory=k, deep_mse=md,
                                 gru_mse=mg, improvement_pct=100*(mg-md)/mg if mg else float('nan'),
                                 deep_path=str(drun), gru_path=str(grun)))
                (target / 'selected_runs.txt').write_text(f'DeepKoopNet: {drun}\nGRU-KalmanNet: {grun}\n')
                plotted += 1
                print(f'[OK] {system} seed={seed} {backbone}/{koop}: Deep MSE={md:.4g}, GRU MSE={mg:.4g}')
    if rows:
        output_root.mkdir(parents=True, exist_ok=True)
        with (output_root / 'trajectory_mse_summary.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f'Generated {plotted} matched model-pair trajectory figure sets.')
    if not plotted:
        print('[INFO] Check that both experiments used identical ground-truth test data.')


if __name__ == '__main__':
    main()
