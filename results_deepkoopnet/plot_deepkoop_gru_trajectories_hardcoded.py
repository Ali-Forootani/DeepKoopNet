#!/usr/bin/env python3
"""Plot saved DeepKoopNet and GRU-KalmanNet test trajectories (no retraining)."""
import argparse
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=BASE_DIR)
    p.add_argument('--output', type=Path, default=OUTPUT_ROOT)
    p.add_argument('--seed', type=int, default=1254)
    p.add_argument('--trajectory', type=int, default=2, help='0-based test trajectory index')
    p.add_argument('--systems', nargs='+', choices=SYSTEMS, default=list(SYSTEMS))
    p.add_argument('--dt', type=float, default=.02)
    p.add_argument('--dpi', type=int, default=250)
    p.add_argument('--deep-root', type=Path, default=DEEP_ROOT,
                   help='DeepKoopNet root when different from GRU root')
    p.add_argument('--gru-root', type=Path, default=GRU_ROOT,
                   help='GRU root when different from DeepKoopNet root')
    args = p.parse_args()
    deep_root = (args.deep_root or args.root).resolve()
    gru_root = (args.gru_root or args.root).resolve()
    print(f'[INFO] DeepKoopNet search root: {deep_root}')
    print(f'[INFO] GRU-KalmanNet search root: {gru_root}')
    print(f'[INFO] Prediction files under DeepKoopNet root: {sum(1 for _ in deep_root.rglob("test_predictions.npz")) if deep_root.exists() else 0}')
    if gru_root != deep_root:
        print(f'[INFO] Prediction files under GRU root: {sum(1 for _ in gru_root.rglob("test_predictions.npz")) if gru_root.exists() else 0}')
    completed = 0
    for system in args.systems:
        druns = find_runs(deep_root, system, args.seed, 'deep')
        gruns = find_runs(gru_root, system, args.seed, 'gru')
        if not druns or not gruns:
            print(f'[SKIP] {system}: DeepKoopNet={len(druns)} GRU={len(gruns)}. '
                  'Check --deep-root/--gru-root and whether --save_predictions was used.')
            continue
        drun, grun = druns[0], gruns[0]
        d, g = load_run(drun), load_run(grun)
        k = args.trajectory
        if k < 0 or k >= min(len(d['X_true']), len(g['X_true'])):
            print(f'[SKIP] {system}: trajectory {k} unavailable')
            continue
        true_d, true_g = d['X_true'][k], g['X_true'][k]
        if true_d.shape != true_g.shape or not np.allclose(true_d, true_g, rtol=1e-4, atol=1e-4):
            print(f'[SKIP] {system}: ground truths do not match across models. '
                  'Ensure same seed, simulation setup, and scaling.')
            continue
        true, deep, gru, obs = true_d, d['X_pred'][k], g['X_pred'][k], d['Y_obs'][k]
        if not (true.shape == deep.shape == gru.shape):
            print(f'[SKIP] {system}: incompatible state shapes')
            continue
        out = args.output / system / f'seed_{args.seed}' / f'trajectory_{k}'
        out.mkdir(parents=True, exist_ok=True)
        t = np.arange(len(true)) * args.dt
        plot_states(system, t, true, deep, gru, obs, out, args.dpi)
        plot_phase(system, true, deep, gru, out, args.dpi)
        plot_errors(system, t, true, deep, gru, out, args.dpi)
        if system == 'lorenz' and true.shape[1] == 3:
            plot_lorenz_3d(true, deep, gru, out, args.dpi)
        (out / 'selected_runs.txt').write_text(
            f'DeepKoopNet: {drun}\nGRU-KalmanNet: {grun}\n'
            f'DeepKoopNet trajectory MSE: {np.mean((deep-true)**2):.9g}\n'
            f'GRU trajectory MSE: {np.mean((gru-true)**2):.9g}\n'
            'Model selection: lowest FINAL test MSE among saved configurations.\n')
        print(f'[OK] {system}: {out}\n  DeepKoopNet: {drun.name}\n  GRU: {grun.name}')
        completed += 1
    print(f'Generated figures for {completed}/{len(args.systems)} systems.')

if __name__ == '__main__':
    main()
