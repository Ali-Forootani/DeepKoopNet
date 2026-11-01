#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 20 12:14:04 2026

@author: forootani
"""

from pathlib import Path
import numpy as np

ROOT = Path(
    "/home/forootani/Documents/Koopformer/DeepKoopNet/"
    "results_deepkoopnet/deepkoopnet_gru_consistent"
)

SYSTEMS = ["linear", "pendulum", "vdp", "duffing", "lorenz"]
SEEDS = [12, 122, 1254]

for system in SYSTEMS:

    print(f"\n{'='*55}")
    print(f"System: {system.upper()}")
    print(f"{'='*55}")

    for seed in SEEDS:

        folder = (
            ROOT / system /
            f"model_gru_hidden_8_layers_1_seed_{seed}"
        )

        file = folder / "test_predictions.npz"

        if not file.exists():
            print(f"Seed {seed}: predictions not found")
            continue

        with np.load(file) as data:

            X_true = data["X_true"]
            X_pred = data["X_pred"]
            Y_obs = data["Y_obs"]

            print(f"\nSeed: {seed}")
            print(f"Number of trajectories: {X_true.shape[0]}")
            print(f"Time steps: {X_true.shape[1]}")
            print(f"State dimension: {X_true.shape[2]}")
            print(f"Observations shape: {Y_obs.shape}")
            print(f"Predictions shape: {X_pred.shape}")