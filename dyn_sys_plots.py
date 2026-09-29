#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jul 10 07:13:50 2026

@author: forootani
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
                u = 0.2 * rng.normal()
                domega = -9.81 * np.sin(theta) - 0.05 * omega + u
                theta = theta + dt * omega + rng.normal(0, process_noise)
                omega = omega + dt * domega + rng.normal(0, process_noise)
                X[i, t] = [theta, omega]
                Y[i, t] = [theta + rng.normal(0, obs_noise)]
                U[i, t] = [u]

    elif key in {"vdp", "vandepol"}:
        m, n, p = 2, 1, 0
        mu = 2.0
        X = np.zeros((N, T, m), dtype=np.float32)
        Y = np.zeros((N, T, n), dtype=np.float32)
        for i in range(N):
            x, v = rng.normal(0, 1, size=2)
            for t in range(T):
                a = mu * (1 - x * x) * v - x
                x = x + dt * v + rng.normal(0, process_noise)
                v = v + dt * a + rng.normal(0, process_noise)
                X[i, t] = [x, v]
                Y[i, t] = [x + rng.normal(0, obs_noise)]
        U = None

    elif key == "duffing":
        m, n, p = 2, 1, 0
        delta, alpha, beta, gamma, omega_f = 0.2, -1.0, 1.0, 0.3, 1.2
        X = np.zeros((N, T, m), dtype=np.float32)
        Y = np.zeros((N, T, n), dtype=np.float32)
        for i in range(N):
            x, v = rng.normal(0, 1, size=2)
            phase = rng.uniform(0, 2*np.pi)
            for t in range(T):
                force = gamma * np.cos(omega_f * t * dt + phase)
                a = -delta * v - alpha * x - beta * x**3 + force
                x = x + dt * v + rng.normal(0, process_noise)
                v = v + dt * a + rng.normal(0, process_noise)
                X[i, t] = [x, v]
                Y[i, t] = [x + rng.normal(0, obs_noise)]
        U = None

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




import matplotlib.pyplot as plt


SYSTEMS = ["duffing"]

SEED = 12
NUM_TRAJ = 20
TRAJ_LEN = 512
DT = 0.02
OBS_NOISE = 0.05
PROCESS_NOISE = 0.001


for system in SYSTEMS:

    X, Y, U = simulate_system(
        kind=system,
        N=NUM_TRAJ,
        T=TRAJ_LEN,
        dt=DT,
        obs_noise=OBS_NOISE,
        process_noise=PROCESS_NOISE,
        seed=SEED,
    )

    time = np.arange(TRAJ_LEN) * DT

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 8),
    )

    fig.suptitle(
        f"{system.upper()} system — seed={SEED}",
        fontsize=15,
        fontweight="bold",
    )

    # ========================================================
    # 1. State components of the first trajectory
    # ========================================================
    ax = axes[0, 0]

    for state_index in range(X.shape[2]):
        ax.plot(
            time,
            X[0, :, state_index],
            label=f"State {state_index + 1}",
        )

    ax.set_title("True state trajectory")
    ax.set_xlabel("Time")
    ax.set_ylabel("State value")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # ========================================================
    # 2. True state versus noisy observation
    # ========================================================
    ax = axes[0, 1]

    if system == "linear":
        observed_state_indices = [0, 1]
    elif system in {"pendulum", "vdp", "duffing"}:
        observed_state_indices = [0]
    else:
        observed_state_indices = list(range(Y.shape[2]))

    for observation_index, state_index in enumerate(
        observed_state_indices
    ):
        ax.plot(
            time,
            X[0, :, state_index],
            linewidth=1.5,
            label=f"True state {state_index + 1}",
        )

        ax.plot(
            time,
            Y[0, :, observation_index],
            linestyle="--",
            linewidth=0.9,
            alpha=0.7,
            label=f"Observation {observation_index + 1}",
        )

    ax.set_title("True state and noisy observation")
    ax.set_xlabel("Time")
    ax.set_ylabel("Value")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # ========================================================
    # 3. Phase portrait
    # ========================================================
    ax = axes[1, 0]

    for trajectory_index in range(NUM_TRAJ):
        ax.plot(
            X[trajectory_index, :, 0],
            X[trajectory_index, :, 1],
            alpha=0.7,
        )

    if system == "linear":
        ax.set_xlabel(r"$p_x$")
        ax.set_ylabel(r"$p_y$")

    elif system == "pendulum":
        ax.set_xlabel(r"Angle $\theta$")
        ax.set_ylabel(r"Angular velocity $\omega$")

    else:
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$v$")

    ax.set_title("Phase portrait")
    ax.grid(True, alpha=0.3)

    # ========================================================
    # 4. All first-state trajectories or pendulum control
    # ========================================================
    ax = axes[1, 1]

    if U is not None:

        for input_index in range(U.shape[2]):
            ax.plot(
                time,
                U[0, :, input_index],
                label=f"Input {input_index + 1}",
            )

        ax.set_title("Control input")
        ax.set_xlabel("Time")
        ax.set_ylabel("Input")
        ax.legend()

    else:

        for trajectory_index in range(NUM_TRAJ):
            ax.plot(
                time,
                X[trajectory_index, :, 0],
                alpha=0.7,
            )

        ax.set_title("First state of all trajectories")
        ax.set_xlabel("Time")
        ax.set_ylabel("State 1")

    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
































