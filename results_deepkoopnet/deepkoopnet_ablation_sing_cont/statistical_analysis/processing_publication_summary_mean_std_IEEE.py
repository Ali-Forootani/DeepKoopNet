#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct  6 12:37:01 2026

@author: forootani
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Reduce publication_summary_mean_std.csv into compact,
LaTeX-ready tables for the DeepKoopNet manuscript.

Input
-----
publication_summary_mean_std.csv

Expected dimensions
-------------------
5 systems x 7 backbones x 4 Koopman kinds = 140 configurations

Outputs
-------
1. publication_summary_latex_ready.csv
2. best_configuration_by_system.csv

3. backbone_projection_long.csv
4. backbone_projection_rank_wide.csv
5. backbone_projection_mse_wide.csv

6. koopman_projection_long.csv
7. koopman_projection_rank_wide.csv
8. koopman_projection_mse_wide.csv

9. interaction_rank_wide.csv
10. interaction_mse_wide.csv

The reduced rankings are computed WITHIN each dynamical system.
Lower rank = better.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Configuration
# ============================================================

INPUT_CSV = Path("publication_summary_mean_std.csv")
OUTPUT_DIR = Path("reduced_publication_tables")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Ordering
# ============================================================

SYSTEM_ORDER = [
    "linear",
    "pendulum",
    "vdp",
    "duffing",
    "lorenz",
]

BACKBONE_ORDER = [
    "dlinear",
    "gatedssm",
    "patchtst",
    "autoformer",
    "informer",
    "itransformer",
    "timesnet",
]

KOOP_ORDER = [
    "scalar",
    "permode",
    "mlp",
    "lowrank4",
]


# ============================================================
# LaTeX names
# ============================================================

# These will be written LITERALLY to the CSV.
#
# For example:
#     autoformer --> \autoformer
#
# Then define \autoformer etc. once in the LaTeX manuscript.

BACKBONE_LATEX = {
    "dlinear":       r"\dlinear",
    "gatedssm":      r"\gatedssm",
    "patchtst":      r"\patchtst",
    "autoformer":    r"\autoformer",
    "informer":      r"\informer",
    "itransformer":  r"\itransformer",
    "timesnet":      r"\timesnet",
}

# I recommend texttt for Koopman parameterization names.
# This visually distinguishes architecture names from
# parameterization choices.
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


# ============================================================
# Helpers
# ============================================================

def extract_mean(value):
    """
    Convert a cell such as

        '6.802345e-05 ± 1.20e-05'

    to

        6.802345e-05

    Also works when the cell is already numeric.
    """
    if pd.isna(value):
        return np.nan

    if isinstance(value, (float, int, np.number)):
        return float(value)

    text = str(value).strip()

    if not text:
        return np.nan

    # Mean is the part before ±
    text = text.split("±")[0].strip()

    try:
        return float(text)
    except ValueError:
        return np.nan


def extract_std(value):
    """
    Extract standard deviation from

        '6.802345e-05 ± 1.20e-05'

    returning

        1.20e-05
    """
    if pd.isna(value):
        return np.nan

    text = str(value).strip()

    if "±" not in text:
        return np.nan

    try:
        return float(text.split("±", 1)[1].strip())
    except ValueError:
        return np.nan


def scientific(x):
    """Nice scientific notation for CSV output."""
    if pd.isna(x):
        return ""
    return f"{x:.6e}"


def rank_within_system(df, metric):
    """
    Rank all 28 backbone/Koopman combinations independently
    inside each dynamical system.

    Rank 1 = lowest MSE.
    """
    out = df.copy()

    out["configuration_rank"] = (
        out.groupby("system")[metric]
        .rank(method="average", ascending=True)
    )

    return out


# ============================================================
# Load data
# ============================================================

if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"Could not find input file:\n{INPUT_CSV.resolve()}"
    )

df = pd.read_csv(INPUT_CSV)

print("=" * 72)
print("DeepKoopNet publication-table reduction")
print("=" * 72)
print(f"Input file : {INPUT_CSV.resolve()}")
print(f"Rows       : {len(df)}")
print()


# ============================================================
# Validate required columns
# ============================================================

required_columns = [
    "system",
    "backbone",
    "koop_kind",
    "final_test_mse_mean_pm_std",
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(
        "Missing required columns:\n"
        + "\n".join(f"  - {c}" for c in missing)
    )


# Normalize identifiers
for col in ["system", "backbone", "koop_kind"]:
    df[col] = (
        df[col]
        .astype(str)
        .str.strip()
        .str.lower()
    )


# ============================================================
# Check factorial structure
# ============================================================

expected = (
    len(SYSTEM_ORDER)
    * len(BACKBONE_ORDER)
    * len(KOOP_ORDER)
)

print(f"Expected configurations : {expected}")
print(f"Loaded configurations   : {len(df)}")

if len(df) != expected:
    print(
        "WARNING: Number of rows is not the expected "
        f"{expected} configurations."
    )

duplicates = df.duplicated(
    subset=["system", "backbone", "koop_kind"],
    keep=False,
)

if duplicates.any():
    print("\nWARNING: duplicated system/backbone/Koopman entries:")
    print(
        df.loc[
            duplicates,
            ["system", "backbone", "koop_kind"]
        ].to_string(index=False)
    )


# ============================================================
# Extract numerical metrics
# ============================================================

df["final_test_mse_mean"] = (
    df["final_test_mse_mean_pm_std"].apply(extract_mean)
)

df["final_test_mse_std"] = (
    df["final_test_mse_mean_pm_std"].apply(extract_std)
)


if "final_test_mae_mean_pm_std" in df.columns:
    df["final_test_mae_mean"] = (
        df["final_test_mae_mean_pm_std"].apply(extract_mean)
    )

    df["final_test_mae_std"] = (
        df["final_test_mae_mean_pm_std"].apply(extract_std)
    )


# ============================================================
# Spectral radius: mean ± standard deviation
# ============================================================

if "final_spectral_radius_eig_mean_pm_std" in df.columns:

    df["spectral_radius_mean"] = (
        df["final_spectral_radius_eig_mean_pm_std"]
        .apply(extract_mean)
    )

    df["spectral_radius_std"] = (
        df["final_spectral_radius_eig_mean_pm_std"]
        .apply(extract_std)
    )


# ============================================================
# Rank the COMPLETE 28 configurations inside each system
# ============================================================

df = rank_within_system(
    df,
    metric="final_test_mse_mean",
)


# ============================================================
# Add LaTeX-ready labels
# ============================================================

df["system_latex"] = (
    df["system"]
    .map(SYSTEM_LATEX)
    .fillna(df["system"])
)

df["backbone_latex"] = (
    df["backbone"]
    .map(BACKBONE_LATEX)
    .fillna(df["backbone"])
)

df["koop_kind_latex"] = (
    df["koop_kind"]
    .map(KOOP_LATEX)
    .fillna(df["koop_kind"])
)

df["configuration_latex"] = (
    df["backbone_latex"]
    + " / "
    + df["koop_kind_latex"]
)


# ============================================================
# Categorical ordering
# ============================================================

df["system"] = pd.Categorical(
    df["system"],
    categories=SYSTEM_ORDER,
    ordered=True,
)

df["backbone"] = pd.Categorical(
    df["backbone"],
    categories=BACKBONE_ORDER,
    ordered=True,
)

df["koop_kind"] = pd.Categorical(
    df["koop_kind"],
    categories=KOOP_ORDER,
    ordered=True,
)

df = df.sort_values(
    ["system", "backbone", "koop_kind"]
).reset_index(drop=True)


# ============================================================
# 1. Publication-ready CSV for IEEE LaTeX tables (ONLY output changed)
# ============================================================
# Exactly seven fields, in this order, and NO header:
# system | backbone LaTeX | Koopman LaTeX | MSE (mean +/- std)
# | MAE (mean +/- std) | spectral radius | rank
# The file is suitable for csvsimple's head=false and \csvcoli...\csvcolvii.
# Other CSV outputs and ranking computations below are untouched.

def _latex_sci(value, digits=3):
    """Return a LaTeX math fragment in scientific notation."""
    if pd.isna(value):
        return r"\mathrm{--}"
    mantissa, exponent = f"{float(value):.{digits-1}e}".split("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}"


def _latex_mean_std(mean, std):
    # For n_runs == 1, std is undefined: do NOT substitute zero.
    if pd.isna(mean):
        return r"$\mathrm{--}$"
    if pd.isna(std):
        return rf"${_latex_sci(mean)}\; (\mathrm{{--}})$"
    return rf"${_latex_sci(mean)}\pm {_latex_sci(std)}$"

publication_table = pd.DataFrame({
    "system": df["system_latex"].astype(str),
    "backbone": df["backbone_latex"].astype(str),
    "koopman": df["koop_kind_latex"].astype(str),
    "mse": [
        _latex_mean_std(m, s)
        for m, s in zip(df["final_test_mse_mean"], df["final_test_mse_std"])
    ],
    "mae": [
        _latex_mean_std(m, s)
        for m, s in zip(df["final_test_mae_mean"], df["final_test_mae_std"])
    ],    
    "spectral_radius": [
    rf"${m:.3f}\pm{s:.3f}$"
    if pd.notna(m) and pd.notna(s)
    else (rf"${m:.3f}$" if pd.notna(m) else r"$\mathrm{--}$")
    for m, s in zip(
        df["spectral_radius_mean"],
        df["spectral_radius_std"]
    )
    ],

    "rank": df["configuration_rank"].map(
        lambda x: "--" if pd.isna(x) else f"{float(x):g}"
    ),
})

publication_table.to_csv(
    OUTPUT_DIR / "publication_summary_latex_ready.csv",
    index=False,
    header=False,  # Required by the LaTeX macro below.
)
print("Saved: publication_summary_latex_ready.csv (IEEE table; 7 columns)")


# ============================================================
# 2. BEST configuration for every dynamical system
# ============================================================

best_idx = (
    df.groupby("system", observed=True)
    ["final_test_mse_mean"]
    .idxmin()
)

best = df.loc[best_idx].copy()

best = best[
    [
        "system",
        "system_latex",
        "backbone",
        "backbone_latex",
        "koop_kind",
        "koop_kind_latex",
        "final_test_mse_mean",
        "final_test_mse_std",
        "final_test_mse_mean_pm_std",
        "configuration_rank",
    ]
]

best.to_csv(
    OUTPUT_DIR / "best_configuration_by_system.csv",
    index=False,
)

print(
    "Saved: best_configuration_by_system.csv"
)


# ============================================================
# 3. BACKBONE projection
#
# Marginalize over the FOUR Koopman parameterizations.
#
# IMPORTANT:
# We report:
#   1. mean MSE across Koopman variants
#   2. mean rank across Koopman variants
#
# The average rank is particularly useful because it is
# scale-independent within each dynamical system.
# ============================================================

backbone_projection = (
    df.groupby(
        [
            "system",
            "system_latex",
            "backbone",
            "backbone_latex",
        ],
        observed=True,
        as_index=False,
    )
    .agg(
        mean_mse_over_koop=(
            "final_test_mse_mean",
            "mean",
        ),
        median_mse_over_koop=(
            "final_test_mse_mean",
            "median",
        ),
        std_mse_over_koop=(
            "final_test_mse_mean",
            "std",
        ),
        average_rank_over_koop=(
            "configuration_rank",
            "mean",
        ),
        best_rank_over_koop=(
            "configuration_rank",
            "min",
        ),
        worst_rank_over_koop=(
            "configuration_rank",
            "max",
        ),
        n_koop_kinds=(
            "koop_kind",
            "count",
        ),
    )
)

backbone_projection = backbone_projection.sort_values(
    ["system", "average_rank_over_koop"]
)

backbone_projection.to_csv(
    OUTPUT_DIR / "backbone_projection_long.csv",
    index=False,
)


# ----------------------------
# Wide BACKBONE rank table
# ----------------------------

backbone_rank_wide = backbone_projection.pivot(
    index="system_latex",
    columns="backbone_latex",
    values="average_rank_over_koop",
)

# Preserve desired LaTeX column order
backbone_columns = [
    BACKBONE_LATEX[b]
    for b in BACKBONE_ORDER
    if BACKBONE_LATEX[b] in backbone_rank_wide.columns
]

backbone_rank_wide = (
    backbone_rank_wide
    .reindex(columns=backbone_columns)
    .reset_index()
)

backbone_rank_wide.to_csv(
    OUTPUT_DIR / "backbone_projection_rank_wide.csv",
    index=False,
    float_format="%.3f",
)


# ----------------------------
# Wide BACKBONE MSE table
# ----------------------------

backbone_mse_wide = backbone_projection.pivot(
    index="system_latex",
    columns="backbone_latex",
    values="mean_mse_over_koop",
)

backbone_mse_wide = (
    backbone_mse_wide
    .reindex(columns=backbone_columns)
    .reset_index()
)

backbone_mse_wide.to_csv(
    OUTPUT_DIR / "backbone_projection_mse_wide.csv",
    index=False,
    float_format="%.6e",
)

print("Saved backbone projection tables.")


# ============================================================
# 4. KOOPMAN projection
#
# Marginalize over the SEVEN temporal backbones.
# ============================================================

koop_projection = (
    df.groupby(
        [
            "system",
            "system_latex",
            "koop_kind",
            "koop_kind_latex",
        ],
        observed=True,
        as_index=False,
    )
    .agg(
        mean_mse_over_backbones=(
            "final_test_mse_mean",
            "mean",
        ),
        median_mse_over_backbones=(
            "final_test_mse_mean",
            "median",
        ),
        std_mse_over_backbones=(
            "final_test_mse_mean",
            "std",
        ),
        average_rank_over_backbones=(
            "configuration_rank",
            "mean",
        ),
        best_rank_over_backbones=(
            "configuration_rank",
            "min",
        ),
        worst_rank_over_backbones=(
            "configuration_rank",
            "max",
        ),
        n_backbones=(
            "backbone",
            "count",
        ),
    )
)

koop_projection = koop_projection.sort_values(
    ["system", "average_rank_over_backbones"]
)

koop_projection.to_csv(
    OUTPUT_DIR / "koopman_projection_long.csv",
    index=False,
)


# ----------------------------
# Wide KOOPMAN rank table
# ----------------------------

koop_rank_wide = koop_projection.pivot(
    index="system_latex",
    columns="koop_kind_latex",
    values="average_rank_over_backbones",
)

koop_columns = [
    KOOP_LATEX[k]
    for k in KOOP_ORDER
    if KOOP_LATEX[k] in koop_rank_wide.columns
]

koop_rank_wide = (
    koop_rank_wide
    .reindex(columns=koop_columns)
    .reset_index()
)

koop_rank_wide.to_csv(
    OUTPUT_DIR / "koopman_projection_rank_wide.csv",
    index=False,
    float_format="%.3f",
)


# ----------------------------
# Wide KOOPMAN MSE table
# ----------------------------

koop_mse_wide = koop_projection.pivot(
    index="system_latex",
    columns="koop_kind_latex",
    values="mean_mse_over_backbones",
)

koop_mse_wide = (
    koop_mse_wide
    .reindex(columns=koop_columns)
    .reset_index()
)

koop_mse_wide.to_csv(
    OUTPUT_DIR / "koopman_projection_mse_wide.csv",
    index=False,
    float_format="%.6e",
)

print("Saved Koopman projection tables.")


# ============================================================
# 5. FULL 7 x 4 INTERACTION for every system
#
# This does NOT marginalize anything.
# Each system has 28 values.
#
# Good input for heatmaps.
# ============================================================

interaction = df.copy()

interaction["interaction_latex"] = (
    interaction["backbone_latex"]
    + " / "
    + interaction["koop_kind_latex"]
)


# ----------------------------
# Rank interaction table
# ----------------------------

interaction_rank = interaction.pivot_table(
    index="system_latex",
    columns=[
        "backbone_latex",
        "koop_kind_latex",
    ],
    values="configuration_rank",
    aggfunc="first",
)

# Flatten MultiIndex column names
interaction_rank.columns = [
    f"{backbone}--{koop}"
    for backbone, koop in interaction_rank.columns
]

interaction_rank = interaction_rank.reset_index()

interaction_rank.to_csv(
    OUTPUT_DIR / "interaction_rank_wide.csv",
    index=False,
    float_format="%.2f",
)


# ----------------------------
# MSE interaction table
# ----------------------------

interaction_mse = interaction.pivot_table(
    index="system_latex",
    columns=[
        "backbone_latex",
        "koop_kind_latex",
    ],
    values="final_test_mse_mean",
    aggfunc="first",
)

interaction_mse.columns = [
    f"{backbone}--{koop}"
    for backbone, koop in interaction_mse.columns
]

interaction_mse = interaction_mse.reset_index()

interaction_mse.to_csv(
    OUTPUT_DIR / "interaction_mse_wide.csv",
    index=False,
    float_format="%.6e",
)


print("Saved interaction tables.")


# ============================================================
# 6. Print concise results
# ============================================================

print()
print("=" * 72)
print("BEST CONFIGURATION BY SYSTEM")
print("=" * 72)

for _, row in best.iterrows():

    print(
        f"{row['system_latex']:12s} : "
        f"{row['backbone']} / "
        f"{row['koop_kind']}  "
        f"MSE = {row['final_test_mse_mean']:.6e}"
    )


print()
print("=" * 72)
print("BACKBONE PROJECTION")
print("average rank after marginalizing over Koopman kinds")
print("=" * 72)

print(
    backbone_projection[
        [
            "system",
            "backbone",
            "average_rank_over_koop",
            "mean_mse_over_koop",
        ]
    ].to_string(index=False)
)


print()
print("=" * 72)
print("KOOPMAN PROJECTION")
print("average rank after marginalizing over backbones")
print("=" * 72)

print(
    koop_projection[
        [
            "system",
            "koop_kind",
            "average_rank_over_backbones",
            "mean_mse_over_backbones",
        ]
    ].to_string(index=False)
)


print()
print("=" * 72)
print(f"All outputs written to: {OUTPUT_DIR.resolve()}")
print("=" * 72)