#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Publication-ready observation-noise ablation analysis.

Reads local saved final_summary.json files, original SLURM logs, or an extracted summary:
  python analyze_deepkoop_noise_ablation.py --results-dir .
  python analyze_deepkoop_noise_ablation.py --logs-dir logs --job-id 45307
  python analyze_deepkoop_noise_ablation.py --summary-text noise_mse_summary.txt

Output directory contains:
  noise_runs.csv                   individual paired-run outcomes (supplement/reproducibility)
  noise_by_system.csv              mean +/- sample SD across 3 seeds per system/noise
  noise_main.csv                   compact across-system results + LaTeX-ready cells
  noise_main.tex                   main-paper table (system-normalized, not pooled raw MSE)
  noise_appendix.tex               5 individual-system tables (3 seeds + summary per noise)
  noise_methods.tex                methods/limitations text

IMPORTANT: The experiment uses ONE preselected DeepKoopNet configuration per
system. This code does not pretend to estimate variation over seven backbones
or four Koopman types, which were not run under both noise levels.

Saved-results mode uses final_summary.json -> final_test.mse.
For log mode, each log's final recorded test_mse is used. --require-final rejects logs whose
last epoch is not epochs-1, to avoid silently including unfinished runs.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

SYSTEMS = ["linear", "pendulum", "vdp", "duffing", "lorenz"]
SYSTEM_LATEX = {
    "linear": "Linear", "pendulum": "Pendulum", "vdp": "Van der Pol",
    "duffing": "Duffing", "lorenz": "Lorenz",
}
BACKBONE_LATEX = {
    "dlinear": r"\dlinear", "gatedssm": r"\gatedssm",
    "patchtst": r"\patchtst", "autoformer": r"\autoformer",
    "informer": r"\informer", "itransformer": r"\itransformer",
    "timesnet": r"\timesnet",
}
KOOP_LATEX = {
    "scalar": r"\texttt{scalar}", "permode": r"\texttt{permode}",
    "mlp": r"\texttt{mlp}", "lowrank4": r"\texttt{lowrank4}",
}


def latex_csv(frame: pd.DataFrame) -> pd.DataFrame:
    """Format labels only in exported CSV cells; never alter analysis keys."""
    result = frame.copy()
    mappings = {
        "system": SYSTEM_LATEX,
        "backbone": BACKBONE_LATEX,
        "koop_kind": KOOP_LATEX,
    }
    for col, mapping in mappings.items():
        if col in result.columns:
            result[col] = result[col].astype(object).map(lambda x: mapping.get(str(x), x))
    return result

DISPLAY = {"linear": "Linear", "pendulum": "Pendulum", "vdp": "Van der Pol",
           "duffing": "Duffing", "lorenz": "Lorenz"}
CONFIG = {
    "linear": ("informer", "permode"),
    "pendulum": ("patchtst", "permode"),
    "vdp": ("patchtst", "permode"),
    "duffing": ("gatedssm", "lowrank4"),
    "lorenz": ("informer", "lowrank4"),
}
TASK_RE = re.compile(r"^TASK\s+(\d+)\s*$", re.I)
SYS_RE = re.compile(r"System=([\w-]+),\s*seed=(\d+),\s*obs_noise=([\d.]+)")
MODEL_RE = re.compile(r"model_type=(gru|deepkoopnet)\b", re.I)
EPOCH_RE = re.compile(r"Epoch\s+(\d+)\s*/\s*(\d+)")
MSE_RE = re.compile(r"\btest_mse=([\d.eE+-]+|nan|inf)\b", re.I)


def parse_log(text: str, source: str, require_final: bool) -> list[dict]:
    """Read both original logs (separate model/epoch lines) and compact logs."""
    matches = list(SYS_RE.finditer(text))
    if not matches:
        raise ValueError(f"No 'System=..., seed=..., obs_noise=...' header in {source}")
    # The SLURM logfile is one system/seed/noise; summary parser splits blocks.
    header = matches[0]
    system, seed, noise = header.group(1).lower(), int(header.group(2)), float(header.group(3))
    seen = {}
    current_model = None
    for line in text.splitlines():
        model_match = MODEL_RE.search(line)
        if model_match:
            current_model = model_match.group(1).lower()
        epoch = EPOCH_RE.search(line)
        mse = MSE_RE.search(line)
        if epoch and mse and current_model:
            seen[current_model] = (int(epoch.group(1)), int(epoch.group(2)), float(mse.group(1)))
    if set(seen) != {"gru", "deepkoopnet"}:
        raise ValueError(f"Expected two models in {source}, got {list(seen)}")
    rows = []
    for model in ["gru", "deepkoopnet"]:
        ep, total, mse = seen[model]
        if require_final and ep != total-1:
            raise ValueError(f"Incomplete {source}, model {model}: epoch {ep}/{total}")
        if not np.isfinite(mse) or mse < 0:
            raise ValueError(f"Invalid test MSE in {source}, {model}: {mse}")
        bb, koop = CONFIG.get(system, ("unknown", "unknown"))
        rows.append(dict(system=system, seed=seed, noise=noise, model=model,
                         backbone=bb if model == "deepkoopnet" else "gru",
                         koop_kind=koop if model == "deepkoopnet" else "none",
                         epoch=ep, epochs=total, test_mse=mse, source=source))
    return rows


def parse_saved_results(root: Path, require_complete: bool = True) -> list[dict]:
    """Read nested final_summary.json files from obs_noise_*/system/model/... ."""
    rows = []
    files = sorted(root.rglob("final_summary.json"))
    if not files:
        raise FileNotFoundError(
            f"No final_summary.json files under {root}. "
            "Select the folder containing obs_noise_0.10 and obs_noise_0.20."
        )
    for path in files:
        relative = path.relative_to(root)
        parts = relative.parts
        noise_parts = [part for part in parts if re.fullmatch(r"obs_noise_[0-9.]+", part)]
        if len(noise_parts) != 1:
            # Ignore unrelated summaries within the input directory.
            continue
        noise = float(noise_parts[0].split("obs_noise_", 1)[1])
        if not np.isfinite(noise):
            raise ValueError(f"Invalid noise tag in {path}")
        noise_idx = parts.index(noise_parts[0])
        if len(parts) <= noise_idx + 1:
            raise ValueError(f"Cannot infer dynamical system from {path}")
        system = parts[noise_idx + 1].lower()
        if system not in SYSTEMS:
            continue
        with path.open(encoding="utf-8") as fh:
            obj = json.load(fh)
        model = str(obj.get("model_type", "")).lower()
        if model not in {"gru", "deepkoopnet"}:
            raise ValueError(f"Unknown model_type={model!r} in {path}")
        seed = obj.get("seed")
        if seed is None:
            match = re.search(r"seed[_-](\d+)", str(path))
            if not match:
                raise ValueError(f"Cannot infer seed from {path}")
            seed = int(match.group(1))
        seed = int(seed)
        final = obj.get("final_test")
        if not isinstance(final, dict) or "mse" not in final:
            raise ValueError(f"Missing final_test.mse in {path}")
        mse = float(final["mse"])
        if not np.isfinite(mse) or mse < 0:
            raise ValueError(f"Invalid final_test.mse={mse} in {path}")
        backbone = obj.get("backbone") if model == "deepkoopnet" else "gru"
        koop = obj.get("koop_kind") if model == "deepkoopnet" else "none"
        if model == "deepkoopnet":
            if not backbone or not koop:
                raise ValueError(f"Missing backbone/koop_kind in {path}")
            expected = CONFIG.get(system)
            if expected and (str(backbone).lower(), str(koop).lower()) != expected:
                raise ValueError(
                    f"Unexpected DeepKoopNet configuration in {path}: "
                    f"{backbone}/{koop}; expected {expected}. "
                    "Current analysis assumes one fixed configuration per system."
                )
        rows.append(dict(
            system=system, seed=seed, noise=noise, model=model,
            backbone=str(backbone).lower(), koop_kind=str(koop).lower(),
            epoch=np.nan, epochs=np.nan, test_mse=mse, source=str(path),
        ))
    if not rows:
        raise FileNotFoundError(f"No usable noise-ablation final_summary.json files under {root}")
    return rows


def load_rows(args) -> pd.DataFrame:
    rows = []
    if args.results_dir is not None:
        rows = parse_saved_results(args.results_dir)
    elif args.summary_text:
        content = args.summary_text.read_text(encoding="utf-8")
        # Each TASK starts a two-model block in the extracted text.
        blocks = re.split(r"(?=^TASK\s+\d+\s*$)", content, flags=re.M | re.I)
        blocks = [b for b in blocks if TASK_RE.search(b.splitlines()[0] if b.splitlines() else "")]
        if not blocks:
            raise ValueError("No 'TASK N' blocks found in --summary-text")
        for block in blocks:
            task = TASK_RE.match(block.splitlines()[0]).group(1)
            rows.extend(parse_log(block, f"{args.summary_text.name}:task_{task}", args.require_final))
    else:
        logs = sorted(args.logs_dir.glob(args.log_glob))
        if args.job_id:
            logs = [p for p in logs if re.search(rf"-{re.escape(args.job_id)}_\d+\.out$", p.name)]
        if not logs:
            raise FileNotFoundError(f"No SLURM logs found in {args.logs_dir} ({args.log_glob})")
        for logfile in logs:
            rows.extend(parse_log(logfile.read_text(encoding="utf-8", errors="replace"),
                                  str(logfile), args.require_final))
    df = pd.DataFrame(rows)
    if df.duplicated(["system", "seed", "noise", "model"]).any():
        raise ValueError("Duplicate system/seed/noise/model runs; select only one job ID")
    if not set(df.system).issubset(set(SYSTEMS)):
        raise ValueError(f"Unknown systems: {set(df.system) - set(SYSTEMS)}")
    df["system"] = pd.Categorical(df.system, SYSTEMS, ordered=True)
    df = df.sort_values(["system", "noise", "seed", "model"]).reset_index(drop=True)
    # Require pairwise matching; an incomplete noise x seed block must not be silently used.
    counts = df.groupby(["system", "noise", "seed"], observed=True).model.nunique()
    if not (counts == 2).all():
        raise ValueError("Some system/noise/seed blocks do not contain BOTH model runs")
    return df


def stats(values):
    vals = np.array(list(values), dtype=float)
    if not len(vals):
        return np.nan, np.nan
    return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else np.nan


def fmt(ms, sd=None):
    if sd is None or not np.isfinite(sd):
        return f"{ms:.2e}"
    return rf"${ms:.2e}\pm {sd:.2e}$"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--results-dir", type=Path,
                       help="Local noise_sensitivity folder containing obs_noise_*/...")
    group.add_argument("--logs-dir", type=Path, default=Path("logs"))
    group.add_argument("--summary-text", type=Path, help="Text generated by terminal per-task extraction")
    ap.add_argument("--job-id", default="45307", help="SLURM array job ID (logs mode); use '' for all")
    ap.add_argument("--log-glob", default="deepkoop_noise-*.out")
    ap.add_argument("--output-dir", type=Path, default=Path("results/noise_sensitivity/publication_tables"))
    ap.add_argument("--require-final", action="store_true", default=True, help="Reject unfinished runs (default)")
    ap.add_argument("--allow-incomplete", action="store_false", dest="require_final")
    args = ap.parse_args()
    # Laptop-friendly default: if this script sits beside obs_noise_0.10 and
    # obs_noise_0.20, use the saved JSON summaries rather than HPC logs.
    if args.results_dir is None and args.summary_text is None and args.logs_dir == Path("logs"):
        script_dir = Path(__file__).resolve().parent
        if (script_dir / "obs_noise_0.10").is_dir() or (script_dir / "obs_noise_0.20").is_dir():
            args.results_dir = script_dir
    out = args.output_dir
    if args.results_dir is not None and out == Path("results/noise_sensitivity/publication_tables"):
        out = args.results_dir / "results" / "publication_tables"
    out.mkdir(parents=True, exist_ok=True)
    df = load_rows(args)
    latex_csv(df).to_csv(out / "noise_runs.csv", index=False)
    pairs = df.pivot(index=["system", "noise", "seed"], columns="model", values="test_mse").reset_index()
    if len(df) != 60:
        print(f"WARNING: Found {len(df)} model runs, expected 60 for the complete 5x3x2x2 study.")
    pairs["improvement_percent"] = 100 * (1 - pairs.deepkoopnet / pairs.gru)
    pairs["log_ratio"] = np.log(pairs.deepkoopnet / pairs.gru)
    pairs["deepkoop_win"] = pairs.deepkoopnet < pairs.gru
    latex_csv(pairs).to_csv(out / "noise_paired.csv", index=False)

    # Appendix: raw MSE values stay within systems to avoid incompatible scales.
    bysys = []
    for (sys, noise), group in pairs.groupby(["system", "noise"], observed=True, sort=False):
        gm, gs = stats(group.gru)
        dm, ds = stats(group.deepkoopnet)
        pm, ps = stats(group.improvement_percent)
        bysys.append(dict(system=str(sys), noise=noise, n_seeds=len(group),
                          backbone=CONFIG[str(sys)][0], koop_kind=CONFIG[str(sys)][1],
                          gru_mean=gm, gru_std=gs, deepkoop_mean=dm, deepkoop_std=ds,
                          improvement_from_mean_mse_pct=100*(1-dm/gm),
                          mean_paired_improvement_pct=pm, std_paired_improvement_pct=ps,
                          deepkoop_wins=int(group.deepkoop_win.sum())))
    bysys = pd.DataFrame(bysys)
    # Additional publication-ready CSV columns retain the numerical mean/std columns.
    bysys_csv = bysys.copy()
    bysys_csv["gru_mse_mu_pm_sigma"] = [fmt(m, sd) for m, sd in zip(bysys.gru_mean, bysys.gru_std)]
    bysys_csv["deepkoop_mse_mu_pm_sigma"] = [fmt(m, sd) for m, sd in zip(bysys.deepkoop_mean, bysys.deepkoop_std)]
    bysys_csv["configuration"] = [
        f"{BACKBONE_LATEX[b]}/{KOOP_LATEX[k]}" for b, k in zip(bysys.backbone, bysys.koop_kind)
    ]
    latex_csv(bysys_csv).to_csv(out / "noise_by_system.csv", index=False)

    # Compact per-system table following the manuscript's MSE (mu +/- sigma) convention.
    with (out / "noise_by_system.tex").open("w", encoding="utf8") as f:
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write(r"\caption{Observation-noise sensitivity of DeepKoopNet versus GRU-KalmanNet. Test MSE is reported as mean $\pm$ sample standard deviation across matched seeds; improvement is $100(1-\overline{\mathrm{MSE}}_{\mathrm{DeepKoopNet}}/\overline{\mathrm{MSE}}_{\mathrm{GRU}})$, and wins count paired seeds with lower DeepKoopNet MSE.}" + "\n")
        f.write(r"\label{tab:noise_by_system}" + "\n")
        f.write(r"\resizebox{\columnwidth}{!}{%" + "\n")
        f.write(r"\begin{tabular}{llccccc}" + "\n\\toprule\n")
        f.write(r"System & $\sigma_v$ & GRU-KalmanNet & DeepKoopNet & Configuration & Improvement & Wins \\" + "\n")
        f.write(r" & & MSE ($\mu\pm\sigma$) & MSE ($\mu\pm\sigma$) & & (\%) & \\" + "\n\\midrule\n")
        for system in SYSTEMS:
            rows = bysys[bysys.system == system].sort_values("noise")
            for _, row in rows.iterrows():
                bb, koop = CONFIG[system]
                f.write(rf"{SYSTEM_LATEX[system]} & {row.noise:.2f} & {fmt(row.gru_mean, row.gru_std)} & {fmt(row.deepkoop_mean, row.deepkoop_std)} & {BACKBONE_LATEX[bb]}/{KOOP_LATEX[koop]} & {row.improvement_from_mean_mse_pct:+.2f} & {int(row.deepkoop_wins)}/{int(row.n_seeds)} \\" + "\n")
            if system != SYSTEMS[-1]:
                f.write(r"\midrule" + "\n")
        f.write(r"\bottomrule" + "\n" + r"\end{tabular}%" + "\n}" + "\n\\end{table}\n")

    # Main: aggregate across 5 systems, giving each system EQUAL weight.
    # Use per-system reduction in mean MSE (no raw-MSE pooling across systems).
    main = []
    for noise, group in bysys.groupby("noise", sort=True):
        im, sd = stats(group.improvement_from_mean_mse_pct)
        sub = pairs[pairs.noise == noise]
        logm, logs = stats(sub.log_ratio)
        # Geometric mean DeepKoop/GRU test-MSE ratio across matched system x seed pairs.
        geom_ratio = float(np.exp(logm))
        main.append(dict(noise=noise, n_systems=len(group), n_pairs=len(sub),
                         mean_system_improvement_pct=im, std_system_improvement_pct=sd,
                         geometric_mse_ratio=geom_ratio,
                         geometric_ratio_reduction_pct=100*(1-geom_ratio),
                         wins=int(sub.deepkoop_win.sum()),
                         system_mean_wins=int((group.improvement_from_mean_mse_pct>0).sum())))
    main = pd.DataFrame(main)
    # Keep all original numeric columns for analysis, and append publication-ready
    # LaTeX cells for direct use with csvsimple / \csvreader.
    main_csv = main.copy()
    main_csv["system_improvement_mu_pm_sigma"] = [
        rf"${mu:+.2f}\pm {sd:.2f}$"
        for mu, sd in zip(main.mean_system_improvement_pct,
                          main.std_system_improvement_pct)
    ]
    main_csv["wins_over_pairs"] = [
        f"{int(w)}/{int(n)}" for w, n in zip(main.wins, main.n_pairs)
    ]
    main_csv["system_wins_over_systems"] = [
        f"{int(w)}/{int(n)}" for w, n in zip(main.system_mean_wins, main.n_systems)
    ]
    main_csv["geometric_mse_ratio_display"] = [
        f"{value:.3f}" for value in main.geometric_mse_ratio
    ]
    main_csv.to_csv(out / "noise_main.csv", index=False)

    with (out / "noise_main.tex").open("w", encoding="utf8") as f:
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write(r"\caption{Noise sensitivity of DeepKoopNet versus GRU-KalmanNet. Improvement is the mean $\pm$ sample standard deviation of the five per-system percentage reductions in mean test MSE (three seeds per system). Each dynamical system has equal weight; raw MSEs are not pooled across systems. The geometric MSE ratio is computed across matched system--seed pairs (lower is better). A single fixed backbone--Koopman choice is used per system.}"+"\n")
        f.write(r"\label{tab:deepkoop_noise_main}"+"\n")
        f.write(r"\resizebox{\columnwidth}{!}{%"+"\n")
        f.write(r"\begin{tabular}{lccc}"+"\n\\toprule\n")
        f.write(r"$\sigma_v$ & System-level improvement (\%) & Geom. MSE ratio & Wins \\"+"\n\\midrule\n")
        for _, row in main.iterrows():
            f.write(rf"{row.noise:.2f} & ${row.mean_system_improvement_pct:+.1f}\pm {row.std_system_improvement_pct:.1f}$ & {row.geometric_mse_ratio:.3f} & {int(row.wins)}/{int(row.n_pairs)} \\"+"\n")
        f.write(r"\bottomrule"+"\n"+r"\end{tabular}%"+"\n}"+"\n\\end{table}\n")

    with (out / "noise_appendix.tex").open("w", encoding="utf8") as f:
        for system in SYSTEMS:
            subset = pairs[pairs.system.astype(str) == system]
            if subset.empty:
                continue
            bb, koop = CONFIG[system]
            f.write("\\begin{table}[t]\n\\centering\n")
            f.write(rf"\caption{{Observation-noise ablation for {SYSTEM_LATEX[system]}: DeepKoopNet ({BACKBONE_LATEX[bb]}/{KOOP_LATEX[koop]}) versus GRU-KalmanNet. Errors are final-epoch test MSE; summaries report mean $\pm$ sample standard deviation over seeds.}}"+"\n")
            f.write(rf"\label{{tab:noise_{system}}}"+"\n")
            f.write(r"\resizebox{\columnwidth}{!}{%"+"\n")
            f.write(r"\begin{tabular}{llccc}"+"\n\\toprule\n")
            f.write(r"$\sigma_v$ & Seed & GRU MSE & DeepKoopNet MSE & Improvement (\%) \\"+"\n\\midrule\n")
            for noise, block in subset.groupby("noise", sort=True):
                for _, row in block.sort_values("seed").iterrows():
                    f.write(rf"{noise:.2f} & {int(row.seed)} & {row.gru:.2e} & {row.deepkoopnet:.2e} & {row.improvement_percent:+.1f} \\"+"\n")
                s = bysys[(bysys.system == system) & (bysys.noise == noise)].iloc[0]
                f.write(rf"{noise:.2f} & \textbf{{Mean $\pm$ SD}} & {fmt(s.gru_mean, s.gru_std)} & {fmt(s.deepkoop_mean, s.deepkoop_std)} & {s.improvement_from_mean_mse_pct:+.1f} \\"+"\n")
                f.write(r"\midrule"+"\n")
            f.write(r"\bottomrule"+"\n"+r"\end{tabular}%"+"\n}"+"\n\\end{table}\n\n")

    with (out / "noise_methods.tex").open("w", encoding="utf8") as f:
        f.write(r"\paragraph{Sensitivity to observation noise.}"+"\n")
        f.write("We evaluate five dynamical systems at observation-noise standard deviations "
                "$\\sigma_v\\in\\{0.10,0.20\\}$ using seeds 12, 122, and 1254. "
                "For each system, DeepKoopNet uses one fixed backbone--Koopman configuration "
                "selected in earlier experiments; this is not a factorial ablation over "
                "all backbone and Koopman alternatives. The same system--seed--noise blocks "
                "are used for GRU-KalmanNet and DeepKoopNet. We present system-specific final-epoch "
                "test MSE as mean $\\pm$ sample standard deviation over seeds in the appendix. "
                "The compact main-text result aggregates the percentage reductions of mean MSE "
                "across systems with equal system weighting, avoiding pooling raw errors from "
                "dynamical systems with different scales. These are descriptive, rather than "
                "validation-selected checkpoint estimates.\n")

    print(f"Parsed {len(df)} model runs = {len(pairs)} matched pairs")
    print("\nMAIN PAPER:\n", main.to_string(index=False))
    print("\nBY SYSTEM:\n", bysys.to_string(index=False))
    print("\nFiles written to:", out.resolve())

if __name__ == "__main__":
    main()
