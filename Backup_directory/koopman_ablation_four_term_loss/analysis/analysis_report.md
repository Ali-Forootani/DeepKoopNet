# DeepKoopNet Koopman Ablation Results

**Protocol:** paired seeds; the identity model is the reference. Positive improvement means lower error than identity. Run selection is based on validation MSE (per the corrected training script); statistical significance is not inferred from three seeds.

**Important design caveat:** the corrected Python script uses `isinstance(model, DeepKoopNet)` inside `compute_loss`. Consequently, if all variants instantiate `DeepKoopNet` as in the supplied code, the four-term loss is applied to identity, unconstrained and permode, despite the different wording in the shell-script comment. Verify the exact Python file used on HPC.

## Completeness

18/27 expected system/seed/variant results found.

Missing:
- lorenz, seed=12, identity
- lorenz, seed=12, unconstrained
- lorenz, seed=12, permode
- lorenz, seed=122, identity
- lorenz, seed=122, unconstrained
- lorenz, seed=122, permode
- lorenz, seed=1254, identity
- lorenz, seed=1254, unconstrained
- lorenz, seed=1254, permode

## Test performance by system (mean ± sample SD over seeds)

| System | Variant | N seeds | test_mse |
|---|---|---:|---:|
| duffing | identity | 3 | 2.2724e-05 ± 1.6067e-05 |
| duffing | permode | 3 | 2.7089e-05 ± 2.5413e-05 |
| duffing | unconstrained | 3 | 2.1837e-05 ± 1.7030e-05 |
| vdp | identity | 3 | 1.9459e-05 ± 8.3103e-06 |
| vdp | permode | 3 | 1.9558e-05 ± 8.2750e-06 |
| vdp | unconstrained | 3 | 2.7310e-05 ± 2.1762e-05 |

## Matched comparisons against identity

| System | Comparison | Pairs | Wins/ties/losses | Mean paired improvement (%) | Improvement of group means (%) |
|---|---|---:|---:|---:|---:|
| duffing | unconstrained | 3 | 3/0/0 | +9.00 | +3.90 |
| vdp | unconstrained | 3 | 2/0/1 | -27.33 | -40.35 |
| duffing | permode | 3 | 2/0/1 | -5.02 | -19.21 |
| vdp | permode | 3 | 2/0/1 | -0.53 | -0.51 |

**Interpretation:** these are descriptive results with only three matched random seeds, not evidence of statistical significance. A favorable test MSE after retrospectively choosing the best variant must not be treated as an unbiased model-selection result.

## Operator diagnostics

The CSV `koopman_matrix_diagnostics.csv` reports spectral radius, operator norm, off-diagonal coupling ratio and singular-value spread. For general nonsymmetric ODO operators, singular values are not necessarily eigenvalues.

