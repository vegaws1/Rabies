# Tempered Fractional Rabies Dynamics with Deep Neural Surrogate Modeling

Reference implementation and complete numerical results for the paper

> *Tempered Fractional Rabies Dynamics with Deep Neural Surrogate Modeling:
> Analysis, Computation, and Prediction.*
> M. N. Sallami, O. Ben Fredj, P. Agarwal, O. Naifar. Neural Networks.

This repository is the dedicated, permanent home of the code associated with
the article. It contains the tempered predictor–corrector solver for the
eight-compartment human–dog SEIR–SEIV rabies model, the deep neural surrogate
(log-state increment prediction with one-step pretraining and differentiable
rollout fine-tuning), the scripts that regenerate **every table and figure**
reported in the paper, and the generated outputs themselves, so every reported
number can be inspected directly without re-running anything.

## Contents

| File / folder | Purpose |
|---|---|
| `rabies_surrogate.py` | Original auto-improving pipeline: solver, data generation, two-stage training, staged configuration search. |
| `revision_experiments.py` | Full experimental protocol of the paper: solver validation, ξ/λ studies, R₀ computation, main training, ablations, expanded free-run test suites (held-out + random), per-compartment metrics, multi-horizon degradation, out-of-range extrapolation, LSTM/GRU baselines, runtime measurements, one-at-a-time parameter sensitivity, and all figures. |
| `extras.py` | Deterministic re-run of the main variant (asserts bit-exact reproduction of the recorded one-step metrics) computing the tempered-subset per-compartment and horizon tables. |
| `digest.py` | Prints a compact human-readable summary of `outputs/results.json`. |
| `outputs/` | All generated results: `results.json` (every metric in the paper), `extras.json`, per-table CSV exports, and the trained model checkpoint `surrogate_full.pt`. |
| `figures/` | All paper figures (300 dpi PNG). |
| `requirements.txt` | Pinned dependency versions used for the paper. |

## Reproducing the paper

```bash
pip install -r requirements.txt
python revision_experiments.py   # regenerates outputs/ and figures/  (a few minutes on CPU)
python extras.py                 # tempered-subset tables (verifies bit-exact reproduction first)
python digest.py                 # prints a summary of all results
```

All randomness is controlled by fixed seeds (`SEED = 42` for data/training,
`123` for the evaluation suites); on a CPU build of PyTorch the results are
bit-reproducible. No GPU is required.

## Mapping outputs to the paper

| Paper item | Source |
|---|---|
| Table 3 (mesh refinement) | `outputs/validation_results.csv` |
| Tables 4–5 (ξ / λ studies) | `outputs/xi_summary.csv`, `outputs/lambda_summary.csv` |
| R₀ values (Remark 4.7) | `outputs/results.json` → `R0` |
| Tables 6–7 (one-step, per compartment) | `outputs/results.json` → `main_model` |
| Tables 8–9 (benchmark + expanded rollout) | `outputs/results.json` → `main_model.rollout_*` |
| Table 10 (per-compartment rollout) | `outputs/results.json` + `outputs/extras.json` |
| Table 11, Figure 5 (horizons) | `outputs/horizon_degradation.csv`, `outputs/extras.json` |
| Table 12 (ablations) | `outputs/results.json` → `ablation_*` |
| Table 13 (LSTM/GRU baselines) | `outputs/results.json` → `baseline_*`, `training_costs` |
| Table 14, Figure 6 (extrapolation) | `outputs/extrapolation.csv`, `outputs/results.json` → `long_horizon_T60` |
| Table 15 (runtime) | `outputs/results.json` → `timing` |
| Table 16 (parameter sensitivity) | `outputs/sensitivity_OAT.csv` |

## Requirements

Python ≥ 3.10 with `numpy`, `scipy`, `matplotlib`, `torch` (CPU is sufficient).
Exact versions are pinned in `requirements.txt`.

## Citation

If you use this code, please cite the paper above.
