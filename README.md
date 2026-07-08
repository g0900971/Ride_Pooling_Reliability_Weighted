# Replication Package — Ride-Pooling under Pick-up Time Uncertainty

Replication package for:

> **Ride-Pooling under Pick-up Time Uncertainty: A Reliability-Weighted Optimization
> Approach for Mobility-on-Demand Systems.**
> Dongling Rong, Li Xiao, Meilin Zhang.
> *European Journal of Operational Research* (under review; manuscript EJOR-D-26-01364).

The package contains the full implementation of the two-stage reliability-weighted
dispatch framework, all seven benchmark models, every experiment script used in the
paper and its Online Supplement, the test suite, and the raw and aggregated results.

## Requirements

- Python ≥ 3.10 (NumPy, SciPy, matplotlib, pytest; see `requirements.txt`)
- [Gurobi](https://www.gurobi.com) ≥ 12.0 with a valid license (free academic
  licenses available); the paper's experiments were run with Gurobi 13.0.1
- Hardware used in the paper: Intel Core Ultra 9 185H, 16 GB RAM

```bash
pip install -r requirements.txt
python -m pytest tests/          # 485+ tests; verifies the installation
```

## Layout

| Path | Contents |
|---|---|
| `src/models/` | Stage-1 hailing and Stage-2 pooling MIPs, plus all benchmarks: greedy, feasibility-aware greedy, SAA, deterministic, predecessor (Rong et al. 2024 + naive pooling), RTV (Alonso-Mora et al. 2017 style), joint Stage-1+2 |
| `src/dispatch/` | Single-epoch and rolling-horizon dispatch loops |
| `src/clustering.py` | Agglomerative order batching (Section 3.1) |
| `src/speed_distribution.py` | Empirical unit-distance travel-time distributions (platform-calibrated) |
| `src/evaluation/` | Out-of-sample Monte Carlo evaluation; probabilistic cancellation laws |
| `experiments/` | One script per experiment (see mapping below) |
| `tests/` | pytest suite |
| `results/revision2/` | Raw + aggregated CSVs, config/environment logs, and figures for every table in the paper produced during the revision |
| `results/raw/` | Raw outputs of the original submission's experiments |

## Reproducing the paper's tables and figures

Every script accepts a random seed; base seed 42 (incremented per replication)
reproduces the published numbers exactly. Config and environment are logged as
JSON next to each output.

| Paper item | Command |
|---|---|
| Table 3 (order batching) | `python experiments/run_all_experiments.py` |
| Table 4 (rolling-horizon benchmark, K=1, 7 models) | `python experiments/table4_k1_final.py` |
| Section 4.3 / Figure 3 (coverage–reliability frontier) | `python experiments/frontier_experiments.py --cluster-count 1` |
| Predecessor benchmark + K=1 isolation | `python experiments/predecessor_benchmark.py`, `python experiments/k1_isolation.py` |
| RTV benchmark (quality + scalability) | `python experiments/rtv_benchmark.py` |
| Clustering sensitivity (EC.6) | `python experiments/clustering_sensitivity.py --study all` |
| Probabilistic cancellation (EC.6) | `python experiments/probabilistic_cancellation_eval.py` |
| Rolling OOS incl. predecessor (EC.6) | `python experiments/rolling_oos_predecessor_eval.py` |
| Out-of-sample evaluation (Table EC.9) | `python experiments/oos_all_models_eval.py` |
| Scalability & sensitivity (EC.4–EC.5) | `python experiments/run_scalability_remedies.py`, `python experiments/run_sensitivity.py` |

Rolling-horizon runs complete in seconds to minutes on a laptop; the full
clustering study takes ~1 hour.

## Data

Travel-time distributions and the fare schedule are calibrated from operational
data of a major Mobility-on-Demand platform; the calibrated distributions are
embedded in `src/speed_distribution.py`. The underlying raw trip records cannot
be redistributed. All demand instances are synthetic and fully regenerable from
the seeds.

## License

Code: MIT (see `LICENSE`). Result files are provided for verification of the
published numbers.
