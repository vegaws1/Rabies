# -*- coding: utf-8 -*-
"""Deterministic re-run of the main variant to compute additional subset tables.
Asserts exact reproduction of the recorded one-step metrics before reporting."""
import json, io, os, sys, random
import numpy as np
import torch

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import revision_experiments as rx

R = json.load(open(os.path.join(rx.OUT_DIR, "results.json"), encoding="utf-8"))
cfg = rx.Config()

random.seed(rx.SEED); np.random.seed(rx.SEED); torch.manual_seed(rx.SEED)
trajs = rx.generate_trajectories(cfg.n_traj, 40.0, cfg.N, (0.65, 0.75, 0.85, 0.95), (0.0, 0.10, 0.20, 0.30))
data_split = rx.split_trajectories(trajs)
train_tr, val_tr, test_tr = data_split

random.seed(123); np.random.seed(123)
random_suite = []
for _ in range(20):
    xi = float(np.random.uniform(0.65, 0.95))
    lam = float(np.random.uniform(0.0, 0.30))
    pars = rx.sample_random_params(rx.BASE_PARAMS, scale=0.12)
    x0 = rx.sample_random_x0(rx.BASE_X0, scale=0.20)
    random_suite.append(rx.make_scenario(xi, lam, pars=pars, x0=x0))
fixed_scenarios = [rx.make_scenario(0.85, 0.10), rx.make_scenario(0.95, 0.30), rx.make_scenario(0.85, 0.20)]

v = rx.train_variant("full_log_delta", "log_delta", "mlp", data_split, cfg)
one_step, _ = rx.evaluate_one_step(v["model"], test_tr, cfg.history_steps, v["x_scaler"], v["y_scaler"], "log_delta")
ref = R["main_model"]["one_step"]
print("reproduced one-step:", one_step)
print("recorded  one-step:", ref)
assert abs(one_step["RMSE"] - ref["RMSE"]) < 1e-6, "REPRODUCTION MISMATCH - do not use extras"
print("REPRODUCTION OK")

tempered = [tr for tr in random_suite if tr["lam"] >= 0.05]
print(f"tempered subset n={len(tempered)}")

out = {}
res_t = rx.rollout_metrics_suite(v["model"], tempered, cfg.history_steps, v["x_scaler"], v["y_scaler"], "log_delta", collect_states=True)
out["tempered_subset_aggregate"] = res_t["aggregate"]
out["tempered_subset_per_compartment"] = res_t["per_compartment"]
print("== per-compartment rollout, tempered subset (lam>=0.05, n=18) ==")
for c in res_t["per_compartment"]:
    print(f"  {c['compartment']}: RMSE {c['RMSE']:.4f} MAE {c['MAE']:.4f} R2 {c['R2']:.4f} nRMSE% {c['nRMSE_percent']:.2f} mean {c['mean_true']:.3f}")

hor_t = rx.horizon_degradation(v["model"], tempered, cfg.history_steps, v["x_scaler"], v["y_scaler"], "log_delta")
out["horizon_degradation_tempered"] = hor_t
print("== horizon degradation, tempered subset ==")
for r in hor_t:
    print(f"  H={r['horizon_steps']:4d} ({r['horizon_days']:.1f} d): R2 {r['mean_R2']:.5f} ± {r['std_R2']:.5f}   RMSE {r['mean_RMSE']:.4f} ± {r['std_RMSE']:.4f}")

with open(os.path.join(rx.OUT_DIR, "extras.json"), "w", encoding="utf-8") as f:
    json.dump(rx.to_py(out), f, indent=2)
print("saved extras.json")
