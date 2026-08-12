# -*- coding: utf-8 -*-
"""Digest of results.json for manuscript writing."""
import json, io, os, sys, numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "results.json"), encoding="utf-8"))

def agg(rows):
    r2 = [r["R2"] for r in rows]; rm = [r["RMSE"] for r in rows]; ma = [r["MAE"] for r in rows]
    return dict(n=len(rows), mean_R2=np.mean(r2), std_R2=np.std(r2), min_R2=np.min(r2),
                mean_RMSE=np.mean(rm), std_RMSE=np.std(rm), max_RMSE=np.max(rm), mean_MAE=np.mean(ma))

def show_agg(tag, rows):
    a = agg(rows)
    print(f"  {tag}: n={a['n']}  R2 {a['mean_R2']:.5f} ± {a['std_R2']:.5f} (min {a['min_R2']:.4f})  "
          f"RMSE {a['mean_RMSE']:.4f} ± {a['std_RMSE']:.4f} (max {a['max_RMSE']:.4f})  MAE {a['mean_MAE']:.4f}")

def split_show(name, block):
    print(f"[{name}]")
    os = block["one_step"]
    print(f"  one-step: RMSE {os['RMSE']:.4f}  MAE {os['MAE']:.4f}  R2 {os['R2']:.6f}")
    ho = block["rollout_held_out"]["per_scenario"]
    show_agg("held-out ALL", ho)
    show_agg("held-out lam>=0.1", [r for r in ho if r["lambda"] >= 0.1])
    show_agg("held-out lam=0", [r for r in ho if r["lambda"] == 0.0])
    rs = block["rollout_random_suite"]["per_scenario"]
    show_agg("random ALL", rs)
    show_agg("random lam>=0.05", [r for r in rs if r["lambda"] >= 0.05])
    show_agg("random lam<0.05", [r for r in rs if r["lambda"] < 0.05])
    fx = block["rollout_fixed_scenarios"]["per_scenario"]
    for r in fx:
        print(f"  fixed ({r['xi']},{r['lambda']}): RMSE {r['RMSE']:.4f} MAE {r['MAE']:.4f} R2 {r['R2']:.6f}")
    show_agg("fixed AGG", fx)

print("== R0 ==");  print("  ", {k: round(v,6) for k,v in R["R0"].items()})

print("== MAIN ==");  split_show("main", R["main_model"])
print("  one-step per-compartment:")
for c in R["main_model"]["one_step_per_compartment"]:
    print(f"    {c['compartment']}: RMSE {c['RMSE']:.4f} MAE {c['MAE']:.4f} R2 {c['R2']:.6f} nRMSE% {c['nRMSE_percent']:.3f} mean {c['mean_true']:.3f}")
print("  rollout per-compartment (random suite):")
for c in R["main_model"]["rollout_random_suite"]["per_compartment"]:
    print(f"    {c['compartment']}: RMSE {c['RMSE']:.4f} MAE {c['MAE']:.4f} R2 {c['R2']:.4f} nRMSE% {c['nRMSE_percent']:.2f} mean {c['mean_true']:.3f}")

print("== ABLATION no-rollout-FT ==");  split_show("noFT", R["ablation_no_rollout_ft"])
print("== ABLATION raw-delta ==");      split_show("raw", R["ablation_raw_delta"])
print("== ABLATION log-abs ==");        split_show("logabs", R["ablation_log_abs"])
print("== BASELINE LSTM ==");           split_show("lstm", R["baseline_lstm"])
print("== BASELINE GRU ==");            split_show("gru", R["baseline_gru"])

print("== TRAINING COSTS ==")
for k, v in R["training_costs"].items():
    print(f"  {k}: pretrain {v['pretrain_s']:.1f}s  finetune {v['finetune_s']:.1f}s  params {v['n_params']}")

print("== HORIZON DEGRADATION (main, random suite) ==")
for r in R["horizon_degradation"]:
    print(f"  H={r['horizon_steps']:4d} ({r['horizon_days']:.1f} d): R2 {r['mean_R2']:.5f} ± {r['std_R2']:.5f}   RMSE {r['mean_RMSE']:.4f} ± {r['std_RMSE']:.4f}")

print("== EXTRAPOLATION ==")
for r in R["extrapolation"]["per_scenario"]:
    print(f"  (xi={r['xi']}, lam={r['lambda']}): RMSE {r['RMSE']:.4f} MAE {r['MAE']:.4f} R2 {r['R2']:.6f}")
print("== LONG HORIZON T=60 ==")
for r in R["long_horizon_T60"]["per_scenario"]:
    print(f"  (xi={r['xi']}, lam={r['lambda']}): RMSE {r['RMSE']:.4f} MAE {r['MAE']:.4f} R2 {r['R2']:.6f}")

print("== TIMING =="); print(json.dumps(R["timing"], indent=1))
print("== SENSITIVITY ==")
print("  base:", {k: round(v,6) for k,v in R["sensitivity_OAT"]["base_summary"].items() if k.startswith(('final','peak'))})
for r in R["sensitivity_OAT"]["rows"]:
    print(f"  {r['parameter']:8s} base {r['base_value']:.3e}  FB-10% {r['final_burden_minus10']:.4e}  FB+10% {r['final_burden_plus10']:.4e}  elasticity {r['elasticity_final_burden']:+.3f}")
print("== DATA GEN =="); print(f"  {R['data_generation_seconds']:.2f}s for 80 trajectories")
print("== ENV =="); print("  ", R["environment"])
