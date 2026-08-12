# -*- coding: utf-8 -*-
"""
Extended revision experiments for the tempered fractional rabies surrogate paper.
Builds directly on the original pipeline (code.txt) and adds:
  E0  Deterministic solver studies (validation, xi/lambda grids), R0, figures (large fonts)
  E1  Main pipeline training (log-increment + rollout fine-tuning) with stage timings
  E2  Ablations: (a) no rollout FT, (b) raw-state increments, (c) log-state absolute targets
  E3  Expanded rollout evaluation: 12 held-out + 20 random scenarios, mean+-std,
      per-compartment metrics, multi-horizon degradation
  E4  Extrapolation beyond the training range (xi, lambda, horizon)
  E5  LSTM / GRU baselines (parameter-matched, same two-stage protocol)
  E6  Timing: solver vs sequential surrogate vs batched surrogate
  E7  One-at-a-time sensitivity of epidemiological rate parameters
All outputs saved incrementally to outputs/ as JSON + CSV; figures to figures/.
"""

import os
import json
import math
import time
import copy
import random
import platform
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import gammainc, gamma as gamma_fn

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

SEED = 42
DEVICE = "cpu"
STATE_NAMES = ["Uh", "Eh", "Ih", "Rh", "Sd", "Ed", "Id", "Vd"]
NUM_STATES = len(STATE_NAMES)
PARAM_KEYS = ["beta_h1", "beta_h2", "beta_d", "phi_d", "rho_h", "rho_d"]

plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "legend.fontsize": 12,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "lines.linewidth": 2.0,
    "figure.dpi": 100,
    "savefig.dpi": 300,
})

BASE_PARAMS = {
    "Lambda_h": 0.078,
    "omega_h": 1.0 / (5.0 * 365.0),
    "beta_h1": 4.0e-6,
    "beta_h2": 8.0e-6,
    "mu_h": 1.0 / (70.0 * 365.0),
    "phi_h": 0.18,
    "rho_h": 1.0 / 60.0,
    "sigma_h": 1.0 / 7.0,
    "Lambda_d": 0.91,
    "beta_d": 6.0e-6,
    "omega_d": 1.0 / 365.0,
    "phi_d": 0.0030,
    "mu_d": 1.0 / (3.0 * 365.0),
    "rho_d": 1.0 / 35.0,
    "sigma_d": 1.0 / 7.0,
}
BASE_X0 = np.array([1800.0, 25.0, 3.0, 60.0, 900.0, 35.0, 6.0, 220.0], dtype=float)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def to_py(o):
    if isinstance(o, dict):
        return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


RESULTS = {}

def save_results():
    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(to_py(RESULTS), f, indent=2)


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")


# ============================================================
# Solver (identical to original)
# ============================================================
def rabies_rhs(X: np.ndarray, pars: Dict[str, float]) -> np.ndarray:
    Uh, Eh, Ih, Rh, Sd, Ed, Id, Vd = X
    dUh = pars["Lambda_h"] + pars["omega_h"] * Rh - pars["beta_h1"] * Uh * Ih - pars["beta_h2"] * Uh * Id - pars["mu_h"] * Uh
    dEh = pars["beta_h1"] * Uh * Ih + pars["beta_h2"] * Uh * Id - (pars["phi_h"] + pars["rho_h"] + pars["mu_h"]) * Eh
    dIh = pars["rho_h"] * Eh - (pars["mu_h"] + pars["sigma_h"]) * Ih
    dRh = pars["phi_h"] * Eh - (pars["omega_h"] + pars["mu_h"]) * Rh
    dSd = pars["Lambda_d"] - pars["beta_d"] * Sd * Id + pars["omega_d"] * Vd - (pars["phi_d"] + pars["mu_d"]) * Sd
    dEd = pars["beta_d"] * Sd * Id - (pars["rho_d"] + pars["mu_d"]) * Ed
    dId = pars["rho_d"] * Ed - (pars["mu_d"] + pars["sigma_d"]) * Id
    dVd = pars["phi_d"] * Sd - (pars["omega_d"] + pars["mu_d"]) * Vd
    return np.array([dUh, dEh, dIh, dRh, dSd, dEd, dId, dVd], dtype=float)


def tempered_interval_weight(xi, lam, left, right):
    if right <= left:
        return 0.0
    if lam == 0.0:
        return (right ** xi - left ** xi) / xi
    return (gamma_fn(xi) / (lam ** xi)) * (gammainc(xi, lam * right) - gammainc(xi, lam * left))


def all_tempered_weights(n_plus_1, h, xi, lam):
    n = n_plus_1 - 1
    out = np.zeros(n_plus_1, dtype=float)
    for j in range(n_plus_1):
        out[j] = tempered_interval_weight(xi, lam, (n - j) * h, (n + 1 - j) * h)
    return out


def tempered_pc_solver(T, N, x0, pars, xi, lam, a=0.0):
    t = np.linspace(a, T, N + 1)
    h = (T - a) / N
    gamma_xi = gamma_fn(xi)
    X = np.zeros((N + 1, NUM_STATES), dtype=float)
    X[0] = np.maximum(x0, 0.0)
    F = np.zeros_like(X)
    F[0] = rabies_rhs(X[0], pars)
    for n in range(N):
        B = all_tempered_weights(n + 1, h, xi, lam)
        pred = math.exp(-lam * (t[n + 1] - a)) * x0 + (B[:, None] * F[:n + 1]).sum(axis=0) / gamma_xi
        pred = np.maximum(pred, 0.0)
        if n == 0:
            corr = math.exp(-lam * (t[n + 1] - a)) * x0 + (B[n] * rabies_rhs(pred, pars)) / gamma_xi
        else:
            corr = math.exp(-lam * (t[n + 1] - a)) * x0 + ((B[:n, None] * F[:n]).sum(axis=0) + B[n] * rabies_rhs(pred, pars)) / gamma_xi
        X[n + 1] = np.maximum(corr, 0.0)
        F[n + 1] = rabies_rhs(X[n + 1], pars)
    return t, X


# ============================================================
# E0: deterministic studies
# ============================================================
def relative_l2_error(x_num, x_ref):
    return float(np.linalg.norm(x_num - x_ref) / (np.linalg.norm(x_ref) + 1e-12))


def validation_study(T=40.0, xi=0.85, lam=0.15):
    step_list = [100, 200, 400, 800]
    ref_factor = 8
    rows = []
    for N in step_list:
        _, xn = tempered_pc_solver(T, N, BASE_X0, BASE_PARAMS, xi, lam)
        _, xr = tempered_pc_solver(T, ref_factor * N, BASE_X0, BASE_PARAMS, xi, lam)
        xr = xr[::ref_factor]
        rows.append({"N": N, "h": T / N, "rel_L2_error": relative_l2_error(xn, xr)})
    for k in range(1, len(rows)):
        rows[k]["estimated_order"] = math.log((rows[k - 1]["rel_L2_error"] + 1e-16) / (rows[k]["rel_L2_error"] + 1e-16)) / math.log(rows[k - 1]["h"] / rows[k]["h"])
    return rows


def summarize_traj(t, X, xi, lam):
    burden = X[:, 1] + X[:, 2] + X[:, 5] + X[:, 6]
    k = int(np.argmax(burden))
    return {
        "xi": float(xi), "lambda": float(lam),
        "peak_burden": float(burden[k]), "peak_time": float(t[k]),
        "final_burden": float(burden[-1]),
        "final_human_infected": float(X[-1, 2]),
        "final_dog_infected": float(X[-1, 6]),
        "final_vaccinated_dogs": float(X[-1, 7]),
    }


def compute_R0(pars):
    Uh_star = pars["Lambda_h"] / pars["mu_h"]
    Sd_star = pars["Lambda_d"] * (pars["omega_d"] + pars["mu_d"]) / (
        pars["mu_d"] * (pars["phi_d"] + pars["omega_d"] + pars["mu_d"]))
    Vd_star = pars["phi_d"] * Sd_star / (pars["omega_d"] + pars["mu_d"])
    R0_d = pars["beta_d"] * Sd_star * pars["rho_d"] / (
        (pars["rho_d"] + pars["mu_d"]) * (pars["mu_d"] + pars["sigma_d"]))
    R0_h = pars["beta_h1"] * Uh_star * pars["rho_h"] / (
        (pars["phi_h"] + pars["rho_h"] + pars["mu_h"]) * (pars["mu_h"] + pars["sigma_h"]))
    return {
        "Uh_star": Uh_star, "Sd_star": Sd_star, "Vd_star": Vd_star,
        "R0_dog": R0_d, "R0_human": R0_h, "R0": max(R0_d, R0_h),
    }


def plot_states_grid(trajectories, varying, fixed_label, fname_prefix):
    for i, name in enumerate(STATE_NAMES):
        plt.figure(figsize=(8, 5.5))
        for key, (t, X) in trajectories.items():
            sym = r"$\xi$" if varying == "xi" else r"$\lambda$"
            plt.plot(t, X[:, i], label=f"{sym} = {key}")
        plt.xlabel("Time (days)")
        plt.ylabel(f"{name[0]}$_{{{name[1]}}}$(t)  (individuals)")
        plt.title(f"{name[0]}$_{{{name[1]}}}$(t) for different {'$\\xi$' if varying=='xi' else '$\\lambda$'} ({fixed_label})")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, f"{fname_prefix}_{name}.png"))
        plt.close()


def run_E0():
    log("E0: validation study ...")
    val = validation_study()
    RESULTS["validation_results"] = val
    write_csv(os.path.join(OUT_DIR, "validation_results.csv"), val)

    log("E0: xi grid ...")
    xi_rows, xi_trajs = [], {}
    for xi in (0.65, 0.80, 0.95):
        t, X = tempered_pc_solver(60.0, 800, BASE_X0, BASE_PARAMS, xi, 0.15)
        xi_rows.append(summarize_traj(t, X, xi, 0.15))
        xi_trajs[xi] = (t, X)
    RESULTS["xi_summary"] = xi_rows
    write_csv(os.path.join(OUT_DIR, "xi_summary.csv"), xi_rows)
    plot_states_grid(xi_trajs, "xi", r"$\lambda=0.15$", "rabies_xi_compare")

    log("E0: lambda grid ...")
    lam_rows, lam_trajs = [], {}
    for lam in (0.0, 0.10, 0.25):
        t, X = tempered_pc_solver(60.0, 800, BASE_X0, BASE_PARAMS, 0.85, lam)
        lam_rows.append(summarize_traj(t, X, 0.85, lam))
        lam_trajs[lam] = (t, X)
    RESULTS["lambda_summary"] = lam_rows
    write_csv(os.path.join(OUT_DIR, "lambda_summary.csv"), lam_rows)
    plot_states_grid(lam_trajs, "lambda", r"$\xi=0.85$", "rabies_lambda_compare")

    log("E0: R0 ...")
    RESULTS["R0"] = compute_R0(BASE_PARAMS)
    save_results()
    log(f"E0 done. R0 = {RESULTS['R0']['R0']:.6f} (dog {RESULTS['R0']['R0_dog']:.6f}, human {RESULTS['R0']['R0_human']:.6f})")


# ============================================================
# Data generation / features (identical logic to original)
# ============================================================
def sample_random_params(base, scale=0.15):
    p = dict(base)
    for k in ["beta_h1", "beta_h2", "beta_d", "phi_h", "rho_h", "phi_d", "rho_d", "omega_d"]:
        p[k] = base[k] * (1.0 + np.random.uniform(-scale, scale))
    for k in ["mu_h", "mu_d", "sigma_h", "sigma_d", "omega_h", "Lambda_h", "Lambda_d"]:
        p[k] = base[k] * (1.0 + np.random.uniform(-0.10, 0.10))
    return p


def sample_random_x0(base_x0, scale=0.20):
    return np.maximum(base_x0 * (1.0 + np.random.uniform(-scale, scale, size=base_x0.shape)), 1e-6)


def generate_trajectories(num_trajectories, T, N, xi_choices, lam_choices):
    out = []
    for _ in range(num_trajectories):
        xi = float(random.choice(xi_choices))
        lam = float(random.choice(lam_choices))
        pars = sample_random_params(BASE_PARAMS, scale=0.12)
        x0 = sample_random_x0(BASE_X0, scale=0.20)
        t, X = tempered_pc_solver(T, N, x0, pars, xi, lam)
        out.append({"t": t, "X": X, "xi": xi, "lam": lam, "pars": pars, "x0": x0})
    return out


def make_scenario(xi, lam, T=40.0, N=180, pars=None, x0=None):
    pars = dict(BASE_PARAMS if pars is None else pars)
    x0 = np.array(BASE_X0 if x0 is None else x0, dtype=float)
    t, X = tempered_pc_solver(T, N, x0, pars, xi, lam)
    return {"t": t, "X": X, "xi": float(xi), "lam": float(lam), "pars": pars, "x0": x0}


# --- target-mode transforms -------------------------------------------------
# mode in {"log_delta", "raw_delta", "log_abs"}
def fwd_transform(X, mode):
    if mode.startswith("log"):
        return np.log1p(np.maximum(X, 0.0))
    return np.maximum(X, 0.0)


def inv_transform(Z, mode):
    if mode.startswith("log"):
        return np.maximum(np.expm1(Z), 0.0)
    return np.maximum(Z, 0.0)


def build_feature(Zhist, n, history_steps, t_curr, h, xi, lam, pars):
    blocks = []
    for k in range(history_steps):
        idx = max(0, n - history_steps + 1 + k)
        blocks.append(Zhist[idx])
    pars_feat = np.array([pars[k] for k in PARAM_KEYS], dtype=float)
    return np.concatenate(blocks + [np.array([t_curr, h, xi, lam], dtype=float), pars_feat])


def make_one_step_arrays(trajectories, history_steps, mode):
    Xs, Ys = [], []
    for tr in trajectories:
        t, xi, lam, pars = tr["t"], tr["xi"], tr["lam"], tr["pars"]
        Z = fwd_transform(tr["X"], mode)
        h = t[1] - t[0]
        for n in range(len(t) - 1):
            feat = build_feature(Z, n, history_steps, t[n], h, xi, lam, pars)
            if mode == "log_abs":
                target = Z[n + 1]
            else:
                target = Z[n + 1] - Z[n]
            Xs.append(feat)
            Ys.append(target)
    return np.asarray(Xs, dtype=np.float32), np.asarray(Ys, dtype=np.float32)


def split_trajectories(trajectories, train_ratio=0.70, val_ratio=0.15):
    idx = np.arange(len(trajectories))
    np.random.shuffle(idx)
    trajectories = [trajectories[i] for i in idx]
    n = len(trajectories)
    n_train = int(train_ratio * n)
    n_val = int(val_ratio * n)
    return (trajectories[:n_train],
            trajectories[n_train:n_train + n_val],
            trajectories[n_train + n_val:])


class StandardScalerNP:
    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8
        return self
    def transform(self, X):
        return (X - self.mean_) / self.std_
    def inverse_transform(self, X):
        return X * self.std_ + self.mean_
    def to_torch(self, device=DEVICE):
        self.mean_t = torch.tensor(self.mean_, dtype=torch.float32, device=device)
        self.std_t = torch.tensor(self.std_, dtype=torch.float32, device=device)
        return self
    def inverse_transform_torch(self, X_s):
        return X_s * self.std_t + self.mean_t


# ============================================================
# Models
# ============================================================
class ResidualMLP(nn.Module):
    def __init__(self, in_dim, out_dim=NUM_STATES, hidden=(256, 256, 128), dropout=0.05):
        super().__init__()
        layers = []
        prev = in_dim
        for hh in hidden:
            layers += [nn.Linear(prev, hh), nn.ReLU(), nn.Dropout(dropout)]
            prev = hh
        layers += [nn.Linear(prev, out_dim)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)


class RecurrentSurrogate(nn.Module):
    """LSTM/GRU baseline consuming the same flat feature vector as the MLP.
    The first history_steps*NUM_STATES entries are reshaped into a sequence; the
    trailing context (t, h, xi, lambda, params) is appended to every timestep."""
    def __init__(self, rnn_type, history_steps=8, state_dim=NUM_STATES, ctx_dim=10, hidden=160):
        super().__init__()
        self.hs = history_steps
        self.sd = state_dim
        self.cd = ctx_dim
        in_per_step = state_dim + ctx_dim
        if rnn_type == "lstm":
            self.rnn = nn.LSTM(in_per_step, hidden, batch_first=True)
        else:
            self.rnn = nn.GRU(in_per_step, hidden, batch_first=True)
        self.head = nn.Linear(hidden, state_dim)
    def forward(self, x):
        B = x.shape[0]
        seq = x[:, : self.hs * self.sd].reshape(B, self.hs, self.sd)
        ctx = x[:, self.hs * self.sd:].unsqueeze(1).expand(B, self.hs, self.cd)
        out, _ = self.rnn(torch.cat([seq, ctx], dim=2))
        return self.head(out[:, -1, :])


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ============================================================
# Training (identical protocol to original)
# ============================================================
def regression_metrics(y_true, y_pred):
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2) + 1e-12)
    return {"RMSE": rmse, "MAE": mae, "R2": 1.0 - ss_res / ss_tot}


def per_compartment_metrics(y_true, y_pred):
    rows = []
    for i, name in enumerate(STATE_NAMES):
        m = regression_metrics(y_true[:, i:i + 1], y_pred[:, i:i + 1])
        m["compartment"] = name
        m["mean_true"] = float(np.mean(y_true[:, i]))
        m["nRMSE_percent"] = 100.0 * m["RMSE"] / (float(np.mean(np.abs(y_true[:, i]))) + 1e-12)
        rows.append(m)
    return rows


def make_dataloaders(trainX, trainY, valX, valY, batch_size):
    class DS(Dataset):
        def __init__(self, X, Y):
            self.X = torch.tensor(X, dtype=torch.float32)
            self.Y = torch.tensor(Y, dtype=torch.float32)
        def __len__(self):
            return len(self.X)
        def __getitem__(self, i):
            return self.X[i], self.Y[i]
    return (DataLoader(DS(trainX, trainY), batch_size=batch_size, shuffle=True),
            DataLoader(DS(valX, valY), batch_size=batch_size, shuffle=False))


def train_one_step(model, train_loader, val_loader, epochs, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    loss_fn = nn.MSELoss()
    best_state, best_val, bad = None, float("inf"), 0
    hist = {"train_loss": [], "val_loss": []}
    for _ in range(epochs):
        model.train()
        tr_loss, ntr = 0.0, 0
        for xb, yb in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_loss += loss.item() * len(xb)
            ntr += len(xb)
        tr_loss /= max(1, ntr)
        model.eval()
        va_loss, nva = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                loss = loss_fn(model(xb), yb)
                va_loss += loss.item() * len(xb)
                nva += len(xb)
        va_loss /= max(1, nva)
        sch.step(va_loss)
        hist["train_loss"].append(tr_loss)
        hist["val_loss"].append(va_loss)
        if va_loss < best_val:
            best_val, bad = va_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 10:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist, best_val


def build_feature_torch(hist, t_curr, h, xi, lam, pars):
    t_t = torch.tensor([t_curr, h, xi, lam], dtype=torch.float32)
    pars_feat = torch.tensor([pars[k] for k in PARAM_KEYS], dtype=torch.float32)
    return torch.cat(list(hist) + [t_t, pars_feat])


def rollout_loss_batch(model, batch_trajs, x_scaler, y_scaler, history_steps, rollout_steps, mode):
    losses = []
    mse = nn.MSELoss()
    x_scaler.to_torch()
    y_scaler.to_torch()
    for tr in batch_trajs:
        t = tr["t"]
        Z = torch.tensor(fwd_transform(tr["X"], mode), dtype=torch.float32)
        xi, lam, pars = tr["xi"], tr["lam"], tr["pars"]
        h = t[1] - t[0]
        max_start = len(t) - rollout_steps - 1
        if max_start <= history_steps:
            continue
        n0 = random.randint(history_steps - 1, max_start)
        hist = [Z[max(0, n0 - history_steps + 1 + k)].clone() for k in range(history_steps)]
        step_losses = []
        for j in range(rollout_steps):
            feat = build_feature_torch(hist, t[n0 + j], h, xi, lam, pars)
            feat_s = (feat - x_scaler.mean_t) / x_scaler.std_t
            pred_s = model(feat_s.unsqueeze(0)).squeeze(0)
            pred = y_scaler.inverse_transform_torch(pred_s)
            if mode == "log_abs":
                z_next_pred = pred
            else:
                z_next_pred = hist[-1] + pred
            step_losses.append(mse(z_next_pred, Z[n0 + j + 1]))
            hist = hist[1:] + [z_next_pred.detach()]
        if step_losses:
            losses.append(torch.stack(step_losses).mean())
    if not losses:
        return torch.tensor(0.0, requires_grad=True)
    return torch.stack(losses).mean()


def fine_tune_rollout(model, train_trajs, val_trajs, x_scaler, y_scaler, history_steps,
                      rollout_steps, epochs, lr, mode, batch_traj=12):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_state, best_val, bad = None, float("inf"), 0
    hist = {"train_loss": [], "val_loss": []}
    train_trajs = list(train_trajs)
    for _ in range(epochs):
        model.train()
        random.shuffle(train_trajs)
        batch_losses = []
        for i in range(0, len(train_trajs), batch_traj):
            chunk = train_trajs[i:i + batch_traj]
            opt.zero_grad()
            loss = rollout_loss_batch(model, chunk, x_scaler, y_scaler, history_steps, rollout_steps, mode)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            batch_losses.append(float(loss.item()))
        tr_loss = float(np.mean(batch_losses)) if batch_losses else 0.0
        model.eval()
        val_losses = []
        with torch.no_grad():
            for i in range(0, len(val_trajs), batch_traj):
                chunk = val_trajs[i:i + batch_traj]
                loss = rollout_loss_batch(model, chunk, x_scaler, y_scaler, history_steps, rollout_steps, mode)
                val_losses.append(float(loss.item()))
        va_loss = float(np.mean(val_losses)) if val_losses else 0.0
        hist["train_loss"].append(tr_loss)
        hist["val_loss"].append(va_loss)
        if va_loss < best_val:
            best_val, bad = va_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist, best_val


# ============================================================
# Evaluation
# ============================================================
def evaluate_one_step(model, trajs, history_steps, x_scaler, y_scaler, mode):
    y_true, y_pred = [], []
    model.eval()
    with torch.no_grad():
        for tr in trajs:
            t, X, xi, lam, pars = tr["t"], tr["X"], tr["xi"], tr["lam"], tr["pars"]
            Z = fwd_transform(X, mode)
            h = t[1] - t[0]
            feats = np.stack([build_feature(Z, n, history_steps, t[n], h, xi, lam, pars)
                              for n in range(len(t) - 1)])
            feats_s = x_scaler.transform(feats)
            preds_s = model(torch.tensor(feats_s, dtype=torch.float32)).numpy()
            preds = y_scaler.inverse_transform(preds_s)
            for n in range(len(t) - 1):
                if mode == "log_abs":
                    z_next = preds[n]
                else:
                    z_next = Z[n] + preds[n]
                y_pred.append(inv_transform(z_next, mode))
                y_true.append(X[n + 1])
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return regression_metrics(y_true, y_pred), per_compartment_metrics(y_true, y_pred)


def rollout_model(model, tr, history_steps, x_scaler, y_scaler, mode):
    t, X, xi, lam, pars = tr["t"], tr["X"], tr["xi"], tr["lam"], tr["pars"]
    Z = fwd_transform(X, mode)
    h = t[1] - t[0]
    model.eval()
    Zhat = np.zeros_like(Z)
    Zhat[:history_steps] = Z[:history_steps]
    hist = [Zhat[k].copy() for k in range(history_steps)]
    with torch.no_grad():
        for n in range(history_steps - 1, len(t) - 1):
            feat = np.concatenate(hist + [np.array([t[n], h, xi, lam], dtype=float),
                                          np.array([pars[k] for k in PARAM_KEYS], dtype=float)])
            feat_s = x_scaler.transform(feat[None, :])
            pred_s = model(torch.tensor(feat_s, dtype=torch.float32)).numpy()
            pred = y_scaler.inverse_transform(pred_s)[0]
            if mode == "log_abs":
                z_next = pred
            else:
                z_next = hist[-1] + pred
            if mode == "raw_delta":
                z_next = np.maximum(z_next, 0.0)
            Zhat[n + 1] = z_next
            hist = hist[1:] + [z_next.copy()]
    Xhat = inv_transform(Zhat, mode)
    return t, X, Xhat


def rollout_metrics_suite(model, scenarios, history_steps, x_scaler, y_scaler, mode,
                          collect_states=False):
    """Closed-loop metrics per scenario over the free-running portion only."""
    rows, all_true, all_pred = [], [], []
    for tr in scenarios:
        t, X, Xhat = rollout_model(model, tr, history_steps, x_scaler, y_scaler, mode)
        seg_t, seg_p = X[history_steps:], Xhat[history_steps:]
        m = regression_metrics(seg_t, seg_p)
        rows.append({"xi": tr["xi"], "lambda": tr["lam"], **m})
        if collect_states:
            all_true.append(seg_t)
            all_pred.append(seg_p)
    agg = {
        "mean_RMSE": float(np.mean([r["RMSE"] for r in rows])),
        "std_RMSE": float(np.std([r["RMSE"] for r in rows])),
        "mean_MAE": float(np.mean([r["MAE"] for r in rows])),
        "mean_R2": float(np.mean([r["R2"] for r in rows])),
        "std_R2": float(np.std([r["R2"] for r in rows])),
        "min_R2": float(np.min([r["R2"] for r in rows])),
        "max_RMSE": float(np.max([r["RMSE"] for r in rows])),
        "n_scenarios": len(rows),
    }
    out = {"per_scenario": rows, "aggregate": agg}
    if collect_states:
        yt = np.concatenate(all_true, axis=0)
        yp = np.concatenate(all_pred, axis=0)
        out["per_compartment"] = per_compartment_metrics(yt, yp)
    return out


def horizon_degradation(model, scenarios, history_steps, x_scaler, y_scaler, mode,
                        horizons=(5, 10, 20, 40, 80, 173)):
    """Metrics over the first H free-run steps of each closed-loop trajectory."""
    cached = [rollout_model(model, tr, history_steps, x_scaler, y_scaler, mode) for tr in scenarios]
    rows = []
    for H in horizons:
        r2s, rmses = [], []
        for (t, X, Xhat) in cached:
            end = min(history_steps + H, len(t))
            seg_t, seg_p = X[history_steps:end], Xhat[history_steps:end]
            m = regression_metrics(seg_t, seg_p)
            r2s.append(m["R2"])
            rmses.append(m["RMSE"])
        rows.append({"horizon_steps": H,
                     "horizon_days": H * (scenarios[0]["t"][1] - scenarios[0]["t"][0]),
                     "mean_R2": float(np.mean(r2s)), "std_R2": float(np.std(r2s)),
                     "mean_RMSE": float(np.mean(rmses)), "std_RMSE": float(np.std(rmses))})
    return rows


# ============================================================
# Variant runner
# ============================================================
@dataclass
class Config:
    n_traj: int = 80
    N: int = 180
    history_steps: int = 8
    hidden: tuple = (256, 256, 128)
    dropout: float = 0.04
    epochs_one: int = 60
    epochs_roll: int = 20
    rollout_steps: int = 5
    batch_size: int = 512
    lr_one: float = 1e-3
    lr_roll: float = 5e-4


def train_variant(name, mode, model_type, data_split, cfg):
    """Returns dict with post-FT model, pre-FT snapshot, scalers, timings, histories."""
    log(f"--- training variant '{name}' (mode={mode}, model={model_type}) ---")
    train_tr, val_tr, _ = data_split
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    Xtr, Ytr = make_one_step_arrays(train_tr, cfg.history_steps, mode)
    Xva, Yva = make_one_step_arrays(val_tr, cfg.history_steps, mode)
    x_scaler = StandardScalerNP().fit(Xtr)
    y_scaler = StandardScalerNP().fit(Ytr)
    train_loader, val_loader = make_dataloaders(
        x_scaler.transform(Xtr), y_scaler.transform(Ytr),
        x_scaler.transform(Xva), y_scaler.transform(Yva), cfg.batch_size)

    if model_type == "mlp":
        model = ResidualMLP(in_dim=Xtr.shape[1], hidden=cfg.hidden, dropout=cfg.dropout)
    else:
        hidden = 160 if model_type == "lstm" else 184
        model = RecurrentSurrogate(model_type, history_steps=cfg.history_steps, hidden=hidden)

    t0 = time.time()
    hist_one, _ = train_one_step(model, train_loader, val_loader, cfg.epochs_one, cfg.lr_one)
    t_pre = time.time() - t0
    model_pre = copy.deepcopy(model)

    t0 = time.time()
    hist_roll, _ = fine_tune_rollout(model, train_tr, val_tr, x_scaler, y_scaler,
                                     cfg.history_steps, cfg.rollout_steps,
                                     cfg.epochs_roll, cfg.lr_roll, mode)
    t_ft = time.time() - t0
    log(f"variant '{name}': pretrain {t_pre:.1f}s, fine-tune {t_ft:.1f}s, params {count_params(model)}")
    return {"name": name, "mode": mode, "model_type": model_type, "model": model,
            "model_pre": model_pre, "x_scaler": x_scaler, "y_scaler": y_scaler,
            "hist_one": hist_one, "hist_roll": hist_roll,
            "time_pretrain_s": t_pre, "time_finetune_s": t_ft,
            "n_params": count_params(model)}


def evaluate_variant(v, test_tr, random_suite, fixed_scenarios, cfg, use_pre=False):
    model = v["model_pre"] if use_pre else v["model"]
    mode = v["mode"]
    one_step, one_step_pc = evaluate_one_step(model, test_tr, cfg.history_steps,
                                              v["x_scaler"], v["y_scaler"], mode)
    held_out = rollout_metrics_suite(model, test_tr, cfg.history_steps,
                                     v["x_scaler"], v["y_scaler"], mode)
    rand = rollout_metrics_suite(model, random_suite, cfg.history_steps,
                                 v["x_scaler"], v["y_scaler"], mode, collect_states=True)
    fixed = rollout_metrics_suite(model, fixed_scenarios, cfg.history_steps,
                                  v["x_scaler"], v["y_scaler"], mode)
    return {"one_step": one_step, "one_step_per_compartment": one_step_pc,
            "rollout_held_out": held_out, "rollout_random_suite": rand,
            "rollout_fixed_scenarios": fixed}


# ============================================================
# Timing
# ============================================================
def batched_rollout_time(model, scenarios, history_steps, x_scaler, y_scaler, mode, n_total=100):
    """Closed-loop batched rollout of n_total scenarios; returns elapsed seconds."""
    model.eval()
    x_scaler.to_torch()
    y_scaler.to_torch()
    reps = [scenarios[i % len(scenarios)] for i in range(n_total)]
    t = reps[0]["t"]
    h = float(t[1] - t[0])
    Z0 = np.stack([fwd_transform(tr["X"], mode)[:history_steps] for tr in reps])  # B,hs,8
    ctx_const = np.stack([[h, tr["xi"], tr["lam"]] + [tr["pars"][k] for k in PARAM_KEYS]
                          for tr in reps])  # B, 9
    B = n_total
    hist = torch.tensor(Z0, dtype=torch.float32)  # B,hs,8
    ctx_const_t = torch.tensor(ctx_const, dtype=torch.float32)
    t0 = time.time()
    with torch.no_grad():
        for n in range(history_steps - 1, len(t) - 1):
            t_col = torch.full((B, 1), float(t[n]), dtype=torch.float32)
            feat = torch.cat([hist.reshape(B, -1), t_col, ctx_const_t], dim=1)
            feat_s = (feat - x_scaler.mean_t) / x_scaler.std_t
            pred = y_scaler.inverse_transform_torch(model(feat_s))
            z_next = pred if mode == "log_abs" else hist[:, -1, :] + pred
            hist = torch.cat([hist[:, 1:, :], z_next.unsqueeze(1)], dim=1)
    return time.time() - t0


def run_timing(v, random_suite, cfg):
    log("E6: timing ...")
    # solver, N=180
    reps = 5
    t0 = time.time()
    for _ in range(reps):
        tempered_pc_solver(40.0, 180, BASE_X0, BASE_PARAMS, 0.85, 0.15)
    solver_180 = (time.time() - t0) / reps
    # solver, N=800
    t0 = time.time()
    for _ in range(2):
        tempered_pc_solver(60.0, 800, BASE_X0, BASE_PARAMS, 0.85, 0.15)
    solver_800 = (time.time() - t0) / 2
    # surrogate sequential
    tr = random_suite[0]
    t0 = time.time()
    for _ in range(reps):
        rollout_model(v["model"], tr, cfg.history_steps, v["x_scaler"], v["y_scaler"], v["mode"])
    surr_seq = (time.time() - t0) / reps
    # surrogate batched (100 scenarios)
    elapsed = batched_rollout_time(v["model"], random_suite, cfg.history_steps,
                                   v["x_scaler"], v["y_scaler"], v["mode"], n_total=100)
    surr_batch_per_traj = elapsed / 100.0
    timing = {
        "hardware": platform.processor() or platform.machine(),
        "torch_version": torch.__version__,
        "solver_N180_seconds_per_trajectory": solver_180,
        "solver_N800_seconds_per_trajectory": solver_800,
        "surrogate_sequential_seconds_per_trajectory": surr_seq,
        "surrogate_batched100_total_seconds": elapsed,
        "surrogate_batched100_seconds_per_trajectory": surr_batch_per_traj,
        "speedup_sequential": solver_180 / surr_seq,
        "speedup_batched": solver_180 / surr_batch_per_traj,
    }
    RESULTS["timing"] = timing
    save_results()
    log(f"E6 done: solver {solver_180:.3f}s | surrogate seq {surr_seq:.3f}s | batched {surr_batch_per_traj*1000:.2f}ms/traj")


# ============================================================
# Sensitivity (OAT)
# ============================================================
def run_sensitivity():
    log("E7: OAT sensitivity ...")
    base_t, base_X = tempered_pc_solver(60.0, 800, BASE_X0, BASE_PARAMS, 0.85, 0.15)
    base_sum = summarize_traj(base_t, base_X, 0.85, 0.15)
    rows = []
    for key in PARAM_KEYS:
        out = {"parameter": key, "base_value": BASE_PARAMS[key]}
        for pct, tag in ((-0.10, "minus10"), (0.10, "plus10")):
            pars = dict(BASE_PARAMS)
            pars[key] = BASE_PARAMS[key] * (1.0 + pct)
            t, X = tempered_pc_solver(60.0, 800, BASE_X0, pars, 0.85, 0.15)
            s = summarize_traj(t, X, 0.85, 0.15)
            out[f"final_burden_{tag}"] = s["final_burden"]
            out[f"final_Ih_{tag}"] = s["final_human_infected"]
            out[f"final_Id_{tag}"] = s["final_dog_infected"]
        fb = base_sum["final_burden"]
        out["final_burden_base"] = fb
        out["elasticity_final_burden"] = ((out["final_burden_plus10"] - out["final_burden_minus10"]) / fb) / 0.2
        rows.append(out)
    RESULTS["sensitivity_OAT"] = {"base_summary": base_sum, "rows": rows}
    write_csv(os.path.join(OUT_DIR, "sensitivity_OAT.csv"), rows)
    save_results()
    log("E7 done.")


# ============================================================
# Figures for rollout / horizons / losses
# ============================================================
def plot_rollout_figure(model, tr, history_steps, x_scaler, y_scaler, mode, fname):
    t, X, Xhat = rollout_model(model, tr, history_steps, x_scaler, y_scaler, mode)
    fig, axes = plt.subplots(4, 2, figsize=(14, 13), sharex=True)
    axes = axes.flatten()
    for i, name in enumerate(STATE_NAMES):
        axes[i].plot(t, X[:, i], label="Numerical solver", lw=2.2)
        axes[i].plot(t, Xhat[:, i], "--", label="DNN surrogate", lw=2.0)
        axes[i].set_title(f"{name[0]}$_{{{name[1]}}}$  ($\\xi$={tr['xi']}, $\\lambda$={tr['lam']})", fontsize=14)
        axes[i].grid(True, alpha=0.3)
        axes[i].legend(fontsize=10)
        axes[i].tick_params(labelsize=12)
    for ax in axes[-2:]:
        ax.set_xlabel("Time (days)", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, fname))
    plt.close(fig)


def plot_horizon_figure(rows, fname="rollout_horizon_degradation.png"):
    H = [r["horizon_days"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    r2 = [r["mean_R2"] for r in rows]
    r2s = [r["std_R2"] for r in rows]
    rm = [r["mean_RMSE"] for r in rows]
    rms = [r["std_RMSE"] for r in rows]
    ax1.errorbar(H, r2, yerr=r2s, marker="o", capsize=4, label="mean $R^2$", color="tab:blue")
    ax1.set_xlabel("Free-run horizon (days)")
    ax1.set_ylabel("$R^2$", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True, alpha=0.3)
    ax2 = ax1.twinx()
    ax2.errorbar(H, rm, yerr=rms, marker="s", capsize=4, label="mean RMSE", color="tab:red")
    ax2.set_ylabel("RMSE (individuals)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, fname))
    plt.close(fig)


def plot_loss_histories(v, fname="training_histories.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(v["hist_one"]["train_loss"], label="train")
    axes[0].plot(v["hist_one"]["val_loss"], label="validation")
    axes[0].set_title("One-step pretraining")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE loss (scaled targets)")
    axes[0].set_yscale("log")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].plot(v["hist_roll"]["train_loss"], label="train")
    axes[1].plot(v["hist_roll"]["val_loss"], label="validation")
    axes[1].set_title("Rollout-aware fine-tuning")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Rollout MSE loss")
    axes[1].set_yscale("log")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, fname))
    plt.close(fig)


# ============================================================
# Main
# ============================================================
def main():
    t_start = time.time()
    RESULTS["environment"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "device": DEVICE,
        "processor": platform.processor() or platform.machine(),
        "seed": SEED,
    }

    run_E0()

    cfg = Config()
    log("Generating training trajectories (80, T=40, N=180) ...")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    xi_choices = (0.65, 0.75, 0.85, 0.95)
    lam_choices = (0.0, 0.10, 0.20, 0.30)
    t0 = time.time()
    trajs = generate_trajectories(cfg.n_traj, 40.0, cfg.N, xi_choices, lam_choices)
    data_gen_s = time.time() - t0
    data_split = split_trajectories(trajs)
    train_tr, val_tr, test_tr = data_split
    log(f"data generated in {data_gen_s:.1f}s | split {len(train_tr)}/{len(val_tr)}/{len(test_tr)}")
    RESULTS["data_generation_seconds"] = data_gen_s

    log("Building evaluation suites ...")
    random.seed(123)
    np.random.seed(123)
    random_suite = []
    for _ in range(20):
        xi = float(np.random.uniform(0.65, 0.95))
        lam = float(np.random.uniform(0.0, 0.30))
        pars = sample_random_params(BASE_PARAMS, scale=0.12)
        x0 = sample_random_x0(BASE_X0, scale=0.20)
        random_suite.append(make_scenario(xi, lam, pars=pars, x0=x0))
    fixed_scenarios = [make_scenario(0.85, 0.10), make_scenario(0.95, 0.30), make_scenario(0.85, 0.20)]
    extrap_suite = [make_scenario(xi, lam) for (xi, lam) in
                    [(0.55, 0.15), (0.99, 0.15), (0.85, 0.35), (0.85, 0.40), (0.55, 0.35), (0.99, 0.40)]]
    long_horizon = [make_scenario(0.85, 0.10, T=60.0, N=270), make_scenario(0.95, 0.30, T=60.0, N=270)]

    # ---- E1: main variant ----
    variants = {}
    v_full = train_variant("full_log_delta", "log_delta", "mlp", data_split, cfg)
    variants["full_log_delta"] = v_full
    RESULTS["training_costs"] = {}
    RESULTS["training_costs"]["full_log_delta"] = {
        "pretrain_s": v_full["time_pretrain_s"], "finetune_s": v_full["time_finetune_s"],
        "n_params": v_full["n_params"]}
    save_results()

    log("Evaluating main variant ...")
    ev_full = evaluate_variant(v_full, test_tr, random_suite, fixed_scenarios, cfg)
    RESULTS["main_model"] = ev_full
    save_results()
    log(f"main one-step: {ev_full['one_step']} | rollout random suite: {ev_full['rollout_random_suite']['aggregate']}")

    # pre-FT (ablation: no rollout fine-tuning)
    log("Evaluating ablation: no rollout fine-tuning ...")
    ev_pre = evaluate_variant(v_full, test_tr, random_suite, fixed_scenarios, cfg, use_pre=True)
    RESULTS["ablation_no_rollout_ft"] = ev_pre
    save_results()

    # ---- E2: other ablations ----
    v_raw = train_variant("raw_delta", "raw_delta", "mlp", data_split, cfg)
    ev_raw = evaluate_variant(v_raw, test_tr, random_suite, fixed_scenarios, cfg)
    RESULTS["ablation_raw_delta"] = ev_raw
    RESULTS["training_costs"]["raw_delta"] = {
        "pretrain_s": v_raw["time_pretrain_s"], "finetune_s": v_raw["time_finetune_s"],
        "n_params": v_raw["n_params"]}
    save_results()

    v_abs = train_variant("log_abs", "log_abs", "mlp", data_split, cfg)
    ev_abs = evaluate_variant(v_abs, test_tr, random_suite, fixed_scenarios, cfg)
    RESULTS["ablation_log_abs"] = ev_abs
    RESULTS["training_costs"]["log_abs"] = {
        "pretrain_s": v_abs["time_pretrain_s"], "finetune_s": v_abs["time_finetune_s"],
        "n_params": v_abs["n_params"]}
    save_results()

    # ---- E5: recurrent baselines ----
    v_lstm = train_variant("lstm", "log_delta", "lstm", data_split, cfg)
    ev_lstm = evaluate_variant(v_lstm, test_tr, random_suite, fixed_scenarios, cfg)
    RESULTS["baseline_lstm"] = ev_lstm
    RESULTS["training_costs"]["lstm"] = {
        "pretrain_s": v_lstm["time_pretrain_s"], "finetune_s": v_lstm["time_finetune_s"],
        "n_params": v_lstm["n_params"]}
    save_results()

    v_gru = train_variant("gru", "log_delta", "gru", data_split, cfg)
    ev_gru = evaluate_variant(v_gru, test_tr, random_suite, fixed_scenarios, cfg)
    RESULTS["baseline_gru"] = ev_gru
    RESULTS["training_costs"]["gru"] = {
        "pretrain_s": v_gru["time_pretrain_s"], "finetune_s": v_gru["time_finetune_s"],
        "n_params": v_gru["n_params"]}
    save_results()

    # ---- E3: horizons (main model) ----
    log("E3: horizon degradation ...")
    hor = horizon_degradation(v_full["model"], random_suite, cfg.history_steps,
                              v_full["x_scaler"], v_full["y_scaler"], "log_delta")
    RESULTS["horizon_degradation"] = hor
    write_csv(os.path.join(OUT_DIR, "horizon_degradation.csv"), hor)
    plot_horizon_figure(hor)
    save_results()

    # ---- E4: extrapolation ----
    log("E4: extrapolation ...")
    extrap = rollout_metrics_suite(v_full["model"], extrap_suite, cfg.history_steps,
                                   v_full["x_scaler"], v_full["y_scaler"], "log_delta")
    RESULTS["extrapolation"] = extrap
    lh = rollout_metrics_suite(v_full["model"], long_horizon, cfg.history_steps,
                               v_full["x_scaler"], v_full["y_scaler"], "log_delta")
    RESULTS["long_horizon_T60"] = lh
    write_csv(os.path.join(OUT_DIR, "extrapolation.csv"), extrap["per_scenario"])
    save_results()

    # ---- E6: timing ----
    run_timing(v_full, random_suite, cfg)

    # ---- E7: sensitivity ----
    run_sensitivity()

    # ---- figures ----
    log("Rollout figures ...")
    plot_rollout_figure(v_full["model"], fixed_scenarios[0], cfg.history_steps,
                        v_full["x_scaler"], v_full["y_scaler"], "log_delta",
                        "rollout_xi_0_85_lam_0_1.png")
    plot_rollout_figure(v_full["model"], fixed_scenarios[1], cfg.history_steps,
                        v_full["x_scaler"], v_full["y_scaler"], "log_delta",
                        "rollout_xi_0_95_lam_0_3.png")
    plot_rollout_figure(v_full["model"], extrap_suite[3], cfg.history_steps,
                        v_full["x_scaler"], v_full["y_scaler"], "log_delta",
                        "rollout_extrapolation_xi_0_85_lam_0_4.png")
    plot_loss_histories(v_full)

    # save model checkpoints for reproducibility
    torch.save(v_full["model"].state_dict(), os.path.join(OUT_DIR, "surrogate_full.pt"))

    RESULTS["total_wall_seconds"] = time.time() - t_start
    save_results()
    log(f"ALL DONE in {RESULTS['total_wall_seconds']/60:.1f} min")


if __name__ == "__main__":
    main()
