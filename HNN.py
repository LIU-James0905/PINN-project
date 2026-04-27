import os
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from PINN_utils import (
    load_trajectories_from_excel,
    evaluate_dataset,
    plot_gt_vs_pred,
    set_plot_style_bold,
)

EXCEL_PATH = Path("pendulum_dataset/pendulum_sim_dataset.xlsx")

RUN_DIR = Path("exps") / time.strftime("run_%H%M%S_HNN")
FIG_DIR = RUN_DIR / "figs"
RUN_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

TARGET_GPU = 1 

def pick_device(target_gpu: int) -> str:
    if not torch.cuda.is_available():
        return "cpu"
    n = torch.cuda.device_count()
    if target_gpu < n:
        return f"cuda:{target_gpu}"
    print(f"[warn] cuda:{target_gpu} not available (device_count={n}), fallback to cuda:0")
    return "cuda:0"

cfg = {
    "seed": 42,
    "device": pick_device(TARGET_GPU),

    # training
    "epochs": 3000,
    "warmup_epochs": 600,        
    "ramp_epochs": 800,
    "lr": 1e-3,
    "weight_decay": 1e-6,
    "grad_clip": 1.0,

    # batching
    "batch_size_points": 8192,   
    "batch_size_traj": 32,      
    "rollout_len": 25,            

    # loss weights
    "lambda_deriv": 1.0,
    "lambda_roll_target": 1.0,    

    # pendulum params
    "g": 9.81,
    "L": 1.0,
    "c": 0.0,                     

    # model
    "hidden": 256,
    "depth": 4,
    "use_sincos": True,          

    # plotting
    "dpi": 200,
}

RUN_DIR.joinpath("config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

set_seed(cfg["seed"])
device = torch.device(cfg["device"])
if device.type == "cuda":
    torch.cuda.set_device(device.index)
    print(f"[device] Using {cfg['device']} | name={torch.cuda.get_device_name(device.index)}")

set_plot_style_bold()

trajs, train_ids, test_ids, sheets = load_trajectories_from_excel(EXCEL_PATH)

# assume all trajectories share same t grid
t_grid = trajs[train_ids[0]].t
t_grid = np.asarray(t_grid, dtype=np.float64)
t_min, t_max = float(t_grid.min()), float(t_grid.max())
T_span = t_max - t_min
T = len(t_grid)

# dt per step (supports non-uniform grid too)
dt_list = (t_grid[1:] - t_grid[:-1]).astype(np.float64)  # [T-1]
dt_torch = torch.tensor(dt_list, dtype=torch.float32, device=device)  # [T-1]

# ---- build train point dataset: x=[theta, omega], dxdt=[dtheta_dt, domega_dt]
# dtheta_dt = omega (by definition)
# domega_dt computed from data omega via np.gradient
X_points = []
Y_dpoints = []

# also store per-trajectory sequences for rollout supervision
TH_train = {}
OM_train = {}

for tid in train_ids:
    tr = trajs[tid]
    theta = np.asarray(tr.theta, dtype=np.float64)  # [T]
    omega = np.asarray(tr.omega, dtype=np.float64)  # [T]

    domega_dt = np.gradient(omega, t_grid)          # [T]
    dtheta_dt = omega                               # [T]

    X_points.append(np.stack([theta, omega], axis=1))
    Y_dpoints.append(np.stack([dtheta_dt, domega_dt], axis=1))

    TH_train[tid] = torch.tensor(theta.astype(np.float32), dtype=torch.float32)  # CPU
    OM_train[tid] = torch.tensor(omega.astype(np.float32), dtype=torch.float32)

X_points = np.concatenate(X_points, axis=0).astype(np.float32)      # [N,2]
Y_dpoints = np.concatenate(Y_dpoints, axis=0).astype(np.float32)    # [N,2]
N_points = X_points.shape[0]

# omega normalization for better conditioning (used only as feature)
omega_mean = float(X_points[:, 1].mean())
omega_std = float(X_points[:, 1].std() + 1e-12)

# also normalize rollout MSE for stability
theta_mean = float(X_points[:, 0].mean())
theta_std = float(X_points[:, 0].std() + 1e-12)

# to torch (CPU, sample then move to GPU)
X_points_t = torch.tensor(X_points, dtype=torch.float32)       # CPU
Y_dpoints_t = torch.tensor(Y_dpoints, dtype=torch.float32)     # CPU

train_ids_list = list(train_ids)
test_ids_list = list(test_ids)

# HNN Model
class HamiltonianNet(nn.Module):
    """
    Outputs scalar H_hat.
    Features:
      - if use_sincos: [sin(theta), cos(theta), omega_norm]
      - else: [theta, omega_norm]
    """
    def __init__(self, hidden=256, depth=4, use_sincos=True):
        super().__init__()
        self.use_sincos = use_sincos
        in_dim = 3 if use_sincos else 2
        layers = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, theta, omega, omega_mean, omega_std):
        # theta, omega: [B,1] or [B]
        if theta.dim() == 1:
            theta = theta.unsqueeze(1)
        if omega.dim() == 1:
            omega = omega.unsqueeze(1)

        omega_n = (omega - omega_mean) / omega_std

        if self.use_sincos:
            feat = torch.cat([torch.sin(theta), torch.cos(theta), omega_n], dim=1)  # [B,3]
        else:
            feat = torch.cat([theta, omega_n], dim=1)                                # [B,2]

        H = self.net(feat)  # [B,1]
        return H

class HNN(nn.Module):
    def __init__(self, hidden=256, depth=4, use_sincos=True):
        super().__init__()
        self.Hnet = HamiltonianNet(hidden=hidden, depth=depth, use_sincos=use_sincos)

    def time_derivative(self, x, omega_mean, omega_std, c=0.0, create_graph=True):
        """
        x: [B,2] = [theta, omega]
        returns dxdt: [B,2]
        """
        # detach x so we don't build long graphs through state (stable + cheaper)
        x_req = x.detach().requires_grad_(True)
        theta = x_req[:, 0:1]
        omega = x_req[:, 1:2]

        H = self.Hnet(theta, omega, omega_mean, omega_std)  # [B,1]
        gradH = torch.autograd.grad(H.sum(), x_req, create_graph=create_graph)[0]  # [B,2]

        dtheta_dt = gradH[:, 1:2]
        domega_dt = -gradH[:, 0:1] - c * omega  # add damping if c>0

        dxdt = torch.cat([dtheta_dt, domega_dt], dim=1)
        return dxdt

model = HNN(hidden=cfg["hidden"], depth=cfg["depth"], use_sincos=cfg["use_sincos"]).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
mse = nn.MSELoss()

omega_mean_t = torch.tensor([omega_mean], dtype=torch.float32, device=device)
omega_std_t  = torch.tensor([omega_std],  dtype=torch.float32, device=device)

theta_mean_t = torch.tensor([theta_mean], dtype=torch.float32, device=device)
theta_std_t  = torch.tensor([theta_std],  dtype=torch.float32, device=device)

def ramp(epoch, warmup, ramp_epochs, target):
    if epoch <= warmup:
        return 0.0
    k = min(1.0, (epoch - warmup) / max(1, ramp_epochs))
    return float(k * target)

# RK4 Integrator (batched)
def rk4_step(x, dt, create_graph):
    """
    x: [B,2]
    dt: scalar tensor float
    """
    k1 = model.time_derivative(x, omega_mean_t, omega_std_t, c=cfg["c"], create_graph=create_graph)
    k2 = model.time_derivative(x + 0.5 * dt * k1, omega_mean_t, omega_std_t, c=cfg["c"], create_graph=create_graph)
    k3 = model.time_derivative(x + 0.5 * dt * k2, omega_mean_t, omega_std_t, c=cfg["c"], create_graph=create_graph)
    k4 = model.time_derivative(x + dt * k3,       omega_mean_t, omega_std_t, c=cfg["c"], create_graph=create_graph)
    return x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

def rollout_from_x0(x0, steps_dt, create_graph):
    """
    x0: [B,2]
    steps_dt: [K] (K steps)
    returns xs: [B, K+1, 2]
    """
    B = x0.shape[0]
    K = steps_dt.shape[0]
    xs = [x0]
    x = x0
    for i in range(K):
        x = rk4_step(x, steps_dt[i], create_graph=create_graph)
        xs.append(x)
    return torch.stack(xs, dim=1)  # [B,K+1,2]

log_rows = []
for epoch in range(1, cfg["epochs"] + 1):
    model.train()

    lam_roll = ramp(epoch, cfg["warmup_epochs"], cfg["ramp_epochs"], cfg["lambda_roll_target"])

    # derivative supervision on random points
    idx = torch.randint(0, N_points, (cfg["batch_size_points"],))
    xb = X_points_t[idx].to(device)        # [B,2]
    ydb = Y_dpoints_t[idx].to(device)      # [B,2]

    dxdt_pred = model.time_derivative(xb, omega_mean_t, omega_std_t, c=cfg["c"], create_graph=True)
    L_deriv = mse(dxdt_pred, ydb)

    # short rollout supervision
    # sample trajectories and random start indices
    bs_traj = min(cfg["batch_size_traj"], len(train_ids_list))
    batch_ids = np.random.choice(train_ids_list, size=bs_traj, replace=False)

    K = cfg["rollout_len"]
    max_start = T - (K + 1)
    if max_start < 0:
        raise ValueError(f"rollout_len={K} too large for T={T}")

    start_idx = np.random.randint(0, max_start + 1, size=bs_traj)

    # build x0 and gt segments
    x0_list = []
    gt_list = []
    for tid, s in zip(batch_ids, start_idx):
        th = TH_train[tid][s].item()
        om = OM_train[tid][s].item()
        x0_list.append([th, om])

        th_seg = TH_train[tid][s:s+K+1].unsqueeze(1)  # [K+1,1]
        om_seg = OM_train[tid][s:s+K+1].unsqueeze(1)  # [K+1,1]
        gt = torch.cat([th_seg, om_seg], dim=1)        # [K+1,2]
        gt_list.append(gt)

    x0 = torch.tensor(x0_list, dtype=torch.float32, device=device)          # [B,2]
    gt = torch.stack(gt_list, dim=0).to(device)                             # [B,K+1,2]

    # dt segment
    # dt_list is length T-1, use dt[s:s+K]
    dt_seg = []
    for s in start_idx:
        dt_seg.append(dt_torch[s:s+K])  # [K]
    dt_seg = torch.stack(dt_seg, dim=0)  # [B,K]

    # rollout per traj (batched but with different dt -> loop over steps using per-step dt vector)
    # We do step-by-step with per-step dt for each traj.
    x = x0
    xs = [x0]
    for k in range(K):
        dt_k = dt_seg[:, k].unsqueeze(1)  # [B,1]
        # rk4 expects scalar dt; here support per-batch dt by broadcasting
        k1 = model.time_derivative(x, omega_mean_t, omega_std_t, c=cfg["c"], create_graph=True)
        k2 = model.time_derivative(x + 0.5 * dt_k * k1, omega_mean_t, omega_std_t, c=cfg["c"], create_graph=True)
        k3 = model.time_derivative(x + 0.5 * dt_k * k2, omega_mean_t, omega_std_t, c=cfg["c"], create_graph=True)
        k4 = model.time_derivative(x + dt_k * k3,       omega_mean_t, omega_std_t, c=cfg["c"], create_graph=True)
        x = x + (dt_k / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        xs.append(x)
    pred = torch.stack(xs, dim=1)  # [B,K+1,2]

    # normalize rollout MSE for stability
    pred_n = pred.clone()
    gt_n = gt.clone()
    pred_n[:, :, 0] = (pred_n[:, :, 0] - theta_mean_t) / theta_std_t
    gt_n[:, :, 0]   = (gt_n[:, :, 0]   - theta_mean_t) / theta_std_t
    pred_n[:, :, 1] = (pred_n[:, :, 1] - omega_mean_t) / omega_std_t
    gt_n[:, :, 1]   = (gt_n[:, :, 1]   - omega_mean_t) / omega_std_t

    L_roll = mse(pred_n, gt_n)

    loss = cfg["lambda_deriv"] * L_deriv + lam_roll * L_roll

    opt.zero_grad()
    loss.backward()
    if cfg["grad_clip"] is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
    opt.step()

    if epoch % 50 == 0 or epoch == 1:
        row = {
            "epoch": epoch,
            "loss_total": float(loss.item()),
            "loss_deriv": float(L_deriv.item()),
            "loss_roll": float(L_roll.item()),
            "lambda_roll": float(lam_roll),
            "lr": float(opt.param_groups[0]["lr"]),
            "batch_points": int(cfg["batch_size_points"]),
            "batch_traj": int(bs_traj),
            "rollout_len": int(K),
        }
        log_rows.append(row)
        print(row)

pd.DataFrame(log_rows).to_csv(RUN_DIR / "train_log.csv", index=False)

torch.save({
    "model_state": model.state_dict(),
    "omega_mean": omega_mean,
    "omega_std": omega_std,
    "theta_mean": theta_mean,
    "theta_std": theta_std,
    "t_min": t_min,
    "t_max": t_max,
    "config": cfg,
}, RUN_DIR / "model_ckpt.pt")

print("Saved:", RUN_DIR.resolve())


# Evaluate on test + save + plots
model.eval()

# batch integrate ALL test trajs together (same t-grid)
theta0_list = []
omega0_list = []
for tid in test_ids_list:
    tr = trajs[tid]
    theta0_list.append(tr.theta0)
    omega0_list.append(tr.omega0)

x0_test = torch.tensor(np.stack([theta0_list, omega0_list], axis=1).astype(np.float32), device=device)  # [B,2]
B_test = x0_test.shape[0]

# rollout full horizon with per-step dt
x = x0_test
xs = [x0_test]
# evaluation does not need create_graph, but autograd.grad needs enable_grad
with torch.enable_grad():
    for i in range(T - 1):
        dt_i = dt_torch[i].view(1, 1)  # scalar -> broadcast
        # broadcast dt to [B,1]
        dt_b = dt_i.expand(B_test, 1)

        k1 = model.time_derivative(x, omega_mean_t, omega_std_t, c=cfg["c"], create_graph=False)
        k2 = model.time_derivative(x + 0.5 * dt_b * k1, omega_mean_t, omega_std_t, c=cfg["c"], create_graph=False)
        k3 = model.time_derivative(x + 0.5 * dt_b * k2, omega_mean_t, omega_std_t, c=cfg["c"], create_graph=False)
        k4 = model.time_derivative(x + dt_b * k3,       omega_mean_t, omega_std_t, c=cfg["c"], create_graph=False)

        x = x + (dt_b / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        xs.append(x)

pred_all = torch.stack(xs, dim=1).detach().cpu().numpy()  # [B,T,2]

predictions = {}
for j, tid in enumerate(test_ids_list):
    theta_pred = pred_all[j, :, 0].reshape(-1)
    omega_pred = pred_all[j, :, 1].reshape(-1)
    predictions[tid] = (theta_pred, omega_pred)

df_test = evaluate_dataset(trajs, test_ids, predictions, g=cfg["g"], L=cfg["L"], c=cfg["c"])
df_test.to_csv(RUN_DIR / "test_metrics.csv", index=False)

summary = df_test.drop(columns=["traj_id","split"]).describe(percentiles=[0.5, 0.95]).to_dict()
RUN_DIR.joinpath("test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

# ---- SAVE FIGS FOR ALL test trajectories ----
for i, tid in enumerate(test_ids_list, 1):
    tr = trajs[tid]
    th_hat, om_hat = predictions[tid]

    plot_gt_vs_pred(
        tr, th_hat, om_hat,
        out_dir=FIG_DIR,
        tag=f"HNN_test_{tid}",
        dpi=cfg["dpi"],
        show=False,
        legend_bold=True
    )

    if i % 10 == 0 or i == len(test_ids_list):
        print(f"[plot] saved {i}/{len(test_ids_list)} test traj figures")

print("Done. Figures:", FIG_DIR.resolve())