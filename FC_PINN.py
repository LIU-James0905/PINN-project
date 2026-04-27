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

RUN_DIR = Path("exps") / time.strftime("run_%H%M%S_FC_PINN")
FIG_DIR = RUN_DIR / "figs"
RUN_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

TARGET_GPU = 1  # GPU number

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
    "epochs": 3000,
    "warmup_epochs": 800,    
    "lr": 1e-3,
    "batch_size_data": 4096,
    "batch_size_phys": 4096,
    "grad_clip": 1.0,

    "g": 9.81,
    "L": 1.0,
    "c": 0.0,

    # physics weights
    "lambda_phys_target": 1e-2,
    "lambda_energy_target": 1e-2,
    "ramp_epochs": 800,

    # energy-gated bound regularizer (only for oscillation regime)
    # For oscillation IC (E0 < 2 g L), theta should not cross +/- pi (given theta0 in [-pi, pi])
    "lambda_bound_target": 1e-3,  
    "bound_margin": 0.0,           
    "E_top_factor": 2.0,           # E_top = 2 * g * L (classic separatrix)
    "use_bound_loss": True,

    "dpi": 200,
    "plot_examples_k": 3,
}
RUN_DIR.joinpath("config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

set_seed(cfg["seed"])
device = torch.device(cfg["device"])
set_plot_style_bold()

# Load data
trajs, train_ids, test_ids, sheets = load_trajectories_from_excel(EXCEL_PATH)

t_grid = trajs[train_ids[0]].t
t_min, t_max = float(t_grid.min()), float(t_grid.max())
T_span = t_max - t_min

def normalize_t(t):
    return (t - t_min) / (T_span + 1e-12)

# supervised table: [t, theta0, omega0, theta, omega]
def build_supervised_table(traj_ids):
    rows = []
    for tid in traj_ids:
        tr = trajs[tid]
        X = np.stack([tr.t,
                      np.full_like(tr.t, tr.theta0),
                      np.full_like(tr.t, tr.omega0)], axis=1)
        Y = np.stack([tr.theta, tr.omega], axis=1)
        rows.append(np.concatenate([X, Y], axis=1))
    return np.concatenate(rows, axis=0)

train_arr = build_supervised_table(train_ids).astype(np.float64)

# input normalization for IC (helps conditioning)
ic = train_arr[:, 1:3]
ic_mean = ic.mean(axis=0)
ic_std  = ic.std(axis=0) + 1e-12

# output normalization only for data loss stability
Y_train_np = train_arr[:, 3:5]
y_mean = Y_train_np.mean(axis=0)
y_std  = Y_train_np.std(axis=0) + 1e-12

t_norm = normalize_t(train_arr[:, 0:1])
ic_norm = (train_arr[:, 1:3] - ic_mean) / ic_std
Xn = np.concatenate([t_norm, ic_norm], axis=1).astype(np.float32)

theta0_phys = train_arr[:, 1:2].astype(np.float32)
omega0_phys = train_arr[:, 2:3].astype(np.float32)
Y_phys = train_arr[:, 3:5].astype(np.float32)

Xn_t = torch.tensor(Xn, dtype=torch.float32)
theta0_t = torch.tensor(theta0_phys, dtype=torch.float32)
omega0_t = torch.tensor(omega0_phys, dtype=torch.float32)
Y_t = torch.tensor(Y_phys, dtype=torch.float32)

y_mean_t = torch.tensor(y_mean, dtype=torch.float32, device=device)
y_std_t  = torch.tensor(y_std, dtype=torch.float32, device=device)

# pool for collocation IC sampling
train_ic_phys = np.array([[trajs[tid].theta0, trajs[tid].omega0] for tid in train_ids], dtype=np.float64)
train_ic_norm = (train_ic_phys - ic_mean) / ic_std
train_ic_phys_t = torch.tensor(train_ic_phys, dtype=torch.float32)
train_ic_norm_t = torch.tensor(train_ic_norm, dtype=torch.float32)

# Model: base net outputs N_theta, N_omega in trial solution
class BaseNet(nn.Module):
    def __init__(self, in_dim=3, hidden=256, depth=5, out_dim=2):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

base = BaseNet(in_dim=3, hidden=256, depth=5, out_dim=2).to(device)
opt = torch.optim.Adam(base.parameters(), lr=cfg["lr"])
mse = nn.MSELoss()

def data_loss(pred_phys, y_true_phys):
    # keep your original normalization-based MSE for both theta & omega (raw theta)
    pred_n = (pred_phys - y_mean_t) / y_std_t
    true_n = (y_true_phys - y_mean_t) / y_std_t
    return mse(pred_n, true_n)

def trial_forward(x_norm, theta0_phys, omega0_phys):
    """
    x_norm: [B,3] = [tau, theta0_norm, omega0_norm], tau in [0,1]
    theta0_phys/omega0_phys: [B,1] physical initial conditions
    """
    tau = x_norm[:, 0:1]
    out = base(x_norm)
    N_theta = out[:, 0:1]
    N_omega = out[:, 1:2]

    # hard IC (tau=0 => theta=theta0, omega=omega0)
    theta_hat = theta0_phys + tau * N_theta   # unwrapped theta allowed
    omega_hat = omega0_phys + tau * N_omega
    return theta_hat, omega_hat

def physics_loss(x_norm, theta0_phys, omega0_phys, g, L, c):
    """
    residuals with autograd wrt tau; convert to dt using dt = T_span * d/dtau
    """
    x = x_norm.clone().detach().to(device)
    x.requires_grad_(True)

    theta_hat, omega_hat = trial_forward(x, theta0_phys.to(device), omega0_phys.to(device))

    # d/dtau
    dtheta_dtau = torch.autograd.grad(theta_hat.sum(), x, create_graph=True)[0][:, 0:1]
    domega_dtau = torch.autograd.grad(omega_hat.sum(), x, create_graph=True)[0][:, 0:1]

    # d/dt = (1/T_span) d/dtau
    dt_scale = 1.0 / (T_span + 1e-12)
    dtheta_dt = dt_scale * dtheta_dtau
    domega_dt = dt_scale * domega_dtau

    r1 = dtheta_dt - omega_hat
    r2 = domega_dt + (g / L) * torch.sin(theta_hat) + c * omega_hat
    return torch.mean(r1**2) + torch.mean(r2**2)

def energy(theta, omega, g, L):
    return 0.5 * (L * omega)**2 + g * L * (1.0 - torch.cos(theta))

def energy_loss(x_norm, theta0_phys, omega0_phys, g, L):
    """
    enforce E(t) ≈ E(0) for undamped pendulum
    """
    theta_hat, omega_hat = trial_forward(x_norm.to(device), theta0_phys.to(device), omega0_phys.to(device))
    E = energy(theta_hat, omega_hat, g, L)
    E0 = energy(theta0_phys.to(device), omega0_phys.to(device), g, L)
    return torch.mean((E - E0)**2)

# NEW: energy-gated bound loss (only for oscillation regime)
def bound_loss(theta_hat, theta0, omega0, g, L, margin=0.0, E_top_factor=2.0):
    """
    If E0 < E_top, motion should be oscillatory (no full rotations), so theta should not exceed +/- pi
    (assuming dataset uses theta0 in [-pi, pi]). Penalize |theta| > pi+margin for those samples only.
    """
    E0 = energy(theta0, omega0, g, L)                 # [B,1] or broadcastable
    E_top = (E_top_factor * g * L)                   # scalar
    mask = (E0 < (E_top - 1e-6)).float()             # 1 for oscillation, 0 for rotation
    if mask.sum() < 1.0:
        return torch.tensor(0.0, device=theta_hat.device)

    excess = F.relu(theta_hat.abs() - (np.pi + margin))
    # normalize by number of masked samples
    return (mask * excess**2).sum() / (mask.sum() + 1e-12)

def ramp(epoch, warmup, ramp_epochs, target):
    if epoch <= warmup:
        return 0.0
    k = min(1.0, (epoch - warmup) / max(1, ramp_epochs))
    return float(k * target)

N = Xn_t.shape[0]
log_rows = []

for epoch in range(1, cfg["epochs"] + 1):
    base.train()

    lam_phys  = ramp(epoch, cfg["warmup_epochs"], cfg["ramp_epochs"], cfg["lambda_phys_target"])
    lam_E     = ramp(epoch, cfg["warmup_epochs"], cfg["ramp_epochs"], cfg["lambda_energy_target"])
    lam_bound = ramp(epoch, cfg["warmup_epochs"], cfg["ramp_epochs"], cfg["lambda_bound_target"]) if cfg["use_bound_loss"] else 0.0

    # ---- supervised batch ----
    idx = torch.randint(0, N, (cfg["batch_size_data"],))
    xb = Xn_t[idx].to(device)
    th0b = theta0_t[idx].to(device)
    om0b = omega0_t[idx].to(device)
    yb = Y_t[idx].to(device)

    th_hat, om_hat = trial_forward(xb, th0b, om0b)
    pred = torch.cat([th_hat, om_hat], dim=1)
    L_data = data_loss(pred, yb)

    # bound loss on supervised points (targets drift bugs)
    L_bound_data = bound_loss(
        th_hat, th0b, om0b,
        g=cfg["g"], L=cfg["L"],
        margin=cfg["bound_margin"],
        E_top_factor=cfg["E_top_factor"]
    ) if lam_bound > 0 else torch.tensor(0.0, device=device)

    Bp = cfg["batch_size_phys"]
    tau = torch.rand((Bp, 1), dtype=torch.float32)
    ic_idx = torch.randint(0, train_ic_norm_t.shape[0], (Bp,))
    icn = train_ic_norm_t[ic_idx]           # normalized IC
    icp = train_ic_phys_t[ic_idx]           # physical IC
    x_col = torch.cat([tau, icn], dim=1).to(device)
    th0c = icp[:, 0:1].to(device)
    om0c = icp[:, 1:2].to(device)

    L_phys = physics_loss(x_col, th0c, om0c, cfg["g"], cfg["L"], cfg["c"]) if lam_phys > 0 else torch.tensor(0.0, device=device)
    L_E    = energy_loss(x_col, th0c, om0c, cfg["g"], cfg["L"]) if lam_E > 0 else torch.tensor(0.0, device=device)

    th_col, _ = trial_forward(x_col, th0c, om0c)
    L_bound_col = bound_loss(
        th_col, th0c, om0c,
        g=cfg["g"], L=cfg["L"],
        margin=cfg["bound_margin"],
        E_top_factor=cfg["E_top_factor"]
    ) if lam_bound > 0 else torch.tensor(0.0, device=device)

    # total
    loss = L_data + lam_phys * L_phys + lam_E * L_E + lam_bound * (L_bound_data + L_bound_col)

    opt.zero_grad()
    loss.backward()
    if cfg["grad_clip"] is not None:
        torch.nn.utils.clip_grad_norm_(base.parameters(), cfg["grad_clip"])
    opt.step()

    if epoch % 50 == 0 or epoch == 1:
        row = {
            "epoch": epoch,
            "loss_total": float(loss.item()),
            "loss_data": float(L_data.item()),
            "loss_phys": float(L_phys.item()),
            "loss_energy": float(L_E.item()),
            "loss_bound_data": float(L_bound_data.item()),
            "loss_bound_col": float(L_bound_col.item()),
            "lambda_phys": lam_phys,
            "lambda_energy": lam_E,
            "lambda_bound": lam_bound,
        }
        log_rows.append(row)
        print(row)

pd.DataFrame(log_rows).to_csv(RUN_DIR / "train_log.csv", index=False)

torch.save({
    "model_state": base.state_dict(),
    "ic_mean": ic_mean.tolist(),
    "ic_std": ic_std.tolist(),
    "y_mean": y_mean.tolist(),
    "y_std": y_std.tolist(),
    "t_min": t_min,
    "t_max": t_max,
    "config": cfg,
}, RUN_DIR / "model_ckpt.pt")

print("Saved:", RUN_DIR.resolve())

base.eval()

def make_x_for_traj(tr):
    tau = normalize_t(tr.t).astype(np.float32)
    icp = np.array([tr.theta0, tr.omega0], dtype=np.float64)
    icn = ((icp - ic_mean) / ic_std).astype(np.float32)
    X = np.stack([tau,
                  np.full_like(tau, icn[0]),
                  np.full_like(tau, icn[1])], axis=1).astype(np.float32)
    th0 = np.full((len(tau), 1), tr.theta0, dtype=np.float32)
    om0 = np.full((len(tau), 1), tr.omega0, dtype=np.float32)
    return torch.tensor(X), torch.tensor(th0), torch.tensor(om0)

predictions = {}
with torch.no_grad():
    for tid in test_ids:
        tr = trajs[tid]
        X, th0, om0 = make_x_for_traj(tr)
        X = X.to(device); th0 = th0.to(device); om0 = om0.to(device)
        th_hat, om_hat = trial_forward(X, th0, om0)
        predictions[tid] = (th_hat.cpu().numpy().reshape(-1),
                            om_hat.cpu().numpy().reshape(-1))

df_test = evaluate_dataset(trajs, test_ids, predictions, g=cfg["g"], L=cfg["L"], c=cfg["c"])

# add regime label to analyze outliers
def energy_np(theta, omega, g, L):
    return 0.5 * (L * omega)**2 + g * L * (1.0 - np.cos(theta))

E_top = cfg["E_top_factor"] * cfg["g"] * cfg["L"]
regime = []
E0_list = []
for tid in test_ids:
    tr = trajs[tid]
    E0 = float(energy_np(tr.theta0, tr.omega0, cfg["g"], cfg["L"]))
    E0_list.append(E0)
    regime.append("oscillation" if E0 < E_top else "rotation")
df_test["E0"] = E0_list
df_test["regime"] = regime

df_test.to_csv(RUN_DIR / "test_metrics.csv", index=False)

summary = df_test.drop(columns=["traj_id","split"]).describe(percentiles=[0.5, 0.95]).to_dict()
RUN_DIR.joinpath("test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

# ---- SAVE FIGS FOR ALL test trajectories ----
for i, tid in enumerate(test_ids, 1):
    tr = trajs[tid]
    th_hat, om_hat = predictions[tid]

    plot_gt_vs_pred(
        tr, th_hat, om_hat,
        out_dir=FIG_DIR,
        tag=f"FC_PINN_test_{tid}",
        dpi=cfg["dpi"],
        show=False,
        legend_bold=True
    )

    if i % 10 == 0 or i == len(test_ids):
        print(f"[plot] saved {i}/{len(test_ids)} test traj figures")

print("Done. Figures:", FIG_DIR.resolve())