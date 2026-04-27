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

RUN_DIR = Path("exps") / time.strftime("run_%H%M%S_LSTM_PINN")
FIG_DIR = RUN_DIR / "figs"
RUN_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # deterministic-ish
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
    "warmup_epochs": 800,
    "lr": 1e-3,
    "weight_decay": 1e-6,
    "batch_size_traj": 32,
    "grad_clip": 1.0,

    # pendulum params
    "g": 9.81,
    "L": 1.0,
    "c": 0.0,

    # weights (ramp up after warmup)
    "lambda_phys_target": 1e-2,
    "lambda_energy_target": 1e-2,

    # stronger + smoother bound to break 2pi-ambiguity
    "use_bound_loss": True,
    "lambda_bound_target": 1e-2,    
    "bound_margin": 0.05,           
    "bound_beta": 10.0,       

    "ramp_epochs": 800,

    # model
    "lstm_hidden": 128,
    "lstm_layers": 2,
    "lstm_dropout": 0.0,
    "use_layernorm": True,

    # input features
    "use_E0_feature": True,    
    "dpi": 200,
}

RUN_DIR.joinpath("config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

set_seed(cfg["seed"])

device = torch.device(cfg["device"])
if device.type == "cuda":
    torch.cuda.set_device(device.index)
    print(f"[device] Using {cfg['device']} | name={torch.cuda.get_device_name(device.index)}")

set_plot_style_bold()


def energy_np(theta, omega, g, L):
    return 0.5 * (L * omega)**2 + g * L * (1.0 - np.cos(theta))

def energy_torch(theta, omega, g, L):
    return 0.5 * (L * omega)**2 + g * L * (1.0 - torch.cos(theta))

def normalize_t(t, t_min, t_max):
    T_span = (t_max - t_min)
    return (t - t_min) / (T_span + 1e-12)

def ramp(epoch, warmup, ramp_epochs, target):
    if epoch <= warmup:
        return 0.0
    k = min(1.0, (epoch - warmup) / max(1, ramp_epochs))
    return float(k * target)

def softplus_barrier(x, beta: float):
    # smooth approx of relu(x); returns ~0 when x<=0, ~x when x>>0
    return F.softplus(beta * x) / beta


trajs, train_ids, test_ids, sheets = load_trajectories_from_excel(EXCEL_PATH)

# assume all trajectories share same t grid
t_grid = trajs[train_ids[0]].t
t_min, t_max = float(t_grid.min()), float(t_grid.max())
T_span = t_max - t_min
T = len(t_grid)

# compute normalization stats on TRAIN points
train_points = []
train_ic_list = []
train_E0_list = []

for tid in train_ids:
    tr = trajs[tid]
    X = np.stack([tr.t,
                  np.full_like(tr.t, tr.theta0),
                  np.full_like(tr.t, tr.omega0)], axis=1)
    Y = np.stack([tr.theta, tr.omega], axis=1)
    train_points.append(np.concatenate([X, Y], axis=1))

    train_ic_list.append([tr.theta0, tr.omega0])
    train_E0_list.append(energy_np(tr.theta0, tr.omega0, cfg["g"], cfg["L"]))

train_arr = np.concatenate(train_points, axis=0).astype(np.float64)

ic = train_arr[:, 1:3]
ic_mean = ic.mean(axis=0)
ic_std  = ic.std(axis=0) + 1e-12

Y_train_np = train_arr[:, 3:5]
y_mean = Y_train_np.mean(axis=0)
y_std  = Y_train_np.std(axis=0) + 1e-12

# E0 normalization (new)
train_E0 = np.array(train_E0_list, dtype=np.float64)
E0_mean = float(train_E0.mean())
E0_std  = float(train_E0.std() + 1e-12)

# to torch
y_mean_t = torch.tensor(y_mean, dtype=torch.float32, device=device).view(1, 1, 2)
y_std_t  = torch.tensor(y_std,  dtype=torch.float32, device=device).view(1, 1, 2)

# build per-trajectory tensors for fast batching
# X_seq: [T,D] = [tau, theta0_norm, omega0_norm, (E0_norm)]
# Y_seq: [T,2] = [theta, omega]
X_train = {}
Y_train = {}
IC_train_phys = {}
IS_OSC_TRAIN = {}   # gate derived from GT trajectory

input_dim = 3 + (1 if cfg["use_E0_feature"] else 0)

for tid in train_ids:
    tr = trajs[tid]
    tau = normalize_t(tr.t, t_min, t_max).astype(np.float32)       # [T]

    icp = np.array([tr.theta0, tr.omega0], dtype=np.float64)       # [2]
    icn = ((icp - ic_mean) / ic_std).astype(np.float32)            # [2]

    cols = [
        tau,
        np.full_like(tau, icn[0]),
        np.full_like(tau, icn[1]),
    ]

    if cfg["use_E0_feature"]:
        E0 = energy_np(tr.theta0, tr.omega0, cfg["g"], cfg["L"])
        E0n = np.float32((E0 - E0_mean) / E0_std)
        cols.append(np.full_like(tau, E0n))

    X = np.stack(cols, axis=1).astype(np.float32)                  # [T,D]
    Y = np.stack([tr.theta, tr.omega], axis=1).astype(np.float32)  # [T,2]

    X_train[tid] = torch.tensor(X, dtype=torch.float32)            # CPU tensor
    Y_train[tid] = torch.tensor(Y, dtype=torch.float32)
    IC_train_phys[tid] = torch.tensor([[tr.theta0, tr.omega0]], dtype=torch.float32)  # [1,2]

    # Gate: if GT theta stays within [-pi, pi] (with margin), treat as oscillation branch
    maxabs_theta = float(np.max(np.abs(tr.theta)))
    IS_OSC_TRAIN[tid] = 1.0 if maxabs_theta <= (np.pi + cfg["bound_margin"] + 1e-6) else 0.0

# for test
X_test = {}
IC_test_phys = {}
IS_OSC_TEST = {}    # for analysis only (not used in training loss)
E0_test_map = {}

for tid in test_ids:
    tr = trajs[tid]
    tau = normalize_t(tr.t, t_min, t_max).astype(np.float32)

    icp = np.array([tr.theta0, tr.omega0], dtype=np.float64)
    icn = ((icp - ic_mean) / ic_std).astype(np.float32)

    cols = [
        tau,
        np.full_like(tau, icn[0]),
        np.full_like(tau, icn[1]),
    ]
    if cfg["use_E0_feature"]:
        E0 = energy_np(tr.theta0, tr.omega0, cfg["g"], cfg["L"])
        E0_test_map[tid] = float(E0)
        E0n = np.float32((E0 - E0_mean) / E0_std)
        cols.append(np.full_like(tau, E0n))

    X = np.stack(cols, axis=1).astype(np.float32)
    X_test[tid] = torch.tensor(X, dtype=torch.float32)
    IC_test_phys[tid] = torch.tensor([[tr.theta0, tr.omega0]], dtype=torch.float32)

    maxabs_theta = float(np.max(np.abs(tr.theta)))
    IS_OSC_TEST[tid] = 1.0 if maxabs_theta <= (np.pi + cfg["bound_margin"] + 1e-6) else 0.0


# LSTM predicts N_theta(t), N_omega(t) then trial solution enforces hard-IC
class LSTMPINN(nn.Module):
    def __init__(self, in_dim, hidden=128, layers=2, dropout=0.0, use_layernorm=True):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden,
            num_layers=layers,
            dropout=(dropout if layers > 1 else 0.0),
            batch_first=True
        )
        self.use_layernorm = use_layernorm
        self.ln = nn.LayerNorm(hidden) if use_layernorm else nn.Identity()
        self.head = nn.Linear(hidden, 2)

    def forward(self, x_seq):
        # x_seq: [B,T,D]
        h, _ = self.lstm(x_seq)         # [B,T,H]
        h = self.ln(h)
        out = self.head(h)              # [B,T,2]
        return out

model = LSTMPINN(
    in_dim=input_dim,
    hidden=cfg["lstm_hidden"],
    layers=cfg["lstm_layers"],
    dropout=cfg["lstm_dropout"],
    use_layernorm=cfg["use_layernorm"]
).to(device)

opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
mse = nn.MSELoss()

def trial_forward(x_seq, theta0_phys, omega0_phys):
    """
    x_seq: [B,T,D], feature0 is tau in [0,1]
    theta0_phys/omega0_phys: [B,1]
    """
    out = model(x_seq)                 # [B,T,2]
    N_theta = out[:, :, 0:1]           # [B,T,1]
    N_omega = out[:, :, 1:2]           # [B,T,1]

    tau = x_seq[:, :, 0:1]             # [B,T,1]
    theta_hat = theta0_phys.unsqueeze(1) + tau * N_theta
    omega_hat = omega0_phys.unsqueeze(1) + tau * N_omega
    return theta_hat, omega_hat

def data_loss(pred_phys, y_true_phys):
    # pred_phys/y_true_phys: [B,T,2]
    pred_n = (pred_phys - y_mean_t) / y_std_t
    true_n = (y_true_phys - y_mean_t) / y_std_t
    return mse(pred_n, true_n)

def energy_loss(theta_hat, omega_hat, theta0, omega0, g, L):
    E = energy_torch(theta_hat, omega_hat, g, L)                   # [B,T,1]
    E0 = energy_torch(theta0, omega0, g, L).unsqueeze(1)           # [B,1,1]
    return torch.mean((E - E0)**2)

def physics_loss_autograd(x_seq, theta0, omega0, g, L, c):
    """
    Use autograd to compute d/dtau then convert to d/dt.
    x_seq must have requires_grad True.
    """
    with torch.backends.cudnn.flags(enabled=False):
        theta_hat, omega_hat = trial_forward(x_seq, theta0, omega0)

    dtheta_dtau = torch.autograd.grad(theta_hat.sum(), x_seq, create_graph=True)[0][:, :, 0:1]
    domega_dtau = torch.autograd.grad(omega_hat.sum(), x_seq, create_graph=True)[0][:, :, 0:1]

    dt_scale = 1.0 / (T_span + 1e-12)
    dtheta_dt = dt_scale * dtheta_dtau
    domega_dt = dt_scale * domega_dtau

    r1 = dtheta_dt - omega_hat
    r2 = domega_dt + (g / L) * torch.sin(theta_hat) + c * omega_hat
    return torch.mean(r1**2) + torch.mean(r2**2)

def bound_loss(theta_hat, is_osc_mask, margin=0.0, beta=10.0):
    """
    Stronger, smoother barrier to keep theta within [-pi, pi] on oscillation trajectories.
    theta_hat: [B,T,1]
    is_osc_mask: [B] float in {0,1}
    """
    if is_osc_mask.sum().item() < 0.5:
        return torch.tensor(0.0, device=theta_hat.device)

    mask_bt = is_osc_mask.view(-1, 1, 1)  # [B,1,1]
    theta_abs = theta_hat.abs()
    excess = softplus_barrier(theta_abs - (np.pi + margin), beta=beta)  # [B,T,1]
    loss = (mask_bt * excess**2).sum() / (mask_bt.sum() * theta_hat.shape[1] + 1e-12)
    return loss

log_rows = []
train_ids_list = list(train_ids)

for epoch in range(1, cfg["epochs"] + 1):
    model.train()

    lam_phys  = ramp(epoch, cfg["warmup_epochs"], cfg["ramp_epochs"], cfg["lambda_phys_target"])
    lam_E     = ramp(epoch, cfg["warmup_epochs"], cfg["ramp_epochs"], cfg["lambda_energy_target"])
    lam_bound = ramp(epoch, cfg["warmup_epochs"], cfg["ramp_epochs"], cfg["lambda_bound_target"]) if cfg["use_bound_loss"] else 0.0

    # sample trajectory batch
    bs = min(cfg["batch_size_traj"], len(train_ids_list))
    batch_ids = np.random.choice(train_ids_list, size=bs, replace=False)

    xb = torch.stack([X_train[tid] for tid in batch_ids], dim=0).to(device)        # [B,T,D]
    yb = torch.stack([Y_train[tid] for tid in batch_ids], dim=0).to(device)        # [B,T,2]
    icp = torch.cat([IC_train_phys[tid] for tid in batch_ids], dim=0).to(device)   # [B,2]
    th0b = icp[:, 0:1]
    om0b = icp[:, 1:2]

    is_osc = torch.tensor([IS_OSC_TRAIN[tid] for tid in batch_ids], dtype=torch.float32, device=device)  # [B]

    # forward
    theta_hat, omega_hat = trial_forward(xb, th0b, om0b)
    pred = torch.cat([theta_hat, omega_hat], dim=2)  # [B,T,2]

    L_data = data_loss(pred, yb)

    # physics (autograd)
    if lam_phys > 0:
        x_phys = xb.clone().detach().requires_grad_(True)
        L_phys = physics_loss_autograd(x_phys, th0b, om0b, cfg["g"], cfg["L"], cfg["c"])
    else:
        L_phys = torch.tensor(0.0, device=device)

    # energy
    L_energy = energy_loss(theta_hat, omega_hat, th0b, om0b, cfg["g"], cfg["L"]) if lam_E > 0 else torch.tensor(0.0, device=device)

    # bound (GT-gated by oscillation label)
    L_bound = bound_loss(theta_hat, is_osc, margin=cfg["bound_margin"], beta=cfg["bound_beta"]) if lam_bound > 0 else torch.tensor(0.0, device=device)

    loss = L_data + lam_phys * L_phys + lam_E * L_energy + lam_bound * L_bound

    opt.zero_grad()
    loss.backward()
    if cfg["grad_clip"] is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
    opt.step()

    if epoch % 50 == 0 or epoch == 1:
        row = {
            "epoch": epoch,
            "loss_total": float(loss.item()),
            "loss_data": float(L_data.item()),
            "loss_phys": float(L_phys.item()),
            "loss_energy": float(L_energy.item()),
            "loss_bound": float(L_bound.item()),
            "lambda_phys": lam_phys,
            "lambda_energy": lam_E,
            "lambda_bound": lam_bound,
            "batch_size_traj": bs,
            "lr": float(opt.param_groups[0]["lr"]),
        }
        log_rows.append(row)
        print(row)

pd.DataFrame(log_rows).to_csv(RUN_DIR / "train_log.csv", index=False)

torch.save({
    "model_state": model.state_dict(),
    "ic_mean": ic_mean.tolist(),
    "ic_std": ic_std.tolist(),
    "y_mean": y_mean.tolist(),
    "y_std": y_std.tolist(),
    "t_min": t_min,
    "t_max": t_max,
    "E0_mean": E0_mean,
    "E0_std": E0_std,
    "config": cfg,
}, RUN_DIR / "model_ckpt.pt")

print("Saved:", RUN_DIR.resolve())

model.eval()

predictions = {}
extra_rows = []

with torch.no_grad():
    for tid in test_ids:
        tr = trajs[tid]
        x = X_test[tid].unsqueeze(0).to(device)          # [1,T,D]
        icp = IC_test_phys[tid].to(device)               # [1,2]
        th0 = icp[:, 0:1]
        om0 = icp[:, 1:2]

        th_hat, om_hat = trial_forward(x, th0, om0)      # [1,T,1]

        th_np = th_hat.squeeze(0).squeeze(-1).cpu().numpy()
        om_np = om_hat.squeeze(0).squeeze(-1).cpu().numpy()

        predictions[tid] = (th_np, om_np)

        extra_rows.append({
            "traj_id": tid,
            "maxabs_theta_pred": float(np.max(np.abs(th_np))),
            "maxabs_theta_gt": float(np.max(np.abs(tr.theta))),
            "is_osc_gt": float(IS_OSC_TEST[tid]),
            "E0": float(energy_np(tr.theta0, tr.omega0, cfg["g"], cfg["L"])),
        })

df_test = evaluate_dataset(trajs, test_ids, predictions, g=cfg["g"], L=cfg["L"], c=cfg["c"])
df_extra = pd.DataFrame(extra_rows)
df_merge = df_test.merge(df_extra, on="traj_id", how="left")

df_merge.to_csv(RUN_DIR / "test_metrics.csv", index=False)

summary = df_merge.drop(columns=["traj_id", "split"]).describe(percentiles=[0.5, 0.95]).to_dict()
RUN_DIR.joinpath("test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

# Save worst cases for quick debug
worst = df_merge.sort_values("mse_theta", ascending=False).head(10)
RUN_DIR.joinpath("worst_cases.json").write_text(worst.to_json(orient="records", indent=2), encoding="utf-8")
print("[eval] worst mse_theta top-10:")
print(worst[["traj_id","mse_theta","mae_theta","maxabs_theta_pred","maxabs_theta_gt","is_osc_gt","E0"]])

# ---- SAVE FIGS FOR ALL test trajectories ----
for i, tid in enumerate(test_ids, 1):
    tr = trajs[tid]
    th_hat, om_hat = predictions[tid]

    plot_gt_vs_pred(
        tr, th_hat, om_hat,
        out_dir=FIG_DIR,
        tag=f"LSTM_PINN_test_{tid}",
        dpi=cfg["dpi"],
        show=False,
        legend_bold=True
    )

    if i % 10 == 0 or i == len(test_ids):
        print(f"[plot] saved {i}/{len(test_ids)} test traj figures")

print("Done. Figures:", FIG_DIR.resolve())
