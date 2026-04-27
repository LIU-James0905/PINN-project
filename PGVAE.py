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

RUN_DIR = Path("exps") / time.strftime("run_%H%M%S_PGCVAE")
FIG_DIR = RUN_DIR / "figs"
RUN_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# choose target GPU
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
    "lr": 1e-3,
    "batch_size_traj": 32,
    "grad_clip": 1.0,

    # pendulum
    "g": 9.81,
    "L": 1.0,
    "c": 0.0,

    # regime split for balance + gating
    "E_top_factor": 2.0,           # E_top = 2*g*L (classic separatrix energy when theta0=0)

    # model
    "latent_dim": 16,
    "enc_hidden": 128,
    "enc_layers": 2,
    "dec_hidden": 128,
    "dec_layers": 2,
    "dropout": 0.0,
    "use_layernorm": True,

    # loss weights (ramp after warmup)
    "lambda_kl_target": 1e-3,
    "lambda_phys_target": 1e-2,
    "lambda_energy_target": 1e-2,
    "ramp_epochs": 800,

    # reconstruction weights
    "w_theta_rec": 1.0,
    "w_omega_rec": 1.0,

    # KL stabilizer
    "kl_free_bits": 0.0,  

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

# Load data
trajs, train_ids, test_ids, sheets = load_trajectories_from_excel(EXCEL_PATH)

t_grid = trajs[train_ids[0]].t
t_min, t_max = float(t_grid.min()), float(t_grid.max())
T_span = t_max - t_min
T = len(t_grid)

def normalize_t(t):
    return (t - t_min) / (T_span + 1e-12)

# dt for integration/finite-diff physics (physical time)
dt_np = np.diff(t_grid).astype(np.float32)          # [T-1]
dt_t = torch.tensor(dt_np, dtype=torch.float32, device=device).view(1, T-1, 1)

def energy_np(theta, omega, g, L):
    return 0.5 * (L * omega)**2 + g * L * (1.0 - np.cos(theta))

def energy_torch(theta, omega, g, L):
    return 0.5 * (L * omega)**2 + g * L * (1.0 - torch.cos(theta))

E_top = cfg["E_top_factor"] * cfg["g"] * cfg["L"]


omega_all = []
dtheta_all = []
ic_all = []
E0_all = []

for tid in train_ids:
    tr = trajs[tid]
    dtheta = (tr.theta - tr.theta0).astype(np.float64)
    omega = tr.omega.astype(np.float64)
    omega_all.append(omega)
    dtheta_all.append(dtheta)

    ic = np.array([tr.theta0, tr.omega0], dtype=np.float64)
    ic_all.append(ic)

    E0_all.append(float(energy_np(tr.theta0, tr.omega0, cfg["g"], cfg["L"])))

omega_all = np.concatenate(omega_all, axis=0)
dtheta_all = np.concatenate(dtheta_all, axis=0)
ic_all = np.stack(ic_all, axis=0)
E0_all = np.array(E0_all, dtype=np.float64)

ic_mean = ic_all.mean(axis=0)
ic_std  = ic_all.std(axis=0) + 1e-12

omega_mean = omega_all.mean()
omega_std  = omega_all.std() + 1e-12

dtheta_mean = dtheta_all.mean()
dtheta_std  = dtheta_all.std() + 1e-12

E0_mean = E0_all.mean()
E0_std  = E0_all.std() + 1e-12

# to torch scalars (for normalization/denorm)
omega_mean_t = torch.tensor([omega_mean], dtype=torch.float32, device=device).view(1, 1, 1)
omega_std_t  = torch.tensor([omega_std],  dtype=torch.float32, device=device).view(1, 1, 1)
dtheta_mean_t = torch.tensor([dtheta_mean], dtype=torch.float32, device=device).view(1, 1, 1)
dtheta_std_t  = torch.tensor([dtheta_std],  dtype=torch.float32, device=device).view(1, 1, 1)

# store normalized sequences on CPU (fast stacking)
DATA = {}

def build_traj_pack(tr):
    tau = normalize_t(tr.t).astype(np.float32)                   # [T]
    theta = tr.theta.astype(np.float32)
    omega = tr.omega.astype(np.float32)

    dtheta = (theta - float(tr.theta0)).astype(np.float32)

    omega_n = ((omega - omega_mean) / omega_std).astype(np.float32)
    dtheta_n = ((dtheta - dtheta_mean) / dtheta_std).astype(np.float32)

    icp = np.array([tr.theta0, tr.omega0], dtype=np.float64)
    icn = ((icp - ic_mean) / ic_std).astype(np.float32)

    E0 = float(energy_np(tr.theta0, tr.omega0, cfg["g"], cfg["L"]))
    E0n = float((E0 - E0_mean) / E0_std)

    return {
        "tau": torch.tensor(tau, dtype=torch.float32),                 # [T]
        "theta": torch.tensor(theta, dtype=torch.float32),             # [T]
        "omega": torch.tensor(omega, dtype=torch.float32),             # [T]
        "dtheta_n": torch.tensor(dtheta_n, dtype=torch.float32),       # [T]
        "omega_n": torch.tensor(omega_n, dtype=torch.float32),         # [T]
        "ic_phys": torch.tensor([[tr.theta0, tr.omega0]], dtype=torch.float32),  # [1,2]
        "ic_norm": torch.tensor(icn, dtype=torch.float32).view(1, 2),  # [1,2]
        "E0": E0,
        "E0n": torch.tensor([[E0n]], dtype=torch.float32),             # [1,1]
    }

for tid in train_ids:
    DATA[("train", tid)] = build_traj_pack(trajs[tid])

for tid in test_ids:
    DATA[("test", tid)] = build_traj_pack(trajs[tid])

train_rot = []
train_osc = []
for tid in train_ids:
    E0 = DATA[("train", tid)]["E0"]
    (train_rot if E0 >= E_top else train_osc).append(tid)

print(f"[regime] train oscillation={len(train_osc)} | rotation={len(train_rot)} | E_top={E_top:.3f}")

# Conditional VAE (prior conditioned on IC + E0)
# Decoder generates omega(t), theta(t) obtained by integration
class LayerNormOrIdentity(nn.Module):
    def __init__(self, dim, use_ln=True):
        super().__init__()
        self.ln = nn.LayerNorm(dim) if use_ln else nn.Identity()
    def forward(self, x):
        return self.ln(x)

class PGCVAE(nn.Module):
    def __init__(self, latent_dim=16, enc_hidden=128, enc_layers=2,
                 dec_hidden=128, dec_layers=2, dropout=0.0, use_layernorm=True):
        super().__init__()
        # encoder input: [tau, dtheta_n, omega_n] -> q(z|x,cond)
        self.enc = nn.LSTM(
            input_size=3,
            hidden_size=enc_hidden,
            num_layers=enc_layers,
            dropout=(dropout if enc_layers > 1 else 0.0),
            batch_first=True,
            bidirectional=True,
        )
        self.enc_ln = LayerNormOrIdentity(enc_hidden * 2, use_ln=use_layernorm)
        self.to_mu = nn.Linear(enc_hidden * 2, latent_dim)
        self.to_logvar = nn.Linear(enc_hidden * 2, latent_dim)

        # conditional prior p(z|cond), cond=[ic_norm(2), E0n(1)]
        self.prior_mlp = nn.Sequential(
            nn.Linear(3, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.prior_mu = nn.Linear(128, latent_dim)
        self.prior_logvar = nn.Linear(128, latent_dim)

        # decoder input per step: [tau, ic_norm(2), E0n(1), z(latent_dim)]
        self.dec_in_dim = 1 + 2 + 1 + latent_dim
        self.dec = nn.LSTM(
            input_size=self.dec_in_dim,
            hidden_size=dec_hidden,
            num_layers=dec_layers,
            dropout=(dropout if dec_layers > 1 else 0.0),
            batch_first=True,
            bidirectional=False,
        )
        self.dec_ln = LayerNormOrIdentity(dec_hidden, use_ln=use_layernorm)
        self.omega_head = nn.Linear(dec_hidden, 1)  # output omega_n_hat (normalized)

    def encode(self, enc_in):
        # enc_in: [B,T,3]
        h, (hn, cn) = self.enc(enc_in)
        # use last layer hidden (bidirectional): hn shape [2*layers, B, H]
        # last layer forward is hn[-2], backward is hn[-1]
        h_last = torch.cat([hn[-2], hn[-1]], dim=-1)  # [B, 2H]
        h_last = self.enc_ln(h_last)
        mu = self.to_mu(h_last)
        logvar = self.to_logvar(h_last)
        return mu, logvar

    def prior(self, cond):
        # cond: [B,3]
        h = self.prior_mlp(cond)
        mu = self.prior_mu(h)
        logvar = self.prior_logvar(h)
        return mu, logvar

    @staticmethod
    def reparam(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode_omega_n(self, tau_seq, cond, z):
        # tau_seq: [B,T,1], cond: [B,3], z: [B,D]
        B, T, _ = tau_seq.shape
        cond_rep = cond.unsqueeze(1).repeat(1, T, 1)  # [B,T,3]
        z_rep = z.unsqueeze(1).repeat(1, T, 1)        # [B,T,D]
        dec_in = torch.cat([tau_seq, cond_rep, z_rep], dim=-1)  # [B,T, 1+3+D]
        h, _ = self.dec(dec_in)
        h = self.dec_ln(h)
        omega_n_hat = self.omega_head(h)  # [B,T,1]
        return omega_n_hat

model = PGCVAE(
    latent_dim=cfg["latent_dim"],
    enc_hidden=cfg["enc_hidden"],
    enc_layers=cfg["enc_layers"],
    dec_hidden=cfg["dec_hidden"],
    dec_layers=cfg["dec_layers"],
    dropout=cfg["dropout"],
    use_layernorm=cfg["use_layernorm"],
).to(device)

opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

def ramp(epoch, warmup, ramp_epochs, target):
    if epoch <= warmup:
        return 0.0
    k = min(1.0, (epoch - warmup) / max(1, ramp_epochs))
    return float(k * target)

def integrate_theta_from_omega(omega_phys, theta0_phys):
    """
    omega_phys: [B,T,1]
    theta0_phys: [B,1]
    return theta_phys: [B,T,1] with theta[0]=theta0, theta[t]=theta0+sum_{i<t} omega[i]*dt[i]
    """
    B, Tn, _ = omega_phys.shape
    theta0 = theta0_phys.view(B, 1, 1)
    incr = omega_phys[:, :-1, :] * dt_t  # [B,T-1,1]
    csum = torch.cumsum(incr, dim=1)     # [B,T-1,1]
    theta = torch.cat([theta0, theta0 + csum], dim=1)  # [B,T,1]
    return theta

def physics_loss_r2(theta_phys, omega_phys, g, L, c):
    """
    r2: domega/dt + (g/L) sin(theta) + c*omega = 0
    finite diff: domega/dt on [0..T-2], align theta,omega at left points
    """
    domega_dt = (omega_phys[:, 1:, :] - omega_phys[:, :-1, :]) / dt_t  # [B,T-1,1]
    theta_l = theta_phys[:, :-1, :]
    omega_l = omega_phys[:, :-1, :]
    r2 = domega_dt + (g / L) * torch.sin(theta_l) + c * omega_l
    return torch.mean(r2 ** 2)

def energy_loss(theta_phys, omega_phys, theta0_phys, omega0_phys, g, L):
    E = energy_torch(theta_phys, omega_phys, g, L)  # [B,T,1]
    E0 = energy_torch(theta0_phys.view(-1, 1, 1), omega0_phys.view(-1, 1, 1), g, L)  # [B,1,1]
    return torch.mean((E - E0) ** 2)

def kl_divergence_diag_gaussians(q_mu, q_logvar, p_mu, p_logvar):
    """
    KL( N(q_mu, q_var) || N(p_mu, p_var) ) for diagonal Gaussians.
    returns [B] KL per sample.
    """
    q_var = torch.exp(q_logvar)
    p_var = torch.exp(p_logvar)
    kl = 0.5 * (
        (q_var / p_var).sum(dim=-1) +
        (((p_mu - q_mu) ** 2) / p_var).sum(dim=-1) -
        q_mu.shape[-1] +
        (p_logvar - q_logvar).sum(dim=-1)
    )
    return kl

log_rows = []
train_ids_list = list(train_ids)

def sample_batch_ids(bs):
    # regime-balanced sampling if possible
    if len(train_rot) > 0 and len(train_osc) > 0:
        bs_rot = bs // 2
        bs_osc = bs - bs_rot
        rot_ids = np.random.choice(train_rot, size=min(bs_rot, len(train_rot)), replace=False).tolist()
        osc_ids = np.random.choice(train_osc, size=min(bs_osc, len(train_osc)), replace=False).tolist()
        batch = rot_ids + osc_ids
        # if underfilled (rare when list smaller), top up from all
        if len(batch) < bs:
            extra = np.random.choice(train_ids_list, size=bs - len(batch), replace=False).tolist()
            batch += extra
        return batch
    # fallback: uniform
    return np.random.choice(train_ids_list, size=min(bs, len(train_ids_list)), replace=False).tolist()

for epoch in range(1, cfg["epochs"] + 1):
    model.train()

    lam_kl   = ramp(epoch, cfg["warmup_epochs"], cfg["ramp_epochs"], cfg["lambda_kl_target"])
    lam_phys = ramp(epoch, cfg["warmup_epochs"], cfg["ramp_epochs"], cfg["lambda_phys_target"])
    lam_E    = ramp(epoch, cfg["warmup_epochs"], cfg["ramp_epochs"], cfg["lambda_energy_target"])

    bs = min(cfg["batch_size_traj"], len(train_ids_list))
    batch_ids = sample_batch_ids(bs)

    # stack batch (CPU->GPU)
    tau = torch.stack([DATA[("train", tid)]["tau"] for tid in batch_ids], dim=0).to(device).unsqueeze(-1)  # [B,T,1]
    dtheta_n = torch.stack([DATA[("train", tid)]["dtheta_n"] for tid in batch_ids], dim=0).to(device).unsqueeze(-1)  # [B,T,1]
    omega_n = torch.stack([DATA[("train", tid)]["omega_n"] for tid in batch_ids], dim=0).to(device).unsqueeze(-1)    # [B,T,1]

    ic_phys = torch.cat([DATA[("train", tid)]["ic_phys"] for tid in batch_ids], dim=0).to(device)  # [B,2]
    ic_norm = torch.cat([DATA[("train", tid)]["ic_norm"] for tid in batch_ids], dim=0).to(device)  # [B,2]
    E0n = torch.cat([DATA[("train", tid)]["E0n"] for tid in batch_ids], dim=0).to(device)          # [B,1]

    theta0 = ic_phys[:, 0:1]
    omega0 = ic_phys[:, 1:2]

    cond = torch.cat([ic_norm, E0n], dim=-1)  # [B,3]

    # encoder input: [tau, dtheta_n, omega_n]
    enc_in = torch.cat([tau, dtheta_n, omega_n], dim=-1)  # [B,T,3]
    q_mu, q_logvar = model.encode(enc_in)

    # conditional prior
    p_mu, p_logvar = model.prior(cond)

    # reparameterize
    z = model.reparam(q_mu, q_logvar)

    # decode omega_n_hat
    omega_n_hat = model.decode_omega_n(tau, cond, z)  # [B,T,1]
    omega_phys_hat = omega_n_hat * omega_std_t + omega_mean_t  # [B,T,1]

    # integrate to theta_phys_hat
    theta_phys_hat = integrate_theta_from_omega(omega_phys_hat, theta0)  # [B,T,1]
    dtheta_phys_hat = theta_phys_hat - theta0.view(-1, 1, 1)

    # normalize dtheta_hat for reconstruction loss
    dtheta_n_hat = (dtheta_phys_hat - dtheta_mean_t) / dtheta_std_t

    # reconstruction losses (normalized space)
    L_omega_rec = F.mse_loss(omega_n_hat, omega_n)
    L_theta_rec = F.mse_loss(dtheta_n_hat, dtheta_n)
    L_rec = cfg["w_theta_rec"] * L_theta_rec + cfg["w_omega_rec"] * L_omega_rec

    # KL(q||p)
    kl_per = kl_divergence_diag_gaussians(q_mu, q_logvar, p_mu, p_logvar)  # [B]
    kl = kl_per.mean()
    if cfg["kl_free_bits"] and cfg["kl_free_bits"] > 0:
        kl = torch.clamp(kl, min=float(cfg["kl_free_bits"]))

    # physics + energy (physical space)
    L_phys = physics_loss_r2(theta_phys_hat, omega_phys_hat, cfg["g"], cfg["L"], cfg["c"]) if lam_phys > 0 else torch.tensor(0.0, device=device)
    L_energy = energy_loss(theta_phys_hat, omega_phys_hat, theta0, omega0, cfg["g"], cfg["L"]) if lam_E > 0 else torch.tensor(0.0, device=device)

    loss = L_rec + lam_kl * kl + lam_phys * L_phys + lam_E * L_energy

    opt.zero_grad()
    loss.backward()
    if cfg["grad_clip"] is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
    opt.step()

    if epoch % 50 == 0 or epoch == 1:
        row = {
            "epoch": epoch,
            "loss_total": float(loss.item()),
            "loss_rec": float(L_rec.item()),
            "loss_theta_rec": float(L_theta_rec.item()),
            "loss_omega_rec": float(L_omega_rec.item()),
            "loss_kl": float(kl.item()),
            "loss_phys": float(L_phys.item()),
            "loss_energy": float(L_energy.item()),
            "lambda_kl": lam_kl,
            "lambda_phys": lam_phys,
            "lambda_energy": lam_E,
            "batch_size_traj": bs,
        }
        log_rows.append(row)
        print(row)

pd.DataFrame(log_rows).to_csv(RUN_DIR / "train_log.csv", index=False)

torch.save({
    "model_state": model.state_dict(),
    "ic_mean": ic_mean.tolist(),
    "ic_std": ic_std.tolist(),
    "omega_mean": float(omega_mean),
    "omega_std": float(omega_std),
    "dtheta_mean": float(dtheta_mean),
    "dtheta_std": float(dtheta_std),
    "E0_mean": float(E0_mean),
    "E0_std": float(E0_std),
    "t_min": t_min,
    "t_max": t_max,
    "config": cfg,
}, RUN_DIR / "model_ckpt.pt")

print("Saved:", RUN_DIR.resolve())


model.eval()
predictions = {}

with torch.no_grad():
    for tid in test_ids:
        pack = DATA[("test", tid)]
        tau = pack["tau"].to(device).unsqueeze(0).unsqueeze(-1)    # [1,T,1]
        ic_phys = pack["ic_phys"].to(device)                       # [1,2]
        ic_norm = pack["ic_norm"].to(device)                       # [1,2]
        E0n = pack["E0n"].to(device)                               # [1,1]

        theta0 = ic_phys[:, 0:1]
        omega0 = ic_phys[:, 1:2]
        cond = torch.cat([ic_norm, E0n], dim=-1)                   # [1,3]

        # conditional prior
        p_mu, p_logvar = model.prior(cond)
        z = p_mu  # deterministic: use mean

        omega_n_hat = model.decode_omega_n(tau, cond, z)           # [1,T,1]
        omega_hat = omega_n_hat * omega_std_t + omega_mean_t       # [1,T,1]
        theta_hat = integrate_theta_from_omega(omega_hat, theta0)  # [1,T,1]

        predictions[tid] = (
            theta_hat.squeeze(0).squeeze(-1).cpu().numpy(),
            omega_hat.squeeze(0).squeeze(-1).cpu().numpy(),
        )

df_test = evaluate_dataset(trajs, test_ids, predictions, g=cfg["g"], L=cfg["L"], c=cfg["c"])

# add E0 + regime for analysis
E0_list, regime_list = [], []
for tid in test_ids:
    tr = trajs[tid]
    E0 = float(energy_np(tr.theta0, tr.omega0, cfg["g"], cfg["L"]))
    E0_list.append(E0)
    regime_list.append("oscillation" if E0 < E_top else "rotation")
df_test["E0"] = E0_list
df_test["regime"] = regime_list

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
        tag=f"PGCVAE_test_{tid}",
        dpi=cfg["dpi"],
        show=False,
        legend_bold=True
    )
    if i % 10 == 0 or i == len(test_ids):
        print(f"[plot] saved {i}/{len(test_ids)} test traj figures")

print("Done. Figures:", FIG_DIR.resolve())