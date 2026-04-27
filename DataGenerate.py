import math
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

SEED = 42
rng = np.random.default_rng(SEED)

# Physics
g = 9.81
L = 1.0
c = 0.0  # damping (0.0 = undamped)
m = 1.0  # mass (only for energy computation)

# Time grid (>=1000 steps recommended)
T = 10.0
steps = 1500
t = np.linspace(0.0, T, steps, dtype=np.float64)

# Initial conditions (>=100 trajectories)
n_traj = 120
theta0_low, theta0_high = -math.pi, math.pi
omega0_low, omega0_high = -2.0, 2.0

# Split
train_ratio = 0.8

# Optional observation noise
ADD_NOISE = False
noise_std_theta = 0.01
noise_std_omega = 0.01

# Output Excel
out_dir = Path("pendulum_dataset")
out_dir.mkdir(parents=True, exist_ok=True)
excel_path = out_dir / "pendulum_sim_dataset.xlsx"

# ODE + RK4 integrator
def rhs(theta: float, omega: float):
    """theta' = omega; omega' = -(g/L) sin(theta) - c*omega"""
    dtheta = omega
    domega = -(g / L) * math.sin(theta) - c * omega
    return dtheta, domega

def rk4_integrate(theta0: float, omega0: float, t: np.ndarray):
    """Fixed-step RK4 integration on grid t."""
    theta = np.empty_like(t, dtype=np.float64)
    omega = np.empty_like(t, dtype=np.float64)
    theta[0], omega[0] = theta0, omega0

    th, om = theta0, omega0
    for i in range(len(t) - 1):
        dt = float(t[i + 1] - t[i])

        k1_th, k1_om = rhs(th, om)
        k2_th, k2_om = rhs(th + 0.5*dt*k1_th, om + 0.5*dt*k1_om)
        k3_th, k3_om = rhs(th + 0.5*dt*k2_th, om + 0.5*dt*k2_om)
        k4_th, k4_om = rhs(th + dt*k3_th,     om + dt*k3_om)

        th = th + (dt/6.0)*(k1_th + 2*k2_th + 2*k3_th + k4_th)
        om = om + (dt/6.0)*(k1_om + 2*k2_om + 2*k3_om + k4_om)

        theta[i+1], omega[i+1] = th, om

    return theta, omega


# Sample ICs & simulate
theta0 = rng.uniform(theta0_low, theta0_high, size=n_traj).astype(np.float64)
omega0 = rng.uniform(omega0_low, omega0_high, size=n_traj).astype(np.float64)

theta = np.empty((n_traj, steps), dtype=np.float64)
omega = np.empty((n_traj, steps), dtype=np.float64)

for i in range(n_traj):
    th, om = rk4_integrate(float(theta0[i]), float(omega0[i]), t)
    theta[i] = th
    omega[i] = om

# Optional noisy observations
if ADD_NOISE:
    theta_obs = theta + rng.normal(0.0, noise_std_theta, size=theta.shape)
    omega_obs = omega + rng.normal(0.0, noise_std_omega, size=omega.shape)
else:
    theta_obs = theta.copy()
    omega_obs = omega.copy()


# Energy (diagnostic): E = 0.5*(L*omega)^2 + gL(1-cos(theta))
E = 0.5 * m * (L * omega)**2 + m * g * L * (1.0 - np.cos(theta))

# Exact derivatives from ODE (useful for HNN supervision / residual checks)
dtheta_dt = omega
domega_dt = -(g / L) * np.sin(theta) - c * omega

idx = np.arange(n_traj, dtype=np.int64)
rng.shuffle(idx)
n_train = int(round(train_ratio * n_traj))
train_idx = idx[:n_train]
test_idx = idx[n_train:]

split = np.array(["train"] * n_traj, dtype=object)
split[test_idx] = "test"

# Trajectory long table (one row per (traj_id, time_idx))
traj_ids = np.repeat(np.arange(n_traj, dtype=np.int64), steps)
time_idx = np.tile(np.arange(steps, dtype=np.int64), n_traj)
t_col = np.tile(t, n_traj)

df_traj = pd.DataFrame({
    "traj_id": traj_ids,
    "split": np.repeat(split, steps),
    "time_idx": time_idx,
    "t": t_col,

    # clean
    "theta": theta.reshape(-1),
    "omega": omega.reshape(-1),

    # observed
    "theta_obs": theta_obs.reshape(-1),
    "omega_obs": omega_obs.reshape(-1),

    # exact derivatives
    "dtheta_dt": dtheta_dt.reshape(-1),
    "domega_dt": domega_dt.reshape(-1),

    # diagnostics
    "energy": E.reshape(-1),
    "theta0": np.repeat(theta0, steps),
    "omega0": np.repeat(omega0, steps),
})

df_ic = pd.DataFrame({
    "traj_id": np.arange(n_traj, dtype=np.int64),
    "split": split,
    "theta0": theta0,
    "omega0": omega0,
    "energy0": E[:, 0],
})

# Energy drift summary (relative)
E0 = E[:, [0]]
rel_drift = np.max(np.abs(E - E0), axis=1) / (np.abs(E0[:, 0]) + 1e-12)
df_energy_summary = pd.DataFrame({
    "traj_id": np.arange(n_traj, dtype=np.int64),
    "split": split,
    "energy0": E[:, 0],
    "rel_energy_drift": rel_drift,
})

df_meta = pd.DataFrame({
    "key": [
        "SEED","g","L","c","m","T","steps","n_traj",
        "theta0_low","theta0_high","omega0_low","omega0_high",
        "train_ratio","ADD_NOISE","noise_std_theta","noise_std_omega"
    ],
    "value": [
        SEED,g,L,c,m,T,steps,n_traj,
        theta0_low,theta0_high,omega0_low,omega0_high,
        train_ratio,ADD_NOISE,noise_std_theta,noise_std_omega
    ]
})

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    df_meta.to_excel(writer, sheet_name="meta", index=False)
    df_ic.to_excel(writer, sheet_name="initial_conditions", index=False)
    df_energy_summary.to_excel(writer, sheet_name="energy_summary", index=False)
    df_traj.to_excel(writer, sheet_name="trajectories_long", index=False)

print(f"Excel dataset saved to: {excel_path.resolve()}")
print("Sheets: meta, initial_conditions, energy_summary, trajectories_long")
print(f"Rows in trajectories_long: {len(df_traj):,} (Excel limit: 1,048,576)")

fig_dir = Path("pendulum_dataset/figs")
fig_dir.mkdir(parents=True, exist_ok=True)
DPI = 200

plt.rcParams.update({
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
})

LEGEND_PROP = {"weight": "bold"}

def save_show(fig, name: str):
    """Save figure with dpi=200 and tight bbox, then show and close."""
    out = fig_dir / f"{name}.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Saved: {out.resolve()}")


# FIXED seed for visualization sampling
PLOT_SEED = 123
rng_plot = np.random.default_rng(PLOT_SEED)

k = 6
sel = rng_plot.choice(np.arange(n_traj), size=k, replace=False)

# (1) theta(t)
fig = plt.figure()
for i in sel:
    plt.plot(t, theta[i], label=f"traj {i}")
plt.xlabel("t")
plt.ylabel("theta (rad)")
plt.title("Sample trajectories: theta(t)")
plt.legend(prop=LEGEND_PROP)
plt.tight_layout()
save_show(fig, "theta_t_examples")

# (2) omega(t)
fig = plt.figure()
for i in sel:
    plt.plot(t, omega[i], label=f"traj {i}")
plt.xlabel("t")
plt.ylabel("omega (rad/s)")
plt.title("Sample trajectories: omega(t)")
plt.legend(prop=LEGEND_PROP)
plt.tight_layout()
save_show(fig, "omega_t_examples")

# (3) phase portrait
fig = plt.figure()
for i in sel:
    plt.plot(theta[i], omega[i], label=f"traj {i}")
plt.xlabel("theta (rad)")
plt.ylabel("omega (rad/s)")
plt.title("Phase portraits (omega vs theta)")
plt.legend(prop=LEGEND_PROP)
plt.tight_layout()
save_show(fig, "phase_portraits")

# (4) energy(t)
fig = plt.figure()
for i in sel:
    plt.plot(t, E[i], label=f"traj {i}")
plt.xlabel("t")
plt.ylabel("Energy")
plt.title("Energy(t) examples (undamped should be ~constant)")
plt.legend(prop=LEGEND_PROP)
plt.tight_layout()
save_show(fig, "energy_t_examples")

# (5) initial conditions scatter (train vs test)
fig = plt.figure()
plt.scatter(theta0[train_idx], omega0[train_idx], s=14, alpha=0.75, label="train")
plt.scatter(theta0[test_idx], omega0[test_idx], s=14, alpha=0.75, label="test")
plt.xlabel("theta0")
plt.ylabel("omega0")
plt.title("Initial conditions: train vs test")
plt.legend(prop=LEGEND_PROP)
plt.tight_layout()
save_show(fig, "initial_conditions_scatter")