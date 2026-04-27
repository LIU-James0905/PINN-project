# PINN_utils.py
# ============================================================
# Utilities for Simple Pendulum PINN benchmarking:
#  - Load Excel dataset (multi-sheet) into trajectory objects
#  - Train/test split by trajectory
#  - Model-agnostic evaluation metrics:
#       * Accuracy: MSE/MAE for theta/omega/state
#       * Stability: rollout error curves
#       * Physics consistency: finite-difference ODE residuals, energy drift
#  - Visualization helpers (bold font + configurable dpi saving)
# ============================================================

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterable, Any

import numpy as np
import pandas as pd


# ----------------------------
# Data structures
# ----------------------------
@dataclass(frozen=True)
class Trajectory:
    traj_id: int
    split: str
    t: np.ndarray
    theta: np.ndarray
    omega: np.ndarray
    theta_obs: np.ndarray
    omega_obs: np.ndarray
    energy: np.ndarray
    theta0: float
    omega0: float


# ----------------------------
# Excel loading / trajectory building
# ----------------------------
def load_excel_dataset(excel_path: Path, engine: str = "openpyxl") -> Dict[str, pd.DataFrame]:
    """
    Load all sheets from an Excel workbook into a dict of DataFrames.

    Parameters
    ----------
    excel_path : Path
        Path to the Excel file.
    engine : str
        Excel engine. Use "openpyxl" for .xlsx.

    Returns
    -------
    Dict[str, pd.DataFrame]
        Mapping sheet_name -> DataFrame
    """
    excel_path = Path(excel_path)
    if not excel_path.exists():
        raise FileNotFoundError(f"Excel file not found: {excel_path}")

    xls = pd.ExcelFile(excel_path, engine=engine)
    sheets: Dict[str, pd.DataFrame] = {}
    for name in xls.sheet_names:
        sheets[name] = pd.read_excel(xls, sheet_name=name)
    return sheets


def build_trajectories(df_traj_long: pd.DataFrame) -> Dict[int, Trajectory]:
    """
    Convert the long-format trajectory table into a dict of Trajectory objects.

    Expected columns in df_traj_long:
      traj_id, split, time_idx, t,
      theta, omega, theta_obs, omega_obs, energy, theta0, omega0

    Returns
    -------
    Dict[int, Trajectory]
        traj_id -> Trajectory
    """
    required_cols = {
        "traj_id", "split", "time_idx", "t",
        "theta", "omega", "theta_obs", "omega_obs",
        "energy", "theta0", "omega0",
    }
    missing = required_cols - set(df_traj_long.columns)
    if missing:
        raise ValueError(f"Missing required columns in trajectories_long: {sorted(missing)}")

    df = df_traj_long.sort_values(["traj_id", "time_idx"]).copy()

    trajs: Dict[int, Trajectory] = {}
    for traj_id, gdf in df.groupby("traj_id", sort=True):
        split = str(gdf["split"].iloc[0])

        t = gdf["t"].to_numpy(dtype=np.float64)
        theta = gdf["theta"].to_numpy(dtype=np.float64)
        omega = gdf["omega"].to_numpy(dtype=np.float64)
        theta_obs = gdf["theta_obs"].to_numpy(dtype=np.float64)
        omega_obs = gdf["omega_obs"].to_numpy(dtype=np.float64)
        energy = gdf["energy"].to_numpy(dtype=np.float64)

        theta0 = float(gdf["theta0"].iloc[0])
        omega0 = float(gdf["omega0"].iloc[0])

        trajs[int(traj_id)] = Trajectory(
            traj_id=int(traj_id),
            split=split,
            t=t,
            theta=theta,
            omega=omega,
            theta_obs=theta_obs,
            omega_obs=omega_obs,
            energy=energy,
            theta0=theta0,
            omega0=omega0,
        )

    return trajs


def split_trajectories(trajs: Dict[int, Trajectory]) -> Tuple[List[int], List[int]]:
    """
    Split trajectories by the Trajectory.split label.

    Returns
    -------
    (train_ids, test_ids)
    """
    train_ids: List[int] = []
    test_ids: List[int] = []
    for tid, tr in trajs.items():
        s = tr.split.lower()
        if s == "train":
            train_ids.append(tid)
        elif s == "test":
            test_ids.append(tid)
        else:
            raise ValueError(f"Unknown split label '{tr.split}' for traj_id={tid}")
    train_ids.sort()
    test_ids.sort()
    return train_ids, test_ids


def load_trajectories_from_excel(
    excel_path: Path,
    trajectories_sheet: str = "trajectories_long",
    engine: str = "openpyxl",
) -> Tuple[Dict[int, Trajectory], List[int], List[int], Dict[str, pd.DataFrame]]:
    """
    Convenience wrapper: load Excel -> build trajectories -> split.

    Returns
    -------
    trajs, train_ids, test_ids, sheets
    """
    sheets = load_excel_dataset(excel_path, engine=engine)
    if trajectories_sheet not in sheets:
        raise KeyError(f"Sheet '{trajectories_sheet}' not found. Available sheets: {list(sheets.keys())}")
    trajs = build_trajectories(sheets[trajectories_sheet])
    train_ids, test_ids = split_trajectories(trajs)
    return trajs, train_ids, test_ids, sheets


# ----------------------------
# Metrics: accuracy
# ----------------------------
def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y_true - y_pred)))


def rollout_error_curve(
    theta_true: np.ndarray,
    omega_true: np.ndarray,
    theta_pred: np.ndarray,
    omega_pred: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Per-time-step error curves for long-horizon stability evaluation.
    Returns arrays of shape (T,).
    """
    theta_true = np.asarray(theta_true, dtype=np.float64)
    omega_true = np.asarray(omega_true, dtype=np.float64)
    theta_pred = np.asarray(theta_pred, dtype=np.float64)
    omega_pred = np.asarray(omega_pred, dtype=np.float64)

    e_theta = np.abs(theta_true - theta_pred)
    e_omega = np.abs(omega_true - omega_pred)
    e_state_l2 = np.sqrt((theta_true - theta_pred) ** 2 + (omega_true - omega_pred) ** 2)
    return {"abs_theta": e_theta, "abs_omega": e_omega, "l2_state": e_state_l2}


# ----------------------------
# Physics consistency: finite-difference residuals + energy
# ----------------------------
def physics_residuals_fd(
    t: np.ndarray,
    theta: np.ndarray,
    omega: np.ndarray,
    g: float = 9.81,
    L: float = 1.0,
    c: float = 0.0,
) -> Dict[str, np.ndarray]:
    """
    Finite-difference ODE residuals:
      r_theta = dtheta/dt - omega
      r_omega = domega/dt + (g/L) sin(theta) + c*omega
    """
    t = np.asarray(t, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    omega = np.asarray(omega, dtype=np.float64)

    dtheta_dt = np.gradient(theta, t)
    domega_dt = np.gradient(omega, t)

    r_theta = dtheta_dt - omega
    r_omega = domega_dt + (g / L) * np.sin(theta) + c * omega
    return {"r_theta": r_theta, "r_omega": r_omega}


def summarize_residuals(res: Dict[str, np.ndarray]) -> Dict[str, float]:
    r_theta = np.asarray(res["r_theta"], dtype=np.float64)
    r_omega = np.asarray(res["r_omega"], dtype=np.float64)
    return {
        "r_theta_rms": float(np.sqrt(np.mean(r_theta ** 2))),
        "r_omega_rms": float(np.sqrt(np.mean(r_omega ** 2))),
        "r_theta_maxabs": float(np.max(np.abs(r_theta))),
        "r_omega_maxabs": float(np.max(np.abs(r_omega))),
    }


def energy_of_state(
    theta: np.ndarray,
    omega: np.ndarray,
    g: float = 9.81,
    L: float = 1.0,
    m: float = 1.0,
) -> np.ndarray:
    """
    Mechanical energy:
      E = 0.5*m*(L*omega)^2 + m*g*L*(1 - cos(theta))
    """
    theta = np.asarray(theta, dtype=np.float64)
    omega = np.asarray(omega, dtype=np.float64)
    return 0.5 * m * (L * omega) ** 2 + m * g * L * (1.0 - np.cos(theta))


def relative_energy_drift(E: np.ndarray, eps: float = 1e-12) -> float:
    """
    Relative energy drift over time:
      max_t |E(t)-E(0)| / (|E(0)| + eps)
    """
    E = np.asarray(E, dtype=np.float64)
    E0 = float(E[0])
    return float(np.max(np.abs(E - E0)) / (abs(E0) + eps))


# ----------------------------
# Unified evaluation
# ----------------------------
def evaluate_trajectory(
    tr: Trajectory,
    theta_pred: np.ndarray,
    omega_pred: np.ndarray,
    g: float = 9.81,
    L: float = 1.0,
    c: float = 0.0,
    use_observed_gt: bool = False,
) -> Dict[str, float]:
    """
    Evaluate one predicted trajectory against ground truth.

    Parameters
    ----------
    tr : Trajectory
        Ground truth trajectory container.
    theta_pred, omega_pred : np.ndarray
        Predicted signals aligned with tr.t.
    g, L, c : float
        Physics parameters for residual computations.
    use_observed_gt : bool
        If True, evaluate accuracy vs theta_obs/omega_obs instead of clean theta/omega.

    Returns
    -------
    Dict[str, float]
        Accuracy + predicted residual stats + predicted energy drift
    """
    if use_observed_gt:
        theta_true, omega_true = tr.theta_obs, tr.omega_obs
    else:
        theta_true, omega_true = tr.theta, tr.omega

    theta_pred = np.asarray(theta_pred, dtype=np.float64)
    omega_pred = np.asarray(omega_pred, dtype=np.float64)

    out: Dict[str, float] = {
        "mse_theta": mse(theta_true, theta_pred),
        "mae_theta": mae(theta_true, theta_pred),
        "mse_omega": mse(omega_true, omega_pred),
        "mae_omega": mae(omega_true, omega_pred),
        "mse_state": mse(np.stack([theta_true, omega_true], axis=1),
                         np.stack([theta_pred, omega_pred], axis=1)),
    }

    # Physics residual computed on the PREDICTION (model-agnostic)
    res_pred = physics_residuals_fd(tr.t, theta_pred, omega_pred, g=g, L=L, c=c)
    res_stats = summarize_residuals(res_pred)
    out.update({f"pred_{k}": v for k, v in res_stats.items()})

    # Energy drift computed on the PREDICTION
    E_pred = energy_of_state(theta_pred, omega_pred, g=g, L=L, m=1.0)
    out["pred_rel_energy_drift"] = relative_energy_drift(E_pred)

    return out


def evaluate_dataset(
    trajs: Dict[int, Trajectory],
    traj_ids: Iterable[int],
    predictions: Dict[int, Tuple[np.ndarray, np.ndarray]],
    g: float = 9.81,
    L: float = 1.0,
    c: float = 0.0,
    use_observed_gt: bool = False,
) -> pd.DataFrame:
    """
    Evaluate multiple trajectories. `predictions` must provide (theta_pred, omega_pred) for each traj_id.

    Returns
    -------
    pd.DataFrame
        One row per trajectory with metrics.
    """
    rows: List[Dict[str, Any]] = []
    for tid in traj_ids:
        if tid not in trajs:
            raise KeyError(f"traj_id {tid} not found in trajs")
        if tid not in predictions:
            raise KeyError(f"Missing prediction for traj_id {tid}")

        tr = trajs[tid]
        theta_pred, omega_pred = predictions[tid]
        met = evaluate_trajectory(tr, theta_pred, omega_pred, g=g, L=L, c=c, use_observed_gt=use_observed_gt)
        met = {"traj_id": tid, "split": tr.split, **met}
        rows.append(met)

    return pd.DataFrame(rows)


# ----------------------------
# Visualization helpers (bold + dpi saving)
# ----------------------------
def set_plot_style_bold() -> None:
    """
    Set Matplotlib global params to use bold font for titles/labels.
    Call this once in your notebook/script before plotting.
    """
    import matplotlib.pyplot as plt  # local import to keep utils usable without matplotlib
    plt.rcParams.update({
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
    })


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def save_figure(fig, out_path: Path, dpi: int = 200) -> None:
    """
    Save a Matplotlib figure with tight layout and specified dpi.
    """
    out_path = Path(out_path)
    _ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")


def plot_gt_vs_pred(
    tr: Trajectory,
    theta_pred: np.ndarray,
    omega_pred: np.ndarray,
    out_dir: Path,
    tag: str,
    dpi: int = 200,
    show: bool = False,
    legend_bold: bool = True,
) -> None:
    """
    Save three comparison plots for one trajectory:
      - theta(t): GT vs Pred
      - omega(t): GT vs Pred
      - phase portrait: (theta, omega)

    Parameters
    ----------
    out_dir : Path
        Directory to save figures.
    tag : str
        A short label used in filenames.
    show : bool
        If True, displays plots (not recommended for batch runs).
    """
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    _ensure_dir(out_dir)

    LEGEND_PROP = {"weight": "bold"} if legend_bold else None

    t = tr.t
    theta_true, omega_true = tr.theta, tr.omega
    theta_pred = np.asarray(theta_pred, dtype=np.float64)
    omega_pred = np.asarray(omega_pred, dtype=np.float64)

    # theta(t)
    fig = plt.figure()
    plt.plot(t, theta_true, label="GT theta")
    plt.plot(t, theta_pred, label="Pred theta")
    plt.xlabel("t")
    plt.ylabel("theta (rad)")
    plt.title(f"Theta(t): GT vs Pred (traj {tr.traj_id}, {tag})")
    plt.legend(prop=LEGEND_PROP)
    plt.tight_layout()
    save_figure(fig, out_dir / f"theta_gt_vs_pred_traj{tr.traj_id}_{tag}.png", dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)

    # omega(t)
    fig = plt.figure()
    plt.plot(t, omega_true, label="GT omega")
    plt.plot(t, omega_pred, label="Pred omega")
    plt.xlabel("t")
    plt.ylabel("omega (rad/s)")
    plt.title(f"Omega(t): GT vs Pred (traj {tr.traj_id}, {tag})")
    plt.legend(prop=LEGEND_PROP)
    plt.tight_layout()
    save_figure(fig, out_dir / f"omega_gt_vs_pred_traj{tr.traj_id}_{tag}.png", dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)

    # phase portrait
    fig = plt.figure()
    plt.plot(theta_true, omega_true, label="GT phase")
    plt.plot(theta_pred, omega_pred, label="Pred phase")
    plt.xlabel("theta (rad)")
    plt.ylabel("omega (rad/s)")
    plt.title(f"Phase portrait: GT vs Pred (traj {tr.traj_id}, {tag})")
    plt.legend(prop=LEGEND_PROP)
    plt.tight_layout()
    save_figure(fig, out_dir / f"phase_gt_vs_pred_traj{tr.traj_id}_{tag}.png", dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)


def plot_energy_drift_hist(
    rel_drift: np.ndarray,
    out_path: Path,
    bins: int = 40,
    dpi: int = 200,
    show: bool = False,
) -> None:
    """
    Plot and save histogram of relative energy drift.
    """
    import matplotlib.pyplot as plt

    rel_drift = np.asarray(rel_drift, dtype=np.float64)

    fig = plt.figure()
    plt.hist(rel_drift, bins=bins)
    plt.xlabel("relative energy drift")
    plt.ylabel("count")
    plt.title("Per-trajectory relative energy drift histogram")
    plt.tight_layout()
    save_figure(fig, out_path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)


__all__ = [
    # data
    "Trajectory",
    "load_excel_dataset",
    "build_trajectories",
    "split_trajectories",
    "load_trajectories_from_excel",
    # metrics
    "mse",
    "mae",
    "rollout_error_curve",
    "physics_residuals_fd",
    "summarize_residuals",
    "energy_of_state",
    "relative_energy_drift",
    "evaluate_trajectory",
    "evaluate_dataset",
    # plotting
    "set_plot_style_bold",
    "save_figure",
    "plot_gt_vs_pred",
    "plot_energy_drift_hist",
]
