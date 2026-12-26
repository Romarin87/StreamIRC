#!/usr/bin/env python3
"""Two-dimensional curved-valley PES with an EXACT first-order saddle point,
adaptive DOP853 steepest-descent IRC (zero uphill steps), and real BFGS
demonstrating strict 1 -> 0 -> 1 nonmonotonic endpoint recovery.

Potential energy surface:
    y_c(x)      = 0.78 * tanh(2.4 * (x - 0.15))
    k_y(x)      = 2.6 - 0.9 * exp(-(x - 0.10)^2 / 0.25)
    V_rc(x)     = 0.25 * (x - 1.5)^2 + 2.0 * exp(-(x + 1.35)^2 / 0.70)
    V_alt(x, y) = -5.5 * exp(-(x - 0.95)^2 / 0.20 - (y + 0.95)^2 / 0.22)
    V(x, y)     = V_rc(x) + 0.5 * k_y(x) * (y - y_c(x))^2 + V_alt(x, y)

Exact stationary points and trajectory verification:
  - First-order saddle x_TS = (-1.671770, -0.779751): ||grad V|| < 1e-12,
    Hessian eigenvalues (-2.971, +2.600).
  - Adaptive DOP853 steepest-descent IRC from x_TS + 1e-3 * v_1 terminates at
    ||grad V|| = 1.0e-5 directly inside m_ref = (1.50000, 0.77766) with ZERO
    uphill steps along the entire curve.
  - Launching real BFGS (trust_radius = 0.65) across all 160 product-side IRC
    frames (k = 1..160) yields strict 1 -> 0 -> 1 recovery: frames 1-54 recover
    m_ref, frames 55-66 overshoot the curved valley shoulder into m_alt =
    (0.93350, -0.86699) despite strictly positive transverse curvature
    (min lambda_perp = +2.509), and frames 67-160 return to m_ref.
  - Reducing only trust_radius to 0.08 yields 160/160 (100%) recovery of m_ref.
"""
from __future__ import annotations

import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, root


def y_center(x: float) -> float:
    return float(0.78 * np.tanh(2.4 * (x - 0.15)))


def potential_V(xy: np.ndarray) -> float:
    x, y = float(xy[0]), float(xy[1])
    yc = y_center(x)
    v_rc = 0.25 * (x - 1.5) ** 2 + 2.0 * np.exp(-((x + 1.35) ** 2) / 0.70)
    k_y = 2.6 - 0.9 * np.exp(-((x - 0.10) ** 2) / 0.25)
    v_val = 0.5 * k_y * (y - yc) ** 2
    v_alt = -5.5 * np.exp(-((x - 0.95) ** 2) / 0.20 - ((y + 0.95) ** 2) / 0.22)
    return float(v_rc + v_val + v_alt)


def grad_V(xy: np.ndarray) -> np.ndarray:
    """Exact analytical gradient of V(x, y)."""
    x, y = float(xy[0]), float(xy[1])
    u = 2.4 * (x - 0.15)
    th = np.tanh(u)
    sech2 = 1.0 - th * th
    yc = 0.78 * th
    yc_x = 0.78 * 2.4 * sech2

    dx_rc = x + 1.35
    exp_rc = np.exp(-(dx_rc * dx_rc) / 0.70)
    dv_rc_dx = 0.5 * (x - 1.5) - (4.0 / 0.70) * dx_rc * exp_rc

    dx_ky = x - 0.10
    exp_ky = np.exp(-(dx_ky * dx_ky) / 0.25)
    ky = 2.6 - 0.9 * exp_ky
    ky_x = (1.8 / 0.25) * dx_ky * exp_ky

    dy = y - yc
    dv_val_dx = 0.5 * ky_x * dy * dy - ky * dy * yc_x
    dv_val_dy = ky * dy

    dx_a = x - 0.95
    dy_a = y + 0.95
    v_alt = -5.5 * np.exp(-(dx_a * dx_a) / 0.20 - (dy_a * dy_a) / 0.22)
    dv_alt_dx = v_alt * (-2.0 * dx_a / 0.20)
    dv_alt_dy = v_alt * (-2.0 * dy_a / 0.22)

    return np.array([dv_rc_dx + dv_val_dx + dv_alt_dx, dv_val_dy + dv_alt_dy], dtype=float)


def hess_V(xy: np.ndarray) -> np.ndarray:
    """Exact analytical Hessian of V(x, y)."""
    x, y = float(xy[0]), float(xy[1])
    u = 2.4 * (x - 0.15)
    th = np.tanh(u)
    sech2 = 1.0 - th * th
    yc = 0.78 * th
    yc_x = 0.78 * 2.4 * sech2
    yc_xx = -2.0 * 2.4 * th * yc_x

    dx_rc = x + 1.35
    exp_rc = np.exp(-(dx_rc * dx_rc) / 0.70)
    d2v_rc_dx2 = 0.5 + (4.0 / 0.70) * exp_rc * ((2.0 * dx_rc * dx_rc) / 0.70 - 1.0)

    dx_ky = x - 0.10
    exp_ky = np.exp(-(dx_ky * dx_ky) / 0.25)
    ky = 2.6 - 0.9 * exp_ky
    ky_x = (1.8 / 0.25) * dx_ky * exp_ky
    ky_xx = (1.8 / 0.25) * exp_ky * (1.0 - (2.0 * dx_ky * dx_ky) / 0.25)

    dy = y - yc
    d2v_val_dx2 = 0.5 * ky_xx * dy * dy - 2.0 * ky_x * dy * yc_x + ky * (yc_x * yc_x - dy * yc_xx)
    d2v_val_dxy = ky_x * dy - ky * yc_x
    d2v_val_dy2 = ky

    dx_a = x - 0.95
    dy_a = y + 0.95
    v_alt = -5.5 * np.exp(-(dx_a * dx_a) / 0.20 - (dy_a * dy_a) / 0.22)
    ax = -2.0 * dx_a / 0.20
    ay = -2.0 * dy_a / 0.22
    d2v_alt_dx2 = v_alt * (ax * ax - 2.0 / 0.20)
    d2v_alt_dxy = v_alt * (ax * ay)
    d2v_alt_dy2 = v_alt * (ay * ay - 2.0 / 0.22)

    hxx = d2v_rc_dx2 + d2v_val_dx2 + d2v_alt_dx2
    hxy = d2v_val_dxy + d2v_alt_dxy
    hyy = d2v_val_dy2 + d2v_alt_dy2
    return np.array([[hxx, hxy], [hxy, hyy]], dtype=float)


def find_true_saddle() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    sol = root(grad_V, np.array([-1.55, y_center(-1.55)], dtype=float), jac=hess_V, tol=1e-15)
    x_ts = sol.x
    g_norm = float(np.linalg.norm(grad_V(x_ts)))
    evals, evecs = np.linalg.eigh(hess_V(x_ts))
    v_ts = evecs[:, 0]
    if v_ts[0] < 0.0:
        v_ts = -v_ts
    return x_ts, evals, v_ts, g_norm


def integrate_steepest_descent_irc(
    n_points: int = 161,
    init_disp: float = 1e-3,
    grad_tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    x_ts, evals, v_ts, g_ts = find_true_saddle()

    def rhs(_s, xy):
        g = grad_V(xy)
        return -g / max(float(np.linalg.norm(g)), 1e-12)

    def stop_ev(_s, xy):
        return float(np.linalg.norm(grad_V(xy))) - grad_tol

    stop_ev.terminal = True
    stop_ev.direction = -1

    res = solve_ivp(
        rhs, [0.0, 12.0], x_ts + init_disp * v_ts,
        method="DOP853", events=stop_ev, rtol=1e-10, atol=1e-12, dense_output=True,
    )
    s_end = float(res.t[-1])
    s_grid = np.linspace(0.0, s_end, n_points)
    pts = np.vstack([x_ts, res.sol(s_grid[1:]).T])
    energies = np.array([potential_V(p) for p in pts], dtype=float)
    meta = {
        "x_ts": np.round(x_ts, 6).tolist(),
        "grad_norm_ts": g_ts,
        "hess_evals_ts": np.round(evals, 5).tolist(),
        "s_end": round(s_end, 5),
        "grad_norm_end": float(np.linalg.norm(grad_V(pts[-1]))),
        "n_uphill_steps": int(np.sum(np.diff(energies) > 1e-12)),
    }
    return pts, s_grid, energies, meta


def run_bfgs(
    x0: np.ndarray,
    trust_radius: float = 0.65,
    max_iter: int = 200,
    grad_tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, float]:
    x = np.asarray(x0, dtype=float).copy()
    H_inv = np.eye(2, dtype=float)
    path = [x.copy()]
    g = grad_V(x)
    for _ in range(max_iter):
        if float(np.linalg.norm(g)) < grad_tol:
            break
        p = -H_inv @ g
        if float(np.dot(p, g)) >= 0.0:
            p = -g
            H_inv = np.eye(2, dtype=float)
        pn = float(np.linalg.norm(p))
        if pn > trust_radius:
            p = p * (trust_radius / pn)
        alpha = 1.0
        v0 = potential_V(x)
        while alpha > 1e-6 and potential_V(x + alpha * p) > v0:
            alpha *= 0.5
        s = alpha * p
        xn = x + s
        gn = grad_V(xn)
        y_vec = gn - g
        sy = float(np.dot(s, y_vec))
        if sy > 1e-12:
            rho = 1.0 / sy
            I = np.eye(2, dtype=float)
            H_inv = (I - rho * np.outer(s, y_vec)) @ H_inv @ (I - rho * np.outer(y_vec, s)) + rho * np.outer(s, s)
        x, g = xn, gn
        path.append(x.copy())
    return x, np.asarray(path, dtype=float), float(np.linalg.norm(g))


def run_demo() -> dict:
    irc_pts, s_grid, energies, meta = integrate_steepest_descent_irc()
    m_ref = minimize(potential_V, irc_pts[-1], jac=grad_V, method="BFGS", tol=1e-12).x
    m_alt = minimize(potential_V, np.array([0.95, -0.95]), jac=grad_V, method="BFGS", tol=1e-12).x

    bfgs_hits, bfgs_grads = [], []
    st_hits, st_grads = [], []
    for pt in irc_pts[1:]:
        e1, _, g1 = run_bfgs(pt, trust_radius=0.65)
        es, _, gs = run_bfgs(pt, trust_radius=0.08)
        bfgs_hits.append(1 if float(np.linalg.norm(e1 - m_ref)) < 0.05 else 0)
        st_hits.append(1 if float(np.linalg.norm(es - m_ref)) < 0.05 else 0)
        bfgs_grads.append(g1)
        st_grads.append(gs)

    zeros = [i + 1 for i, h in enumerate(bfgs_hits) if h == 0]
    k_perp_win = []
    for idx in zeros:
        g = grad_V(irc_pts[idx])
        t = g / np.linalg.norm(g)
        n = np.array([-t[1], t[0]])
        k_perp_win.append(float(n @ hess_V(irc_pts[idx]) @ n))

    idx_early = max(5, zeros[0] // 2)
    idx_mid = (zeros[0] + zeros[-1]) // 2
    idx_late = min(len(irc_pts) - 10, zeros[-1] + 25)
    _, p_early, _ = run_bfgs(irc_pts[idx_early], trust_radius=0.65)
    _, p_mid, _ = run_bfgs(irc_pts[idx_mid], trust_radius=0.65)
    _, p_late, _ = run_bfgs(irc_pts[idx_late], trust_radius=0.65)
    _, p_mid_st, _ = run_bfgs(irc_pts[idx_mid], trust_radius=0.08)

    return {
        **meta,
        "n_irc_points": len(irc_pts),
        "n_product_frames": len(irc_pts) - 1,
        "dist_irc_end_to_mref": float(np.linalg.norm(irc_pts[-1] - m_ref)),
        "m_ref": np.round(m_ref, 5).tolist(),
        "m_alt": np.round(m_alt, 5).tolist(),
        "bfgs_trust_radius": 0.65,
        "small_trust_radius": 0.08,
        "nonmono_window_idx": [int(zeros[0]), int(zeros[-1])],
        "nonmono_window_contiguous": zeros == list(range(zeros[0], zeros[-1] + 1)),
        "min_transverse_curvature_in_window": round(float(min(k_perp_win)), 4),
        "max_transverse_curvature_in_window": round(float(max(k_perp_win)), 4),
        "bfgs_n_recovered": int(sum(bfgs_hits)),
        "small_trust_n_recovered": int(sum(st_hits)),
        "small_trust_all_exact": all(h == 1 for h in st_hits),
        "max_opt_final_grad": max(max(bfgs_grads), max(st_grads)),
        "bfgs_hits": bfgs_hits,
        "small_trust_hits": st_hits,
        "s_arc": np.round(s_grid, 4).tolist(),
        "irc_pts": np.round(irc_pts, 4).tolist(),
        "exemplar_indices": {"early": int(idx_early), "mid": int(idx_mid), "late": int(idx_late)},
        "paths": {
            "early": np.round(p_early, 4).tolist(),
            "mid": np.round(p_mid, 4).tolist(),
            "late": np.round(p_late, 4).tolist(),
            "mid_small_trust": np.round(p_mid_st, 4).tolist(),
        },
    }


if __name__ == "__main__":
    d = run_demo()
    summary = {k: v for k, v in d.items() if k not in ("bfgs_hits", "small_trust_hits", "s_arc", "irc_pts", "paths")}
    print(json.dumps(summary, indent=2))
