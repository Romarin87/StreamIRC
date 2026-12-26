#!/usr/bin/env python3
"""Strictly-causal 4-OMol25-MLP IRC audit & Fail-First scheduler across T1x, ReactionQM, MOBH35, and RDB19-Rad."""
import argparse
import csv
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.io import read
from ase.optimize import BFGS
from scipy.optimize import linear_sum_assignment


import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from orca_online_irc import (
    kabsch_align,
    kabsch_rmsd,
    wl_colors,
    sym_kabsch_component as _sym_kabsch_comp_full,
    fragment_sym_kabsch_rmsd as _frag_sym_full,
    compute_endpoint_rmsd,
    bond_pairs_scale,
    connected_components,
    fragment_kabsch_rmsd,
)


def sym_kabsch_component(source, target, numbers, comp_edges, allow_reflection=True):
    return _sym_kabsch_comp_full(source, target, numbers, comp_edges, allow_reflection=allow_reflection)[0]


def fragment_sym_kabsch_rmsd(source, target, numbers, g_target, comps, allow_reflection=True):
    return _frag_sym_full(source, target, numbers, g_target, comps, allow_reflection=allow_reflection)[0]


def parse_orca_imag_mode_causal(hess_path):
    """Extract ORCA's single imaginary normal mode from ts.hess using canonical positive-largest-component sign."""
    lines = [l.strip() for l in Path(hess_path).read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    i = lines.index("$vibrational_frequencies")
    n = int(lines[i + 1])
    freqs = [float(lines[i + 2 + k].split()[1]) for k in range(n)]
    im_idx = int(np.argmin(freqs))
    j = lines.index("$normal_modes")
    rows, cols = map(int, lines[j + 1].split())
    mat = np.zeros((rows, cols), dtype=float)
    cur = j + 2
    filled = 0
    while filled < cols:
        col_ids = [int(x) for x in lines[cur].split()]
        cur += 1
        for _ in range(rows):
            parts = lines[cur].split()
            r_idx = int(parts[0])
            for k, cid in enumerate(col_ids):
                mat[r_idx, cid] = float(parts[1 + k])
            cur += 1
        filled += len(col_ids)
    mv = mat[:, im_idx].copy()
    max_idx = int(np.argmax(np.abs(mv)))
    if mv[max_idx] < 0:
        mv = -mv
    norm = float(np.linalg.norm(mv))
    if norm > 1e-12:
        mv = mv / norm
    return float(freqs[im_idx]), mv.reshape(-1, 3)


def load_calculator(model_name, device):
    base = Path(os.environ.get("STREAMIRC_MODEL_DIR", "."))
    if model_name == "mace":
        from mace.calculators import MACECalculator
        ckpt = str(base / "conformer_gate_v0/mace_cache/MACE-omol-0-extra-large-1024.model")
        return MACECalculator(model_paths=ckpt, device=device, default_dtype="float64")
    if model_name == "esen":
        from fairchem.core import FAIRChemCalculator
        from fairchem.core.units.mlip_unit import load_predict_unit
        from fairchem.core.units.mlip_unit.api.inference import InferenceSettings
        ckpt = str(base / "online_irc/models/esen/esen_sm_conserving_all.pt")
        settings = InferenceSettings(compile=False, tf32=False, activation_checkpointing=False, merge_mole=False)
        pred = load_predict_unit(path=ckpt, device=device, inference_settings=settings)
        return FAIRChemCalculator(pred, task_name="omol")
    if model_name == "dpa4c":
        from deepmd.calculator import DP
        ckpt = str(base / "online_irc/models/dpa4c/DPA4C-Plus-OMol25-100M-v20260820.pt")
        return DP(model=ckpt)
    if model_name == "dpa4":
        from deepmd.calculator import DP
        ckpt = str(base / "online_irc/models/dpa4/DPA4-Plus-OMol25-100M-v20260820.pt")
        return DP(model=ckpt)
    if model_name == "orb_v3":
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.inference.calculator import ORBCalculator
        ckpt = str(base / "online_irc/models/orb_v3/orb-v3-conservative-omol-20250820.ckpt")
        orbff, atoms_adapter = pretrained.orb_v3_conservative_omol(weights_path=ckpt, device=device, compile=False)
        return ORBCalculator(orbff, atoms_adapter=atoms_adapter, device=device)
    raise ValueError(f"Unknown model_name: {model_name}")


def attach_elec_state(atoms, model_name, charge, mult):
    if model_name in ("dpa4c", "dpa4"):
        atoms.info["charge_spin"] = np.array([charge, mult], dtype=np.float64)
    elif model_name == "orb_v3":
        atoms.info["charge"] = float(charge)
        atoms.info["spin"] = float(mult)
    else:
        atoms.info["charge"] = int(charge)
        atoms.info["spin"] = int(mult)


def steepest_descent_then_bfgs(atoms, calc, sd_steps=45, sd_step_max=0.08, bfgs_steps=150, fmax=0.05):
    a = atoms.copy()
    a.info.update(atoms.info)
    if hasattr(calc, "reset"):
        calc.reset()
    a.calc = calc
    traj_positions = [a.positions.copy()]
    masses = a.get_masses()[:, None]
    sd_done = 0
    sd_nonfinite = False
    sd_exception = None
    for _ in range(sd_steps):
        try:
            f = a.get_forces()
        except Exception as exc:
            sd_exception = str(exc)[:240]
            break
        if not np.isfinite(f).all():
            sd_nonfinite = True
            break
        maxf = float(np.linalg.norm(f, axis=1).max())
        if maxf < fmax:
            break
        step = f / np.sqrt(masses)
        norm = float(np.linalg.norm(step))
        if norm > 1e-12:
            step = step / norm * min(sd_step_max, 0.25 * maxf)
        a.positions = a.positions + step
        traj_positions.append(a.positions.copy())
        sd_done += 1
    opt = BFGS(a, logfile=None)
    bfgs_conv = False
    bfgs_exception = None
    if not sd_nonfinite and sd_exception is None:
        try:
            bfgs_conv = bool(opt.run(fmax=fmax, steps=bfgs_steps))
        except Exception as exc:
            bfgs_exception = str(exc)[:240]
    final_fmax = np.nan
    try:
        ff = a.get_forces()
        if np.isfinite(ff).all():
            final_fmax = float(np.linalg.norm(ff, axis=1).max())
    except Exception:
        pass
    traj_positions.append(a.positions.copy())
    diag = {
        "sd_steps_done": int(sd_done),
        "sd_nonfinite": bool(sd_nonfinite),
        "sd_exception": sd_exception,
        "bfgs_steps": int(getattr(opt, "nsteps", 0)),
        "bfgs_converged": bool(bfgs_conv),
        "bfgs_exception": bfgs_exception,
        "final_fmax": None if not np.isfinite(final_fmax) else float(final_fmax),
        "max_disp_A": float(np.linalg.norm(a.positions - traj_positions[0], axis=1).max()),
    }
    return a.positions.copy(), traj_positions, len(traj_positions) + int(getattr(opt, "nsteps", 0)), diag


def classify_ml_side_failure(ok_r, ok_p, graph_ok, diag):
    if diag["sd_nonfinite"] or diag["sd_exception"] or diag["bfgs_exception"]:
        return "optimizer_exception"
    if ok_r or ok_p:
        return "matched_endpoint"
    if not graph_ok:
        return "wrong_bond_graph"
    return "rmsd_exceeded_only"


def summarize_sub(rows):
    if not rows:
        return {"n": 0}
    tp = sum(1 for r in rows if r["dft_cert"] and r["ml_cert"])
    fp = sum(1 for r in rows if (not r["dft_cert"]) and r["ml_cert"])
    tn = sum(1 for r in rows if (not r["dft_cert"]) and (not r["ml_cert"]))
    fn = sum(1 for r in rows if r["dft_cert"] and (not r["ml_cert"]))
    asym = [r for r in rows if (not r["dft_cert"]) and (r["dft_f_ok"] != r["dft_b_ok"])]
    hits = sum(
        1 for r in asym
        if ((not r["dft_f_ok"]) and r["ml_first_dir"] == "F")
        or ((not r["dft_b_ok"]) and r["ml_first_dir"] == "B")
    )
    return {
        "n": len(rows),
        "avg_s": round(float(np.mean([r["ml_walltime_s"] for r in rows])), 3),
        "sign_align_100pct": sum(1 for r in rows if r["sign_cos"] > 0.9),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "standalone_acc": round((tp + tn) / len(rows), 4),
        "true_ts_retention": round(tp / (tp + fn), 4) if (tp + fn) else None,
        "false_reject_rate": round(fn / (tp + fn), 4) if (tp + fn) else None,
        "false_cert_rate": round(fp / (fp + tn), 4) if (fp + tn) else None,
        "asym_wrong": len(asym),
        "fail_first_hits": hits,
        "fail_first_acc": round(hits / len(asym), 4) if asym else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["mace", "esen", "dpa4c", "dpa4", "orb_v3"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--native-root", required=True)
    ap.add_argument("--out-dir", required=True)
    try:
        import torch
        default_dev = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        torch = None
        default_dev = "cpu"
    ap.add_argument("--device", default=default_dev)
    ap.add_argument("--alignment-mode", choices=["sym_o3", "sym_so3", "fixed_so3"], default="sym_o3")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    native_root = Path(args.native_root)

    with Path(args.manifest).open("r", encoding="utf-8", newline="") as fh:
        manifest_rows = list(csv.DictReader(fh))

    t0 = time.time()
    dev_name = torch.cuda.get_device_name(0) if (torch is not None and args.device == "cuda") else "CPU"
    print(f"[{args.model}] Loading on {args.device} ({dev_name})...", flush=True)
    calc = load_calculator(args.model, args.device)
    print(f"[{args.model}] Loaded in {time.time()-t0:.2f}s", flush=True)

    ready = []
    for row in manifest_rows:
        rid = str(row["rxn_id"])
        p = native_root / rid
        st_p = p / "status.json"
        if not st_p.exists():
            continue
        st = json.loads(st_p.read_text())
        if st.get("status") != "complete":
            continue
        req = [p / f for f in ("reactant.xyz", "product.xyz", "ts.xyz", "ts.hess", "irc_f_opt.xyz", "irc_b_opt.xyz", "irc_IRC_F_trj.xyz", "irc_IRC_B_trj.xyz")]
        if all(x.exists() for x in req):
            ready.append((row, p, st))
    print(f"[{args.model}] Found {len(ready)}/{len(manifest_rows)} complete DFT-IRC reactions.", flush=True)

    rows = []
    schedule = {}
    for idx, (mrow, p, st) in enumerate(ready, 1):
        rid = str(mrow["rxn_id"])
        ds = str(mrow["dataset"])
        charge = int(mrow["charge"])
        mult = int(mrow["mult"])

        r_atoms = read(p / "reactant.xyz")
        p_atoms = read(p / "product.xyz")
        ts_atoms = read(p / "ts.xyz")
        f_opt = read(p / "irc_f_opt.xyz")
        b_opt = read(p / "irc_b_opt.xyz")
        f_trj = read(p / "irc_IRC_F_trj.xyz", index=":")
        b_trj = read(p / "irc_IRC_B_trj.xyz", index=":")

        numbers = r_atoms.get_atomic_numbers()
        g_r = bond_pairs_scale(numbers, r_atoms.positions, 1.25)
        g_p = bond_pairs_scale(numbers, p_atoms.positions, 1.25)
        comps_r = connected_components(len(numbers), g_r)
        comps_p = connected_components(len(numbers), g_p)
        allowed = g_r | g_p

        im_freq, mode_f = parse_orca_imag_mode_causal(p / "ts.hess")
        df0 = f_trj[0].positions - ts_atoms.positions
        sign_cos = float(np.sum(df0 * mode_f) / (np.linalg.norm(df0) * np.linalg.norm(mode_f) + 1e-12))

        def side_ok(pos):
            g = bond_pairs_scale(numbers, pos, 1.25)
            dr, _ = compute_endpoint_rmsd(pos, r_atoms.positions, numbers, g_r, comps_r, alignment_mode=args.alignment_mode)
            dp, _ = compute_endpoint_rmsd(pos, p_atoms.positions, numbers, g_p, comps_p, alignment_mode=args.alignment_mode)
            return (g == g_r and dr < 0.25), (g == g_p and dp < 0.25), (g == g_r or g == g_p), float(dr), float(dp)

        f_ok_r, f_ok_p, _, _, _ = side_ok(f_opt.positions)
        b_ok_r, b_ok_p, _, _, _ = side_ok(b_opt.positions)
        dft_cert = bool((f_ok_r and b_ok_p) or (f_ok_p and b_ok_r))
        dft_f_ok = bool(f_ok_r or f_ok_p)
        dft_b_ok = bool(b_ok_r or b_ok_p)

        # Time strictly the prep-only ML scheduling phase (exclude Native trajectory I/O and DFT evaluation)
        ts_t0 = time.time()
        ml_side = {}
        for d, sign in (("F", +1.0), ("B", -1.0)):
            start_pos = ts_atoms.positions + sign * 0.15 * mode_f
            a = Atoms(numbers=numbers, positions=start_pos, pbc=False)
            attach_elec_state(a, args.model, charge, mult)
            end_pos, ml_trj, n_evals, opt_diag = steepest_descent_then_bfgs(a, calc)
            ok_r, ok_p, graph_ok, dr, dp = side_ok(end_pos)
            has_new_bond = any(bool(bond_pairs_scale(numbers, x, 1.20) - allowed) for x in ml_trj)
            risk_score = (
                (4.0 if not graph_ok else 0.0)
                + (2.0 if not (ok_r or ok_p) else 0.0)
                + (1.0 if has_new_bond else 0.0)
                + min(dr, dp)
            )
            ml_side[d] = {
                "ok_r": ok_r, "ok_p": ok_p, "ok_any": bool(ok_r or ok_p),
                "graph_ok": graph_ok, "min_rmsd": min(dr, dp), "dr": dr, "dp": dp,
                "has_new_bond": has_new_bond, "n_evals": n_evals, "risk_score": float(risk_score),
                "opt_diag": opt_diag,
                "failure_class": classify_ml_side_failure(ok_r, ok_p, graph_ok, opt_diag),
            }

        ml_cert = bool((ml_side["F"]["ok_r"] and ml_side["B"]["ok_p"]) or (ml_side["F"]["ok_p"] and ml_side["B"]["ok_r"]))
        same_basin_ml = bool(
            (ml_side["F"]["ok_r"] and ml_side["B"]["ok_r"] and not ml_side["F"]["ok_p"] and not ml_side["B"]["ok_p"])
            or (ml_side["F"]["ok_p"] and ml_side["B"]["ok_p"] and not ml_side["F"]["ok_r"] and not ml_side["B"]["ok_r"])
        )
        ml_first_dir = "B" if ml_side["B"]["risk_score"] > ml_side["F"]["risk_score"] else "F"
        wall_s = time.time() - ts_t0

        schedule[rid] = {
            "dataset": ds, "sid": rid, "model": args.model, "alignment_mode": args.alignment_mode,
            "first_dir": ml_first_dir, "ml_cert": ml_cert,
            "ml_f_risk": round(ml_side["F"]["risk_score"], 4),
            "ml_b_risk": round(ml_side["B"]["risk_score"], 4),
            "ml_f_risk_exact": ml_side["F"]["risk_score"],
            "ml_b_risk_exact": ml_side["B"]["risk_score"],
            "mace_walltime_s": round(wall_s, 3),
        }
        rows.append({
            "model": args.model, "dataset": ds, "rxn_id": rid,
            "alignment_mode": args.alignment_mode,
            "natoms": len(numbers), "charge": charge, "mult": mult,
            "im_freq": round(im_freq, 1), "sign_cos": round(sign_cos, 4),
            "dft_cert": dft_cert, "dft_f_ok": dft_f_ok, "dft_b_ok": dft_b_ok,
            "ml_cert": ml_cert, "ml_same_basin": same_basin_ml,
            "ml_f_ok": ml_side["F"]["ok_any"], "ml_b_ok": ml_side["B"]["ok_any"],
            "ml_f_graph_ok": ml_side["F"]["graph_ok"], "ml_b_graph_ok": ml_side["B"]["graph_ok"],
            "ml_f_fail_class": ml_side["F"]["failure_class"], "ml_b_fail_class": ml_side["B"]["failure_class"],
            "ml_f_bfgs_conv": ml_side["F"]["opt_diag"]["bfgs_converged"],
            "ml_b_bfgs_conv": ml_side["B"]["opt_diag"]["bfgs_converged"],
            "ml_f_fmax": ml_side["F"]["opt_diag"]["final_fmax"],
            "ml_b_fmax": ml_side["B"]["opt_diag"]["final_fmax"],
            "ml_f_rmsd": round(ml_side["F"]["min_rmsd"], 4), "ml_b_rmsd": round(ml_side["B"]["min_rmsd"], 4),
            "ml_f_rmsd_exact": ml_side["F"]["min_rmsd"], "ml_b_rmsd_exact": ml_side["B"]["min_rmsd"],
            "ml_f_risk": round(ml_side["F"]["risk_score"], 4), "ml_b_risk": round(ml_side["B"]["risk_score"], 4),
            "ml_f_risk_exact": ml_side["F"]["risk_score"], "ml_b_risk_exact": ml_side["B"]["risk_score"],
            "ml_first_dir": ml_first_dir,
            "nF_dft": len(f_trj), "nB_dft": len(b_trj),
            "ml_walltime_s": round(wall_s, 3),
        })
        print(
            f"  [{args.model:6s} {idx:3d}/{len(ready)}] {ds:10s} {rid:24s} nat={len(numbers):2d} q={charge:+d} m={mult} "
            f"cos={sign_cos:+.2f} dft=({dft_cert},F:{dft_f_ok},B:{dft_b_ok}) "
            f"ml=({ml_cert},F:{ml_side['F']['ok_any']},B:{ml_side['B']['ok_any']}) first={ml_first_dir} ({wall_s:.2f}s)",
            flush=True,
        )

    csv_path = out_dir / f"{args.model}_audit.csv"
    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    (out_dir / f"{args.model}_direction_schedule.json").write_text(json.dumps(schedule, indent=2) + "\n")

    summary = {"all": summarize_sub(rows)}
    for ds in ("T1x", "ReactionQM", "MOBH35", "RDB19-Rad"):
        summary[ds] = summarize_sub([r for r in rows if r["dataset"] == ds])
    (out_dir / f"{args.model}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== {args.model.upper()} SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
