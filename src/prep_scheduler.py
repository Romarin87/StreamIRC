#!/usr/bin/env python3
"""Strictly-causal pre-IRC Fail-First direction scheduler using an MLP on frozen ORCA prep outputs.

Reads ONLY prep-directory files (reactant.xyz, product.xyz, ts.xyz, ts.hess) — never reads
any Native IRC outputs or trajectories.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read

# Prioritize local repository source over any external path
_LOCAL_SRC = str(Path(__file__).resolve().parent)
if _LOCAL_SRC not in sys.path:
    sys.path.insert(0, _LOCAL_SRC)

from mlp_branch_ranker import (
    attach_elec_state,
    bond_pairs_scale,
    connected_components,
    fragment_sym_kabsch_rmsd,
    load_calculator,
    parse_orca_imag_mode_causal,
    steepest_descent_then_bfgs,
)


def rank_from_prep(
    prep_dir: Path,
    calc,
    model: str,
    charge: int,
    mult: int,
    rxn_id: str = "",
    dataset: str = "",
    step_A: float = 0.15,
    sd_steps: int = 45,
    bfgs_steps: int = 150,
    alignment_mode: str = "sym_o3",
):
    """Strictly prep-only Fail-First direction scheduler.

    Consumes ONLY reactant.xyz, product.xyz, ts.xyz, ts.hess inside `prep_dir`.
    Returns a dictionary ready for JSON serialization and direct StreamIRC consumption.
    """
    t0 = time.time()
    prep_dir = Path(prep_dir)
    for fn in ("reactant.xyz", "product.xyz", "ts.xyz", "ts.hess"):
        if not (prep_dir / fn).exists():
            raise FileNotFoundError(f"Missing required prep file: {prep_dir / fn}")

    r_at = read(prep_dir / "reactant.xyz")
    p_at = read(prep_dir / "product.xyz")
    ts_at = read(prep_dir / "ts.xyz")
    nums = ts_at.get_atomic_numbers()
    if not (np.array_equal(nums, r_at.get_atomic_numbers()) and np.array_equal(nums, p_at.get_atomic_numbers())):
        raise ValueError(f"Atomic number sequence mismatch among R/P/TS in {prep_dir}")

    g_r = bond_pairs_scale(nums, r_at.positions, 1.25)
    g_p = bond_pairs_scale(nums, p_at.positions, 1.25)
    comps_r = connected_components(len(nums), g_r)
    comps_p = connected_components(len(nums), g_p)
    allowed = g_r | g_p

    im_freq, mode_f = parse_orca_imag_mode_causal(prep_dir / "ts.hess")

    def side_ok(pos):
        if not np.all(np.isfinite(pos)):
            return False, False, False, float("inf"), float("inf")
        g = bond_pairs_scale(nums, pos, 1.25)
        allow_ref = (alignment_mode == "sym_o3")
        dr = float(fragment_sym_kabsch_rmsd(pos, r_at.positions, nums, g_r, comps_r, allow_reflection=allow_ref))
        dp = float(fragment_sym_kabsch_rmsd(pos, p_at.positions, nums, g_p, comps_p, allow_reflection=allow_ref))
        return (g == g_r and dr < 0.25), (g == g_p and dp < 0.25), (g == g_r or g == g_p), dr, dp

    ml_side = {}
    rollout_failed = False
    for side, sign in (("F", +1.0), ("B", -1.0)):
        start_pos = ts_at.positions + sign * step_A * mode_f
        a = Atoms(numbers=nums, positions=start_pos, pbc=False)
        if model in ("dpa4", "dpa4c") and hasattr(calc, "reset"):
            calc.reset()
        attach_elec_state(a, model, charge, mult)
        try:
            end_pos, ml_trj, n_evals, opt_diag = steepest_descent_then_bfgs(
                a, calc, sd_steps=sd_steps, bfgs_steps=bfgs_steps
            )
            if opt_diag.get("sd_nonfinite") or opt_diag.get("sd_exception") or opt_diag.get("bfgs_exception"):
                rollout_failed = True
            ok_r, ok_p, graph_ok, dr, dp = side_ok(end_pos)
            has_new_bond = any(
                bool(bond_pairs_scale(nums, x, 1.20) - allowed)
                for x in ml_trj
                if np.all(np.isfinite(x))
            )
            min_d = min(dr, dp)
            if not np.isfinite(min_d):
                min_d = 10.0
                rollout_failed = True
            risk = (
                (4.0 if not graph_ok else 0.0)
                + (2.0 if not (ok_r or ok_p) else 0.0)
                + (1.0 if has_new_bond else 0.0)
                + min_d
            )
            ml_side[side] = {
                "ok_r": bool(ok_r),
                "ok_p": bool(ok_p),
                "ok_any": bool(ok_r or ok_p),
                "graph_ok": bool(graph_ok),
                "has_new_bond": bool(has_new_bond),
                "risk": float(risk),
                "dr": float(dr) if np.isfinite(dr) else None,
                "dp": float(dp) if np.isfinite(dp) else None,
                "n_evals": int(n_evals),
                "opt_diag": opt_diag,
            }
        except Exception as exc:
            rollout_failed = True
            ml_side[side] = {
                "ok_r": False,
                "ok_p": False,
                "ok_any": False,
                "graph_ok": False,
                "has_new_bond": False,
                "risk": float("nan"),
                "dr": None,
                "dp": None,
                "n_evals": 0,
                "opt_diag": {"error": str(exc)[:300], "bfgs_converged": False},
            }

    rf = ml_side["F"]["risk"]
    rb = ml_side["B"]["risk"]
    if (not np.isfinite(rf)) or (not np.isfinite(rb)) or rollout_failed:
        first_dir = "F"
        tie_or_fallback = "fallback_default_F"
    elif rb > rf + 1e-12:
        first_dir = "B"
        tie_or_fallback = "B_higher_risk"
    elif rf > rb + 1e-12:
        first_dir = "F"
        tie_or_fallback = "F_higher_risk"
    else:
        first_dir = "F"
        tie_or_fallback = "tie_default_F"

    ml_cert = bool(
        (ml_side["F"]["ok_r"] and ml_side["B"]["ok_p"])
        or (ml_side["F"]["ok_p"] and ml_side["B"]["ok_r"])
    )
    wt = time.time() - t0
    return {
        "dataset": dataset,
        "sid": rxn_id or prep_dir.name,
        "model": model,
        "im_freq_cm1": round(float(im_freq), 2),
        "first_dir": first_dir,
        "decision_basis": tie_or_fallback,
        "ml_cert": ml_cert,
        "ml_f_risk": round(rf, 4) if np.isfinite(rf) else None,
        "ml_b_risk": round(rb, 4) if np.isfinite(rb) else None,
        "f_opt_diag": ml_side["F"]["opt_diag"],
        "b_opt_diag": ml_side["B"]["opt_diag"],
        "mace_walltime_s": round(wt, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--prep-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--model", default="esen")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    prep_root = Path(args.prep_root)
    with open(args.manifest) as fh:
        manifest = list(csv.DictReader(fh))

    ready = []
    for r in manifest:
        rid = r["rxn_id"]
        d = prep_root / rid
        sp = d / "status.json"
        if not sp.exists():
            continue
        if json.loads(sp.read_text()).get("status") != "prep_complete":
            continue
        if all((d / fn).exists() for fn in ("reactant.xyz", "product.xyz", "ts.xyz", "ts.hess")):
            ready.append(r)

    print(f"=== Strictly-Causal Pre-IRC Scheduling ({args.model}) on {len(ready)} converged TSs ===", flush=True)
    calc = load_calculator(args.model, args.device)
    schedule = {}

    for idx, r in enumerate(ready, 1):
        rid = r["rxn_id"]
        entry = rank_from_prep(
            prep_dir=prep_root / rid,
            calc=calc,
            model=args.model,
            charge=int(r["charge"]),
            mult=int(r["mult"]),
            rxn_id=rid,
            dataset=r.get("dataset", ""),
        )
        schedule[rid] = entry
        print(
            f"  [{idx:2d}/{len(ready)}] {rid:44s} im={entry['im_freq_cm1']:6.1f} ml_cert={str(entry['ml_cert']):5s} "
            f"risk(F/B)={entry['ml_f_risk']}/{entry['ml_b_risk']} first={entry['first_dir']} ({entry['mace_walltime_s']:.1f}s)",
            flush=True,
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(schedule, indent=2) + "\n")
    tmp_p.replace(out_p)
    print(f"Saved causal schedule ({len(schedule)} rxns) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
