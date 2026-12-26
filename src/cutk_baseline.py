#!/usr/bin/env python3
"""Fair Cut-k + ORCA Opt baseline evaluator under exact v4_per_atom protocol.

For each reaction in a chunk of v4_paired_fb_170_plan.json and each k in (10, 30):
- If Native IRC side has <= k frames, reuses Native Opt endpoint & walltime identically.
- If Native IRC side has > k frames, starts exact manifest ORCA Opt from frame k (trj[k-1])
  on the same hardware (HPC-可上网区资源-2, 16 cores) and evaluates endpoint_matches +
  endpoint_diagnostics with the exact v4_per_atom matcher.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from orca_online_irc import (
    bond_pairs,
    endpoint_diagnostics,
    endpoint_matches,
    parse_complete_xyz_frames,
    parse_orca_opt_out,
    run_orca_blocking,
    write_xyz,
)


def eval_cutk_reaction(row, k: int, native_root: Path, prep_root: Path, out_root: Path, nprocs: int, orca: str, maxcore: int = 4000, opt_maxiter: int = 150, timeout: int = 14400):
    rid = str(row["rxn_id"])
    nat_dir = native_root / rid
    prep_dir = prep_root / rid
    work_dir = out_root / f"cut{k}" / rid
    work_dir.mkdir(parents=True, exist_ok=True)
    status_path = work_dir / "status.json"
    nat_st = json.loads((nat_dir / "status.json").read_text())
    r_atoms = read(prep_dir / "reactant.xyz")
    p_atoms = read(prep_dir / "product.xyz")
    numbers = r_atoms.get_atomic_numbers()
    r_pos = r_atoms.positions
    p_pos = p_atoms.positions
    g_r = bond_pairs(numbers, r_pos)
    g_p = bond_pairs(numbers, p_pos)

    simple = str(nat_st.get("method") or row.get("orca_method") or row.get("method")).strip()
    opt_kw = str(nat_st.get("opt_keyword", "") or row.get("opt_keyword", "") or "").strip()
    if opt_kw.lower() in ("nan", "opt", "none"):
        opt_kw = ""
    if opt_kw:
        opt_kw = opt_kw + " "
    charge = int(nat_st.get("charge", row.get("charge", 0)))
    mult = int(nat_st.get("mult", row.get("multiplicity", 1)))
    maxcore_line = f"%maxcore {maxcore}\n"

    import hashlib
    _fp_h = hashlib.sha256()
    _fp_h.update(f"cutk_v6|{k}|{opt_maxiter}|{simple}|{opt_kw}|{charge}|{mult}".encode("utf-8"))
    _fp_h.update(np.asarray(numbers, dtype=np.int32).tobytes())
    _fp_h.update(np.round(r_pos, 6).tobytes())
    _fp_h.update(np.round(p_pos, 6).tobytes())
    cfg_fp = _fp_h.hexdigest()[:16]
    if status_path.exists():
        prev = json.loads(status_path.read_text())
        if (
            prev.get("rule_version") == "v4_per_atom"
            and prev.get("status") == "complete"
            and prev.get("config_fingerprint") == cfg_fp
            and all(req in prev for req in ("irc_channel_certified", "side_meta", "total_walltime_s"))
        ):
            return prev
    geom_opt_block = f"%geom MaxIter {opt_maxiter} end\n"

    trj_f, _ = parse_complete_xyz_frames(nat_dir / "irc_IRC_F_trj.xyz", len(numbers))
    trj_b, _ = parse_complete_xyz_frames(nat_dir / "irc_IRC_B_trj.xyz", len(numbers))
    n_tot_nat = max(len(trj_f) + len(trj_b), 1)
    nat_irc_s = float(nat_st["stages"].get("irc_walltime_s", 0.0))

    side_meta = {}
    side_valid = {}
    total_irc_est_s = 0.0
    total_opt_s = 0.0
    any_failed = False

    for d, trj in (("F", trj_f), ("B", trj_b)):
        n_side = len(trj)
        if n_side <= k:
            cut_frames = n_side
            irc_est_s = nat_irc_s * (n_side / n_tot_nat)
            opt_s = float(nat_st["stages"].get(f"irc_{d.lower()}_opt_walltime_s", 0.0))
            opt_xyz = nat_dir / f"irc_{d.lower()}_opt.xyz"
            opt_out = nat_dir / f"irc_{d.lower()}_opt.out"
            opt_info = parse_orca_opt_out(opt_out)
            min_pos = read(opt_xyz).positions
            dist, gmatch, valid = endpoint_matches(min_pos, numbers, r_pos, p_pos, g_r, g_p, alignment_mode="sym_so3")
            diag = endpoint_diagnostics(min_pos, numbers, r_pos, p_pos, g_r, g_p)
            side_meta[d] = {
                "truncated": False,
                "nat_frames": n_side,
                "cut_frames": cut_frames,
                "irc_est_walltime_s": round(irc_est_s, 3),
                "opt_walltime_s": round(opt_s, 3),
                "opt_converged": opt_info["opt_converged"],
                "opt_grad_calls": opt_info["opt_grad_calls"],
                "opt_dist": dist,
                "opt_diag": diag,
                "opt_valid_endpoints": sorted(valid),
            }
            side_valid[d] = valid
            total_irc_est_s += irc_est_s
            total_opt_s += opt_s
        else:
            cut_frames = k
            irc_est_s = nat_irc_s * (k / n_tot_nat)
            stage = f"cut{k}_{d.lower()}_opt"
            scratch = Path(f"/tmp/cutk_{os.getpid()}_{rid}_{stage}")
            if scratch.exists():
                shutil.rmtree(scratch, ignore_errors=True)
            scratch.mkdir(parents=True, exist_ok=True)
            try:
                write_xyz(scratch / f"{stage}_start.xyz", numbers, trj[k - 1])
                (scratch / f"{stage}.inp").write_text(
                    f"! {simple} {opt_kw}Opt\n%pal nprocs {nprocs} end\n{maxcore_line}{geom_opt_block}* xyzfile {charge} {mult} {stage}_start.xyz\n"
                )
                opt_s = run_orca_blocking(scratch, stage, nprocs, orca, timeout=timeout)
                opt_info = parse_orca_opt_out(scratch / f"{stage}.out")
                min_pos = read(scratch / f"{stage}.xyz").positions
                for fn in (f"{stage}.inp", f"{stage}.out", f"{stage}.xyz", f"{stage}_start.xyz"):
                    fp = scratch / fn
                    if fp.exists():
                        shutil.copy2(fp, work_dir / fn)
                dist, gmatch, valid = endpoint_matches(min_pos, numbers, r_pos, p_pos, g_r, g_p, alignment_mode="sym_so3")
                diag = endpoint_diagnostics(min_pos, numbers, r_pos, p_pos, g_r, g_p)
                side_meta[d] = {
                    "truncated": True,
                    "nat_frames": n_side,
                    "cut_frames": cut_frames,
                    "irc_est_walltime_s": round(irc_est_s, 3),
                    "opt_walltime_s": round(opt_s, 3),
                    "opt_converged": opt_info["opt_converged"],
                    "opt_grad_calls": opt_info["opt_grad_calls"],
                    "opt_dist": dist,
                    "opt_diag": diag,
                    "opt_valid_endpoints": sorted(valid),
                }
                side_valid[d] = valid
                total_irc_est_s += irc_est_s
                total_opt_s += opt_s
            except Exception as exc:
                any_failed = True
                side_meta[d] = {
                    "truncated": True,
                    "nat_frames": n_side,
                    "cut_frames": cut_frames,
                    "irc_est_walltime_s": round(irc_est_s, 3),
                    "error": str(exc),
                    "opt_valid_endpoints": [],
                }
                side_valid[d] = set()
                total_irc_est_s += irc_est_s
            finally:
                shutil.rmtree(scratch, ignore_errors=True)

    cert = (
        ("R" in side_valid["F"] and "P" in side_valid["B"])
        or ("P" in side_valid["F"] and "R" in side_valid["B"])
    )
    res = {
        "rule_version": "v4_per_atom",
        "config_fingerprint": cfg_fp,
        "rxn_id": rid,
        "dataset": str(row["dataset"]),
        "k": k,
        "status": "failed" if any_failed else "complete",
        "irc_channel_certified": cert,
        "irc_est_walltime_s": round(total_irc_est_s, 3),
        "opt_walltime_s": round(total_opt_s, 3),
        "total_walltime_s": round(total_irc_est_s + total_opt_s, 3),
        "side_meta": side_meta,
    }
    status_path.write_text(json.dumps(res, indent=2) + "\n")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--chunk-id", type=int, required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--native-root", required=True)
    ap.add_argument("--prep-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--ks", default="10,30")
    ap.add_argument("--nprocs", type=int, default=16)
    ap.add_argument("--orca", required=True)
    args = ap.parse_args()

    plan = json.loads(Path(args.plan).read_text())
    ch = [c for c in plan["chunks"] if c["chunk_id"] == args.chunk_id][0]
    manifest = pd.read_csv(args.manifest).set_index("rxn_id", drop=False)
    ks = [int(x) for x in args.ks.split(",")]
    out_root = Path(args.out_root)
    (out_root / "logs").mkdir(parents=True, exist_ok=True)

    for entry in ch["reactions"]:
        rid = entry["rxn_id"]
        row = manifest.loc[rid].to_dict()
        for k in ks:
            res = eval_cutk_reaction(
                row, k, Path(args.native_root), Path(args.prep_root), out_root, args.nprocs, args.orca
            )
            (out_root / "logs" / f"{rid}_cut{k}.json").write_text(json.dumps(res) + "\n")
            print(
                f"cut{k} {rid}: status={res['status']} cert={res['irc_channel_certified']} "
                f"irc_est={res['irc_est_walltime_s']:.1f}s opt={res['opt_walltime_s']:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
