#!/usr/bin/env python3
"""Paper 1 v2 — A5 Independent [3+2] Dipolar Cycloaddition External Benchmark Runner.

Level of theory: B3LYP D3BJ def2-SVP RIJCOSX def2/J TightSCF CPCM(water) + SMD(water)
Hardware parity: 16-core Intel Xeon Max 9462 (HPC-可上网区资源-2), 4000 MB/core, ORCA 6.1.1.
Controller: Exact frozen StreamIRC (l1_l2, sym_so3, neg_scale=1.20, neg_persist=3,
            neg_deep_scale=1.12, pos_rmsd=0.30, pos_core=0.22, pos_cap=0.80, MaxIter=100).

Supports:
  --cohort-mode A   (published TS -> OptTS/Freq -> Native + F_first + B_first)
  --cohort-mode B   (strictly blinded 4-pose approach + GFN2-xTB CI-NEB -> OptTS/Freq -> Native + F_first + B_first)
  --cohort-mode AB  (shared R0/R1/P0 SMD prep, then both A and B cleanly separated)
"""
import argparse
import csv
import itertools
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.io import read as ase_read, write as ase_write

BASE = Path(os.environ.get("STREAMIRC_WORK_DIR", Path(__file__).resolve().parent.parent))
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from orca_online_irc import (
    bond_pairs,
    clean_orca_env,
    compute_endpoint_rmsd,
    connected_components,
    endpoint_diagnostics,
    endpoint_matches,
    parse_complete_xyz_frames,
    parse_orca_irc_out,
    parse_orca_opt_out,
    parse_ts_imaginary_freqs,
    run_orca_blocking,
    run_orca_irc_monitored,
    terminate_process_group,
    write_xyz,
)

ORCA = os.environ.get("ORCA_BIN", shutil.which("orca") or "orca")
RAW_TAR = BASE / "results/paper1_v2/a5_raw/full_data_profiles.tar.gz"
SIMPLE = "B3LYP D3BJ def2-SVP RIJCOSX def2/J TightSCF CPCM(water)"
SMD_BLOCK = '%cpcm\n  smd true\n  SMDsolvent "water"\nend\n'


def _adj_map(n, edges):
    adj = [set() for _ in range(n)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    return adj


def _find_graph_iso(z_src, edges_src, z_dst, edges_dst, dst_nodes):
    """Exact labeled-graph isomorphism from src (0..k-1) to dst_nodes (len k)."""
    k = len(z_src)
    if len(dst_nodes) != k:
        return None
    if Counter(z_src) != Counter(z_dst[i] for i in dst_nodes):
        return None
    dst_idx = {node: idx for idx, node in enumerate(dst_nodes)}
    loc_dst_edges = set()
    for u, v in edges_dst:
        if u in dst_idx and v in dst_idx:
            a, b = dst_idx[u], dst_idx[v]
            loc_dst_edges.add((min(a, b), max(a, b)))
    if len(loc_dst_edges) != len(edges_src):
        return None

    adj_s = _adj_map(k, edges_src)
    adj_d = _adj_map(k, loc_dst_edges)
    z_d = [z_dst[node] for node in dst_nodes]

    # 2-hop signature pruning
    def sig(z, adj):
        s1 = [(z[i], len(adj[i]), tuple(sorted(z[j] for j in adj[i]))) for i in range(k)]
        s2 = [(s1[i], tuple(sorted(s1[j] for j in adj[i]))) for i in range(k)]
        return s2

    sig_s = sig(z_src, adj_s)
    sig_d = sig(z_d, adj_d)
    if Counter(sig_s) != Counter(sig_d):
        return None

    cands = defaultdict(list)
    for j in range(k):
        cands[sig_d[j]].append(j)
    # Order src vertices by fewest candidates then highest degree
    order = sorted(range(k), key=lambda i: (len(cands[sig_s[i]]), -len(adj_s[i])))
    mapping = [-1] * k
    used = [False] * k
    steps = [0]

    def bt(pos):
        steps[0] += 1
        if steps[0] > 200000:
            return False
        if pos == k:
            return True
        u = order[pos]
        for v in cands[sig_s[u]]:
            if used[v]:
                continue
            ok = True
            for nu in adj_s[u]:
                mv = mapping[nu]
                if mv != -1 and mv not in adj_d[v]:
                    ok = False
                    break
            if not ok:
                continue
            mapping[u] = v
            used[v] = True
            if bt(pos + 1):
                return True
            mapping[u] = -1
            used[v] = False
        return False

    if not bt(0):
        return None
    return [dst_nodes[mapping[i]] for i in range(k)]


def map_reactants_to_product(r0_at, r1_at, p0_at):
    """Strictly blinded exact atom mapping from separate (r0, r1) onto p0 by breaking the 2 cycloaddition bonds."""
    z0 = list(r0_at.get_atomic_numbers())
    z1 = list(r1_at.get_atomic_numbers())
    zp = list(p0_at.get_atomic_numbers())
    g0 = bond_pairs(z0, r0_at.positions)
    g1 = bond_pairs(z1, r1_at.positions)
    gp = bond_pairs(zp, p0_at.positions)
    n_p = len(zp)

    # Candidate heavy-atom edges in gp
    heavy_edges = [e for e in sorted(gp) if zp[e[0]] > 1 and zp[e[1]] > 1]
    c0, c1 = Counter(z0), Counter(z1)

    for e1, e2 in itertools.combinations(heavy_edges, 2):
        gp_cut = gp - {e1, e2}
        comps = connected_components(n_p, gp_cut)
        if len(comps) != 2:
            continue
        ca, cb = comps[0], comps[1]
        for comp_for_0, comp_for_1 in ((ca, cb), (cb, ca)):
            if len(comp_for_0) != len(z0) or len(comp_for_1) != len(z1):
                continue
            if Counter(zp[i] for i in comp_for_0) != c0 or Counter(zp[i] for i in comp_for_1) != c1:
                continue
            perm0 = _find_graph_iso(z0, g0, zp, gp_cut, comp_for_0)
            if perm0 is None:
                continue
            perm1 = _find_graph_iso(z1, g1, zp, gp_cut, comp_for_1)
            if perm1 is None:
                continue
            set0 = set(comp_for_0)
            # Orient forming pairs as (atom_in_r0_mapped, atom_in_r1_mapped)
            f_pairs = []
            for u, v in (e1, e2):
                if u in set0:
                    f_pairs.append((u, v))
                else:
                    f_pairs.append((v, u))
            return perm0, perm1, f_pairs
    raise RuntimeError("Failed to find exact 2-bond cycloaddition graph isomorphism between (r0, r1) and p0!")


def assemble_separated_reactant(r0_pos, r1_pos, perm0, perm1, zp, sep=10.0):
    """Assemble (r0, r1) into p0's exact atom ordering, separated by `sep` A so fragments are non-interacting."""
    n_p = len(zp)
    pos = np.zeros((n_p, 3), dtype=float)
    r0_c = r0_pos - r0_pos.mean(axis=0)
    r1_c = r1_pos - r1_pos.mean(axis=0)
    r0_span = float(np.max(r0_c[:, 0]) - np.min(r0_c[:, 0]))
    r1_span = float(np.max(r1_c[:, 0]) - np.min(r1_c[:, 0]))
    shift = 0.5 * (r0_span + r1_span) + sep
    r1_s = r1_c + np.array([shift, 0.0, 0.0])
    for i, dst in enumerate(perm0):
        pos[dst] = r0_c[i]
    for i, dst in enumerate(perm1):
        pos[dst] = r1_s[i]
    return pos


def _orthonormal_frame(a, b, ref_pts):
    """Construct right-handed frame with x along (b - a), y in best molecular plane, z normal."""
    x = b - a
    xn = np.linalg.norm(x)
    x = x / (xn if xn > 1e-8 else 1.0)
    # Find vector from midpoint to average of other heavy atoms to orient the molecular bulk
    mid = 0.5 * (a + b)
    vecs = ref_pts - mid
    # Project out x
    proj = vecs - np.outer(vecs @ x, x)
    norms = np.linalg.norm(proj, axis=1)
    if np.max(norms) > 1e-3:
        y = proj[int(np.argmax(norms))]
        y = y / np.linalg.norm(y)
    else:
        cand = np.array([0.0, 1.0, 0.0]) if abs(x[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
        y = cand - (cand @ x) * x
        y = y / np.linalg.norm(y)
    z = np.cross(x, y)
    z = z / np.linalg.norm(z)
    return x, y, z


def build_4_blinded_poses(r0_pos, r1_pos, perm0, perm1, zp, forming_pairs, approach_dist=2.20):
    """Generate 4 chemically distinct approach geometries (2 faces x 2 orientations) strictly from (r0, r1, forming_pairs)."""
    inv0 = {dst: i for i, dst in enumerate(perm0)}
    inv1 = {dst: i for i, dst in enumerate(perm1)}
    (u1, v1), (u2, v2) = forming_pairs[0], forming_pairs[1]
    i_u1, i_u2 = inv0[u1], inv0[u2]
    i_v1, i_v2 = inv1[v1], inv1[v2]

    x0, y0, z0 = _orthonormal_frame(r0_pos[i_u1], r0_pos[i_u2], r0_pos)
    x1, y1, z1 = _orthonormal_frame(r1_pos[i_v1], r1_pos[i_v2], r1_pos)
    m0 = 0.5 * (r0_pos[i_u1] + r0_pos[i_u2])
    m1 = 0.5 * (r1_pos[i_v1] + r1_pos[i_v2])

    # Place r1 in canonical frame: m1 at origin, (v2-v1) along +x, bulk along +y, face normal along +z
    R1_mat = np.vstack([x1, y1, z1])  # rows are basis vectors
    r1_canon = (r1_pos - m1) @ R1_mat.T

    # Place r0 in canonical frame: m0 at origin, (u2-u1) along +x, bulk along +y, normal along +z
    R0_mat = np.vstack([x0, y0, z0])
    r0_canon = (r0_pos - m0) @ R0_mat.T

    poses = []
    # 2 attack faces (z = +approach_dist vs -approach_dist) x 2 relative orientations (endo/exo flip around x axis + tilt)
    configs = [
        ("faceP_exo",  +1.0, -1.0, +25.0),
        ("faceP_endo", +1.0, +1.0, -25.0),
        ("faceM_exo",  -1.0, -1.0, -25.0),
        ("faceM_endo", -1.0, +1.0, +25.0),
    ]
    for label, face_sgn, orient_sgn, tilt_deg in configs:
        # Rotate r0_canon around x-axis: orient_sgn=-1 flips y->-y, z->-z (180 deg)
        ang = np.radians((0.0 if orient_sgn > 0 else 180.0) + tilt_deg)
        ca, sa = np.cos(ang), np.sin(ang)
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]])
        r0_rot = r0_canon @ Rx.T + np.array([0.0, 0.0, face_sgn * approach_dist])
        pos = np.zeros((len(zp), 3), dtype=float)
        for i, dst in enumerate(perm0):
            pos[dst] = r0_rot[i]
        for i, dst in enumerate(perm1):
            pos[dst] = r1_canon[i]
        # Also build a 4.5 A separated reactant complex along same face/orientation for NEB start
        r0_sep = r0_canon @ Rx.T + np.array([0.0, 0.0, face_sgn * 4.50])
        pos_sep = np.zeros((len(zp), 3), dtype=float)
        for i, dst in enumerate(perm0):
            pos_sep[dst] = r0_sep[i]
        for i, dst in enumerate(perm1):
            pos_sep[dst] = r1_canon[i]
        poses.append((label, pos, pos_sep))
    return poses


def run_smd_orca(directory: Path, stage: str, inp_text: str, nprocs: int, timeout: int = 10800):
    (directory / f"{stage}.inp").write_text(inp_text)
    return run_orca_blocking(directory, stage, nprocs, ORCA, timeout=timeout)


def evaluate_prefix_online_c2(
    frames, energies, numbers, g_r, g_p,
    neg_scale=1.20, neg_persist=3, neg_deep_scale=1.12,
    pos_persist=3, already_certified_endpoint=None,
):
    """Task C2 online controller for independent-conformer bimolecular cycloadditions:
      - L1a: Identical frozen forbidden-bond abort (1.20 / persist=3 / deep=1.12, dE < 0, contracting or deep).
      - L1b: Same-graph collision if already_certified_endpoint is matched 3 consecutive descending frames
             (with early/late-TS directional guard when g_ts == g_target: changing bonds must move toward target).
      - L2 (C2): Exact target covalent graph (g_r or g_p) held >= 3 consecutive descending frames (t >= 3)
             with the same early/late-TS directional guard -> handoff_pos.
    """
    numbers_arr = np.asarray(numbers, dtype=int)
    tri_i, tri_j = np.triu_indices(len(numbers_arr), 1)
    cov_sum = covalent_radii[numbers_arr[tri_i]] + covalent_radii[numbers_arr[tri_j]]
    allowed = g_r | g_p
    g_ts = bond_pairs(numbers_arr, frames[0]) if len(frames) > 0 else set()
    ts_pos = frames[0] if len(frames) > 0 else None

    only_p = sorted(g_p - g_r)
    only_r = sorted(g_r - g_p)

    def _pair_dist(pos, pair):
        return float(np.linalg.norm(pos[pair[0]] - pos[pair[1]]))

    def _moved_toward_ep(ep, pos_now, pos_prev):
        """When g_ts == g_target (early or late TS), verify changing bonds move monotonically toward ep."""
        g_t = g_r if ep == "R" else g_p
        if g_ts != g_t or ts_pos is None or pos_prev is None:
            return True
        absent_in_ep = only_p if ep == "R" else only_r
        present_in_ep = only_r if ep == "R" else only_p
        if not absent_in_ep and not present_in_ep:
            return False
        progress = []
        for b in absent_in_ep:
            d0, dp, dn = _pair_dist(ts_pos, b), _pair_dist(pos_prev, b), _pair_dist(pos_now, b)
            if dn < dp - 1e-4:
                return False
            progress.append(dn - d0)
        for b in present_in_ep:
            d0, dp, dn = _pair_dist(ts_pos, b), _pair_dist(pos_prev, b), _pair_dist(pos_now, b)
            if dn > dp + 1e-4:
                return False
            progress.append(d0 - dn)
        return (max(progress) >= 0.10) if progress else False

    bond_streak = {}
    prev_ratio = {}
    pos_streak = {"R": 0, "P": 0}
    coll_streak = 0
    prev_e = np.inf
    prev_pos = None

    for t, pos in enumerate(frames):
        e = energies[t] if t < len(energies) else np.nan
        e_drop = (t > 0 and np.isfinite(e) and np.isfinite(prev_e) and e < prev_e)

        # L1a forbidden bond
        dists = np.linalg.norm(pos[tri_i] - pos[tri_j], axis=1)
        ratios = dists / cov_sum
        curr_ratio, new_streak = {}, {}
        for idx in np.flatnonzero(ratios < neg_scale):
            b = (int(tri_i[idx]), int(tri_j[idx]))
            if b not in allowed:
                curr_ratio[b] = float(ratios[idx])
                new_streak[b] = bond_streak.get(b, 0) + 1
        if t >= 1 and new_streak and e_drop:
            for b, st in new_streak.items():
                if st >= neg_persist:
                    r_now = curr_ratio[b]
                    r_prev = prev_ratio.get(b, np.inf)
                    if (r_now <= r_prev + 1e-6) or (r_now < neg_deep_scale):
                        return {"decision": "abort_neg", "reason": f"forbidden_bond_{b[0]}_{b[1]}", "trigger_frame_idx": t, "pred_endpoint": None}
        bond_streak, prev_ratio = new_streak, curr_ratio

        # L1b collision & L2 C2 topology-lock handoff (with early/late-TS directional guard)
        g_now = bond_pairs(numbers_arr, pos)
        if already_certified_endpoint in ("R", "P") and g_r != g_p:
            g_al = g_r if already_certified_endpoint == "R" else g_p
            ok_dir = _moved_toward_ep(already_certified_endpoint, pos, prev_pos)
            coll_streak = (coll_streak + 1) if (g_now == g_al and e_drop and ok_dir) else 0
            if t >= 3 and coll_streak >= pos_persist:
                return {"decision": "abort_neg", "reason": f"same_basin_collision_{already_certified_endpoint}", "trigger_frame_idx": t, "pred_endpoint": already_certified_endpoint}

        for ep, g_t in (("R", g_r), ("P", g_p)):
            ok_dir = _moved_toward_ep(ep, pos, prev_pos)
            pos_streak[ep] = (pos_streak[ep] + 1) if (g_now == g_t and e_drop and ok_dir) else 0
            if t >= 3 and pos_streak[ep] >= pos_persist:
                return {"decision": "handoff_pos", "reason": f"c2_topology_lock_{ep}", "trigger_frame_idx": t, "pred_endpoint": ep, "handoff_pos": pos.copy()}
        prev_e = e
        prev_pos = pos
    return None


def run_orca_irc_monitored_c2(directory, stage, direction, nprocs, orca, numbers, g_r, g_p,
                              already_certified_endpoint=None, poll_interval=1.0, timeout=10800):
    output = directory / f"{stage}.out"
    trj_path = directory / f"{stage}_IRC_{direction}_trj.xyz"
    final_xyz = directory / f"{stage}_IRC_{direction}.xyz"
    for stale in (trj_path, final_xyz):
        if stale.exists():
            stale.unlink()
    env = clean_orca_env(nprocs)
    start = time.time()
    n_atoms = len(numbers)
    last_nframes = 0
    trigger = None
    terminated_by_monitor = False
    with output.open("w", encoding="utf-8") as handle:
        proc = subprocess.Popen([orca, f"{stage}.inp"], cwd=directory, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                if time.time() - start > timeout:
                    terminate_process_group(proc)
                    raise RuntimeError(f"{stage} timed out after {timeout}s")
                rc_now = proc.poll()
                frames, energies = parse_complete_xyz_frames(trj_path, n_atoms)
                if len(frames) > last_nframes:
                    last_nframes = len(frames)
                    trigger = evaluate_prefix_online_c2(frames, energies, numbers, g_r, g_p, already_certified_endpoint=already_certified_endpoint)
                    if trigger is not None:
                        if rc_now is None:
                            terminate_process_group(proc)
                            terminated_by_monitor = True
                        break
                if rc_now is not None:
                    break
                time.sleep(poll_interval)
        finally:
            if proc.poll() is None:
                terminate_process_group(proc)
    wall = time.time() - start
    if trigger is not None:
        return {
            "walltime_s": wall, "decision": trigger["decision"], "reason": trigger["reason"],
            "frames_executed": trigger["trigger_frame_idx"] + 1, "frames_written": last_nframes,
            "pred_endpoint": trigger["pred_endpoint"], "handoff_pos": trigger.get("handoff_pos"),
            "terminated_by_monitor": terminated_by_monitor,
        }
    out_txt = output.read_text(errors="replace") if output.exists() else ""
    if "ORCA TERMINATED NORMALLY" not in out_txt:
        raise RuntimeError(f"{stage} failed without normal termination")
    irc_info = parse_orca_irc_out(output)
    return {
        "walltime_s": wall, "decision": "completed", "reason": "irc_converged",
        "irc_converged": bool(irc_info["f_converged"] if direction == "F" else irc_info["b_converged"]),
        "hit_maxiter": bool(irc_info["f_hit_maxiter"] if direction == "F" else irc_info["b_hit_maxiter"]),
        "frames_executed": last_nframes, "frames_written": last_nframes, "pred_endpoint": None,
    }


def eval_endpoint_by_task(pos, numbers, r_pos, p_pos, g_r, g_p, task_mode):
    """Evaluate optimized endpoint under Task A (sym_so3 < 0.25 A) or Task C2 (exact graph match), always returning full diag."""
    d_so3, g_match, valid_a = endpoint_matches(pos, numbers, r_pos, p_pos, g_r, g_p, alignment_mode="sym_so3")
    diag = endpoint_diagnostics(pos, numbers, r_pos, p_pos, g_r, g_p)
    if task_mode == "C2":
        g_end = bond_pairs(numbers, pos)
        valid_c = set()
        if g_end == g_r: valid_c.add("R")
        if g_end == g_p: valid_c.add("P")
        return d_so3, valid_c, valid_a, diag
    return d_so3, valid_a, valid_a, diag


def run_smd_verify_triplet(cand_dir: Path, numbers, r_pos, p_pos, ts_xyz_path: Path, ts_hess_path: Path,
                           charge: int, mult: int, nprocs: int, irc_maxiter: int = 100, opt_maxiter: int = 150,
                           task_mode: str = "C2"):
    """Run exact Native bidirectional IRC+Opt, StreamIRC F-first, and StreamIRC B-first under SMD(water)."""
    g_r = bond_pairs(numbers, r_pos)
    g_p = bond_pairs(numbers, p_pos)
    maxcore_smd = f"%maxcore 4000\n{SMD_BLOCK}"
    geom_opt = f"%geom MaxIter {opt_maxiter} end\n"
    out_summary = {}

    for run_tag, mode, first_dir in [("native", "native", "F"), ("F_first", "l1_l2", "F"), ("B_first", "l1_l2", "B")]:
        rdir = cand_dir / run_tag
        st_p = rdir / "status.json"
        if st_p.exists():
            prev = json.loads(st_p.read_text())
            if prev.get("status") in ("complete", "early_aborted"):
                out_summary[run_tag] = prev
                continue
        rdir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ts_xyz_path, rdir / "irc_start.xyz")
        shutil.copyfile(ts_hess_path, rdir / "ts.hess")
        write_xyz(rdir / "reactant.xyz", numbers, r_pos)
        write_xyz(rdir / "product.xyz", numbers, p_pos)

        stages = {}
        side_meta = {}
        try:
            if mode == "native":
                inp = (
                    f"! {SIMPLE} IRC\n%pal nprocs {nprocs} end\n{maxcore_smd}"
                    f"%irc Direction both MaxIter {irc_maxiter} InitHess read Hess_Filename \"ts.hess\" end\n"
                    f"* xyzfile {charge} {mult} irc_start.xyz\n"
                )
                stages["irc_walltime_s"] = run_smd_orca(rdir, "irc", inp, nprocs)
                irc_info = parse_orca_irc_out(rdir / "irc.out")
                for d in ("F", "B"):
                    trj_f, _ = parse_complete_xyz_frames(rdir / f"irc_IRC_{d}_trj.xyz", len(numbers))
                    fin_xyz = rdir / f"irc_IRC_{d}.xyz"
                    opt_st = f"irc_{d.lower()}_opt"
                    shutil.copyfile(fin_xyz, rdir / f"{opt_st}_start.xyz")
                    opt_inp = f"! {SIMPLE} Opt\n%pal nprocs {nprocs} end\n{maxcore_smd}{geom_opt}* xyzfile {charge} {mult} {opt_st}_start.xyz\n"
                    stages[f"{opt_st}_walltime_s"] = run_smd_orca(rdir, opt_st, opt_inp, nprocs)
                    oi = parse_orca_opt_out(rdir / f"{opt_st}.out")
                    side_meta[d] = {
                        "decision": "completed", "frames_executed": len(trj_f),
                        "irc_converged": bool(irc_info["f_converged"] if d == "F" else irc_info["b_converged"]),
                        "hit_maxiter": bool(irc_info["f_hit_maxiter"] if d == "F" else irc_info["b_hit_maxiter"]),
                        "opt_converged": oi["opt_converged"], "opt_grad_calls": oi["opt_grad_calls"],
                    }
                f_pos = ase_read(rdir / "irc_f_opt.xyz").positions
                b_pos = ase_read(rdir / "irc_b_opt.xyz").positions
                f_d, f_v, f_va, f_dg = eval_endpoint_by_task(f_pos, numbers, r_pos, p_pos, g_r, g_p, task_mode)
                b_d, b_v, b_va, b_dg = eval_endpoint_by_task(b_pos, numbers, r_pos, p_pos, g_r, g_p, task_mode)
                side_meta["F"].update({"opt_dist": f_d, "opt_valid_endpoints": sorted(f_v), "opt_valid_taskA": sorted(f_va), "opt_diag": f_dg})
                side_meta["B"].update({"opt_dist": b_d, "opt_valid_endpoints": sorted(b_v), "opt_valid_taskA": sorted(b_va), "opt_diag": b_dg})
                cert = bool(("R" in f_v and "P" in b_v) or ("P" in f_v and "R" in b_v))
                cert_a = bool(("R" in f_va and "P" in b_va) or ("P" in f_va and "R" in b_va))
                res = {"status": "complete", "mode": "native", "task_mode": task_mode,
                       "irc_channel_certified": cert, "irc_channel_certified_taskA": cert_a,
                       "stages": stages, "total_walltime_s": sum(stages.values()), "side_meta": side_meta}
            else:
                second_dir = "B" if first_dir == "F" else "F"
                dir_kw = {"F": "forward", "B": "backward"}
                already_ep = None
                early_abort = False
                abort_side = None
                abort_reason = None
                side_valid = {}
                for order_idx, d in enumerate((first_dir, second_dir)):
                    st_irc = f"irc_{d.lower()}"
                    st_opt = f"irc_{d.lower()}_opt"
                    (rdir / f"{st_irc}.inp").write_text(
                        f"! {SIMPLE} IRC\n%pal nprocs {nprocs} end\n{maxcore_smd}"
                        f"%irc Direction {dir_kw[d]} MaxIter {irc_maxiter} InitHess read Hess_Filename \"ts.hess\" end\n"
                        f"* xyzfile {charge} {mult} irc_start.xyz\n"
                    )
                    if task_mode == "C2":
                        s_res = run_orca_irc_monitored_c2(
                            directory=rdir, stage=st_irc, direction=d, nprocs=nprocs, orca=ORCA,
                            numbers=numbers, g_r=g_r, g_p=g_p,
                            already_certified_endpoint=already_ep, poll_interval=1.0, timeout=10800,
                        )
                    else:
                        s_res = run_orca_irc_monitored(
                            directory=rdir, stage=st_irc, direction=d, nprocs=nprocs, orca=ORCA,
                            numbers=numbers, r_pos=r_pos, p_pos=p_pos, g_r=g_r, g_p=g_p,
                            mode="l1_l2", alignment_mode="sym_so3",
                            neg_scale=1.20, neg_persist=3, neg_require_contracting=True, neg_deep_scale=1.12,
                            pos_rmsd_thresh=0.30, pos_persist=3, pos_use_core=True, pos_core_rmsd=0.22, pos_full_cap=0.80,
                            already_certified_endpoint=already_ep, poll_interval=1.0, timeout=10800,
                        )
                    stages[f"{st_irc}_walltime_s"] = s_res["walltime_s"]
                    side_meta[d] = {k: v for k, v in s_res.items() if k != "handoff_pos"}
                    if s_res["decision"] == "abort_neg":
                        early_abort = True
                        abort_side = d
                        abort_reason = s_res["reason"]
                        break
                    if s_res["decision"] == "handoff_pos":
                        write_xyz(rdir / f"{st_opt}_start.xyz", numbers, s_res["handoff_pos"])
                    else:
                        shutil.copyfile(rdir / f"{st_irc}_IRC_{d}.xyz", rdir / f"{st_opt}_start.xyz")
                    opt_inp = f"! {SIMPLE} Opt\n%pal nprocs {nprocs} end\n{maxcore_smd}{geom_opt}* xyzfile {charge} {mult} {st_opt}_start.xyz\n"
                    opt_ok = False
                    t0_o = time.time()
                    try:
                        stages[f"{st_opt}_walltime_s"] = run_smd_orca(rdir, st_opt, opt_inp, nprocs)
                        opt_ok = True
                    except Exception:
                        stages[f"{st_opt}_walltime_s"] = time.time() - t0_o
                    oi = parse_orca_opt_out(rdir / f"{st_opt}.out")
                    side_meta[d]["opt_grad_calls"] = oi["opt_grad_calls"]
                    side_meta[d]["opt_converged"] = oi["opt_converged"]
                    min_xyz = rdir / f"{st_opt}.xyz"
                    if opt_ok and min_xyz.exists():
                        mpos = ase_read(min_xyz).positions
                        md, mv, mva, mdg = eval_endpoint_by_task(mpos, numbers, r_pos, p_pos, g_r, g_p, task_mode)
                    else:
                        md, mv, mva, mdg = {}, set(), set(), {}
                    # Transparent full-IRC fallback if handoff failed or missed predicted basin
                    if s_res["decision"] == "handoff_pos" and ((not opt_ok) or (s_res["pred_endpoint"] not in mv)):
                        side_meta[d]["handoff_fallback_triggered"] = True
                        fb_irc = f"{st_irc}_fallback"
                        fb_opt = f"{st_opt}_fallback"
                        fb_inp = (
                            f"! {SIMPLE} IRC\n%pal nprocs {nprocs} end\n{maxcore_smd}"
                            f"%irc Direction {dir_kw[d]} MaxIter {irc_maxiter} InitHess read Hess_Filename \"ts.hess\" end\n"
                            f"* xyzfile {charge} {mult} irc_start.xyz\n"
                        )
                        stages[f"{fb_irc}_walltime_s"] = run_smd_orca(rdir, fb_irc, fb_inp, nprocs)
                        shutil.copyfile(rdir / f"{fb_irc}_IRC_{d}.xyz", rdir / f"{fb_opt}_start.xyz")
                        fb_opt_inp = f"! {SIMPLE} Opt\n%pal nprocs {nprocs} end\n{maxcore_smd}{geom_opt}* xyzfile {charge} {mult} {fb_opt}_start.xyz\n"
                        stages[f"{fb_opt}_walltime_s"] = run_smd_orca(rdir, fb_opt, fb_opt_inp, nprocs)
                        mpos = ase_read(rdir / f"{fb_opt}.xyz").positions
                        md, mv, mva, mdg = eval_endpoint_by_task(mpos, numbers, r_pos, p_pos, g_r, g_p, task_mode)
                    side_meta[d]["opt_dist"] = md
                    side_meta[d]["opt_valid_endpoints"] = sorted(mv)
                    side_meta[d]["opt_valid_taskA"] = sorted(mva)
                    side_meta[d]["opt_diag"] = mdg
                    side_valid[d] = mv
                    if order_idx == 0 and not mv:
                        early_abort = True
                        abort_side = d
                        abort_reason = "first_side_opt_failed_target"
                        break
                    if order_idx == 0 and len(mv) == 1:
                        already_ep = next(iter(mv))
                if early_abort:
                    res = {"status": "early_aborted", "mode": "l1_l2", "task_mode": task_mode, "first_direction": first_dir,
                           "early_abort": True, "abort_side": abort_side, "abort_reason": abort_reason,
                           "irc_channel_certified": False, "stages": stages, "total_walltime_s": sum(stages.values()), "side_meta": side_meta}
                else:
                    fv, bv = side_valid.get("F", set()), side_valid.get("B", set())
                    cert = bool(("R" in fv and "P" in bv) or ("P" in fv and "R" in bv))
                    res = {"status": "complete", "mode": "l1_l2", "task_mode": task_mode, "first_direction": first_dir,
                           "early_abort": False, "irc_channel_certified": cert,
                           "stages": stages, "total_walltime_s": sum(stages.values()), "side_meta": side_meta}
        except Exception as exc:
            res = {"status": "failed", "mode": mode, "task_mode": task_mode, "error": str(exc)[:500], "stages": stages, "total_walltime_s": sum(stages.values())}
        st_p.write_text(json.dumps(res, indent=2))
        out_summary[run_tag] = res
        print(f"    [{cand_dir.name}/{run_tag}] ({task_mode}) status={res['status']} cert={res.get('irc_channel_certified')} t={res.get('total_walltime_s',0):.1f}s", flush=True)
    return out_summary


def run_optts_freq_smd(work_dir: Path, guess_xyz: Path, charge: int, mult: int, nprocs: int,
                       maxiter: int = 150, recalc_hess: int = 0):
    """Run B3LYP-D3BJ/def2-SVP SMD(water) OptTS AnalyticFreq (ORCA 6.1.1 verified native analytic SMD Hessian)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(guess_xyz, work_dir / "ts_guess.xyz")
    maxcore_smd = f"%maxcore 4000\n{SMD_BLOCK}"
    rh = f" Recalc_Hess {recalc_hess}" if recalc_hess > 0 else ""
    inp = (
        f"! {SIMPLE} OptTS Freq\n%pal nprocs {nprocs} end\n{maxcore_smd}"
        f"%geom Calc_Hess true{rh} MaxIter {maxiter} end\n"
        f"* xyzfile {charge} {mult} ts_guess.xyz\n"
    )
    t0 = time.time()
    try:
        dt = run_smd_orca(work_dir, "ts", inp, nprocs, timeout=5400)
    except Exception as exc:
        return {"ok": False, "wall_s": round(time.time() - t0, 1), "error": str(exc)[:300], "freq_mode": "AnalyticFreq"}
    conv, imag, sig_imag = parse_ts_imaginary_freqs(work_dir / "ts.out", imag_cutoff=-50.0)
    ok = bool(conv and len(sig_imag) == 1 and (work_dir / "ts.xyz").exists() and (work_dir / "ts.hess").exists())
    return {
        "ok": ok, "wall_s": round(dt, 1), "freq_mode": "AnalyticFreq",
        "converged": conv, "imaginary": imag, "sig_imaginary": sig_imag,
    }


def process_reaction(row, out_root: Path, cohort_mode: str, nprocs: int, task_mode: str = "C2"):
    ext_id = row["ext_id"]
    rid = int(row["rxn_id"])
    charge, mult = int(row["charge"]), int(row["multiplicity"])
    rxn_dir = out_root / ext_id
    raw_dir = rxn_dir / "raw_profile"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Extract only this reaction's files from full_data_profiles.tar.gz
    pref = f"full_dataset_profiles/{rid}/"
    if not list(raw_dir.glob("p0_*.xyz")):
        with tarfile.open(RAW_TAR, "r:gz") as tf:
            for m in tf.getmembers():
                if m.name.startswith(pref) and m.isfile() and not m.name.endswith(".DS_Store"):
                    fn = Path(m.name).name
                    (raw_dir / fn).write_bytes(tf.extractfile(m).read())

    r0_src = sorted([p for p in raw_dir.glob("r0_*.xyz") if "_alt" not in p.name])[0]
    r1_src = sorted([p for p in raw_dir.glob("r1_*.xyz") if "_alt" not in p.name])[0]
    p0_src = sorted([p for p in raw_dir.glob("p0_*.xyz") if "_alt" not in p.name])[0]
    ts_src = sorted([p for p in raw_dir.glob("TS_*.xyz") if "imag_mode" not in p.name and "_alt" not in p.name])[0]

    # Step 1: Shared SMD(water) optimization of separate r0, r1, p0 + blinded exact atom mapping
    prep_dir = rxn_dir / "shared_prep"
    prep_st_p = prep_dir / "prep_status.json"
    if prep_st_p.exists():
        prep_st = json.loads(prep_st_p.read_text())
    else:
        prep_dir.mkdir(parents=True, exist_ok=True)
        maxcore_smd = f"%maxcore 4000\n{SMD_BLOCK}%geom MaxIter 150 end\n"
        prep_times = {}
        for tag, src in (("r0", r0_src), ("r1", r1_src), ("p0", p0_src)):
            shutil.copyfile(src, prep_dir / f"{tag}_start.xyz")
            inp = f"! {SIMPLE} Opt\n%pal nprocs {nprocs} end\n{maxcore_smd}* xyzfile {charge} {mult} {tag}_start.xyz\n"
            prep_times[f"{tag}_opt_s"] = round(run_smd_orca(prep_dir, tag, inp, nprocs), 1)
        r0_opt = ase_read(prep_dir / "r0.xyz")
        r1_opt = ase_read(prep_dir / "r1.xyz")
        p0_opt = ase_read(prep_dir / "p0.xyz")
        perm0, perm1, forming_pairs = map_reactants_to_product(r0_opt, r1_opt, p0_opt)
        zp = p0_opt.get_atomic_numbers()
        r_sep_pos = assemble_separated_reactant(r0_opt.positions, r1_opt.positions, perm0, perm1, zp, sep=10.0)
        write_xyz(prep_dir / "reactant.xyz", zp, r_sep_pos)
        write_xyz(prep_dir / "product.xyz", zp, p0_opt.positions)
        # Assert exact graph invariant
        g_r = bond_pairs(zp, r_sep_pos)
        g_p = bond_pairs(zp, p0_opt.positions)
        f_set = {(min(u, v), max(u, v)) for u, v in forming_pairs}
        assert g_r | f_set == g_p, f"Bond graph invariant failed for {ext_id}: diff={(g_r | f_set) ^ g_p}"
        prep_st = {
            "ext_id": ext_id, "rxn_id": rid, "status": "prep_complete",
            "n_atoms": len(zp), "perm0": perm0, "perm1": perm1, "forming_pairs": forming_pairs,
            "prep_times": prep_times,
        }
        prep_st_p.write_text(json.dumps(prep_st, indent=2))
        print(f"  [{ext_id}] Shared prep DONE: forming={forming_pairs} times={prep_times}", flush=True)

    r_at = ase_read(prep_dir / "reactant.xyz")
    p_at = ase_read(prep_dir / "product.xyz")
    numbers = p_at.get_atomic_numbers()
    r_pos, p_pos = r_at.positions, p_at.positions
    r0_opt = ase_read(prep_dir / "r0.xyz")
    r1_opt = ase_read(prep_dir / "r1.xyz")

    rec = {"ext_id": ext_id, "rxn_id": rid, "stratum": row["stratum"], "prep": prep_st}

    # Step 2: Cohort A (published TS verification)
    if "A" in cohort_mode:
        ca_dir = rxn_dir / "cohort_A"
        ts_a_dir = ca_dir / "ts_prep"
        ts_a_st_p = ts_a_dir / "ts_status.json"
        if ts_a_st_p.exists():
            ts_a = json.loads(ts_a_st_p.read_text())
        else:
            ts_a = run_optts_freq_smd(ts_a_dir, ts_src, charge, mult, nprocs)
            ts_a_st_p.write_text(json.dumps(ts_a, indent=2))
            print(f"  [{ext_id} Cohort A OptTS] ok={ts_a['ok']} imag={ts_a.get('sig_imaginary')} dt={ts_a['wall_s']}s ({ts_a['freq_mode']})", flush=True)
        rec["cohort_A_ts"] = ts_a
        if ts_a["ok"]:
            rec["cohort_A_verify"] = run_smd_verify_triplet(
                ca_dir, numbers, r_pos, p_pos, ts_a_dir / "ts.xyz", ts_a_dir / "ts.hess", charge, mult, nprocs, task_mode=task_mode
            )

    # Step 3: Cohort B (strictly blinded 4-pose approach + GFN2-xTB CI-NEB -> DFT OptTS/Freq)
    if "B" in cohort_mode:
        cb_dir = rxn_dir / "cohort_B"
        cb_dir.mkdir(parents=True, exist_ok=True)
        poses = build_4_blinded_poses(
            r0_opt.positions, r1_opt.positions, prep_st["perm0"], prep_st["perm1"], numbers, prep_st["forming_pairs"]
        )
        (u1, v1), (u2, v2) = prep_st["forming_pairs"][0], prep_st["forming_pairs"][1]
        g_p = bond_pairs(numbers, p_pos)
        comps_p = connected_components(len(numbers), g_p)

        pose_records = []
        distinct_ts = []  # list of (pose_label, ts_dir, ts_pos)
        for p_idx, (plabel, pose_pos, sep_pos) in enumerate(poses):
            pdir = cb_dir / f"pose_{p_idx}_{plabel}"
            p_st_p = pdir / "pose_status.json"
            if p_st_p.exists():
                pst = json.loads(p_st_p.read_text())
            else:
                pdir.mkdir(parents=True, exist_ok=True)
                write_xyz(pdir / "pose_init.xyz", numbers, pose_pos)
                write_xyz(pdir / "r_neb.xyz", numbers, sep_pos)
                write_xyz(pdir / "p_neb.xyz", numbers, p_pos)
                # 3a: Constrained GFN2-xTB pre-relaxation of approach geometry
                pre_inp = (
                    f"! XTB2 Opt\n%pal nprocs {min(nprocs, 8)} end\n"
                    f"%geom MaxIter 80 Constraints {{ B {u1} {v1} 2.15 C }} {{ B {u2} {v2} 2.15 C }} end end\n"
                    f"* xyzfile {charge} {mult} pose_init.xyz\n"
                )
                t0_pre = time.time()
                try:
                    pre_dt = run_smd_orca(pdir, "xtb_pre", pre_inp, min(nprocs, 8), timeout=600)
                    pre_ok = (pdir / "xtb_pre.xyz").exists()
                except Exception:
                    pre_dt = time.time() - t0_pre
                    pre_ok = (pdir / "xtb_pre.xyz").exists()
                ts_guess_for_neb = "xtb_pre.xyz" if pre_ok else "pose_init.xyz"

                # 3b: GFN2-xTB CI-NEB (9 images incl. endpoints = NImages 7)
                neb_inp = (
                    f"! XTB2 NEB-CI\n%pal nprocs {min(nprocs, 8)} end\n"
                    f"%neb\n"
                    f"  NEB_End_XYZFile \"p_neb.xyz\"\n"
                    f"  NEB_TS_XYZFile \"{ts_guess_for_neb}\"\n"
                    f"  NImages 7\n"
                    f"  MaxIter 120\n"
                    f"end\n"
                    f"* xyzfile {charge} {mult} r_neb.xyz\n"
                )
                t0_neb = time.time()
                neb_ok = False
                try:
                    neb_dt = run_smd_orca(pdir, "xtb_neb", neb_inp, min(nprocs, 8), timeout=900)
                    neb_ok = True
                except Exception:
                    neb_dt = time.time() - t0_neb

                # Pick climbing image if present, else highest-energy interior image from MEP, else constrained pre-opt
                guess_for_dft = None
                neb_source = "xtb_pre_fallback"
                ci_xyz = pdir / "xtb_neb_NEB-CI_converged.xyz"
                trj_xyz = pdir / "xtb_neb_MEP_trj.xyz"
                if ci_xyz.exists():
                    guess_for_dft = ci_xyz
                    neb_source = "xtb_neb_ci_converged"
                elif trj_xyz.exists():
                    frs, ens = parse_complete_xyz_frames(trj_xyz, len(numbers))
                    if len(frs) >= 3:
                        # Highest-energy interior image
                        best_i = 1 + int(np.argmax(ens[1:-1]))
                        write_xyz(pdir / "neb_hei.xyz", numbers, frs[best_i])
                        guess_for_dft = pdir / "neb_hei.xyz"
                        neb_source = "xtb_neb_hei"
                if guess_for_dft is None:
                    guess_for_dft = pdir / ts_guess_for_neb

                # 3c: Unconstrained DFT OptTS Freq at B3LYP-D3BJ/def2-SVP SMD(water)
                ts_b = run_optts_freq_smd(pdir / "ts_prep", guess_for_dft, charge, mult, nprocs, maxiter=80, recalc_hess=20)
                pst = {
                    "pose": plabel, "pre_s": round(pre_dt, 1), "neb_s": round(neb_dt, 1),
                    "neb_ok": neb_ok, "neb_source": neb_source, "ts_prep": ts_b,
                }
                p_st_p.write_text(json.dumps(pst, indent=2))
                print(f"  [{ext_id} Cohort B {plabel}] neb={neb_source}({neb_dt:.1f}s) dft_ts_ok={ts_b['ok']} imag={ts_b.get('sig_imaginary')} dt={ts_b['wall_s']}s", flush=True)

            pose_records.append(pst)
            if pst["ts_prep"]["ok"]:
                ts_pos = ase_read(pdir / "ts_prep/ts.xyz").positions
                # Deduplicate against already accepted Cohort B TSs for this reactant pair (sym_so3 RMSD < 0.15 A)
                is_dup = False
                dup_of = None
                for prev_lbl, _, prev_pos in distinct_ts:
                    # Simple heavy-atom / all-atom SO(3) Kabsch RMSD check
                    d_dup, _ = compute_endpoint_rmsd(ts_pos, prev_pos, numbers, bond_pairs(numbers, prev_pos), [list(range(len(numbers)))], alignment_mode="sym_so3")
                    if d_dup < 0.15:
                        is_dup = True
                        dup_of = prev_lbl
                        break
                pst["is_duplicate"] = is_dup
                pst["duplicate_of"] = dup_of
                if not is_dup:
                    distinct_ts.append((plabel, pdir, ts_pos))

        cb_verifies = []
        for plabel, pdir, _ in distinct_ts:
            v = run_smd_verify_triplet(
                pdir / "verify", numbers, r_pos, p_pos, pdir / "ts_prep/ts.xyz", pdir / "ts_prep/ts.hess", charge, mult, nprocs, task_mode=task_mode
            )
            cb_verifies.append({"pose": plabel, "verify": v})
        rec["cohort_B_poses"] = pose_records
        rec["cohort_B_n_distinct_ts"] = len(distinct_ts)
        rec["cohort_B_verify"] = cb_verifies

    (rxn_dir / "reaction_summary.json").write_text(json.dumps(rec, indent=2))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection-csv", required=True)
    ap.add_argument("--cohort-filter", required=True, help="pilot | formal_batch1 | formal_batch2")
    ap.add_argument("--cohort-mode", default="AB", help="A | B | AB")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunks", type=int, default=1)
    ap.add_argument("--nprocs", type=int, default=16)
    ap.add_argument("--task-mode", default="C2", choices=["A", "C2"])
    ap.add_argument("--out-subdir", default="a5_formal_b1")
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(Path(args.selection_csv).open()) if r["selection_cohort"] == args.cohort_filter]
    my_rows = [r for i, r in enumerate(rows) if i % args.nchunks == args.chunk]
    out_root = BASE / "results/paper1_v2" / args.out_subdir
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[A5-RUNNER] filter={args.cohort_filter} mode={args.cohort_mode} task={args.task_mode} chunk={args.chunk}/{args.nchunks} ({len(my_rows)}/{len(rows)} pairs)", flush=True)

    all_recs = []
    for row in my_rows:
        print(f"\n=== Processing {row['ext_id']} (rxn_id={row['rxn_id']}, {row['stratum']}, {row['n_atoms']} atoms) ===", flush=True)
        try:
            rec = process_reaction(row, out_root, args.cohort_mode, args.nprocs, task_mode=args.task_mode)
            all_recs.append(rec)
        except Exception as exc:
            print(f"  [ERROR] {row['ext_id']}: {exc}", flush=True)
            all_recs.append({"ext_id": row["ext_id"], "rxn_id": row["rxn_id"], "error": str(exc)})
    (out_root / f"chunk_{args.chunk}_of_{args.nchunks}_summary.json").write_text(json.dumps(all_recs, indent=2))
    print(f"\n=== [A5-RUNNER] chunk {args.chunk}/{args.nchunks} COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
