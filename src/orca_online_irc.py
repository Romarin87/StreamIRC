import argparse
import concurrent.futures
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
from ase.data import covalent_radii
from ase.io import read, write
from scipy.optimize import linear_sum_assignment


def kabsch_align(source, target, allow_reflection=False):
    """Per-atom Kabsch alignment returning (per_atom_rmsd, rotation_matrix).

    per_atom_rmsd = sqrt(mean_i || (source_c[i] @ R) - target_c[i] ||_2^2)
    """
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if len(source) <= 1:
        return 0.0, np.eye(3)
    sc = source - source.mean(axis=0)
    tc = target - target.mean(axis=0)
    u, _, vt = np.linalg.svd(sc.T @ tc)
    det = np.linalg.det(u @ vt)
    sgn = 1.0 if allow_reflection else (1.0 if det >= 0 else -1.0)
    rotation = u @ np.diag([1.0, 1.0, sgn]) @ vt
    diff = sc @ rotation - tc
    rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    return rmsd, rotation


def kabsch_rmsd(source, target, allow_reflection=False):
    rmsd, _ = kabsch_align(source, target, allow_reflection=allow_reflection)
    return rmsd


def wl_colors(n, numbers, edges, n_iter=6):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    colors = [(int(numbers[i]), len(adj[i])) for i in range(n)]
    for _ in range(n_iter):
        new_c = []
        for i in range(n):
            nb = tuple(sorted(colors[w] for w in adj[i]))
            new_c.append((colors[i], nb))
        uniq = {c: idx for idx, c in enumerate(sorted(set(new_c)))}
        colors = [uniq[c] for c in new_c]
    return colors


def _enumerate_graph_automorphisms(nodes, colors, adj_sets, max_count=512):
    """Enumerate color-preserving graph automorphisms on `nodes` (list of local indices).
    Returns (automorphisms, complete) where each automorphism is a dict {t_node: s_node}.
    """
    node_set = set(nodes)
    by_color = {}
    for u in nodes:
        by_color.setdefault(colors[u], []).append(u)

    # Order nodes: smallest color classes first, breaking ties by highest degree in induced subgraph
    sub_adj = {u: adj_sets[u] & node_set for u in nodes}
    ordered = []
    remaining = set(nodes)
    while remaining:
        u = min(
            remaining,
            key=lambda x: (
                len(by_color[colors[x]]),
                -sum(1 for w in sub_adj[x] if w in ordered),
                -len(sub_adj[x]),
                x,
            ),
        )
        ordered.append(u)
        remaining.remove(u)

    m = len(ordered)
    mapping = {}
    used = set()
    results = []
    truncated = False

    def backtrack(pos):
        nonlocal truncated
        if truncated:
            return
        if pos == m:
            if len(results) >= max_count:
                truncated = True
                return
            results.append(dict(mapping))
            return
        t_u = ordered[pos]
        t_assigned_nb = [w for w in sub_adj[t_u] if w in mapping]
        for s_u in by_color[colors[t_u]]:
            if s_u in used:
                continue
            ok = True
            s_nb = sub_adj[s_u]
            for t_w in t_assigned_nb:
                if mapping[t_w] not in s_nb:
                    ok = False
                    break
            if not ok:
                continue
            # Also ensure no extra edge to already-assigned non-neighbors
            for t_w in ordered[:pos]:
                if (t_w not in sub_adj[t_u]) and (mapping[t_w] in s_nb):
                    ok = False
                    break
            if not ok:
                continue
            mapping[t_u] = s_u
            used.add(s_u)
            backtrack(pos + 1)
            del mapping[t_u]
            used.remove(s_u)
            if truncated:
                return

    backtrack(0)
    return results, (not truncated)


def sym_kabsch_component_with_meta(
    source, target, numbers, comp_edges, allow_reflection=True, max_exact_aut=512
):
    """Exact-first, terminal-H-permutation-invariant per-atom Kabsch RMSD for a single connected component.

    1. Attempts complete enumeration of all WL-color-preserving graph automorphisms (up to `max_exact_aut`).
       When complete (`|Aut| <= max_exact_aut`), returns the provably global minimum over all valid automorphisms.
    2. When full-atom automorphisms exceed `max_exact_aut` (e.g., many terminal -CH3/-CH2-/-NH3 rotors),
       factors out terminal H atoms attached to a single heavy parent, enumerates heavy-atom skeleton
       automorphisms (up to `max_exact_aut`), initializes alignment strictly from heavy-atom coordinates
       (invariant to terminal H indexing), refines via squared-distance Hungarian + Kabsch, and applies
       exact coordinate-descent single-parent rotor polish (testing all k! permutations for k <= 4)
       until convergence.
    3. Falls back to canonical multi-start principal-axis alignment with squared-distance Hungarian +
       rotor polish only if heavy-atom automorphisms themselves exceed `max_exact_aut`.

    Returns (best_per_atom_rmsd, best_perm, meta) where best_perm[t] = s.
    """
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    n = len(source)
    ident = list(range(n))
    if n <= 1:
        return 0.0, ident, {"path": "trivial", "is_exact_global": True, "n_auts_checked": 1}

    ident_rmsd, _ = kabsch_align(source, target, allow_reflection=allow_reflection)

    colors = wl_colors(n, numbers, comp_edges, n_iter=6)
    groups = {}
    for i, c in enumerate(colors):
        groups.setdefault(c, []).append(i)
    if all(len(g) == 1 for g in groups.values()):
        return float(ident_rmsd), ident, {"path": "unique_colors", "is_exact_global": True, "n_auts_checked": 1}

    adj_sets = [set() for _ in range(n)]
    for u, v in comp_edges:
        adj_sets[u].add(v)
        adj_sets[v].add(u)

    # Path 1: Complete full-graph automorphism enumeration (provably exact!)
    full_auts, full_complete = _enumerate_graph_automorphisms(
        list(range(n)), colors, adj_sets, max_count=max_exact_aut
    )
    if full_complete and full_auts:
        best = np.inf
        best_perm = ident
        for aut in full_auts:
            perm = [aut[t_i] for t_i in range(n)]
            rmsd, _ = kabsch_align(source[perm], target, allow_reflection=allow_reflection)
            if rmsd < best:
                best = rmsd
                best_perm = perm
        return float(best), best_perm, {
            "path": "exact_full",
            "is_exact_global": True,
            "n_auts_checked": len(full_auts),
        }

    # Path 2: Factor out terminal H atoms (attached to a single heavy parent)
    heavy = [i for i in range(n) if int(numbers[i]) > 1]
    h_by_parent = {}
    free_h = []
    for i in range(n):
        if int(numbers[i]) == 1:
            parents = [w for w in adj_sets[i] if int(numbers[w]) > 1]
            if len(parents) == 1:
                h_by_parent.setdefault(parents[0], []).append(i)
            else:
                free_h.append(i)

    sc = source - source.mean(axis=0)
    tc = target - target.mean(axis=0)

    def _verify_and_score_perm(perm, allow_ref=allow_reflection):
        if len(set(perm)) != n:
            return None
        inv_perm = [0] * n
        for t_i, s_i in enumerate(perm):
            inv_perm[s_i] = t_i
        mapped_edges = {(min(inv_perm[u], inv_perm[v]), max(inv_perm[u], inv_perm[v])) for (u, v) in comp_edges}
        if mapped_edges != comp_edges:
            return None
        rmsd, R_new = kabsch_align(source[perm], target, allow_reflection=allow_ref)
        return rmsd, R_new, perm

    def _assign_h_given_heavy_and_R(perm_heavy_map, R_init, s_center=None, t_center=None, allow_ref=allow_reflection):
        perm = list(range(n))
        for t_h, s_h in perm_heavy_map.items():
            perm[t_h] = s_h
        s_shifted = (source - s_center) if s_center is not None else sc
        t_shifted = (target - t_center) if t_center is not None else tc
        p_rot = s_shifted @ R_init
        for t_par, t_hs in h_by_parent.items():
            s_par = perm[t_par]
            s_hs = h_by_parent.get(s_par, [])
            if len(s_hs) != len(t_hs):
                return None
            if len(t_hs) == 1:
                perm[t_hs[0]] = s_hs[0]
            elif len(t_hs) > 1:
                # Sort s_hs canonically by rotated coordinates to eliminate input-order tie sensitivity
                s_hs_canon = sorted(s_hs, key=lambda idx: (round(float(p_rot[idx, 0]), 8), round(float(p_rot[idx, 1]), 8), round(float(p_rot[idx, 2]), 8)))
                diff = p_rot[s_hs_canon][:, None, :] - t_shifted[t_hs][None, :, :]
                cost = np.sum(diff * diff, axis=-1)
                ri, ci = linear_sum_assignment(cost)
                for r_i, c_i in zip(ri, ci):
                    perm[t_hs[c_i]] = s_hs_canon[r_i]
        if free_h:
            fh_groups = {}
            for i in free_h:
                fh_groups.setdefault(colors[i], []).append(i)
            for idxs in fh_groups.values():
                s_canon = sorted(idxs, key=lambda idx: (round(float(p_rot[idx, 0]), 8), round(float(p_rot[idx, 1]), 8), round(float(p_rot[idx, 2]), 8)))
                diff = p_rot[s_canon][:, None, :] - t_shifted[idxs][None, :, :]
                cost = np.sum(diff * diff, axis=-1)
                ri, ci = linear_sum_assignment(cost)
                for r_i, c_i in zip(ri, ci):
                    perm[idxs[c_i]] = s_canon[r_i]
        return _verify_and_score_perm(perm, allow_ref=allow_ref)

    def _polish_rotors(perm, cur_rmsd, cur_R, allow_ref=allow_reflection, max_passes=6):
        """Coordinate-descent exact local rotor optimization over all k! (k <= 4) H permutations per parent.
        Simultaneously solves exact full-molecule Kabsch for every candidate rotor permutation,
        escaping alternating-(R, H) local minima and guaranteeing invariance to terminal-H relabeling."""
        perm = list(perm)
        rotor_parents = [t_par for t_par, t_hs in sorted(h_by_parent.items()) if 2 <= len(t_hs) <= 4]
        if not rotor_parents:
            return cur_rmsd, cur_R, perm
        for _ in range(max_passes):
            improved = False
            for t_par in rotor_parents:
                t_hs = h_by_parent[t_par]
                cur_s_hs = [perm[t_h] for t_h in t_hs]
                # Order deterministically by rotated coordinate so candidate evaluation order is label-invariant
                p_rot = sc @ cur_R
                canon_s_hs = sorted(
                    cur_s_hs,
                    key=lambda idx: (round(float(p_rot[idx, 0]), 8), round(float(p_rot[idx, 1]), 8), round(float(p_rot[idx, 2]), 8)),
                )
                best_local_rmsd = cur_rmsd
                best_local_R = cur_R
                best_local_assign = None
                for cand_s in itertools.permutations(canon_s_hs):
                    trial = list(perm)
                    for t_h, s_h in zip(t_hs, cand_s):
                        trial[t_h] = s_h
                    r_tr, R_tr = kabsch_align(source[trial], target, allow_reflection=allow_ref)
                    if r_tr + 1e-12 < best_local_rmsd:
                        best_local_rmsd = r_tr
                        best_local_R = R_tr
                        best_local_assign = cand_s
                if best_local_assign is not None:
                    for t_h, s_h in zip(t_hs, best_local_assign):
                        perm[t_h] = s_h
                    cur_rmsd = best_local_rmsd
                    cur_R = best_local_R
                    improved = True
            if not improved:
                break
        return cur_rmsd, cur_R, perm

    heavy_colors = {u: (colors[u], len(h_by_parent.get(u, []))) for u in heavy}
    heavy_auts, heavy_complete = _enumerate_graph_automorphisms(
        heavy, heavy_colors, adj_sets, max_count=max_exact_aut
    )
    if heavy and heavy_complete and heavy_auts:
        best = np.inf
        best_perm = None
        ref_opts = (False, True) if allow_reflection else (False,)
        t_h_center = target[heavy].mean(axis=0)
        for haut in heavy_auts:
            s_heavy_idx = [haut[t_u] for t_u in heavy]
            s_h_center = source[s_heavy_idx].mean(axis=0)
            for ref in ref_opts:
                _, R_heavy = kabsch_align(source[s_heavy_idx], target[heavy], allow_reflection=ref)
                # Multi-start around heavy-only alignment: (0) heavy-centered, (1) all-atom centered
                starts = [
                    (R_heavy, s_h_center, t_h_center),
                    (R_heavy, None, None),
                ]
                for R_init, sc_c, tc_c in starts:
                    R_cur = R_init
                    last_perm = None
                    cur_res = None
                    for it in range(10):
                        res = _assign_h_given_heavy_and_R(
                            haut, R_cur,
                            s_center=sc_c if it == 0 else None,
                            t_center=tc_c if it == 0 else None,
                            allow_ref=ref,
                        )
                        if res is None:
                            break
                        cur_res = res
                        rmsd, R_new, perm = res
                        if last_perm == perm and np.allclose(R_new, R_cur, atol=1e-7):
                            break
                        last_perm = perm
                        R_cur = R_new
                    if cur_res is not None:
                        rmsd, R_cur, perm = _polish_rotors(cur_res[2], cur_res[0], cur_res[1], allow_ref=ref)
                        # One final alternating+polish check after rotor polish
                        res2 = _assign_h_given_heavy_and_R(haut, R_cur, allow_ref=ref)
                        if res2 is not None and res2[0] + 1e-12 < rmsd:
                            rmsd, R_cur, perm = _polish_rotors(res2[2], res2[0], res2[1], allow_ref=ref)
                        if rmsd < best:
                            best = rmsd
                            best_perm = perm
        if best_perm is not None:
            return float(best), best_perm, {
                "path": "heavy_exact_rotor_polish",
                "is_exact_global": False,
                "n_auts_checked": len(heavy_auts),
            }
        return float(ident_rmsd), ident, {
            "path": "heavy_fallback_ident",
            "is_exact_global": False,
            "n_auts_checked": len(heavy_auts),
        }

    # Path 3: Multi-start squared-distance Hungarian fallback for ultra-symmetric cages (>512 heavy auts)
    def match_with_R(R_init):
        p_rot = sc @ R_init
        perm = list(range(n))
        base_set = heavy if heavy else list(range(n))
        base_groups = {}
        for i in base_set:
            base_groups.setdefault(colors[i], []).append(i)
        for idxs in base_groups.values():
            if len(idxs) == 1:
                perm[idxs[0]] = idxs[0]
            else:
                s_canon = sorted(idxs, key=lambda idx: (round(float(p_rot[idx, 0]), 8), round(float(p_rot[idx, 1]), 8), round(float(p_rot[idx, 2]), 8)))
                diff = p_rot[s_canon][:, None, :] - tc[idxs][None, :, :]
                cost = np.sum(diff * diff, axis=-1)
                ri, ci = linear_sum_assignment(cost)
                for r_i, c_i in zip(ri, ci):
                    perm[idxs[c_i]] = s_canon[r_i]
        if heavy:
            perm_heavy_map = {t_h: perm[t_h] for t_h in heavy}
            return _assign_h_given_heavy_and_R(perm_heavy_map, R_init, allow_ref=allow_reflection)
        return _verify_and_score_perm(perm, allow_ref=allow_reflection)

    cands = []
    ref_opts = (False, True) if allow_reflection else (False,)
    if len(heavy) >= 3:
        for ref in ref_opts:
            _, R0 = kabsch_align(source[heavy], target[heavy], allow_reflection=ref)
            cands.append(R0)
        ph = source[heavy] - source[heavy].mean(axis=0)
        qh = target[heavy] - target[heavy].mean(axis=0)
        _, _, vt_p = np.linalg.svd(ph, full_matrices=False)
        _, _, vt_q = np.linalg.svd(qh, full_matrices=False)
        for ax in itertools.permutations([0, 1, 2]):
            for sx in (1.0, -1.0):
                for sy in (1.0, -1.0):
                    for sz in (1.0, -1.0):
                        R_cand = vt_p[list(ax)].T @ np.diag([sx, sy, sz]) @ vt_q
                        if allow_reflection or np.linalg.det(R_cand) >= 0:
                            cands.append(R_cand)
    else:
        for ref in ref_opts:
            _, R0 = kabsch_align(source, target, allow_reflection=ref)
            cands.append(R0)

    best = np.inf
    best_perm = None
    for R0 in cands:
        R_cur = R0
        cur_res = None
        for _ in range(8):
            res = match_with_R(R_cur)
            if res is None:
                break
            cur_res = res
            rmsd, R_new, perm = res
            if np.allclose(R_new, R_cur, atol=1e-6):
                break
            R_cur = R_new
        if cur_res is not None:
            rmsd, R_cur, perm = _polish_rotors(cur_res[2], cur_res[0], cur_res[1], allow_ref=allow_reflection)
            if rmsd < best:
                best = rmsd
                best_perm = perm
    if best_perm is None:
        return float(ident_rmsd), ident, {"path": "multistart_fallback_ident", "is_exact_global": False, "n_auts_checked": len(cands)}
    return float(best), best_perm, {"path": "multistart_heuristic", "is_exact_global": False, "n_auts_checked": len(cands)}


def sym_kabsch_component(source, target, numbers, comp_edges, allow_reflection=True, max_exact_aut=512):
    rmsd, perm, _ = sym_kabsch_component_with_meta(
        source, target, numbers, comp_edges, allow_reflection=allow_reflection, max_exact_aut=max_exact_aut
    )
    return rmsd, perm


def fragment_sym_kabsch_rmsd(source, target, numbers, g_target, comps, allow_reflection=True):
    """Symmetry-invariant per-component per-atom Kabsch RMSD (max across fragments)."""
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    numbers = np.asarray(numbers, dtype=int)
    full_perm = list(range(len(numbers)))
    rmsds = []
    for c in comps:
        idx_map = {orig: loc for loc, orig in enumerate(c)}
        c_set = set(c)
        c_edges = {
            (min(idx_map[u], idx_map[v]), max(idx_map[u], idx_map[v]))
            for (u, v) in g_target
            if u in c_set and v in c_set
        }
        r_c, p_c = sym_kabsch_component(
            source[c], target[c], numbers[c], c_edges, allow_reflection=allow_reflection
        )
        rmsds.append(r_c)
        for loc_t, loc_s in enumerate(p_c):
            full_perm[c[loc_t]] = c[loc_s]
    return (float(max(rmsds)) if rmsds else 0.0), full_perm


def connected_components(n_atoms, edges):
    adj = [[] for _ in range(n_atoms)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    seen = [False] * n_atoms
    comps = []
    for s in range(n_atoms):
        if not seen[s]:
            stack = [s]
            seen[s] = True
            comp = []
            while stack:
                u = stack.pop()
                comp.append(u)
                for w in adj[u]:
                    if not seen[w]:
                        seen[w] = True
                        stack.append(w)
            comps.append(sorted(comp))
    return comps


def fragment_kabsch_rmsd(source, target, comps, allow_reflection=False):
    """Exact Kabsch RMSD for unimolecular targets (len(comps)==1);
    max per-component Kabsch RMSD for bimolecular/multi-fragment targets (invariant to intermolecular vdW drift)."""
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if len(comps) <= 1:
        return kabsch_rmsd(source, target, allow_reflection=allow_reflection)
    return float(max(kabsch_rmsd(source[c], target[c], allow_reflection=allow_reflection) for c in comps))


def compute_endpoint_rmsd(source, target, numbers, g_target, comps, alignment_mode="sym_o3"):
    """Unified endpoint alignment dispatcher supporting sym_o3, sym_so3, and fixed_so3."""
    if alignment_mode == "sym_o3":
        return fragment_sym_kabsch_rmsd(source, target, numbers, g_target, comps, allow_reflection=True)
    if alignment_mode == "sym_so3":
        return fragment_sym_kabsch_rmsd(source, target, numbers, g_target, comps, allow_reflection=False)
    if alignment_mode == "fixed_so3":
        return fragment_kabsch_rmsd(source, target, comps, allow_reflection=False), list(range(len(numbers)))
    raise ValueError(f"Unsupported alignment_mode: {alignment_mode}")


def bond_pairs_scale(numbers, positions, scale=1.25):
    numbers = np.asarray(numbers, dtype=int)
    positions = np.asarray(positions, dtype=float)
    i, j = np.triu_indices(len(numbers), 1)
    distances = np.linalg.norm(positions[i] - positions[j], axis=1)
    thresholds = scale * (covalent_radii[numbers[i]] + covalent_radii[numbers[j]])
    return set(zip(i[distances < thresholds].tolist(), j[distances < thresholds].tolist()))


def bond_pairs(numbers, positions):
    return bond_pairs_scale(numbers, positions, scale=1.25)


def _parse_float_fortran(tok):
    """Parse standard or Fortran D/d exponent float and verify finiteness."""
    val = float(tok.replace("D", "e").replace("d", "e"))
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float: {tok}")
    return val


def _write_json_atomic(path, payload):
    """Atomically write JSON via same-directory temporary file + os.replace."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{p.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def parse_complete_xyz_frames(path, expected_natoms, expected_symbols=None, strict_format=False):
    """Safely parse only complete, newline-terminated XYZ frames from an actively written ORCA trajectory.

    When strict_format=True, a complete frame containing wrong atomic symbols, wrong atom count,
    or non-finite coordinates raises ValueError (technical corruption) rather than silently stopping.
    """
    p = Path(path)
    if not p.exists():
        return [], []
    try:
        raw = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return [], []
    if not raw:
        return [], []
    # Only commit lines terminated by a newline so a half-flushed final line is never misparsed
    lines = raw.split("\n")
    if not raw.endswith("\n"):
        lines = lines[:-1]
    lines = [ln.rstrip("\r") for ln in lines]
    frames = []
    energies = []
    idx = 0
    n_lines = len(lines)
    while idx < n_lines:
        header = lines[idx].strip()
        if not header:
            idx += 1
            continue
        try:
            nat = int(header)
        except ValueError:
            if strict_format:
                raise ValueError(f"Corrupt XYZ frame header at line {idx + 1}: {header!r}")
            break
        if nat != expected_natoms:
            if strict_format:
                raise ValueError(f"XYZ atom count mismatch at frame {len(frames)}: got {nat}, expected {expected_natoms}")
            break
        if idx + 2 + nat > n_lines:
            break
        comment = lines[idx + 1]
        m = re.search(r"\bE\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][-+]?\d+)?)", comment)
        try:
            energy = _parse_float_fortran(m.group(1)) if m else np.nan
        except ValueError:
            energy = np.nan
        coords = np.empty((nat, 3), dtype=float)
        ok = True
        for k in range(nat):
            parts = lines[idx + 2 + k].split()
            if len(parts) < 4:
                if strict_format:
                    raise ValueError(f"Corrupt XYZ atom line at frame {len(frames)}, atom {k}: {lines[idx + 2 + k]!r}")
                ok = False
                break
            if expected_symbols is not None and parts[0] != expected_symbols[k]:
                if strict_format:
                    raise ValueError(
                        f"XYZ symbol mismatch at frame {len(frames)}, atom {k}: got {parts[0]!r}, expected {expected_symbols[k]!r}"
                    )
                ok = False
                break
            try:
                coords[k, 0] = _parse_float_fortran(parts[1])
                coords[k, 1] = _parse_float_fortran(parts[2])
                coords[k, 2] = _parse_float_fortran(parts[3])
            except ValueError:
                if strict_format:
                    raise ValueError(f"Non-numeric XYZ coordinate at frame {len(frames)}, atom {k}")
                ok = False
                break
            if not np.all(np.isfinite(coords[k])):
                if strict_format:
                    raise ValueError(f"Non-finite XYZ coordinate at frame {len(frames)}, atom {k}")
                ok = False
                break
        if not ok:
            break
        frames.append(coords)
        energies.append(energy)
        idx += 2 + nat
    return frames, energies


def write_xyz(path, numbers, positions):
    write(path, Atoms(numbers=numbers, positions=positions, pbc=False), format="xyz")


def terminate_process_group(proc):
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        try:
            proc.terminate()
        except ProcessLookupError:
            return
    try:
        proc.wait(timeout=5.0)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass


def clean_orca_env(nprocs):
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith(("SLURM_", "PMI_", "PMIX_", "OMPI_COMM_WORLD")):
            env.pop(k, None)
    mpi_bin = os.environ.get("OPENMPI_BIN", "")
    mpi_lib = os.environ.get("OPENMPI_LIB", "")
    orca_dir = os.environ.get("ORCA_DIR", "")
    env["PATH"] = ":".join(p for p in (mpi_bin, orca_dir, env.get("PATH", "")) if p)
    lib_parts = [p for p in (mpi_lib, orca_dir, env.get("LD_LIBRARY_PATH", "")) if p]
    if lib_parts:
        env["LD_LIBRARY_PATH"] = ":".join(lib_parts)
    env["OMP_NUM_THREADS"] = "1" if int(nprocs) > 1 else str(nprocs)
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    env["OMPI_MCA_rmaps_base_oversubscribe"] = "1"
    return env


def run_orca_blocking(directory, stage, nprocs, orca, timeout=7200):
    output = directory / f"{stage}.out"
    env = clean_orca_env(nprocs)
    start = time.time()
    with output.open("w", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            [orca, f"{stage}.inp"],
            cwd=directory,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            terminate_process_group(proc)
            raise RuntimeError(f"{stage} timed out after {timeout}s")
    elapsed = time.time() - start
    text = output.read_text(errors="replace")
    if returncode != 0 or "ORCA TERMINATED NORMALLY" not in text:
        raise RuntimeError(f"{stage} failed with code {returncode}: {text[-2500:]}")
    input_text = (directory / f"{stage}.inp").read_text()
    if "Opt" in input_text.splitlines()[0] and "THE OPTIMIZATION HAS CONVERGED" not in text:
        raise RuntimeError(f"{stage} did not converge: {text[-2000:]}")
    return elapsed


def get_reactive_core_atoms(n_atoms, g_r, g_p, min_atoms=4):
    """Return sorted atom indices participating in changing bonds (G_R ^ G_P),
    expanding by 1 covalent hop only if fewer than min_atoms participate."""
    core = {a for edge in (g_r ^ g_p) for a in edge}
    if not core:
        return list(range(n_atoms))
    if len(core) < min_atoms:
        adj = {i: set() for i in range(n_atoms)}
        for u, v in (g_r | g_p):
            adj[u].add(v)
            adj[v].add(u)
        nxt = set(core)
        for u in core:
            nxt |= adj[u]
        core = nxt
    return sorted(core)


def evaluate_prefix_online(
    frames,
    energies,
    numbers,
    r_pos,
    p_pos,
    g_r,
    g_p,
    mode="l1_l2",
    alignment_mode="sym_o3",
    neg_scale=1.20,
    neg_persist=3,
    neg_min_step=1,
    neg_require_contracting=True,
    neg_deep_scale=1.12,
    pos_rmsd_thresh=0.30,
    pos_persist=3,
    pos_use_core=True,
    pos_core_rmsd=0.22,
    pos_full_cap=0.80,
    already_certified_endpoint=None,
):
    """
    Evaluate all parsed frames sequentially (deterministic, identical to offline simulator).
    v2 negative rule: forbidden bond (< neg_scale) persists >= neg_persist frames with dE < 0
      AND is actively contracting (r_now <= r_prev) or deeply formed (< neg_deep_scale).
    v3 positive handoff rule: in addition to global basin lock-in (d_full < pos_rmsd_thresh),
      allows size-invariant reactive-core lock-in on G_R ^ G_P atoms when g == ep, dE < 0,
      d_core < pos_core_rmsd (decreasing), and d_full < pos_full_cap (also decreasing).
    v5 hardening: single unified `alignment_mode` (sym_o3 / sym_so3 / fixed_so3) for full & core
      alignment, plus independent `collision_streak` counter for same-basin collision.
    Returns None if no trigger yet, or a dict with trigger details.
    """
    allowed_bonds = g_r | g_p
    if mode == "no_rules":
        return None
    use_neg_rules = mode in ("l1", "l1_l2")
    use_pos_handoff = mode in ("l2_only", "l1_l2")
    allow_core_ref = alignment_mode == "sym_o3"
    numbers_arr = np.asarray(numbers, dtype=int)
    tri_i, tri_j = np.triu_indices(len(numbers_arr), 1)
    cov_sum = covalent_radii[numbers_arr[tri_i]] + covalent_radii[numbers_arr[tri_j]]
    core_idx = get_reactive_core_atoms(len(numbers_arr), g_r, g_p, min_atoms=4)
    comps_r = connected_components(len(numbers_arr), g_r)
    comps_p = connected_components(len(numbers_arr), g_p)

    bond_streak = {}
    prev_forbidden_ratio = {}
    pos_streak = {"R": 0, "P": 0}
    pos_last_kind = {"R": None, "P": None}
    collision_streak = 0
    prev_rmsd = {"R": np.inf, "P": np.inf}
    prev_core_rmsd = {"R": np.inf, "P": np.inf}
    prev_e = np.inf

    for t, pos in enumerate(frames):
        e = energies[t] if t < len(energies) else np.nan
        e_dropped = (t > 0 and not np.isnan(e) and not np.isnan(prev_e) and e < prev_e)

        # 1. Negative rule: persistent (and in v2/v3, contracting or deeply formed) forbidden bond with energy drop
        dists = np.linalg.norm(pos[tri_i] - pos[tri_j], axis=1)
        ratios = dists / cov_sum
        curr_ratio = {}
        new_streak = {}
        for idx in np.flatnonzero(ratios < neg_scale):
            b = (int(tri_i[idx]), int(tri_j[idx]))
            if b not in allowed_bonds:
                curr_ratio[b] = float(ratios[idx])
                new_streak[b] = bond_streak.get(b, 0) + 1

        if use_neg_rules and t >= neg_min_step and new_streak and e_dropped:
            for b, st in new_streak.items():
                if st >= neg_persist:
                    r_now = curr_ratio[b]
                    r_prev = prev_forbidden_ratio.get(b, np.inf)
                    if (not neg_require_contracting) or (r_now <= r_prev + 1e-6) or (r_now < neg_deep_scale):
                        return {
                            "decision": "abort_neg",
                            "reason": "persistent_new_bond",
                            "trigger_frame_idx": t,
                            "frames_seen": len(frames),
                            "pred_endpoint": None,
                            "trigger_pos": pos.copy(),
                            "trigger_bond": list(b),
                            "trigger_bond_ratio": round(r_now, 4),
                            "trigger_bond_prev_ratio": round(r_prev, 4) if np.isfinite(r_prev) else None,
                        }

        bond_streak = new_streak
        prev_forbidden_ratio = curr_ratio

        # 2. Basin lock-in (global/fragment or size-invariant reactive-core) & independent same-basin collision
        g_std = set(zip(tri_i[ratios < 1.25].tolist(), tri_j[ratios < 1.25].tolist()))
        if g_std == g_r:
            d_r, perm_r = compute_endpoint_rmsd(pos, r_pos, numbers_arr, g_r, comps_r, alignment_mode=alignment_mode)
            dc_r = kabsch_rmsd(pos[perm_r][core_idx], r_pos[core_idx], allow_reflection=allow_core_ref) if len(comps_r) == 1 else d_r
        else:
            d_r = fragment_kabsch_rmsd(pos, r_pos, comps_r, allow_reflection=allow_core_ref)
            dc_r = kabsch_rmsd(pos[core_idx], r_pos[core_idx], allow_reflection=allow_core_ref) if len(comps_r) == 1 else d_r
        if g_std == g_p:
            d_p, perm_p = compute_endpoint_rmsd(pos, p_pos, numbers_arr, g_p, comps_p, alignment_mode=alignment_mode)
            dc_p = kabsch_rmsd(pos[perm_p][core_idx], p_pos[core_idx], allow_reflection=allow_core_ref) if len(comps_p) == 1 else d_p
        else:
            d_p = fragment_kabsch_rmsd(pos, p_pos, comps_p, allow_reflection=allow_core_ref)
            dc_p = kabsch_rmsd(pos[core_idx], p_pos[core_idx], allow_reflection=allow_core_ref) if len(comps_p) == 1 else d_p

        # 2a. Independent same-basin collision counter (strictly decoupled from reactive-core handoff streak)
        if use_neg_rules and already_certified_endpoint in ("R", "P"):
            g_col = g_r if already_certified_endpoint == "R" else g_p
            my_d = d_r if already_certified_endpoint == "R" else d_p
            other_d = d_p if already_certified_endpoint == "R" else d_r
            if (
                (g_std == g_col)
                and e_dropped
                and (my_d < 0.25)
                and (other_d > 0.35)
                and (my_d < prev_rmsd[already_certified_endpoint])
            ):
                collision_streak += 1
            else:
                collision_streak = 0
            if collision_streak >= pos_persist:
                return {
                    "decision": "abort_neg",
                    "reason": "same_basin_collision",
                    "trigger_frame_idx": t,
                    "frames_seen": len(frames),
                    "pred_endpoint": already_certified_endpoint,
                    "trigger_pos": pos.copy(),
                    "trigger_d_full": round(my_d, 4),
                    "collision_streak": int(collision_streak),
                }

        # 2b. Positive basin lock-in counter
        for ep, g_ep, d_ep, dc_ep in (("R", g_r, d_r, dc_r), ("P", g_p, d_p, dc_p)):
            cond_global = (d_ep < pos_rmsd_thresh) and (d_ep < prev_rmsd[ep])
            cond_core = (
                pos_use_core
                and (dc_ep < pos_core_rmsd)
                and (dc_ep < prev_core_rmsd[ep])
                and (d_ep < pos_full_cap)
                and (d_ep < prev_rmsd[ep])
            )
            if (g_std == g_ep) and e_dropped and (cond_global or cond_core):
                pos_streak[ep] += 1
                pos_last_kind[ep] = "global" if cond_global else "reactive_core"
            else:
                pos_streak[ep] = 0
                pos_last_kind[ep] = None

        locked_eps = [ep for ep in ("R", "P") if pos_streak[ep] >= pos_persist]
        if locked_eps and use_pos_handoff:
            chosen_ep = locked_eps[0] if len(locked_eps) == 1 else ("R" if dc_r <= dc_p else "P")
            my_d = d_r if chosen_ep == "R" else d_p
            my_dc = dc_r if chosen_ep == "R" else dc_p
            return {
                "decision": "handoff_pos",
                "reason": f"basin_lock_{chosen_ep}",
                "trigger_kind": pos_last_kind[chosen_ep],
                "trigger_d_full": round(my_d, 4),
                "trigger_d_core": round(my_dc, 4),
                "n_core_atoms": len(core_idx),
                "trigger_frame_idx": t,
                "frames_seen": len(frames),
                "pred_endpoint": chosen_ep,
                "trigger_pos": pos.copy(),
            }

        prev_rmsd["R"] = d_r
        prev_rmsd["P"] = d_p
        prev_core_rmsd["R"] = dc_r
        prev_core_rmsd["P"] = dc_p
        prev_e = e

    return None


def run_orca_irc_monitored(
    directory,
    stage,
    direction,
    nprocs,
    orca,
    numbers,
    r_pos,
    p_pos,
    g_r,
    g_p,
    mode="l1_l2",
    alignment_mode="sym_o3",
    neg_scale=1.20,
    neg_persist=3,
    neg_require_contracting=True,
    neg_deep_scale=1.12,
    pos_rmsd_thresh=0.30,
    pos_persist=3,
    pos_use_core=True,
    pos_core_rmsd=0.22,
    pos_full_cap=0.80,
    already_certified_endpoint=None,
    poll_interval=1.0,
    timeout=7200,
):
    """Run single-direction ORCA IRC with zero-rerun live streaming watchdog."""
    output = directory / f"{stage}.out"
    trj_path = directory / f"{stage}_IRC_{direction}_trj.xyz"
    final_xyz = directory / f"{stage}_IRC_{direction}.xyz"
    # Clean stale trajectory files if retrying
    for stale in (trj_path, final_xyz):
        if stale.exists():
            stale.unlink()

    env = clean_orca_env(nprocs)
    start = time.time()
    n_atoms = len(numbers)
    last_nframes = 0
    trigger = None

    with output.open("w", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            [orca, f"{stage}.inp"],
            cwd=directory,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        terminated_by_monitor = False
        expected_symbols = list(Atoms(numbers=numbers).get_chemical_symbols())
        try:
            while True:
                elapsed = time.time() - start
                if elapsed > timeout:
                    terminate_process_group(proc)
                    raise RuntimeError(f"{stage} timed out after {timeout}s")

                rc_now = proc.poll()
                if rc_now is not None:
                    # Process exited on its own: verify BOTH exit code 0 AND normal-termination marker
                    # BEFORE accepting any online trigger so a silent/abrupt exit with rc==0 is never
                    # misclassified as a scientific abort_neg.
                    if rc_now != 0:
                        break
                    out_txt_now = output.read_text(errors="replace") if output.exists() else ""
                    if "ORCA TERMINATED NORMALLY" not in out_txt_now:
                        break
                    frames, energies = parse_complete_xyz_frames(
                        trj_path, n_atoms, expected_symbols=expected_symbols, strict_format=True
                    )
                    if len(frames) > last_nframes:
                        last_nframes = len(frames)
                        trigger = evaluate_prefix_online(
                            frames=frames,
                            energies=energies,
                            numbers=numbers,
                            r_pos=r_pos,
                            p_pos=p_pos,
                            g_r=g_r,
                            g_p=g_p,
                            mode=mode,
                            alignment_mode=alignment_mode,
                            neg_scale=neg_scale,
                            neg_persist=neg_persist,
                            neg_require_contracting=neg_require_contracting,
                            neg_deep_scale=neg_deep_scale,
                            pos_rmsd_thresh=pos_rmsd_thresh,
                            pos_persist=pos_persist,
                            pos_use_core=pos_use_core,
                            pos_core_rmsd=pos_core_rmsd,
                            pos_full_cap=pos_full_cap,
                            already_certified_endpoint=already_certified_endpoint,
                        )
                    break

                frames, energies = parse_complete_xyz_frames(
                    trj_path, n_atoms, expected_symbols=expected_symbols, strict_format=True
                )
                if len(frames) > last_nframes:
                    last_nframes = len(frames)
                    trigger = evaluate_prefix_online(
                        frames=frames,
                        energies=energies,
                        numbers=numbers,
                        r_pos=r_pos,
                        p_pos=p_pos,
                        g_r=g_r,
                        g_p=g_p,
                        mode=mode,
                        alignment_mode=alignment_mode,
                        neg_scale=neg_scale,
                        neg_persist=neg_persist,
                        neg_require_contracting=neg_require_contracting,
                        neg_deep_scale=neg_deep_scale,
                        pos_rmsd_thresh=pos_rmsd_thresh,
                        pos_persist=pos_persist,
                        pos_use_core=pos_use_core,
                        pos_core_rmsd=pos_core_rmsd,
                        pos_full_cap=pos_full_cap,
                        already_certified_endpoint=already_certified_endpoint,
                    )
                    if trigger is not None:
                        rc_check = proc.poll()
                        if rc_check is not None:
                            out_txt_now = output.read_text(errors="replace") if output.exists() else ""
                            if rc_check != 0 or "ORCA TERMINATED NORMALLY" not in out_txt_now:
                                trigger = None
                                break
                            terminated_by_monitor = False
                            break
                        terminated_by_monitor = True
                        terminate_process_group(proc)
                        # Re-read trajectory after process exits to record exact frames_written on disk
                        final_frames, _ = parse_complete_xyz_frames(
                            trj_path, n_atoms, expected_symbols=expected_symbols, strict_format=False
                        )
                        if len(final_frames) > last_nframes:
                            last_nframes = len(final_frames)
                        break

                time.sleep(poll_interval)
        except Exception:
            terminate_process_group(proc)
            raise

    elapsed = time.time() - start
    if trigger is not None:
        return {
            "walltime_s": elapsed,
            "decision": trigger["decision"],
            "reason": trigger["reason"],
            "terminated_by_monitor": terminated_by_monitor,
            "trigger_frame_idx": trigger["trigger_frame_idx"],
            "frames_needed_for_trigger": trigger["trigger_frame_idx"] + 1,
            "frames_executed": trigger["trigger_frame_idx"] + 1,
            "frames_written": last_nframes,
            "pred_endpoint": trigger["pred_endpoint"],
            "handoff_pos": trigger["trigger_pos"],
            "trigger_kind": trigger.get("trigger_kind"),
            "trigger_d_full": trigger.get("trigger_d_full"),
            "trigger_d_core": trigger.get("trigger_d_core"),
            "n_core_atoms": trigger.get("n_core_atoms"),
            "trigger_bond": trigger.get("trigger_bond"),
            "trigger_bond_ratio": trigger.get("trigger_bond_ratio"),
            "trigger_bond_prev_ratio": trigger.get("trigger_bond_prev_ratio"),
        }

    # Normal exit path
    text = output.read_text(errors="replace")
    if proc.returncode != 0 or "ORCA TERMINATED NORMALLY" not in text:
        raise RuntimeError(f"{stage} failed with code {proc.returncode}: {text[-2500:]}")
    if not final_xyz.exists():
        raise RuntimeError(f"{stage} missing final xyz: {final_xyz.name}")
    irc_info = parse_orca_irc_out(output, expected_dirs=(direction,))
    return {
        "walltime_s": elapsed,
        "decision": "completed",
        "reason": "irc_converged" if irc_info["irc_converged"] else "irc_maxiter_reached",
        "irc_converged": irc_info["irc_converged"],
        "hit_maxiter": irc_info["hit_maxiter"],
        "frames_executed": last_nframes,
        "frames_written": last_nframes,
        "pred_endpoint": None,
        "handoff_pos": read(final_xyz).positions,
    }


def parse_orca_irc_out(out_path, expected_dirs=None):
    """Parse ORCA 6.1.1 IRC output for exact per-direction convergence and MaxIter status.

    Matches ONLY genuine IRC termination banners (never earlier SCF convergence warnings),
    tracks FORWARD vs BACKWARD sections explicitly (including single-direction headers such
    as ``Direction ....: backward``), and deduplicates per-direction statuses so repeated
    banners under one direction never inflate the converged branch count.
    """
    p = Path(out_path)
    empty = {
        "irc_converged": False,
        "hit_maxiter": False,
        "n_converged_branches": 0,
        "n_maxiter_branches": 0,
        "branch_events": [],
        "f_status": "unknown",
        "b_status": "unknown",
        "f_converged": False,
        "b_converged": False,
        "f_hit_maxiter": False,
        "b_hit_maxiter": False,
    }
    if not p.exists():
        return empty
    text = p.read_text(encoding="utf-8", errors="replace")

    # Restrict parsing to ORCA IRC section if header exists (excludes pre-IRC SCF warnings)
    irc_start = re.search(r"(ORCA IRC CALCULATION|IRC CALCULATION|Starting IRC|Direction\s*\.+:\s*(?:forward|backward|both))", text, flags=re.I)
    irc_text = text[irc_start.start():] if irc_start else text

    # Track active direction header ("FORWARD" / "BACKWARD") and IRC-specific termination banners
    token_re = re.compile(
        r"(?:(?P<dir_f>IRC\s+PATH\s+SUMMARY\s+FOR\s+FORWARD|Tracing\s+IRC\s+in\s+FORWARD|Following\s+IRC\s+in\s+FORWARD|FORWARD\s+DIRECTION|Direction\s*\.+:\s*forward\b)"
        r"|(?P<dir_b>IRC\s+PATH\s+SUMMARY\s+FOR\s+BACKWARD|Tracing\s+IRC\s+in\s+BACKWARD|Following\s+IRC\s+in\s+BACKWARD|BACKWARD\s+DIRECTION|Direction\s*\.+:\s*backward\b)"
        r"|(?P<conv>THE IRC HAS CONVERGED)"
        r"|(?P<maxiter>MAXIMUM NUMBER OF ITERATIONS REACHED\s*-\s*STOPPING IRC RUN|MAXIMUM NUMBER OF IRC STEPS|THE IRC DID NOT CONVERGE|IRC DID NOT CONVERGE))",
        flags=re.I,
    )
    cur_dir = None
    dir_events = {"F": [], "B": []}
    events = []
    for m in token_re.finditer(irc_text):
        if m.group("dir_f"):
            cur_dir = "F"
        elif m.group("dir_b"):
            cur_dir = "B"
        elif m.group("conv"):
            events.append("converged")
            if cur_dir in dir_events:
                dir_events[cur_dir].append("converged")
        elif m.group("maxiter"):
            events.append("maxiter")
            if cur_dir in dir_events:
                dir_events[cur_dir].append("maxiter")

    # Fallback: if no explicit direction headers appeared, map ordered events -> expected_dirs or (F, B)
    if not dir_events["F"] and not dir_events["B"]:
        target_seq = tuple(expected_dirs) if expected_dirs else ("F", "B")
        for idx, d in enumerate(target_seq):
            if idx < len(events) and d in dir_events:
                dir_events[d].append(events[idx])

    def _resolve_dir(ev_list):
        if not ev_list:
            return "unknown"
        uniq = set(ev_list)
        if len(uniq) == 1:
            return ev_list[0]
        return "conflict"

    f_st = _resolve_dir(dir_events["F"])
    b_st = _resolve_dir(dir_events["B"])
    st_map = {"F": f_st, "B": b_st}
    # Deduplicate branch counts per direction (not raw banner occurrences)
    active_dirs = tuple(expected_dirs) if expected_dirs else tuple(d for d in ("F", "B") if st_map[d] != "unknown")
    n_conv = sum(1 for d in active_dirs if st_map[d] == "converged")
    n_max = sum(1 for d in active_dirs if st_map[d] == "maxiter")
    if expected_dirs:
        irc_converged = all(st_map[d] == "converged" for d in expected_dirs)
        hit_maxiter = any(st_map[d] == "maxiter" for d in expected_dirs)
    else:
        irc_converged = (n_conv > 0) and (n_max == 0) and all(st_map[d] != "conflict" for d in active_dirs)
        hit_maxiter = n_max > 0
    return {
        "irc_converged": bool(irc_converged),
        "hit_maxiter": bool(hit_maxiter),
        "n_converged_branches": int(n_conv),
        "n_maxiter_branches": int(n_max),
        "branch_events": events,
        "f_status": f_st,
        "b_status": b_st,
        "f_converged": f_st == "converged",
        "b_converged": b_st == "converged",
        "f_hit_maxiter": f_st == "maxiter",
        "b_hit_maxiter": b_st == "maxiter",
    }


def parse_orca_opt_out(out_path):
    """Parse ORCA 6.1.1 Opt output for convergence status and exact gradient-call count."""
    p = Path(out_path)
    if not p.exists():
        return {"opt_converged": False, "opt_grad_calls": 0}
    text = p.read_text(encoding="utf-8", errors="replace")
    return {
        "opt_converged": ("THE OPTIMIZATION HAS CONVERGED" in text) and ("ORCA TERMINATED NORMALLY" in text),
        "opt_grad_calls": int(text.count("ORCA SCF GRADIENT CALCULATION")),
    }


def endpoint_diagnostics(candidate_pos, numbers, r_pos, p_pos, g_r, g_p, rmsd_thresh=0.25):
    """Compute all three per-atom RMSD diagnostics (fixed SO(3), perm+SO(3), perm+O(3)) against R and P."""
    g_c = bond_pairs(numbers, candidate_pos)
    comps_r = connected_components(len(numbers), g_r)
    comps_p = connected_components(len(numbers), g_p)
    fixed_so3 = [
        fragment_kabsch_rmsd(candidate_pos, r_pos, comps_r),
        fragment_kabsch_rmsd(candidate_pos, p_pos, comps_p),
    ]
    sym_so3 = [
        fragment_sym_kabsch_rmsd(candidate_pos, r_pos, numbers, g_r, comps_r, allow_reflection=False)[0],
        fragment_sym_kabsch_rmsd(candidate_pos, p_pos, numbers, g_p, comps_p, allow_reflection=False)[0],
    ]
    sym_o3 = [
        fragment_sym_kabsch_rmsd(candidate_pos, r_pos, numbers, g_r, comps_r, allow_reflection=True)[0],
        fragment_sym_kabsch_rmsd(candidate_pos, p_pos, numbers, g_p, comps_p, allow_reflection=True)[0],
    ]
    return {
        "fixed_so3": fixed_so3,
        "sym_so3": sym_so3,
        "sym_o3": sym_o3,
        "graph_matches": [g_c == g_r, g_c == g_p],
        "rmsd_thresh": float(rmsd_thresh),
    }


def endpoint_matches(
    candidate_pos, numbers, r_pos, p_pos, g_r, g_p, rmsd_thresh=0.25, allow_reflection=False, alignment_mode=None
):
    g_c = bond_pairs(numbers, candidate_pos)
    comps_r = connected_components(len(numbers), g_r)
    comps_p = connected_components(len(numbers), g_p)
    amode = alignment_mode if alignment_mode is not None else ("sym_o3" if allow_reflection else "sym_so3")
    d_r, _ = compute_endpoint_rmsd(candidate_pos, r_pos, numbers, g_r, comps_r, alignment_mode=amode)
    d_p, _ = compute_endpoint_rmsd(candidate_pos, p_pos, numbers, g_p, comps_p, alignment_mode=amode)
    ok_r = (g_c == g_r) and (d_r < rmsd_thresh)
    ok_p = (g_c == g_p) and (d_p < rmsd_thresh)
    valid = set()
    if ok_r:
        valid.add("R")
    if ok_p:
        valid.add("P")
    return [d_r, d_p], [g_c == g_r, g_c == g_p], valid


def parse_ts_imaginary_freqs(ts_out_path, imag_cutoff=-50.0):
    ts_text = Path(ts_out_path).read_text(errors="replace")
    if "VIBRATIONAL FREQUENCIES" not in ts_text:
        return False, [], []
    frequency_text = ts_text.rsplit("VIBRATIONAL FREQUENCIES", 1)[-1].split("NORMAL MODES", 1)[0]
    frequencies = [
        float(value)
        for value in re.findall(r"^\s*\d+:\s+(-?\d+(?:\.\d+)?)\s+cm\*\*-1", frequency_text, flags=re.MULTILINE)
    ]
    all_imag = [value for value in frequencies if value < -1e-6]
    sig_imag = [value for value in frequencies if value < imag_cutoff]
    converged = ("THE OPTIMIZATION HAS CONVERGED" in ts_text) and ("ORCA TERMINATED NORMALLY" in ts_text)
    return converged, all_imag, sig_imag


def run_orca_xtb_neb_ci(directory, charge, multiplicity, nprocs, orca, maxcore_line="", nimages=8, maxiter=150, timeout=1800):
    """Run ORCA 6.1.1 built-in ! XTB2 NEB-CI from reactant.xyz -> product.xyz to produce a neutral non-neural TS guess."""
    (directory / "xtb_neb.inp").write_text(
        f"! XTB2 NEB-CI\n"
        f"%pal nprocs {nprocs} end\n"
        f"{maxcore_line}"
        f"%neb\n"
        f"  NEB_End_XYZFile \"product.xyz\"\n"
        f"  NImages {int(nimages)}\n"
        f"  MaxIter {int(maxiter)}\n"
        f"end\n"
        f"* xyzfile {charge} {multiplicity} reactant.xyz\n"
    )
    output = directory / "xtb_neb.out"
    env = clean_orca_env(nprocs)
    start = time.time()
    with output.open("w", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            [orca, "xtb_neb.inp"],
            cwd=directory,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            terminate_process_group(proc)
            raise RuntimeError(f"xtb_neb timed out after {timeout}s")
    elapsed = time.time() - start
    # Locate climbing-image TS geometry written by ORCA 6.1.1
    for cand in (
        directory / "xtb_neb_NEB-CI_converged.xyz",
        directory / "xtb_neb_NEB-TS_converged.xyz",
        directory / "xtb_neb_TS.xyz",
    ):
        if cand.exists() and cand.stat().st_size > 0:
            return elapsed, read(cand).positions, cand.name
    # Fallback: pick highest-energy interior image from MEP trajectory if NEB reached MaxIter
    mep_trj = directory / "xtb_neb_MEP_trj.xyz"
    if mep_trj.exists() and mep_trj.stat().st_size > 0:
        frames = read(mep_trj, index=":")
        if len(frames) >= 3:
            interior = frames[1:-1]
            # Parse energies from XYZ comment line if available
            lines = mep_trj.read_text(errors="replace").splitlines()
            n_at = len(frames[0])
            energies = []
            for k in range(len(frames)):
                comment = lines[k * (n_at + 2) + 1] if (k * (n_at + 2) + 1) < len(lines) else ""
                m = re.search(r"(-?\d+\.\d+)", comment)
                energies.append(float(m.group(1)) if m else np.nan)
            int_e = energies[1:-1]
            best_i = int(np.nanargmax(int_e)) if any(np.isfinite(int_e)) else len(interior) // 2
            return elapsed, interior[best_i].positions, "xtb_neb_MEP_trj_maxE"
    raise RuntimeError(f"xtb_neb did not produce a TS guess: {output.read_text(errors='replace')[-1500:]}")


def compute_input_content_hash(numbers, start_r, start_p, start_ts):
    """Canonical 16-hex content digest over atomic numbers and initial R/P/TS geometries."""
    h = hashlib.sha256()
    h.update(np.asarray(numbers, dtype=np.int32).tobytes())
    for arr in (start_r, start_p, start_ts):
        h.update(np.round(np.asarray(arr, dtype=np.float64), 6).tobytes())
    return h.hexdigest()[:16]


def compute_config_fingerprint(
    rule_ver,
    mode,
    first_dir,
    alignment_mode,
    neg_scale,
    neg_persist,
    neg_deep_scale,
    neg_require_contracting,
    pos_rmsd_thresh,
    pos_persist,
    pos_use_core,
    pos_core_rmsd,
    pos_full_cap,
    opt_clean,
    opt_maxiter,
    irc_maxiter,
    method,
    charge=None,
    multiplicity=None,
    input_hash=None,
):
    payload_dict = {
        "rule_version": rule_ver,
        "mode": mode,
        "first_direction": first_dir,
        "alignment_mode": alignment_mode,
        "neg_scale": float(neg_scale),
        "neg_persist": int(neg_persist),
        "neg_deep_scale": float(neg_deep_scale),
        "neg_require_contracting": bool(neg_require_contracting),
        "pos_rmsd_thresh": float(pos_rmsd_thresh),
        "pos_persist": int(pos_persist),
        "pos_use_core": bool(pos_use_core),
        "pos_core_rmsd": float(pos_core_rmsd),
        "pos_full_cap": float(pos_full_cap),
        "opt_keyword": opt_clean or "Opt",
        "opt_maxiter": opt_maxiter,
        "irc_maxiter": int(irc_maxiter),
        "method": method,
    }
    if charge is not None:
        payload_dict["charge"] = int(charge)
    if multiplicity is not None:
        payload_dict["multiplicity"] = int(multiplicity)
    if input_hash is not None:
        payload_dict["input_hash"] = str(input_hash)
    cfg_payload = json.dumps(payload_dict, sort_keys=True)
    return hashlib.sha256(cfg_payload.encode("utf-8")).hexdigest()[:16]


def run_reaction_online_spec(
    sid,
    numbers,
    start_r,
    start_p,
    start_ts,
    work_root,
    nprocs,
    orca,
    charge=0,
    multiplicity=None,
    method="wB97x 6-31G(d) TightSCF",
    opt_keyword="TightOpt",
    opt_maxiter=None,
    maxcore=None,
    irc_maxiter=100,
    mode="l1_l2",
    alignment_mode="sym_o3",
    neg_scale=1.20,
    neg_persist=3,
    neg_require_contracting=True,
    neg_deep_scale=1.12,
    pos_rmsd_thresh=0.30,
    pos_persist=3,
    pos_use_core=True,
    pos_core_rmsd=0.22,
    pos_full_cap=0.80,
    first_direction="F",
    l3_walltime_s=0.0,
    propose_xtb_neb=False,
    fallback_archived_ts=False,
    prep_root=None,
    neb_nimages=8,
    neb_maxiter=150,
    poll_interval=1.0,
    timeout=7200,
):
    numbers = np.asarray(numbers, dtype=int)
    persist_dir = work_root / str(sid)
    persist_dir.mkdir(parents=True, exist_ok=True)
    # Run ORCA scratch on node-local /tmp when available to avoid shared-GPFS I/O errors & scratch bloat,
    # then sync lightweight scientific artifacts (*.inp, *.out, *.xyz, status.json; plus *.hess in prep mode) back.
    use_local_tmp = Path("/tmp").is_dir() and os.access("/tmp", os.W_OK)
    if use_local_tmp:
        directory = Path(f"/tmp/streamirc_{os.getpid()}_{sid}")
        if directory.exists():
            shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
    else:
        directory = persist_dir
    if multiplicity is None:
        multiplicity = 1 if (int(numbers.sum()) - int(charge)) % 2 == 0 else 2
    simple = method
    opt_clean = opt_keyword.strip() if opt_keyword else ""
    opt_kw = "" if opt_clean.lower() in ("", "opt") else f"{opt_clean} "
    geom_opt_block = f"%geom MaxIter {int(opt_maxiter)} end\n" if opt_maxiter else ""
    geom_ts_block = (
        f"%geom Calc_Hess true MaxIter {int(opt_maxiter)} end\n"
        if opt_maxiter
        else "%geom Calc_Hess true end\n"
    )
    maxcore_line = f"%maxcore {int(maxcore)}\n" if maxcore else ""
    rule_ver = "v4_per_atom"
    first_dir = "B" if str(first_direction).upper() == "B" else "F"
    input_content_hash = compute_input_content_hash(numbers, start_r, start_p, start_ts)
    config_fingerprint = compute_config_fingerprint(
        rule_ver=rule_ver,
        mode=mode,
        first_dir=first_dir,
        alignment_mode=alignment_mode,
        neg_scale=neg_scale,
        neg_persist=neg_persist,
        neg_deep_scale=neg_deep_scale,
        neg_require_contracting=neg_require_contracting,
        pos_rmsd_thresh=pos_rmsd_thresh,
        pos_persist=pos_persist,
        pos_use_core=pos_use_core,
        pos_core_rmsd=pos_core_rmsd,
        pos_full_cap=pos_full_cap,
        opt_clean=opt_clean,
        opt_maxiter=opt_maxiter,
        irc_maxiter=irc_maxiter,
        method=simple,
        charge=charge,
        multiplicity=multiplicity,
        input_hash=input_content_hash,
    )
    meta_common = {
        "sid": sid,
        "natoms": int(len(numbers)),
        "n_heavy": int((numbers > 1).sum()),
        "charge": int(charge),
        "mult": int(multiplicity),
        "mode": mode,
        "alignment_mode": alignment_mode,
        "rule_version": rule_ver,
        "rmsd_normalization": "per_atom",
        "config_fingerprint": config_fingerprint,
        "first_direction": first_dir,
        "neg_scale": float(neg_scale),
        "neg_persist": int(neg_persist),
        "neg_deep_scale": float(neg_deep_scale),
        "neg_require_contracting": bool(neg_require_contracting),
        "pos_rmsd_thresh": float(pos_rmsd_thresh),
        "pos_persist": int(pos_persist),
        "pos_use_core": bool(pos_use_core),
        "pos_core_rmsd": float(pos_core_rmsd),
        "pos_full_cap": float(pos_full_cap),
        "opt_keyword": opt_clean or "Opt",
        "opt_maxiter": opt_maxiter,
        "irc_maxiter": int(irc_maxiter),
        "method": simple,
    }

    def _sync_and_cleanup():
        if not use_local_tmp:
            return
        keep_suffixes = (".inp", ".out", ".xyz", ".json") + ((".hess",) if mode == "prep" else ())
        sync_ok = False
        try:
            items = [it for it in directory.iterdir() if it.is_file() and it.name.endswith(keep_suffixes)]
            # Always publish status.json LAST so downstream readers never observe partial artifact sets
            non_status = [it for it in items if it.name != "status.json"]
            status_items = [it for it in items if it.name == "status.json"]
            for item in non_status + status_items:
                dst = persist_dir / item.name
                tmp_dst = persist_dir / f".{item.name}.tmp.{os.getpid()}"
                shutil.copy2(item, tmp_dst)
                os.replace(tmp_dst, dst)
            sync_ok = True
        finally:
            if sync_ok:
                shutil.rmtree(directory, ignore_errors=True)

    for label, geometry in (("reactant", start_r), ("product", start_p), ("ts", start_ts)):
        write_xyz(directory / f"{label}_start.xyz", numbers, geometry)

    stages = {}
    side_meta = {}
    proposal_source = "archived_ts"
    try:
        prep_dir = (Path(prep_root) / str(sid)) if prep_root else None
        if prep_dir is not None and (prep_dir / "status.json").exists():
            prep_st = json.loads((prep_dir / "status.json").read_text())
            if prep_st.get("status") != "prep_complete":
                raise RuntimeError(f"Shared prep not complete for {sid}: {prep_st.get('status')}")
            if prep_st.get("charge") is not None and int(prep_st["charge"]) != int(charge):
                raise RuntimeError(f"Shared prep charge mismatch for {sid}: {prep_st['charge']} vs {charge}")
            if prep_st.get("mult") is not None and int(prep_st["mult"]) != int(multiplicity):
                raise RuntimeError(f"Shared prep multiplicity mismatch for {sid}: {prep_st['mult']} vs {multiplicity}")
            if prep_st.get("method") is not None and str(prep_st["method"]).strip() != str(simple).strip():
                raise RuntimeError(f"Shared prep method mismatch for {sid}: {prep_st['method']} vs {simple}")
            for fn in ("reactant.xyz", "product.xyz", "ts.xyz", "ts.hess", "ts.out"):
                shutil.copyfile(prep_dir / fn, directory / fn)
            for k, v in prep_st.get("stages", {}).items():
                stages[k] = float(v)
            imaginary = list(prep_st.get("imaginary_frequencies_cm-1", []))
            proposal_source = prep_st.get("proposal_source", "shared_prep")
        else:
            (directory / "reactant.inp").write_text(
                f"! {simple} {opt_kw}Opt\n%pal nprocs {nprocs} end\n{maxcore_line}{geom_opt_block}* xyzfile {charge} {multiplicity} reactant_start.xyz\n"
            )
            (directory / "product.inp").write_text(
                f"! {simple} {opt_kw}Opt\n%pal nprocs {nprocs} end\n{maxcore_line}{geom_opt_block}* xyzfile {charge} {multiplicity} product_start.xyz\n"
            )
            for stage in ("reactant", "product"):
                stages[f"{stage}_walltime_s"] = run_orca_blocking(directory, stage, nprocs, orca, timeout=timeout)

            ts_guess_xyz = "ts_start.xyz"
            if propose_xtb_neb:
                try:
                    neb_s, neb_ts_pos, neb_src = run_orca_xtb_neb_ci(
                        directory, charge, multiplicity, nprocs, orca,
                        maxcore_line=maxcore_line, nimages=neb_nimages, maxiter=neb_maxiter, timeout=min(timeout, 1800),
                    )
                    stages["xtb_neb_walltime_s"] = neb_s
                    write_xyz(directory / "ts_neb_guess.xyz", numbers, neb_ts_pos)
                    ts_guess_xyz = "ts_neb_guess.xyz"
                    proposal_source = f"xtb2_neb_ci:{neb_src}"
                except Exception as neb_exc:
                    if not fallback_archived_ts:
                        raise RuntimeError(f"XTB2 NEB-CI failed: {neb_exc}") from neb_exc
                    side_meta["xtb_neb_error"] = str(neb_exc)[:400]
                    proposal_source = "archived_ts_fallback_neb_fail"

            (directory / "ts.inp").write_text(
                f"! {simple} {opt_kw}OptTS Freq\n%pal nprocs {nprocs} end\n{maxcore_line}{geom_ts_block}* xyzfile {charge} {multiplicity} {ts_guess_xyz}\n"
            )
            ts_ok = False
            try:
                stages["ts_walltime_s"] = run_orca_blocking(directory, "ts", nprocs, orca, timeout=timeout)
                conv, imaginary, sig_imag = parse_ts_imaginary_freqs(directory / "ts.out", imag_cutoff=-50.0)
                ts_ok = conv and len(sig_imag) == 1
            except Exception as ts_exc:
                imaginary, sig_imag = [], []
                if not (propose_xtb_neb and fallback_archived_ts and ts_guess_xyz != "ts_start.xyz"):
                    raise

            if not ts_ok and propose_xtb_neb and fallback_archived_ts and ts_guess_xyz != "ts_start.xyz":
                # Fallback to archived TS geometry for difficult complexes (e.g. MOBH35), provenance logged
                stages["ts_neb_attempt_walltime_s"] = stages.pop("ts_walltime_s", 0.0)
                (directory / "ts.inp").write_text(
                    f"! {simple} {opt_kw}OptTS Freq\n%pal nprocs {nprocs} end\n{maxcore_line}{geom_ts_block}* xyzfile {charge} {multiplicity} ts_start.xyz\n"
                )
                stages["ts_walltime_s"] = run_orca_blocking(directory, "ts", nprocs, orca, timeout=timeout)
                conv, imaginary, sig_imag = parse_ts_imaginary_freqs(directory / "ts.out", imag_cutoff=-50.0)
                ts_ok = conv and len(sig_imag) == 1
                proposal_source = "archived_ts_fallback_optts_fail"

            if not ts_ok:
                raise RuntimeError(f"DFT TS validation failed ({proposal_source}): imaginary={imaginary}")

            if mode == "prep":
                result = {
                    **meta_common,
                    "status": "prep_complete",
                    "proposal_source": proposal_source,
                    "ts_converged": True,
                    "imaginary_frequencies_cm-1": imaginary,
                    "stages": stages,
                    "total_walltime_s": sum(v for v in stages.values() if isinstance(v, (int, float))),
                }
                _write_json_atomic(directory / "status.json", result)
                return result

        meta_common["proposal_source"] = proposal_source

        r_pos = read(directory / "reactant.xyz").positions
        p_pos = read(directory / "product.xyz").positions
        g_r = bond_pairs(numbers, r_pos)
        g_p = bond_pairs(numbers, p_pos)

        shutil.copyfile(directory / "ts.xyz", directory / "irc_start.xyz")

        if mode == "native":
            (directory / "irc.inp").write_text(
                f"! {simple} IRC\n%pal nprocs {nprocs} end\n{maxcore_line}"
                f"%irc Direction both MaxIter {irc_maxiter} InitHess read Hess_Filename \"ts.hess\" end\n"
                f"* xyzfile {charge} {multiplicity} irc_start.xyz\n"
            )
            stages["irc_walltime_s"] = run_orca_blocking(directory, "irc", nprocs, orca, timeout=timeout)
            irc_info = parse_orca_irc_out(directory / "irc.out")
            for direction in ("F", "B"):
                trj_frames, _ = parse_complete_xyz_frames(directory / f"irc_IRC_{direction}_trj.xyz", len(numbers))
                final_xyz = directory / f"irc_IRC_{direction}.xyz"
                if not final_xyz.exists():
                    raise RuntimeError(f"Missing IRC final geometry: {final_xyz.name}")
                opt_stage = f"irc_{direction.lower()}_opt"
                shutil.copyfile(final_xyz, directory / f"{opt_stage}_start.xyz")
                (directory / f"{opt_stage}.inp").write_text(
                    f"! {simple} {opt_kw}Opt\n%pal nprocs {nprocs} end\n{maxcore_line}{geom_opt_block}* xyzfile {charge} {multiplicity} {opt_stage}_start.xyz\n"
                )
                stages[f"{opt_stage}_walltime_s"] = run_orca_blocking(directory, opt_stage, nprocs, orca, timeout=timeout)
                opt_info = parse_orca_opt_out(directory / f"{opt_stage}.out")
                side_meta[direction] = {
                    "decision": "completed",
                    "frames_executed": len(trj_frames),
                    "frames_written": len(trj_frames),
                    "irc_converged": bool(irc_info["f_converged"] if direction == "F" else irc_info["b_converged"]),
                    "hit_maxiter": bool(irc_info["f_hit_maxiter"] if direction == "F" else irc_info["b_hit_maxiter"]),
                    "irc_n_converged_branches": int(irc_info["n_converged_branches"]),
                    "opt_converged": opt_info["opt_converged"],
                    "opt_grad_calls": opt_info["opt_grad_calls"],
                }
            f_min_pos = read(directory / "irc_f_opt.xyz").positions
            b_min_pos = read(directory / "irc_b_opt.xyz").positions
            f_dist, f_gmatch, f_valid = endpoint_matches(f_min_pos, numbers, r_pos, p_pos, g_r, g_p, alignment_mode=alignment_mode)
            b_dist, b_gmatch, b_valid = endpoint_matches(b_min_pos, numbers, r_pos, p_pos, g_r, g_p, alignment_mode=alignment_mode)
            side_meta["F"]["opt_dist"] = f_dist
            side_meta["F"]["opt_diag"] = endpoint_diagnostics(f_min_pos, numbers, r_pos, p_pos, g_r, g_p)
            side_meta["F"]["opt_valid_endpoints"] = sorted(f_valid)
            side_meta["B"]["opt_dist"] = b_dist
            side_meta["B"]["opt_diag"] = endpoint_diagnostics(b_min_pos, numbers, r_pos, p_pos, g_r, g_p)
            side_meta["B"]["opt_valid_endpoints"] = sorted(b_valid)
        else:
            # Layer 3 scheduling overhead (included honestly in stages & total_walltime_s when provided)
            if l3_walltime_s and l3_walltime_s > 0:
                stages["l3_scheduler_walltime_s"] = float(l3_walltime_s)

            second_dir = "B" if first_dir == "F" else "F"
            dir_kw = {"F": "forward", "B": "backward"}
            side_results = {}
            already_ep = None

            for order_idx, d in enumerate((first_dir, second_dir)):
                stage_irc = f"irc_{d.lower()}"
                stage_opt = f"irc_{d.lower()}_opt"
                (directory / f"{stage_irc}.inp").write_text(
                    f"! {simple} IRC\n%pal nprocs {nprocs} end\n{maxcore_line}"
                    f"%irc Direction {dir_kw[d]} MaxIter {irc_maxiter} InitHess read Hess_Filename \"ts.hess\" end\n"
                    f"* xyzfile {charge} {multiplicity} irc_start.xyz\n"
                )
                s_res = run_orca_irc_monitored(
                    directory=directory, stage=stage_irc, direction=d, nprocs=nprocs, orca=orca,
                    numbers=numbers, r_pos=r_pos, p_pos=p_pos, g_r=g_r, g_p=g_p,
                    mode=mode, alignment_mode=alignment_mode, neg_scale=neg_scale, neg_persist=neg_persist,
                    neg_require_contracting=neg_require_contracting, neg_deep_scale=neg_deep_scale,
                    pos_rmsd_thresh=pos_rmsd_thresh, pos_persist=pos_persist,
                    pos_use_core=pos_use_core, pos_core_rmsd=pos_core_rmsd, pos_full_cap=pos_full_cap,
                    already_certified_endpoint=already_ep, poll_interval=poll_interval, timeout=timeout,
                )
                stages[f"{stage_irc}_walltime_s"] = s_res["walltime_s"]
                side_meta[d] = {k: v for k, v in s_res.items() if k != "handoff_pos"}

                if s_res["decision"] == "abort_neg":
                    result = {
                        **meta_common, "status": "early_aborted",
                        "ts_converged": True, "imaginary_frequencies_cm-1": imaginary,
                        "early_abort": True, "abort_side": d, "abort_reason": s_res["reason"],
                        "irc_channel_certified": False, "side_meta": side_meta,
                        "stages": stages, "total_walltime_s": sum(stages.values()),
                    }
                    (directory / "status.json").write_text(json.dumps(result, indent=2) + "\n")
                    return result

                write_xyz(directory / f"{stage_opt}_start.xyz", numbers, s_res["handoff_pos"])
                (directory / f"{stage_opt}.inp").write_text(
                    f"! {simple} {opt_kw}Opt\n%pal nprocs {nprocs} end\n{maxcore_line}{geom_opt_block}* xyzfile {charge} {multiplicity} {stage_opt}_start.xyz\n"
                )

                # Explicit 4-path post-handoff Opt handling (C01):
                #   Path A: Opt converges & matches predicted endpoint -> accept.
                #   Path B: Transient MPI/crash error -> 1 bounded retry (walltime honestly included in stages).
                #   Path C: Handoff Opt fails to converge OR misses predicted basin -> transparent full DFT-IRC + Opt fallback.
                #   Path D: Full IRC / fallback Opt fails -> explicit failed status (never silently skip side 2).
                opt_ok = False
                opt_err = None
                opt_retry_count = 0
                opt_t0 = time.time()
                try:
                    stages[f"{stage_opt}_walltime_s"] = run_orca_blocking(directory, stage_opt, nprocs, orca, timeout=timeout)
                    opt_ok = True
                except Exception as exc1:
                    first_opt_elapsed = time.time() - opt_t0
                    stages[f"{stage_opt}_walltime_s"] = first_opt_elapsed
                    opt_err = str(exc1)
                    # Bounded single retry for transient MPI/crash errors (not MaxIter non-convergence)
                    if "did not converge" not in opt_err:
                        opt_retry_count = 1
                        for stale in directory.glob(f"{stage_opt}.*"):
                            if stale.name not in (f"{stage_opt}.inp", f"{stage_opt}_start.xyz"):
                                try:
                                    stale.unlink()
                                except OSError:
                                    pass
                        retry_t0 = time.time()
                        try:
                            stages[f"{stage_opt}_retry_walltime_s"] = run_orca_blocking(directory, stage_opt, nprocs, orca, timeout=timeout)
                            opt_ok = True
                            opt_err = None
                        except Exception as exc2:
                            stages[f"{stage_opt}_retry_walltime_s"] = time.time() - retry_t0
                            opt_err = str(exc2)

                side_meta[d]["opt_retry_count"] = opt_retry_count
                opt_info = parse_orca_opt_out(directory / f"{stage_opt}.out")
                side_meta[d]["opt_grad_calls"] = opt_info["opt_grad_calls"]
                opt_xyz_path = directory / f"{stage_opt}.xyz"
                min_pos = None
                opt_xyz_valid = False
                if opt_ok and opt_xyz_path.exists():
                    try:
                        _opt_atoms = read(opt_xyz_path)
                        if (
                            len(_opt_atoms) == len(numbers)
                            and np.array_equal(_opt_atoms.numbers, numbers)
                            and np.all(np.isfinite(_opt_atoms.positions))
                        ):
                            min_pos = _opt_atoms.positions
                            opt_xyz_valid = True
                        else:
                            opt_err = opt_err or "opt_xyz_schema_or_nonfinite_error"
                    except Exception as _read_exc:
                        opt_err = opt_err or f"opt_xyz_read_error: {_read_exc}"
                elif opt_ok:
                    opt_err = opt_err or "opt_xyz_missing"

                side_meta[d]["opt_xyz_valid"] = opt_xyz_valid
                side_meta[d]["opt_converged"] = bool(opt_ok and opt_info["opt_converged"] and opt_xyz_valid)
                if opt_xyz_valid:
                    s_dist, s_gmatch, s_valid = endpoint_matches(min_pos, numbers, r_pos, p_pos, g_r, g_p, alignment_mode=alignment_mode)
                    side_meta[d]["opt_dist"] = s_dist
                    side_meta[d]["opt_diag"] = endpoint_diagnostics(min_pos, numbers, r_pos, p_pos, g_r, g_p)
                    side_meta[d]["opt_valid_endpoints"] = sorted(s_valid)
                    side_results[d] = (s_dist, s_gmatch, s_valid)
                else:
                    side_meta[d]["opt_error"] = (opt_err or "opt_failed")[:1200]
                    s_dist, s_gmatch, s_valid = [np.inf, np.inf], [False, False], set()
                    side_meta[d]["opt_valid_endpoints"] = []
                    side_results[d] = (s_dist, s_gmatch, s_valid)

                # Trigger transparent full DFT-IRC fallback whenever early handoff Opt either:
                #   (1) failed / did not converge, OR
                #   (2) converged to a basin other than its predicted endpoint.
                need_handoff_fb = s_res["decision"] == "handoff_pos" and (
                    (not side_meta[d]["opt_converged"])
                    or (not s_valid)
                    or (s_res.get("pred_endpoint") and s_res["pred_endpoint"] not in s_valid)
                )
                if need_handoff_fb:
                    fb_reason = (
                        "opt_non_converged" if (opt_err and "did not converge" in opt_err)
                        else ("opt_error" if not side_meta[d]["opt_converged"] else "endpoint_mismatch")
                    )
                    fb_irc = f"irc_{d.lower()}_fb"
                    fb_opt = f"irc_{d.lower()}_fb_opt"
                    (directory / f"{fb_irc}.inp").write_text(
                        f"! {simple} IRC\n%pal nprocs {nprocs} end\n{maxcore_line}"
                        f"%irc Direction {dir_kw[d]} MaxIter {irc_maxiter} InitHess read Hess_Filename \"ts.hess\" end\n"
                        f"* xyzfile {charge} {multiplicity} irc_start.xyz\n"
                    )
                    stages[f"{fb_irc}_walltime_s"] = run_orca_blocking(directory, fb_irc, nprocs, orca, timeout=timeout)
                    fb_trj_frames, _ = parse_complete_xyz_frames(directory / f"{fb_irc}_IRC_{d}_trj.xyz", len(numbers))
                    fb_irc_info = parse_orca_irc_out(directory / f"{fb_irc}.out")
                    fb_final_xyz = directory / f"{fb_irc}_IRC_{d}.xyz"
                    if not fb_final_xyz.exists():
                        if not fb_trj_frames:
                            raise RuntimeError(f"Fallback IRC missing final geometry for {d}")
                        write_xyz(directory / f"{fb_opt}_start.xyz", numbers, fb_trj_frames[-1])
                    else:
                        shutil.copyfile(fb_final_xyz, directory / f"{fb_opt}_start.xyz")
                    (directory / f"{fb_opt}.inp").write_text(
                        f"! {simple} {opt_kw}Opt\n%pal nprocs {nprocs} end\n{maxcore_line}{geom_opt_block}* xyzfile {charge} {multiplicity} {fb_opt}_start.xyz\n"
                    )
                    fb_opt_t0 = time.time()
                    try:
                        stages[f"{fb_opt}_walltime_s"] = run_orca_blocking(directory, fb_opt, nprocs, orca, timeout=timeout)
                    except Exception as fb_exc1:
                        stages[f"{fb_opt}_walltime_s"] = time.time() - fb_opt_t0
                        if "did not converge" in str(fb_exc1):
                            raise
                        # Single bounded retry on transient MPI crash during fallback Opt
                        for stale in directory.glob(f"{fb_opt}.*"):
                            if stale.name not in (f"{fb_opt}.inp", f"{fb_opt}_start.xyz"):
                                try:
                                    stale.unlink()
                                except OSError:
                                    pass
                        stages[f"{fb_opt}_retry_walltime_s"] = run_orca_blocking(directory, fb_opt, nprocs, orca, timeout=timeout)
                    fb_opt_info = parse_orca_opt_out(directory / f"{fb_opt}.out")
                    min_pos = read(directory / f"{fb_opt}.xyz").positions
                    s_dist, s_gmatch, s_valid = endpoint_matches(min_pos, numbers, r_pos, p_pos, g_r, g_p, alignment_mode=alignment_mode)
                    side_meta[d]["handoff_fallback_triggered"] = True
                    side_meta[d]["handoff_fallback_reason"] = fb_reason
                    side_meta[d]["fallback_frames_executed"] = len(fb_trj_frames)
                    side_meta[d]["fallback_frames_written"] = len(fb_trj_frames)
                    side_meta[d]["fallback_irc_converged"] = fb_irc_info["irc_converged"]
                    side_meta[d]["fallback_hit_maxiter"] = fb_irc_info["hit_maxiter"]
                    side_meta[d]["fallback_opt_converged"] = fb_opt_info["opt_converged"]
                    side_meta[d]["fallback_opt_grad_calls"] = fb_opt_info["opt_grad_calls"]
                    side_meta[d]["handoff_opt_dist_before_fb"] = side_meta[d].get("opt_dist")
                    side_meta[d]["opt_converged"] = fb_opt_info["opt_converged"]
                    side_meta[d]["opt_dist"] = s_dist
                    side_meta[d]["opt_diag"] = endpoint_diagnostics(min_pos, numbers, r_pos, p_pos, g_r, g_p)
                    side_meta[d]["opt_valid_endpoints"] = sorted(s_valid)
                    side_results[d] = (s_dist, s_gmatch, s_valid)
                elif not side_meta[d]["opt_converged"]:
                    # Non-handoff (full IRC) Opt failed -> explicit failed status (never silently skip side 2)
                    raise RuntimeError(f"{stage_opt} failed after full IRC: {opt_err}")

                # Skip second side ONLY if first side's converged DFT minimum matches NEITHER R nor P
                if mode in ("l1", "l1_l2") and order_idx == 0 and side_meta[d]["opt_converged"] and not s_valid:
                    result = {
                        **meta_common, "status": "early_aborted",
                        "ts_converged": True, "imaginary_frequencies_cm-1": imaginary,
                        "early_abort": True, "abort_side": f"{d}_opt", "abort_reason": f"{d.lower()}_opt_endpoint_mismatch",
                        "irc_channel_certified": False, "side_meta": side_meta,
                        "stages": stages, "total_walltime_s": sum(stages.values()),
                    }
                    (directory / "status.json").write_text(json.dumps(result, indent=2) + "\n")
                    return result
                if order_idx == 0:
                    already_ep = next(iter(s_valid)) if len(s_valid) == 1 else None

            f_dist, f_gmatch, f_valid = side_results["F"]
            b_dist, b_gmatch, b_valid = side_results["B"]

        # Strict 1-to-1 channel certification (exact match to orca_reference.py)
        forward = [f_dist[0], b_dist[1]]
        swapped = [f_dist[1], b_dist[0]]
        forward_graphs = [f_gmatch[0], b_gmatch[1]]
        swapped_graphs = [f_gmatch[1], b_gmatch[0]]
        forward_valid = max(forward) < 0.25 and all(forward_graphs)
        swapped_valid = max(swapped) < 0.25 and all(swapped_graphs)
        use_forward = (
            (forward_valid and max(forward) <= max(swapped))
            or (forward_valid and not swapped_valid)
            or (not swapped_valid and max(forward) <= max(swapped))
        )
        chosen = forward if use_forward else swapped
        graphs = forward_graphs if use_forward else swapped_graphs

        result = {
            **meta_common, "status": "complete",
            "ts_converged": True, "imaginary_frequencies_cm-1": imaginary,
            "irc_endpoint_rmsd": chosen, "irc_graph_matches": graphs,
            "irc_channel_certified": bool(max(chosen) < 0.25 and all(graphs)),
            "early_abort": False, "side_meta": side_meta,
            "stages": stages, "total_walltime_s": sum(stages.values()),
        }
    except Exception as exc:
        result = {
            **meta_common, "status": "failed",
            "error": str(exc), "side_meta": side_meta, "stages": stages,
        }
        _write_json_atomic(directory / "status.json", result)
        return result
    finally:
        if "result" in locals():
            _write_json_atomic(directory / "status.json", result)
        _sync_and_cleanup()
    return result


def run_reaction_online(frame, sid, work_root, nprocs, orca, **kwargs):
    from prepare_pilot import load_reaction
    reaction = load_reaction(frame, sid)
    if reaction is None:
        raise ValueError(f"Reaction {sid} has fewer than 10 frames")
    numbers = reaction["numbers"]
    positions = reaction["positions"]
    start_ts = positions[int(np.argmax(reaction["energies"]))]
    return run_reaction_online_spec(
        sid=sid,
        numbers=numbers,
        start_r=positions[0],
        start_p=positions[-1],
        start_ts=start_ts,
        work_root=work_root,
        nprocs=nprocs,
        orca=orca,
        **kwargs,
    )


def run_reaction_from_manifest_row(row, work_root, nprocs, orca, use_manifest_method=True, **kwargs):
    r_atoms = read(row["r_xyz"])
    p_atoms = read(row["p_xyz"])
    ts_atoms = read(row["ts_xyz"])
    numbers = r_atoms.get_atomic_numbers()
    if not (np.array_equal(numbers, p_atoms.get_atomic_numbers()) and np.array_equal(numbers, ts_atoms.get_atomic_numbers())):
        raise ValueError(f"Atom-order/element mismatch across R/P/TS inputs for {row['rxn_id']}")
    charge = int(row["charge"]) if "charge" in row and pd.notna(row["charge"]) else 0
    mult = int(row["mult"]) if "mult" in row and pd.notna(row["mult"]) else None
    kw = dict(kwargs)
    if use_manifest_method:
        if "dft_method" in row and pd.notna(row["dft_method"]) and str(row["dft_method"]).strip():
            kw["method"] = str(row["dft_method"]).strip()
        if "opt_keyword" in row and pd.notna(row["opt_keyword"]) and str(row["opt_keyword"]).strip():
            kw["opt_keyword"] = str(row["opt_keyword"]).strip()
    return run_reaction_online_spec(
        sid=str(row["rxn_id"]),
        numbers=numbers,
        start_r=r_atoms.positions,
        start_p=p_atoms.positions,
        start_ts=ts_atoms.positions,
        work_root=work_root,
        nprocs=nprocs,
        orca=orca,
        charge=charge,
        multiplicity=mult,
        **kw,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sids", nargs="*", type=int)
    parser.add_argument("--from-csv")
    parser.add_argument("--from-manifest", help="CSV with columns rxn_id,r_xyz,p_xyz,ts_xyz[,charge,mult]")
    parser.add_argument("--rxn-id", help="Optional single rxn_id filter when using --from-manifest")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--slice", help="Optional start:end slice of reactions")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--nprocs", type=int, default=4)
    parser.add_argument("--method", default="wB97x 6-31G(d) TightSCF")
    parser.add_argument("--opt-keyword", default="TightOpt", help="e.g. 'TightOpt' or '' for standard Opt on large flexible molecules")
    parser.add_argument("--opt-maxiter", type=int, default=None, help="Optional %%geom MaxIter N for Opt/OptTS")
    parser.add_argument("--maxcore", type=int, default=None)
    parser.add_argument("--irc-maxiter", type=int, default=100)
    parser.add_argument("--mode", choices=["prep", "native", "no_rules", "l1", "l2_only", "l1_l2"], default="l1_l2")
    parser.add_argument("--alignment-mode", choices=["sym_o3", "sym_so3", "fixed_so3"], default="sym_so3")
    parser.add_argument("--propose-xtb-neb", action="store_true", help="Generate TS guess via ORCA ! XTB2 NEB-CI before target DFT OptTS+Freq")
    parser.add_argument("--fallback-archived-ts", action="store_true", help="Fallback to archived ts.xyz if XTB2 NEB-CI -> OptTS fails")
    parser.add_argument("--prep-root", help="Optional directory containing completed --mode prep runs to share identical TS/Hessian")
    parser.add_argument("--neb-nimages", type=int, default=8)
    parser.add_argument("--neb-maxiter", type=int, default=150)
    parser.add_argument("--override-manifest-method", action="store_true", help="Force CLI --method/--opt-keyword over manifest columns")
    parser.add_argument("--neg-scale", type=float, default=1.20)
    parser.add_argument("--neg-persist", type=int, default=3)
    parser.add_argument("--neg-deep-scale", type=float, default=1.12)
    parser.add_argument("--no-neg-require-contracting", action="store_true")
    parser.add_argument("--pos-rmsd", type=float, default=0.30)
    parser.add_argument("--pos-persist", type=int, default=3)
    parser.add_argument("--no-pos-use-core", action="store_true")
    parser.add_argument("--pos-core-rmsd", type=float, default=0.22)
    parser.add_argument("--pos-full-cap", type=float, default=0.80)
    parser.add_argument("--first-direction", choices=["F", "B"], default="F", help="Default first IRC direction (overridden by --direction-map)")
    parser.add_argument("--direction-map", help="Optional JSON mapping sid (or cohort:sid) -> {first_dir, mace_walltime_s}")
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--data", default=os.environ.get("STREAMIRC_DATA_PARQUET", "data/transition1x/train0.parquet"))
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--orca", default=os.environ.get("ORCA_BIN", shutil.which("orca") or "orca"))
    args = parser.parse_args()

    work_root = Path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    summary = Path(args.summary)
    summary.parent.mkdir(parents=True, exist_ok=True)

    dir_lookup = {}
    if args.direction_map:
        raw_map = json.loads(Path(args.direction_map).read_text())
        for k, v in raw_map.items():
            sid_key = str(v.get("sid", k.split(":")[-1])) if isinstance(v, dict) else str(k)
            dir_lookup[sid_key] = v if isinstance(v, dict) else {"first_dir": str(v), "mace_walltime_s": 0.0}

    def kwargs_for_sid(sid_val):
        kw = dict(run_kwargs)
        entry = dir_lookup.get(str(sid_val))
        if entry:
            kw["first_direction"] = entry.get("first_dir", args.first_direction)
            kw["l3_walltime_s"] = float(entry.get("mace_walltime_s", 0.0))
        else:
            kw["first_direction"] = args.first_direction
            kw["l3_walltime_s"] = 0.0
        return kw

    run_kwargs = dict(
        method=args.method,
        opt_keyword=args.opt_keyword,
        opt_maxiter=args.opt_maxiter,
        maxcore=args.maxcore,
        irc_maxiter=args.irc_maxiter,
        mode=args.mode,
        alignment_mode=args.alignment_mode,
        neg_scale=args.neg_scale,
        neg_persist=args.neg_persist,
        neg_require_contracting=not args.no_neg_require_contracting,
        neg_deep_scale=args.neg_deep_scale,
        pos_rmsd_thresh=args.pos_rmsd,
        pos_persist=args.pos_persist,
        pos_use_core=not args.no_pos_use_core,
        pos_core_rmsd=args.pos_core_rmsd,
        pos_full_cap=args.pos_full_cap,
        propose_xtb_neb=args.propose_xtb_neb,
        fallback_archived_ts=args.fallback_archived_ts,
        prep_root=args.prep_root,
        neb_nimages=args.neb_nimages,
        neb_maxiter=args.neb_maxiter,
        poll_interval=args.poll_interval,
        timeout=args.timeout,
    )

    if args.from_manifest:
        manifest = pd.read_csv(args.from_manifest)
        if args.rxn_id:
            manifest = manifest[manifest["rxn_id"].astype(str) == str(args.rxn_id)]
        if args.slice:
            start_s, end_s = args.slice.split(":")
            manifest = manifest.iloc[int(start_s) if start_s else None : int(end_s) if end_s else None]
        if args.limit:
            manifest = manifest.iloc[:args.limit]
        pending_rows = []
        for _, row in manifest.iterrows():
            rid = str(row["rxn_id"])
            status_path = work_root / rid / "status.json"
            if status_path.exists():
                prev_st = json.loads(status_path.read_text())
                kw_row = kwargs_for_sid(rid)
                req_dir = kw_row.get("first_direction", args.first_direction)
                row_method = str(row["dft_method"]).strip() if (not args.override_manifest_method and "dft_method" in row and pd.notna(row["dft_method"]) and str(row["dft_method"]).strip()) else args.method
                row_opt_kw = str(row["opt_keyword"]).strip() if (not args.override_manifest_method and "opt_keyword" in row and pd.notna(row["opt_keyword"]) and str(row["opt_keyword"]).strip()) else (args.opt_keyword or "")
                row_r = read(row["r_xyz"])
                row_p = read(row["p_xyz"])
                row_ts = read(row["ts_xyz"])
                row_nums = row_r.get_atomic_numbers()
                row_charge = int(row["charge"]) if "charge" in row and pd.notna(row["charge"]) else 0
                row_mult = int(row["mult"]) if "mult" in row and pd.notna(row["mult"]) else (1 if (int(row_nums.sum()) - row_charge) % 2 == 0 else 2)
                row_inp_hash = compute_input_content_hash(row_nums, row_r.positions, row_p.positions, row_ts.positions)
                exp_fp = compute_config_fingerprint(
                    rule_ver="v4_per_atom",
                    mode=args.mode,
                    first_dir="B" if str(req_dir).upper() == "B" else "F",
                    alignment_mode=args.alignment_mode,
                    neg_scale=args.neg_scale,
                    neg_persist=args.neg_persist,
                    neg_deep_scale=args.neg_deep_scale,
                    neg_require_contracting=not args.no_neg_require_contracting,
                    pos_rmsd_thresh=args.pos_rmsd,
                    pos_persist=args.pos_persist,
                    pos_use_core=not args.no_pos_use_core,
                    pos_core_rmsd=args.pos_core_rmsd,
                    pos_full_cap=args.pos_full_cap,
                    opt_clean=row_opt_kw,
                    opt_maxiter=args.opt_maxiter,
                    irc_maxiter=args.irc_maxiter,
                    method=row_method,
                    charge=row_charge,
                    multiplicity=row_mult,
                    input_hash=row_inp_hash,
                )
                if (
                    prev_st.get("status") in ("complete", "early_aborted", "prep_complete")
                    and prev_st.get("config_fingerprint") == exp_fp
                ):
                    continue
            pending_rows.append(row.to_dict())

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool, summary.open("a", encoding="utf-8") as handle:
            futures = {
                pool.submit(
                    run_reaction_from_manifest_row,
                    row, work_root, args.nprocs, args.orca,
                    use_manifest_method=not args.override_manifest_method,
                    **kwargs_for_sid(row["rxn_id"]),
                ): row["rxn_id"]
                for row in pending_rows
            }
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                handle.write(json.dumps(result) + "\n")
                handle.flush()
                print(
                    f"sid={result['sid']} natoms={result.get('natoms')} first={result.get('first_direction')} "
                    f"status={result['status']} mode={args.mode} "
                    f"total={result.get('total_walltime_s', np.nan):.1f}s "
                    f"certified={result.get('irc_channel_certified')} "
                    f"reason={result.get('abort_reason')}",
                    flush=True,
                )
        return

    sids = list(args.sids)
    if args.from_csv:
        sids.extend(pd.read_csv(args.from_csv).sid.astype(int).tolist())
    sids = list(dict.fromkeys(sids))
    if args.slice:
        start_s, end_s = args.slice.split(":")
        sids = sids[int(start_s) if start_s else None : int(end_s) if end_s else None]
    sids = sids[:args.limit]

    import pyarrow.parquet as pq
    columns = ["sid", "fid", "pos", "atomic_numbers", "force", "y", "natoms"]
    frame = pq.read_table(args.data, columns=columns).to_pandas()

    pending = []
    for sid in sids:
        status_path = work_root / str(sid) / "status.json"
        if status_path.exists() and json.loads(status_path.read_text()).get("status") in ("complete", "early_aborted"):
            continue
        pending.append(sid)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool, summary.open("a", encoding="utf-8") as handle:
        futures = {
            pool.submit(run_reaction_online, frame, sid, work_root, args.nprocs, args.orca, **kwargs_for_sid(sid)): sid
            for sid in pending
        }
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            handle.write(json.dumps(result) + "\n")
            handle.flush()
            print(
                f"sid={result['sid']} status={result['status']} mode={args.mode} "
                f"total={result.get('total_walltime_s', np.nan):.1f}s "
                f"certified={result.get('irc_channel_certified')} "
                f"reason={result.get('abort_reason')}",
                flush=True,
            )


if __name__ == "__main__":
    main()
