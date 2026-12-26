"""Unified direct SO(3) endpoint fidelity DAG (Levels I, II, IIIa, IIIb, IV) and
topology-qualified stereochemistry verification (signed tetrahedral volumes on
stereogenic 4-coordinate centers & acyclic stereogenic E/Z double-bond torsions).

Accompanying module for:
  "Nonmonotonic Endpoint Recovery along DFT Reaction Paths:
   Optimizer Dependence and Fidelity-Cost Tradeoffs in Early Stopping"
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, Optional, Sequence
import numpy as np
from ase.data import covalent_radii

from orca_online_irc import (
    bond_pairs,
    connected_components,
    fragment_sym_kabsch_rmsd,
    kabsch_rmsd,
    sym_kabsch_component,
)

HARTREE_TO_KCAL = 627.509474

# Non-main-group d/f-block atomic numbers excluded from heuristic organic E/Z bond-length checks
_TRANSITION_METAL_Z = set(range(21, 31)) | set(range(39, 49)) | set(range(57, 81)) | set(range(89, 113))


@dataclass(frozen=True)
class FidelityThresholds:
    """Direct endpoint comparison thresholds against native-protocol endpoint m_ref."""
    all_atom_rmsd_A: float = 0.20
    heavy_atom_rmsd_A: float = 0.10
    energy_kcal_mol: float = 0.10


def _bond_angle_deg(pos: np.ndarray, a: int, b: int, c: int) -> float:
    """Return bond angle a-b-c in degrees (range [0, 180])."""
    v1 = pos[a] - pos[b]
    v2 = pos[c] - pos[b]
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_val = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def _calc_dihedral_deg(pos: np.ndarray, i: int, j: int, k: int, l: int) -> float:
    b0 = pos[i] - pos[j]
    b1 = pos[k] - pos[j]
    b2 = pos[l] - pos[k]
    n1 = float(np.linalg.norm(b1))
    if n1 < 1e-8:
        return 0.0
    b1 = b1 / n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def _signed_tet_volume(pos: np.ndarray, center: int, nbrs: Sequence[int]) -> float:
    u1 = pos[nbrs[0]] - pos[center]
    u2 = pos[nbrs[1]] - pos[center]
    u3 = pos[nbrs[2]] - pos[center]
    u4 = pos[nbrs[3]] - pos[center]
    a, b, c = u1 - u4, u2 - u4, u3 - u4
    denom = float(np.linalg.norm(a) * np.linalg.norm(b) * np.linalg.norm(c))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(np.cross(a, b), c) / denom)


def _wl_atom_signatures(
    n_atoms: int,
    nums: np.ndarray,
    adj: Dict[int, list[int]],
    excluded_nodes: set[int] | None = None,
    n_iter: int = 6,
) -> Dict[int, tuple]:
    """Compute Weisfeiler-Lehman canonical topological signatures per atom,
    optionally removing `excluded_nodes` so substituent subgraphs are scored cleanly.
    """
    excl = excluded_nodes or set()
    active = [i for i in range(n_atoms) if i not in excl]
    sig: Dict[int, tuple] = {
        i: (int(nums[i]), sum(1 for u in adj.get(i, []) if u not in excl))
        for i in active
    }
    for _ in range(n_iter):
        new_sig: Dict[int, tuple] = {}
        for i in active:
            nbr_sigs = tuple(sorted(sig[u] for u in adj.get(i, []) if u not in excl))
            new_sig[i] = (sig[i], nbr_sigs)
        # Compress labels to integers each round to avoid exponential tuple growth
        uniq = {s: idx for idx, s in enumerate(sorted(set(new_sig.values())))}
        sig = {i: (int(nums[i]), uniq[new_sig[i]]) for i in active}
    return sig


def _is_ring_bond(u: int, v: int, adj: Dict[int, list[int]]) -> bool:
    """Return True iff edge (u, v) belongs to at least one cycle in the covalent graph."""
    visited = {u}
    q: deque[int] = deque([u])
    while q:
        cur = q.popleft()
        for nxt in adj.get(cur, []):
            if (cur == u and nxt == v) or (cur == v and nxt == u):
                continue
            if nxt == v:
                return True
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    return False


def _graphs_element_isomorphic(
    n_atoms: int,
    nums: np.ndarray,
    g1: set,
    g2: set,
) -> bool:
    """Check whether two labeled covalent graphs are isomorphic up to element-preserving
    atom permutations (used to report strict index-matched vs graph-isomorphic Level I).
    """
    if g1 == g2:
        return True
    if len(g1) != len(g2):
        return False
    adj1: Dict[int, list[int]] = {i: [] for i in range(n_atoms)}
    adj2: Dict[int, list[int]] = {i: [] for i in range(n_atoms)}
    for u, v in g1:
        adj1[u].append(v); adj1[v].append(u)
    for u, v in g2:
        adj2[u].append(v); adj2[v].append(u)
    sig1 = _wl_atom_signatures(n_atoms, nums, adj1)
    sig2 = _wl_atom_signatures(n_atoms, nums, adj2)
    if sorted(sig1.values()) != sorted(sig2.values()):
        return False
    # Exact backtracking verification within WL color classes (capped for huge symmetries)
    by_col2: Dict[tuple, list[int]] = {}
    for i, s in sig2.items():
        by_col2.setdefault(s, []).append(i)
    order = sorted(range(n_atoms), key=lambda i: (len(by_col2[sig1[i]]), -len(adj1[i]), i))
    mapping: Dict[int, int] = {}
    used: set[int] = set()
    steps = [0]

    def backtrack(idx: int) -> bool:
        steps[0] += 1
        if steps[0] > 50000:
            return False
        if idx == n_atoms:
            return True
        u = order[idx]
        for v in by_col2[sig1[u]]:
            if v in used:
                continue
            ok = True
            for un in adj1[u]:
                if un in mapping and mapping[un] not in adj2[v]:
                    ok = False
                    break
            if not ok:
                continue
            mapping[u] = v
            used.add(v)
            if backtrack(idx + 1):
                return True
            del mapping[u]
            used.remove(v)
        return False

    return backtrack(0)


def check_explicit_stereochemistry_detailed(
    pos_cand_perm: np.ndarray,
    pos_ref: np.ndarray,
    numbers: Sequence[int],
    g_ref: set,
) -> Dict[str, object]:
    """Check stereogenic 4-coordinate tetrahedral centers (all 4 substituent subgraphs
    topologically non-equivalent) and stereogenic acyclic E/Z double bonds (excluding ring
    bonds, triple bonds, degree-2 sp carbons/cumulenes, near-linear termini, and
    symmetrically substituted termini), explicitly separating pass, fail, not_applicable,
    and geometrically_indeterminate outcomes.

    Rules (v3.1, aligned verbatim with manuscript & Table S11A):
      - Tetrahedral center: 4-coordinate main-group atom with 4 distinct WL substituent
        signatures and normalized scalar triple product |V_ref| > 0.15; decidable iff
        |V_cand| > 0.15 (else geometrically_indeterminate: tet_near_planar), inverted iff
        V_ref * V_cand < 0.
      - Acyclic E/Z double bond: non-ring, non-metal bond (j, k) with double-bond length
        0.83*(r_cov,j + r_cov,k) < d_ref < 0.92*(r_cov,j + r_cov,k) (excluding triple bonds
        such as alkynes/nitriles), degree 3 at any carbon terminus (excluding degree-2 sp
        carbons/cumulenes/carbenes) and degree 2--3 at main-group heteroatom termini
        (e.g., bent imine/azo N), non-identical WL substituents at both termini, strictly
        non-linear reference terminus bond angles in [90 deg, 155 deg], and near-planar
        reference torsion (|phi_r| < 45 deg or > 135 deg). On the candidate structure, if
        either terminus bond angle becomes near-linear (>= 160 deg) or degenerate (<= 20 deg)
        or the torsion enters the twisted region (45 deg <= |phi_c| <= 135 deg), the site is
        flagged geometrically_indeterminate (never an E/Z flip); otherwise it is decidable
        and inverted iff it enters the opposite near-coplanar sector (|phi_c - phi_r| > 90 deg).
    """
    nums = np.asarray(numbers, dtype=int)
    n_atoms = len(nums)
    adj: Dict[int, list[int]] = {}
    for u, v in g_ref:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    for k in adj:
        adj[k] = sorted(adj[k])

    tet_flips = tet_decidable = tet_indeterminate = 0
    indet_reasons: list[str] = []
    for c, nbrs in sorted(adj.items()):
        if nums[c] > 1 and int(nums[c]) not in _TRANSITION_METAL_Z and len(nbrs) == 4:
            sub_sigs = _wl_atom_signatures(n_atoms, nums, adj, excluded_nodes={c})
            nbr_sigs = [sub_sigs[n] for n in nbrs]
            if len(set(nbr_sigs)) < 4:
                continue
            v_ref = _signed_tet_volume(pos_ref, c, nbrs)
            v_cnd = _signed_tet_volume(pos_cand_perm, c, nbrs)
            if abs(v_ref) > 0.15:
                if abs(v_cnd) > 0.15:
                    tet_decidable += 1
                    if v_ref * v_cnd < 0.0:
                        tet_flips += 1
                else:
                    tet_indeterminate += 1
                    indet_reasons.append("tet_near_planar")

    ez_flips = ez_decidable = ez_indeterminate = 0
    for j, k in sorted(g_ref):
        if nums[j] <= 1 or nums[k] <= 1:
            continue
        if int(nums[j]) in _TRANSITION_METAL_Z or int(nums[k]) in _TRANSITION_METAL_Z:
            continue
        deg_j, deg_k = len(adj.get(j, [])), len(adj.get(k, []))
        if not (2 <= deg_j <= 3 and 2 <= deg_k <= 3):
            continue
        # sp2 carbon termini in E/Z alkenes/imines must be 3-coordinate (excludes alkynes,
        # nitriles, cumulenes, allenes, and linear degree-2 carbon species).
        if (int(nums[j]) == 6 and deg_j != 3) or (int(nums[k]) == 6 and deg_k != 3):
            continue
        if _is_ring_bond(j, k, adj):
            continue
        d_ref = float(np.linalg.norm(pos_ref[j] - pos_ref[k]))
        r_sum = float(covalent_radii[nums[j]] + covalent_radii[nums[k]])
        # Require double-bond length window strictly above triple-bond regime
        if not (0.83 * r_sum < d_ref < 0.92 * r_sum):
            continue
        nj = [a for a in adj[j] if a != k]
        nk = [a for a in adj[k] if a != j]
        sub_sigs = _wl_atom_signatures(n_atoms, nums, adj, excluded_nodes={j, k})
        if len(nj) == 2 and sub_sigs[nj[0]] == sub_sigs[nj[1]]:
            continue
        if len(nk) == 2 and sub_sigs[nk[0]] == sub_sigs[nk[1]]:
            continue
        i_at = sorted(nj, key=lambda a: (-int(nums[a]), sub_sigs[a], a))[0]
        l_at = sorted(nk, key=lambda a: (-int(nums[a]), sub_sigs[a], a))[0]
        ang_j_ref = _bond_angle_deg(pos_ref, i_at, j, k)
        ang_k_ref = _bond_angle_deg(pos_ref, j, k, l_at)
        if not (90.0 <= ang_j_ref <= 155.0 and 90.0 <= ang_k_ref <= 155.0):
            continue
        phi_r = abs(_calc_dihedral_deg(pos_ref, i_at, j, k, l_at))
        if phi_r < 45.0 or phi_r > 135.0:
            ang_j_cand = _bond_angle_deg(pos_cand_perm, i_at, j, k)
            ang_k_cand = _bond_angle_deg(pos_cand_perm, j, k, l_at)
            if ang_j_cand >= 160.0 or ang_k_cand >= 160.0 or ang_j_cand <= 20.0 or ang_k_cand <= 20.0:
                ez_indeterminate += 1
                indet_reasons.append("ez_near_linear_cand")
                continue
            phi_c = abs(_calc_dihedral_deg(pos_cand_perm, i_at, j, k, l_at))
            if phi_c < 45.0 or phi_c > 135.0:
                ez_decidable += 1
                if (phi_r < 45.0 and phi_c > 135.0) or (phi_r > 135.0 and phi_c < 45.0):
                    ez_flips += 1
            else:
                ez_indeterminate += 1
                indet_reasons.append("ez_twisted_dihedral")

    if (tet_flips > 0) or (ez_flips > 0):
        status = "fail"
    elif (tet_indeterminate > 0) or (ez_indeterminate > 0):
        status = "geometrically_indeterminate"
    elif (tet_decidable > 0) or (ez_decidable > 0):
        status = "pass"
    else:
        status = "not_applicable"

    return {
        "tet_flips": tet_flips,
        "tet_decidable": tet_decidable,
        "tet_indeterminate": tet_indeterminate,
        "ez_flips": ez_flips,
        "ez_decidable": ez_decidable,
        "ez_indeterminate": ez_indeterminate,
        "applicable": bool((tet_decidable + tet_indeterminate + ez_decidable + ez_indeterminate) > 0),
        "indeterminate_reasons": sorted(set(indet_reasons)),
        "status": status,
    }


def check_explicit_stereochemistry(
    pos_cand_perm: np.ndarray,
    pos_ref: np.ndarray,
    numbers: Sequence[int],
    g_ref: set,
) -> tuple[int, int, int, int]:
    """Backward-compatible tuple wrapper returning (tet_flips, tet_decidable, ez_flips, ez_decidable)."""
    d = check_explicit_stereochemistry_detailed(pos_cand_perm, pos_ref, numbers, g_ref)
    return int(d["tet_flips"]), int(d["tet_decidable"]), int(d["ez_flips"]), int(d["ez_decidable"])


def unified_endpoint_fidelity(
    pos_cand: np.ndarray,
    pos_ref: np.ndarray,
    numbers: Sequence[int],
    e_cand: Optional[float] = None,
    e_ref: Optional[float] = None,
    thresholds: FidelityThresholds = FidelityThresholds(),
) -> Dict[str, object]:
    """Unified symmetry-aware SO(3) evaluator computing independent boolean flags
    for the branching fidelity DAG: Level I -> Level II -> {Level IIIa -> Level IV, Level IIIb}.
    For single-fragment species (n_frags == 1), whole-complex RMSD equals per-fragment RMSD
    by definition; for multi-fragment complexes, whole-complex alignment is evaluated over
    the entire assembly while per-fragment alignment aligns each connected component separately.
    """
    nums = np.asarray(numbers, dtype=int)
    pos_cand = np.asarray(pos_cand, dtype=float)
    pos_ref = np.asarray(pos_ref, dtype=float)

    g_ref = bond_pairs(nums, pos_ref)
    g_cand = bond_pairs(nums, pos_cand)
    comps = connected_components(len(nums), g_ref)
    n_frags = len(comps)
    pass_L1_exact_idx = (g_cand == g_ref)
    pass_L1_iso = pass_L1_exact_idx or _graphs_element_isomorphic(len(nums), nums, g_cand, g_ref)
    pass_L1 = pass_L1_exact_idx

    pf_so3_all, perm_pf = fragment_sym_kabsch_rmsd(pos_cand, pos_ref, nums, g_ref, comps, allow_reflection=False)
    pf_o3_all, _ = fragment_sym_kabsch_rmsd(pos_cand, pos_ref, nums, g_ref, comps, allow_reflection=True)
    cand_pf = pos_cand[perm_pf]

    pf_h_list = []
    for c in comps:
        hc = [idx for idx in c if nums[idx] > 1]
        if len(hc) >= 2:
            pf_h_list.append(kabsch_rmsd(cand_pf[hc], pos_ref[hc], allow_reflection=False))
    pf_so3_heavy = float(max(pf_h_list)) if pf_h_list else float(pf_so3_all)

    if n_frags == 1:
        wc_so3_all = float(pf_so3_all)
        wc_so3_heavy = float(pf_so3_heavy)
    else:
        wc_so3_all, perm_wc = sym_kabsch_component(pos_cand, pos_ref, nums, g_ref, allow_reflection=False)
        alt_wc = kabsch_rmsd(cand_pf, pos_ref, allow_reflection=False)
        if alt_wc < wc_so3_all:
            wc_so3_all = float(alt_wc)
            perm_wc = perm_pf
        cand_wc = pos_cand[perm_wc]
        h_all = [i for i in range(len(nums)) if nums[i] > 1]
        wc_so3_heavy = float(kabsch_rmsd(cand_wc[h_all], pos_ref[h_all], allow_reflection=False)) if len(h_all) >= 2 else float(wc_so3_all)

    # Per-fragment reflection-inversion check (logical OR across individual fragments so
    # distortion in one fragment cannot mask mirror inversion in another fragment; MC1 v3.1).
    frag_o3_inv_count = 0
    if pass_L1:
        for comp in comps:
            if len(comp) < 4:
                continue
            comp_set = set(comp)
            idx_map = {orig: loc for loc, orig in enumerate(comp)}
            sub_edges = {(idx_map[u], idx_map[v]) for (u, v) in g_ref if u in comp_set and v in comp_set}
            c_nums = nums[comp]
            d_so3_c, _ = sym_kabsch_component(pos_cand[comp], pos_ref[comp], c_nums, sub_edges, allow_reflection=False)
            d_o3_c, _ = sym_kabsch_component(pos_cand[comp], pos_ref[comp], c_nums, sub_edges, allow_reflection=True)
            if (d_so3_c > 0.20) and (d_o3_c < 0.10) and ((d_so3_c - d_o3_c) > 0.15):
                frag_o3_inv_count += 1
    stereo_o3_inv = bool(frag_o3_inv_count > 0)
    tet_flips = tet_checked = tet_indet = ez_flips = ez_checked = ez_indet = 0
    stereo_applicable = False
    stereo_indet_reasons: list[str] = []
    stereo_explicit_status = "not_applicable"
    if pass_L1:
        st_d = check_explicit_stereochemistry_detailed(cand_pf, pos_ref, nums, g_ref)
        tet_flips = int(st_d["tet_flips"])
        tet_checked = int(st_d["tet_decidable"])
        tet_indet = int(st_d["tet_indeterminate"])
        ez_flips = int(st_d["ez_flips"])
        ez_checked = int(st_d["ez_decidable"])
        ez_indet = int(st_d["ez_indeterminate"])
        stereo_applicable = bool(st_d["applicable"])
        stereo_indet_reasons = list(st_d["indeterminate_reasons"])
        stereo_explicit_status = str(st_d["status"])
    stereo_any_inv = bool(stereo_o3_inv or (tet_flips > 0) or (ez_flips > 0))

    if e_cand is not None and e_ref is not None:
        dE_kcal = float((e_cand - e_ref) * HARTREE_TO_KCAL)
        dE_out = round(dE_kcal, 4)
        pass_L4_energy_only = bool(abs(dE_kcal) < thresholds.energy_kcal_mol)
    else:
        dE_kcal = None
        dE_out = None
        pass_L4_energy_only = None

    pass_L2 = bool(pass_L1 and (not stereo_any_inv))
    pass_L3a = bool(pass_L2 and (pf_so3_all < thresholds.all_atom_rmsd_A) and (pf_so3_heavy < thresholds.heavy_atom_rmsd_A))
    pass_L3b = bool(pass_L2 and (wc_so3_all < thresholds.all_atom_rmsd_A) and (wc_so3_heavy < thresholds.heavy_atom_rmsd_A))
    pass_L4 = None if dE_kcal is None else bool(pass_L3a and (abs(dE_kcal) < thresholds.energy_kcal_mol))

    return {
        "n_frags": n_frags,
        "pass_L1": pass_L1,
        "pass_L1_iso": pass_L1_iso,
        "pass_L2": pass_L2,
        "pass_L3a": pass_L3a,
        "pass_L3b": pass_L3b,
        "pass_L4": pass_L4,
        "pass_L4_energy_only": pass_L4_energy_only,
        "stereo_o3_inv": stereo_o3_inv,
        "stereo_o3_inv_frags": frag_o3_inv_count,
        "stereo_applicable": stereo_applicable,
        "stereo_tet_flips": tet_flips,
        "stereo_tet_checked": tet_checked,
        "stereo_tet_indeterminate": tet_indet,
        "stereo_ez_flips": ez_flips,
        "stereo_ez_checked": ez_checked,
        "stereo_ez_indeterminate": ez_indet,
        "stereo_indeterminate_reasons": stereo_indet_reasons,
        "stereo_explicit_status": stereo_explicit_status,
        "pf_so3_all": round(float(pf_so3_all), 5),
        "pf_so3_heavy": round(float(pf_so3_heavy), 5),
        "pf_o3_all": round(float(pf_o3_all), 5),
        "wc_so3_all": round(float(wc_so3_all), 5),
        "wc_so3_heavy": round(float(wc_so3_heavy), 5),
        "dE_kcal": dE_out,
    }


def classify_endpoint_fidelity(
    graph_eq: bool,
    stereo_inv: bool,
    rmsd_so3_all: float,
    rmsd_so3_heavy: float,
    dE_kcal: float,
    converged: bool = True,
    thresholds: FidelityThresholds = FidelityThresholds(),
) -> Dict[str, object]:
    """Legacy scalar helper retained for backward compatibility."""
    if not converged:
        return {"level1_graph": False, "level2_stereo": False, "level3_conf": False, "level4_min": False, "err_class": "opt_failed"}
    l1 = bool(graph_eq)
    l2 = l1 and (not bool(stereo_inv))
    l3 = l2 and (rmsd_so3_all < thresholds.all_atom_rmsd_A) and (rmsd_so3_heavy < thresholds.heavy_atom_rmsd_A)
    l4 = l3 and (abs(dE_kcal) < thresholds.energy_kcal_mol)
    err = "connectivity_switch" if not l1 else ("stereo_switch" if not l2 else ("conformer_switch" if not l3 else ("energy_diff_only" if not l4 else "threshold_agreement")))
    return {"level1_graph": l1, "level2_stereo": l2, "level3_conf": l3, "level4_min": l4, "err_class": err}


def switching_coordinates(
    frames: Sequence[int],
    arc_fractions: Sequence[float],
    recovered: Sequence[bool],
) -> Dict[str, Optional[float]]:
    """Compute sampled s_L^first, s_L^stable, and nonmonotonicity gap Delta s_L."""
    order = np.argsort(frames)
    ks = [int(frames[i]) for i in order]
    fs = [float(arc_fractions[i]) for i in order]
    ok = [bool(recovered[i]) for i in order]
    k_first = next((k for k, r in zip(ks, ok) if r), None)
    fs_first = next((f for f, r in zip(fs, ok) if r), None)
    k_stable = fs_stable = None
    for idx in range(len(ks)):
        if all(ok[idx:]):
            k_stable, fs_stable = ks[idx], fs[idx]
            break
    delta_fs = None if (fs_first is None or fs_stable is None) else round(fs_stable - fs_first, 6)
    return {
        "k_first": k_first, "k_stable": k_stable,
        "fs_first": fs_first, "fs_stable": fs_stable,
        "delta_fs": delta_fs,
        "is_nonmonotonic": bool(delta_fs is not None and delta_fs > 0.0),
    }
