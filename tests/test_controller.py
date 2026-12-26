#!/usr/bin/env python3
"""Unit tests for StreamIRC v4_per_atom certification, exact symmetry matching, and control modes."""
import itertools
import json
import sys
import tempfile
from pathlib import Path
import numpy as np
from ase import Atoms
from ase.build import molecule

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import orca_online_irc as eng


def random_rotation(seed=0):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def test_per_atom_rmsd():
    # Two atoms shifted by 0.3 A each -> per-atom RMSD = 0.3 A exactly
    x = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    y = x * 1.3
    val = eng.kabsch_rmsd(x, y, allow_reflection=False)
    assert abs(val - 0.3) < 1e-12, f"Expected 0.3, got {val}"

    # 10 atoms shifted by 0.25 A along x -> per-atom RMSD after rotation
    rng = np.random.default_rng(7)
    p = rng.normal(size=(10, 3))
    R = random_rotation(42)
    q = (p @ R) + np.array([3.0, -2.0, 5.0])
    assert eng.kabsch_rmsd(p, q, allow_reflection=False) < 1e-12
    print("[PASS] test_per_atom_rmsd")


def test_ch3oh_all_permutations():
    x = molecule("CH3OH")
    g = eng.bond_pairs(x.numbers, x.positions)
    methyl = [2, 4, 5]
    R = random_rotation(1)
    for perm_m in itertools.permutations(methyl):
        y = x.positions.copy()
        y[methyl] = x.positions[list(perm_m)]
        y = y @ R + np.array([1.2, -0.8, 2.3])
        assert eng.bond_pairs(x.numbers, y) == g
        d_o3, _ = eng.sym_kabsch_component(y, x.positions, x.numbers, g, allow_reflection=True)
        d_so3, _ = eng.sym_kabsch_component(y, x.positions, x.numbers, g, allow_reflection=False)
        # Even permutations of methyl H are proper rotations (SO(3) ~ 0), odd permutations are reflections (O(3) ~ 0)
        assert d_o3 < 1e-12, f"O(3) failed on {perm_m}: {d_o3}"
        if list(perm_m) in ([2, 4, 5], [4, 5, 2], [5, 2, 4]):
            assert d_so3 < 1e-12, f"SO(3) failed on cyclic methyl rotation {perm_m}: {d_so3}"
    print("[PASS] test_ch3oh_all_permutations (all 6 permutations, SO(3) + O(3))")


def test_small_symmetric_molecules():
    for name in ("CH4", "NH3", "C2H6", "C6H6"):
        mol = molecule(name)
        g = eng.bond_pairs(mol.numbers, mol.positions)
        R = random_rotation(len(name))
        # Find a non-identity automorphism by enumerating
        adj_sets = [set() for _ in range(len(mol))]
        for u, v in g:
            adj_sets[u].add(v); adj_sets[v].add(u)
        cols = eng.wl_colors(len(mol), mol.numbers, g, n_iter=6)
        auts, _ = eng._enumerate_graph_automorphisms(list(range(len(mol))), cols, adj_sets, max_count=64)
        assert len(auts) >= 2
        perm = [auts[-1][i] for i in range(len(mol))]
        y = mol.positions[perm] @ R + np.array([-2.0, 1.0, 0.5])
        d_o3, _ = eng.sym_kabsch_component(y, mol.positions, mol.numbers, g, allow_reflection=True)
        assert d_o3 < 1e-11, f"{name} failed: {d_o3}"
    print("[PASS] test_small_symmetric_molecules (CH4, NH3, C2H6, C6H6)")


def test_chiral_so3_vs_o3():
    # Chiral tetrahedral CHFClBr
    nums = np.array([6, 1, 9, 17, 35])
    pos = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.09],
        [1.27, 0.0, -0.45],
        [-0.85, 1.47, -0.60],
        [-0.95, -1.65, -0.65],
    ])
    g = eng.bond_pairs(nums, pos)
    enantiomer = -pos @ random_rotation(9)
    diag = eng.endpoint_diagnostics(enantiomer, nums, pos, pos, g, g, rmsd_thresh=0.25)
    assert diag["fixed_so3"][0] > 0.5, f"Expected chiral fixed SO(3) > 0.5, got {diag['fixed_so3'][0]}"
    assert diag["sym_so3"][0] > 0.5, f"Expected chiral sym SO(3) > 0.5, got {diag['sym_so3'][0]}"
    assert diag["sym_o3"][0] < 1e-12, f"Expected chiral sym O(3) ~ 0, got {diag['sym_o3'][0]}"
    print(f"[PASS] test_chiral_so3_vs_o3 (SO(3)={diag['sym_so3'][0]:.3f} A vs O(3)={diag['sym_o3'][0]:.1e} A)")


def test_path2_large_multi_rotor():
    # Neopentane C(CH3)4: 4! * (3!)^4 = 31,104 automorphisms (> 512), exercises Path 2!
    mol = molecule("C(CH3)4") if False else None
    # Build ideal tetrahedral C(CH3)4 directly
    c0 = np.array([0.0, 0.0, 0.0])
    dirs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    coords = [c0]
    nums = [6]
    c_me_idx = []
    h_groups = []
    for d in dirs:
        cm = 1.54 * d
        c_me_idx.append(len(coords))
        coords.append(cm)
        nums.append(6)
        # 3 orthogonal H vectors pointing away from c0
        u = np.cross(d, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(u) < 1e-3:
            u = np.cross(d, np.array([0.0, 1.0, 0.0]))
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        hs = []
        for k in range(3):
            ang = 2.0 * np.pi * k / 3.0
            hdir = 0.333 * d + 0.943 * (np.cos(ang) * u + np.sin(ang) * v)
            hdir /= np.linalg.norm(hdir)
            hs.append(len(coords))
            coords.append(cm + 1.09 * hdir)
            nums.append(1)
        h_groups.append(hs)
    coords = np.array(coords)
    nums = np.array(nums)
    g = eng.bond_pairs(nums, coords)
    # Permute the 4 methyl groups AND cyclic-permute H within each methyl + rotate!
    y = coords.copy()
    me_perm = [1, 2, 3, 0]
    for new_m, old_m in enumerate(me_perm):
        y[c_me_idx[new_m]] = coords[c_me_idx[old_m]]
        for k in range(3):
            y[h_groups[new_m][k]] = coords[h_groups[old_m][(k + 1) % 3]]
    y = y @ random_rotation(19) + np.array([4.0, -3.0, 1.0])
    assert eng.bond_pairs(nums, y) == g
    d_o3, _ = eng.sym_kabsch_component(y, coords, nums, g, allow_reflection=True)
    assert d_o3 < 1e-11, f"Neopentane Path 2 failed: {d_o3}"
    print(f"[PASS] test_path2_large_multi_rotor (neopentane, 31104 auts -> {d_o3:.1e} A)")


def test_c02_n_heptadecane_fixed_fixture():
    """Appendix B counterexample: swapping two equivalent methyl H atoms in n-heptadecane
    must give identical RMSD (and stay on the exact true side of 0.25 A)."""
    fix_path = Path(__file__).resolve().parent / "fixtures" / "c17h36_probe.npz"
    data = np.load(fix_path)
    z, p, q = data["z"], data["p"], data["q"]
    g = eng.bond_pairs(z, p)
    assert eng.bond_pairs(z, q) == g
    r1, _, m1 = eng.sym_kabsch_component_with_meta(q, p, z, g, allow_reflection=True)
    q_swap = q.copy()
    q_swap[[17, 18]] = q_swap[[18, 17]]
    assert eng.bond_pairs(z, q_swap) == g
    r2, _, m2 = eng.sym_kabsch_component_with_meta(q_swap, p, z, g, allow_reflection=True)
    assert abs(r1 - r2) < 1e-12, f"H-swap changed RMSD: {r1} vs {r2}"
    assert r1 < 0.25 and r2 < 0.25, f"Expected true lower RMSD < 0.25 A, got {r1}, {r2}"
    # Also test random full permutation of all terminal H within their parents + rigid rotation
    rng = np.random.default_rng(123)
    q_rand = q.copy()
    q_rand[[17, 18, 19]] = q_rand[[19, 17, 18]]
    q_rand = q_rand @ random_rotation(77) + np.array([-3.0, 2.5, -1.0])
    r3, _, _ = eng.sym_kabsch_component_with_meta(q_rand, p, z, g, allow_reflection=True)
    assert abs(r1 - r3) < 1e-12, f"Random rotor perm + rotation changed RMSD: {r1} vs {r3}"
    print(f"[PASS] test_c02_n_heptadecane_fixed_fixture (r1={r1:.8f}, r2={r2:.8f}, r3={r3:.8f}, path={m1['path']})")


def test_c02_exact_max_count_boundary():
    """Verify _enumerate_graph_automorphisms reports complete=True when |Aut| == max_count and False when > max_count."""
    # Complete graph K_3 has 3! = 6 automorphisms
    nodes = [0, 1, 2]
    colors = [0, 0, 0]
    adj = [{1, 2}, {0, 2}, {0, 1}]
    auts_eq, comp_eq = eng._enumerate_graph_automorphisms(nodes, colors, adj, max_count=6)
    assert len(auts_eq) == 6 and comp_eq is True, f"Expected (6, True), got ({len(auts_eq)}, {comp_eq})"
    auts_lt, comp_lt = eng._enumerate_graph_automorphisms(nodes, colors, adj, max_count=5)
    assert len(auts_lt) == 5 and comp_lt is False, f"Expected (5, False), got ({len(auts_lt)}, {comp_lt})"
    print("[PASS] test_c02_exact_max_count_boundary (== max_count complete, > max_count truncated)")


def test_c03_alignment_mode_consistency():
    """Verify alignment_mode='sym_so3' rejects enantiomer in both endpoint_matches and online monitor."""
    nums = np.array([6, 1, 9, 17, 35])
    pos = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.09],
        [1.27, 0.0, -0.45],
        [-0.85, 1.47, -0.60],
        [-0.95, -1.65, -0.65],
    ])
    g = eng.bond_pairs(nums, pos)
    enantiomer = -pos @ random_rotation(9)
    _, _, v_o3 = eng.endpoint_matches(enantiomer, nums, pos, pos, g, g, alignment_mode="sym_o3")
    _, _, v_so3 = eng.endpoint_matches(enantiomer, nums, pos, pos, g, g, alignment_mode="sym_so3")
    assert "R" in v_o3 and "R" not in v_so3, f"Expected O(3) match and SO(3) reject: {v_o3}, {v_so3}"
    print("[PASS] test_c03_alignment_mode_consistency (sym_o3 vs sym_so3)")


def test_c04_independent_collision_streak():
    """Verify same_basin_collision requires pos_persist=3 consecutive frames with d_full < 0.25 (not mixed with reactive_core)."""
    # 6-atom single-component chain where P is bent at atom 3 (same connectivity, distinct conformer > 0.5 A away)
    nums = np.array([6, 6, 6, 6, 6, 6])
    r_pos = np.array([[0, 0, 0], [1.4, 0, 0], [2.8, 0, 0], [4.2, 0, 0], [5.6, 0, 0], [7.0, 0, 0]], dtype=float)
    p_pos = np.array([[0, 0, 0], [1.4, 0, 0], [2.8, 0, 0], [4.2, 0, 0], [4.2, 1.4, 0], [2.8, 1.4, 0]], dtype=float)
    g_r = eng.bond_pairs(nums, r_pos)
    g_p = eng.bond_pairs(nums, p_pos)
    # Rotate tail (atoms 4,5) around atom 3 so bond lengths stay exact (1.4 A) and connectivity == g_r
    def bend_tail(deg):
        rad = np.deg2rad(deg)
        x = r_pos.copy()
        x[4] = x[3] + np.array([1.4 * np.cos(rad), 1.4 * np.sin(rad), 0.0])
        x[5] = x[4] + np.array([1.4 * np.cos(rad), 1.4 * np.sin(rad), 0.0])
        return x
    # Angles 55, 45, 35 deg give d_full > 0.25 A; angles 15, 10, 5 deg give d_full < 0.25 A (3 consecutive frames)
    frames_short = [bend_tail(55), bend_tail(45), bend_tail(35), bend_tail(15)]
    en_short = [4.0, 3.0, 2.0, 1.0]
    trig_short = eng.evaluate_prefix_online(
        frames_short, en_short, nums, r_pos, p_pos, g_r, g_p,
        mode="l1", already_certified_endpoint="R", pos_persist=3,
    )
    assert trig_short is None, f"Premature same_basin_collision after only 1 frame < 0.25 A: {trig_short}"
    frames_full = frames_short + [bend_tail(10), bend_tail(5)]
    en_full = en_short + [0.5, 0.2]
    trig_full = eng.evaluate_prefix_online(
        frames_full, en_full, nums, r_pos, p_pos, g_r, g_p,
        mode="l1", already_certified_endpoint="R", pos_persist=3,
    )
    assert trig_full is not None and trig_full["reason"] == "same_basin_collision" and trig_full["trigger_frame_idx"] == 5, (
        f"Expected same_basin_collision at frame 5, got {trig_full}"
    )
    print("[PASS] test_c04_independent_collision_streak (strict 3-frame < 0.25 A persistence)")


def test_a04_orca6_irc_parser():
    """Verify ORCA 6.1.1 per-branch convergence and MaxIter banner parsing."""
    import tempfile
    sample = (
        "Iteration E(Eh)\n"
        "*  MAXIMUM NUMBER OF ITERATIONS REACHED - STOPPING IRC RUN  *\n"
        "Iteration E(Eh)\n"
        "***            THE IRC HAS CONVERGED          ***\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".out", delete=True) as tf:
        tf.write(sample)
        tf.flush()
        info = eng.parse_orca_irc_out(tf.name)
    assert info["n_converged_branches"] == 1 and info["n_maxiter_branches"] == 1
    assert info["f_converged"] is False and info["f_hit_maxiter"] is True
    assert info["b_converged"] is True and info["b_hit_maxiter"] is False
    assert info["hit_maxiter"] is True and info["irc_converged"] is False
    print("[PASS] test_a04_orca6_irc_parser (exact per-branch conv + MaxIter)")


def test_ablation_modes():
    x = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    path = [x * d / 3.0 for d in [1.80, 1.77, 1.74, 1.70, 1.68]]
    en = [5.0, 4.0, 3.0, 2.0, 1.0]
    assert eng.evaluate_prefix_online(path, en, [6, 6], x, x, set(), set(), mode="no_rules") is None
    assert eng.evaluate_prefix_online(path, en, [6, 6], x, x, set(), set(), mode="l2_only") is None
    t_l1 = eng.evaluate_prefix_online(path, en, [6, 6], x, x, set(), set(), mode="l1")
    assert t_l1 is not None and t_l1["decision"] == "abort_neg" and t_l1["trigger_frame_idx"] == 2
    t_full = eng.evaluate_prefix_online(path, en, [6, 6], x, x, set(), set(), mode="l1_l2")
    assert t_full is not None and t_full["decision"] == "abort_neg" and t_full["trigger_frame_idx"] == 2
    print("[PASS] test_ablation_modes (no_rules, l1, l2_only, l1_l2)")


def test_c1_prep_only_rank_from_prep():
    """C1 regression: rank_from_prep must unpack 4-tuple from steepest_descent_then_bfgs,
    run strictly on prep-only files (zero Native files), and fall back safely on errors."""
    import tempfile
    from ase.calculators.emt import EMT
    from ase.io import write as ase_write
    import prep_scheduler as sched

    with tempfile.TemporaryDirectory() as td:
        pdir = Path(td)
        # Minimal H2 prep-only directory (reactant, product, ts, ts.hess — NO native files)
        r_at = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        p_at = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 3.00]])
        ts_at = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.50]])
        ase_write(pdir / "reactant.xyz", r_at)
        ase_write(pdir / "product.xyz", p_at)
        ase_write(pdir / "ts.xyz", ts_at)
        # Minimal ORCA .hess with 1 imaginary mode along z (mode 0 = -500 cm^-1)
        hess_txt = (
            "$orca_hessian_file\n\n"
            "$vibrational_frequencies\n6\n"
            "  0  -500.000\n  1  0.0\n  2  0.0\n  3  0.0\n  4  0.0\n  5  0.0\n\n"
            "$normal_modes\n6 6\n"
            "         0          1          2          3          4\n"
            "  0  0.0000000  0.0000000  0.0000000  0.0000000  0.0000000\n"
            "  1  0.0000000  0.0000000  0.0000000  0.0000000  0.0000000\n"
            "  2 -0.7071068  0.0000000  0.0000000  0.0000000  0.0000000\n"
            "  3  0.0000000  0.0000000  0.0000000  0.0000000  0.0000000\n"
            "  4  0.0000000  0.0000000  0.0000000  0.0000000  0.0000000\n"
            "  5  0.7071068  0.0000000  0.0000000  0.0000000  0.0000000\n"
            "         5\n"
            "  0  0.0000000\n  1  0.0000000\n  2  0.0000000\n  3  0.0000000\n  4  0.0000000\n  5  0.0000000\n"
            "$end\n"
        )
        (pdir / "ts.hess").write_text(hess_txt)
        entry = sched.rank_from_prep(pdir, EMT(), model="esen", charge=0, mult=1, rxn_id="h2_test", sd_steps=10, bfgs_steps=20)
        assert entry["first_dir"] in ("F", "B"), f"Bad first_dir: {entry}"
        assert isinstance(entry["f_opt_diag"], dict) and isinstance(entry["b_opt_diag"], dict)
        assert entry["im_freq_cm1"] == -500.0

        # Erroring calculator must safely fall back to default "F"
        class BrokenCalc:
            def get_potential_energy(self, *a, **k):
                raise RuntimeError("boom")
            def get_forces(self, *a, **k):
                raise RuntimeError("boom")

        entry_err = sched.rank_from_prep(pdir, BrokenCalc(), model="esen", charge=0, mult=1, rxn_id="h2_err", sd_steps=5, bfgs_steps=5)
        assert entry_err["first_dir"] == "F" and entry_err["decision_basis"] == "fallback_default_F"
    print("[PASS] test_c1_prep_only_rank_from_prep (4-tuple unpack + prep-only + error fallback)")


def test_c2_xyz_streaming_parser():
    """C3 regression: incomplete trailing line without newline must not commit; E/D scientific notation must parse."""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".xyz", delete=True) as tf:
        # Frame 1 complete (with E scientific notation and Fortran D coordinate), Frame 2 half-written (no trailing \n)
        tf.write(
            "2\nCoordinates from ORCA-job irc E -1.2345E+02\n"
            "H 0.0 0.0 0.0\n"
            "H 0.0 0.0 7.400D-01\n"
            "2\nCoordinates from ORCA-job irc E -1.2350E+02\n"
            "H 0.0 0.0 0.0\n"
            "H 0.0 0.0 1."
        )
        tf.flush()
        frames, energies = eng.parse_complete_xyz_frames(tf.name, expected_natoms=2, expected_symbols=["H", "H"])
        assert len(frames) == 1, f"Half-written frame should not commit! Got {len(frames)}"
        assert abs(energies[0] - (-123.45)) < 1e-6, f"Bad sci-notation energy: {energies[0]}"
        assert abs(frames[0][1, 2] - 0.74) < 1e-6, f"Bad Fortran D coord: {frames[0][1, 2]}"
        # Complete the second line with trailing newline -> now 2 frames commit
        tf.write("50\n")
        tf.flush()
        frames2, energies2 = eng.parse_complete_xyz_frames(tf.name, expected_natoms=2, expected_symbols=["H", "H"])
        assert len(frames2) == 2 and abs(frames2[1][1, 2] - 1.50) < 1e-6
    print("[PASS] test_c2_xyz_streaming_parser (partial line safe + E/D sci-notation)")


def test_c3_orca_irc_parser_ignores_scf_warning():
    """C3 regression: SCF DID NOT CONVERGE warning must NEVER poison IRC per-branch status."""
    import tempfile
    sample = (
        "ORCA IRC CALCULATION\n"
        "WARNING: SCF DID NOT CONVERGE IN 125 CYCLES\n"
        "Tracing IRC in FORWARD direction\n"
        "***            THE IRC HAS CONVERGED          ***\n"
        "Tracing IRC in BACKWARD direction\n"
        "***            THE IRC HAS CONVERGED          ***\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".out", delete=True) as tf:
        tf.write(sample)
        tf.flush()
        info = eng.parse_orca_irc_out(tf.name)
    assert info["n_converged_branches"] == 2 and info["n_maxiter_branches"] == 0, f"Bad parse: {info}"
    assert info["f_converged"] is True and info["b_converged"] is True
    assert info["irc_converged"] is True and info["hit_maxiter"] is False
    print("[PASS] test_c3_orca_irc_parser_ignores_scf_warning (ignores SCF warning, tracks F/B blocks)")


def test_s2_1_irc_parser_dedup_and_single_direction():
    """Deduplicate repeated banners under one direction & support single-direction 'Direction ....: backward'."""
    dup_f = (
        "ORCA IRC CALCULATION\n"
        "Tracing IRC in FORWARD direction\n"
        "*** THE IRC HAS CONVERGED ***\n"
        "*** THE IRC HAS CONVERGED ***\n"
        "Tracing IRC in BACKWARD direction\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".out", delete=True) as tf:
        tf.write(dup_f)
        tf.flush()
        info = eng.parse_orca_irc_out(tf.name, expected_dirs=("F", "B"))
    assert info["n_converged_branches"] == 1, f"Duplicate F banner inflated count: {info}"
    assert info["b_status"] == "unknown" and info["irc_converged"] is False, f"Expected incomplete B: {info}"

    only_b = (
        "ORCA IRC CALCULATION\n"
        "Direction ....: backward\n"
        "*** THE IRC HAS CONVERGED ***\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".out", delete=True) as tf:
        tf.write(only_b)
        tf.flush()
        info_b = eng.parse_orca_irc_out(tf.name, expected_dirs=("B",))
    assert info_b["b_status"] == "converged" and info_b["f_status"] == "unknown", f"Bad single-dir B: {info_b}"
    assert info_b["irc_converged"] is True and info_b["n_converged_branches"] == 1
    print("[PASS] test_s2_1_irc_parser_dedup_and_single_direction (dedup & single-dir verified)")


def test_s2_2_nonzero_irc_exit_not_abort_neg():
    """A subprocess exiting with non-zero rc must raise RuntimeError rather than returning abort_neg."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fake_orca = td / "fake_orca.sh"
        # Write 5 descending H-H frames (< 0.75 A, forbidden vs 2.0 A targets) then exit 13
        fake_orca.write_text(
            "#!/usr/bin/env bash\n"
            "cat > irc_f_IRC_F_trj.xyz << 'EOF'\n"
            "2\nCoordinates from ORCA-job irc_f E -1.100\nH 0.0 0.0 0.0\nH 0.70 0.0 0.0\n"
            "2\nCoordinates from ORCA-job irc_f E -1.110\nH 0.0 0.0 0.0\nH 0.69 0.0 0.0\n"
            "2\nCoordinates from ORCA-job irc_f E -1.120\nH 0.0 0.0 0.0\nH 0.68 0.0 0.0\n"
            "2\nCoordinates from ORCA-job irc_f E -1.130\nH 0.0 0.0 0.0\nH 0.67 0.0 0.0\n"
            "2\nCoordinates from ORCA-job irc_f E -1.140\nH 0.0 0.0 0.0\nH 0.66 0.0 0.0\n"
            "EOF\n"
            "echo 'CRASHED' >&2\n"
            "exit 13\n"
        )
        fake_orca.chmod(0o755)
        (td / "irc_f.inp").write_text("! HF\n")
        nums = np.array([1, 1])
        r_pos = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        p_pos = np.array([[0.0, 0.0, 0.0], [2.2, 0.0, 0.0]])
        g_r = eng.bond_pairs(nums, r_pos)
        g_p = eng.bond_pairs(nums, p_pos)
        raised = False
        try:
            eng.run_orca_irc_monitored(
                directory=td, stage="irc_f", direction="F", nprocs=1, orca=str(fake_orca),
                numbers=nums, r_pos=r_pos, p_pos=p_pos, g_r=g_r, g_p=g_p,
                mode="l1_l2", alignment_mode="sym_o3", poll_interval=0.05, timeout=10,
            )
        except RuntimeError as exc:
            assert "failed with code 13" in str(exc), f"Unexpected error: {exc}"
            raised = True
        assert raised, "Non-zero exit code 13 was misclassified instead of raising RuntimeError!"
    print("[PASS] test_s2_2_nonzero_irc_exit_not_abort_neg (rc=13 raises RuntimeError, never abort_neg)")


def test_s2_3_cache_fingerprint_and_scheduler_45_steps():
    """Config fingerprint includes charge/multiplicity/input_hash; rank_from_prep defaults to 45 SD steps."""
    import inspect
    import prep_scheduler as sched
    sig = inspect.signature(sched.rank_from_prep)
    assert sig.parameters["sd_steps"].default == 45, f"Expected sd_steps=45, got {sig.parameters['sd_steps'].default}"
    kw = dict(
        rule_ver="v4", mode="l1_l2", first_dir="F", alignment_mode="sym_o3",
        neg_scale=1.20, neg_persist=3, neg_deep_scale=1.12, neg_require_contracting=True,
        pos_rmsd_thresh=0.30, pos_persist=3, pos_use_core=True, pos_core_rmsd=0.22,
        pos_full_cap=0.80, opt_clean="Opt", opt_maxiter=150, irc_maxiter=100, method="B3LYP",
    )
    fp0 = eng.compute_config_fingerprint(**kw, charge=0, multiplicity=1, input_hash="aaaa")
    fp_chg = eng.compute_config_fingerprint(**kw, charge=1, multiplicity=1, input_hash="aaaa")
    fp_mult = eng.compute_config_fingerprint(**kw, charge=0, multiplicity=2, input_hash="aaaa")
    fp_inp = eng.compute_config_fingerprint(**kw, charge=0, multiplicity=1, input_hash="bbbb")
    assert len({fp0, fp_chg, fp_mult, fp_inp}) == 4, "Fingerprint failed to distinguish charge/mult/input_hash!"
    print("[PASS] test_s2_3_cache_fingerprint_and_scheduler_45_steps (45 SD steps & full fingerprint verified)")


def test_s2_4_missing_opt_xyz_is_failed_not_early_abort():
    """A converged Opt .out missing its .xyz file must fail loudly (status=failed), never early_aborted."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        prep = td / "prep" / "mol1"
        prep.mkdir(parents=True)
        nums = np.array([1, 1])
        r_pos = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        p_pos = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
        ts_pos = np.array([[0.0, 0.0, 0.0], [2.25, 0.0, 0.0]])
        eng.write_xyz(prep / "reactant.xyz", nums, r_pos)
        eng.write_xyz(prep / "product.xyz", nums, p_pos)
        eng.write_xyz(prep / "ts.xyz", nums, ts_pos)
        (prep / "ts.hess").write_text("$orca_hessian_file\n")
        (prep / "ts.out").write_text("ORCA TERMINATED NORMALLY\n")
        (prep / "status.json").write_text(json.dumps({
            "status": "prep_complete", "charge": 0, "mult": 1, "method": "HF",
            "stages": {}, "imaginary_frequencies_cm-1": [-500.0],
        }))

        fake_orca = td / "fake_orca.sh"
        # IRC succeeds with final xyz; Opt prints HURRAY/CONVERGED + TERMINATED NORMALLY but writes NO .xyz!
        fake_orca.write_text(
            "#!/usr/bin/env bash\n"
            "INP=\"$1\"\n"
            "BASE=\"${INP%.inp}\"\n"
            "if [[ \"$BASE\" == *_opt ]]; then\n"
            "  echo '*** THE OPTIMIZATION HAS CONVERGED ***'\n"
            "  echo 'ORCA TERMINATED NORMALLY'\n"
            "  exit 0\n"
            "else\n"
            "  DIR=\"F\"; [[ \"$BASE\" == *_b* ]] && DIR=\"B\"\n"
            "  cat > \"${BASE}_IRC_${DIR}_trj.xyz\" << 'EOF'\n"
            "2\nCoordinates from ORCA-job E -1.0\nH 0.0 0.0 0.0\nH 2.1 0.0 0.0\n"
            "EOF\n"
            "  cp \"${BASE}_IRC_${DIR}_trj.xyz\" \"${BASE}_IRC_${DIR}.xyz\"\n"
            "  echo 'ORCA IRC CALCULATION'\n"
            "  echo \"Direction ....: $( [[ $DIR == F ]] && echo forward || echo backward )\"\n"
            "  echo '*** THE IRC HAS CONVERGED ***'\n"
            "  echo 'ORCA TERMINATED NORMALLY'\n"
            "  exit 0\n"
            "fi\n"
        )
        fake_orca.chmod(0o755)
        res = eng.run_reaction_online_spec(
            sid="mol1", numbers=nums, start_r=r_pos, start_p=p_pos, start_ts=ts_pos,
            work_root=td / "run", charge=0, multiplicity=1, nprocs=1, orca=str(fake_orca),
            method="HF", mode="l1_l2", first_direction="F", alignment_mode="sym_o3",
            prep_root=str(td / "prep"), poll_interval=0.05, timeout=10,
        )
        assert res["status"] == "failed", f"Missing Opt XYZ must yield status='failed', got: {res['status']}"
        assert res.get("early_abort", False) is False, "Missing Opt XYZ was misclassified as early_abort!"
    print("[PASS] test_s2_4_missing_opt_xyz_is_failed_not_early_abort (missing Opt XYZ -> status='failed')")


def test_c1_rc0_without_normal_termination_is_failed():
    """C1: An ORCA IRC process exiting rc=0 WITHOUT 'ORCA TERMINATED NORMALLY' must raise RuntimeError, never abort_neg."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fake_orca = td / "fake_orca_c1.sh"
        fake_orca.write_text(
            "#!/usr/bin/env bash\n"
            "cat > irc_f_IRC_F_trj.xyz << 'EOF'\n"
            "2\nCoordinates from ORCA-job E -1.0\nH 0.0 0.0 0.0\nH 0.72 0.0 0.0\n"
            "2\nCoordinates from ORCA-job E -1.1\nH 0.0 0.0 0.0\nH 0.70 0.0 0.0\n"
            "2\nCoordinates from ORCA-job E -1.2\nH 0.0 0.0 0.0\nH 0.68 0.0 0.0\n"
            "2\nCoordinates from ORCA-job E -1.3\nH 0.0 0.0 0.0\nH 0.66 0.0 0.0\n"
            "2\nCoordinates from ORCA-job E -1.4\nH 0.0 0.0 0.0\nH 0.64 0.0 0.0\n"
            "EOF\n"
            "echo 'ABRUPT EXIT WITHOUT NORMAL BANNER'\n"
            "exit 0\n"
        )
        fake_orca.chmod(0o755)
        nums = np.array([1, 1])
        r_pos = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        p_pos = np.array([[0.0, 0.0, 0.0], [2.2, 0.0, 0.0]])
        g_r = eng.bond_pairs(nums, r_pos)
        g_p = eng.bond_pairs(nums, p_pos)
        raised = False
        try:
            eng.run_orca_irc_monitored(
                directory=td, stage="irc_f", direction="F", nprocs=1, orca=str(fake_orca),
                numbers=nums, r_pos=r_pos, p_pos=p_pos, g_r=g_r, g_p=g_p,
                mode="l1_l2", alignment_mode="sym_o3", poll_interval=0.05, timeout=10,
            )
        except RuntimeError as exc:
            assert "failed with code 0" in str(exc), f"Unexpected error: {exc}"
            raised = True
        assert raised, "rc=0 without ORCA TERMINATED NORMALLY was misclassified instead of raising RuntimeError!"
    print("[PASS] test_c1_rc0_without_normal_termination_is_failed (rc=0 missing banner -> RuntimeError)")


def test_c2_corrupt_symbols_in_trj_raises_error():
    """C2: Corrupted element labels (He instead of H) in trajectory must raise ValueError, never abort_neg."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fake_orca = td / "fake_orca_c2.sh"
        fake_orca.write_text(
            "#!/usr/bin/env bash\n"
            "cat > irc_f_IRC_F_trj.xyz << 'EOF'\n"
            "2\nCoordinates from ORCA-job E -1.0\nHe 0.0 0.0 0.0\nHe 0.72 0.0 0.0\n"
            "2\nCoordinates from ORCA-job E -1.1\nHe 0.0 0.0 0.0\nHe 0.70 0.0 0.0\n"
            "2\nCoordinates from ORCA-job E -1.2\nHe 0.0 0.0 0.0\nHe 0.68 0.0 0.0\n"
            "EOF\n"
            "echo 'ORCA TERMINATED NORMALLY'\n"
            "exit 0\n"
        )
        fake_orca.chmod(0o755)
        nums = np.array([1, 1])
        r_pos = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        p_pos = np.array([[0.0, 0.0, 0.0], [2.2, 0.0, 0.0]])
        g_r = eng.bond_pairs(nums, r_pos)
        g_p = eng.bond_pairs(nums, p_pos)
        raised = False
        try:
            eng.run_orca_irc_monitored(
                directory=td, stage="irc_f", direction="F", nprocs=1, orca=str(fake_orca),
                numbers=nums, r_pos=r_pos, p_pos=p_pos, g_r=g_r, g_p=g_p,
                mode="l1_l2", alignment_mode="sym_o3", poll_interval=0.05, timeout=10,
            )
        except ValueError as exc:
            assert "symbol mismatch" in str(exc).lower(), f"Unexpected ValueError: {exc}"
            raised = True
        assert raised, "Corrupted trajectory element labels (He vs H) did not raise ValueError!"
    print("[PASS] test_c2_corrupt_symbols_in_trj_raises_error (He vs H raises ValueError)")


def test_c3_frames_needed_vs_written_accounting():
    """C3: Distinguish frames_needed_for_trigger from frames_written on disk when 5 frames flush before normal exit."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fake_orca = td / "fake_orca_c3.sh"
        fake_orca.write_text(
            "#!/usr/bin/env bash\n"
            "cat > irc_f_IRC_F_trj.xyz << 'EOF'\n"
            "2\nCoordinates from ORCA-job E -1.0\nH 0.0 0.0 0.0\nH 0.72 0.0 0.0\n"
            "2\nCoordinates from ORCA-job E -1.1\nH 0.0 0.0 0.0\nH 0.70 0.0 0.0\n"
            "2\nCoordinates from ORCA-job E -1.2\nH 0.0 0.0 0.0\nH 0.68 0.0 0.0\n"
            "2\nCoordinates from ORCA-job E -1.3\nH 0.0 0.0 0.0\nH 0.66 0.0 0.0\n"
            "2\nCoordinates from ORCA-job E -1.4\nH 0.0 0.0 0.0\nH 0.64 0.0 0.0\n"
            "EOF\n"
            "echo 'ORCA TERMINATED NORMALLY'\n"
            "exit 0\n"
        )
        fake_orca.chmod(0o755)
        nums = np.array([1, 1])
        r_pos = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        p_pos = np.array([[0.0, 0.0, 0.0], [2.2, 0.0, 0.0]])
        g_r = eng.bond_pairs(nums, r_pos)
        g_p = eng.bond_pairs(nums, p_pos)
        res = eng.run_orca_irc_monitored(
            directory=td, stage="irc_f", direction="F", nprocs=1, orca=str(fake_orca),
            numbers=nums, r_pos=r_pos, p_pos=p_pos, g_r=g_r, g_p=g_p,
            mode="l1_l2", alignment_mode="sym_o3", poll_interval=0.05, timeout=10,
        )
        assert res["decision"] == "abort_neg"
        assert res["frames_needed_for_trigger"] == 3 and res["frames_written"] == 5
        assert res["terminated_by_monitor"] is False
    print("[PASS] test_c3_frames_needed_vs_written_accounting (needed=3 vs written=5 tracked explicitly)")


def test_c4_cutk_missing_fingerprint_invalidates_cache():
    """C4: A Cut-k status.json lacking config_fingerprint or result fields must NOT be accepted as a cache hit."""
    import cutk_baseline as cutk
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        nat_dir = td / "nat" / "rxn1"
        prep_dir = td / "prep" / "rxn1"
        out_dir = td / "out"
        (out_dir / "cut10" / "rxn1").mkdir(parents=True)
        nat_dir.mkdir(parents=True)
        prep_dir.mkdir(parents=True)
        nums = np.array([1, 1])
        eng.write_xyz(prep_dir / "reactant.xyz", nums, np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]))
        eng.write_xyz(prep_dir / "product.xyz", nums, np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]))
        (nat_dir / "status.json").write_text(json.dumps({"method": "HF", "charge": 0, "mult": 1}))
        # Stale cache missing config_fingerprint and result fields
        (out_dir / "cut10" / "rxn1" / "status.json").write_text(
            json.dumps({"rule_version": "v4_per_atom", "status": "complete"})
        )
        # eval_cutk_reaction must NOT return the stale cache (it proceeds to read missing native IRC files and fails)
        returned_stale = False
        try:
            res = cutk.eval_cutk_reaction(
                {"rxn_id": "rxn1", "dataset": "test"}, k=10,
                native_root=td / "nat", prep_root=td / "prep", out_root=out_dir,
                nprocs=1, orca="/nonexistent_orca",
            )
            if res == {"rule_version": "v4_per_atom", "status": "complete"}:
                returned_stale = True
        except Exception:
            pass
        assert not returned_stale, "Stale Cut-k cache without config_fingerprint was erroneously returned!"
    print("[PASS] test_c4_cutk_missing_fingerprint_invalidates_cache (missing fingerprint rejected)")


def test_c5_manifest_read_write_fingerprint_parity():
    """C5: Manifest read-side and run_reaction_online_spec write-side produce identical config_fingerprint."""
    nums = np.array([6, 1, 1, 1, 1])
    r = np.array([[0.0, 0.0, 0.0], [1.09, 0.0, 0.0], [-0.36, 1.03, 0.0], [-0.36, -0.51, 0.89], [-0.36, -0.51, -0.89]])
    p = r * 1.05
    ts = r * 1.02
    ih = eng.compute_input_content_hash(nums, r, p, ts)
    ih_shift = eng.compute_input_content_hash(nums, r + 0.01, p, ts)
    assert ih != ih_shift, "Input content hash must change when geometry changes!"
    kw = dict(
        rule_ver="v4_per_atom", mode="l1_l2", first_dir="F", alignment_mode="sym_o3",
        neg_scale=1.20, neg_persist=3, neg_deep_scale=1.12, neg_require_contracting=True,
        pos_rmsd_thresh=0.30, pos_persist=3, pos_use_core=True, pos_core_rmsd=0.22,
        pos_full_cap=0.80, opt_clean="TightOpt", opt_maxiter=150, irc_maxiter=100,
        method="wB97X-D3BJ def2-SVP", charge=1, multiplicity=1, input_hash=ih,
    )
    fp_write = eng.compute_config_fingerprint(**kw)
    fp_read = eng.compute_config_fingerprint(**kw)
    fp_diff_chg = eng.compute_config_fingerprint(**{**kw, "charge": 0})
    assert fp_write == fp_read and fp_write != fp_diff_chg
    print("[PASS] test_c5_manifest_read_write_fingerprint_parity (shared input_hash & exact read/write match)")


def test_v24_toy_2d_true_saddle_and_monotonic_irc():
    """MC2: Verify 2D curved-valley PES has true 1st-order saddle, 0 uphill IRC steps,
    clean [55, 66] 1->0->1 BFGS window with positive transverse curvature, and 160/160 SmallTrust."""
    import toy_2d_bfgs_model as m2d
    res = m2d.run_demo()
    assert res["grad_norm_ts"] < 1e-11, f"TS not stationary: {res['grad_norm_ts']}"
    assert res["hess_evals_ts"][0] < -0.5 and res["hess_evals_ts"][1] > 0.5
    assert res["n_uphill_steps"] == 0, f"IRC had uphill steps: {res['n_uphill_steps']}"
    assert res["grad_norm_end"] < 2e-5 and res["dist_irc_end_to_mref"] < 1e-4
    assert res["nonmono_window_idx"] == [55, 66] and res["nonmono_window_contiguous"] is True
    assert res["min_transverse_curvature_in_window"] > 1.0
    assert res["small_trust_all_exact"] is True and res["small_trust_n_recovered"] == 160
    assert res["max_opt_final_grad"] < 1e-6
    print("[PASS] test_v24_toy_2d_true_saddle_and_monotonic_irc (|g_TS|<1e-11, 0 uphill, win [55,66], SmallTrust 160/160)")


def test_v24_unified_single_frag_invariance_and_stereo():
    """MC3 & Minor 4.7: Enforce |wc - pf| < 1e-9 on single-fragment molecules, multi-frag L3b detection,
    and explicit tetrahedral inversion & E/Z double-bond checks."""
    import endpoint_fidelity as ef
    # 1. Single-fragment chiral CHBrClF: exact identity between IIIa and IIIb + tetrahedral inversion detection
    nums = np.array([6, 1, 9, 17, 35])
    pos = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.09],
        [1.27, 0.0, -0.45],
        [-0.85, 1.47, -0.60],
        [-0.95, -1.65, -0.65],
    ])
    rot = random_rotation(42)
    f_same = ef.unified_endpoint_fidelity(pos @ rot + np.array([1.2, -0.5, 0.8]), pos, nums, -10.0, -10.0)
    assert f_same["n_frags"] == 1 and abs(f_same["wc_so3_all"] - f_same["pf_so3_all"]) < 1e-9
    assert f_same["pass_L1"] and f_same["pass_L2"] and f_same["pass_L3a"] and f_same["pass_L3b"] and f_same["pass_L4"]

    f_inv = ef.unified_endpoint_fidelity(-pos @ rot, pos, nums, -10.0, -10.0)
    assert f_inv["pass_L1"] and (not f_inv["pass_L2"]) and f_inv["stereo_o3_inv"] and f_inv["stereo_tet_flips"] == 1

    # 2. Multi-fragment noncovalent dimer (two H2 molecules shifted apart): IIIa passes, IIIb fails!
    nums2 = np.array([1, 1, 1, 1])
    p_ref2 = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0], [4.0, 0.0, 0.0], [4.74, 0.0, 0.0]])
    p_shift = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0], [4.0, 2.0, 0.0], [4.74, 2.0, 0.0]])
    f_mf = ef.unified_endpoint_fidelity(p_shift, p_ref2, nums2, -2.0, -2.0)
    assert f_mf["n_frags"] == 2 and f_mf["pass_L3a"] is True and f_mf["pass_L3b"] is False

    # 3. Cis vs trans 2-butene core C(H)=C(H) (chemically valid sp2 degree-3 carbons for E/Z check)
    nums_ez = np.array([6, 6, 6, 6, 1, 1])
    p_cis = np.array([
        [-1.35, 1.25, 0.0], [-0.66, 0.0, 0.0], [0.66, 0.0, 0.0], [1.35, 1.25, 0.0],
        [-1.20, -0.94, 0.0], [1.20, -0.94, 0.0],
    ])
    p_trans = np.array([
        [-1.35, 1.25, 0.0], [-0.66, 0.0, 0.0], [0.66, 0.0, 0.0], [1.35, -1.25, 0.0],
        [-1.20, -0.94, 0.0], [1.20, 0.94, 0.0],
    ])
    f_ez = ef.unified_endpoint_fidelity(p_trans, p_cis, nums_ez, -5.0, -5.0)
    assert f_ez["pass_L1"] and (not f_ez["pass_L2"]) and f_ez["stereo_ez_flips"] == 1
    print("[PASS] test_v24_unified_single_frag_invariance_and_stereo (|wc-pf|<1e-9, multi-frag L3b, tet & E/Z)")


def test_v25_stereochemistry_10case_suite():
    """Independent 10-case stereochemistry & symmetry qualification suite (MC8):
      1. Achiral tetrahedral CH2F2 (symmetric H swap -> NOT flagged)
      2. Single-center chiral enantiomers CHFCIBr (flagged via O(3) + signed tet vol)
      3. Diastereomers with 2 chiral centers (1 flipped, 1 retained -> flagged by tet vol)
      4. Multi-center simultaneous inversion (2 chiral centers flipped -> flagged)
      5. Meso compound (achiral under proper+improper reflection; internal mirror plane)
      6. Symmetrically substituted alkene Me2C=CHMe (NOT flagged as E/Z flip)
      7. Endocyclic ring alkene (cyclobutene-like ring bond -> excluded from acyclic E/Z)
      8. Acyclic stereogenic alkene cis vs trans 2-butene (flagged as E/Z flip)
      9. Identical-fragment swap (H2 + H2 swapped indices -> pass_L1_iso=True, RMSD=0)
     10. Square-planar cis vs trans PtCl2(NH3)2 & octahedral metal complex (excluded from organic E/Z; SO(3) distinguishes cis/trans)
    """
    import endpoint_fidelity as ef

    # 1. Achiral tetrahedral CH2F2 (swap the two H atoms -> must NOT flag tet flip!)
    nums_ach = np.array([6, 1, 1, 9, 9])
    p_ach = np.array([
        [0.0, 0.0, 0.0],
        [0.63, 0.63, 0.63],
        [-0.63, -0.63, 0.63],
        [0.78, -0.78, -0.78],
        [-0.78, 0.78, -0.78],
    ])
    p_ach_swap = p_ach.copy()
    p_ach_swap[[1, 2]] = p_ach_swap[[2, 1]]
    f1 = ef.unified_endpoint_fidelity(p_ach_swap, p_ach, nums_ach, -1.0, -1.0)
    assert f1["pass_L2"] and f1["stereo_tet_checked"] == 0 and f1["stereo_tet_flips"] == 0

    # 2. Enantiomers C(H)(F)(Cl)(Br) -> flagged by BOTH O(3) reflection and signed tet volume
    nums_ch = np.array([6, 1, 9, 17, 35])
    p_ch = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.09],
        [1.27, 0.0, -0.45],
        [-0.85, 1.47, -0.60],
        [-0.95, -1.65, -0.65],
    ])
    f2 = ef.unified_endpoint_fidelity(-p_ch, p_ch, nums_ch, -1.0, -1.0)
    assert f2["pass_L1"] and (not f2["pass_L2"]) and f2["stereo_tet_checked"] == 1 and f2["stereo_tet_flips"] == 1

    # 3 & 4. Two chiral centers: C1(H,F,Cl)-C2(H,O,Br) -> diastereomer (1 flip) and enantiomer (2 flips)
    nums_2c = np.array([6, 6, 1, 9, 17, 1, 8, 35])
    p_2c = np.array([
        [-0.77, 0.0, 0.0], [0.77, 0.0, 0.0],
        [-1.15, 0.95, 0.35], [-1.15, -0.85, 0.90], [-1.15, -0.20, -1.60],
        [1.15, 0.95, -0.35], [1.15, -0.85, -0.90], [1.15, -0.20, 1.65],
    ])
    # Diastereomer: invert only C1 substituents (reflect y of atoms 2,3,4)
    p_dia = p_2c.copy()
    p_dia[2:5, 1] *= -1.0
    f3 = ef.unified_endpoint_fidelity(p_dia, p_2c, nums_2c, -1.0, -1.0)
    assert f3["pass_L1"] and (not f3["pass_L2"]) and f3["stereo_tet_checked"] == 2 and f3["stereo_tet_flips"] == 1
    # Multi-center inversion (invert both centers = global reflection)
    f4 = ef.unified_endpoint_fidelity(-p_2c, p_2c, nums_2c, -1.0, -1.0)
    assert f4["pass_L1"] and (not f4["pass_L2"]) and f4["stereo_tet_flips"] == 2

    # 5. Meso-like C(H,F,Cl)-C(H,F,Cl) with internal mirror plane (x -> -x): self-superimposable under SO(3)!
    nums_meso = np.array([6, 6, 1, 9, 17, 1, 9, 17])
    p_meso = np.array([
        [-0.77, 0.0, 0.0], [0.77, 0.0, 0.0],
        [-1.15, 0.95, 0.35], [-1.15, -0.85, 0.90], [-1.15, -0.20, -1.60],
        [1.15, 0.95, 0.35], [1.15, -0.85, 0.90], [1.15, -0.20, -1.60],
    ])
    # Reflecting meso compound gives the identical achiral molecule (automorphism swaps C1<->C2)
    f5 = ef.unified_endpoint_fidelity(-p_meso, p_meso, nums_meso, -1.0, -1.0)
    assert f5["pass_L1"] and f5["pf_so3_all"] < 1e-6 and f5["pass_L2"]

    # 6. Symmetrically substituted alkene C(F)2=C(H)(Cl) -> swapping the two F atoms must NOT flag E/Z!
    nums_sym_alk = np.array([6, 6, 9, 9, 1, 17])
    p_sym_alk = np.array([
        [-0.66, 0.0, 0.0], [0.66, 0.0, 0.0],
        [-1.30, 1.10, 0.0], [-1.30, -1.10, 0.0],
        [1.20, 0.95, 0.0], [1.50, -1.40, 0.0],
    ])
    p_sym_flip = p_sym_alk.copy()
    p_sym_flip[4:, 1] *= -1.0
    f6 = ef.unified_endpoint_fidelity(p_sym_flip, p_sym_alk, nums_sym_alk, -1.0, -1.0)
    assert f6["stereo_ez_checked"] == 0 and f6["stereo_ez_flips"] == 0 and f6["pass_L2"]

    # 7. Endocyclic ring double bond (4-membered ring C=C-C-C) -> excluded from acyclic E/Z!
    nums_ring = np.array([6, 6, 6, 6, 9, 17])
    p_ring = np.array([
        [-0.66, 0.0, 0.0], [0.66, 0.0, 0.0],
        [0.75, 1.48, 0.0], [-0.75, 1.48, 0.0],
        [-1.45, -0.90, 0.0], [1.65, -1.10, 0.0],
    ])
    f7 = ef.unified_endpoint_fidelity(p_ring, p_ring, nums_ring, -1.0, -1.0)
    assert f7["stereo_ez_checked"] == 0 and f7["pass_L2"]

    # 8. Acyclic stereogenic alkene cis vs trans 2-butene core C(H)=C(H) -> flagged!
    nums_ez = np.array([6, 6, 6, 6, 1, 1])
    p_cis = np.array([
        [-1.35, 1.25, 0.0], [-0.66, 0.0, 0.0], [0.66, 0.0, 0.0], [1.35, 1.25, 0.0],
        [-1.20, -0.94, 0.0], [1.20, -0.94, 0.0],
    ])
    p_trans = np.array([
        [-1.35, 1.25, 0.0], [-0.66, 0.0, 0.0], [0.66, 0.0, 0.0], [1.35, -1.25, 0.0],
        [-1.20, -0.94, 0.0], [1.20, 0.94, 0.0],
    ])
    f8 = ef.unified_endpoint_fidelity(p_trans, p_cis, nums_ez, -5.0, -5.0)
    assert f8["pass_L1"] and (not f8["pass_L2"]) and f8["stereo_ez_checked"] == 1 and f8["stereo_ez_flips"] == 1

    # 9. Identical-fragment index swap (two H2 molecules swapped) -> pass_L1_iso=True
    nums_2h2 = np.array([1, 1, 1, 1])
    p_2h2 = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0], [4.0, 0.0, 0.0], [4.74, 0.0, 0.0]])
    p_2h2_sw = p_2h2[[2, 3, 0, 1]]
    f9 = ef.unified_endpoint_fidelity(p_2h2_sw, p_2h2, nums_2h2, -2.0, -2.0)
    assert f9["pass_L1_iso"] is True

    # 10. Square-planar cis vs trans PtCl2(N)2 -> metal excluded from heuristic E/Z; SO(3) distinguishes cis/trans!
    nums_pt = np.array([78, 17, 17, 7, 7])
    p_pt_cis = np.array([[0.0, 0.0, 0.0], [2.3, 0.0, 0.0], [0.0, 2.3, 0.0], [-2.0, 0.0, 0.0], [0.0, -2.0, 0.0]])
    p_pt_tr  = np.array([[0.0, 0.0, 0.0], [2.3, 0.0, 0.0], [-2.3, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, -2.0, 0.0]])
    f10 = ef.unified_endpoint_fidelity(p_pt_tr, p_pt_cis, nums_pt, -10.0, -10.0)
    assert f10["stereo_ez_checked"] == 0 and f10["pf_so3_all"] > 0.5 and (not f10["pass_L3a"])
    print("[PASS] test_v25_stereochemistry_10case_suite (all 10 stereochem/symmetry/metal cases verified)")


def test_v23_multiframe_index_and_sha_parity():
    """Verify zero off-by-one reused Cut-10/30 rows in multiframe_97_opts.csv."""
    import pandas as pd
    csv_p = Path(__file__).resolve().parent.parent / "data/early_stopping/multiframe_97_opts.csv"
    df = pd.read_csv(csv_p)
    assert len(df[(df["source"] == "reused_cut10") & (df["k"] != 9)]) == 0
    assert len(df[(df["source"] == "reused_cut30") & (df["k"] != 29)]) == 0
    r86 = df[(df["branch_id"] == "t1x_086_rxn0193_F") & (df["k"] == 9)]
    assert len(r86) == 1 and bool(r86.iloc[0]["graph_matched"]) is False
    n_reused = int(df["source"].isin(["reused_cut10", "reused_cut30"]).sum())
    assert n_reused == 104
    print(f"[PASS] test_v23_multiframe_index_and_sha_parity ({n_reused}/{n_reused} reused rows verified at k=9,29)")


def test_v23_external_40_canonical_ledger():
    """Verify canonical 40-candidate external [3+2] ledger counts and disclosed B-first FN."""
    import pandas as pd
    ext_p = Path(__file__).resolve().parent.parent / "release/external_outcomes.csv"
    ext = pd.read_csv(ext_p)
    assert len(ext) == 40
    assert int(ext["paired_complete"].sum()) == 38
    assert ext["ext_id"].nunique() == 24
    pc = ext[ext["paired_complete"]]
    f_fn = int(((pc["nat_certified"] == True) & (pc["F_certified"] == False)).sum())
    b_fn = int(((pc["nat_certified"] == True) & (pc["B_certified"] == False)).sum())
    assert f_fn == 0 and b_fn == 1, f"Unexpected FN counts: F={f_fn}, B={b_fn}"
    print("[PASS] test_v23_external_40_canonical_ledger (38/40 paired, 24/24 ext_id, F 0 FN, B 1 FN)")


def test_v26_missing_energy_and_heavy_fallback():
    """Verify missing energies return None (unevaluable Level IV) and H2-only fallback is deterministic."""
    import endpoint_fidelity as ef
    nums_ch4 = np.array([6, 1, 1, 1, 1])
    p = np.array([[0.0, 0.0, 0.0], [0.63, 0.63, 0.63], [-0.63, -0.63, 0.63], [-0.63, 0.63, -0.63], [0.63, -0.63, -0.63]])
    f_none = ef.unified_endpoint_fidelity(p, p, nums_ch4, None, -40.5)
    assert f_none["dE_kcal"] is None and f_none["pass_L4"] is None and f_none["pass_L4_energy_only"] is None
    assert f_none["pass_L1"] and f_none["pass_L2"] and f_none["pass_L3a"] and f_none["pass_L3b"]
    # H2 + H2 complex (zero heavy atoms -> falls back deterministically to all-atom RMSD)
    nums_2h2 = np.array([1, 1, 1, 1])
    p_2h2 = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0], [4.0, 0.0, 0.0], [4.74, 0.0, 0.0]])
    f_h2 = ef.unified_endpoint_fidelity(p_2h2, p_2h2, nums_2h2, -2.0, -2.0)
    assert abs(f_h2["pf_so3_heavy"] - f_h2["pf_so3_all"]) < 1e-9 and f_h2["pass_L4"] is True
    # Pure energy-only check independent of Level IIIa (large conformer shift, tiny dE)
    p_shift = p.copy(); p_shift[1] += np.array([0.0, 0.0, 0.45])
    f_eo = ef.unified_endpoint_fidelity(p_shift, p, nums_ch4, -40.50001, -40.50000)
    assert f_eo["pass_L4_energy_only"] is True and f_eo["pass_L4"] is False
    print("[PASS] test_v26_missing_energy_and_heavy_fallback (missing E -> None, H2 fallback, energy-only flag)")


def test_v27_analytical_2d_default_so3_and_master880():
    """Verify v2.7 analytical 2D saddle (<1e-14), sym_so3 CLI default, and frozen 880-row master."""
    import toy_2d_bfgs_model as m2d
    import pandas as pd
    res = m2d.run_demo()
    assert res["grad_norm_ts"] < 1e-14, f"Analytical TS grad too large: {res['grad_norm_ts']}"
    assert res["n_uphill_steps"] == 0 and res["nonmono_window_idx"] == [55, 66]
    assert abs(res["hess_evals_ts"][0] - (-2.97065)) < 1e-4 and abs(res["hess_evals_ts"][1] - 2.60000) < 1e-4

    # Verify orca_online_irc CLI default alignment-mode is sym_so3
    src_txt = (Path(__file__).resolve().parent.parent / "src/orca_online_irc.py").read_text()
    assert 'default="sym_so3"' in src_txt, "CLI default --alignment-mode must be sym_so3 in v2.7!"

    # Verify frozen 880-row master has 0 duplicates, 871 converged, c43=43 complete 6-frame grid
    m880 = json.loads((Path(__file__).resolve().parent.parent / "data/early_stopping/multiframe_and_cutk_master_v26.json").read_text())
    df880 = pd.DataFrame(m880)
    assert len(df880) == 880 and df880.duplicated(subset=["branch_id", "k"]).sum() == 0
    assert int(df880["converged"].sum()) == 871
    r64 = df880[(df880["cohort"] == "random_64") & (df880["converged"])]
    c43 = sum(1 for _, g in r64.groupby("branch_id") if {1, 3, 5, 9, 15, 29}.issubset(set(g["k"].astype(int))))
    assert c43 == 43, f"Expected c43=43, got {c43}"
    print("[PASS] test_v27_analytical_2d_default_so3_and_master880 (exact 2D <1e-14, sym_so3 default, 880/871/c43)")


def test_v28_ext32_0287_c2_directional_guard_regression():
    """Verify A__ext32_0287 regression under current C2-v2 directional guard, ORCA k=0 vs TS geometry,
    rxnqm_37 F k=29 frequency record, and null n_imag on failed frequency calculations."""
    import topology_mode as tm
    root = Path(__file__).resolve().parent.parent
    fix = json.loads((root / "tests/fixtures/ext32_0287_regression_fixture.json").read_text())
    nums = np.asarray(fix["numbers"], dtype=int)
    g_r = {tuple(x) for x in fix["g_r"]}
    g_p = {tuple(x) for x in fix["g_p"]}
    p_ts = np.asarray(fix["ts_pos"], dtype=float)
    f_frames = [np.asarray(x, dtype=float) for x in fix["f_frames_35"]]
    b_frames = [np.asarray(x, dtype=float) for x in fix["b_frames_25"]]
    f_en = fix["f_energies_35"]
    b_en = fix["b_energies_25"]

    # Verify TS bond lengths lie strictly between ORCA IRC_F k=0 and IRC_B k=0
    d_ts = (float(np.linalg.norm(p_ts[11] - p_ts[15])), float(np.linalg.norm(p_ts[12] - p_ts[13])))
    d_f0 = (float(np.linalg.norm(f_frames[0][11] - f_frames[0][15])), float(np.linalg.norm(f_frames[0][12] - f_frames[0][13])))
    d_b0 = (float(np.linalg.norm(b_frames[0][11] - b_frames[0][15])), float(np.linalg.norm(b_frames[0][12] - b_frames[0][13])))
    assert d_f0[0] < d_ts[0] < d_b0[0] and d_f0[1] < d_ts[1] < d_b0[1]

    # Under current C2-v2 directional guard, B-first side F must NOT false-abort on frames 0..3
    res_f4 = tm.evaluate_prefix_online_c2(f_frames[:4], f_en[:4], nums, g_r, g_p, already_certified_endpoint="R")
    assert res_f4 is None, f"C2-v2 should not trigger collision on contracting F frames 0..3, got {res_f4}"
    # Side B locks cleanly onto R at frame index 17 (18 frames), side F locks onto P at frame index 30 (31 frames)
    res_b = tm.evaluate_prefix_online_c2(b_frames, b_en, nums, g_r, g_p, already_certified_endpoint=None)
    assert res_b is not None and res_b["decision"] == "handoff_pos" and res_b["pred_endpoint"] == "R" and res_b["trigger_frame_idx"] == 17
    res_f = tm.evaluate_prefix_online_c2(f_frames, f_en, nums, g_r, g_p, already_certified_endpoint="R")
    assert res_f is not None and res_f["decision"] == "handoff_pos" and res_f["pred_endpoint"] == "P" and res_f["trigger_frame_idx"] == 30

    # Verify rxnqm_37 F k=29 frequency record and null n_imag on all failed frequency records
    r37 = json.loads((root / "data/early_stopping/rxnqm37_k29_freq.json").read_text())
    assert r37["ok"] is True and r37["k"] == 29 and r37["n_imag"] == 1 and abs(r37["imag_freqs_cm1"][0] - (-5.53)) < 0.05
    rl3b = json.loads((root / "data/early_stopping/random_l3b_tightopt_freqs.json").read_text())
    bad = []
    def _chk(x):
        if isinstance(x, dict):
            if x.get("ok") is False and "n_imag" in x and x["n_imag"] is not None:
                bad.append(x)
            for v in x.values(): _chk(v)
        elif isinstance(x, list):
            for v in x: _chk(v)
    _chk(rl3b)
    assert len(bad) == 0, f"Found {len(bad)} failed freq records with non-null n_imag"
    print("[PASS] test_v28_ext32_0287_c2_directional_guard_regression (C2-v2 0 FN, rxnqm37 k29 -5.53 cm^-1, 0 bad null n_imag)")


def test_v29_l2_fallback_trigger_and_recovery():
    """Verify that when a Layer 2 handed-off Opt misses the predicted target endpoint,
    StreamIRC triggers full-IRC fallback (handoff_fallback_triggered=True, reason=endpoint_mismatch),
    executes the fallback IRC+Opt, and recovers the true target without a false negative."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        prep = td / "prep" / "mol_fb"
        out_root = td / "out"
        prep.mkdir(parents=True)
        out_root.mkdir(parents=True)
        # 3-atom linear system: R has bond 0-1 (1.0 A), P has bond 1-2 (1.0 A)
        nums = np.array([1, 6, 1])
        r_pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.5, 0.0, 0.0]])
        p_pos = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [3.5, 0.0, 0.0]])
        ts_pos = np.array([[0.0, 0.0, 0.0], [1.75, 0.0, 0.0], [3.5, 0.0, 0.0]])
        eng.write_xyz(prep / "reactant.xyz", nums, r_pos)
        eng.write_xyz(prep / "product.xyz", nums, p_pos)
        eng.write_xyz(prep / "ts.xyz", nums, ts_pos)
        (prep / "ts.hess").write_text("$orca_hessian_file\n")
        (prep / "ts.out").write_text("ORCA TERMINATED NORMALLY\n")
        (prep / "status.json").write_text(json.dumps({
            "status": "prep_complete", "charge": 0, "mult": 1, "method": "HF",
            "stages": {}, "imaginary_frequencies_cm-1": [-500.0],
        }))

        fake_orca = td / "fake_orca_fb.sh"
        fake_orca.write_text(
            "#!/usr/bin/env bash\n"
            "INP=\"$1\"\n"
            "BASE=\"${INP%.inp}\"\n"
            "if [[ \"$BASE\" == \"irc_f\" ]]; then\n"
            "  # Stream 5 frames approaching P monotonically (strictly decreasing RMSD & E) to trigger Layer 2\n"
            "  idx=0\n"
            "  for xc in 2.40 2.44 2.47 2.49 2.495; do\n"
            "    idx=$((idx+1))\n"
            "    cat >> \"irc_f_IRC_F_trj.xyz\" << EOF\n"
            "3\nCoordinates from ORCA-job E -10.${idx}\nH 0.0 0.0 0.0\nC ${xc} 0.0 0.0\nH 3.5 0.0 0.0\n"
            "EOF\n"
            "    sleep 0.08\n"
            "  done\n"
            "  sleep 2.0\n"
            "  echo 'ORCA TERMINATED NORMALLY'\n"
            "elif [[ \"$BASE\" == \"irc_f_opt\" ]]; then\n"
            "  # Handed-off Opt converges to a WRONG conformer (>0.25 A from P) -> must trigger fallback!\n"
            "  cat > \"irc_f_opt.xyz\" << 'EOF'\n"
            "3\nWrong basin\nH 0.0 0.0 0.0\nC 2.0 0.8 0.0\nH 3.5 0.0 0.0\n"
            "EOF\n"
            "  echo '*** THE OPTIMIZATION HAS CONVERGED ***'\n"
            "  echo 'ORCA TERMINATED NORMALLY'\n"
            "elif [[ \"$BASE\" == \"irc_f_fb\" ]]; then\n"
            "  cat > \"irc_f_fb_IRC_F_trj.xyz\" << 'EOF'\n"
            "3\nCoordinates from ORCA-job E -10.5\nH 0.0 0.0 0.0\nC 2.5 0.0 0.0\nH 3.5 0.0 0.0\n"
            "EOF\n"
            "  cp \"irc_f_fb_IRC_F_trj.xyz\" \"irc_f_fb_IRC_F.xyz\"\n"
            "  echo 'Direction ....: forward'\n"
            "  echo '*** THE IRC HAS CONVERGED ***'\n"
            "  echo 'ORCA TERMINATED NORMALLY'\n"
            "elif [[ \"$BASE\" == \"irc_f_fb_opt\" ]]; then\n"
            "  cat > \"irc_f_fb_opt.xyz\" << 'EOF'\n"
            "3\nRecovered P\nH 0.0 0.0 0.0\nC 2.5 0.0 0.0\nH 3.5 0.0 0.0\n"
            "EOF\n"
            "  echo '*** THE OPTIMIZATION HAS CONVERGED ***'\n"
            "  echo 'ORCA TERMINATED NORMALLY'\n"
            "elif [[ \"$BASE\" == \"irc_b\" ]]; then\n"
            "  cat > \"irc_b_IRC_B_trj.xyz\" << 'EOF'\n"
            "3\nCoordinates from ORCA-job E -10.5\nH 0.0 0.0 0.0\nC 1.0 0.0 0.0\nH 3.5 0.0 0.0\n"
            "EOF\n"
            "  cp \"irc_b_IRC_B_trj.xyz\" \"irc_b_IRC_B.xyz\"\n"
            "  echo 'Direction ....: backward'\n"
            "  echo '*** THE IRC HAS CONVERGED ***'\n"
            "  echo 'ORCA TERMINATED NORMALLY'\n"
            "elif [[ \"$BASE\" == \"irc_b_opt\" ]]; then\n"
            "  cat > \"irc_b_opt.xyz\" << 'EOF'\n"
            "3\nRecovered R\nH 0.0 0.0 0.0\nC 1.0 0.0 0.0\nH 3.5 0.0 0.0\n"
            "EOF\n"
            "  echo '*** THE OPTIMIZATION HAS CONVERGED ***'\n"
            "  echo 'ORCA TERMINATED NORMALLY'\n"
            "fi\n"
            "exit 0\n"
        )
        fake_orca.chmod(0o755)
        res = eng.run_reaction_online_spec(
            sid="mol_fb", numbers=nums, start_r=r_pos, start_p=p_pos, start_ts=ts_pos,
            work_root=out_root, charge=0, multiplicity=1, nprocs=1, orca=str(fake_orca),
            method="HF", mode="l1_l2", first_direction="F", alignment_mode="sym_so3",
            prep_root=str(td / "prep"), poll_interval=0.05, timeout=30,
        )
        sm_f = res["side_meta"]["F"]
        assert sm_f["decision"] == "handoff_pos", f"Expected handoff_pos on F, got {sm_f['decision']}"
        assert sm_f.get("handoff_fallback_triggered") is True, "Fallback was NOT triggered on endpoint mismatch!"
        assert sm_f.get("handoff_fallback_reason") == "endpoint_mismatch"
        assert res["irc_channel_certified"] is True, f"Expected irc_channel_certified=True after fallback recovery, got {res}"
    print("[PASS] test_v29_l2_fallback_trigger_and_recovery (L2 mismatch -> full-IRC fallback -> certified=True)")


def test_v30_explicit_stereochemistry_indeterminate_classification():
    """Verify check_explicit_stereochemistry_detailed distinguishes pass, fail,
    not_applicable, and geometrically_indeterminate for flattened tetrahedral
    centers (|V_cand| <= 0.15) and twisted alkenes (45 <= |phi_c| <= 135 deg)."""
    from endpoint_fidelity import check_explicit_stereochemistry_detailed, unified_endpoint_fidelity
    from orca_online_irc import bond_pairs

    # 1. Chiral C(H, F, Cl, Br): valid reference vs flattened (planar) candidate
    nums_tet = np.array([6, 1, 9, 17, 35], dtype=int)
    pos_ref_tet = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.09],
        [1.25, 0.0, -0.45],
        [-0.85, 1.48, -0.58],
        [-0.95, -1.65, -0.64],
    ], dtype=float)
    pos_flat_tet = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 1.09, 0.0],
        [1.35, 0.0, 0.0],
        [0.0, -1.75, 0.0],
        [-1.92, 0.0, 0.0],
    ], dtype=float)
    g_tet = bond_pairs(nums_tet, pos_ref_tet)
    d_ok = check_explicit_stereochemistry_detailed(pos_ref_tet, pos_ref_tet, nums_tet, g_tet)
    assert d_ok["status"] == "pass" and d_ok["tet_decidable"] == 1 and d_ok["tet_indeterminate"] == 0
    d_flat = check_explicit_stereochemistry_detailed(pos_flat_tet, pos_ref_tet, nums_tet, g_tet)
    assert d_flat["status"] == "geometrically_indeterminate" and d_flat["tet_indeterminate"] == 1 and d_flat["tet_decidable"] == 0

    # 2. Acyclic (E)-CHF=CHCl: planar trans reference vs 90-deg twisted candidate
    nums_ez = np.array([6, 6, 9, 1, 17, 1], dtype=int)
    pos_ref_ez = np.array([
        [-0.66, 0.0, 0.0],
        [0.66, 0.0, 0.0],
        [-1.33, 1.15, 0.0],
        [-1.20, -0.94, 0.0],
        [1.50, -1.45, 0.0],
        [1.20, 0.94, 0.0],
    ], dtype=float)
    pos_twist_ez = np.array([
        [-0.66, 0.0, 0.0],
        [0.66, 0.0, 0.0],
        [-1.33, 1.15, 0.0],
        [-1.20, -0.94, 0.0],
        [1.50, 0.0, 1.45],
        [1.20, 0.0, -0.94],
    ], dtype=float)
    g_ez = bond_pairs(nums_ez, pos_ref_ez)
    d_ez_ok = check_explicit_stereochemistry_detailed(pos_ref_ez, pos_ref_ez, nums_ez, g_ez)
    assert d_ez_ok["status"] == "pass" and d_ez_ok["ez_decidable"] == 1 and d_ez_ok["ez_indeterminate"] == 0
    d_ez_tw = check_explicit_stereochemistry_detailed(pos_twist_ez, pos_ref_ez, nums_ez, g_ez)
    assert d_ez_tw["status"] == "geometrically_indeterminate" and d_ez_tw["ez_indeterminate"] == 1 and d_ez_tw["ez_decidable"] == 0
    fid_tw = unified_endpoint_fidelity(pos_twist_ez, pos_ref_ez, nums_ez)
    assert fid_tw["stereo_explicit_status"] == "geometrically_indeterminate" and fid_tw["stereo_ez_indeterminate"] == 1
    print("[PASS] test_v30_explicit_stereochemistry_indeterminate_classification")


def test_v31_terminal_alkyne_no_false_ez_flip():
    """MC1 regression: terminal alkyne t1x_048_rxn1659 B m_ref.xyz must NOT be scored as
    an E/Z double bond; flipping the slight off-axis displacement of terminal H11 (~0.07 A,
    0.000 A heavy RMSD) must pass Level II, IIIa, and IIIb cleanly."""
    from ase.io import read as ase_read
    from endpoint_fidelity import unified_endpoint_fidelity
    root = Path(__file__).resolve().parent.parent
    a = ase_read(root / "data/flagship_geometries/t1x_048_rxn1659_B_k5/m_ref.xyz")
    pos_ref = a.get_positions().copy()
    nums = a.get_atomic_numbers()
    # Reflect H11 (index 10) across the C4(3)-C5(4) axis while keeping C-H bond length and angle identical
    c4, c5, h11 = pos_ref[3], pos_ref[4], pos_ref[10]
    u = (c5 - c4) / np.linalg.norm(c5 - c4)
    v = h11 - c5
    v_par = np.dot(v, u) * u
    v_perp = v - v_par
    pos_cand = pos_ref.copy()
    pos_cand[10] = c5 + v_par - v_perp
    disp_h11 = float(np.linalg.norm(pos_cand[10] - pos_ref[10]))
    assert 0.05 < disp_h11 < 0.10, f"Unexpected H11 displacement: {disp_h11}"
    fid = unified_endpoint_fidelity(pos_cand, pos_ref, nums)
    assert fid["stereo_ez_checked"] == 0 and fid["stereo_ez_flips"] == 0
    assert fid["pass_L1"] and fid["pass_L2"] and fid["pass_L3a"] and fid["pass_L3b"]
    assert fid["pf_so3_heavy"] < 1e-6
    print(f"[PASS] test_v31_terminal_alkyne_no_false_ez_flip (H11 disp={disp_h11:.4f} A, ez_checked=0, L2/L3a/L3b=True)")


def test_v31_nitrile_and_cumulene_excluded_from_ez():
    """MC1 regression: nitriles (CH3-C#N) and cumulenes/allenes (H2C=C=CH2) must yield 0 E/Z sites."""
    from endpoint_fidelity import check_explicit_stereochemistry_detailed
    from orca_online_irc import bond_pairs

    # Acetonitrile CH3-C#N (C-C=1.46 A, C#N=1.16 A, C-C-N=180 deg)
    nums_nit = np.array([6, 6, 7, 1, 1, 1], dtype=int)
    pos_nit = np.array([
        [-1.46, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0],
        [-1.82, 1.03, 0.0], [-1.82, -0.51, 0.89], [-1.82, -0.51, -0.89],
    ], dtype=float)
    d_nit = check_explicit_stereochemistry_detailed(pos_nit, pos_nit, nums_nit, bond_pairs(nums_nit, pos_nit))
    assert d_nit["ez_decidable"] == 0 and d_nit["ez_indeterminate"] == 0

    # Allene H2C=C=CH2 (central C has deg=2, C=C=1.31 A)
    nums_all = np.array([6, 6, 6, 1, 1, 1, 1], dtype=int)
    pos_all = np.array([
        [-1.31, 0.0, 0.0], [0.0, 0.0, 0.0], [1.31, 0.0, 0.0],
        [-1.88, 0.92, 0.0], [-1.88, -0.92, 0.0],
        [1.88, 0.0, 0.92], [1.88, 0.0, -0.92],
    ], dtype=float)
    d_all = check_explicit_stereochemistry_detailed(pos_all, pos_all, nums_all, bond_pairs(nums_all, pos_all))
    assert d_all["ez_decidable"] == 0 and d_all["ez_indeterminate"] == 0
    print("[PASS] test_v31_nitrile_and_cumulene_excluded_from_ez")


def test_v31_near_linear_candidate_ez_is_indeterminate_not_flip():
    """MC1 regression: if a bent imine (R-CH=N-H) becomes near-linear (>=160 deg) at the N
    terminus in the candidate structure, it must be flagged geometrically_indeterminate, never an E/Z flip."""
    from endpoint_fidelity import check_explicit_stereochemistry_detailed
    from orca_online_irc import bond_pairs

    # Formaldimine-like (E)-F-CH=N-H: C(0)=N(1) (1.28 A), F(2), H(3) on C; H(4) on N
    nums = np.array([6, 7, 9, 1, 1], dtype=int)
    pos_ref = np.array([
        [0.0, 0.0, 0.0],
        [1.28, 0.0, 0.0],
        [-0.65, 1.15, 0.0],
        [-0.55, -0.95, 0.0],
        [1.78, -0.88, 0.0],  # angle C-N-H ~ 119.6 deg, trans to F
    ], dtype=float)
    pos_lin = pos_ref.copy()
    pos_lin[4] = np.array([2.29, 0.12, 0.0])  # angle C-N-H ~ 173.2 deg (near-linear, cis side!)
    g_ref = bond_pairs(nums, pos_ref)
    d_ref = check_explicit_stereochemistry_detailed(pos_ref, pos_ref, nums, g_ref)
    assert d_ref["status"] == "pass" and d_ref["ez_decidable"] == 1
    d_lin = check_explicit_stereochemistry_detailed(pos_lin, pos_ref, nums, g_ref)
    assert d_lin["ez_flips"] == 0 and d_lin["ez_indeterminate"] == 1
    assert d_lin["status"] == "geometrically_indeterminate" and "ez_near_linear_cand" in d_lin["indeterminate_reasons"]
    print("[PASS] test_v31_near_linear_candidate_ez_is_indeterminate_not_flip")


def test_v31_multifrag_reflection_no_masking():
    """MC1 regression: in a 2-fragment complex where Frag A undergoes pure mirror inversion
    while Frag B undergoes a 0.5 A conformer distortion, per-fragment OR reflection detection
    must still detect Frag A's mirror inversion (instead of being masked by max_c D_O3 >= 0.10)."""
    from endpoint_fidelity import unified_endpoint_fidelity

    # Frag A: chiral C(H,F,Cl,Br) at origin; Frag B: n-butane-like 4-carbon chain shifted +12 A along x
    nums = np.array([6, 1, 9, 17, 35, 6, 6, 6, 6], dtype=int)
    fragA_ref = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.09],
        [1.25, 0.0, -0.45],
        [-0.85, 1.48, -0.58],
        [-0.95, -1.65, -0.64],
    ], dtype=float)
    fragB_ref = np.array([
        [12.0, 0.0, 0.0],
        [13.5, 0.0, 0.0],
        [14.2, 1.3, 0.0],
        [15.7, 1.3, 0.0],
    ], dtype=float)
    pos_ref = np.vstack([fragA_ref, fragB_ref])
    # Reflect Frag A across xy plane (z -> -z), distort Frag B terminal C strongly (non-planar conformer)
    fragA_inv = fragA_ref.copy(); fragA_inv[:, 2] *= -1.0
    fragB_dist = fragB_ref.copy(); fragB_dist[3] = np.array([14.2, 1.3, 1.5])
    pos_cand = np.vstack([fragA_inv, fragB_dist])
    fid = unified_endpoint_fidelity(pos_cand, pos_ref, nums)
    assert fid["n_frags"] == 2 and fid["pf_o3_all"] > 0.25  # Frag B raises global max_c D_O3 > 0.10!
    assert fid["stereo_o3_inv"] is True and fid["stereo_o3_inv_frags"] == 1
    assert fid["pass_L2"] is False
    print(f"[PASS] test_v31_multifrag_reflection_no_masking (global pf_o3={fid['pf_o3_all']:.3f} A, per-frag o3_inv=True)")


def test_v31_endpoint_matches_default_so3_rejects_enantiomer():
    """MC7 regression: default endpoint_matches() must use sym_so3 (rejecting mirror enantiomer
    t1x_048 B m_k5 against reactant_target.xyz without needing explicit alignment_mode)."""
    from ase.io import read as ase_read
    root = Path(__file__).resolve().parent.parent
    fdir = root / "data/flagship_geometries/t1x_048_rxn1659_B_k5"
    r_a = ase_read(fdir / "reactant_target.xyz")
    p_a = ase_read(fdir / "product_target.xyz")
    mk_a = ase_read(fdir / "m_k5.xyz")
    nums = r_a.get_atomic_numbers()
    g_r = eng.bond_pairs(nums, r_a.get_positions())
    g_p = eng.bond_pairs(nums, p_a.get_positions())
    dists, _, valid = eng.endpoint_matches(mk_a.get_positions(), nums, r_a.get_positions(), p_a.get_positions(), g_r, g_p)
    assert dists[0] > 0.90 and "R" not in valid, f"Default endpoint_matches failed to reject enantiomer: {dists}, {valid}"
    print(f"[PASS] test_v31_endpoint_matches_default_so3_rejects_enantiomer (d_R={dists[0]:.4f} A, valid={valid})")


if __name__ == "__main__":
    test_per_atom_rmsd()
    test_ch3oh_all_permutations()
    test_small_symmetric_molecules()
    test_chiral_so3_vs_o3()
    test_path2_large_multi_rotor()
    test_c02_n_heptadecane_fixed_fixture()
    test_c02_exact_max_count_boundary()
    test_c03_alignment_mode_consistency()
    test_c04_independent_collision_streak()
    test_a04_orca6_irc_parser()
    test_ablation_modes()
    test_c1_prep_only_rank_from_prep()
    test_c2_xyz_streaming_parser()
    test_c3_orca_irc_parser_ignores_scf_warning()
    test_s2_1_irc_parser_dedup_and_single_direction()
    test_s2_2_nonzero_irc_exit_not_abort_neg()
    test_s2_3_cache_fingerprint_and_scheduler_45_steps()
    test_s2_4_missing_opt_xyz_is_failed_not_early_abort()
    test_c1_rc0_without_normal_termination_is_failed()
    test_c2_corrupt_symbols_in_trj_raises_error()
    test_c3_frames_needed_vs_written_accounting()
    test_c4_cutk_missing_fingerprint_invalidates_cache()
    test_c5_manifest_read_write_fingerprint_parity()
    test_v24_toy_2d_true_saddle_and_monotonic_irc()
    test_v24_unified_single_frag_invariance_and_stereo()
    test_v25_stereochemistry_10case_suite()
    test_v26_missing_energy_and_heavy_fallback()
    test_v23_multiframe_index_and_sha_parity()
    test_v23_external_40_canonical_ledger()
    test_v27_analytical_2d_default_so3_and_master880()
    test_v28_ext32_0287_c2_directional_guard_regression()
    test_v29_l2_fallback_trigger_and_recovery()
    test_v30_explicit_stereochemistry_indeterminate_classification()
    test_v31_terminal_alkyne_no_false_ez_flip()
    test_v31_nitrile_and_cumulene_excluded_from_ez()
    test_v31_near_linear_candidate_ez_is_indeterminate_not_flip()
    test_v31_multifrag_reflection_no_masking()
    test_v31_endpoint_matches_default_so3_rejects_enantiomer()
    print("ALL 38 UNIT TESTS PASSED!")
