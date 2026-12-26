# StreamIRC (v3.1)

Code, unit/regression tests, flagship molecular geometries, and archived derived datasets accompanying:

> **Nonmonotonic Endpoint Recovery along DFT Reaction Paths: Optimizer Dependence and Implications for Early Termination**

## What Is Included

- `src/orca_online_irc.py` — Online DFT reaction-path controller with default chirality-preserving `--alignment-mode sym_so3` (and default `sym_so3` in `endpoint_matches`), Layer 1 early rejection, Layer 2 basin-lock handoff, and automatic full-IRC fallback.
- `src/topology_mode.py` — External Level I topology-only controller (**C2-v2**, including the `_moved_toward_ep` directional guard).
- `src/endpoint_fidelity.py` — Symmetry-aware SO(3) direct endpoint fidelity evaluator implementing the non-nested branching hierarchy: Level I (covalent connectivity), Level II (chemically validated stereochemistry via `check_explicit_stereochemistry_detailed`: per-fragment logical-OR reflection-inversion detection, normalized scalar triple product tetrahedral signed volume, and acyclic $E/Z$ double-bond torsion strictly excluding triple bonds, degree-2 $sp$ carbons/cumulenes, and near-linear termini with explicit `pass` / `fail` / `not_applicable` / `geometrically_indeterminate` classification), Level IIIa (fragment-internal conformation), Level IIIb (whole-complex conformation), and Level IV (fragment-conformation-qualified electronic energy, $|\Delta E| < 0.10\;\mathrm{kcal\,mol}^{-1}$).
- `src/toy_2d_bfgs_model.py` — Exact analytical 2D curved-valley PES with true first-order saddle, zero-uphill adaptive `DOP853` steepest-descent IRC, and step-capped BFGS with monotone backtracking exhibiting $1\to 0\to 1$ recovery at strictly positive transverse curvature.
- `src/transverse_hessian.py`, `src/cutk_baseline.py` (explicit `sym_so3`), `src/prep_scheduler.py`, `src/mlp_branch_ranker.py` (lazy optional `torch` import; no PyTorch required for core tests or reproduction).
- `data/early_stopping/`, `data/flagship_geometries/`, `data/ledgers/`, `data/manifests/`, `release/` — Archived per-branch/per-frame derived fidelity ledgers (100% re-scored under the unified `v3.1` evaluator across all 197 unique handoffs, 313 Cut-10, 243 Cut-30, and 871 converged multi-frame structures; zero local cluster paths), including:
  - `multiframe_and_cutk_master_v26.json` (880 rows, 871 converged, 0 duplicates; v3.1 re-scored),
  - `stereo_v31_complete_audit.json` (complete sample-level stereochemical decidability & failure audit across all 1,624 converged endpoints),
  - `mc3_window_cluster_audit.json` (pairwise cluster verification across all 18 failing frames of the 11 random-cohort Level IIIb reversals),
  - `t1x048_s13_dual_basin_slices.json` (77/77 converged real-DFT 2D local optimizer basin slices on `t1x_048 B`: `Default Opt` vs `COPT` vs center `TightOpt`, 0 back-transformation failures),
  - `rdb19_35_tightopt_freq.json` (`TightOpt+Freq` resolution of `rdb19_35 F`, merging to $D_{\mathrm{wc}} = 0.032$ Å, $|\Delta E| = 0.0001\;\mathrm{kcal\,mol}^{-1}$),
  - `mc2_cross_optimizer_verify.json` (Gaussian 16 Berny and ORCA `COPT` cross-optimizer audits on `rxnqm_04 B` and `rdb19_23 B`),
  - `cutk_online_targets_340.json` (online-compatible Task C target scoring directly from `(m_k, R_target, P_target)`),
  - `mf_handoff_wc_gate_197.json` (whole-complex RMSD handoff gate audit across 197 unique SO(3) handoffs),
  - `data/flagship_geometries/` (7 complete XYZ geometry bundles for `t1x_015 B`, `t1x_048 B`, `rxnqm_01 F k=15/29`, `rxnqm_04 B`, `rdb19_23 B`, and `rdb19_35 F`).
- `tests/test_controller.py` — **38 unit and regression tests** (passes without PyTorch), including v3.1 regressions for terminal alkynes (`t1x_048 B m_ref.xyz`), nitriles/cumulenes, near-linear candidate imines, multi-fragment reflection masking, and default `sym_so3` `endpoint_matches`.
- `scripts/reproduce_early_stopping_metrics.py` — Dynamic reproduction of paired Cut-10 $\to$ Cut-30 transitions (236 branches / 140 reactions, McNemar & reaction-level sign tests), random-cohort incidence, strict terminal drop vs any worsening, 1,000$\times$ budget-$B$ random subsampling, constrained profile penalized LRT Firth regressions (Models 1–3 with profile 95% CIs) and non-radical Fisher test, 3-group & equal-budget ($m=2$, 2,000$\times$) Hessian tests, common-converged Gaussian 16 `IRC(LQA)` comparison, strict 5-way error attribution across Levels IIIa/IIIb/IV, online-compatible 170-reaction Task C comparison with paired bootstrap 95% CIs, Table S9B 100$\times$5-fold CV, and the analytical 2D model.

## Quick Verification

Tested reference environment: Python 3.11, `numpy 2.x`, `scipy 1.15+`, `pandas 2.x`, `ase 3.24+`, `scikit-learn 1.9.1` (optional GPU MLPs require `pip install .[mlp]`).

```bash
python tests/test_controller.py
python scripts/reproduce_early_stopping_metrics.py
```

## Reproducibility Scope

- **Dynamically recomputed from per-branch/per-frame derived records** (`reproduce_early_stopping_metrics.py`): all paired Cut-10 $\to$ Cut-30 counts/McNemar/reaction sign tests, random-cohort incidence/CIs/strict terminal drop/LOO/15-cell scans/budget subsampling, constrained profile LRT Firth regressions, Hessian enrichment/equal-budget $m=2$/within-branch concordance/LOBO-CV, common-converged G16 `IRC(LQA)` counts, Task C comparisons/bootstrap CIs, 3-tier 5-way error attribution, external 40-candidate replay, Table S9B CV (note minor RF AUROC variation across `scikit-learn` versions; Logistic Regression and `-s_k` are exact), and the analytical 2D model.
- **Verified against archived DFT/raw-trajectory audit logs** (full regeneration from raw quantum-chemical outputs requires the underlying ORCA 6.1.1 / Gaussian 16 calculation directories): 340-branch mass-weighted Eckart arc-length parity, `>512` automorphism-cap audit, 37 analytical vibrational frequencies, 77 dual 2D basin-slice DFT optimizations, and raw XYZ geometry scoring (raw `.xyz` bundles are included in `data/flagship_geometries/` for all seven flagship cases).

## License

MIT License (see `LICENSE`).
