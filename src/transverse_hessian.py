"""Projected transverse Hessian analysis along an intrinsic reaction coordinate (IRC).

Computes the mass-weighted Hessian projected onto the (3N - 7)-dimensional subspace
orthogonal to global translations, rigid rotations, and the local mass-weighted IRC
tangent vector:

    H_perp = Q_perp^T H_mw Q_perp

Supports parsing analytical ORCA `.hess` files as well as arbitrary Cartesian Hessians
(e.g., from semiempirical GFN2-xTB finite differences) and comparing low-frequency
transverse subspaces via principal-angle overlap.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple
import numpy as np

BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG
HARTREE_PER_BOHR2_AMU_TO_CM1 = 5140.48714376

ATOMIC_MASSES = {
    "H": 1.00794, "He": 4.002602, "Li": 6.941, "Be": 9.012182, "B": 10.811,
    "C": 12.0107, "N": 14.0067, "O": 15.9994, "F": 18.9984032, "Ne": 20.1797,
    "Na": 22.989769, "Mg": 24.305, "Al": 26.981538, "Si": 28.0855, "P": 30.973762,
    "S": 32.065, "Cl": 35.453, "Ar": 39.948, "K": 39.0983, "Ca": 40.078,
    "Sc": 44.955912, "Ti": 47.867, "V": 50.9415, "Cr": 51.9961, "Mn": 54.938045,
    "Fe": 55.845, "Co": 58.933195, "Ni": 58.6934, "Cu": 63.546, "Zn": 65.38,
    "Br": 79.904, "Mo": 95.96, "Ru": 101.07, "Rh": 102.9055, "Pd": 106.42,
    "I": 126.90447, "Ta": 180.94788, "W": 183.84, "Ir": 192.217, "Pt": 195.084,
}


def parse_orca_hess(hess_path: str | Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse Cartesian Hessian (Eh/bohr^2), atomic masses (amu), and coordinates (bohr) from ORCA .hess."""
    lines = Path(hess_path).read_text().splitlines()
    n_dof = 0
    hess = None
    masses = []
    coords_bohr = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s == "$hessian":
            i += 1
            n_dof = int(lines[i].strip())
            hess = np.zeros((n_dof, n_dof), dtype=float)
            i += 1
            filled_cols = 0
            while filled_cols < n_dof and i < len(lines):
                header = lines[i].strip().split()
                if not header:
                    i += 1
                    continue
                cols = [int(x) for x in header]
                i += 1
                for _ in range(n_dof):
                    parts = lines[i].strip().split()
                    row = int(parts[0])
                    for idx, c in enumerate(cols):
                        hess[row, c] = float(parts[idx + 1])
                    i += 1
                filled_cols += len(cols)
            continue
        if s == "$atoms":
            i += 1
            n_atoms = int(lines[i].strip())
            i += 1
            for _ in range(n_atoms):
                parts = lines[i].strip().split()
                masses.append(float(parts[1]))
                coords_bohr.append([float(parts[2]), float(parts[3]), float(parts[4])])
                i += 1
            continue
        i += 1
    if hess is None:
        raise ValueError(f"No $hessian block found in {hess_path}")
    hess = 0.5 * (hess + hess.T)
    return hess, np.asarray(masses, dtype=float), np.asarray(coords_bohr, dtype=float)


def eigval_to_cm1(eigval_au: float) -> float:
    """Convert mass-weighted Hessian eigenvalue (Eh / (bohr^2 amu)) to signed wavenumber (cm^-1)."""
    sign = -1.0 if eigval_au < 0 else 1.0
    return sign * float(np.sqrt(abs(eigval_au))) * HARTREE_PER_BOHR2_AMU_TO_CM1


def build_transverse_basis(
    coords_bohr: np.ndarray,
    masses_amu: np.ndarray,
    tangent_mw: np.ndarray,
) -> np.ndarray:
    """Construct orthonormal basis Q_perp (3N x (3N-7)) orthogonal to translation, rotation, and IRC tangent."""
    n_atoms = len(masses_amu)
    n_dof = 3 * n_atoms
    sqrt_m = np.sqrt(masses_amu)
    com = np.sum(coords_bohr * masses_amu[:, None], axis=0) / np.sum(masses_amu)
    rel = coords_bohr - com[None, :]

    constraints = []
    # 3 global translations
    for axis in range(3):
        v = np.zeros((n_atoms, 3), dtype=float)
        v[:, axis] = sqrt_m
        constraints.append(v.reshape(n_dof))
    # 3 rigid rotations
    for axis in range(3):
        e = np.zeros(3, dtype=float)
        e[axis] = 1.0
        v = np.cross(rel, e[None, :]) * sqrt_m[:, None]
        if np.linalg.norm(v) > 1e-10:
            constraints.append(v.reshape(n_dof))
    # 1 mass-weighted IRC tangent
    t = np.asarray(tangent_mw, dtype=float).reshape(n_dof)
    if np.linalg.norm(t) > 1e-12:
        constraints.append(t / np.linalg.norm(t))

    C = np.column_stack(constraints)
    U, s, _ = np.linalg.svd(C, full_matrices=True)
    rank = int(np.sum(s > 1e-8))
    return U[:, rank:]


def project_transverse_hessian(
    hess_cart_au: np.ndarray,
    coords_bohr: np.ndarray,
    masses_amu: np.ndarray,
    tangent_mw: np.ndarray,
    imag_threshold_cm1: float = -10.0,
) -> Dict[str, object]:
    """Diagonalize H_perp = Q_perp^T H_mw Q_perp and return transverse curvature diagnostics."""
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses_amu), 3)
    H_mw = hess_cart_au * np.outer(inv_sqrt_m, inv_sqrt_m)
    H_mw = 0.5 * (H_mw + H_mw.T)

    Q_perp = build_transverse_basis(coords_bohr, masses_amu, tangent_mw)
    H_perp = Q_perp.T @ H_mw @ Q_perp
    H_perp = 0.5 * (H_perp + H_perp.T)

    evals, evecs_sub = np.linalg.eigh(H_perp)
    freqs = np.array([eigval_to_cm1(float(ev)) for ev in evals], dtype=float)
    evecs_mw = Q_perp @ evecs_sub

    t_unit = np.asarray(tangent_mw, dtype=float).reshape(-1)
    t_unit = t_unit / max(np.linalg.norm(t_unit), 1e-15)
    freq_tangent = eigval_to_cm1(float(t_unit @ H_mw @ t_unit))

    return {
        "n_transverse_modes": int(len(evals)),
        "n_imag_transverse": int(np.sum(freqs < imag_threshold_cm1)),
        "lambda_min_perp_au": float(evals[0]),
        "freq_min_perp_cm1": float(freqs[0]),
        "freq_tangent_cm1": float(freq_tangent),
        "lowest_5_perp_cm1": [round(float(x), 2) for x in freqs[:5]],
        "eigenvectors_mw": evecs_mw,
    }


def subspace_overlap(vecs_a: np.ndarray, vecs_b: np.ndarray, k: int = 3) -> float:
    """Compute root-mean-square principal-angle cosine overlap between the softest k transverse modes."""
    A = vecs_a[:, :k]
    B = vecs_b[:, :k]
    svals = np.linalg.svd(A.T @ B, compute_uv=False)
    return float(np.sqrt(np.mean(np.clip(svals, 0.0, 1.0) ** 2)))
