import re

import numpy as np

UNITARY_TOL = 1e-10  # max |R R^T - 1| allowed for an SVD rotation


def parse_target_lumos(tokens, n_alpha_elec, n_beta_elec, nbas):
    """Read targets counted from the LUMO of each spin: a0 (= a, alumo, alumo0), a1, b0, b1, ...
    Tokens may be separated by spaces or commas.
    Return sorted 0-based MO indices of the alpha and beta targets."""
    targets = {"a": [], "b": []}
    for token in " ".join(tokens).replace(",", " ").split():
        match = re.fullmatch(r"([ab])(?:lumo)?(\d*)", token.lower())
        if match is None:
            raise ValueError(f"Cannot read target '{token}'. Examples: a0, b1, alumo, blumo1.")
        spin, number = match.groups()
        n_occ = n_alpha_elec if spin == "a" else n_beta_elec
        idx = n_occ + int(number or 0)
        if idx >= nbas:
            raise ValueError(f"Target '{token}' is beyond NBAS = {nbas}.")
        if idx not in targets[spin]:
            targets[spin].append(idx)
    return sorted(targets["a"]), sorted(targets["b"])


def svd_match(occ_coef, ref_coef, ao_ovlp):
    """One-shot SVD rotation of occupied MOs (columns of occ_coef, n_occ) to match the reference MOs

    S_0 = C_occ.T S_ao C_ref = U sigma Vt (U: n_occ x n_occ, Vt: n_ref x n_ref)

    Dimension: n_occ = n , n_ref = m
               U: n x n
               V: m x m
               R = U. [[Vt, 0], [0, 1]] where [[Vt, 0], [0, 1]] is block-matrix with 1 is identity m x m

    R = [U[:, :n_ref] @ Vt, U[:, n_ref:]]
      - n = m  : Procrustes, R0 = U Vt if square
      - n != m : n-m sigma = 0, orbitals without partners.

    If det(R) = -1 (improper rotation), the sign of the last column (= last transformed MO) is flipped:
    a proper rotation, and |S'| (overlaps up to sign) is unchanged.
    Return R and sigma."""
    n_ref = ref_coef.shape[1]
    U, sigma, Vt = np.linalg.svd(occ_coef.T @ ao_ovlp @ ref_coef)
    R = np.hstack((U[:, :n_ref] @ Vt, U[:, n_ref:]))
    if np.linalg.det(R) < 0:
        R[:, -1] *= -1
    # R must be orthogonal (R R^T = 1), otherwise the transformed occ. MOs are not orthonormal
    unitary_err = np.abs(R @ R.T - np.eye(R.shape[0])).max()
    if unitary_err > UNITARY_TOL:
        raise RuntimeError(f"SVD rotation is not orthogonal: max |R R^T - 1| = {unitary_err:.1e}")
    return R, sigma
