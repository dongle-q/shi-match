import re

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as la
from jax.scipy.linalg import expm
from scipy.optimize import minimize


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


def minimize_rotation(ovlp, log, n_fixed=0):
    """Rotation R of the rows of the square overlap S_0 minimizing ||(S')^2 - I||^2.
    The last n_fixed rows of S_0 are not rotated (e.g. virt. targets): S' = [R.T S_0[:n]; S_0[n:]].
    S_0 is computed once by the caller. Return R (n x n) and the final objective."""
    m = ovlp.shape[0]
    n = m - n_fixed
    triu = jnp.triu_indices(n, k=1)
    ovlp = jnp.asarray(ovlp)

    def rotation_from_vec(vec):
        # Rotation matrix R = exp(W), W antisymmetric
        antisym = jnp.zeros((n, n)).at[triu].set(vec)
        return expm(antisym - antisym.T)

    def objective(vec):
        # Squared Frobenius norm of S'^2 - I; the fixed rows only add a constant
        rotated = jnp.vstack((rotation_from_vec(vec).T @ ovlp[:n], ovlp[n:]))
        return jnp.sum(jnp.square(rotated**2 - jnp.eye(m)))

    # Initial guess: SVD rotation R0 = U @ Vt, then logm to get W.
    # exp(W) is always a proper rotation (det = +1) because W is built anti-symmetric matrix.
    # If det(R0) = -1, flip the sign of one column of R0 (= one transformed orbital):
    # S'^2 = (R0.T S_0)^2 is unchanged, the last one is just a convention.
    # With fixed rows, the SVD uses the rotated block: rotated rows vs the first n columns.
    U, _, Vt = np.linalg.svd(np.asarray(ovlp[:n, :n]))
    R0 = U @ Vt
    if np.linalg.det(R0) < 0:
        R0[:, -1] *= -1
    W0 = np.real(la.logm(R0))
    X0 = W0[np.triu_indices(n, k=1)]

    grad_fn = jax.grad(objective)
    step = 0

    def callback_func(xk):
        nonlocal step
        log.write(f"{step:<4d}   {objective(xk):>13.8f} \n")
        step += 1

    log.write(
        "CONVERGENCE\n"
        "step      obj. func.\n"
        "--------------------\n"
    )

    result = minimize(
        lambda v: np.asarray(objective(v)),
        X0,
        jac=lambda v: np.asarray(grad_fn(v)),
        method="CG",
        callback=callback_func,
    )
    final_obj = float(objective(result.x))
    log.write(
        "--------------------\n"
        f"The minimization is done after {result.nit} steps: {result.message}\n"
        f"Squared Frobenius norm ||S^2-1||2F  =  {final_obj:.5e}\n"
    )
    if n_fixed > 0:
        fixed_part = float(jnp.sum(jnp.square(ovlp[n:] ** 2 - jnp.eye(m)[n:])))
        log.write(f"  of which constant (not rotated rows)  =  {fixed_part:.5e}\n")
    if not result.success:
        log.write("WARNING: the minimization did not converge.\n")
    return np.asarray(rotation_from_vec(result.x)), final_obj
