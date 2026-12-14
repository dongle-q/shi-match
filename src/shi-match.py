#!/usr/bin/env python3
import argparse
import glob
import os
import sys
import time
from functools import reduce

import numpy as np

from file47_parser import get_dat_from_file47
from gaussian_io import write_fchk
from nwchem_io import write_ascii_movecs
from orbital_matching import (
    UNITARY_TOL,
    parse_target_lumos,
    svd_match,
)
from printing_utils import (
    print_matching,
    print_homo,
    print_mo_energies,
    print_overlap,
    write_columns,
    write_header,
)

start_time = time.time()


VERSION = "0.9.0"

parser = argparse.ArgumentParser(
    prog="SHI-match", description="A tool for SOMO-HOMO Inversion."
)

# Add required arguments
parser.add_argument(
    "file47",
    default=None,
    help="gennbo file (file47) from NWChem (keyword: nbofile) or Gaussian (keyword: gennbo).",
)

# TO-DOs or improve. These options help user to generate cube files
parser.add_argument(
    "-nwchem",
    "--movecs",
    default=None,
    help="movecs file from NWChem. (Note: Please add nwchem to PATH and compile mov2asc NWCHEM_TOP/contrib/mov2asc).",
)
parser.add_argument(
    "-gaussian",
    "-g16",
    "--fch",
    "-fch",
    "-fchk",
    dest="fch",
    default=None,
    help="formated checkpoint file (fch, fchk) from Gaussian.",
)

parser.add_argument(
    "--target",
    nargs="+",
    default=None,
    help="Targeting virtual MOs to match, counting from 0, a=alpha, b=beta. "
    "Default: the first n_unpaired  beta LUMOs (doublet: b0, triplet: b0 b1, ...)",
)

parser.add_argument(
    "--overlap-threshold",
    type=float,
    default=0.95,
    help="Overlap threshold (0 < value <= 1) for matched alpha-beta pairs",
)

parser.add_argument(
    "-v",
    "--verbose",
    action="store_true",
    help="enable verbose output",
)

parser.add_argument(
    "--version",
    action="version",
    version=f"SHI-match version {VERSION}",
)

args = parser.parse_args()
if not 0.0 < args.overlap_threshold <= 1.0:
    parser.error("--overlap-threshold must be in (0, 1].")

# Create a log file and print the header
log = open("shi_match.log", "w")
log.write(f"""
                    777000SPIN-DOWN
                   7770000000000000
                  777
                 777  000   000  IDE    MOLECULAR0000        00     TRANSFORM  000000000  000   000
       ^        777   000   000  NTI    ORBITAL000000       0000    000000000  000000000  000   000
     <HHH>     777    HOMO00000  TY0    0000000000000      000000      000     000        00000SUMO
       H      777     SOMO00000  MAT    0000000000000     000  000     000     000        00000HOMO
       H     777      000   000  100    000 00000 000    0000000000    000     000        000   000
SPIN-UP00000777       000   000  010    000  000  000   0000    0000   000     000000000  000   000
00000000000777        000   000  001    000   0   000  0000      0000  000     000000000  000   000
       H
       H     SHI-MATCH VERSION: {VERSION}
""")


# Process input files---------------------------------------------------------
current_directory = os.getcwd()
file47 = args.file47
if args.file47 is None:
    file47s = glob.glob(current_directory + "/*.gen")
    if len(file47s) > 1:
        print("Please specify which file47 file will be used:")
        for gen in file47s:
            print(f"""     {gen.split("/")[-1]}""")
        sys.exit()
    elif len(file47s) == 0:
        print("There is no file47 in the current directory.")
        sys.exit()
    else:
        file47 = file47s[0]
log.write(
    f"\nGENNBO file    : {file47.split('/')[-1]}\n"
    f"Work directory : {current_directory}\n"
)
# -----------------------------------------------------------------------------

HARTREE_TO_EV = 27.2113245702


def match_orbital(ovlp_row, threshold=None):
    threshold = OVERLAP_THRESHOLD if threshold is None else threshold
    max_idx = np.argmax(abs(ovlp_row))
    max_ovlp = ovlp_row[max_idx]
    if abs(max_ovlp) >= threshold:
        return max_idx, max_ovlp
    return None, None


# Get C, S_ao, Fock matrices, nbas, number of alpha-beta electrons from file47
# MO coefficient matrices are stored row-wise: one row per MO.
(
    C_a_full,
    C_b_full,
    S_bf,
    F_a,
    F_b,
    nbas,
    n_alpha_elec,
    n_beta_elec,
) = get_dat_from_file47(file47, log)

n_unpaired = n_alpha_elec - n_beta_elec
# Python idx starts at 0
a_homo_idx = n_alpha_elec - 1
b_homo_idx = n_beta_elec - 1
b_sumo_idx = n_beta_elec

log.write(f"""
         Alpha electrons: {n_alpha_elec}
          Beta electrons: {n_beta_elec}
        Alpha HOMO index: {a_homo_idx + 1}
         Beta HOMO index: {b_homo_idx + 1}
  Lowest Beta SUMO index: {b_sumo_idx + 1}
                    2S+1: {n_unpaired + 1}
""")

# Overlap between all alpha (occ. + vir.) and all beta (occ. + vir.)
S_ab_0 = reduce(np.dot, (C_a_full, S_bf, C_b_full.T))

write_header(log, "INITIAL OVERLAP")
print_overlap(S_ab_0, 10, log, n_alpha_elec, a_homo_idx, b_homo_idx)

# Overlap threshold to warn if a pair does not match
OVERLAP_THRESHOLD = args.overlap_threshold
# Sigmas in SVD should be near 1
# If any sigma < SPACE_ERROR_THRESHOLD, there's no way to rotate alpha to beta space.
# Perhaps, it's a mismatched alpha-beta space (user-error)
SPACE_ERROR_THRESHOLD = 0.5


def mo_energies(coef, fock):
    # Sum over axis=0 is the same with coef.T @ fock @ coef
    return HARTREE_TO_EV * np.sum(coef * (fock @ coef), axis=0)


def lumo_label(spin, idx):
    n_occ = n_alpha_elec if spin == "a" else n_beta_elec
    name = "alpha" if spin == "a" else "beta"
    return f"{spin}{idx + 1} ({name} LUMO{f'+{idx - n_occ}' if idx > n_occ else ''})"


def classify_shi(shi_gap, own_homo_ener, other_homo_ener):
    # own: spin of the SOMO; other: spin of the SUMO
    if shi_gap > 0.0 and abs(shi_gap) > 1.0e-10 and other_homo_ener > own_homo_ener:
        return "SHI"
    elif abs(shi_gap) <= 1.0e-10 and other_homo_ener > own_homo_ener:
        return "partial"
    else:
        return "non-SHI"
    return "undetermined"


def match_targets(a_targ_idx, b_targ_idx):
    """
    Space check: alpha and beta must span the same space
    Step 1: BETA targets only
    Step 2: ALPHA targets (Take out the a-SOMO/b-SUMO pairs from step 1.)
    """
    C_a_occ = C_a_full.T[:, :n_alpha_elec]
    C_b_occ = C_b_full.T[:, :n_beta_elec]
    C_a_targets = C_a_full.T[:, a_targ_idx]
    C_b_targets = C_b_full.T[:, b_targ_idx]

    write_header(log, "TARGET MATCHING")
    target_labels = [lumo_label("a", i) for i in a_targ_idx] + [
        lumo_label("b", i) for i in b_targ_idx
    ]
    log.write(
        f"Targets: {', '.join(target_labels)}\nOverlap threshold: {OVERLAP_THRESHOLD}\n"
    )

    # Space check: (alpha occ. + alpha targets) vs (beta occ. + beta targets).
    space_sigma = np.linalg.svd(
        np.hstack((C_a_occ, C_a_targets)).T @ S_bf @ np.hstack((C_b_occ, C_b_targets)),
        compute_uv=False,
    )
    log.write(
        f"\nSpace check: {n_alpha_elec + len(a_targ_idx)} alpha vs {n_beta_elec + len(b_targ_idx)} beta MOs\n"
        f"             smallest singular value = {space_sigma.min():.4f}\n"
    )
    if space_sigma.min() < SPACE_ERROR_THRESHOLD:
        log.write(
            f"ERROR: smallest singular value < {SPACE_ERROR_THRESHOLD}: the alpha and beta spaces do not "
            "match, there's no rotation to pair them. Please check the targets.\n"
        )
        log.close()
        sys.exit(
            "HINT: Possibly targeting the wrong orbitals."
        )

    n_a_targ, n_b_targ = len(a_targ_idx), len(b_targ_idx)

    # SVD matching: match all MOs one-to-one (one-shot, no minimization) -------------------
    # Only the occ. MOs are rotated (R_a, R_b: n_occ x n_occ)
    R_a, a_slots = np.eye(n_alpha_elec), []
    R_b, b_slots = np.eye(n_beta_elec), []
    if n_alpha_elec + n_a_targ != n_beta_elec + n_b_targ:
        log.write(
            f"\nERROR: alpha occ. + targets ({n_alpha_elec + n_a_targ}) and beta occ. + targets "
            f"({n_beta_elec + n_b_targ}) differ, so they cannot be matched one-to-one.\n"
        )
        log.close()
        sys.exit(
            "ERROR: alpha and beta spaces differ in size. Check the number of targets."
        )

    # Step 1, rotate alpha occ. to match beta SUMO---------------------------------------------
    # 1.1 beta targets only
    if n_b_targ > 0 and n_a_targ == 0:
        R_a, sigma = svd_match(C_a_occ, np.hstack((C_b_occ, C_b_targets)), S_bf)
        a_slots = list(range(n_alpha_elec - n_b_targ, n_alpha_elec))
        log.write(
            "\nRotate alpha occ. to match beta targets\n"
            f"       SVD sigmas: smallest {sigma.min():.4f}, largest {sigma.max():.4f}\n"
        )

    # 1.2 alpha+beta targets
    elif n_b_targ > 0:
        R_somo_a, sigma = svd_match(C_a_occ, C_b_targets, S_bf)
        rest = R_somo_a[:, n_b_targ:]
        _, fock_vec = np.linalg.eigh(rest.T @ C_a_occ.T @ F_a @ C_a_occ @ rest)
        R_a = np.hstack((rest @ fock_vec, R_somo_a[:, :n_b_targ]))
        if np.linalg.det(R_a) < 0:
            R_a[:, -1] *= -1
        # rest has orthonormal columns (rest^T rest = 1) and fock_vec is orthogonal,
        # so R_a = [rest @ fock_vec, a-SOMOs] must be orthogonal: R_a R_a^T = 1
        unitary_err = np.abs(R_a @ R_a.T - np.eye(n_alpha_elec)).max()
        if unitary_err > UNITARY_TOL:
            raise RuntimeError(f"Step 1 rotation is not orthogonal: max |R_a R_a^T - 1| = {unitary_err:.1e}")
        a_slots = list(range(n_alpha_elec - n_b_targ, n_alpha_elec))
        log.write(
            "\nRotate alpha occ. to match beta targets\n"
            f"       SVD sigmas: smallest {sigma.min():.4f}, largest {sigma.max():.4f}\n"
        )

    C_a_occ_f = C_a_occ @ R_a

    if n_a_targ > 0:
        # Step 2: rotate beta occ. to match remaining alpha occ. + alpha targets (square SVD)
        a_rest = np.delete(C_a_occ_f, a_slots, axis=1)
        R_b, sigma = svd_match(C_b_occ, np.hstack((a_rest, C_a_targets)), S_bf)
        b_slots = list(range(n_beta_elec - n_a_targ, n_beta_elec))
        log.write(
            "\nRotate beta occ. to match alpha targets\n"
            f"       SVD sigmas: smallest {sigma.min():.4f}, largest {sigma.max():.4f}\n"
        )


    C_b_occ_f = C_b_occ @ R_b
    a_occ_ener = mo_energies(C_a_occ_f, F_a)
    b_occ_ener = mo_energies(C_b_occ_f, F_b)

    # Check of the remaining occ.-occ. pairs
    rest_sigma = np.linalg.svd(
        np.delete(C_a_occ_f, a_slots, axis=1).T
        @ S_bf
        @ np.delete(C_b_occ_f, b_slots, axis=1),
        compute_uv=False,
    )
    n_small = int(np.sum(rest_sigma < OVERLAP_THRESHOLD))
    if n_small > 0:
        log.write(
            "WARNING: some occ. MOs have no partner of the other spin. Consider more targets.\n"
        )

    # HOMO check: transformed HOMO should still be the canonical HOMO
    a_homo_slot = int(np.argmax(a_occ_ener))
    b_homo_slot = int(np.argmax(b_occ_ener))
    homo_coef = {}  # |<canonical HOMO|transformed HOMO>| per spin, marked with * in SHI GAP
    for spin, rotation, homo_slot, canon_homo in (
        ("a", R_a, a_homo_slot, a_homo_idx),
        ("b", R_b, b_homo_slot, b_homo_idx),
    ):
        coef = abs(rotation[canon_homo, homo_slot])
        homo_coef[spin] = coef
        if coef < OVERLAP_THRESHOLD:
            log.write(
                f"WARNING: The transformed {spin} HOMO is not the canonical {spin} HOMO "
                f"(coefficient {coef:.4f} < {OVERLAP_THRESHOLD}).\n"
            )

    # Full transformed MO sets (rows = MOs): occ. sorted by energy, virt. (incl. targets) canonical
    a_order = np.argsort(a_occ_ener)
    b_order = np.argsort(b_occ_ener)
    a_full_coef = C_a_full.copy()
    b_full_coef = C_b_full.copy()
    a_full_coef[:n_alpha_elec] = C_a_occ_f[:, a_order].T
    b_full_coef[:n_beta_elec] = C_b_occ_f[:, b_order].T


    a_full_ener = mo_energies(a_full_coef.T, F_a)
    b_full_ener = mo_energies(b_full_coef.T, F_b)

    # Prime: transformed MO (alpha occ. is rotated if there are beta targets, and vice versa)
    def a_label(idx):
        rotated = n_b_targ > 0 and idx < n_alpha_elec
        return f"a_{idx + 1}" + ("'" if rotated else "")

    def b_label(idx):
        rotated = n_a_targ > 0 and idx < n_beta_elec
        return f"b_{idx + 1}" + ("'" if rotated else "")

    # Pairs: (type, alpha MO index, beta MO index) in the full transformed sets
    pairs = []
    for j in range(n_b_targ):
        a_idx = int(np.where(a_order == a_slots[j])[0][0])
        pairs.append(("a-SOMO/b-SUMO", a_idx, b_targ_idx[j]))
    for j in range(n_a_targ):
        b_idx = int(np.where(b_order == b_slots[j])[0][0])
        pairs.append(("b-SOMO/a-SUMO", a_targ_idx[j], b_idx))

    n_show = max([n_alpha_elec] + [i + 1 for i in a_targ_idx + b_targ_idx])
    final_ovlp = a_full_coef[:n_show] @ S_bf @ b_full_coef[:n_show].T
    write_header(log, "FINAL OVERLAP")
    print_overlap(final_ovlp, 10, log, n_show, a_homo_idx, b_homo_idx)

    # Top MOs: canonical vs transformed energies; best beta partner of each transformed alpha MO
    n_rows = min(20, n_show)
    print_mo_energies(
        log,
        mo_energies(C_a_full.T[:, :n_show], F_a),
        a_full_ener[:n_show],
        mo_energies(C_b_full.T[:, :n_show], F_b),
        b_full_ener[:n_show],
        n_rows,
    )
    matches = []
    for a_idx in range(n_show - 1, n_show - 1 - n_rows, -1):
        b_idx, ovlp = match_orbital(final_ovlp[a_idx])
        matches.append(
            (a_label(a_idx), None if b_idx is None else b_label(b_idx), ovlp)
        )
    print_matching(log, matches, OVERLAP_THRESHOLD)

    write_header(log, "MATCHED PAIRS")
    write_columns(log, "type             alpha      beta        S_ij")
    for kind, a_idx, b_idx in pairs:
        ovlp = a_full_coef[a_idx] @ S_bf @ b_full_coef[b_idx]
        log.write(
            f"{kind:<15s}  {a_label(a_idx):<9s}  {b_label(b_idx):<9s} {ovlp:>7.4f}\n"
        )
        if abs(ovlp) < OVERLAP_THRESHOLD:
            log.write(
                f"WARNING: {a_label(a_idx)} and {b_label(b_idx)} overlap only {abs(ovlp):.4f}.\n"
            )

    # SHI gaps of the occ.-virt. pairs
    a_homo_ener = a_occ_ener[a_homo_slot]
    b_homo_ener = b_occ_ener[b_homo_slot]
    # * : the transformed HOMO of that spin is not the canonical HOMO
    star = {spin: "*" if coef < OVERLAP_THRESHOLD else " " for spin, coef in homo_coef.items()}
    a_canon_homo = mo_energies(C_a_occ[:, [a_homo_idx]], F_a)[0]
    b_canon_homo = mo_energies(C_b_occ[:, [b_homo_idx]], F_b)[0]
    print_homo(
        log,
        [
            ("alpha", f"a_{a_homo_idx + 1}", a_canon_homo,
             a_label(n_alpha_elec - 1), a_homo_ener, homo_coef["a"]),
            ("beta", f"b_{b_homo_idx + 1}", b_canon_homo,
             b_label(n_beta_elec - 1), b_homo_ener, homo_coef["b"]),
        ],
        OVERLAP_THRESHOLD,
    )
    write_header(log, "SHI GAP")
    write_columns(
        log, f"{'SOMO':<7s}  {'E_SOMO':>8s}    {'SUMO':<7s}  {'E_SUMO':>8s}    {'SHI gap':>7s}"
    )
    for kind, a_idx, b_idx in pairs:
        if kind == "a-SOMO/b-SUMO":
            somo_label, sumo_label = a_label(a_idx), b_label(b_idx)
            somo_ener, sumo_ener, homo_ener = (
                a_full_ener[a_idx],
                b_full_ener[b_idx],
                a_homo_ener,
            )

            homo_star = star["a"]
        else:
            somo_label, sumo_label = b_label(b_idx), a_label(a_idx)
            somo_ener, sumo_ener, homo_ener = (
                b_full_ener[b_idx],
                a_full_ener[a_idx],
                b_homo_ener,
            )

            homo_star = star["b"]
        shi_gap = homo_ener - somo_ener
        log.write(
            f"{somo_label:<7s}  {somo_ener:>8.4f}    {sumo_label:<7s}  {sumo_ener:>8.4f}    "
            f"{shi_gap:>7.4f}{homo_star}\n"
        )
        print(somo_label, sumo_label, shi_gap)
    if "*" in star.values():
        log.write(
            "\n* SHI gap = E(transformed HOMO) - E_SOMO\n"
        )

    if args.fch:
        write_fchk(
            args.fch,
            {
                "alpha": (
                    a_full_coef,
                    a_full_ener / HARTREE_TO_EV,
                ),  # fchk stores Hartree
                "beta": (b_full_coef, b_full_ener / HARTREE_TO_EV),
            },
        )
        log.write(
            "\nTransformed alpha and beta MOs written to transformed_orbitals.fchk\n"
        )
    if args.movecs:
        write_ascii_movecs(args.movecs, nbas, a_full_ener, a_full_coef)
        log.write("\nOnly the alpha MOs are written to the NWChem movecs file.\n")
    return True


if args.target is None:
    # Default: one beta LUMO per unpaired electron (n_beta > n_alpha: alpha LUMOs instead)
    n_unpaired = n_alpha_elec - n_beta_elec
    if n_unpaired == 0:
        log.write("\nERROR: closed shell (n_alpha = n_beta): please give --target.\n")
        log.close()
        sys.exit("ERROR: closed shell (n_alpha = n_beta): please give --target.")
    spin = "b" if n_unpaired > 0 else "a"
    args.target = [f"{spin}{i}" for i in range(abs(n_unpaired))]
    log.write(
        f"\nDefault targets for {abs(n_unpaired)} unpaired electron(s): {' '.join(args.target)}\n"
    )

try:
    a_targets, b_targets = parse_target_lumos(
        args.target, n_alpha_elec, n_beta_elec, nbas
    )
except ValueError as error:
    log.write(f"\nERROR: {error}\n")
    log.close()
    sys.exit(f"ERROR: {error}")
match_targets(a_targets, b_targets)


log.write(f"\nTotal elapsed time: {time.time() - start_time:.1f} seconds\n")
log.close()
