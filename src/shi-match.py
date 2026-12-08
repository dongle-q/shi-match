#!/usr/bin/env python3
import argparse
import glob
import os
import sys
import time
from functools import reduce

import jax
import numpy as np

from file47_parser import get_dat_from_file47
from gaussian_io import write_fchk
from nwchem_io import write_ascii_movecs
from orbital_matching import (
    minimize_rotation,
    parse_target_lumos,
)
from printing_utils import RULE_WIDTH, print_overlap, write_header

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
    default=["b0"],
    help="Targeting virtual MOs to match, counting from 0, a=alpha, b=beta. Default: b0",
)

parser.add_argument(
    "--overlap-threshold",
    type=float,
    default=0.95,
    help="Overlap threshold (0 < value <= 1) for alpha-beta pairs: alpha/beta target pairs with a larger overlap are "
    "removed (virt.-virt., no SHI); warn if a matched pair or |<canonical HOMO|transformed HOMO>| is smaller. Default: 0.95",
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

parser.add_argument(
    "-hw",
    "--hardware",
    default=None,
    help="Hardware platform to use (cpu, cuda, rocm, tpu). Use cuda for NVIDIA GPU and rocm for AMD GPU.",
)

args = parser.parse_args()
if not 0.0 < args.overlap_threshold <= 1.0:
    parser.error("--overlap-threshold must be in (0, 1].")

# JAX setup
# IMPORTANT: default JAX is float32, while numpy and scipy are float64.
jax.config.update("jax_enable_x64", True)

if args.hardware is None:
    jax.config.update("jax_platforms", "cpu")
else:
    hardware = args.hardware.lower()
    if hardware not in ["cpu", "cuda", "rocm", "tpu"]:
        parser.error(
            "Invalid hardware option. Please choose from 'cpu', 'cuda', 'rocm', or 'tpu'."
        )
    else:
        jax.config.update("jax_platforms", hardware)

# Create a log file and print the header
log = open("shi_match.log", "w")
log.write(f"""
                    777000SPIN-DOWN
                   7770000000000000
                  777
                 777  000   000  IDE    MOLECULAR0000        AU     TRANSFORM  CONJUGATE  000   000
       ^        777   000   000  NTI    ORBITAL000000       TODI    000000000  GRADIENT0  000   000
     <HHH>     777    HOMO00000  TY0    0000000000000      FFEREN      000     000        00000SUMO
       H      777     SOMO00000  MAT    0000000000000     TIA  TIO     000     000        00000HOMO
       H     777      000   000  100    000 00000 000    N000000000    000     000        000   000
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
    # Orbital energies (eV) of the MOs in the columns of coef
    return HARTREE_TO_EV * np.sum(coef * (fock @ coef), axis=0)


def lumo_label(spin, idx):
    n_occ = n_alpha_elec if spin == "a" else n_beta_elec
    name = "alpha" if spin == "a" else "beta"
    return f"{spin}{idx + 1} ({name} LUMO{f'+{idx - n_occ}' if idx > n_occ else ''})"


def classify_shi(somo_is_homo, shi_gap, own_homo_ener, other_homo_ener):
    # own: spin of the SOMO; other: spin of the SUMO
    if somo_is_homo and other_homo_ener < own_homo_ener:
        return "non-SHI"
    if somo_is_homo and other_homo_ener > own_homo_ener:
        return "partial"
    if shi_gap > 0.0 and other_homo_ener > own_homo_ener:
        return "SHI"
    return "undetermined"


def match_targets(a_targ_idx, b_targ_idx):
    """
    Step 0: Remove VIR. ALPHA / VIR. BETA target pairs that already match (no SHI)
    Step 1: Rotate OCC. ALPHA --> match OCC. BETA + BETA targets
            (ALPHA targets are included in the overlap, but not rotated)
    Step 2: Rotate OCC. BETA  --> match OCC. ALPHA + ALPHA targets, without the frozen
            a-SOMO/b-SUMO pairs from step 1

    The targets themselves are never rotated.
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
        f"Targets: {', '.join(target_labels)}\n"
        f"Overlap threshold: {OVERLAP_THRESHOLD}\n"
    )

    # Space check: (alpha occ. + alpha targets) vs (beta occ. + beta targets).
    # SVD: all close to 1
    # This check is different from initial guess, which uses only OCC. space.
    space_sigma = np.linalg.svd(
        np.hstack((C_a_occ, C_a_targets)).T @ S_bf @ np.hstack((C_b_occ, C_b_targets)),
        compute_uv=False,
    )
    log.write(
        f"\nSpace check: alpha occ. + targets ({n_alpha_elec + len(a_targ_idx)} MOs) vs "
        f"beta occ. + targets ({n_beta_elec + len(b_targ_idx)} MOs)\n"
        f"             smallest singular value = {space_sigma.min():.4f}\n"
    )
    if space_sigma.min() < SPACE_ERROR_THRESHOLD:
        log.write(
            f"ERROR: smallest singular value < {SPACE_ERROR_THRESHOLD}: the alpha and beta spaces do not "
            "match, there's no rotation to pair them. Please check the targets.\n"
        )
        log.close()
        sys.exit("ERROR: Mismatched space. HINT: Possibly targeting the wrong orbitals.")

    # Step 0: remove alpha/beta target pairs that already match (virt.-virt.: no SHI) -----------
    vv_pairs = []
    if a_targ_idx and b_targ_idx:
        targ_ovlp = abs(C_a_targets.T @ S_bf @ C_b_targets)
        for i, j in zip(*np.where(targ_ovlp >= OVERLAP_THRESHOLD)):
            if all(i != p and j != q for p, q in vv_pairs):
                vv_pairs.append((int(i), int(j)))
        log.write(
            f"\nStep 0: alpha/beta target pairs with overlap >= {OVERLAP_THRESHOLD} are removed "
            "(virt.-virt.: no SHI)\n"
            + "".join(
                f"        {lumo_label('a', a_targ_idx[i])} - {lumo_label('b', b_targ_idx[j])}: "
                f"{targ_ovlp[i, j]:.4f}\n"
                for i, j in vv_pairs
            )
            + ("        none\n" if not vv_pairs else "")
        )
    a_keep = [i for i in range(len(a_targ_idx)) if i not in [p for p, _ in vv_pairs]]
    b_keep = [j for j in range(len(b_targ_idx)) if j not in [q for _, q in vv_pairs]]
    a_targ_idx = [a_targ_idx[i] for i in a_keep]
    b_targ_idx = [b_targ_idx[j] for j in b_keep]
    C_a_targets, C_b_targets = C_a_targets[:, a_keep], C_b_targets[:, b_keep]
    n_a_rem, n_b_rem = len(a_targ_idx), len(b_targ_idx)

    # Minimization: match all occ. MOs one-to-one ---------------------------------------------
    # Reference columns: occ. MOs of the other spin in their original order, then the targets
    # (as in the Jun-2026 version). The partners of the targets end up in the last positions
    # of the rotated occ. set. The targets themselves are never rotated.
    R_a, a_slots = np.eye(n_alpha_elec), []
    R_b, b_slots = np.eye(n_beta_elec), []
    if n_alpha_elec + n_a_rem != n_beta_elec + n_b_rem:
        log.write(
            f"\nERROR: alpha occ. + targets ({n_alpha_elec + n_a_rem}) and beta occ. + targets "
            f"({n_beta_elec + n_b_rem}) differ, so they cannot be matched one-to-one.\n"
        )
        log.close()
        sys.exit("ERROR: alpha and beta spaces differ in size. Check the number of targets.")
    if n_b_rem > 0:
        # Step 1: rotate alpha occ. to match the beta targets.
        # Rows: alpha occ. (rotated), then the alpha targets (included, not rotated).
        # Columns: beta occ., then the beta targets, then the top n_a_rem beta occ. MOs, which
        # sit opposite the alpha targets (their partners are found in step 2).
        # Without alpha targets this is alpha occ. vs beta occ. + beta targets (Jun-2026).
        log.write("\nStep 1: rotate alpha occ. to match the beta targets\n")
        n_b_keep = n_beta_elec - n_a_rem
        b_ref = np.hstack((C_b_occ[:, :n_b_keep], C_b_targets, C_b_occ[:, n_b_keep:]))
        a_rows = np.hstack((C_a_occ, C_a_targets))
        R_a, _ = minimize_rotation(a_rows.T @ S_bf @ b_ref, log, n_fixed=n_a_rem)
        a_slots = list(range(n_alpha_elec - n_b_rem, n_alpha_elec))
    if n_a_rem > 0:
        # Step 2: rotate beta occ. to match the alpha targets.
        # Reference: alpha occ. without the frozen partners of the beta targets (step 1),
        # then the alpha targets.
        log.write("\nStep 2: rotate beta occ. to match the alpha targets (step 1 pairs frozen)\n")
        a_ref = np.hstack((np.delete(C_a_occ @ R_a, a_slots, axis=1), C_a_targets))
        R_b, _ = minimize_rotation(C_b_occ.T @ S_bf @ a_ref, log)
        b_slots = list(range(n_beta_elec - n_a_rem, n_beta_elec))

    C_a_occ_f = C_a_occ @ R_a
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
    log.write(
        f"\nRemaining alpha occ. / beta occ. MOs: {n_small} singular value(s) below {OVERLAP_THRESHOLD} "
        f"(smallest {rest_sigma.min():.4f})\n"
    )
    if n_small > 0:
        log.write(
            "WARNING: some occ. MOs have no partner of the other spin. Consider more targets.\n"
        )

    # HOMO check: transformed HOMO should still be the canonical HOMO
    a_homo_slot = int(np.argmax(a_occ_ener))
    b_homo_slot = int(np.argmax(b_occ_ener))
    for spin, rotation, homo_slot, canon_homo in (
        ("alpha", R_a, a_homo_slot, a_homo_idx),
        ("beta", R_b, b_homo_slot, b_homo_idx),
    ):
        coef = abs(rotation[canon_homo, homo_slot])
        log.write(f"|<canonical {spin} HOMO|transformed {spin} HOMO>| = {coef:.4f}\n")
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

    # Sanity check: the transformation must be unitary and must not mix occ. and virt. MOs
    log.write("\nUnitarity check (max. absolute deviation):\n")
    for spin, full_coef, canon_coef, n_occ in (
        ("alpha", a_full_coef, C_a_full, n_alpha_elec),
        ("beta", b_full_coef, C_b_full, n_beta_elec),
    ):
        # C' S C'^T = I  and  <transformed occ.|canonical virt.> = 0
        ortho_err = abs(full_coef @ S_bf @ full_coef.T - np.eye(nbas)).max()
        mix_err = abs(full_coef[:n_occ] @ S_bf @ canon_coef[n_occ:].T).max()
        log.write(
            f"  {spin:<5s}: |C'.S.C'^T - 1| = {ortho_err:.1e},  "
            f"|<occ.'|canonical virt.>| = {mix_err:.1e}\n"
        )
        if max(ortho_err, mix_err) > 1e-6:
            log.write(f"WARNING: the {spin} transformation is not unitary within the occ. space.\n")

    a_full_ener = mo_energies(a_full_coef.T, F_a)
    b_full_ener = mo_energies(b_full_coef.T, F_b)

    # Prime: transformed MO (alpha occ. is rotated if there are beta targets, and vice versa)
    def a_label(idx):
        rotated = n_b_rem > 0 and idx < n_alpha_elec
        return f"a_{idx + 1}" + ("'" if rotated else "")

    def b_label(idx):
        rotated = n_a_rem > 0 and idx < n_beta_elec
        return f"b_{idx + 1}" + ("'" if rotated else "")

    # Pairs: (type, alpha MO index, beta MO index) in the full transformed sets
    pairs = []
    for j in range(n_b_rem):
        a_idx = int(np.where(a_order == a_slots[j])[0][0])
        pairs.append(("a-SOMO/b-SUMO", a_idx, b_targ_idx[j]))
    for j in range(n_a_rem):
        b_idx = int(np.where(b_order == b_slots[j])[0][0])
        pairs.append(("b-SOMO/a-SUMO", a_targ_idx[j], b_idx))

    n_show = max([n_alpha_elec] + [i + 1 for i in a_targ_idx + b_targ_idx])
    final_ovlp = a_full_coef[:n_show] @ S_bf @ b_full_coef[:n_show].T
    write_header(log, "FINAL OVERLAP")
    print_overlap(final_ovlp, 10, log, n_show, a_homo_idx, b_homo_idx)

    write_header(log, "MATCHED PAIRS")
    log.write(
        "type             alpha      beta        S_ij   E_alpha(eV)  E_beta(eV)\n"
        + "-" * RULE_WIDTH
        + "\n"
    )
    for kind, a_idx, b_idx in pairs:
        ovlp = a_full_coef[a_idx] @ S_bf @ b_full_coef[b_idx]
        log.write(
            f"{kind:<15s}  {a_label(a_idx):<9s}  {b_label(b_idx):<9s} {ovlp:>7.4f}  "
            f"{a_full_ener[a_idx]:>11.3f}  {b_full_ener[b_idx]:>10.3f}\n"
        )
        if abs(ovlp) < OVERLAP_THRESHOLD:
            log.write(
                f"WARNING: {a_label(a_idx)} and {b_label(b_idx)} overlap only {abs(ovlp):.4f}.\n"
            )

    # SHI gaps of the occ.-virt. pairs
    a_homo_ener = a_occ_ener[a_homo_slot]
    b_homo_ener = b_occ_ener[b_homo_slot]
    write_header(log, "SHI GAP")
    log.write(
        f"Transformed HOMO (eV): alpha {a_homo_ener:.4f}, beta {b_homo_ener:.4f}\n\n"
        "SOMO        SUMO         E_HOMO     E_SOMO     E_SUMO   SHI gap  class\n"
        + "-" * RULE_WIDTH
        + "\n"
    )
    for kind, a_idx, b_idx in pairs:
        if kind == "a-SOMO/b-SUMO":
            somo_label, sumo_label = a_label(a_idx), b_label(b_idx)
            somo_ener, sumo_ener, homo_ener = (
                a_full_ener[a_idx],
                b_full_ener[b_idx],
                a_homo_ener,
            )
            somo_is_homo = a_idx == n_alpha_elec - 1
            shi_class = classify_shi(
                somo_is_homo, homo_ener - somo_ener, a_homo_ener, b_homo_ener
            )
        else:
            somo_label, sumo_label = b_label(b_idx), a_label(a_idx)
            somo_ener, sumo_ener, homo_ener = (
                b_full_ener[b_idx],
                a_full_ener[a_idx],
                b_homo_ener,
            )
            somo_is_homo = b_idx == n_beta_elec - 1
            shi_class = classify_shi(
                somo_is_homo, homo_ener - somo_ener, b_homo_ener, a_homo_ener
            )
        shi_gap = 0.0 if somo_is_homo else homo_ener - somo_ener
        log.write(
            f"{somo_label:<10s}  {sumo_label:<10s} {homo_ener:>8.4f}   {somo_ener:>8.4f}   {sumo_ener:>8.4f}  "
            f" {shi_gap:>7.4f}  {'partial-SHI' if shi_class == 'partial' else shi_class}\n"
        )
        print(somo_label, sumo_label, shi_gap, shi_class)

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
