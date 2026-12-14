RULE_WIDTH = 70


def write_header(log, title, width=RULE_WIDTH):
    # Section header, preceded by two blank lines (end of the previous section/table)
    rule = "=" * width
    log.write(f"\n\n{rule}\n{title.center(width).rstrip()}\n{rule}\n")


def write_columns(log, header):
    # Column header of a table (one blank line after the section header), underlined to its width
    log.write(f"\n{header}\n{'-' * len(header)}\n")


def format_overlap(value):
    # 1% is the threshold. If ovlp < 1% --> print nothing
    if abs(value) < 0.01:
        return "         "
    return f"{value: >+9.4f}".replace("+", " ")


def label_mo(idx, homo_idx):
    return "[*]" if idx <= homo_idx else "[ ]"


def print_overlap(ovlp, n_show, log, n_alpha_elec, a_homo_idx, b_homo_idx):
    show_range = range(max(0, n_alpha_elec - n_show), n_alpha_elec)
    log.write("          " + "".join(f"    b_{b_idx + 1:04d}" for b_idx in show_range) + "\n")
    log.write(
        "          "
        + "".join(f"       {label_mo(b_idx, b_homo_idx)}" for b_idx in show_range)
        + "\n"
    )

    log.write("-" * (10 + 10 * len(show_range)) + "\n")
    for a_idx in show_range:
        row = f"a_{a_idx + 1:04d} {label_mo(a_idx, a_homo_idx)}"
        row += "".join(
            f" {format_overlap(ovlp[a_idx][b_idx])}"
            for b_idx in show_range
        )
        log.write(row + "\n")

    log.write("\n NOTE: [*] = occupied      [ ] = virtual\n")


def print_mo_energies(log, a_canon, a_transf, b_canon, b_transf, n_rows=20):
    # MO energies (eV), canonical vs transformed, for the top n_rows MOs (highest index first).
    # The arrays hold the energies of MOs 1..n (same length for alpha and beta).
    n_mo = len(a_canon)
    n_rows = min(n_rows, n_mo)
    write_header(log, f"MO ENERGIES (eV), top {n_rows} MOs")
    write_columns(log, "MO        alpha canon.  alpha transf.   beta canon.   beta transf.")
    for idx in range(n_mo - 1, n_mo - 1 - n_rows, -1):
        log.write(
            f"{idx + 1:<8d}{a_canon[idx]:>14.4f}{a_transf[idx]:>15.4f}"
            f"{b_canon[idx]:>14.4f}{b_transf[idx]:>15.4f}\n"
        )


def print_matching(log, matches, threshold):
    # matches: (alpha label, beta label or None, S_ij) for each alpha MO, highest first
    write_header(log, f"MATCHING, top {len(matches)} alpha MOs")
    write_columns(log, "alpha       beta          S_ij")
    for a_lab, b_lab, ovlp in matches:
        if b_lab is None:
            log.write(f"{a_lab:<10s}  {'-':<10s}  no partner\n")
        else:
            log.write(f"{a_lab:<10s}  {b_lab:<10s}{ovlp:>8.4f}\n")
    log.write(f"\nbeta = transformed beta MO with the largest |S_ij| (>= {threshold}).\n")


def print_homo(log, rows, threshold):
    # rows: (spin, canonical label, canonical E, transformed label, transformed E, |<canon.|transf.>|)
    write_header(log, "HOMO: CANONICAL vs TRANSFORMED")
    write_columns(
        log,
        f"{'spin':<6s}  {'canonical':<9s}  {'E (eV)':>8s}    {'transformed':<11s}  {'E (eV)':>8s}"
        f"    {'overlap':>7s}",
    )
    for spin, c_lab, c_ener, t_lab, t_ener, ovlp in rows:
        star = "*" if ovlp < threshold else ""
        log.write(
            f"{spin:<6s}  {c_lab:<9s}  {c_ener:>8.4f}    {t_lab:<11s}  {t_ener:>8.4f}    {ovlp:>7.4f}{star}\n"
        )
