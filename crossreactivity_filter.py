#!/usr/bin/env python
"""
Cross-species cross-reactivity filter for designed binders.

Question it answers: will this binder, designed against the human target, also bind the
orthologue (mouse, cyno, ...)? Without predicting anything against the orthologue.

The logic: if the binder's contact footprint lands only on residues that are IDENTICAL
between the two species, it binds the orthologue by construction. The failure mode is
footprint SPILL onto a substituted position. So this measures the footprint and reports
which substituted residues it touches -- CPU only, seconds per design, and it needs no
orthologue structure (which for mouse EGFR does not exist: zero PDB entries for Q01279).

THE NUMBERING FRAME IS DERIVED, NOT ASSUMED. The target PDB's observed sequence is
aligned to the reference FASTA, so the offset between PDB numbering and UniProt numbering
is measured and reported. This matters: the week-1 EGFR target is 6ARU, whose mature
numbering runs 24 lower than the UniProt frame the challenge quotes. Hardcoding an offset
is how an epitope silently moves by 24 residues.

Substitutions are split into `divergent` (BLOSUM62 <= 0, a real risk) and `conservative`
(BLOSUM62 > 0, usually tolerated) so a design is not thrown away for an I->M.

Standalone by design: imports nothing from generate_binders.py.

Usage
-----
    # what differs, in the target's own numbering -- works with no designs yet
    python crossreactivity_filter.py --target t.pdb --target_chain A \\
        --ref human.fasta --ortholog mouse.fasta --list_divergent

    # screen a finished run
    python crossreactivity_filter.py --target t.pdb --target_chain A \\
        --ref human.fasta --ortholog mouse.fasta \\
        --results_dir ./run/ --glob 'top_designs/*.pdb' --binder_chain B \\
        --out_csv crossreact.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from proteaflow.structure import (
    AA3_TO_1 as THREE2ONE,
    align_complex_resnums_to_target,
    load_chain_residues,
)

CONTACT_CUT = 4.5


def read_fasta(path):
    seq = []
    with open(path) as fh:
        for line in fh:
            if not line.startswith(">"):
                seq.append(line.strip())
    return "".join(seq)


def pdb_chain(path, chain):
    """{resnum: (resname1, {atom: xyz})} for one chain from PDB or mmCIF (no temp leaks)."""
    raw = load_chain_residues(path, chain, heavy_only=True)
    out = {}
    for num, (rname, atoms) in raw.items():
        if rname in THREE2ONE:
            out[num] = [THREE2ONE[rname], atoms]
    return out


def map_pdb_to_ref(pdb_res, ref_seq):
    """Align the chain's observed sequence to the reference. Returns
    {pdb_resnum: ref_index0} plus the modal offset, so the frame is measured."""
    from Bio.Align import PairwiseAligner, substitution_matrices
    nums = sorted(pdb_res)
    obs = "".join(pdb_res[n][0] for n in nums)
    al = PairwiseAligner(mode="global", substitution_matrix=substitution_matrices.load("BLOSUM62"),
                         open_gap_score=-11, extend_gap_score=-1)
    al.target_end_gap_score = al.query_end_gap_score = 0.0
    a = al.align(ref_seq, obs)[0]
    m = {}
    for (r0, r1), (q0, q1) in zip(*a.aligned):
        for k in range(r1 - r0):
            m[nums[q0 + k]] = r0 + k
    if not m:
        return {}, None, 0.0
    offs = [v + 1 - k for k, v in m.items()]          # uniprot(1-based) - pdbnum
    modal = max(set(offs), key=offs.count)
    ident = sum(1 for k, v in m.items() if pdb_res[k][0] == ref_seq[v]) / len(m)
    return m, modal, ident


def species_diff(pdb_res, ref_seq, orth_seq):
    """{pdb_resnum: dict} for every observed residue, classifying the orthologue."""
    from Bio.Align import PairwiseAligner, substitution_matrices
    bl = substitution_matrices.load("BLOSUM62")
    pdb2ref, offset, ident = map_pdb_to_ref(pdb_res, ref_seq)
    al = PairwiseAligner(mode="global", substitution_matrix=bl,
                         open_gap_score=-11, extend_gap_score=-1)
    a = al.align(ref_seq, orth_seq)[0]
    ref2orth = {}
    ri = oi = 0
    for rc, oc in zip(a[0], a[1]):
        if rc != "-" and oc != "-":
            ref2orth[ri] = oi
        if rc != "-":
            ri += 1
        if oc != "-":
            oi += 1
    out = {}
    for num, ridx in pdb2ref.items():
        aa = pdb_res[num][0]
        oidx = ref2orth.get(ridx)
        oaa = orth_seq[oidx] if oidx is not None else None
        if oaa is None:
            cls = "gap"
        elif oaa == aa:
            cls = "identical"
        else:
            try:
                cls = "conservative" if bl[aa][oaa] > 0 else "divergent"
            except (KeyError, IndexError):
                cls = "divergent"
        out[num] = {"aa": aa, "ref_index1": ridx + 1, "ortholog": oaa, "class": cls}
    return out, offset, ident


def footprint(complex_pdb, binder_chain, target_chain, cutoff=CONTACT_CUT,
              target_seq=None, target_resnums=None):
    """Target residue numbers contacted by the binder, mapped to canonical target PDB frame.

    Boltz-2 / BoltzGen / PXDesign renumber output complexes from 1, whereas species_diff()
    is indexed in the original target PDB frame. Mapping complex target resnums back to
    target_resnums via sequence alignment prevents silent false-PASSes on renumbered CIFs.
    """
    import numpy as np
    b = pdb_chain(complex_pdb, binder_chain)
    t = pdb_chain(complex_pdb, target_chain)
    if not b or not t:
        return None
    bc = np.asarray([c for v in b.values() for c in v[1].values()])
    raw_hit = set()
    c2 = cutoff * cutoff
    for num, (_, atoms) in t.items():
        tc = np.asarray(list(atoms.values()))
        if not len(tc) or not len(bc):
            continue
        if ((tc[:, None, :] - bc[None, :, :]) ** 2).sum(-1).min() < c2:
            raw_hit.add(num)

    if target_seq and target_resnums:
        c_nums = sorted(t.keys())
        c_seq = "".join(t[n][0] for n in c_nums)
        res_map = align_complex_resnums_to_target(c_seq, c_nums, target_seq, target_resnums)
        if res_map:
            return {res_map[n] for n in raw_hit if n in res_map}
    return raw_hit


def main():
    ap = argparse.ArgumentParser(
        description="Reject designs whose footprint touches species-substituted residues",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="target structure the designs were made against")
    ap.add_argument("--target_chain", default="A")
    ap.add_argument("--ref", required=True, help="reference-species FASTA (e.g. human UniProt)")
    ap.add_argument("--ortholog", required=True, help="orthologue FASTA (e.g. mouse)")
    ap.add_argument("--binder_chain", default="B")
    ap.add_argument("--complex", help="one complex to screen")
    ap.add_argument("--results_dir", help="a run directory to screen")
    ap.add_argument("--glob", default="top_designs/rank*.cif",
                    help="pattern under --results_dir (default: top_designs/rank*.cif; falls back to rank*.pdb)")
    ap.add_argument("--contact_dist", type=float, default=CONTACT_CUT)
    ap.add_argument("--fail_on_conservative", action="store_true",
                    help="also fail a design for BLOSUM62-POSITIVE substitutions. Off by "
                         "default: those are usually tolerated, and failing on them would "
                         "reject most of the cetuximab-class epitope for an I->M.")
    ap.add_argument("--max_divergent", type=int, default=0,
                    help="how many divergent contacts a design may have and still pass "
                         "(default 0 = none)")
    ap.add_argument("--list_divergent", action="store_true",
                    help="just print the substituted positions in target numbering and exit")
    ap.add_argument("--restrict", default=None,
                    help="only consider this residue range in target numbering, e.g. 311-480")
    ap.add_argument("--out_csv")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    tres = pdb_chain(args.target, args.target_chain)
    if not tres:
        print(f"ERROR: chain {args.target_chain!r} not found in {args.target}", file=sys.stderr)
        return 1
    diff, offset, ident = species_diff(tres, read_fasta(args.ref), read_fasta(args.ortholog))
    if args.restrict:
        lo, hi = (int(x) for x in args.restrict.split("-"))
        diff = {k: v for k, v in diff.items() if lo <= k <= hi}

    div = sorted(k for k, v in diff.items() if v["class"] == "divergent")
    conv = sorted(k for k, v in diff.items() if v["class"] == "conservative")
    same = sum(1 for v in diff.values() if v["class"] == "identical")

    print(f"# target {Path(args.target).name} chain {args.target_chain}: "
          f"{len(diff)} residues compared", file=sys.stderr)
    print(f"# NUMBERING FRAME MEASURED: reference number = PDB number + {offset}  "
          f"({ident:.1%} identity to the reference over the aligned region)", file=sys.stderr)
    print(f"# identical {same}  conservative {len(conv)}  DIVERGENT {len(div)}", file=sys.stderr)

    if args.list_divergent:
        print("\nDIVERGENT (BLOSUM62 <= 0) — reject footprints touching these")
        print("  target numbering: " + ",".join(map(str, div)))
        print("  reference frame : " + ",".join(str(diff[k]['ref_index1']) for k in div))
        for k in div:
            v = diff[k]
            print(f"    {v['aa']}{k} (ref {v['ref_index1']}) -> {v['ortholog']}")
        print("\nCONSERVATIVE (BLOSUM62 > 0) — usually tolerated")
        print("  target numbering: " + ",".join(map(str, conv)))
        for k in conv:
            v = diff[k]
            print(f"    {v['aa']}{k} (ref {v['ref_index1']}) -> {v['ortholog']}")
        return 0

    if args.complex:
        designs = [Path(args.complex)]
    elif args.results_dir:
        designs = sorted(Path(args.results_dir).glob(args.glob))
        if not designs and args.glob == "top_designs/rank*.cif":
            designs = sorted(Path(args.results_dir).glob("top_designs/rank*.pdb"))
    else:
        ap.error("need --complex, --results_dir or --list_divergent")
    if not designs:
        print("ERROR: no design structures found", file=sys.stderr)
        return 1

    t_nums = sorted(tres.keys())
    t_seq = "".join(tres[n][0] for n in t_nums)

    rows = []
    for d in designs:
        fp = footprint(d, args.binder_chain, args.target_chain, args.contact_dist,
                       target_seq=t_seq, target_resnums=t_nums)
        if fp is None:
            rows.append({
                "design": d.name, "n_contacts": 0, "n_divergent": 0,
                "n_divergent_contacted": 0, "divergent_contacted": "",
                "n_conservative_contacted": 0, "conservative_contacted": "",
                "passes": False, "error": "chain missing",
            })
            continue
        hit_div = sorted(n for n in fp if diff.get(n, {}).get("class") == "divergent")
        hit_con = sorted(n for n in fp if diff.get(n, {}).get("class") == "conservative")
        bad = len(hit_div) + (len(hit_con) if args.fail_on_conservative else 0)
        rows.append({
            "design": d.name,
            "n_contacts": len(fp),
            "n_divergent": len(hit_div),
            "n_divergent_contacted": len(hit_div),
            "divergent_contacted": ",".join(f"{diff[n]['aa']}{n}>{diff[n]['ortholog']}" for n in hit_div),
            "n_conservative_contacted": len(hit_con),
            "conservative_contacted": ",".join(f"{diff[n]['aa']}{n}>{diff[n]['ortholog']}" for n in hit_con),
            "passes": bad <= args.max_divergent,
            "error": "",
        })

    npass = sum(1 for r in rows if r.get("passes"))
    if args.json:
        print(json.dumps({"offset": offset, "divergent_positions": div, "designs": rows},
                         indent=2, default=str))
    else:
        print(f"\n{'design':<44}{'contacts':>9}{'divergent':>10}  {'':4}")
        for r in sorted(rows, key=lambda x: (not x.get("passes"), x.get("n_divergent_contacted", 99))):
            print(f"{r['design']:<44}{r.get('n_contacts',0):>9}{r.get('n_divergent_contacted',0):>10}"
                  f"  {'PASS' if r.get('passes') else 'fail'}"
                  + (f"  {r.get('divergent_contacted','')}" if r.get("divergent_contacted") else ""))
        print(f"\n{npass}/{len(rows)} designs contact no divergent residue "
              f"(max_divergent={args.max_divergent})")

    if args.out_csv and rows:
        fieldnames = [
            "design", "n_contacts", "n_divergent", "n_divergent_contacted",
            "divergent_contacted", "n_conservative_contacted",
            "conservative_contacted", "passes", "error",
        ]
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.out_csv}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
