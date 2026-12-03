#!/usr/bin/env python3
"""ProteaFlow Multi-Axis Binder Judgement CLI (Tier 0/1 CPU, zero GPU required).

Evaluates any completed generate_binders.py or rerank_binders.py run across
7 orthogonal validation axes:
  1. Interface Confidence  (ipSAE_min, LIS, actifpTM, iPTM, pDockQ2, PAE)
  2. Epitope Precision     (SIF, site coverage, centroid distance, approach normal)
  3. Fold Stability        (monomer/complex pLDDT, refolding RMSD, Rg ratio)
  4. Interface Physics     (ipSAE*dG/dSASA, dG/dSASA, Sc, buried unsats, H-bonds, PLIP)
  5. Developability        (binder-only SAP, NetSolP, interface/surface K+E, sequence liabilities)
  6. Biological Context    (optional merge of pH selectivity, cross-reactivity, ortholog cofold)
  7. Portfolio Diversity   (Quality-Diversity MaxMin plate picker for 24/48/96-well ordering)

Usage:
    python judge_binders.py --results_dir ./runs/my_campaign/ --profile minibinder_default
    python judge_binders.py --results_dir ./runs/my_campaign/ --plate_size 48 \\
        --ph_csv ./ph_scores.csv --crossreact_csv ./cr.csv --ortholog_csv ./ortho.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from proteaflow.judgement import (
    TASK_PROFILES,
    compute_ipsae_from_files,
    compute_pdockq2,
    evaluate_campaign,
    parse_plip_xml,
    scan_sequence_liabilities,
    select_qd_plate,
)
from proteaflow.judgement.loader import load_rankings_dicts
from proteaflow.judgement.plip_features import find_plip_xml_for_design
from proteaflow.structure import load_chain_info, parse_site_spec


def _merge_auxiliary_csv(
    designs: List[Dict[str, Any]],
    csv_path: Optional[Path],
    col_map: Dict[str, str],
) -> int:
    if not csv_path or not csv_path.is_file():
        return 0
    by_id: Dict[str, Dict[str, Any]] = {}
    with open(csv_path, "r", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row.get("design_id") or row.get("design") or row.get("complex") or "").strip()
            if key:
                by_id[key] = row
                # Also index by stem stripped of rankNNN_ prefix
                stem = Path(key).stem
                if stem.startswith("rank") and "_" in stem:
                    by_id.setdefault(stem.split("_", 1)[1], row)
                by_id.setdefault(stem, row)

    matched = 0
    for d in designs:
        did = str(d.get("design_id", ""))
        hit = by_id.get(did)
        if not hit:
            continue
        matched += 1
        for src_col, dst_col in col_map.items():
            raw = hit.get(src_col)
            if raw not in (None, "", "N/A"):
                try:
                    d[dst_col] = float(raw)
                except ValueError:
                    d[dst_col] = raw
    return matched


def _backfill_pae_metrics(
    designs: List[Dict[str, Any]],
    results_dir: Path,
    target_len: Optional[int],
    n_tag: int = 0,
    c_tag: int = 0,
) -> int:
    """Compute ipSAE_min / LIS / actifpTM from cached Boltz-2 pae_*.npz files if missing."""
    boltz_preds = results_dir / "validation" / "boltz" / "boltz_results_batch_inputs" / "predictions"
    alt_boltz = results_dir / "validation" / "boltz"
    computed = 0

    for d in designs:
        existing = d.get("boltz_ipsae_min")
        if isinstance(existing, (int, float)) and not math.isnan(existing):
            continue
        did = str(d.get("design_id", ""))
        if not did or not target_len:
            continue
        seq = str(d.get("binder_sequence") or "")
        blen = len(seq) if seq else int(d.get("binder_length") or 0)
        if blen <= 0:
            continue

        pred_dir = boltz_preds / did
        if not pred_dir.is_dir():
            cand = alt_boltz / did / f"boltz_results_{did}" / "predictions" / did
            if cand.is_dir():
                pred_dir = cand
            else:
                continue
        pae_files = sorted(pred_dir.glob("pae_*.npz"))
        if not pae_files:
            continue
        plddt_files = sorted(pred_dir.glob("plddt_*.npz"))
        # binder_sequence in rankings.csv is untagged core; Boltz PAE includes n_tag + c_tag
        blen_total = blen + max(0, int(n_tag)) + max(0, int(c_tag))
        res = compute_ipsae_from_files(
            pae_files[0],
            target_len,
            blen_total,
            plddt_npz_path=plddt_files[0] if plddt_files else None,
            n_tag=n_tag,
            c_tag=c_tag,
        )
        d.update(res)
        # Recompute Overath combined ipsae_x_dg_dsasa
        dg_dsasa = d.get("rosetta_dg_dsasa")
        ipsae_min = res.get("boltz_ipsae_min", float("nan"))
        if (
            isinstance(dg_dsasa, (int, float))
            and not math.isnan(dg_dsasa)
            and isinstance(ipsae_min, (int, float))
            and not math.isnan(ipsae_min)
        ):
            d["ipsae_x_dg_dsasa"] = round(ipsae_min * dg_dsasa, 4)
        computed += 1

    return computed


def _backfill_plip_features(
    designs: List[Dict[str, Any]],
    results_dir: Path,
    site_resnums: Optional[List[int]],
) -> int:
    plip_dir = results_dir / "plip_analysis"
    if not plip_dir.is_dir():
        return 0
    matched = 0
    for d in designs:
        did = str(d.get("design_id", ""))
        xml_p = find_plip_xml_for_design(plip_dir, did)
        if xml_p is None:
            continue
        dsasa = d.get("rosetta_dsasa")
        feats = parse_plip_xml(
            xml_p,
            site_resnums=site_resnums,
            rosetta_dsasa=dsasa if isinstance(dsasa, (int, float)) else None,
        )
        d.update(feats)
        matched += 1
    return matched


def _write_csv(rows: List[Dict[str, Any]], out_path: Path) -> None:
    if not rows:
        return
    fieldnames: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            clean = {}
            for k in fieldnames:
                v = r.get(k, "")
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                    clean[k] = ""
                else:
                    clean[k] = v
            w.writerow(clean)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="ProteaFlow Multi-Axis Binder Judgement Engine (CPU)")
    ap.add_argument("--results_dir", "--run_dir", dest="results_dir", required=True,
                    help="Existing run directory containing rankings.csv")
    ap.add_argument("--out_dir", default=None, help="Output directory (default: same as --results_dir)")
    ap.add_argument(
        "--profile",
        default="minibinder_default",
        choices=sorted(TASK_PROFILES.keys()),
        help="Judgement profile controlling axis weights and hard gates",
    )
    ap.add_argument("--target", default=None, help="Optional target PDB/CIF (for target_len PAE backfill)")
    ap.add_argument("--site", default=None, help="Optional site spec e.g. 'A:54,56,66,115' (for PLIP site H-bonds)")
    ap.add_argument("--n_tag", default="", help="N-terminal tag sequence excluded from PAE metrics")
    ap.add_argument("--c_tag", default="", help="C-terminal tag sequence excluded from PAE metrics")
    ap.add_argument("--ph_csv", default=None, help="Optional ph_scoring.py output CSV to merge")
    ap.add_argument("--crossreact_csv", default=None, help="Optional crossreactivity_filter.py output CSV to merge")
    ap.add_argument("--ortholog_csv", default=None, help="Optional ortholog_cofold.py output CSV to merge")
    ap.add_argument("--plate_size", type=int, default=48, help="Quality-Diversity plate selection size (0 to skip)")
    ap.add_argument("--max_seq_sim", type=float, default=0.70, help="Max 3-mer Jaccard similarity in QD plate")
    ap.add_argument("--update_rankings", action="store_true", help="Also write enriched columns back into rankings.csv")
    args = ap.parse_args(argv)

    res_dir = Path(args.results_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else res_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rankings_csv = res_dir / "rankings.csv"
    if not rankings_csv.is_file():
        print(f"ERROR: {rankings_csv} not found", file=sys.stderr)
        return 1

    designs = load_rankings_dicts(rankings_csv)
    if not designs:
        print("ERROR: rankings.csv contains 0 designs", file=sys.stderr)
        return 1

    # Infer target length for PAE backfill
    target_len: Optional[int] = None
    site_resnums: Optional[List[int]] = None
    site_chain = "A"
    if args.site:
        parsed = parse_site_spec(args.site)
        site_chain = next(iter(parsed.keys()))
        site_resnums = parsed[site_chain]

    target_file = Path(args.target) if args.target else None
    if target_file is None:
        clean_pdbs = sorted(res_dir.glob("*_clean.pdb"))
        if clean_pdbs:
            target_file = clean_pdbs[0]
    if target_file and target_file.is_file():
        cinfo = load_chain_info(target_file)
        if site_chain in cinfo:
            target_len = cinfo[site_chain]["length"]
        elif cinfo:
            target_len = next(iter(cinfo.values()))["length"]

    n_pae = _backfill_pae_metrics(designs, res_dir, target_len, n_tag=len(args.n_tag), c_tag=len(args.c_tag))
    n_plip = _backfill_plip_features(designs, res_dir, site_resnums)

    # Sequence liabilities + pDockQ2 + ipsae_x_dg_dsasa
    for d in designs:
        seq = str(d.get("binder_sequence") or "")
        if seq:
            d.update(scan_sequence_liabilities(seq))
        _pae = d.get("boltz_mean_interface_pae")
        _ipl = d.get("boltz_iplddt")
        if (
            isinstance(_pae, (int, float)) and not math.isnan(_pae)
            and isinstance(_ipl, (int, float)) and not math.isnan(_ipl)
        ):
            d["pDockQ"] = compute_pdockq2(_pae, _ipl)
        ipsae = d.get("boltz_ipsae_min")
        dgd = d.get("rosetta_dg_dsasa")
        if (
            isinstance(ipsae, (int, float)) and not math.isnan(ipsae)
            and isinstance(dgd, (int, float)) and not math.isnan(dgd)
        ):
            d["ipsae_x_dg_dsasa"] = round(ipsae * dgd, 4)

    # Merge optional biological context CSVs
    n_ph = _merge_auxiliary_csv(
        designs,
        Path(args.ph_csv) if args.ph_csv else None,
        {"ph_selectivity_kcal": "ph_selectivity_kcal", "n_switch_his": "n_switch_his"},
    )
    n_cr = _merge_auxiliary_csv(
        designs,
        Path(args.crossreact_csv) if args.crossreact_csv else None,
        {"n_divergent": "crossreact_divergent", "n_divergent_contacted": "crossreact_divergent"},
    )
    n_or = _merge_auxiliary_csv(
        designs,
        Path(args.ortholog_csv) if args.ortholog_csv else None,
        {"retained_frac": "ortholog_retained_frac", "pose_rmsd": "ortholog_pose_rmsd"},
    )

    scorecards = evaluate_campaign(designs, profile=args.profile)

    # Sort by (verdict priority, pareto_front, judgement_score desc)
    verdict_order = {"PASS": 0, "WARN": 1, "INCOMPLETE": 2, "FAIL": 3}
    designs.sort(
        key=lambda d: (
            verdict_order.get(str(d.get("judgement_verdict")), 4),
            d.get("pareto_front") if d.get("pareto_front") is not None else 9999,
            -(d["judgement_score"] if isinstance(d.get("judgement_score"), (int, float)) and not math.isnan(d["judgement_score"]) else -1.0),
        )
    )

    _write_csv(designs, out_dir / "judgement.csv")
    if args.update_rankings:
        _write_csv(designs, out_dir / "rankings.csv")

    def _json_clean(obj: Any) -> Any:
        if isinstance(obj, float):
            return None if (math.isnan(obj) or math.isinf(obj)) else obj
        if isinstance(obj, dict):
            return {k: _json_clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_json_clean(v) for v in obj]
        return obj

    with open(out_dir / "scorecard.json", "w") as fh:
        json.dump(
            _json_clean({
                "profile": args.profile,
                "n_designs": len(designs),
                "summary": {
                    v: sum(1 for d in designs if d.get("judgement_verdict") == v)
                    for v in ("PASS", "WARN", "INCOMPLETE", "FAIL")
                },
                "pae_backfilled": n_pae,
                "plip_parsed": n_plip,
                "merged": {"ph": n_ph, "crossreact": n_cr, "ortholog": n_or},
                "scorecards": scorecards,
            }),
            fh,
            indent=2,
            allow_nan=False,
            default=str,
        )

    plate: List[Dict[str, Any]] = []
    if args.plate_size > 0:
        plate = select_qd_plate(
            designs,
            n_select=args.plate_size,
            max_seq_similarity=args.max_seq_sim,
        )
        if plate:
            _write_csv(plate, out_dir / "plate_selection.csv")

    counts = {v: sum(1 for d in designs if d.get("judgement_verdict") == v) for v in ("PASS", "WARN", "INCOMPLETE", "FAIL")}
    print(f"ProteaFlow Judgement [{args.profile}] — {len(designs)} designs evaluated")
    print(f"  Verdicts: PASS={counts['PASS']}  WARN={counts['WARN']}  INCOMPLETE={counts['INCOMPLETE']}  FAIL={counts['FAIL']}")
    print(f"  Backfilled: PAE(ipSAE/LIS)={n_pae}, PLIP={n_plip}, pH={n_ph}, CrossReact={n_cr}, Ortholog={n_or}")
    print(f"  Outputs: {out_dir / 'judgement.csv'}, {out_dir / 'scorecard.json'}" + (f", {out_dir / 'plate_selection.csv'} ({len(plate)} wells)" if plate else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
