"""Multi-Axis (6-Axis) Binder Judgement Engine, Pareto Sorting & Quality-Diversity Plate Picker.

Solves the core pathologies of single-scalar ranking:
  1. Evaluates 6 quantitative validation axes independently (Confidence, Epitope, Fold,
     Physics, Developability, Biological Context) + 7th Portfolio Diversity axis at plate picking.
  2. Explicit 4-state verdict per axis: PASS / WARN / FAIL / UNMEASURED.
     Never silently passes NaN as PASS, and NEVER renormalizes crashed Rosetta scores upward!
  3. Non-dominated Pareto front ranking (NSGA-II style) across core axes.
  4. Quality-Diversity (MaxMin) plate selector balancing score, sequence diversity, and tool spread.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .liabilities import scan_sequence_liabilities
from .registry import TASK_PROFILES, identify_tool


def _f(val: Any) -> Optional[float]:
    if val is None or val == "" or val == "N/A":
        return None
    try:
        x = float(val)
        return None if math.isnan(x) or math.isinf(x) else x
    except (TypeError, ValueError):
        return None


def _lin_score(val: Optional[float], bad: float, good: float) -> Optional[float]:
    """Map val linearly onto [0, 1] where bad -> 0.0 and good -> 1.0 (handles either direction)."""
    if val is None:
        return None
    if good == bad:
        return 1.0 if val >= good else 0.0
    t = (val - bad) / (good - bad)
    return max(0.0, min(1.0, t))


def _weighted_avg(terms: List[Tuple[Optional[float], float]]) -> Tuple[Optional[float], float]:
    """Compute weighted mean over measured terms and return (score_or_None, coverage_frac)."""
    total_w = sum(w for _, w in terms)
    if total_w <= 0:
        return None, 0.0
    kept_w = 0.0
    acc = 0.0
    for val, w in terms:
        if val is not None:
            acc += val * w
            kept_w += w
    if kept_w <= 0:
        return None, 0.0
    return round(acc / kept_w, 4), round(kept_w / total_w, 3)


def _check_gate(val: Optional[float], op: str, thresh: float) -> str:
    if val is None:
        return "UNMEASURED"
    if op == "ge":
        return "PASS" if val >= thresh else "FAIL"
    if op == "le":
        return "PASS" if val <= thresh else "FAIL"
    return "UNMEASURED"


def _axis_verdict(score: Optional[float], failed_gates: List[str], warn_thresh: float = 0.45, pass_thresh: float = 0.65) -> str:
    if failed_gates:
        return "FAIL"
    if score is None:
        return "UNMEASURED"
    if score >= pass_thresh:
        return "PASS"
    if score >= warn_thresh:
        return "WARN"
    return "FAIL"


def _effective_iptm(d: Dict[str, Any]) -> Optional[float]:
    for key in (
        "boltz_iptm", "_resolved_iptm", "bc2_i_ptm", "bg_design_to_target_iptm",
        "px_iptm", "pc_iptm", "bc_i_ptm",
    ):
        v = _f(d.get(key))
        if v is not None:
            return v
    return None


def _effective_plddt(d: Dict[str, Any]) -> Optional[float]:
    for key in ("boltz_binder_plddt", "esmfold_plddt", "bc2_plddt", "bc_binder_plddt", "px_plddt", "pc_plddt"):
        v = _f(d.get(key))
        if v is not None:
            return v * 100.0 if v <= 1.5 else v
    return None


def _parse_bool(val: Any) -> Optional[bool]:
    """Robustly parse bool, numpy.bool_, or CSV string booleans ('True'/'False'/'1'/'0')."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    # Handle numpy.bool_ without importing numpy
    if type(val).__name__ == "bool_":
        return bool(val)
    if isinstance(val, (int, float)):
        if isinstance(val, float) and math.isnan(val):
            return None
        return bool(val)
    s = str(val).strip().lower()
    if s in ("true", "1", "yes", "pass"):
        return True
    if s in ("false", "0", "no", "fail"):
        return False
    return None


def evaluate_design_axes(
    design: Dict[str, Any],
    profile: str = "minibinder_default",
) -> Dict[str, Any]:
    """Evaluate one design across the 6 per-design axes and return a full scorecard dict."""
    prof = TASK_PROFILES.get(profile, TASK_PROFILES["minibinder_default"])
    gates = prof["gates"]
    axis_weights = prof["axis_weights"]

    # Ensure sequence liability metrics are populated if binder_sequence is present.
    # Overwrite missing/NaN keys (rankings.csv often has pre-existing empty columns).
    seq = design.get("binder_sequence") or ""
    if seq and _f(design.get("liability_score")) is None:
        liab = scan_sequence_liabilities(str(seq))
        for k, v in liab.items():
            if k == "liability_flags":
                if not design.get(k):
                    design[k] = v
            elif k not in design or _f(design.get(k)) is None:
                design[k] = v

    # ── Axis 1: Interface Confidence ─────────────────────────────────────────
    ipsae = _f(design.get("boltz_ipsae_min"))
    lis = _f(design.get("boltz_lis"))
    iptm = _effective_iptm(design)
    pdockq = _f(design.get("pDockQ"))
    iface_pae = _f(design.get("boltz_mean_interface_pae"))
    site_pae = _f(design.get("boltz_site_mean_pae"))

    ax1_score, ax1_cov = _weighted_avg([
        (_lin_score(ipsae, 0.20, 0.75), 0.35),
        (_lin_score(lis, 0.15, 0.65), 0.20),
        (_lin_score(iptm, 0.40, 0.90), 0.20),
        (_lin_score(pdockq, 0.10, 0.65), 0.10),
        (_lin_score(iface_pae, 16.0, 4.0), 0.10),
        (_lin_score(site_pae, 16.0, 4.0), 0.05),
    ])
    ax1_fails: List[str] = []
    for mkey in ("boltz_ipsae_min", "boltz_iptm", "boltz_mean_interface_pae"):
        if mkey in gates:
            op, thr = gates[mkey]
            st = _check_gate(_f(design.get(mkey)), op, thr)
            if st == "FAIL":
                ax1_fails.append(f"{mkey}({design.get(mkey)})")

    # ── Axis 2: Epitope Precision ────────────────────────────────────────────
    sif = _f(design.get("site_interface_fraction"))
    cov = _f(design.get("site_contact_fraction"))
    cdist = _f(design.get("site_centroid_dist_CA"))
    cos_a = _f(design.get("site_cos_angle"))
    geom_status = str(design.get("site_geometry_status") or "")

    ax2_score, ax2_cov = _weighted_avg([
        (_lin_score(sif, 0.10, 0.70), 0.45),
        (_lin_score(cov, 0.10, 0.75), 0.20),
        (_lin_score(cdist, 22.0, 7.0), 0.20),
        (_lin_score(cos_a, -0.10, 0.70), 0.15),
    ])
    ax2_fails: List[str] = []
    if _parse_bool(design.get("site_geometric_pass")) is False:
        ax2_fails.append("off_site")
    if geom_status and geom_status not in ("measured", ""):
        ax2_fails.append(f"geom:{geom_status}")
    for mkey in ("site_interface_fraction", "site_centroid_dist_CA", "site_cos_angle"):
        if mkey in gates:
            op, thr = gates[mkey]
            if _check_gate(_f(design.get(mkey)), op, thr) == "FAIL":
                ax2_fails.append(f"{mkey}({design.get(mkey)})")

    # ── Axis 3: Fold Stability & Pre-Organization ────────────────────────────
    mon_plddt = _f(design.get("esmfold_plddt"))
    if mon_plddt is not None and mon_plddt <= 1.5:
        mon_plddt *= 100.0
    cmp_plddt = _effective_plddt(design)
    rmsd = _f(design.get("refolding_rmsd"))
    rg_ratio = _f(design.get("binder_rg_ratio"))

    ax3_score, ax3_cov = _weighted_avg([
        (_lin_score(mon_plddt, 65.0, 92.0), 0.30),
        (_lin_score(cmp_plddt, 65.0, 92.0), 0.25),
        (_lin_score(rmsd, 4.0, 0.8), 0.30),
        (_lin_score(rg_ratio, 1.50, 1.00), 0.15),
    ])
    ax3_fails: List[str] = []
    for mkey in ("refolding_rmsd", "binder_rg_ratio"):
        if mkey in gates:
            op, thr = gates[mkey]
            if _check_gate(_f(design.get(mkey)), op, thr) == "FAIL":
                ax3_fails.append(f"{mkey}({design.get(mkey)})")

    # ── Axis 4: Interface Physics & Chemistry ────────────────────────────────
    ipsae_dg = _f(design.get("ipsae_x_dg_dsasa"))
    dg = _f(design.get("rosetta_dG"))
    dg_dsasa = _f(design.get("rosetta_dg_dsasa"))
    sc = _f(design.get("rosetta_sc"))
    bunsats = _f(design.get("rosetta_bunsats"))
    hbonds = _f(design.get("rosetta_hbonds"))
    packstat = _f(design.get("rosetta_packstat"))
    plip_hb = _f(design.get("plip_hbonds"))

    ax4_score, ax4_cov = _weighted_avg([
        (_lin_score(ipsae_dg, -0.3, -2.0), 0.25),
        (_lin_score(dg_dsasa, -0.5, -2.5), 0.20),
        (_lin_score(dg, -5.0, -45.0), 0.10),
        (_lin_score(sc, 0.40, 0.70), 0.15),
        (_lin_score(bunsats, 6.0, 0.0), 0.15),
        (_lin_score(hbonds, 0.0, 6.0), 0.05),
        (_lin_score(packstat, 0.45, 0.70), 0.05),
        (_lin_score(plip_hb, 0.0, 5.0), 0.05),
    ])
    ax4_fails: List[str] = []
    for mkey in ("rosetta_bunsats", "rosetta_sc"):
        if mkey in gates:
            op, thr = gates[mkey]
            if _check_gate(_f(design.get(mkey)), op, thr) == "FAIL":
                ax4_fails.append(f"{mkey}({design.get(mkey)})")

    # ── Axis 5: Developability & Sequence Safety ─────────────────────────────
    sap = _f(design.get("rosetta_sap"))
    sol = _f(design.get("netsolp_solubility"))
    ike = _f(design.get("interface_KE_fraction"))
    ske = _f(design.get("surface_KE_fraction"))
    liab_sc = _f(design.get("liability_score"))

    ax5_score, ax5_cov = _weighted_avg([
        (_lin_score(sap, 100.0, 25.0), 0.25),
        (_lin_score(sol, 0.25, 0.80), 0.25),
        (_lin_score(ike, 0.40, 0.08), 0.20),
        (_lin_score(ske, 0.05, 0.30), 0.10),
        (_lin_score(liab_sc, 0.30, 1.00), 0.20),
    ])
    ax5_fails: List[str] = []
    for mkey in ("rosetta_sap", "netsolp_solubility", "interface_KE_fraction", "cys_count", "liability_count"):
        if mkey in gates:
            op, thr = gates[mkey]
            if _check_gate(_f(design.get(mkey)), op, thr) == "FAIL":
                ax5_fails.append(f"{mkey}({design.get(mkey)})")

    # ── Axis 6: Biological Context (pH, Cross-Reactivity, Ortholog) ──────────
    ph_kcal = _f(design.get("ph_selectivity_kcal"))
    n_sw_his = _f(design.get("n_switch_his"))
    cr_div = _f(design.get("crossreact_divergent"))
    if cr_div is None:
        cr_div = _f(design.get("n_divergent_contacted"))
    ortho_ret = _f(design.get("ortholog_retained_frac"))
    ortho_rmsd = _f(design.get("ortholog_pose_rmsd"))

    ax6_score, ax6_cov = _weighted_avg([
        (_lin_score(ph_kcal, 0.0, 1.5), 0.25),
        (_lin_score(n_sw_his, 0.0, 2.0), 0.20),
        (_lin_score(cr_div, 3.0, 0.0), 0.25),
        (_lin_score(ortho_ret, 0.40, 0.95), 0.15),
        (_lin_score(ortho_rmsd, 8.0, 1.5), 0.15),
    ])
    ax6_fails: List[str] = []
    for mkey in ("n_switch_his", "crossreact_divergent"):
        if mkey in gates:
            op, thr = gates[mkey]
            val = cr_div if mkey == "crossreact_divergent" else _f(design.get(mkey))
            if _check_gate(val, op, thr) == "FAIL":
                ax6_fails.append(f"{mkey}({val})")

    axes_out = {
        "interface_confidence": {
            "score": ax1_score, "coverage": ax1_cov,
            "status": _axis_verdict(ax1_score, ax1_fails), "fails": ax1_fails,
        },
        "epitope_precision": {
            "score": ax2_score, "coverage": ax2_cov,
            "status": _axis_verdict(ax2_score, ax2_fails), "fails": ax2_fails,
        },
        "fold_stability": {
            "score": ax3_score, "coverage": ax3_cov,
            "status": _axis_verdict(ax3_score, ax3_fails), "fails": ax3_fails,
        },
        "interface_physics": {
            "score": ax4_score, "coverage": ax4_cov,
            "status": _axis_verdict(ax4_score, ax4_fails), "fails": ax4_fails,
        },
        "developability": {
            "score": ax5_score, "coverage": ax5_cov,
            "status": _axis_verdict(ax5_score, ax5_fails), "fails": ax5_fails,
        },
        "biological_context": {
            "score": ax6_score, "coverage": ax6_cov,
            "status": _axis_verdict(ax6_score, ax6_fails), "fails": ax6_fails,
        },
    }

    # ── Conservative Composite Judgement Score (NO upward crash boost!) ──────
    # Missing weighted axes receive a conservative prior (0.35) instead of
    # renormalizing upward onto remaining axes, preventing unmeasured/crashed
    # designs from jumping ahead of thoroughly validated designs.
    active_axes = [ax_id for ax_id, w in axis_weights.items() if w > 0]
    w_sum = sum(axis_weights[ax_id] for ax_id in active_axes)
    measured_w = 0.0
    score_acc = 0.0
    for ax_id in active_axes:
        w = axis_weights[ax_id]
        s = axes_out[ax_id]["score"]
        if s is not None:
            score_acc += w * s
            measured_w += w
        else:
            score_acc += w * 0.35  # conservative unmeasured prior

    completeness = round(measured_w / w_sum, 3) if w_sum > 0 else 0.0
    j_score: Optional[float] = (
        round(score_acc / w_sum, 4) if (w_sum > 0 and measured_w > 0) else None
    )

    all_fails = [f"{ax}:{r}" for ax in active_axes for r in axes_out[ax]["fails"]]
    n_fail_axes = sum(1 for ax in active_axes if axes_out[ax]["status"] == "FAIL")
    n_warn_axes = sum(1 for ax in active_axes if axes_out[ax]["status"] == "WARN")
    n_unmeas_axes = sum(1 for ax in active_axes if axes_out[ax]["status"] == "UNMEASURED")
    bio_required_unmeas = (
        axis_weights.get("biological_context", 0.0) > 0
        and axes_out["biological_context"]["status"] == "UNMEASURED"
    )

    if all_fails or n_fail_axes > 0:
        verdict = "FAIL"
    elif n_unmeas_axes >= max(2, len(active_axes) // 2) or bio_required_unmeas:
        verdict = "INCOMPLETE"
    elif n_warn_axes > 0:
        verdict = "WARN"
    else:
        verdict = "PASS"

    return {
        "profile": profile,
        "judgement_score": j_score,
        "judgement_verdict": verdict,
        "evidence_completeness": completeness,
        "failed_gates": ";".join(all_fails),
        "axes": axes_out,
    }


# ── NSGA-II Non-Dominated Pareto Front Ranking ───────────────────────────────

def compute_pareto_fronts(
    designs: List[Dict[str, Any]],
    score_keys: Sequence[str] = (
        "axis_interface_confidence",
        "axis_epitope_precision",
        "axis_fold_stability",
        "axis_interface_physics",
        "axis_developability",
    ),
) -> List[int]:
    """Assign Pareto front rank (1 = non-dominated optimal front, 2 = second, ...) in-place."""
    n = len(designs)
    fronts = [0] * n
    vectors: List[Optional[Tuple[float, ...]]] = []
    valid_indices: List[int] = []

    for i, d in enumerate(designs):
        vals = []
        any_valid = False
        for k in score_keys:
            v = _f(d.get(k))
            if v is not None:
                any_valid = True
                vals.append(v)
            else:
                vals.append(-1.0)  # unmeasured never dominates measured
        if any_valid:
            vectors.append(tuple(vals))
            valid_indices.append(i)
        else:
            vectors.append(None)

    remaining = set(valid_indices)
    front_num = 1
    while remaining:
        rem_list = list(remaining)
        current_front = []
        for i in rem_list:
            vi = vectors[i]
            assert vi is not None
            dominated = False
            for j in rem_list:
                if i == j:
                    continue
                vj = vectors[j]
                assert vj is not None
                if all(b >= a for a, b in zip(vi, vj)) and any(b > a for a, b in zip(vi, vj)):
                    dominated = True
                    break
            if not dominated:
                current_front.append(i)
        for i in current_front:
            fronts[i] = front_num
            designs[i]["pareto_front"] = front_num
            remaining.remove(i)
        front_num += 1

    for i in range(n):
        if fronts[i] == 0:
            designs[i]["pareto_front"] = None
    return fronts


def evaluate_campaign(
    designs: List[Dict[str, Any]],
    profile: str = "minibinder_default",
) -> List[Dict[str, Any]]:
    """Run multi-axis judgement + Pareto front assignment across a full campaign in-place."""
    scorecards: List[Dict[str, Any]] = []
    for d in designs:
        sc = evaluate_design_axes(d, profile=profile)
        d["judgement_score"] = sc["judgement_score"]
        d["judgement_verdict"] = sc["judgement_verdict"]
        d["evidence_completeness"] = sc["evidence_completeness"]
        d["failed_gates"] = sc["failed_gates"]
        for ax_id, info in sc["axes"].items():
            d[f"axis_{ax_id}"] = info["score"] if info["score"] is not None else float("nan")
            d[f"status_{ax_id}"] = info["status"]
        scorecards.append({
            "design_id": d.get("design_id", ""),
            "tool": d.get("tool") or identify_tool(str(d.get("design_id", ""))),
            **sc,
        })

    prof = TASK_PROFILES.get(profile, TASK_PROFILES["minibinder_default"])
    active_pareto_keys = [
        f"axis_{ax_id}" for ax_id, w in prof["axis_weights"].items() if w > 0
    ]
    compute_pareto_fronts(designs, score_keys=active_pareto_keys)
    for d, sc in zip(designs, scorecards):
        sc["pareto_front"] = d.get("pareto_front")
    return scorecards


# ── Axis 7: Quality-Diversity (MaxMin) Plate Picker ──────────────────────────

def _kmer_set(seq: str, k: int = 3) -> set:
    s = (seq or "").upper()
    if len(s) < k:
        return {s} if s else set()
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def _seq_similarity(seq_a: str, seq_b: str) -> float:
    """Fast 3-mer Jaccard similarity proxy (exact 1.0 for identical, ~0.8+ for >80% seq identity)."""
    if not seq_a or not seq_b:
        return 0.0
    if seq_a == seq_b:
        return 1.0
    ka = _kmer_set(seq_a)
    kb = _kmer_set(seq_b)
    if not ka or not kb:
        return 0.0
    return len(ka & kb) / len(ka | kb)


def select_qd_plate(
    designs: List[Dict[str, Any]],
    *,
    n_select: int = 48,
    max_seq_similarity: float = 0.70,
    max_per_tool_frac: float = 0.45,
    diversity_weight: float = 0.25,
    require_no_fail: bool = True,
) -> List[Dict[str, Any]]:
    """Greedy Quality-Diversity plate selector for 24/48/96-well experimental ordering.

    Maximizes: (1 - diversity_weight) * quality + diversity_weight * min_distance_to_selected
    subject to:
      - optional PASS/WARN verdict filter (falls back if pool < n_select)
      - sequence similarity cap (prevents filling plate with near-duplicate variants)
      - per-tool quota cap (ensures multi-generator portfolio diversity)
    """
    pool = [d for d in designs if _f(d.get("judgement_score")) is not None]
    if not pool:
        pool = [d for d in designs if _f(d.get("combined_score")) is not None]
    if not pool:
        return []

    if require_no_fail:
        pool = [d for d in pool if d.get("judgement_verdict") != "FAIL"]
        if not pool:
            return []

    def _quality(d: Dict[str, Any]) -> float:
        q = _f(d.get("judgement_score"))
        if q is None:
            q = _f(d.get("combined_score")) or 0.0
        # Slight Pareto Front 1 bonus
        pf = d.get("pareto_front")
        if pf == 1:
            q += 0.04
        elif pf == 2:
            q += 0.02
        return q

    pool = sorted(pool, key=_quality, reverse=True)
    max_per_tool = max(1, int(math.ceil(n_select * max_per_tool_frac)))
    # If only 1 tool exists in the pool, lift tool cap so we can still fill the plate
    tools_present = {d.get("tool") or identify_tool(str(d.get("design_id", ""))) for d in pool}
    if len(tools_present) <= 1:
        max_per_tool = n_select

    selected: List[Dict[str, Any]] = []
    tool_counts: Dict[str, int] = {}
    used_ids: set = set()

    # Pass 1: strict diversity + tool quota
    while len(selected) < n_select:
        best_cand = None
        best_obj = -1e9
        for d in pool:
            did = d.get("design_id", "")
            if did in used_ids:
                continue
            tool = d.get("tool") or identify_tool(str(did))
            if tool_counts.get(tool, 0) >= max_per_tool:
                continue
            seq = str(d.get("binder_sequence") or "")
            if selected and seq:
                max_sim = max(_seq_similarity(seq, str(s.get("binder_sequence") or "")) for s in selected)
                if max_sim > max_seq_similarity:
                    continue
                min_dist = 1.0 - max_sim
            else:
                min_dist = 1.0
            obj = (1.0 - diversity_weight) * _quality(d) + diversity_weight * min_dist
            if obj > best_obj:
                best_obj = obj
                best_cand = d
        if best_cand is None:
            break
        did = best_cand.get("design_id", "")
        tool = best_cand.get("tool") or identify_tool(str(did))
        used_ids.add(did)
        tool_counts[tool] = tool_counts.get(tool, 0) + 1
        rec = dict(best_cand)
        rec["plate_well_rank"] = len(selected) + 1
        selected.append(rec)

    return selected
