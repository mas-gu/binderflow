"""Single source of truth for ProteaFlow tool palettes, metric metadata, 7 validation axes, and task profiles.

Replaces the duplicated constants previously scattered across generate_binders.py,
binder_browser/config.py, web/config.py, web/routes/pages.py, web/routes/api_geometry.py,
web/routes/api_manager.py, results.js, and livererank.js.
"""

from __future__ import annotations

from typing import Any, Dict, List, Set, Tuple

# ── Canonical Tool Palettes & Identification ─────────────────────────────────

ALL_BINDER_TOOLS: List[str] = [
    "rfdiffusion",
    "rfdiffusion3",
    "rfd4p",
    "boltzgen",
    "bindcraft",
    "bindcraft2",
    "pxdesign",
    "proteina",
    "proteina_complexa",
]

ALL_MOLECULE_TOOLS: List[str] = [
    "pocketflow",
    "molcraft",
    "pocketxmol",
]

TOOL_COLORS: Dict[str, str] = {
    "rfdiffusion":       "#E53935",
    "rfdiffusion3":      "#00BCD4",
    "rfd4p":             "#D81B60",
    "boltzgen":          "#43A047",
    "bindcraft":         "#1E88E5",
    "bindcraft2":        "#7CB342",
    "pxdesign":          "#FB8C00",
    "proteina":          "#8E24AA",
    "proteina_complexa": "#00897B",
}

MOLECULE_TOOL_COLORS: Dict[str, str] = {
    "pocketflow": "#E53935",
    "molcraft":   "#7C3AED",
    "pocketxmol": "#0EA5E9",
    "library":    "#FF9800",
}

TOOL_PREFIXES: Dict[str, str] = {
    "rfd4p_": "rfd4p",
    "rfd3_": "rfdiffusion3",
    "rfd_": "rfdiffusion",
    "rfdiffusion3_": "rfdiffusion3",
    "rfdiffusion_": "rfdiffusion",
    "bg_": "boltzgen",
    "boltzgen_": "boltzgen",
    "bc_": "bindcraft",
    "bindcraft_": "bindcraft",
    "bc2_": "bindcraft2",
    "bindcraft2_": "bindcraft2",
    "px_": "pxdesign",
    "pxdesign_": "pxdesign",
    "prot_": "proteina",
    "proteina_": "proteina",
    "pc_": "proteina_complexa",
    "proteina_complexa_": "proteina_complexa",
    "pf_": "pocketflow",
    "pocketflow_": "pocketflow",
    "mc_": "molcraft",
    "molcraft_": "molcraft",
    "pxm_": "pocketxmol",
    "pocketxmol_": "pocketxmol",
    "library_": "library",
}

_FALLBACK_TOOL_NAMES = [
    "rfd4p", "rfdiffusion3", "rfdiffusion", "boltzgen",
    "bindcraft2", "bindcraft", "pxdesign",
    "proteina_complexa", "proteina",
    "pocketflow", "molcraft", "pocketxmol", "library",
]


def identify_tool(design_id: str) -> str:
    """Identify the generator tool from a design_id string (handles multi-dir '__' prefixes)."""
    if not design_id:
        return "unknown"
    s = str(design_id).lower()
    if "__" in s:
        s = s.rsplit("__", 1)[-1]
    for prefix in sorted(TOOL_PREFIXES.keys(), key=len, reverse=True):
        if s.startswith(prefix):
            return TOOL_PREFIXES[prefix]
    for tool_name in _FALLBACK_TOOL_NAMES:
        if tool_name in s:
            return tool_name
    return "unknown"


# ── Unified Metric Registry ──────────────────────────────────────────────────
# Each entry defines:
#   label: human-readable display name
#   axis: one of the 7 judgement axes (or "meta")
#   higher_better: True / False / None (informational)
#   unit: display unit string
#   good / warn / fail: reference thresholds for UI & scorecard guidance
#   description: tooltip text

METRIC_REGISTRY: Dict[str, Dict[str, Any]] = {
    # Axis 1: Interface Confidence & Cross-Model Consensus
    "boltz_ipsae_min": {
        "label": "ipSAE_min", "axis": "interface_confidence", "higher_better": True,
        "unit": "", "good": 0.61, "warn": 0.45, "fail": 0.30,
        "description": "Min directional interface pSAE (Overath et al. 2025; #1 single experimental binding predictor).",
    },
    "boltz_lis": {
        "label": "LIS", "axis": "interface_confidence", "higher_better": True,
        "unit": "", "good": 0.50, "warn": 0.35, "fail": 0.20,
        "description": "Local Interaction Score: mean(1 - PAE/12) for interface pairs with PAE < 12 A.",
    },
    "boltz_actifptm": {
        "label": "actifpTM", "axis": "interface_confidence", "higher_better": True,
        "unit": "", "good": 0.70, "warn": 0.55, "fail": 0.40,
        "description": "Confidence-weighted active interface pTM.",
    },
    "boltz_iptm": {
        "label": "Boltz iPTM", "axis": "interface_confidence", "higher_better": True,
        "unit": "", "good": 0.80, "warn": 0.65, "fail": 0.50,
        "description": "Boltz-2 interface predicted TM-score (binary binding confidence).",
    },
    "pDockQ": {
        "label": "pDockQ2", "axis": "interface_confidence", "higher_better": True,
        "unit": "", "good": 0.50, "warn": 0.23, "fail": 0.15,
        "description": "PAE-based docking quality score (Zhu et al. 2023).",
    },
    "boltz_mean_interface_pae": {
        "label": "Interface PAE", "axis": "interface_confidence", "higher_better": False,
        "unit": "A", "good": 7.0, "warn": 10.0, "fail": 15.0,
        "description": "Mean Boltz-2 predicted aligned error across interface residue pairs.",
    },
    "boltz_site_mean_pae": {
        "label": "Site PAE", "axis": "interface_confidence", "higher_better": False,
        "unit": "A", "good": 6.0, "warn": 10.0, "fail": 15.0,
        "description": "Mean Boltz-2 PAE between target site residues and binder.",
    },

    # Axis 2: Epitope Precision & Functional Mechanism
    "site_interface_fraction": {
        "label": "Site Focus (SIF)", "axis": "epitope_precision", "higher_better": True,
        "unit": "", "good": 0.50, "warn": 0.30, "fail": 0.15,
        "description": "Fraction of binder interface residues contacting the specified target site.",
    },
    "site_contact_fraction": {
        "label": "Site Coverage", "axis": "epitope_precision", "higher_better": True,
        "unit": "", "good": 0.60, "warn": 0.35, "fail": 0.15,
        "description": "Fraction of specified target site residues contacted by the binder.",
    },
    "site_centroid_dist_CA": {
        "label": "Site Centroid Dist", "axis": "epitope_precision", "higher_better": False,
        "unit": "A", "good": 10.0, "warn": 14.0, "fail": 20.0,
        "description": "Distance between binder interface centroid and target site CA centroid.",
    },
    "site_cos_angle": {
        "label": "Approach Cos", "axis": "epitope_precision", "higher_better": True,
        "unit": "", "good": 0.50, "warn": 0.25, "fail": 0.0,
        "description": "Cosine alignment between local target outward normal and binder approach vector.",
    },

    # Axis 3: Monomer Foldability & Pre-Organization
    "esmfold_plddt": {
        "label": "Monomer pLDDT", "axis": "fold_stability", "higher_better": True,
        "unit": "", "good": 85.0, "warn": 78.0, "fail": 70.0,
        "description": "Boltz-2 monomer pLDDT (0-100, terminal tags excluded).",
    },
    "boltz_binder_plddt": {
        "label": "Complex Binder pLDDT", "axis": "fold_stability", "higher_better": True,
        "unit": "", "good": 85.0, "warn": 78.0, "fail": 70.0,
        "description": "Binder chain pLDDT inside predicted complex (0-100, tags excluded).",
    },
    "refolding_rmsd": {
        "label": "Refolding RMSD", "axis": "fold_stability", "higher_better": False,
        "unit": "A", "good": 1.5, "warn": 2.5, "fail": 4.0,
        "description": "Kabsch CA RMSD between unbound monomer and complex-bound binder.",
    },
    "binder_rg_ratio": {
        "label": "Compactness (Rg ratio)", "axis": "fold_stability", "higher_better": False,
        "unit": "", "good": 1.15, "warn": 1.25, "fail": 1.45,
        "description": "Rg / (2.2 * N^0.38); ~1.0 globular, >1.25 extended or lone helix.",
    },

    # Axis 4: Interface Physics & Interaction Chemistry
    "ipsae_x_dg_dsasa": {
        "label": "ipSAE x dG/dSASA", "axis": "interface_physics", "higher_better": False,
        "unit": "", "good": -1.5, "warn": -0.9, "fail": -0.4,
        "description": "Overath et al. (2025) #1 combined predictor: ipSAE_min * (rosetta_dG / rosetta_dSASA * 100).",
    },
    "rosetta_dG": {
        "label": "Rosetta dG", "axis": "interface_physics", "higher_better": False,
        "unit": "REU", "good": -35.0, "warn": -20.0, "fail": -10.0,
        "description": "Rosetta interface binding free energy (more negative = stronger).",
    },
    "rosetta_dg_dsasa": {
        "label": "dG / dSASA", "axis": "interface_physics", "higher_better": False,
        "unit": "REU/100A2", "good": -2.2, "warn": -1.4, "fail": -0.8,
        "description": "Size-normalized binding energy density (eliminates large-interface bias).",
    },
    "rosetta_sc": {
        "label": "Shape Comp (Sc)", "axis": "interface_physics", "higher_better": True,
        "unit": "", "good": 0.62, "warn": 0.52, "fail": 0.42,
        "description": "Rosetta shape complementarity (0-1; relaxed for beta-sheet binders).",
    },
    "rosetta_bunsats": {
        "label": "Buried Unsats", "axis": "interface_physics", "higher_better": False,
        "unit": "", "good": 1.0, "warn": 3.0, "fail": 6.0,
        "description": "Buried unsatisfied polar H-bond donors/acceptors (major experimental killer).",
    },
    "rosetta_hbonds": {
        "label": "Interface H-bonds", "axis": "interface_physics", "higher_better": True,
        "unit": "", "good": 5.0, "warn": 2.0, "fail": 0.0,
        "description": "Rosetta interface hydrogen bond count.",
    },
    "rosetta_dsasa": {
        "label": "Interface dSASA", "axis": "interface_physics", "higher_better": True,
        "unit": "A2", "good": 1400.0, "warn": 900.0, "fail": 500.0,
        "description": "Buried solvent-accessible surface area upon binding.",
    },
    "rosetta_packstat": {
        "label": "PackStat", "axis": "interface_physics", "higher_better": True,
        "unit": "", "good": 0.65, "warn": 0.55, "fail": 0.45,
        "description": "Rosetta interface packing quality.",
    },
    "plip_hbonds": {
        "label": "PLIP H-bonds", "axis": "interface_physics", "higher_better": True,
        "unit": "", "good": 4.0, "warn": 2.0, "fail": 0.0,
        "description": "Non-covalent H-bonds identified by PLIP.",
    },
    "plip_saltbridges": {
        "label": "PLIP Salt Bridges", "axis": "interface_physics", "higher_better": True,
        "unit": "", "good": 1.0, "warn": 0.0, "fail": -1.0,
        "description": "Salt bridges identified by PLIP.",
    },

    # Axis 5: Developability, Expression & Sequence Safety
    "rosetta_sap": {
        "label": "Binder SAP", "axis": "developability", "higher_better": False,
        "unit": "", "good": 40.0, "warn": 65.0, "fail": 95.0,
        "description": "Binder-only Spatial Aggregation Propensity (lower = less aggregation-prone).",
    },
    "netsolp_solubility": {
        "label": "NetSolP Solubility", "axis": "developability", "higher_better": True,
        "unit": "", "good": 0.70, "warn": 0.50, "fail": 0.35,
        "description": "Predicted E. coli solubility (NetSolP Distilled ESM1b).",
    },
    "interface_KE_fraction": {
        "label": "Interface K+E", "axis": "developability", "higher_better": False,
        "unit": "", "good": 0.15, "warn": 0.25, "fail": 0.35,
        "description": "K+E fraction at interface (high values indicate non-specific electrostatics).",
    },
    "surface_KE_fraction": {
        "label": "Surface K+E", "axis": "developability", "higher_better": True,
        "unit": "", "good": 0.25, "warn": 0.12, "fail": 0.05,
        "description": "K+E fraction on non-interface surface (aids expression & solubility).",
    },
    "liability_score": {
        "label": "Seq Cleanliness", "axis": "developability", "higher_better": True,
        "unit": "", "good": 0.85, "warn": 0.65, "fail": 0.40,
        "description": "Composite sequence developability cleanliness (Cys, deamidation, oxidation, N-glycan, poly-runs).",
    },
    "liability_count": {
        "label": "Liability Flags", "axis": "developability", "higher_better": False,
        "unit": "", "good": 0.0, "warn": 2.0, "fail": 5.0,
        "description": "Total detected sequence liability motifs.",
    },
    "cys_count": {
        "label": "Cysteines", "axis": "developability", "higher_better": False,
        "unit": "", "good": 0.0, "warn": 0.0, "fail": 1.0,
        "description": "Cysteine count (unpaired Cys causes E. coli aggregation).",
    },

    # Axis 6: Biological Specificity & Context Selectivity
    "ph_selectivity_kcal": {
        "label": "pH Selectivity", "axis": "biological_context", "higher_better": True,
        "unit": "kcal/mol", "good": 1.0, "warn": 0.3, "fail": 0.0,
        "description": "PROPKA thermodynamic linkage dG(pH_high) - dG(pH_low) (>0 favors acidic binding).",
    },
    "n_switch_his": {
        "label": "Switch His", "axis": "biological_context", "higher_better": True,
        "unit": "", "good": 2.0, "warn": 1.0, "fail": 0.0,
        "description": "Interface histidines within 4.0 A of cross-chain Asp/Glu carboxylates.",
    },
    "crossreact_divergent": {
        "label": "Ortholog Divergent", "axis": "biological_context", "higher_better": False,
        "unit": "", "good": 0.0, "warn": 1.0, "fail": 2.0,
        "description": "Contacted target residues that diverge (BLOSUM62 <= 0) in the ortholog.",
    },
    "ortholog_retained_frac": {
        "label": "Ortholog Retained", "axis": "biological_context", "higher_better": True,
        "unit": "", "good": 0.85, "warn": 0.65, "fail": 0.45,
        "description": "Ortholog Boltz-2 iPTM / human Boltz-2 iPTM ratio.",
    },
    "ortholog_pose_rmsd": {
        "label": "Ortholog Pose RMSD", "axis": "biological_context", "higher_better": False,
        "unit": "A", "good": 2.5, "warn": 4.5, "fail": 8.0,
        "description": "Interface-aligned binder pose RMSD between human and ortholog complexes.",
    },

    # Meta / Composite Outputs
    "judgement_score": {
        "label": "Judgement Score", "axis": "meta", "higher_better": True,
        "unit": "", "good": 0.75, "warn": 0.55, "fail": 0.35,
        "description": "Multi-axis calibrated judgement score (no upward crash renormalization).",
    },
    "combined_score": {
        "label": "Combined Score", "axis": "meta", "higher_better": True,
        "unit": "", "good": 0.80, "warn": 0.65, "fail": 0.50,
        "description": "Legacy 3-term weighted score (pLDDT + iPTM + dG).",
    },
    "pareto_front": {
        "label": "Pareto Front", "axis": "meta", "higher_better": False,
        "unit": "", "good": 1.0, "warn": 2.0, "fail": 4.0,
        "description": "Non-dominated Pareto front rank across core validation axes (1 = Pareto optimal).",
    },
    "evidence_completeness": {
        "label": "Coverage", "axis": "meta", "higher_better": True,
        "unit": "", "good": 0.85, "warn": 0.60, "fail": 0.35,
        "description": "Fraction of core validation axes actually measured (prevents blind pass-through).",
    },
    # Unconstrained orthogonal blind docking panel (kept strictly separate from pocket-conditioned boltz_*)
    "blind_models_on_epitope": {
        "label": "Blind Models On-Epitope", "axis": "meta", "higher_better": True,
        "unit": "", "good": 2.0, "warn": 1.0, "fail": 0.0,
        "description": "Count of unconstrained blind models (AF3/Protenix-2/IntelliFold-2) placing binder <= 2.5 A from pocket pose with ipSAE_min >= 0.25.",
    },
    "af3_free_iptm": {
        "label": "AF3 Blind iPTM", "axis": "meta", "higher_better": True,
        "unit": "", "good": 0.80, "warn": 0.60, "fail": 0.40,
        "description": "Unconstrained AlphaFold 3 (--defaults) blind docking iPTM (never averaged with pocket-Boltz-2).",
    },
    "af3_free_ipsae_min": {
        "label": "AF3 Blind ipSAE", "axis": "meta", "higher_better": True,
        "unit": "", "good": 0.55, "warn": 0.35, "fail": 0.25,
        "description": "Unconstrained AlphaFold 3 (--defaults) blind docking ipSAE_min.",
    },
    "af3_free_pose_rmsd": {
        "label": "AF3 Pose RMSD", "axis": "meta", "higher_better": False,
        "unit": "A", "good": 2.5, "warn": 5.0, "fail": 10.0,
        "description": "Target-anchored binder CA RMSD between unconstrained AF3 and pocket-conditioned Boltz-2 (<= 2.5 A = on-epitope).",
    },
    "px2_free_iptm": {
        "label": "Protenix-2 Blind iPTM", "axis": "meta", "higher_better": True,
        "unit": "", "good": 0.80, "warn": 0.60, "fail": 0.40,
        "description": "Unconstrained Protenix-2 (--defaults --msa-draw=prefix) blind docking iPTM.",
    },
    "px2_free_ipsae_min": {
        "label": "Protenix-2 Blind ipSAE", "axis": "meta", "higher_better": True,
        "unit": "", "good": 0.55, "warn": 0.35, "fail": 0.25,
        "description": "Unconstrained Protenix-2 (--defaults --msa-draw=prefix) blind docking ipSAE_min.",
    },
    "px2_free_pose_rmsd": {
        "label": "Protenix-2 Pose RMSD", "axis": "meta", "higher_better": False,
        "unit": "A", "good": 2.5, "warn": 5.0, "fail": 10.0,
        "description": "Target-anchored binder CA RMSD between unconstrained Protenix-2 and pocket-conditioned Boltz-2 (<= 2.5 A = on-epitope).",
    },
    "if2_free_iptm": {
        "label": "IntelliFold-2 Blind iPTM", "axis": "meta", "higher_better": True,
        "unit": "", "good": 0.80, "warn": 0.60, "fail": 0.40,
        "description": "Unconstrained IntelliFold-2 blind docking iPTM.",
    },
    "if2_free_ipsae_min": {
        "label": "IntelliFold-2 Blind ipSAE", "axis": "meta", "higher_better": True,
        "unit": "", "good": 0.55, "warn": 0.35, "fail": 0.25,
        "description": "Unconstrained IntelliFold-2 blind docking ipSAE_min.",
    },
    "if2_free_pose_rmsd": {
        "label": "IntelliFold-2 Pose RMSD", "axis": "meta", "higher_better": False,
        "unit": "A", "good": 2.5, "warn": 5.0, "fail": 10.0,
        "description": "Target-anchored binder CA RMSD between unconstrained IntelliFold-2 and pocket-conditioned Boltz-2.",
    },
    "boltz2_free_iptm": {
        "label": "Boltz-2 Free iPTM", "axis": "meta", "higher_better": True,
        "unit": "", "good": 0.80, "warn": 0.60, "fail": 0.40,
        "description": "Unconstrained Boltz-2 blind docking iPTM (no pocket constraint).",
    },
    "boltz2_free_ipsae_min": {
        "label": "Boltz-2 Free ipSAE", "axis": "meta", "higher_better": True,
        "unit": "", "good": 0.55, "warn": 0.35, "fail": 0.25,
        "description": "Unconstrained Boltz-2 blind docking ipSAE_min.",
    },
    "boltz2_free_pose_rmsd": {
        "label": "Boltz-2 Free Pose RMSD", "axis": "meta", "higher_better": False,
        "unit": "A", "good": 2.5, "warn": 5.0, "fail": 10.0,
        "description": "Target-anchored binder CA RMSD between unconstrained Boltz-2 and pocket-conditioned Boltz-2.",
    },
}

AXIS_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "id": "interface_confidence",
        "label": "Interface Confidence",
        "short": "Confidence",
        "description": "Structure-predictor confidence at the binding interface (ipSAE_min, LIS, iPTM, pDockQ2, PAE).",
    },
    {
        "id": "epitope_precision",
        "label": "Epitope Precision",
        "short": "Epitope",
        "description": "Spatial alignment with the intended binding site (SIF, coverage, centroid distance, approach normal).",
    },
    {
        "id": "fold_stability",
        "label": "Fold & Pre-Organization",
        "short": "Fold",
        "description": "Monomer foldability, bound-vs-unbound refolding RMSD, and globular compactness (Rg ratio).",
    },
    {
        "id": "interface_physics",
        "label": "Interface Physics",
        "short": "Physics",
        "description": "Energetic density (dG/dSASA, ipSAE*dG/dSASA), shape complementarity, buried unsats, H-bonds & PLIP.",
    },
    {
        "id": "developability",
        "label": "Developability",
        "short": "Develop.",
        "description": "Binder-only SAP aggregation risk, NetSolP solubility, interface vs surface K+E, sequence liabilities.",
    },
    {
        "id": "biological_context",
        "label": "Biological Context",
        "short": "Context",
        "description": "Optional context selectivity: pH switchability, cross-species footprint, ortholog co-fold pose retention.",
    },
]

TASK_PROFILES: Dict[str, Dict[str, Any]] = {
    "minibinder_default": {
        "label": "Standard Minibinder",
        "description": "Balanced multi-axis judgement for globular helical/mixed de novo binders.",
        "axis_weights": {
            "interface_confidence": 0.30,
            "epitope_precision":    0.20,
            "fold_stability":       0.15,
            "interface_physics":    0.20,
            "developability":       0.15,
            "biological_context":   0.00,
        },
        "gates": {
            "boltz_ipsae_min": ("ge", 0.35),
            "site_interface_fraction": ("ge", 0.25),
            "refolding_rmsd": ("le", 3.0),
            "binder_rg_ratio": ("le", 1.35),
            "rosetta_bunsats": ("le", 5.0),
            "rosetta_sc": ("ge", 0.45),
            "interface_KE_fraction": ("le", 0.35),
            "cys_count": ("le", 0.0),
        },
    },
    "beta_sheet_binder": {
        "label": "Beta-Sheet Binder",
        "description": "Relaxes Rosetta Sc gate (beta sheets score lower Sc on predicted structures).",
        "axis_weights": {
            "interface_confidence": 0.32,
            "epitope_precision":    0.22,
            "fold_stability":       0.16,
            "interface_physics":    0.15,
            "developability":       0.15,
            "biological_context":   0.00,
        },
        "gates": {
            "boltz_ipsae_min": ("ge", 0.30),
            "site_interface_fraction": ("ge", 0.25),
            "refolding_rmsd": ("le", 3.0),
            "binder_rg_ratio": ("le", 1.35),
            "rosetta_bunsats": ("le", 5.0),
            "interface_KE_fraction": ("le", 0.35),
            "cys_count": ("le", 0.0),
        },
    },
    "ph_selective": {
        "label": "pH-Selective Binder (Tumor/Endosome)",
        "description": "Activates Biological Context axis for pH 6.5 vs 7.4 switch-competent binders.",
        "axis_weights": {
            "interface_confidence": 0.25,
            "epitope_precision":    0.15,
            "fold_stability":       0.12,
            "interface_physics":    0.15,
            "developability":       0.13,
            "biological_context":   0.20,
        },
        "gates": {
            "boltz_ipsae_min": ("ge", 0.35),
            "site_interface_fraction": ("ge", 0.25),
            "refolding_rmsd": ("le", 3.0),
            "rosetta_bunsats": ("le", 5.0),
            "cys_count": ("le", 0.0),
            "n_switch_his": ("ge", 1.0),
        },
    },
    "cross_reactive": {
        "label": "Human / Ortholog Cross-Reactive",
        "description": "Prioritizes ortholog epitope conservation and paired co-fold pose retention.",
        "axis_weights": {
            "interface_confidence": 0.25,
            "epitope_precision":    0.15,
            "fold_stability":       0.12,
            "interface_physics":    0.15,
            "developability":       0.13,
            "biological_context":   0.20,
        },
        "gates": {
            "boltz_ipsae_min": ("ge", 0.35),
            "site_interface_fraction": ("ge", 0.25),
            "refolding_rmsd": ("le", 3.0),
            "rosetta_bunsats": ("le", 5.0),
            "cys_count": ("le", 0.0),
            "crossreact_divergent": ("le", 0.0),
        },
    },
    "strict_therapeutic": {
        "label": "Strict Developability / Order-Ready",
        "description": "Tight gates across physics, foldability, and sequence liabilities for direct synthesis.",
        "axis_weights": {
            "interface_confidence": 0.25,
            "epitope_precision":    0.20,
            "fold_stability":       0.15,
            "interface_physics":    0.20,
            "developability":       0.20,
            "biological_context":   0.00,
        },
        "gates": {
            "boltz_ipsae_min": ("ge", 0.50),
            "site_interface_fraction": ("ge", 0.40),
            "refolding_rmsd": ("le", 2.2),
            "binder_rg_ratio": ("le", 1.25),
            "rosetta_bunsats": ("le", 2.0),
            "rosetta_sc": ("ge", 0.55),
            "rosetta_sap": ("le", 65.0),
            "netsolp_solubility": ("ge", 0.50),
            "interface_KE_fraction": ("le", 0.25),
            "cys_count": ("le", 0.0),
            "liability_count": ("le", 2.0),
        },
    },
}


# ── Backwards-Compatible Table / Color / Scatter Constants ───────────────────

DEFAULT_COLUMNS: List[str] = [
    "rank", "design_id", "tool", "binder_length",
    "judgement_score", "judgement_verdict", "pareto_front",
    "combined_score", "boltz_ipsae_min", "boltz_iptm", "boltz_lis",
    "boltz_binder_plddt", "esmfold_plddt", "rosetta_dG", "rosetta_dg_dsasa",
    "rosetta_sc", "rosetta_bunsats", "rosetta_sap", "netsolp_solubility",
    "boltz_site_mean_pae", "site_interface_fraction", "site_centroid_dist_CA",
    "refolding_rmsd", "pDockQ", "liability_count", "tier",
    "binder_helix_frac", "binder_sheet_frac", "interface_KE_fraction",
]

SCORE_COLUMNS_HIGHER_BETTER: Set[str] = {
    k for k, v in METRIC_REGISTRY.items() if v.get("higher_better") is True
} | {
    "boltz_ptm", "boltz_complex_plddt", "bc_i_ptm", "bg_design_to_target_iptm",
    "bc2_i_ptm", "bc2_i_pdae", "bc2_hotspot_contact_fraction",
    "px_iptm", "px_plddt", "pc_iptm", "pc_plddt", "pc_sc",
    "binder_helix_frac", "binder_sheet_frac",
}

SCORE_COLUMNS_LOWER_BETTER: Set[str] = {
    k for k, v in METRIC_REGISTRY.items() if v.get("higher_better") is False
} | {
    "site_centroid_dist_heavy",
}

SCATTER_PRESETS: Dict[str, Tuple[str, str]] = {
    # Multi-axis SOTA judgement
    "ipSAE_min vs dG/dSASA (Overath #1)": ("boltz_ipsae_min", "rosetta_dg_dsasa"),
    "ipSAE_min vs LIS": ("boltz_ipsae_min", "boltz_lis"),
    "Judgement Score vs Combined Score": ("judgement_score", "combined_score"),
    "ipSAE_min vs Site Focus (SIF)": ("boltz_ipsae_min", "site_interface_fraction"),
    "ipSAE_min vs Refolding RMSD": ("boltz_ipsae_min", "refolding_rmsd"),
    # Binding quality
    "iPTM vs Rosetta dG": ("boltz_iptm", "rosetta_dG"),
    "iPTM vs Site PAE": ("boltz_iptm", "boltz_site_mean_pae"),
    "iPTM vs Interface PAE": ("boltz_iptm", "boltz_mean_interface_pae"),
    "iPTM vs Binder pLDDT": ("boltz_iptm", "boltz_binder_plddt"),
    # Structure quality
    "Monomer pLDDT vs Combined Score": ("esmfold_plddt", "combined_score"),
    "Combined Score vs Rosetta dG": ("combined_score", "rosetta_dG"),
    "Structure Confidence x Docking (pLDDT vs iPTM)": ("boltz_binder_plddt", "boltz_iptm"),
    # Site specificity
    "iPTM vs SIF": ("boltz_iptm", "site_interface_fraction"),
    "iPTM vs Refolding RMSD": ("boltz_iptm", "refolding_rmsd"),
    "SIF vs Centroid Distance": ("site_interface_fraction", "site_centroid_dist_CA"),
    "SIF vs Cos Angle": ("site_interface_fraction", "site_cos_angle"),
    # Developability & Physics
    "Buried Unsats vs ipSAE_min": ("rosetta_bunsats", "boltz_ipsae_min"),
    "Shape Complementarity vs iPTM": ("rosetta_sc", "boltz_iptm"),
    "Binder SAP vs NetSolP Solubility": ("rosetta_sap", "netsolp_solubility"),
    "Interface KE vs Surface KE": ("interface_KE_fraction", "surface_KE_fraction"),
    "Score vs Length": ("binder_length", "combined_score"),
    "Helix Fraction vs iPTM": ("binder_helix_frac", "boltz_iptm"),
    "AF3 Blind ipSAE vs Protenix-2 Blind ipSAE": ("af3_free_ipsae_min", "px2_free_ipsae_min"),
    "AF3 Pose RMSD vs Pocket Boltz ipSAE": ("af3_free_pose_rmsd", "boltz_ipsae_min"),
}


def export_ui_schema() -> Dict[str, Any]:
    """Return a JSON-serializable schema consumed by /api/schema and the Web UI."""
    return {
        "tool_colors": TOOL_COLORS,
        "molecule_tool_colors": MOLECULE_TOOL_COLORS,
        "binder_tools": ALL_BINDER_TOOLS,
        "molecule_tools": ALL_MOLECULE_TOOLS,
        "default_columns": DEFAULT_COLUMNS,
        "higher_better": sorted(SCORE_COLUMNS_HIGHER_BETTER),
        "lower_better": sorted(SCORE_COLUMNS_LOWER_BETTER),
        "scatter_presets": SCATTER_PRESETS,
        "axes": AXIS_DEFINITIONS,
        "metrics": METRIC_REGISTRY,
        "profiles": TASK_PROFILES,
    }
