"""Rankings CSV loader with derived judgement metrics (zero PyQt6 dependency).

Replaces binder_browser/data/loader.py as the canonical loader for the Web UI
and CLI judgement tools.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List

from .pae_metrics import compute_pdockq2
from .registry import identify_tool

NUMERIC_COLUMNS = [
    "rank", "combined_score", "judgement_score", "pareto_front", "evidence_completeness",
    "boltz_ipsae_min", "boltz_ipsae_max", "boltz_ipsae_t2b", "boltz_ipsae_b2t",
    "boltz_lis", "boltz_actifptm", "ipsae_x_dg_dsasa",
    "boltz_iptm", "boltz_ptm", "boltz_complex_plddt", "boltz_binder_plddt",
    "boltz_iplddt", "boltz_site_mean_pae", "boltz_mean_interface_pae",
    "esmfold_plddt", "rosetta_dG", "rosetta_dg_dsasa", "rosetta_sc",
    "rosetta_hbonds", "rosetta_bunsats", "rosetta_dsasa", "rosetta_packstat",
    "rosetta_sap", "netsolp_solubility",
    "binder_helix_frac", "binder_sheet_frac", "binder_loop_frac",
    "binder_rg", "binder_rg_ratio",
    "bg_design_to_target_iptm", "bc_i_ptm", "bc_dg", "bc_binder_plddt",
    "bc2_i_ptm", "bc2_i_pdae", "bc2_i_pae", "bc2_plddt",
    "bc2_interface_buriedarea", "bc2_hotspot_contact_fraction",
    "px_iptm", "px_plddt", "pc_iptm", "pc_plddt", "pc_sc",
    "site_interface_fraction", "site_contact_fraction",
    "site_centroid_dist_CA", "site_centroid_dist_heavy", "site_cos_angle",
    "refolding_rmsd", "interface_KE_fraction", "surface_KE_fraction",
    "cys_count", "liability_count", "liability_score", "gravy", "net_charge_ph74", "estimated_pi",
    "plip_hbonds", "plip_saltbridges", "plip_hydrophobic", "plip_pistack",
    "plip_site_hbonds", "plip_hbond_density",
    "ph_selectivity_kcal", "n_switch_his", "crossreact_divergent",
    "ortholog_retained_frac", "ortholog_pose_rmsd",
    "axis_interface_confidence", "axis_epitope_precision", "axis_fold_stability",
    "axis_interface_physics", "axis_developability", "axis_biological_context",
    # Molecule pipeline descriptors
    "qed", "sa_score", "vina_score", "mw", "logp", "tpsa",
    "num_heavy_atoms", "num_rotatable_bonds", "molar_refractivity", "fsp3",
    "ligand_efficiency", "pocket_fit",
    "boltz_affinity_log_ic50", "boltz_affinity_prob_binder",
]


def load_rankings(csv_path: str | Path):
    """Load rankings.csv into a pandas DataFrame with derived columns (tool, length, pDockQ, tier)."""
    import numpy as np  # type: ignore
    import pandas as pd  # type: ignore

    df = pd.read_csv(csv_path)

    if "design_id" in df.columns:
        if "tool" not in df.columns:
            df["tool"] = df["design_id"].apply(identify_tool)
        else:
            missing = df["tool"].isna() | (df["tool"].astype(str).str.strip() == "")
            if missing.any():
                df.loc[missing, "tool"] = df.loc[missing, "design_id"].apply(identify_tool)

    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    derived: Dict[str, Any] = {}

    if "binder_sequence" in df.columns:
        if "binder_length" in df.columns and df["binder_length"].isna().all():
            df = df.drop(columns=["binder_length"])
        if "binder_length" not in df.columns:
            derived["binder_length"] = df["binder_sequence"].apply(
                lambda x: len(str(x)) if pd.notna(x) and x != "" else np.nan
            )

    if "pDockQ" not in df.columns or df["pDockQ"].isna().all():
        if "boltz_mean_interface_pae" in df.columns and "boltz_iplddt" in df.columns:
            if "pDockQ" in df.columns:
                df = df.drop(columns=["pDockQ"])
            pae = df["boltz_mean_interface_pae"].clip(lower=0.0)
            iplddt = df["boltz_iplddt"].clip(lower=0.0)
            iplddt = iplddt.where(iplddt > 1.5, iplddt * 100.0)
            pae_factor = 1.0 / (1.0 + (pae / 10.0) ** 2)
            x = pae_factor * iplddt
            derived["pDockQ"] = 1.31 / (1.0 + np.exp(-0.075 * (x - 84.733))) + 0.005

    # Compute ipsae_x_dg_dsasa if base columns exist
    if "ipsae_x_dg_dsasa" not in df.columns or df["ipsae_x_dg_dsasa"].isna().all():
        if "boltz_ipsae_min" in df.columns and "rosetta_dg_dsasa" in df.columns:
            if "ipsae_x_dg_dsasa" in df.columns:
                df = df.drop(columns=["ipsae_x_dg_dsasa"])
            derived["ipsae_x_dg_dsasa"] = (df["boltz_ipsae_min"] * df["rosetta_dg_dsasa"]).round(4)

    # Tier classification (top 7.5% = Tier 1, next 17.5% = Tier 2, rest = Tier 3)
    score_col = "judgement_score" if ("judgement_score" in df.columns and df["judgement_score"].notna().any()) else "combined_score"
    if score_col in df.columns:
        valid = df[score_col].dropna()
        if len(valid) > 0:
            if "tier" in df.columns:
                df = df.drop(columns=["tier"])
            t1 = valid.quantile(0.925)
            t2 = valid.quantile(0.75)
            derived["tier"] = df[score_col].apply(
                lambda x: (1 if x >= t1 else (2 if x >= t2 else 3)) if pd.notna(x) else np.nan
            )

    if derived:
        df = pd.concat([df, pd.DataFrame(derived, index=df.index)], axis=1)

    return df


def load_rankings_dicts(csv_path: str | Path) -> List[Dict[str, Any]]:
    """Pure-stdlib rankings.csv loader (works without pandas/numpy, ideal for lightweight CLI)."""
    rows: List[Dict[str, Any]] = []
    num_set = set(NUMERIC_COLUMNS) | {"binder_length"}
    with open(csv_path, "r", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            row: Dict[str, Any] = dict(raw)
            did = row.get("design_id", "")
            if not (row.get("tool") or "").strip() and did:
                row["tool"] = identify_tool(did)
            for k in list(row.keys()):
                if k in num_set:
                    v = row[k]
                    if v in ("", "N/A", "nan", "NaN", "None", None):
                        row[k] = float("nan")
                    else:
                        try:
                            row[k] = float(v)
                        except ValueError:
                            pass
            seq = row.get("binder_sequence") or ""
            if seq and (not row.get("binder_length") or (isinstance(row["binder_length"], float) and math.isnan(row["binder_length"]))):
                row["binder_length"] = len(str(seq))
            if "pDockQ" not in row or (isinstance(row.get("pDockQ"), float) and math.isnan(row["pDockQ"])):
                pae = row.get("boltz_mean_interface_pae")
                ipl = row.get("boltz_iplddt")
                if isinstance(pae, (int, float)) and isinstance(ipl, (int, float)):
                    row["pDockQ"] = compute_pdockq2(pae, ipl)
            rows.append(row)
    return rows
