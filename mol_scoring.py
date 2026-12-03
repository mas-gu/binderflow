#!/usr/bin/env python3
"""
mol_scoring.py — Molecule validation, scoring, and ranking for SBDD pipeline.

Provides QED, synthetic accessibility, Vina re-docking, Lipinski properties,
diversity calculation, and combined ranking. Used by generate_molecules.py.

Dependencies (boltz env): rdkit, numpy, meeko, vina (optional).
"""

import csv
import logging
import os
import sys
import tempfile
import warnings
from pathlib import Path

_log = logging.getLogger(__name__)

import numpy as np

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, DataStructs
from rdkit.Chem.QED import qed as _rdkit_qed

# Suppress RDKit warnings for invalid molecules
RDLogger.logger().setLevel(RDLogger.ERROR)


# ── SA Score (Ertl & Schuffenhauer, J. Cheminform. 2009) ─────────────────────

_sa_model = None

def _load_sa_model():
    """Load the SA score model (bundled with RDKit contrib)."""
    global _sa_model
    if _sa_model is not None:
        return _sa_model
    try:
        from rdkit.Chem import RDConfig
        import sys
        sa_path = os.path.join(RDConfig.RDContribDir, "SA_Score")
        if sa_path not in sys.path:
            sys.path.insert(0, sa_path)
        import sascorer
        _sa_model = sascorer
        return _sa_model
    except ImportError:
        warnings.warn("SA score module not available — returning default 5.0")
        return None


# ── Core scoring functions ────────────────────────────────────────────────────

def compute_qed(mol):
    """Compute QED (quantitative estimate of drug-likeness), 0–1."""
    if mol is None:
        return float("nan")
    try:
        return _rdkit_qed(mol)
    except Exception:
        return float("nan")


def compute_sa_score(mol):
    """
    Compute synthetic accessibility score, 1 (easy) – 10 (hard).
    Lower is better.
    """
    if mol is None:
        return float("nan")
    sa = _load_sa_model()
    if sa is None:
        return 5.0
    try:
        val = sa.calculateScore(mol)
    except Exception:
        return float("nan")
    # sascorer returns None for a zero-atom molecule rather than raising, so the
    # except above never fired. None then slipped through the `sa == sa` NaN
    # guard downstream (None == None is True) and hit `1.0 - (None - 1.0)`,
    # raising TypeError and destroying the ENTIRE ranking over one bad SDF
    # record. Coerce anything non-numeric to NaN.
    try:
        val = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return val if val == val else float("nan")


def compute_lipinski(mol):
    """
    Compute physicochemical and drug-likeness properties.

    Returns dict with Lipinski props, extended descriptors (formula, heavy atoms,
    rotatable bonds, molar refractivity, Fsp3), and Lipinski/Veber pass/fail.
    """
    if mol is None:
        return {"mw": float("nan"), "logp": float("nan"),
                "hbd": 0, "hba": 0, "tpsa": float("nan"),
                "lipinski_violations": 4,
                "formula": "", "num_heavy_atoms": 0,
                "num_rotatable_bonds": 0, "molar_refractivity": float("nan"),
                "fsp3": float("nan"), "lipinski_pass": False, "veber_pass": False}
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    tpsa = Descriptors.TPSA(mol)

    violations = sum([
        mw > 500,
        logp > 5,
        hbd > 5,
        hba > 10,
    ])

    # Extended descriptors
    formula = rdMolDescriptors.CalcMolFormula(mol)
    num_heavy_atoms = mol.GetNumHeavyAtoms()
    num_rotatable_bonds = rdMolDescriptors.CalcNumRotatableBonds(mol)
    molar_refractivity = Descriptors.MolMR(mol)
    fsp3 = rdMolDescriptors.CalcFractionCSP3(mol)

    # Rule pass/fail
    lipinski_pass = violations == 0
    veber_pass = num_rotatable_bonds <= 10 and tpsa <= 140
    alerts = compute_medchem_alerts(mol)

    return {
        "mw": mw, "logp": logp,
        "hbd": hbd, "hba": hba,
        "tpsa": tpsa,
        "lipinski_violations": violations,
        "formula": formula,
        "num_heavy_atoms": num_heavy_atoms,
        "num_rotatable_bonds": num_rotatable_bonds,
        "molar_refractivity": molar_refractivity,
        "fsp3": fsp3,
        "lipinski_pass": lipinski_pass,
        "veber_pass": veber_pass,
        **alerts,
    }


def compute_vina_score(protein_pdb, sdf_path, center, box_size=25.0,
                       docked_sdf_path=None):
    """
    Re-dock a molecule into the protein pocket using AutoDock Vina.

    Parameters
    ----------
    protein_pdb : str
        Path to protein PDB file.
    sdf_path : str
        Path to ligand SDF file (single molecule).
    center : tuple[float, float, float]
        Pocket center (x, y, z).
    box_size : float
        Docking box side length in Angstroms.

    Returns
    -------
    float
        Best Vina score (kcal/mol), or nan on failure.
    """
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy
        from vina import Vina
    except ImportError:
        warnings.warn("meeko/vina not installed — skipping Vina scoring")
        return float("nan")

    try:
        # Prepare receptor: convert PDB to PDBQT using meeko/openbabel
        receptor_pdbqt = protein_pdb
        if protein_pdb.endswith(".pdb"):
            # Use prepare_receptor from meeko or fall back to simple conversion
            receptor_pdbqt = protein_pdb.replace(".pdb", "_receptor.pdbqt")
            if not os.path.exists(receptor_pdbqt):
                try:
                    import subprocess as _sp
                    # Try obabel (Open Babel) for PDB→PDBQT conversion
                    _sp.run(["obabel", protein_pdb, "-O", receptor_pdbqt,
                             "-xr", "-xc", "-xn"],
                            capture_output=True, timeout=60, check=True)
                except (FileNotFoundError, _sp.CalledProcessError):
                    # Fall back to meeko's PDBQTWriterLegacy for receptor
                    from meeko import PDBQTMolecule, RDKitMolCreate
                    try:
                        pdbqt_mol = PDBQTMolecule.from_file(protein_pdb,
                                                             is_receptor=True)
                        with open(receptor_pdbqt, "w") as f:
                            f.write(pdbqt_mol.write_pdbqt_string())
                    except Exception as e:
                        _log.debug("Meeko PDBQT conversion failed: %s", e)
                        # Last resort: Vina can sometimes read PDB directly
                        receptor_pdbqt = protein_pdb

        v = Vina(sf_name="vina")
        v.set_receptor(str(receptor_pdbqt))
        v.compute_vina_maps(center=list(center),
                            box_size=[box_size, box_size, box_size])

        # Prepare ligand: ensure explicit Hs with 3D coordinates
        mol = Chem.SDMolSupplier(str(sdf_path), removeHs=False)[0]
        if mol is None:
            return float("nan")

        # Always add explicit Hs (meeko requires them)
        mol = Chem.AddHs(mol, addCoords=True)
        # Ensure 3D coordinates exist (generate if missing)
        if mol.GetNumConformers() == 0:
            from rdkit.Chem import AllChem
            AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
            AllChem.MMFFOptimizeMolecule(mol)

        preparator = MoleculePreparation()
        mol_setups = preparator.prepare(mol)

        # Write PDBQT to temp file
        with tempfile.NamedTemporaryFile(suffix=".pdbqt", mode="w",
                                          delete=False) as f:
            pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(
                mol_setups[0])
            f.write(pdbqt_str if is_ok else "")
            pdbqt_path = f.name

        if not is_ok:
            try:
                os.unlink(pdbqt_path)
            except OSError:
                pass
            return float("nan")

        v.set_ligand_from_file(pdbqt_path)
        v.dock(exhaustiveness=8, n_poses=1)
        energies = v.energies()

        # Save docked pose as SDF if requested
        if docked_sdf_path and len(energies) > 0:
            try:
                # Write docked PDBQT, convert back to SDF via obabel
                docked_pdbqt = pdbqt_path.replace(".pdbqt", "_docked.pdbqt")
                v.write_poses(docked_pdbqt, n_poses=1, overwrite=True)
                import subprocess as _sp
                # Convert PDBQT→SDF preserving docked coordinates (no --gen3d!)
                _sp.run(["obabel", docked_pdbqt, "-O", docked_sdf_path],
                        capture_output=True, timeout=30)
                try:
                    os.unlink(docked_pdbqt)
                except OSError:
                    pass
            except Exception:
                pass

        try:
            os.unlink(pdbqt_path)
        except OSError:
            pass

        return float(energies[0][0]) if len(energies) > 0 else float("nan")

    except Exception as e:
        _log.debug("Vina docking failed: %s", e)
        try:
            os.unlink(pdbqt_path)  # type: ignore[possibly-undefined]
        except (OSError, NameError):
            pass
        return float("nan")


def compute_diversity(mols):
    """
    Compute average pairwise Tanimoto distance (1 - similarity) using
    Morgan fingerprints (radius=2, 2048 bits).

    Returns float in [0, 1]. Higher = more diverse.
    """
    valid = [m for m in mols if m is not None]
    if len(valid) < 2:
        return 0.0

    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
           for m in valid]
    n = len(fps)
    total_dist = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            sim = DataStructs.TanimotoSimilarity(fps[i], fps[j])
            total_dist += 1.0 - sim
            count += 1

    return total_dist / count if count > 0 else 0.0


_PAINS_CATALOG = None
_BRENK_CATALOG = None


def compute_medchem_alerts(mol):
    """Run cached RDKit PAINS + Brenk medicinal-chemistry structural alert catalogs."""
    global _PAINS_CATALOG, _BRENK_CATALOG
    if mol is None:
        return {"pains_alert": False, "brenk_alert": False, "medchem_alerts_count": 0}
    try:
        from rdkit.Chem import FilterCatalog
        if _PAINS_CATALOG is None:
            params_pains = FilterCatalog.FilterCatalogParams()
            params_pains.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
            _PAINS_CATALOG = FilterCatalog.FilterCatalog(params_pains)
        if _BRENK_CATALOG is None:
            params_brenk = FilterCatalog.FilterCatalogParams()
            params_brenk.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
            _BRENK_CATALOG = FilterCatalog.FilterCatalog(params_brenk)

        pains_hit = _PAINS_CATALOG.HasMatch(mol)
        brenk_hit = _BRENK_CATALOG.HasMatch(mol)
        return {
            "pains_alert": bool(pains_hit),
            "brenk_alert": bool(brenk_hit),
            "medchem_alerts_count": int(bool(pains_hit)) + int(bool(brenk_hit)),
        }
    except Exception:
        return {"pains_alert": False, "brenk_alert": False, "medchem_alerts_count": 0}


def compute_pocket_fit(mol_sdf_path, pocket_pdb_path, cutoff=4.0):
    """
    Compute fraction of molecule heavy atoms within cutoff of any pocket atom.

    Returns float in [0, 1] — 1.0 means all atoms sit inside the pocket.
    Returns NaN if files can't be read.
    """
    try:
        from rdkit import Chem
        mol = Chem.SDMolSupplier(str(mol_sdf_path), removeHs=True, sanitize=False)[0]
        if mol is not None:
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                pass  # keep unsanitized mol for coordinate extraction
        if mol is None or mol.GetNumConformers() == 0:
            return float("nan")
        mol_pos = mol.GetConformer().GetPositions()

        # Parse pocket PDB CA/heavy atoms
        pocket_pos = []
        with open(pocket_pdb_path) as f:
            for line in f:
                if line.startswith(("ATOM", "HETATM")):
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    pocket_pos.append((x, y, z))
        if not pocket_pos:
            return float("nan")

        pocket_pos = np.array(pocket_pos)
        n_in_pocket = 0
        cutoff_sq = cutoff * cutoff
        for pos in mol_pos:
            dists_sq = np.sum((pocket_pos - pos) ** 2, axis=1)
            if np.min(dists_sq) <= cutoff_sq:
                n_in_pocket += 1

        return n_in_pocket / len(mol_pos) if len(mol_pos) > 0 else 0.0
    except Exception:
        return float("nan")


def rank_molecules(all_mols, weights=(0.40, 0.35, 0.15, 0.10),
                   pocket_pdb=None):
    """
    Rank molecules by combined score.

    4-weight form (default):
        combined_score = w_vina * vina_norm + w_qed * qed
                       + w_sa * sa_norm + w_fit * fit_norm

    5-weight form (enables Boltz-2 affinity term):
        combined_score = w_vina * vina_norm + w_qed * qed
                       + w_sa * sa_norm + w_fit * fit_norm
                       + w_aff * prob_binder

    Where:
        vina_norm    = clip(-vina / 12, 0, 1)          — raw Vina, no size bias
        qed          = drug-likeness (0-1)
        sa_norm      = 1 - (sa_score - 1) / 9          — synthetic accessibility
        fit_norm     = clip((pocket_fit - 0.5) / 0.5, 0, 1)
        prob_binder  = boltz_affinity_prob_binder (0-1); NaN -> 0 contribution

    Hard pre-filters:
        Vina outside [-12, -1] → NaN (artifact)

    Parameters
    ----------
    all_mols : list[dict]
        Each dict must have at least 'qed', 'sa_score'. 'vina_score',
        'pocket_fit', and 'boltz_affinity_prob_binder' are optional.
    weights : tuple of 4 or 5 floats
        (vina, qed, sa, fit) or (vina, qed, sa, fit, affinity).
    pocket_pdb : str or None
        Path to pocket PDB for pocket_fit computation.

    Returns
    -------
    list[dict]
        Input dicts with added 'combined_score', 'ligand_efficiency',
        'pocket_fit', and 'rank' fields, sorted by rank.
    """
    if len(weights) == 4:
        w_vina, w_qed, w_sa, w_fit = weights
        w_aff = 0.0
    elif len(weights) == 5:
        w_vina, w_qed, w_sa, w_fit, w_aff = weights
    else:
        raise ValueError(
            f"rank_molecules weights must have 4 or 5 elements, got {len(weights)}")

    # Normalize weights to sum to 1.0 so combined_score stays bounded in [0, 1]
    _w_raw_sum = w_vina + w_qed + w_sa + w_fit + w_aff
    if _w_raw_sum > 0 and abs(_w_raw_sum - 1.0) > 1e-6:
        w_vina /= _w_raw_sum
        w_qed /= _w_raw_sum
        w_sa /= _w_raw_sum
        w_fit /= _w_raw_sum
        w_aff /= _w_raw_sum

    # Detect whether ANY molecule in the batch has Boltz-2 affinity measured.
    # If top-N were rescored, unscored molecules beyond top-N MUST NOT be renormalized
    # upward (which previously let unscored molecules outrank rescored top-N hits!).
    _batch_has_aff = any(
        isinstance(e.get("boltz_affinity_prob_binder"), (int, float))
        and e["boltz_affinity_prob_binder"] == e["boltz_affinity_prob_binder"]
        for e in all_mols
    )

    def _to_float_or_nan(v):
        if v is None:
            return float("nan")
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")

    for entry in all_mols:
        vina = _to_float_or_nan(entry.get("vina_score", float("nan")))
        qed_val = _to_float_or_nan(entry.get("qed", float("nan")))
        sa = _to_float_or_nan(entry.get("sa_score", float("nan")))
        n_heavy = entry.get("num_heavy_atoms", 0) or 0

        # Vina artifact detection: realistic drug-like range is [-12, -1] kcal/mol
        _missing_terms = []
        if vina != vina:  # NaN
            vina_norm = 0.0
            _missing_terms.append("vina")
        elif vina > -1 or vina < -12:
            vina_norm = 0.0
            vina = float("nan")
            entry["vina_score"] = float("nan")
            _missing_terms.append("vina")
        else:
            vina_norm = max(0.0, min(1.0, -vina / 12.0))

        # Ligand efficiency (informational, never computed from discarded Vina artifacts)
        if vina == vina and vina <= 0 and n_heavy > 0:
            vina_for_le = max(-12.0, vina)
            entry["ligand_efficiency"] = round(-vina_for_le / n_heavy, 3)
        else:
            entry["ligand_efficiency"] = float("nan")

        if sa == sa:
            sa_norm = max(0.0, min(1.0, 1.0 - (sa - 1.0) / 9.0))
        else:
            sa_norm = 0.0
            _missing_terms.append("sa")
        if qed_val != qed_val:
            qed_val = 0.0
            _missing_terms.append("qed")

        # Pocket fit — compute if pocket PDB available and docked SDF exists
        fit = _to_float_or_nan(entry.get("pocket_fit", float("nan")))
        if (fit != fit) and pocket_pdb:
            sdf_path = entry.get("sdf_path", "")
            _tool = str(entry.get("tool", "") or "")
            _pose_in_pocket = (str(sdf_path).endswith("_docked.sdf")
                               or not _tool.startswith("library"))
            if sdf_path and os.path.exists(sdf_path) and _pose_in_pocket:
                fit = compute_pocket_fit(sdf_path, pocket_pdb)
                entry["pocket_fit"] = round(fit, 3) if fit == fit else float("nan")
            else:
                entry["pocket_fit"] = float("nan")

        # Rescale pocket_fit: 0.5-1.0 -> 0-1
        if fit == fit:
            fit_norm = max(0.0, min(1.0, (fit - 0.5) / 0.5))
        else:
            fit_norm = 0.0
            _missing_terms.append("pocket_fit")

        # Boltz-2 affinity probability (0-1)
        prob = _to_float_or_nan(entry.get("boltz_affinity_prob_binder", float("nan")))
        _aff_missing = False
        if prob == prob:
            prob_norm = max(0.0, min(1.0, prob))
        else:
            prob_norm = 0.0
            if w_aff:
                _missing_terms.append("boltz_affinity")
                _aff_missing = True

        _score = (
            w_vina * vina_norm +
            w_qed * qed_val +
            w_sa * sa_norm +
            w_fit * fit_norm +
            w_aff * prob_norm
        )
        # Renormalize missing terms ONLY when that term is missing across the board
        # (e.g., Vina unavailable) — NEVER renormalize missing boltz_affinity upward
        # for unscored tail molecules when top-N were rescored!
        _w_renorm_missing = (
            (w_vina if "vina" in _missing_terms else 0.0)
            + (w_fit if "pocket_fit" in _missing_terms else 0.0)
            + (w_aff if (_aff_missing and not _batch_has_aff) else 0.0)
            + (w_sa if "sa" in _missing_terms else 0.0)
            + (w_qed if "qed" in _missing_terms else 0.0)
        )
        _w_total = w_vina + w_qed + w_sa + w_fit + w_aff
        _w_kept = _w_total - _w_renorm_missing
        if _w_kept <= 0:
            entry["combined_score"] = float("nan")
        else:
            if _w_renorm_missing > 0:
                _score *= _w_total / _w_kept
            entry["combined_score"] = round(_score, 6)
        entry["score_terms_missing"] = ",".join(_missing_terms)

    # A run where a weighted term was never measured for ANY molecule is not a
    # ranking, it is a different ranking wearing the same column names. Say so
    # loudly — on stderr — rather than emitting a complete-looking CSV.
    if all_mols:
        import sys as _sys
        n = len(all_mols)
        for term, w in (("vina", w_vina), ("pocket_fit", w_fit),
                        ("boltz_affinity", w_aff)):
            if not w:
                continue
            n_missing = sum(1 for e in all_mols
                            if term in (e.get("score_terms_missing") or ""))
            if n_missing == n:
                print(f"[WARNING] '{term}' ({w:.0%} of combined_score) could not be "
                      f"measured for ANY of the {n} molecules. Scores were "
                      f"renormalised over the remaining terms — this ranking does "
                      f"NOT reflect {term}. For vina, check that meeko+vina are "
                      f"importable in this env and that unidock exists.",
                      file=_sys.stderr, flush=True)
            elif n_missing:
                print(f"[WARNING] '{term}' missing for {n_missing}/{n} molecules; "
                      f"their scores were renormalised over the remaining terms.",
                      file=_sys.stderr, flush=True)

    # Sort by combined score descending (NaN sinks to bottom)
    all_mols.sort(
        key=lambda x: (
            x.get("combined_score", -1.0)
            if isinstance(x.get("combined_score"), (int, float))
            and x.get("combined_score") == x.get("combined_score")
            else -1.0
        ),
        reverse=True,
    )
    for i, entry in enumerate(all_mols):
        cs = entry.get("combined_score")
        entry["rank"] = (i + 1) if (isinstance(cs, (int, float)) and cs == cs) else None

    return all_mols


def write_mol_status_json(path, args, tool_results, all_mols, ranked, script):
    """Machine-readable outcome for the molecule pipeline.

    generate_molecules.py / rerank_molecules.py always exited 0 and never wrote a
    status file, so a caller had no way to tell a clean run from one where every
    tool failed — the binder scripts have had both since 2026-09-28. Mirrors that
    schema where it makes sense.

    Returns the exit code the caller should use: 0 clean, 3 nothing ranked,
    4 partial (some tool failed but molecules were ranked).
    """
    import json, time
    failed = sorted(t for t, st in (tool_results or {}).items()
                    if not str(st).startswith("OK"))
    missing = {}
    for m in all_mols or []:
        for term in str(m.get("score_terms_missing", "") or "").split(","):
            if term:
                missing[term] = missing.get(term, 0) + 1
    status = {
        "schema": 1,
        "script": script,
        "dry_run": bool(getattr(args, "dry_run", False)),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ok": (not failed) and bool(ranked),
        "target": str(getattr(args, "target", "") or "") or None,
        "site": getattr(args, "site", None),
        "tools_requested": [t.strip() for t in
                            str(getattr(args, "tools", "") or "").split(",") if t.strip()],
        "tools_failed": failed,
        "tool_results": dict(tool_results or {}),
        "molecules_total": len(all_mols or []),
        "molecules_ranked": len(ranked or []),
        "top_score": (ranked[0].get("combined_score") if ranked else None),
        "top_design_id": (ranked[0].get("design_id") if ranked else None),
        # How many molecules were missing each weighted term. A ranking where a
        # term is missing for everything is a different ranking than it looks.
        "score_terms_missing": missing,
    }
    if getattr(args, "dry_run", False):
        return 0
    try:
        p = Path(path)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(status, indent=2, default=str))
        os.replace(tmp, p)
    except Exception as e:
        print(f"[status] could not write {path}: {e}", file=sys.stderr)
    if not ranked:
        return 3
    return 4 if failed else 0


def write_rankings_csv(molecules, out_path):
    """Write ranked molecules to CSV."""
    if not molecules:
        return
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "rank", "design_id", "tool", "smiles", "sdf_path",
        "qed", "sa_score", "vina_score",
        "boltz_affinity_log_ic50", "boltz_affinity_prob_binder",
        "mw", "logp", "hbd", "hba", "tpsa", "lipinski_violations",
        "combined_score",
    ]
    # Add any extra keys
    all_keys = set()
    for m in molecules:
        all_keys.update(m.keys())
    for k in sorted(all_keys - set(fieldnames)):
        fieldnames.append(k)

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for m in molecules:
            writer.writerow(m)
