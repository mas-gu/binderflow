"""Native Apple Silicon Metal backend for ProteaFlow via `colabfold-metal` (`cf-rfd4p`, `cf-af3`, `cf-ef2`).

Enforces all six non-negotiable `colabfold-metal` invariants automatically:
  1. Always pass `--defaults` to `cf-af3` (10 recycles for AF3, 9 for Protenix-2 / OpenDDE).
  2. Always pass `--msa-draw=prefix` on `protenix2` when validating single-sequence de novo binders.
  3. Never use `cf-af3 --batch=<file>` on Metal (deadlocks on comma-joined temp dirs); execute a
     resumable per-design loop instead.
  4. Strictly separate pocket-conditioned Boltz-2 (`boltz_*` local pose metrics) from unconstrained
     blind docking (`af3_free_*`, `px2_free_*`, `if2_free_*`, `boltz2_free_*`). Never average
     constrained and unconstrained scores; require >= 2 unconstrained models on-epitope
     (target-anchored binder CA pose RMSD <= 2.5 A and ipSAE_min >= 0.25) for `blind_converged`.
  5. Enforce minimum `colabfold-metal` commit `>= f44d58d` (`cpp >= 730ffa1` / `e846f87`).
  6. Sanitize target PDB/mmCIF inputs for `cf-rfd4p`: strip waters, ligands, hydrogens, and altlocs;
     clear `SEQRES` (`st.entities.clear()`) so unmodeled expression tags cannot shift `label_seq_id`;
     renumber modeled target residues `1..N` (`label_seq = idx`, `subchain = "A"`); and verify every
     remapped hotspot residue's amino-acid identity before design.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import structure as st
from .judgement import pae_metrics as pm

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore


MIN_COLABFOLD_METAL_COMMIT = "f44d58d"
MIN_COLABFOLD_CPP_COMMIT = "730ffa1"
RECOMMENDED_COLABFOLD_CPP_COMMIT = "e846f87"

# Unconstrained blind model short prefixes -> cf-af3 --model=<name>
BLIND_MODEL_SPECS: Dict[str, Dict[str, str]] = {
    "af3": {"cf_model": "af3", "prefix": "af3_free", "label": "AlphaFold 3 (unconstrained)"},
    "protenix2": {"cf_model": "protenix2", "prefix": "px2_free", "label": "Protenix-2 (unconstrained)"},
    "intellifold2": {"cf_model": "intellifold2", "prefix": "if2_free", "label": "IntelliFold-2 (unconstrained)"},
    "boltz2_free": {"cf_model": "boltz2", "prefix": "boltz2_free", "label": "Boltz-2 (unconstrained)"},
}

BLIND_MODEL_ALIASES: Dict[str, str] = {
    "af3": "af3",
    "alphafold3": "af3",
    "px2": "protenix2",
    "protenix2": "protenix2",
    "protenix": "protenix2",
    "if2": "intellifold2",
    "intellifold2": "intellifold2",
    "boltz2": "boltz2_free",
    "boltz2_free": "boltz2_free",
    "b2_free": "boltz2_free",
}


_SAMPLE_CIF_RE = re.compile(r"_(?:seed\d+_)?sample\d+\.(?:cif|pdb)$", re.IGNORECASE)


def natural_sort_key(path: str | Path) -> List[Any]:
    """Sort `batch00_L60_2.cif` before `batch00_L60_10.cif`."""
    name = Path(path).name
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def is_cf_af3_primary_cif(path: str | Path) -> bool:
    """Return True for `<stem>.cif` and False for per-sample `<stem>_sample<k>.cif` / `<stem>_seed<s>_sample<k>.cif`."""
    return _SAMPLE_CIF_RE.search(Path(path).name) is None


# ── Binary Discovery, Apple GPU Probe & Version Gate (Rule 5) ─────────────────

def find_metal_binary(name: str, configured_path: str = "") -> Optional[Path]:
    """Locate `cf-af3`, `cf-rfd4p`, or `cf-ef2` across env vars, config, PATH, and `~/.local`."""
    env_key = "PROTEAFLOW_" + name.upper().replace("-", "_")
    candidates: List[Path] = []
    for raw in (os.environ.get(env_key, ""), configured_path):
        if raw:
            candidates.append(Path(os.path.expanduser(raw)))

    metal_dir = os.environ.get("PROTEAFLOW_COLABFOLD_METAL_DIR") or os.environ.get("COLABFOLD_METAL_DIR")
    if metal_dir:
        candidates.append(Path(os.path.expanduser(metal_dir)) / name)

    which_hit = shutil.which(name)
    if which_hit:
        candidates.append(Path(which_hit))

    home = Path.home()
    candidates.extend([
        home / ".local" / "bin" / name,
        home / ".local" / "opt" / "colabfold-metal" / name,
    ])

    for cand in candidates:
        try:
            if cand.is_file() and os.access(str(cand), os.X_OK):
                return cand.resolve()
        except OSError:
            continue
    return None


def query_apple_metal_gpu() -> List[Dict[str, Any]]:
    """Detect Apple Silicon Metal GPU and unified memory size on macOS without third-party packages."""
    if sys.platform != "darwin":
        return []
    mem_total_mb = 0
    chip_name = "Apple Silicon Metal GPU"
    try:
        r_mem = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True, text=True, timeout=3, check=False,
        )
        if r_mem.returncode == 0 and r_mem.stdout.strip().isdigit():
            mem_total_mb = int(int(r_mem.stdout.strip()) // (1024 * 1024))
    except Exception:
        pass

    try:
        r_cpu = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, timeout=3, check=False,
        )
        brand = r_cpu.stdout.strip()
        if brand:
            chip_name = f"{brand} (Metal Unified Memory)"
    except Exception:
        pass

    # Approximate active wired+compressor/used memory via vm_stat if available
    mem_used_mb = 0
    try:
        r_vm = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=3, check=False)
        if r_vm.returncode == 0:
            page_size = 16384
            m_ps = re.search(r"page size of (\d+) bytes", r_vm.stdout)
            if m_ps:
                page_size = int(m_ps.group(1))
            pages_active = 0
            for key in ("Pages active", "Pages wired down"):
                m_k = re.search(rf"{key}:\s+(\d+)\.", r_vm.stdout)
                if m_k:
                    pages_active += int(m_k.group(1))
            mem_used_mb = int((pages_active * page_size) // (1024 * 1024))
    except Exception:
        pass

    if mem_total_mb <= 0:
        return []
    return [{
        "index": 0,
        "name": chip_name,
        "memory_total_mb": mem_total_mb,
        "memory_used_mb": min(mem_used_mb, mem_total_mb),
        "backend": "metal",
    }]


def check_colabfold_metal_version(
    binary_or_repo: Optional[Path | str] = None,
    *,
    check_remote: bool = False,
) -> Dict[str, Any]:
    """Verify `colabfold-metal >= f44d58d` and `cpp` submodule commit (Hard Rule 5)."""
    target: Optional[Path] = None
    if binary_or_repo is not None:
        p = Path(os.path.expanduser(str(binary_or_repo))).resolve()
        target = p.parent if p.is_file() else p
    else:
        b = find_metal_binary("cf-af3") or find_metal_binary("cf-rfd4p")
        if b is not None:
            target = b.parent

    info: Dict[str, Any] = {
        "ok": False,
        "repo_dir": str(target) if target else None,
        "head_commit": None,
        "cpp_commit": None,
        "meets_min_commit": False,
        "meets_min_cpp": False,
        "upstream_update_available": None,
        "warnings": [],
        "detail": "",
    }
    if target is None or not target.is_dir():
        info["detail"] = "colabfold-metal installation not found"
        return info

    git_dir = target / ".git"
    if not git_dir.exists():
        # Binary copied outside git tree — functional binary exists, warn that commit cannot be verified
        info["ok"] = True
        info["warnings"].append("colabfold-metal directory has no .git metadata; cannot verify commit >= f44d58d")
        info["detail"] = "binary present (untracked build directory)"
        return info

    try:
        head = subprocess.check_output(
            ["git", "-C", str(target), "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        info["head_commit"] = head

        anc = subprocess.run(
            ["git", "-C", str(target), "merge-base", "--is-ancestor", MIN_COLABFOLD_METAL_COMMIT, "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        info["meets_min_commit"] = (anc.returncode == 0)

        cpp_dir = target / "cpp"
        if (cpp_dir / ".git").exists() or cpp_dir.is_dir():
            cpp_head = subprocess.check_output(
                ["git", "-C", str(cpp_dir), "rev-parse", "--short", "HEAD"],
                text=True, stderr=subprocess.DEVNULL, timeout=5,
            ).strip()
            info["cpp_commit"] = cpp_head
            cpp_anc = subprocess.run(
                ["git", "-C", str(cpp_dir), "merge-base", "--is-ancestor", MIN_COLABFOLD_CPP_COMMIT, "HEAD"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            info["meets_min_cpp"] = (cpp_anc.returncode == 0)
            cpp_rec = subprocess.run(
                ["git", "-C", str(cpp_dir), "merge-base", "--is-ancestor", RECOMMENDED_COLABFOLD_CPP_COMMIT, "HEAD"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if cpp_rec.returncode != 0:
                info["warnings"].append(
                    f"cpp submodule ({cpp_head}) predates recommended {RECOMMENDED_COLABFOLD_CPP_COMMIT}"
                )

        if check_remote:
            ls_rem = subprocess.run(
                ["git", "-C", str(target), "ls-remote", "origin", "HEAD"],
                capture_output=True, text=True, timeout=3, check=False,
            )
            if ls_rem.returncode == 0 and ls_rem.stdout.strip():
                rem_sha = ls_rem.stdout.split()[0][:len(head)]
                full_head = subprocess.check_output(
                    ["git", "-C", str(target), "rev-parse", "HEAD"],
                    text=True, stderr=subprocess.DEVNULL, timeout=5,
                ).strip()
                if not full_head.startswith(rem_sha):
                    info["upstream_update_available"] = rem_sha
                    info["warnings"].append(
                        f"newer upstream colabfold-metal commit ({rem_sha}) available on GitHub (local {head})"
                    )

        if not info["meets_min_commit"]:
            info["ok"] = False
            info["detail"] = (
                f"colabfold-metal HEAD ({head}) is older than required {MIN_COLABFOLD_METAL_COMMIT} "
                f"(update via `git pull && git submodule update --init --recursive && bash build.sh af3 rfd4p`)"
            )
        elif info["cpp_commit"] and not info["meets_min_cpp"]:
            info["ok"] = False
            info["detail"] = (
                f"colabfold-cpp submodule ({info['cpp_commit']}) is older than required {MIN_COLABFOLD_CPP_COMMIT}"
            )
        else:
            info["ok"] = True
            info["detail"] = f"colabfold-metal@{head} (cpp@{info['cpp_commit'] or 'unknown'})"
    except Exception as exc:
        info["ok"] = False
        info["detail"] = f"git version check failed: {exc}"
    return info


def resolve_validation_backend(requested: str = "auto", cf_af3_config: str = "") -> str:
    """Resolve `'auto' | 'cuda' | 'metal'` to `'cuda'` or `'metal'`."""
    req = (requested or "auto").strip().lower()
    if req in ("cuda", "metal"):
        return req
    if sys.platform == "darwin" and find_metal_binary("cf-af3", cf_af3_config) is not None:
        return "metal"
    return "cuda"


# ── Rule 6: Target PDB / mmCIF Sanitizer for `cf-rfd4p` ──────────────────────

@dataclass(frozen=True)
class SanitizedTarget:
    cif_path: Path
    n_residues: int
    sequence: str
    old_to_new: Dict[int, int]
    remapped_hotspots: List[int]
    hotspot_identities: Dict[int, str]


def sanitize_target_for_rfd4p(
    target_path: str | Path,
    chain_id: str,
    site_resnums: Sequence[int],
    out_cif_path: str | Path,
) -> SanitizedTarget:
    """Sanitize target PDB/mmCIF into a clean 1..N single-chain mmCIF for `cf-rfd4p` (Hard Rule 6).

    1. Strips waters, ligands, hydrogens, and alternate conformations.
    2. Clears `SEQRES` (`st.entities.clear()`) so unmodeled His-tags cannot shift `label_seq_id`.
    3. Renumbers modeled residues `1..N` (`label_seq = idx`, `subchain = "A"`, chain `"A"`).
    4. Maps `site_resnums` -> `1..N` and verifies every hotspot residue's 1-letter AA identity
       against the original structure.
    """
    target_path = Path(target_path)
    out_cif_path = Path(out_cif_path)
    out_cif_path.parent.mkdir(parents=True, exist_ok=True)

    # Read ground-truth residue map from ProteaFlow's canonical structure parser first
    orig_atoms = list(st.iter_struct_atoms(target_path, heavy_only=True))
    orig_res_aa: Dict[int, str] = {}
    for ch, rn, rname, *_ in orig_atoms:
        if ch == chain_id and rname in st.AA3_TO_1:
            orig_res_aa.setdefault(rn, st.AA3_TO_1[rname])

    if not orig_res_aa:
        avail = sorted({ch for ch, *_ in orig_atoms})
        raise ValueError(f"Chain '{chain_id}' has no standard protein residues in {target_path} (chains: {avail})")

    old_to_new: Dict[int, int] = {}
    new_to_aa: Dict[int, str] = {}
    seq_chars: List[str] = []

    try:
        import gemmi  # type: ignore

        doc_st = gemmi.read_structure(str(target_path))
        doc_st.remove_alternative_conformations()
        doc_st.remove_hydrogens()
        doc_st.remove_waters()
        # CRITICAL (Rule 6): Clear SEQRES entities so unmodeled expression tags never shift label_seq_id.
        # Non-polymer HETATM ligands/ions are dropped explicitly in the residue loop below without
        # calling setup_entities() (which would otherwise populate entities from SEQRES tags).
        doc_st.entities.clear()

        if len(doc_st) == 0:
            raise ValueError(f"No model found in {target_path}")
        model = doc_st[0]
        while len(doc_st) > 1:
            del doc_st[1]

        src_chain = None
        for ch in model:
            if ch.name == chain_id:
                src_chain = ch
                break
        if src_chain is None:
            raise ValueError(f"Chain '{chain_id}' not found in {target_path}")

        clean_model = gemmi.Model("1")
        clean_chain = gemmi.Chain("A")
        idx = 0
        seen_orig: set[Tuple[int, str]] = set()
        for res in src_chain:
            if res.het_flag == "H" and res.name.strip().upper() != "MSE":
                continue
            rname = res.name.strip().upper()
            if rname not in st.AA3_TO_1:
                continue
            icode = res.seqid.icode.strip() if res.seqid.icode != " " else ""
            if icode:
                continue
            atom_names = {at.name.strip() for at in res}
            if not {"N", "CA", "C", "O"}.issubset(atom_names):
                continue
            orig_num = int(res.seqid.num)
            if (orig_num, icode) in seen_orig:
                continue
            seen_orig.add((orig_num, icode))

            idx += 1
            new_res = res.clone()
            if rname == "MSE":
                new_res.name = "MET"
            elif rname in ("HID", "HIE", "HIP"):
                new_res.name = "HIS"
            elif rname == "CYX":
                new_res.name = "CYS"
            new_res.seqid.num = idx
            new_res.seqid.icode = " "
            new_res.label_seq = idx
            new_res.subchain = "A"
            new_res.het_flag = "A"
            clean_chain.add_residue(new_res)

            aa1 = st.AA3_TO_1[rname]
            old_to_new[orig_num] = idx
            new_to_aa[idx] = aa1
            seq_chars.append(aa1)

        if idx == 0:
            raise ValueError(f"No complete backbone residues found on chain '{chain_id}' in {target_path}")

        clean_model.add_chain(clean_chain)
        doc_st[0] = clean_model

        ent = gemmi.Entity("A")
        ent.entity_type = gemmi.EntityType.Polymer
        ent.polymer_type = gemmi.PolymerType.PeptideL
        ent.subchains = ["A"]
        ent.full_sequence = [res.name for res in doc_st[0]["A"]]
        doc_st.entities.append(ent)
        doc_st.assign_label_seq_id()
        doc_st.make_mmcif_document().write_file(str(out_cif_path))
    except ImportError:
        # Pure-stdlib mmCIF writer fallback (keeps unit tests dependency-free)
        by_res: Dict[int, List[Tuple[str, int, str, str, float, float, float, float]]] = {}
        for rec in orig_atoms:
            ch, rn, rname, *_ = rec
            if ch == chain_id and rname in st.AA3_TO_1:
                by_res.setdefault(rn, []).append(rec)

        cif_lines = [
            "data_sanitized_target",
            "#",
            "loop_",
            "_entity.id",
            "_entity.type",
            "1 polymer",
            "#",
            "loop_",
            "_entity_poly.entity_id",
            "_entity_poly.type",
            "_entity_poly.pdbx_strand_id",
            "1 'polypeptide(L)' A",
            "#",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_entity_id",
            "_atom_site.label_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.occupancy",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.auth_seq_id",
            "_atom_site.auth_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.pdbx_PDB_model_num",
        ]
        atom_serial = 0
        idx = 0
        std_names = {"MSE": "MET", "HID": "HIS", "HIE": "HIS", "HIP": "HIS", "CYX": "CYS"}
        for orig_num in sorted(by_res):
            ratoms = by_res[orig_num]
            anames = {rec[3] for rec in ratoms}
            if not {"N", "CA", "C", "O"}.issubset(anames):
                continue
            idx += 1
            rname_orig = ratoms[0][2]
            rname = std_names.get(rname_orig, rname_orig)
            aa1 = st.AA3_TO_1[rname_orig]
            old_to_new[orig_num] = idx
            new_to_aa[idx] = aa1
            seq_chars.append(aa1)
            for _, _, _, aname, ax_v, ay_v, az_v, bfac in ratoms:
                atom_serial += 1
                elem = aname[0].upper()
                cif_lines.append(
                    f"ATOM {atom_serial} {elem} {aname} . {rname} A 1 {idx} ? "
                    f"{ax_v:.3f} {ay_v:.3f} {az_v:.3f} 1.00 {bfac:.2f} {idx} {rname} A 1"
                )
        cif_lines.append("#\n")
        if idx == 0:
            raise ValueError(f"No complete backbone residues found on chain '{chain_id}' in {target_path}")
        out_cif_path.write_text("\n".join(cif_lines), encoding="utf-8")

    # Verify remapped hotspot residue identities (Rule 6)
    remapped_hotspots: List[int] = []
    hotspot_identities: Dict[int, str] = {}
    for orig_r in site_resnums:
        if orig_r not in old_to_new:
            continue
        new_r = old_to_new[orig_r]
        expected_aa = orig_res_aa.get(orig_r)
        actual_aa = new_to_aa.get(new_r)
        if expected_aa != actual_aa:
            raise ValueError(
                f"Hotspot identity mismatch after PDB->1..N remap at {chain_id}:{orig_r} -> A:{new_r}: "
                f"expected {expected_aa}, got {actual_aa}"
            )
        remapped_hotspots.append(new_r)
        hotspot_identities[new_r] = actual_aa or "?"

    if site_resnums and not remapped_hotspots:
        raise ValueError(
            f"None of the requested site residues {list(site_resnums)} mapped onto modeled backbone "
            f"residues of chain '{chain_id}' in {target_path}"
        )

    return SanitizedTarget(
        cif_path=out_cif_path,
        n_residues=len(seq_chars),
        sequence="".join(seq_chars),
        old_to_new=old_to_new,
        remapped_hotspots=remapped_hotspots,
        hotspot_identities=hotspot_identities,
    )


# ── `cf-rfd4p` All-Atom Binder Design & Collector ────────────────────────────

def build_rfd4p_binder_spec(
    sanitized_cif: str | Path,
    n_target_residues: int,
    binder_length: int,
    hotspots_1based: Sequence[int],
    *,
    nsteps: int = 60,
    recycle_schedule: str = "low",
) -> Dict[str, Any]:
    """Build RFD4-Proteina JSON job specification with Chain A = target and Chain B = binder."""
    conditions: Dict[str, Any] = {
        "C_CRDGRP": {"1": [{"select": "sel('A/*/*/[N,CA,C,O]')"}]},
        "C_SEQ": {"true": [{"select": "sel('A')"}]},
    }
    if hotspots_1based:
        hot_str = ",".join(str(int(r)) for r in hotspots_1based)
        conditions["C_HOT"] = {"true": [{"select": f"sel('A/*/[{hot_str}]/*')"}]}

    return {
        "input": str(Path(sanitized_cif).resolve()),
        "contig": f"A1-{int(n_target_residues)}, /0, b1:{int(binder_length)}-{int(binder_length)}P",
        "nsteps": int(nsteps),
        "recycleSchedule": recycle_schedule,
        "conditions": conditions,
    }


def collect_rfd4p_designs(
    tool_dir: str | Path,
    *,
    target_seq: str = "",
    chain_id: str = "A",
) -> List[Dict[str, Any]]:
    """Collect generated `.cif` / `.pdb` designs from an `rfd4p/` output directory."""
    tool_dir = Path(tool_dir)
    out_subdir = tool_dir / "rfd4p_output"
    search_root = out_subdir if out_subdir.is_dir() else tool_dir
    files = sorted(
        (p for p in search_root.glob("*.cif") if not p.name.startswith("sanitized_target")),
        key=natural_sort_key,
    )
    if not files:
        files = sorted(
            (p for p in search_root.glob("*.pdb") if not p.name.startswith("sanitized_target")),
            key=natural_sort_key,
        )

    designs: List[Dict[str, Any]] = []
    for p in files:
        try:
            cinfo = st.load_chain_info(p)
            if len(cinfo) < 2:
                continue
            _, b_chain, _ = st.pick_binder_and_target_chains(
                cinfo,
                target_sequence=target_seq or None,
                target_chain_hint="A" if "A" in cinfo else chain_id,
            )
            bseq = cinfo.get(b_chain, {}).get("sequence", "")
            if not bseq or len(bseq) < 10:
                continue
            did = f"rfd4p_{len(designs):04d}"
            designs.append({
                "design_id": did,
                "binder_sequence": bseq,
                "backbone_pdb": str(p),
                "binder_pdb": str(p),
            })
        except Exception:
            continue
    return designs


def run_rfd4p_metal(
    target_path: str | Path,
    chain_id: str,
    site_resnums: Sequence[int],
    length_min: int,
    length_max: int,
    n_designs: int,
    out_dir: str | Path,
    *,
    dry_run: bool = False,
    cf_rfd4p_bin: Optional[str | Path] = None,
    nsteps: int = 60,
    recycle_schedule: str = "low",
    seed_base: int = 0,
    log_fn: Optional[Callable[[str], None]] = None,
    skip_file: Optional[str | Path] = None,
) -> List[Dict[str, Any]]:
    """Run `cf-rfd4p` target-conditioned all-atom binder generation on Apple Silicon Metal."""
    _log = log_fn or (lambda msg: print(msg, flush=True))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_subdir = out_dir / "rfd4p_output"
    output_subdir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        mid_len = (int(length_min) + int(length_max)) // 2
        mock_seq = ("AEAAKEAAKE" * ((mid_len // 10) + 1))[:mid_len]
        _log(f"  [DRY-RUN] cf-rfd4p: {n_designs} designs ({length_min}-{length_max} aa) -> {output_subdir}")
        return [
            {
                "design_id": f"rfd4p_{i:04d}",
                "binder_sequence": mock_seq,
                "backbone_pdb": str(output_subdir / f"batch00_{i + 1}.cif"),
                "binder_pdb": str(output_subdir / f"batch00_{i + 1}.cif"),
            }
            for i in range(int(n_designs))
        ]

    bin_path = find_metal_binary("cf-rfd4p", str(cf_rfd4p_bin or ""))
    if bin_path is None:
        raise RuntimeError(
            "cf-rfd4p binary not found. Build colabfold-metal (`bash build.sh rfd4p`) "
            "or set PROTEAFLOW_CF_RFD4P."
        )

    ver = check_colabfold_metal_version(bin_path)
    if not ver["ok"]:
        raise RuntimeError(ver["detail"])

    # Rule 6: Sanitize target PDB/mmCIF and verify remapped hotspot identities
    san_cif = out_dir / "sanitized_target.cif"
    san = sanitize_target_for_rfd4p(target_path, chain_id, site_resnums, san_cif)
    _log(
        f"  RFD4-Proteina (Metal): sanitized target chain {chain_id} -> A1-{san.n_residues} "
        f"({len(san.remapped_hotspots)} verified hotspots: "
        f"{', '.join(f'A{r}({san.hotspot_identities[r]})' for r in san.remapped_hotspots[:8])}"
        f"{'...' if len(san.remapped_hotspots) > 8 else ''})"
    )

    # Spread n_designs across evenly spaced lengths in [length_min, length_max]
    lmin, lmax = int(length_min), int(length_max)
    if lmin == lmax:
        length_buckets = [(lmin, int(n_designs))]
    else:
        n_buckets = min(max(1, int(n_designs) // 4), min(5, lmax - lmin + 1))
        chosen_lens = [
            int(round(lmin + k * (lmax - lmin) / max(1, n_buckets - 1)))
            for k in range(n_buckets)
        ]
        base_cnt = int(n_designs) // n_buckets
        rem = int(n_designs) % n_buckets
        length_buckets = [
            (chosen_lens[k], base_cnt + (1 if k < rem else 0))
            for k in range(n_buckets)
            if base_cnt + (1 if k < rem else 0) > 0
        ]

    done_so_far = 0
    for b_idx, (blen, count) in enumerate(length_buckets):
        if skip_file and Path(skip_file).exists():
            _log("  RFD4-Proteina: skip signal detected — stopping early")
            break

        spec = build_rfd4p_binder_spec(
            san.cif_path,
            san.n_residues,
            blen,
            san.remapped_hotspots,
            nsteps=nsteps,
            recycle_schedule=recycle_schedule,
        )
        spec_path = out_dir / f"rfd4p_job_b{b_idx:02d}_L{blen}.json"
        spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

        out_stem = output_subdir / f"batch{b_idx:02d}_L{blen}.cif"
        expected_files = (
            [out_stem]
            if count == 1
            else [output_subdir / f"batch{b_idx:02d}_L{blen}_{k + 1}.cif" for k in range(count)]
        )
        if all(p.is_file() and p.stat().st_size > 0 for p in expected_files):
            done_so_far += count
            _log(f"  [PROGRESS:rfd4p] {done_so_far}/{n_designs} (cached L={blen})")
            continue

        cmd = [
            str(bin_path),
            f"--job={spec_path}",
            f"--designs={count}",
            f"--seed={int(seed_base) + b_idx * 1000}",
            f"--out={out_stem}",
        ]
        _log(f"  [PROGRESS:rfd4p] {done_so_far}/{n_designs} (generating {count} designs at L={blen}...)")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-600:]
            raise RuntimeError(f"cf-rfd4p failed (rc={proc.returncode}): {tail}")
        done_so_far += count
        _log(f"  [PROGRESS:rfd4p] {done_so_far}/{n_designs}")

    return collect_rfd4p_designs(out_dir, target_seq=san.sequence, chain_id="A")


# ── Rules 1, 2, 3, 4: `cf-af3` Command Builder, JSON Builder & Output Parser ─

def build_cf_af3_cmd(
    cf_af3_bin: str | Path,
    *,
    model: str,
    job_json: str | Path,
    out_cif: str | Path,
    samples: Optional[int] = None,
    binder_single_seq: bool = True,
    extra_flags: Optional[Sequence[str]] = None,
) -> List[str]:
    """Construct a compliant `cf-af3` command enforcing Hard Rules 1, 2, and 3."""
    if extra_flags:
        for fl in extra_flags:
            if fl.startswith("--batch"):
                raise ValueError(
                    "Hard Rule 3 violation: `cf-af3 --batch` deadlocks on Metal. "
                    "Run a resumable per-job loop instead."
                )

    m = model.strip().lower()
    cmd = [
        str(cf_af3_bin),
        f"--model={m}",
        "--defaults",  # Hard Rule 1: NEVER omit --defaults
    ]
    if m == "af3":
        cmd.append("--accept-model-terms=alphafold3")
    if m == "protenix2" and binder_single_seq:
        cmd.append("--msa-draw=prefix")  # Hard Rule 2: preserve row-0 single-seq binder
    if samples is not None:
        cmd.append(f"--samples={int(samples)}")
    cmd.extend([
        f"--job={job_json}",
        f"--out={out_cif}",
    ])
    if extra_flags:
        cmd.extend(extra_flags)
    return cmd


def build_af3_complex_job(
    name: str,
    target_seq: str,
    binder_seq: str,
    *,
    target_a3m: str = "",
    pocket_indices_1based: Optional[Sequence[int]] = None,
    pocket_max_distance: float = 6.0,
    holo_ligands: Optional[Sequence[str]] = None,
    force_ligand_phosphates: bool = False,
    seeds: Sequence[int] = (1,),
) -> Dict[str, Any]:
    """Build an AlphaFold 3 dialect v3 JSON job for `cf-af3`.

    - Target Chain A gets inline `target_a3m` (or single-sequence query header if empty).
    - Designed binder Chain B ALWAYS gets `unpairedMsa: ""` and `pairedMsa: ""` (single-sequence).
    - Pocket constraints are added ONLY when `pocket_indices_1based` is provided (pocket-Boltz-2);
      omit for unconstrained blind docking (Rule 4).
    """
    t_msa = target_a3m if target_a3m else f">A\n{target_seq}\n"
    sequences: List[Dict[str, Any]] = [
        {
            "protein": {
                "id": "A",
                "sequence": target_seq,
                "modifications": [],
                "unpairedMsa": t_msa,
                "pairedMsa": "",
                "templates": [],
            }
        },
        {
            "protein": {
                "id": "B",
                "sequence": binder_seq,
                "modifications": [],
                "unpairedMsa": "",
                "pairedMsa": "",
                "templates": [],
            }
        },
    ]

    first_lig_id: Optional[str] = None
    if holo_ligands:
        for idx, ccd in enumerate(holo_ligands):
            cid = "CDEFGHIJKLM"[idx]
            sequences.append({"ligand": {"id": cid, "ccdCodes": [ccd.strip().upper()]}})
            if first_lig_id is None:
                first_lig_id = cid

    job: Dict[str, Any] = {
        "name": name,
        "modelSeeds": [int(s) for s in seeds],
        "sequences": sequences,
        "dialect": "alphafold3",
        "version": 3,
    }

    if pocket_indices_1based:
        contacts: List[List[Any]] = [["A", int(r)] for r in pocket_indices_1based]
        if force_ligand_phosphates and first_lig_id:
            contacts.append([first_lig_id, 1, "PA"])
            contacts.append([first_lig_id, 1, "PB"])
        job["constraints"] = [
            {
                "pocket": {
                    "binder": "B",
                    "contacts": contacts,
                    "maxDistance": float(pocket_max_distance),
                }
            }
        ]
    return job


def build_af3_monomer_job(name: str, seq: str, *, seed: int = 1) -> Dict[str, Any]:
    """Build single-sequence monomer JSON job (`unpairedMsa: ""`) for Stage 1 refolding filter."""
    return {
        "name": name,
        "modelSeeds": [int(seed)],
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": seq,
                    "modifications": [],
                    "unpairedMsa": "",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
        "dialect": "alphafold3",
        "version": 3,
    }


def _cf_af3_stem_paths(out_cif: Path) -> Tuple[Path, Path]:
    s = str(out_cif)
    stem = s[:-4] if s.endswith((".cif", ".pdb")) else s
    return Path(stem + "_confidences.json"), Path(stem + "_summary_confidences.json")


def ensure_target_a3m_metal(
    cf_af3_bin: Path,
    target_seq: str,
    val_dir: Path,
    *,
    use_msa_server: bool = True,
    log_fn: Optional[Callable[[str], None]] = None,
) -> str:
    """Pre-compute or reuse target Chain A `.a3m` alignment once per campaign."""
    _log = log_fn or (lambda msg: print(msg, flush=True))
    val_dir.mkdir(parents=True, exist_ok=True)
    seq_hash = hashlib.sha256(target_seq.encode("utf-8")).hexdigest()[:12]
    a3m_cache = val_dir / f"target_A_{seq_hash}.a3m"
    if a3m_cache.is_file() and a3m_cache.stat().st_size > 0:
        return a3m_cache.read_text(encoding="utf-8")

    # Reuse any existing target_A_*.a3m if sequence matches first record
    for existing in sorted(val_dir.glob("*.a3m")):
        txt = existing.read_text(encoding="utf-8", errors="replace")
        if target_seq in txt:
            return txt

    if not use_msa_server:
        return f">A\n{target_seq}\n"

    msa_tmp = val_dir / "target_msa_metal"
    msa_tmp.mkdir(parents=True, exist_ok=True)
    out_cif = msa_tmp / "target_only.cif"
    cmd = [
        str(cf_af3_bin),
        "--model=boltz2",
        f"--sequence={target_seq}",
        "--search",
        "--recycles=1",
        "--steps=5",
        "--samples=1",
        f"--out={out_cif}",
    ]
    _log("  Metal MSA: fetching one-time target A3M via ColabFold MMseqs2 server...")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
    a3m_written = msa_tmp / "target_only.a3m"
    if proc.returncode == 0 and a3m_written.is_file() and a3m_written.stat().st_size > 0:
        shutil.copy2(a3m_written, a3m_cache)
        _log(f"  Metal MSA: cached target A3M ({a3m_cache.name})")
        return a3m_cache.read_text(encoding="utf-8")

    _log("  Metal MSA: WARNING — MMseqs2 search unavailable; falling back to single-sequence target")
    return f">A\n{target_seq}\n"


def _residue_plddts_from_structure(struct_path: Path, chain_order: Sequence[str] = ("A", "B")) -> List[float]:
    """Extract per-residue CA (or mean-atom) pLDDT (0..100) from B-factors of a `cf-af3` CIF/PDB."""
    atoms = list(st.iter_struct_atoms(struct_path, heavy_only=True))
    if not atoms:
        return []
    by_chain_res: Dict[str, Dict[int, List[Tuple[str, float]]]] = {}
    for ch, rn, rname, aname, _, _, _, bfac in atoms:
        if rname in st.AA3_TO_1:
            by_chain_res.setdefault(ch, {}).setdefault(rn, []).append((aname, bfac))

    out: List[float] = []
    seen_chains = list(dict.fromkeys(list(chain_order) + sorted(by_chain_res.keys())))
    for cid in seen_chains:
        rmap = by_chain_res.get(cid)
        if not rmap:
            continue
        for rn in sorted(rmap):
            ratoms = [(an, bf) for an, bf in rmap[rn] if not math.isnan(bf)]
            if not ratoms:
                continue
            ca = [bf for an, bf in ratoms if an == "CA"]
            val = ca[0] if ca else (sum(bf for _, bf in ratoms) / len(ratoms))
            out.append(val * 100.0 if val <= 1.5 else val)
    return out


def _interface_plddt_from_structure(struct_path: Path, chain_a: str = "A", chain_b: str = "B") -> float:
    """Compute mean pLDDT (0..100) over interface residues contacting across `chain_a` and `chain_b`."""
    atoms = list(st.iter_struct_atoms(struct_path, heavy_only=True))
    if not atoms:
        return float("nan")
    coords_a: Dict[int, List[Tuple[float, float, float]]] = {}
    coords_b: Dict[int, List[Tuple[float, float, float]]] = {}
    bfac_a: Dict[int, List[float]] = {}
    bfac_b: Dict[int, List[float]] = {}
    for ch, rn, _, _, x, y, z, bfac in atoms:
        if ch == chain_a:
            coords_a.setdefault(rn, []).append((x, y, z))
            if not math.isnan(bfac):
                bfac_a.setdefault(rn, []).append(bfac)
        elif ch == chain_b:
            coords_b.setdefault(rn, []).append((x, y, z))
            if not math.isnan(bfac):
                bfac_b.setdefault(rn, []).append(bfac)
    hit_a, hit_b = st.compute_interface_contacts(coords_a, coords_b, cutoff=8.0)
    vals: List[float] = []
    for rn in hit_a:
        bs = bfac_a.get(rn, [])
        if bs:
            vals.append(sum(bs) / len(bs))
    for rn in hit_b:
        bs = bfac_b.get(rn, [])
        if bs:
            vals.append(sum(bs) / len(bs))
    if not vals:
        return float("nan")
    mean_v = sum(vals) / len(vals)
    return mean_v * 100.0 if mean_v <= 1.5 else mean_v


def parse_cf_af3_complex_metrics(
    out_cif: str | Path,
    *,
    target_len: int,
    binder_core_len: int,
    n_tag_len: int = 0,
    c_tag_len: int = 0,
    site_row_indices_0based: Optional[Sequence[int]] = None,
    has_holo_ligands: bool = False,
) -> Dict[str, float]:
    """Parse `<out>.cif`, `<stem>_confidences.json`, and `<stem>_summary_confidences.json` into ProteaFlow metrics."""
    out_cif = Path(out_cif)
    conf_path, sum_path = _cf_af3_stem_paths(out_cif)

    nan_out: Dict[str, float] = {
        "iptm": float("nan"),
        "ptm": float("nan"),
        "confidence": float("nan"),
        "protein_iptm": float("nan"),
        "complex_plddt": float("nan"),
        "iplddt": float("nan"),
        "binder_plddt": float("nan"),
        "min_interface_pae": float("nan"),
        "mean_interface_pae": float("nan"),
        "site_min_pae": float("nan"),
        "site_mean_pae": float("nan"),
        "ipsae_min": float("nan"),
        "ipsae_max": float("nan"),
        "ipsae_t2b": float("nan"),
        "ipsae_b2t": float("nan"),
        "lis": float("nan"),
        "actifptm": float("nan"),
        "pDockQ": float("nan"),
    }
    if not out_cif.is_file() or not sum_path.is_file() or not conf_path.is_file():
        return nan_out

    sdata = json.loads(sum_path.read_text(encoding="utf-8"))
    cdata = json.loads(conf_path.read_text(encoding="utf-8"))

    def _f(val: Any) -> float:
        return float("nan") if val is None else float(val)

    iptm = _f(sdata.get("iptm"))
    ptm = _f(sdata.get("ptm"))
    ranking = _f(sdata.get("ranking_score"))
    complex_plddt = _f(sdata.get("mean_plddt"))
    if not math.isnan(complex_plddt) and complex_plddt <= 1.5:
        complex_plddt *= 100.0

    # Extract protein-protein A<->B pair ipTM (critical when holo ligands are present)
    protein_iptm = iptm
    chain_ids = sdata.get("chain_ids") or []
    pair_iptm = sdata.get("chain_pair_iptm") or []
    if "A" in chain_ids and "B" in chain_ids:
        ia, ib = chain_ids.index("A"), chain_ids.index("B")
        if ia < len(pair_iptm) and ib < len(pair_iptm[ia]) and pair_iptm[ia][ib] is not None:
            protein_iptm = float(pair_iptm[ia][ib])
            if has_holo_ligands:
                iptm = protein_iptm

    res_plddts = _residue_plddts_from_structure(out_cif, ("A", "B"))
    binder_total_len = int(n_tag_len) + int(binder_core_len) + int(c_tag_len)
    b_start = int(target_len) + int(n_tag_len)
    b_end = b_start + int(binder_core_len) if binder_core_len > 0 else int(target_len) + binder_total_len

    binder_plddt = float("nan")
    if len(res_plddts) >= b_end and b_end > b_start:
        seg = res_plddts[b_start:b_end]
        binder_plddt = sum(seg) / len(seg)
    elif "B" in chain_ids and isinstance(sdata.get("chain_plddt"), list):
        ib = chain_ids.index("B")
        if ib < len(sdata["chain_plddt"]) and sdata["chain_plddt"][ib] is not None:
            binder_plddt = float(sdata["chain_plddt"][ib])

    iplddt = _interface_plddt_from_structure(out_cif, "A", "B")
    if math.isnan(iplddt) and not math.isnan(binder_plddt) and not math.isnan(complex_plddt):
        iplddt = 0.5 * (binder_plddt + complex_plddt)

    pae_mat = cdata.get("pae") or []
    tok_chains = cdata.get("token_chain_ids") or []
    min_if_pae = float("nan")
    mean_if_pae = float("nan")
    site_min_pae = float("nan")
    site_mean_pae = float("nan")
    pae_sota: Dict[str, float] = {}

    # Prefer exact token_chain_ids offsets when present so multi-token modified residues never shift B
    a_tok_len = int(target_len)
    b_tok_start = int(target_len)
    b_tok_total = binder_total_len
    if tok_chains and "A" in tok_chains and "B" in tok_chains:
        a_indices = [i for i, c in enumerate(tok_chains) if c == "A"]
        b_indices = [i for i, c in enumerate(tok_chains) if c == "B"]
        if a_indices and b_indices and a_indices[0] == 0 and b_indices[0] == len(a_indices):
            a_tok_len = len(a_indices)
            b_tok_start = b_indices[0]
            b_tok_total = len(b_indices)

    b_core_start = b_tok_start + int(n_tag_len)
    b_core_end = (
        b_core_start + int(binder_core_len)
        if (binder_core_len > 0 and b_core_start + int(binder_core_len) <= b_tok_start + b_tok_total)
        else b_tok_start + b_tok_total
    )

    if len(pae_mat) >= b_core_end and b_core_end > b_core_start:
        if_vals: List[float] = []
        for r in range(a_tok_len):
            row = pae_mat[r]
            if len(row) >= b_core_end:
                if_vals.extend(float(x) for x in row[b_core_start:b_core_end])
        if if_vals:
            min_if_pae = min(if_vals)
            mean_if_pae = sum(if_vals) / len(if_vals)

        if site_row_indices_0based:
            s_vals: List[float] = []
            for r in site_row_indices_0based:
                if 0 <= r < a_tok_len and len(pae_mat[r]) >= b_core_end:
                    s_vals.extend(float(x) for x in pae_mat[r][b_core_start:b_core_end])
            if s_vals:
                site_min_pae = min(s_vals)
                site_mean_pae = sum(s_vals) / len(s_vals)

        # Slice protein A+B submatrix so holo ligand tokens do not shift token indices
        ab_total = a_tok_len + b_tok_total
        if len(pae_mat) >= ab_total:
            pae_ab = [row[:ab_total] for row in pae_mat[:ab_total]]
            plddt_ab = res_plddts[:ab_total] if len(res_plddts) >= ab_total else None
            pae_sota = pm.compute_all_pae_metrics(
                pae_ab,
                plddt_ab,
                a_tok_len,
                b_tok_total,
                mean_interface_pae=mean_if_pae,
                interface_plddt=iplddt,
                n_tag=int(n_tag_len),
                c_tag=int(c_tag_len),
            )

    return {
        "iptm": iptm,
        "ptm": ptm,
        "confidence": ranking,
        "protein_iptm": protein_iptm,
        "complex_plddt": complex_plddt,
        "iplddt": iplddt,
        "binder_plddt": binder_plddt,
        "min_interface_pae": min_if_pae,
        "mean_interface_pae": mean_if_pae,
        "site_min_pae": site_min_pae,
        "site_mean_pae": site_mean_pae,
        "ipsae_min": pae_sota.get("boltz_ipsae_min", float("nan")),
        "ipsae_max": pae_sota.get("boltz_ipsae_max", float("nan")),
        "ipsae_t2b": pae_sota.get("boltz_ipsae_t2b", float("nan")),
        "ipsae_b2t": pae_sota.get("boltz_ipsae_b2t", float("nan")),
        "lis": pae_sota.get("boltz_lis", float("nan")),
        "actifptm": pae_sota.get("boltz_actifptm", float("nan")),
        "pDockQ": pae_sota.get("pDockQ", float("nan")),
    }


# ── Stage 1 & Stage 2 Metal Validators (100% Schema Parity with CUDA Boltz-2) ─

def validate_monomer_metal(
    designs: List[Dict[str, Any]],
    val_dir: str | Path,
    *,
    plddt_threshold: float = 70.0,
    dry_run: bool = False,
    n_tag: str = "",
    c_tag: str = "",
    cf_af3_bin: Optional[str | Path] = None,
    cf_ef2_bin: Optional[str | Path] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> List[Dict[str, Any]]:
    """Stage 1 monomer refolding pre-filter on Apple Silicon Metal (`cf-ef2` or `cf-af3 --model=boltz2 --defaults`)."""
    _log = log_fn or (lambda msg: print(msg, flush=True))
    mono_dir = Path(val_dir) / "metal_monomer"
    mono_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        for d in designs:
            d["esmfold_plddt"] = 80.0
        return list(designs)

    ef2 = find_metal_binary("cf-ef2", str(cf_ef2_bin or ""))
    af3 = find_metal_binary("cf-af3", str(cf_af3_bin or ""))
    if ef2 is None and af3 is None:
        raise RuntimeError("Neither cf-ef2 nor cf-af3 found for Metal monomer validation.")

    use_ef2 = ef2 is not None
    engine_label = f"cf-ef2 ({ef2.name})" if use_ef2 else "cf-af3 --model=boltz2 --defaults"
    _log(f"Metal monomer validation ({engine_label}): {len(designs)} designs, threshold={plddt_threshold}")

    passing: List[Dict[str, Any]] = []
    n_tag_len = len(n_tag)
    c_tag_len = len(c_tag)

    for idx, d in enumerate(designs):
        did = d["design_id"]
        core_seq = d.get("binder_sequence", "")
        full_seq = f"{n_tag}{core_seq}{c_tag}" if (n_tag or c_tag) else core_seq
        seq_key = hashlib.sha256(full_seq.encode("utf-8")).hexdigest()[:12]

        out_cif = mono_dir / f"{did}_{seq_key}.cif"
        if not out_cif.is_file():
            if use_ef2 and ef2 is not None:
                cmd = [str(ef2), f"--sequence={full_seq}", f"--out={out_cif}"]
            else:
                assert af3 is not None
                job_path = mono_dir / f"{did}_{seq_key}.json"
                job_path.write_text(json.dumps(build_af3_monomer_job(did, full_seq)), encoding="utf-8")
                cmd = build_cf_af3_cmd(
                    af3, model="boltz2", job_json=job_path, out_cif=out_cif, samples=1
                )
            _log(f"  [PROGRESS:esmfold] {idx}/{len(designs)} ({did})")
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not out_cif.is_file():
                d["esmfold_plddt"] = float("nan")
                _log(f"  {did}: Metal monomer fold failed (rc={proc.returncode})")
                continue

        res_plddts = _residue_plddts_from_structure(out_cif, ("A",))
        end_idx = len(res_plddts) - c_tag_len if c_tag_len > 0 else len(res_plddts)
        core_vals = res_plddts[n_tag_len:end_idx] if end_idx > n_tag_len else res_plddts
        if not core_vals:
            d["esmfold_plddt"] = float("nan")
            continue

        mean_plddt = round(sum(core_vals) / len(core_vals), 2)
        d["esmfold_plddt"] = mean_plddt
        d["esmfold_pdb"] = str(out_cif)
        if mean_plddt >= plddt_threshold:
            passing.append(d)

    _log(f"  [PROGRESS:esmfold] {len(designs)}/{len(designs)} ({len(passing)}/{len(designs)} passed)")
    return passing


def validate_boltz_metal(
    designs: List[Dict[str, Any]],
    target_chain_seq: str,
    val_dir: str | Path,
    *,
    dry_run: bool = False,
    site_resnums: Optional[Sequence[int]] = None,
    target_residues: Optional[Sequence[int]] = None,
    n_tag: str = "",
    c_tag: str = "",
    site_max_distance: float = 6.0,
    force_site: bool = False,
    holo_ligands: Optional[Sequence[str]] = None,
    samples: int = 1,
    use_msa_server: bool = True,
    cf_af3_bin: Optional[str | Path] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> List[Dict[str, Any]]:
    """Stage 2 pocket-conditioned Boltz-2 complex scoring on Apple Silicon Metal (`cf-af3 --model=boltz2 --defaults`).

    Strictly follows Hard Rules 1, 3, and 4:
      - Always passes `--defaults`.
      - Never uses `--batch`; executes a resumable fingerprinted per-design loop.
      - Applies explicit `"pocket"` constraints (matching ProteaFlow's CUDA `validate_boltz`).
    """
    _log = log_fn or (lambda msg: print(msg, flush=True))
    bdir = Path(val_dir) / "metal_boltz"
    bdir.mkdir(parents=True, exist_ok=True)

    site_indices_1based: Optional[List[int]] = None
    if site_resnums and target_residues:
        rmap = {int(r): i + 1 for i, r in enumerate(target_residues)}
        site_indices_1based = [rmap[int(r)] for r in site_resnums if int(r) in rmap]
    elif site_resnums:
        site_indices_1based = [int(r) for r in site_resnums]

    site_rows_0based = [idx - 1 for idx in site_indices_1based] if site_indices_1based else None
    to_validate = [
        d for d in designs
        if not (isinstance(d.get("esmfold_plddt"), float) and math.isnan(d["esmfold_plddt"]))
    ]
    tlen = len(target_chain_seq)

    nan_keys = (
        "boltz_iptm", "boltz_ptm", "boltz_confidence", "boltz_protein_iptm",
        "boltz_complex_plddt", "boltz_iplddt", "boltz_binder_plddt",
        "boltz_complex_pde", "boltz_complex_ipde",
        "boltz_min_interface_pae", "boltz_mean_interface_pae",
        "boltz_site_min_pae", "boltz_site_mean_pae",
        "boltz_min_interface_pde", "boltz_mean_interface_pde",
        "boltz_ipsae_min", "boltz_ipsae_max", "boltz_ipsae_t2b", "boltz_ipsae_b2t",
        "boltz_lis", "boltz_actifptm",
    )
    validated_ids = {d["design_id"] for d in to_validate}

    if dry_run:
        for d in to_validate:
            d["boltz_iptm"] = 0.60
            d["boltz_ptm"] = 0.70
            d["boltz_confidence"] = 0.65
            d["boltz_protein_iptm"] = 0.62
            d["boltz_complex_plddt"] = 75.0
            d["boltz_iplddt"] = 72.0
            d["boltz_binder_plddt"] = 80.0
            d["boltz_complex_pde"] = float("nan")
            d["boltz_complex_ipde"] = float("nan")
            d["boltz_min_interface_pae"] = 5.0
            d["boltz_mean_interface_pae"] = 8.0
            d["boltz_site_min_pae"] = 4.0
            d["boltz_site_mean_pae"] = 6.0
            d["boltz_min_interface_pde"] = float("nan")
            d["boltz_mean_interface_pde"] = float("nan")
            d["boltz_ipsae_min"] = 0.55
            d["boltz_ipsae_max"] = 0.60
            d["boltz_ipsae_t2b"] = 0.55
            d["boltz_ipsae_b2t"] = 0.60
            d["boltz_lis"] = 0.45
            d["boltz_actifptm"] = 0.65
            d["pDockQ"] = 0.48
        for d in designs:
            if d["design_id"] not in validated_ids:
                for k in nan_keys:
                    d[k] = float("nan")
        return designs

    af3 = find_metal_binary("cf-af3", str(cf_af3_bin or ""))
    if af3 is None:
        raise RuntimeError("cf-af3 binary not found. Build colabfold-metal (`bash build.sh af3`) or set PROTEAFLOW_CF_AF3.")

    ver = check_colabfold_metal_version(af3)
    if not ver["ok"]:
        raise RuntimeError(ver["detail"])

    target_a3m = ""
    if to_validate:
        target_a3m = ensure_target_a3m_metal(
            af3, target_chain_seq, Path(val_dir), use_msa_server=use_msa_server, log_fn=_log
        )

    _log(
        f"Metal Boltz-2 pocket-conditioned validation: {len(to_validate)} designs "
        f"(samples={samples}, pocket_residues={len(site_indices_1based or [])})"
    )

    for idx, d in enumerate(to_validate):
        did = d["design_id"]
        core_seq = d.get("binder_sequence", "")
        full_bseq = f"{n_tag}{core_seq}{c_tag}" if (n_tag or c_tag) else core_seq
        fp_payload = json.dumps({
            "t": target_chain_seq,
            "b": full_bseq,
            "site": site_indices_1based,
            "dmax": site_max_distance,
            "force": force_site,
            "holo": list(holo_ligands or []),
            "samples": samples,
        }, sort_keys=True)
        fp = hashlib.sha256(fp_payload.encode("utf-8")).hexdigest()[:12]

        out_cif = bdir / f"{did}_{fp}.cif"
        conf_p, sum_p = _cf_af3_stem_paths(out_cif)
        if not (out_cif.is_file() and conf_p.is_file() and sum_p.is_file()):
            job = build_af3_complex_job(
                did,
                target_chain_seq,
                full_bseq,
                target_a3m=target_a3m,
                pocket_indices_1based=site_indices_1based,
                pocket_max_distance=site_max_distance,
                holo_ligands=holo_ligands,
                force_ligand_phosphates=bool(force_site and holo_ligands),
            )
            job_path = bdir / f"{did}_{fp}.json"
            job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
            cmd = build_cf_af3_cmd(
                af3,
                model="boltz2",
                job_json=job_path,
                out_cif=out_cif,
                samples=samples,
                binder_single_seq=True,
            )
            _log(f"  [PROGRESS:boltz] {idx}/{len(to_validate)} ({did})")
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                _log(f"  WARNING: cf-af3 boltz2 failed on {did} (rc={proc.returncode})")

        m = parse_cf_af3_complex_metrics(
            out_cif,
            target_len=tlen,
            binder_core_len=len(core_seq),
            n_tag_len=len(n_tag),
            c_tag_len=len(c_tag),
            site_row_indices_0based=site_rows_0based,
            has_holo_ligands=bool(holo_ligands),
        )
        d["boltz_iptm"] = m["iptm"]
        d["boltz_ptm"] = m["ptm"]
        d["boltz_confidence"] = m["confidence"]
        d["boltz_protein_iptm"] = m["protein_iptm"]
        d["boltz_complex_plddt"] = m["complex_plddt"]
        d["boltz_iplddt"] = m["iplddt"]
        d["boltz_binder_plddt"] = m["binder_plddt"]
        d["boltz_complex_pde"] = float("nan")
        d["boltz_complex_ipde"] = float("nan")
        d["boltz_min_interface_pae"] = m["min_interface_pae"]
        d["boltz_mean_interface_pae"] = m["mean_interface_pae"]
        d["boltz_site_min_pae"] = m["site_min_pae"]
        d["boltz_site_mean_pae"] = m["site_mean_pae"]
        d["boltz_min_interface_pde"] = float("nan")
        d["boltz_mean_interface_pde"] = float("nan")
        d["boltz_ipsae_min"] = m["ipsae_min"]
        d["boltz_ipsae_max"] = m["ipsae_max"]
        d["boltz_ipsae_t2b"] = m["ipsae_t2b"]
        d["boltz_ipsae_b2t"] = m["ipsae_b2t"]
        d["boltz_lis"] = m["lis"]
        d["boltz_actifptm"] = m["actifptm"]
        if not math.isnan(m["pDockQ"]):
            d["pDockQ"] = m["pDockQ"]
        if out_cif.is_file():
            d["complex_cif"] = str(out_cif)

    for d in designs:
        if d["design_id"] not in validated_ids:
            for k in nan_keys:
                d[k] = float("nan")

    _log(f"  [PROGRESS:boltz] {len(to_validate)}/{len(to_validate)}")
    return designs


# ── Rule 4: Orthogonal Unconstrained Blind Docking Panel & Pose RMSD ─────────

def _extract_chain_ca_xyz(struct_path: str | Path, chain_id: str) -> List[Tuple[float, float, float]]:
    by_res: Dict[int, Tuple[float, float, float]] = {}
    for ch, rn, rname, aname, x, y, z, _ in st.iter_struct_atoms(struct_path, heavy_only=True, atom_filter={"CA"}):
        if ch == chain_id and rname in st.AA3_TO_1:
            by_res.setdefault(rn, (x, y, z))
    return [by_res[r] for r in sorted(by_res)]


def compute_target_anchored_pose_rmsd(
    ref_complex_path: str | Path,
    mob_complex_path: str | Path,
    *,
    target_chain: str = "A",
    binder_chain: str = "B",
    target_seq: str = "",
    binder_seq: str = "",
) -> float:
    """Superpose `mob` target chain onto `ref` target chain and return binder CA RMSD (A).

    Uses sequence-aware chain identification when `target_seq` or `binder_seq` is supplied so
    reference complexes from reversed-chain generators (e.g., raw BoltzGen CIFs where Chain A is
    binder and Chain B is target) are still aligned target-to-target and measured binder-to-binder.
    """
    if np is None:
        return float("nan")

    ref_t_ch, ref_b_ch = target_chain, binder_chain
    mob_t_ch, mob_b_ch = target_chain, binder_chain
    if target_seq or binder_seq:
        ref_info = st.load_chain_info(ref_complex_path)
        if len(ref_info) >= 2:
            rt, rb, _ = st.pick_binder_and_target_chains(
                ref_info,
                binder_sequence=binder_seq or None,
                target_sequence=target_seq or None,
                target_chain_hint=target_chain,
            )
            if rt and rb:
                ref_t_ch, ref_b_ch = rt, rb
        mob_info = st.load_chain_info(mob_complex_path)
        if len(mob_info) >= 2:
            mt_c, mb_c, _ = st.pick_binder_and_target_chains(
                mob_info,
                binder_sequence=binder_seq or None,
                target_sequence=target_seq or None,
                target_chain_hint=target_chain,
            )
            if mt_c and mb_c:
                mob_t_ch, mob_b_ch = mt_c, mb_c

    ref_t = _extract_chain_ca_xyz(ref_complex_path, ref_t_ch)
    mob_t = _extract_chain_ca_xyz(mob_complex_path, mob_t_ch)
    ref_b = _extract_chain_ca_xyz(ref_complex_path, ref_b_ch)
    mob_b = _extract_chain_ca_xyz(mob_complex_path, mob_b_ch)

    n_t = min(len(ref_t), len(mob_t))
    n_b = min(len(ref_b), len(mob_b))
    if n_t < 3 or n_b < 3:
        return float("nan")

    Q_t = np.asarray(ref_t[:n_t], dtype=np.float64)
    P_t = np.asarray(mob_t[:n_t], dtype=np.float64)
    Q_b = np.asarray(ref_b[:n_b], dtype=np.float64)
    P_b = np.asarray(mob_b[:n_b], dtype=np.float64)

    c_P = P_t.mean(axis=0)
    c_Q = Q_t.mean(axis=0)
    H = (P_t - c_P).T @ (Q_t - c_Q)
    U, _, Vt = np.linalg.svd(H)
    det_sign = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, det_sign]) @ U.T

    P_b_aligned = (P_b - c_P) @ R.T + c_Q
    diff = P_b_aligned - Q_b
    return round(float(math.sqrt(float(np.mean(np.sum(diff * diff, axis=1))))), 3)


def parse_blind_models_arg(models_csv: str) -> List[str]:
    """Normalize `--blind_models af3,protenix2,...` into canonical keys in `BLIND_MODEL_SPECS`."""
    if not models_csv or not models_csv.strip():
        return []
    resolved: List[str] = []
    for raw in models_csv.split(","):
        key = raw.strip().lower()
        if not key:
            continue
        if key not in BLIND_MODEL_ALIASES:
            valid = sorted(BLIND_MODEL_SPECS.keys())
            raise ValueError(f"Unknown blind validation model '{raw}'. Valid models: {valid}")
        canon = BLIND_MODEL_ALIASES[key]
        if canon not in resolved:
            resolved.append(canon)
    return resolved


def validate_blind_panel_metal(
    ranked_designs: List[Dict[str, Any]],
    target_chain_seq: str,
    val_dir: str | Path,
    *,
    models: Sequence[str] = ("af3", "protenix2"),
    top_k: int = 10,
    pose_rmsd_cutoff: float = 2.5,
    min_ipsae_on_epitope: float = 0.25,
    n_tag: str = "",
    c_tag: str = "",
    holo_ligands: Optional[Sequence[str]] = None,
    use_msa_server: bool = True,
    dry_run: bool = False,
    cf_af3_bin: Optional[str | Path] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> None:
    """Run unconstrained orthogonal blind docking on top-K ranked designs (Hard Rule 4).

    - NEVER applies pocket constraints.
    - NEVER averages unconstrained metrics into `boltz_*` or `combined_score`.
    - Populates separate `<prefix>_iptm`, `<prefix>_ipsae_min`, `<prefix>_pose_rmsd`, `<prefix>_cif`
      columns plus `blind_models_tested`, `blind_models_on_epitope`, and `blind_converged`
      (True iff >= 2 unconstrained models place the binder within `pose_rmsd_cutoff` A of the
      pocket-conditioned reference pose with `ipsae_min >= min_ipsae_on_epitope`).
    """
    _log = log_fn or (lambda msg: print(msg, flush=True))
    canon_models = [BLIND_MODEL_ALIASES.get(m, m) for m in models if m]
    if not canon_models or not ranked_designs or top_k <= 0:
        return

    blind_dir = Path(val_dir) / "metal_blind"
    blind_dir.mkdir(parents=True, exist_ok=True)
    subset = ranked_designs[: int(top_k)]

    if dry_run:
        for d in subset:
            on_ep = 0
            for mkey in canon_models:
                pfx = BLIND_MODEL_SPECS[mkey]["prefix"]
                d[f"{pfx}_iptm"] = 0.78
                d[f"{pfx}_ipsae_min"] = 0.58
                d[f"{pfx}_pose_rmsd"] = 1.4
                on_ep += 1
            d["blind_models_tested"] = len(canon_models)
            d["blind_models_on_epitope"] = on_ep
            d["blind_converged"] = on_ep >= 2
        return

    af3 = find_metal_binary("cf-af3", str(cf_af3_bin or ""))
    if af3 is None:
        raise RuntimeError("cf-af3 binary not found for Metal blind validation.")
    ver = check_colabfold_metal_version(af3)
    if not ver["ok"]:
        raise RuntimeError(ver["detail"])

    target_a3m = ensure_target_a3m_metal(
        af3, target_chain_seq, Path(val_dir), use_msa_server=use_msa_server, log_fn=_log
    )
    tlen = len(target_chain_seq)

    _log(
        f"Metal orthogonal blind panel (UNCONSTRAINED): top {len(subset)} designs across "
        f"{', '.join(canon_models)} (convergence gate: >=2 models at pose RMSD <= {pose_rmsd_cutoff} A)"
    )

    for idx, d in enumerate(subset):
        did = d["design_id"]
        core_seq = d.get("binder_sequence", "")
        full_bseq = f"{n_tag}{core_seq}{c_tag}" if (n_tag or c_tag) else core_seq
        ref_cif = d.get("complex_cif") or d.get("binder_pdb") or d.get("backbone_pdb")

        # Unconstrained job JSON (pocket_indices_1based=None!)
        fp = hashlib.sha256(
            json.dumps({"t": target_chain_seq, "b": full_bseq, "holo": list(holo_ligands or [])}, sort_keys=True).encode()
        ).hexdigest()[:12]
        job = build_af3_complex_job(
            f"{did}_blind",
            target_chain_seq,
            full_bseq,
            target_a3m=target_a3m,
            pocket_indices_1based=None,  # CRITICAL (Rule 4): zero pocket constraints!
            holo_ligands=holo_ligands,
        )
        job_path = blind_dir / f"{did}_{fp}_blind.json"
        job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

        on_epitope = 0
        tested = 0
        for mkey in canon_models:
            spec = BLIND_MODEL_SPECS[mkey]
            cf_model = spec["cf_model"]
            pfx = spec["prefix"]
            out_cif = blind_dir / f"{did}_{fp}_{pfx}.cif"
            conf_p, sum_p = _cf_af3_stem_paths(out_cif)

            if not (out_cif.is_file() and conf_p.is_file() and sum_p.is_file()):
                # IntelliFold-2 uses --samples=5 alongside --defaults (Rules 1 & 2)
                explicit_samples = 5 if cf_model in ("intellifold2", "boltz2") else None
                cmd = build_cf_af3_cmd(
                    af3,
                    model=cf_model,
                    job_json=job_path,
                    out_cif=out_cif,
                    samples=explicit_samples,
                    binder_single_seq=True,
                )
                _log(f"  [PROGRESS:blind_{mkey}] {idx}/{len(subset)} ({did})")
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    _log(f"  WARNING: blind {cf_model} failed on {did} (rc={proc.returncode})")

            m = parse_cf_af3_complex_metrics(
                out_cif,
                target_len=tlen,
                binder_core_len=len(core_seq),
                n_tag_len=len(n_tag),
                c_tag_len=len(c_tag),
                has_holo_ligands=bool(holo_ligands),
            )
            pose_rmsd = (
                compute_target_anchored_pose_rmsd(
                    ref_cif, out_cif, target_seq=target_chain_seq, binder_seq=core_seq
                )
                if (ref_cif and Path(ref_cif).is_file() and out_cif.is_file())
                else float("nan")
            )

            d[f"{pfx}_iptm"] = m["iptm"]
            d[f"{pfx}_ptm"] = m["ptm"]
            d[f"{pfx}_ipsae_min"] = m["ipsae_min"]
            d[f"{pfx}_lis"] = m["lis"]
            d[f"{pfx}_mean_interface_pae"] = m["mean_interface_pae"]
            d[f"{pfx}_binder_plddt"] = m["binder_plddt"]
            d[f"{pfx}_pose_rmsd"] = pose_rmsd
            if out_cif.is_file():
                d[f"{pfx}_cif"] = str(out_cif)

            if not math.isnan(m["iptm"]):
                tested += 1
                ipsae_ok = (not math.isnan(m["ipsae_min"])) and (m["ipsae_min"] >= min_ipsae_on_epitope)
                rmsd_ok = (not math.isnan(pose_rmsd)) and (pose_rmsd <= pose_rmsd_cutoff)
                if rmsd_ok and ipsae_ok:
                    on_epitope += 1

        d["blind_models_tested"] = tested
        d["blind_models_on_epitope"] = on_epitope
        # Hard Rule 4: require >= 2 unconstrained models converging on-epitope (<= 2.5 A)
        d["blind_converged"] = bool(tested >= 2 and on_epitope >= 2)


def load_existing_blind_metal(
    designs: List[Dict[str, Any]],
    val_dir: str | Path,
    *,
    target_seq: str = "",
    n_tag: str = "",
    c_tag: str = "",
    holo_ligands: Optional[Sequence[str]] = None,
    pose_rmsd_cutoff: float = 2.5,
    min_ipsae_on_epitope: float = 0.25,
    foreign_filter: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> int:
    """Reload cached `validation/metal_blind/` scores & pose RMSDs during `rerank_binders.py --rank_only`."""
    blind_dir = Path(val_dir) / "metal_blind"
    if not blind_dir.is_dir() or not target_seq:
        return 0

    tlen = len(target_seq)
    loaded = 0
    for d in designs:
        if foreign_filter is not None and foreign_filter(d):
            continue
        if "blind_converged" in d:
            continue
        did = d["design_id"]
        orig_did = d.get("_orig_design_id", did)
        core_seq = d.get("binder_sequence", "")
        ref_cif = d.get("complex_cif") or d.get("binder_pdb") or d.get("backbone_pdb")

        tested = 0
        on_epitope = 0
        any_found = False
        for mkey, spec in BLIND_MODEL_SPECS.items():
            pfx = spec["prefix"]
            cands: List[Path] = []
            for try_id in (did, orig_did):
                cands = sorted(
                    p for p in blind_dir.glob(f"{try_id}_*_{pfx}.cif")
                    if is_cf_af3_primary_cif(p)
                )
                if cands:
                    break
            if not cands:
                continue
            out_cif = cands[0]
            m = parse_cf_af3_complex_metrics(
                out_cif,
                target_len=tlen,
                binder_core_len=len(core_seq),
                n_tag_len=len(n_tag),
                c_tag_len=len(c_tag),
                has_holo_ligands=bool(holo_ligands),
            )
            if math.isnan(m["iptm"]):
                continue
            any_found = True
            pose_rmsd = (
                compute_target_anchored_pose_rmsd(
                    ref_cif, out_cif, target_seq=target_seq, binder_seq=core_seq
                )
                if (ref_cif and Path(ref_cif).is_file())
                else float("nan")
            )
            d[f"{pfx}_iptm"] = m["iptm"]
            d[f"{pfx}_ptm"] = m["ptm"]
            d[f"{pfx}_ipsae_min"] = m["ipsae_min"]
            d[f"{pfx}_lis"] = m["lis"]
            d[f"{pfx}_mean_interface_pae"] = m["mean_interface_pae"]
            d[f"{pfx}_binder_plddt"] = m["binder_plddt"]
            d[f"{pfx}_pose_rmsd"] = pose_rmsd
            d[f"{pfx}_cif"] = str(out_cif)

            tested += 1
            ipsae_ok = (not math.isnan(m["ipsae_min"])) and (m["ipsae_min"] >= min_ipsae_on_epitope)
            rmsd_ok = (not math.isnan(pose_rmsd)) and (pose_rmsd <= pose_rmsd_cutoff)
            if rmsd_ok and ipsae_ok:
                on_epitope += 1

        if any_found:
            d["blind_models_tested"] = tested
            d["blind_models_on_epitope"] = on_epitope
            d["blind_converged"] = bool(tested >= 2 and on_epitope >= 2)
            loaded += 1
    return loaded
