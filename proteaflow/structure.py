"""Canonical structure I/O, chain identification, site parsing, interface contacts, and Kabsch RMSD.

Single source of truth shared across generate_binders.py, rerank_binders.py,
ph_scoring.py, crossreactivity_filter.py, mpnn_redesign.py, ortholog_cofold.py,
judge_binders.py, and the web backend.

Works with pure Python stdlib for parsing and sequence utilities; uses NumPy and
gemmi when available for fast vectorized geometry and mmCIF/PDB conversion.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import shlex
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore

AA3_TO_1: Dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C",
    "ASH": "D", "GLH": "E",
}

_DIGIT_H_RE = re.compile(r"^[0-9]*H")


def is_hydrogen_atom(atom_name: str, element: str = "") -> bool:
    """Return True if an atom is hydrogen (handles digit-prefixed names like 1HB/2HG)."""
    elem = (element or "").strip().upper()
    if elem in ("H", "D"):
        return True
    name = (atom_name or "").strip().upper()
    if not elem and _DIGIT_H_RE.match(name):
        return True
    return False


# ── Unified mmCIF _atom_site Header + Row Reader ─────────────────────────────

def cif_atom_site_cols(lines: Sequence[str]) -> Tuple[Dict[str, int], int]:
    """Locate the _atom_site loop header and return (col_name -> index, first_data_idx).

    Every lightweight CIF reader in ProteaFlow should route through this helper
    so column-order differences across Boltz-2, BoltzGen, BindCraft2, PXDesign,
    and PDB/mmCIF never break positional indexing.
    """
    i = 0
    n = len(lines)
    while i < n:
        if lines[i].strip() == "loop_":
            cols: Dict[str, int] = {}
            j = i + 1
            while j < n and lines[j].strip().startswith("_"):
                tok = lines[j].strip().split()[0]
                if tok.startswith("_atom_site."):
                    cols[tok[len("_atom_site."):]] = len(cols)
                j += 1
            if cols:
                return cols, j
            i = j
        else:
            i += 1
    return {}, n


def _cif_col(cols: Dict[str, int], *names: str) -> int:
    for name in names:
        idx = cols.get(name)
        if idx is not None:
            return idx
    return -1


def iter_struct_atoms(
    path: str | Path,
    *,
    heavy_only: bool = True,
    atom_filter: Optional[Set[str]] = None,
    prefer_auth: bool = True,
) -> Iterator[Tuple[str, int, str, str, float, float, float, float]]:
    """Yield (chain_id, resnum, resname, atom_name, x, y, z, bfactor) from PDB or mmCIF.

    Consistent auth_* vs label_* preference across the entire pipeline
    (defaults to auth_* first, falling back to label_*).
    """
    p = Path(path)
    suffix = p.suffix.lower()
    with open(p, "r", errors="replace") as fh:
        lines = fh.readlines()

    if suffix == ".cif":
        cols, start = cif_atom_site_cols(lines)
        if not cols:
            return
        c_grp = _cif_col(cols, "group_PDB")
        if prefer_auth:
            c_chain = _cif_col(cols, "auth_asym_id", "label_asym_id")
            c_seq = _cif_col(cols, "auth_seq_id", "label_seq_id")
            c_comp = _cif_col(cols, "auth_comp_id", "label_comp_id")
            c_atom = _cif_col(cols, "auth_atom_id", "label_atom_id")
        else:
            c_chain = _cif_col(cols, "label_asym_id", "auth_asym_id")
            c_seq = _cif_col(cols, "label_seq_id", "auth_seq_id")
            c_comp = _cif_col(cols, "label_comp_id", "auth_comp_id")
            c_atom = _cif_col(cols, "label_atom_id", "auth_atom_id")
        c_elem = _cif_col(cols, "type_symbol")
        c_x = _cif_col(cols, "Cartn_x")
        c_y = _cif_col(cols, "Cartn_y")
        c_z = _cif_col(cols, "Cartn_z")
        c_bfac = _cif_col(cols, "B_iso_or_equiv")
        c_alt = _cif_col(cols, "label_alt_id")
        c_model = _cif_col(cols, "pdbx_PDB_model_num")

        req = max(c_chain, c_seq, c_comp, c_atom, c_x, c_y, c_z)
        if min(c_chain, c_seq, c_comp, c_atom, c_x, c_y, c_z) < 0:
            return

        first_model = None
        for line in lines[start:]:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("_") or s == "loop_":
                if s.startswith("_") or s == "loop_":
                    break
                continue
            # Fast-skip non-ATOM lines before shlex.split so unquoted nucleic/ligand
            # prime atoms (e.g., HETATM ... C3' GDP) never trigger ValueError.
            if c_grp == 0 and not s.startswith("ATOM"):
                continue
            if "'" in s or '"' in s:
                try:
                    parts = shlex.split(s)
                except ValueError:
                    parts = s.split()
            else:
                parts = s.split()
            if len(parts) <= req:
                continue
            if c_grp >= 0 and parts[c_grp] != "ATOM":
                continue
            if c_alt >= 0 and len(parts) > c_alt and parts[c_alt] not in (".", "?", "A", "1"):
                continue
            if c_model >= 0 and len(parts) > c_model:
                if first_model is None:
                    first_model = parts[c_model]
                elif parts[c_model] != first_model:
                    continue
            aname = parts[c_atom].strip().strip('"').strip("'")
            if atom_filter is not None and aname not in atom_filter:
                continue
            elem = parts[c_elem] if (c_elem >= 0 and len(parts) > c_elem) else ""
            if heavy_only and is_hydrogen_atom(aname, elem):
                continue
            try:
                resnum = int(parts[c_seq])
                x = float(parts[c_x])
                y = float(parts[c_y])
                z = float(parts[c_z])
                bfac = float(parts[c_bfac]) if (c_bfac >= 0 and len(parts) > c_bfac and parts[c_bfac] not in (".", "?")) else 0.0
            except ValueError:
                continue
            yield (parts[c_chain], resnum, parts[c_comp], aname, x, y, z, bfac)
    else:
        for line in lines:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM  "):
                continue
            aname = line[12:16].strip()
            if atom_filter is not None and aname not in atom_filter:
                continue
            elem = line[76:78].strip() if len(line) >= 78 else ""
            if heavy_only and is_hydrogen_atom(aname, elem):
                continue
            alt = line[16:17]
            if alt not in (" ", "A", "1", ""):
                continue
            chain = line[21:22].strip() or "A"
            resname = line[17:20].strip()
            try:
                resnum = int(line[22:26])
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                bfac = float(line[60:66]) if len(line) >= 66 and line[60:66].strip() else 0.0
            except ValueError:
                continue
            yield (chain, resnum, resname, aname, x, y, z, bfac)


def load_chain_info(path: str | Path, *, prefer_auth: bool = True) -> Dict[str, dict]:
    """Return {chain_id: {'length': int, 'sequence': str, 'residues': [int, ...]}} for PDB or CIF."""
    chains_res: Dict[str, Dict[int, str]] = {}
    for ch, rn, rname, aname, *_ in iter_struct_atoms(path, heavy_only=True, prefer_auth=prefer_auth):
        if rname not in AA3_TO_1:
            continue
        rmap = chains_res.setdefault(ch, {})
        if rn not in rmap or aname == "CA":
            rmap[rn] = AA3_TO_1[rname]

    out: Dict[str, dict] = {}
    for ch, rmap in chains_res.items():
        resnums = sorted(rmap.keys())
        seq = "".join(rmap[r] for r in resnums)
        out[ch] = {"length": len(resnums), "sequence": seq, "residues": resnums}
    return out


def load_chain_residues(
    path: str | Path,
    chain_id: str,
    *,
    heavy_only: bool = True,
) -> Dict[int, Tuple[str, Dict[str, Tuple[float, float, float]]]]:
    """Load {resnum: (resname_3letter, {atom_name: (x, y, z)})} for one chain from PDB or CIF."""
    residues: Dict[int, Tuple[str, Dict[str, Tuple[float, float, float]]]] = {}
    for ch, rn, rname, aname, x, y, z, _ in iter_struct_atoms(path, heavy_only=heavy_only):
        if ch != chain_id:
            continue
        if rn not in residues:
            residues[rn] = (rname, {})
        residues[rn][1][aname] = (x, y, z)
    return residues


@contextlib.contextmanager
def to_clean_pdb(
    path: str | Path,
    *,
    keep_chains: Optional[Sequence[str]] = None,
    strip_hetatm: bool = True,
) -> Iterator[Path]:
    """Context manager yielding a clean single-char-chain PDB path (auto-cleans temp files)."""
    p = Path(path)
    tmp_dir: Optional[Path] = None
    try:
        needs_convert = p.suffix.lower() == ".cif" or keep_chains is not None or strip_hetatm
        if not needs_convert:
            yield p
            return

        tmp_dir = Path(tempfile.mkdtemp(prefix="proteaflow_pdb_"))
        out_pdb = tmp_dir / f"{p.stem}.pdb"
        try:
            import gemmi  # type: ignore

            st = gemmi.read_structure(str(p))
            if len(st) == 0 or not any(len(ch) > 0 for ch in st[0]):
                raise ValueError("empty gemmi structure")
            st.setup_entities()
            if strip_hetatm:
                st.remove_ligands_and_waters()
            if keep_chains is not None:
                keep_set = set(keep_chains)
                for model in st:
                    to_del = [c.name for c in model if c.name not in keep_set]
                    for cname in to_del:
                        model.remove_chain(cname)
            if not any(len(ch) > 0 for ch in st[0]):
                raise ValueError("no atoms remaining after chain filter")
            st.shorten_chain_names()
            st.write_pdb(str(out_pdb))
        except Exception:
            # Pure-Python fallback via iter_struct_atoms
            keep_set = set(keep_chains) if keep_chains is not None else None
            chain_remap: Dict[str, str] = {}
            alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            serial = 1
            with open(out_pdb, "w") as out:
                for ch, rn, rname, aname, x, y, z, bfac in iter_struct_atoms(p, heavy_only=False):
                    if keep_set is not None and ch not in keep_set:
                        continue
                    if ch not in chain_remap:
                        if len(ch) == 1 and ch not in chain_remap.values():
                            chain_remap[ch] = ch
                        else:
                            for cand in alphabet:
                                if cand not in chain_remap.values():
                                    chain_remap[ch] = cand
                                    break
                            else:
                                chain_remap[ch] = ch[0]
                    c1 = chain_remap[ch]
                    a_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname[:4]:<4s}"
                    elem = re.sub(r"[^A-Za-z]", "", aname)[:1].upper()
                    out.write(
                        f"ATOM  {serial:5d} {a_fmt} {rname:>3s} {c1}{rn:4d}    "
                        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bfac:6.2f}          {elem:>2s}\n"
                    )
                    serial += 1
                out.write("END\n")
        yield out_pdb
    finally:
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ── Unified Site Parser & Canonical Numbering Frame ──────────────────────────

def parse_site_spec(site_str: str) -> Dict[str, List[int]]:
    """Parse single- or multi-chain binding site strings into {chain: sorted_unique_resnums}.

    Supports:
      - "A:11-17,119-124"
      - "A:11-17,B:119-124"
      - Legacy space/comma tokens: "A10 A15 A22" or "A10,A15,A22"
    """
    if not site_str or not site_str.strip():
        raise ValueError("Empty --site specification")
    raw = site_str.strip()
    result: Dict[str, Set[int]] = {}

    if ":" in raw:
        cur_chain: Optional[str] = None
        for token in re.split(r"[,;+\s]+", raw):
            token = token.strip()
            if not token:
                continue
            if ":" in token:
                ch, rest = token.split(":", 1)
                cur_chain = ch.strip()
                if not cur_chain:
                    raise ValueError(f"Missing chain ID in site token: {token!r}")
                token = rest.strip()
                if not token:
                    continue
            if cur_chain is None:
                raise ValueError(f"Residue token {token!r} appears before any chain prefix")
            if "-" in token:
                lo_s, hi_s = token.split("-", 1)
                lo, hi = int(lo_s), int(hi_s)
                if hi < lo:
                    raise ValueError(f"Inverted residue range {lo}-{hi} in --site")
                result.setdefault(cur_chain, set()).update(range(lo, hi + 1))
            else:
                result.setdefault(cur_chain, set()).add(int(token))
    else:
        for token in re.split(r"[,;\s]+", raw):
            token = token.strip()
            if not token:
                continue
            m = re.match(r"^([A-Za-z])(\d+)(?:-(\d+))?$", token)
            if not m:
                raise ValueError(f"Cannot parse legacy site token: {token!r}")
            ch = m.group(1)
            lo = int(m.group(2))
            hi = int(m.group(3)) if m.group(3) else lo
            if hi < lo:
                raise ValueError(f"Inverted residue range {lo}-{hi} in --site")
            result.setdefault(ch, set()).update(range(lo, hi + 1))

    if not result:
        raise ValueError(f"No residues parsed from --site {site_str!r}")
    return {ch: sorted(rset) for ch, rset in result.items()}


def build_target_resnum_map(
    target_pdb: str | Path,
    chain_id: str,
) -> Dict[str, object]:
    """Build a canonical mapping between original target PDB resnums and 1-based Boltz indices."""
    info = load_chain_info(target_pdb)
    if chain_id not in info:
        raise KeyError(f"Chain {chain_id!r} not found in {target_pdb} (available: {list(info)})")
    resnums = info[chain_id]["residues"]
    seq = info[chain_id]["sequence"]
    return {
        "chain": chain_id,
        "sequence": seq,
        "length": len(resnums),
        "pdb_resnums": resnums,
        "pdb_to_1based": {r: idx + 1 for idx, r in enumerate(resnums)},
        "onebased_to_pdb": {idx + 1: r for idx, r in enumerate(resnums)},
    }


def align_complex_resnums_to_target(
    complex_seq: str,
    complex_resnums: Sequence[int],
    target_seq: str,
    target_resnums: Sequence[int],
) -> Dict[int, int]:
    """Map residue numbers in a predicted complex chain back to canonical target PDB residue numbers.

    Handles exact sequence match (including Boltz-2 1-based renumbering), substring crops,
    and minor missing-terminal offsets without ever silently failing on frame mismatches.
    """
    if not complex_seq or not target_seq:
        return {}
    # Case 1: identical sequence (most common: Boltz-2 renumbers 1..N)
    if complex_seq == target_seq and len(complex_resnums) == len(target_resnums):
        return {c_r: t_r for c_r, t_r in zip(complex_resnums, target_resnums)}
    # Case 2: complex chain is an exact contiguous substring of target (e.g., cropped target)
    pos = target_seq.find(complex_seq)
    if pos >= 0:
        return {
            complex_resnums[i]: target_resnums[pos + i]
            for i in range(len(complex_resnums))
            if pos + i < len(target_resnums)
        }
    # Case 3: target is a contiguous substring of complex chain
    pos = complex_seq.find(target_seq)
    if pos >= 0:
        return {
            complex_resnums[pos + i]: target_resnums[i]
            for i in range(len(target_resnums))
            if pos + i < len(complex_resnums)
        }
    # Case 4: Needleman-Wunsch / SequenceMatcher block alignment fallback
    from difflib import SequenceMatcher
    sm = SequenceMatcher(None, complex_seq, target_seq, autojunk=False)
    mapping: Dict[int, int] = {}
    for block in sm.get_matching_blocks():
        for k in range(block.size):
            mapping[complex_resnums[block.a + k]] = target_resnums[block.b + k]
    return mapping


# ── Canonical Binder vs Target Chain Identification ──────────────────────────

def _seq_identity_fraction(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def pick_binder_and_target_chains(
    chain_info: Dict[str, dict],
    *,
    binder_sequence: Optional[str] = None,
    target_sequence: Optional[str] = None,
    target_chain_hint: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str], str]:
    """Identify (target_chain, binder_chain, method) reliably even when binder > target.

    Priority:
      1. Exact or substring match against known binder_sequence.
      2. Sequence identity against known target_sequence (target = highest, binder = lowest).
      3. Target chain hint + largest non-target chain.
      4. Fallback: longest = target, shortest = binder (flagged as 'length_fallback').
    """
    chains = list(chain_info.keys())
    if not chains:
        return None, None, "empty"
    if len(chains) == 1:
        return chains[0], None, "single_chain"

    bseq = (binder_sequence or "").strip().upper()
    tseq = (target_sequence or "").strip().upper()

    # 1. Exact/substring match to binder_sequence
    if bseq:
        for ch, info in chain_info.items():
            s = info.get("sequence", "").upper()
            if s == bseq or (len(bseq) >= 15 and (bseq in s or s in bseq)):
                others = [c for c in chains if c != ch]
                if tseq:
                    tgt = max(others, key=lambda c: _seq_identity_fraction(chain_info[c]["sequence"], tseq))
                elif target_chain_hint in others:
                    tgt = target_chain_hint
                else:
                    tgt = max(others, key=lambda c: chain_info[c]["length"])
                return tgt, ch, "exact_binder_seq"

    # 2. Match against target_sequence
    if tseq:
        sims = {ch: _seq_identity_fraction(info["sequence"], tseq) for ch, info in chain_info.items()}
        tgt = max(chains, key=lambda c: sims[c])
        others = [c for c in chains if c != tgt]
        bnd = min(others, key=lambda c: sims[c])
        return tgt, bnd, "target_seq_identity"

    # 3. Target chain hint
    if target_chain_hint and target_chain_hint in chain_info:
        others = [c for c in chains if c != target_chain_hint]
        bnd = max(others, key=lambda c: chain_info[c]["length"])
        return target_chain_hint, bnd, "target_chain_hint"

    # 4. Length fallback
    sorted_by_len = sorted(chains, key=lambda c: chain_info[c]["length"])
    return sorted_by_len[-1], sorted_by_len[0], "length_fallback"


# ── Vectorized Geometry: Interface Contacts & Kabsch RMSD ────────────────────

def compute_interface_contacts(
    coords_a: Dict[int, List[Tuple[float, float, float]]],
    coords_b: Dict[int, List[Tuple[float, float, float]]],
    cutoff: float = 5.0,
) -> Tuple[Set[int], Set[int]]:
    """Return (contacting_resnums_in_a, contacting_resnums_in_b) within cutoff Å."""
    if not coords_a or not coords_b:
        return set(), set()

    cut2 = cutoff * cutoff
    if np is not None:
        a_pts = []
        a_res = []
        for rn, pts in coords_a.items():
            for p in pts:
                a_pts.append(p)
                a_res.append(rn)
        b_pts = []
        b_res = []
        for rn, pts in coords_b.items():
            for p in pts:
                b_pts.append(p)
                b_res.append(rn)
        if not a_pts or not b_pts:
            return set(), set()
        A = np.asarray(a_pts, dtype=np.float64)
        B = np.asarray(b_pts, dtype=np.float64)
        a_res_arr = np.asarray(a_res)
        b_res_arr = np.asarray(b_res)
        # Chunk over A to keep peak memory small even for large proteins
        hit_a: Set[int] = set()
        hit_b: Set[int] = set()
        chunk = 512
        for i in range(0, len(A), chunk):
            diff = A[i:i + chunk, None, :] - B[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            mask = d2 <= cut2
            if mask.any():
                ai, bi = np.where(mask)
                hit_a.update(int(x) for x in a_res_arr[i + ai])
                hit_b.update(int(x) for x in b_res_arr[bi])
        return hit_a, hit_b

    # Pure-Python fallback
    hit_a = set()
    hit_b = set()
    for ra, pts_a in coords_a.items():
        for rb, pts_b in coords_b.items():
            found = False
            for ax, ay, az in pts_a:
                for bx, by, bz in pts_b:
                    if (ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2 <= cut2:
                        hit_a.add(ra)
                        hit_b.add(rb)
                        found = True
                        break
                if found:
                    break
    return hit_a, hit_b


def kabsch_rmsd(coords_p, coords_q) -> float:
    """Compute optimal Kabsch superposition RMSD (proper rotation, det(R)=+1)."""
    if np is None:
        raise RuntimeError("numpy is required for kabsch_rmsd")
    P = np.asarray(coords_p, dtype=np.float64)
    Q = np.asarray(coords_q, dtype=np.float64)
    if P.shape != Q.shape or len(P) < 3:
        return float("nan")
    P_c = P - P.mean(axis=0)
    Q_c = Q - Q.mean(axis=0)
    H = P_c.T @ Q_c
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    P_rot = P_c @ R.T
    diff = P_rot - Q_c
    return float(math.sqrt(float(np.mean(np.sum(diff * diff, axis=1)))))
