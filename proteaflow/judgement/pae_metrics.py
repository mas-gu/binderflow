"""Free CPU SOTA interface confidence metrics derived from Boltz-2 / AF3 PAE & pLDDT arrays.

Implements:
  - ipSAE_min / ipSAE_a2b / ipSAE_b2a (Dunbrack 2025, "Res ipSAE loquunt";
    Overath et al. 2025, 3,766-binder meta-analysis: #1 single experimental binding predictor)
  - LIS (Local Interaction Score, Kim et al. 2024: mean(1 - PAE/12) for PAE < 12 A)
  - actifpTM (interface-restricted active pTM weighted by residue confidence)
  - pDockQ2 (Zhu et al. 2023, Bioinformatics 39(7):btad424)
  - ipsae_x_dg_dsasa (Overath et al. 2025 #1 combined predictor: ipSAE_min * dG/dSASA)

All functions run in milliseconds on CPU using PAE/pLDDT files already written by Boltz-2.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore


def _d0_tm(n_res: int) -> float:
    """Standard Yang-Skolnick / Dunbrack TM-score length scale d0(N)."""
    n = max(int(n_res), 27)
    d0 = 1.24 * ((n - 15.0) ** (1.0 / 3.0)) - 1.8
    return max(1.0, float(d0))


def _to_2d_list(mat) -> Sequence[Sequence[float]]:
    if np is not None and isinstance(mat, np.ndarray):
        return mat
    return mat


def compute_ipsae(
    pae_matrix,
    target_len: int,
    binder_len: int,
    *,
    pae_cutoff: float = 10.0,
    n_tag: int = 0,
    c_tag: int = 0,
) -> Dict[str, float]:
    """Compute directional and minimum ipSAE (d0res convention) from a full complex PAE matrix.

    Follows Dunbrack (2025): for each residue i in chain A, find all residues j in chain B
    with PAE[i, j] < pae_cutoff; let n_i be the count of such residues. Compute
    score_i = mean_j(1 / (1 + (PAE[i, j] / d0(n_i))^2)) over those confident pairs,
    then ipSAE_{A->B} = max_i(score_i). Repeat symmetrically for B->A and take
    ipSAE_min = min(ipSAE_{A->B}, ipSAE_{B->A}).

    Terminal tags (n_tag, c_tag) on the binder chain are excluded automatically.
    """
    nan_res = {
        "boltz_ipsae_min": float("nan"),
        "boltz_ipsae_max": float("nan"),
        "boltz_ipsae_t2b": float("nan"),
        "boltz_ipsae_b2t": float("nan"),
        "boltz_ipsae_n_res": 0,
    }
    if target_len <= 0 or binder_len <= 0:
        return nan_res

    b_start = target_len + max(0, int(n_tag))
    b_end = target_len + binder_len - max(0, int(c_tag))
    if b_end <= b_start:
        b_start = target_len
        b_end = target_len + binder_len

    if np is not None:
        pae = np.asarray(pae_matrix, dtype=np.float64)
        if pae.ndim != 2 or pae.shape[0] < b_end or pae.shape[1] < b_end:
            return nan_res
        ab = pae[:target_len, b_start:b_end]
        ba = pae[b_start:b_end, :target_len]

        def _dir_ipsae(block: "np.ndarray") -> tuple[float, int]:
            mask = block < pae_cutoff
            counts = mask.sum(axis=1)
            active_rows = np.where(counts > 0)[0]
            if len(active_rows) == 0:
                return 0.0, 0
            best = 0.0
            for r in active_rows:
                vals = block[r, mask[r]]
                d0 = _d0_tm(int(counts[r]))
                ptm = float(np.mean(1.0 / (1.0 + (vals / d0) ** 2)))
                if ptm > best:
                    best = ptm
            return best, int(len(active_rows))

        t2b, n_t = _dir_ipsae(ab)
        b2t, n_b = _dir_ipsae(ba)
    else:
        # Pure-Python fallback (keeps unit tests runnable even without NumPy)
        n_rows = len(pae_matrix)
        if n_rows < b_end or len(pae_matrix[0]) < b_end:
            return nan_res

        def _dir_ipsae_py(r_start: int, r_end: int, c_start: int, c_end: int) -> tuple[float, int]:
            best = 0.0
            n_active = 0
            for r in range(r_start, r_end):
                row = pae_matrix[r]
                vals = [float(row[c]) for c in range(c_start, c_end) if float(row[c]) < pae_cutoff]
                if not vals:
                    continue
                n_active += 1
                d0 = _d0_tm(len(vals))
                ptm = sum(1.0 / (1.0 + (v / d0) ** 2) for v in vals) / len(vals)
                if ptm > best:
                    best = ptm
            return best, n_active

        t2b, n_t = _dir_ipsae_py(0, target_len, b_start, b_end)
        b2t, n_b = _dir_ipsae_py(b_start, b_end, 0, target_len)

    return {
        "boltz_ipsae_min": round(min(t2b, b2t), 4),
        "boltz_ipsae_max": round(max(t2b, b2t), 4),
        "boltz_ipsae_t2b": round(t2b, 4),
        "boltz_ipsae_b2t": round(b2t, 4),
        "boltz_ipsae_n_res": int(n_t + n_b),
    }


def compute_lis(
    pae_matrix,
    target_len: int,
    binder_len: int,
    *,
    pae_cutoff: float = 12.0,
    n_tag: int = 0,
    c_tag: int = 0,
) -> Dict[str, float]:
    """Compute Local Interaction Score (LIS, Kim et al. 2024): mean(1 - PAE/12) for PAE < 12 A."""
    if target_len <= 0 or binder_len <= 0:
        return {"boltz_lis": float("nan"), "boltz_lis_n_pairs": 0}

    b_start = target_len + max(0, int(n_tag))
    b_end = target_len + binder_len - max(0, int(c_tag))
    if b_end <= b_start:
        b_start, b_end = target_len, target_len + binder_len

    if np is not None:
        pae = np.asarray(pae_matrix, dtype=np.float64)
        if pae.ndim != 2 or pae.shape[0] < b_end or pae.shape[1] < b_end:
            return {"boltz_lis": float("nan"), "boltz_lis_n_pairs": 0}
        ab = pae[:target_len, b_start:b_end]
        ba = pae[b_start:b_end, :target_len]
        sym = 0.5 * (ab + ba.T)
        valid = sym[sym < pae_cutoff]
        if valid.size == 0:
            return {"boltz_lis": 0.0, "boltz_lis_n_pairs": 0}
        lis = float(np.mean(1.0 - valid / pae_cutoff))
        return {"boltz_lis": round(max(0.0, min(1.0, lis)), 4), "boltz_lis_n_pairs": int(valid.size)}

    if len(pae_matrix) < b_end or len(pae_matrix[0]) < b_end:
        return {"boltz_lis": float("nan"), "boltz_lis_n_pairs": 0}
    vals = []
    for i in range(target_len):
        for j in range(b_start, b_end):
            v = 0.5 * (float(pae_matrix[i][j]) + float(pae_matrix[j][i]))
            if v < pae_cutoff:
                vals.append(1.0 - v / pae_cutoff)
    if not vals:
        return {"boltz_lis": 0.0, "boltz_lis_n_pairs": 0}
    lis = sum(vals) / len(vals)
    return {"boltz_lis": round(max(0.0, min(1.0, lis)), 4), "boltz_lis_n_pairs": len(vals)}


def compute_actifptm(
    pae_matrix,
    plddt_arr: Optional[Sequence[float]],
    target_len: int,
    binder_len: int,
    *,
    pae_cutoff: float = 10.0,
    n_tag: int = 0,
    c_tag: int = 0,
) -> float:
    """Compute interface-restricted active pTM weighted by residue pLDDT confidence."""
    if target_len <= 0 or binder_len <= 0:
        return float("nan")
    b_start = target_len + max(0, int(n_tag))
    b_end = target_len + binder_len - max(0, int(c_tag))
    if b_end <= b_start:
        b_start, b_end = target_len, target_len + binder_len

    if np is not None:
        pae = np.asarray(pae_matrix, dtype=np.float64)
        if pae.ndim != 2 or pae.shape[0] < b_end or pae.shape[1] < b_end:
            return float("nan")
        ab = pae[:target_len, b_start:b_end]
        ba = pae[b_start:b_end, :target_len]
        sym = 0.5 * (ab + ba.T)
        mask = sym < pae_cutoff
        if not mask.any():
            return 0.0
        n_iface = int(mask.any(axis=0).sum() + mask.any(axis=1).sum())
        d0 = _d0_tm(n_iface)
        ptm_mat = 1.0 / (1.0 + (sym / d0) ** 2)
        if plddt_arr is not None and len(plddt_arr) >= b_end:
            pl = np.asarray(plddt_arr, dtype=np.float64)
            if float(np.nanmax(pl)) > 1.5:
                pl = pl / 100.0
            wt = np.outer(np.clip(pl[:target_len], 0.0, 1.0), np.clip(pl[b_start:b_end], 0.0, 1.0))
            w_masked = wt[mask]
            denom = float(w_masked.sum())
            if denom > 0:
                return round(float((ptm_mat[mask] * w_masked).sum() / denom), 4)
        return round(float(ptm_mat[mask].mean()), 4)

    if len(pae_matrix) < b_end or len(pae_matrix[0]) < b_end:
        return float("nan")
    pairs = []
    t_hit, b_hit = set(), set()
    for i in range(target_len):
        for j in range(b_start, b_end):
            v = 0.5 * (float(pae_matrix[i][j]) + float(pae_matrix[j][i]))
            if v < pae_cutoff:
                pairs.append((i, j, v))
                t_hit.add(i)
                b_hit.add(j)
    if not pairs:
        return 0.0
    d0 = _d0_tm(len(t_hit) + len(b_hit))
    if plddt_arr is not None and len(plddt_arr) >= b_end:
        pmax = max(float(x) for x in plddt_arr[:b_end])
        scale = 100.0 if pmax > 1.5 else 1.0
        num = 0.0
        den = 0.0
        for i, j, v in pairs:
            w = max(0.0, min(1.0, float(plddt_arr[i]) / scale)) * max(0.0, min(1.0, float(plddt_arr[j]) / scale))
            num += w / (1.0 + (v / d0) ** 2)
            den += w
        if den > 0:
            return round(num / den, 4)
    return round(sum(1.0 / (1.0 + (v / d0) ** 2) for _, _, v in pairs) / len(pairs), 4)


def compute_pdockq2(mean_interface_pae: float, interface_plddt: float) -> float:
    """Compute pDockQ2 (Zhu et al. 2023): 1.31 / (1 + exp(-0.075 * (x - 84.733))) + 0.005."""
    try:
        pae = float(mean_interface_pae)
        iplddt = float(interface_plddt)
    except (TypeError, ValueError):
        return float("nan")
    if math.isnan(pae) or math.isnan(iplddt):
        return float("nan")
    pae = max(0.0, pae)
    iplddt = max(0.0, iplddt)
    if iplddt <= 1.5:
        iplddt *= 100.0
    x = (1.0 / (1.0 + (pae / 10.0) ** 2)) * iplddt
    return round(1.31 / (1.0 + math.exp(-0.075 * (x - 84.733))) + 0.005, 4)


def compute_all_pae_metrics(
    pae_matrix,
    plddt_arr: Optional[Sequence[float]],
    target_len: int,
    binder_len: int,
    *,
    rosetta_dg: Optional[float] = None,
    rosetta_dsasa: Optional[float] = None,
    rosetta_dg_dsasa: Optional[float] = None,
    mean_interface_pae: Optional[float] = None,
    interface_plddt: Optional[float] = None,
    n_tag: int = 0,
    c_tag: int = 0,
) -> Dict[str, float]:
    """Compute all free PAE/pLDDT-derived SOTA judgement metrics in one call."""
    out: Dict[str, float] = {}
    out.update(compute_ipsae(pae_matrix, target_len, binder_len, n_tag=n_tag, c_tag=c_tag))
    out.update(compute_lis(pae_matrix, target_len, binder_len, n_tag=n_tag, c_tag=c_tag))
    out["boltz_actifptm"] = compute_actifptm(
        pae_matrix, plddt_arr, target_len, binder_len, n_tag=n_tag, c_tag=c_tag
    )

    if mean_interface_pae is not None and interface_plddt is not None:
        out["pDockQ"] = compute_pdockq2(mean_interface_pae, interface_plddt)

    # Overath et al. (2025) #1 combined predictor: ipSAE_min * (dG/dSASA * 100)
    dg_dsasa_val = None
    if rosetta_dg_dsasa is not None and not math.isnan(float(rosetta_dg_dsasa)):
        dg_dsasa_val = float(rosetta_dg_dsasa)
    elif (
        rosetta_dg is not None
        and rosetta_dsasa is not None
        and not math.isnan(float(rosetta_dg))
        and not math.isnan(float(rosetta_dsasa))
        and float(rosetta_dsasa) > 1.0
    ):
        dg_dsasa_val = (float(rosetta_dg) / float(rosetta_dsasa)) * 100.0

    ipsae_min = out.get("boltz_ipsae_min", float("nan"))
    if dg_dsasa_val is not None and not math.isnan(ipsae_min):
        out["ipsae_x_dg_dsasa"] = round(ipsae_min * dg_dsasa_val, 4)
    else:
        out["ipsae_x_dg_dsasa"] = float("nan")

    return out


def compute_ipsae_from_files(
    pae_npz_path: str | Path,
    target_len: int,
    binder_len: int,
    *,
    plddt_npz_path: Optional[str | Path] = None,
    n_tag: int = 0,
    c_tag: int = 0,
) -> Dict[str, float]:
    """Load Boltz-2 pae_*.npz (and optional plddt_*.npz) and compute all PAE SOTA metrics."""
    if np is None:
        return {
            "boltz_ipsae_min": float("nan"),
            "boltz_ipsae_max": float("nan"),
            "boltz_ipsae_t2b": float("nan"),
            "boltz_ipsae_b2t": float("nan"),
            "boltz_ipsae_n_res": 0,
            "boltz_lis": float("nan"),
            "boltz_lis_n_pairs": 0,
            "boltz_actifptm": float("nan"),
            "ipsae_x_dg_dsasa": float("nan"),
        }
    pae_data = np.load(str(pae_npz_path))
    pae_mat = pae_data["pae"] if "pae" in pae_data else pae_data[pae_data.files[0]]
    plddt_arr = None
    if plddt_npz_path is not None and Path(plddt_npz_path).is_file():
        pl_data = np.load(str(plddt_npz_path))
        plddt_arr = pl_data["plddt"] if "plddt" in pl_data else pl_data[pl_data.files[0]]
    return compute_all_pae_metrics(
        pae_mat, plddt_arr, target_len, binder_len, n_tag=n_tag, c_tag=c_tag
    )
