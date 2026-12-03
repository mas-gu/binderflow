"""Fast CPU sequence developability & liability scanner for designed protein binders.

Detects canonical biophysical and CMC sequence risks:
  - Unpaired / free cysteines (aggregation & disulfide scrambling in E. coli)
  - Deamidation hotspots (NG, NS, NT)
  - Aspartate isomerization (DG, DS)
  - Oxidation-prone residues (Met, Trp — especially if located at the interface)
  - N-linked glycosylation sequons (N-X-[S/T], X != P)
  - Polybasic ([KR]{4,}) & polyacidic ([DE]{4,}) runs (non-specific stickiness)
  - Exposed hydrophobic stretches ([VILMFWY]{5,})
  - Kyte-Doolittle GRAVY, net charge at pH 7.4, Henderson-Hasselbalch pI, max AA fraction
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Set

# Kyte-Doolittle hydropathy scale
_KD: Dict[str, float] = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# Standard EMBOSS / Bjellqvist pKa values for net-charge / pI estimation
_PKA_NEG = {"D": 3.9, "E": 4.1, "C": 8.5, "Y": 10.1, "CTERM": 3.6}
_PKA_POS = {"K": 10.8, "R": 12.5, "H": 6.5, "NTERM": 8.6}

_RE_DEAMID = re.compile(r"N[GST]")
_RE_ISOMER = re.compile(r"D[GS]")
_RE_NGLYCO = re.compile(r"N[^P][ST]")
_RE_POLYBASIC = re.compile(r"[KR]{4,}")
_RE_POLYACIDIC = re.compile(r"[DE]{4,}")
_RE_HYDRO_RUN = re.compile(r"[VILMFWY]{5,}")


def _net_charge(counts: Counter, ph: float) -> float:
    pos = 1.0 / (1.0 + 10.0 ** (ph - _PKA_POS["NTERM"]))
    for aa in ("K", "R", "H"):
        n = counts.get(aa, 0)
        if n:
            pos += n / (1.0 + 10.0 ** (ph - _PKA_POS[aa]))
    neg = 1.0 / (1.0 + 10.0 ** (_PKA_NEG["CTERM"] - ph))
    for aa in ("D", "E", "C", "Y"):
        n = counts.get(aa, 0)
        if n:
            neg += n / (1.0 + 10.0 ** (_PKA_NEG[aa] - ph))
    return pos - neg


def _estimate_pi(counts: Counter) -> float:
    lo, hi = 1.0, 14.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if _net_charge(counts, mid) > 0:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 2)


def scan_sequence_liabilities(
    sequence: str,
    interface_positions_1based: Optional[Iterable[int]] = None,
) -> Dict[str, Any]:
    """Scan a binder sequence and return quantitative developability & liability features."""
    seq = re.sub(r"[^A-Z]", "", (sequence or "").upper())
    n = len(seq)
    if n == 0:
        return {
            "cys_count": 0,
            "deamidation_count": 0,
            "isomerization_count": 0,
            "nglyco_count": 0,
            "oxidation_mw_count": 0,
            "poly_charge_runs": 0,
            "hydrophobic_runs": 0,
            "max_aa_fraction": float("nan"),
            "gravy": float("nan"),
            "net_charge_ph74": float("nan"),
            "estimated_pi": float("nan"),
            "liability_count": 0,
            "liability_score": float("nan"),
            "liability_flags": "",
        }

    counts = Counter(seq)
    cys = counts.get("C", 0)
    deamid = len(_RE_DEAMID.findall(seq))
    isomer = len(_RE_ISOMER.findall(seq))
    nglyco = len(_RE_NGLYCO.findall(seq))
    poly_basic = len(_RE_POLYBASIC.findall(seq))
    poly_acidic = len(_RE_POLYACIDIC.findall(seq))
    hydro_runs = len(_RE_HYDRO_RUN.findall(seq))

    # Oxidation risk: count M+W; if interface positions provided, only flag interface M+W
    if interface_positions_1based is not None:
        iface_set: Set[int] = set(int(p) for p in interface_positions_1based)
        ox_mw = sum(1 for idx, ch in enumerate(seq, 1) if idx in iface_set and ch in ("M", "W"))
    else:
        ox_mw = counts.get("M", 0) + counts.get("W", 0)

    max_aa_frac = max(counts.values()) / n
    gravy = sum(_KD.get(ch, 0.0) for ch in seq) / n
    net_q = _net_charge(counts, 7.4)
    pi = _estimate_pi(counts)

    flags: List[str] = []
    penalty = 0.0
    if cys > 0:
        flags.append(f"cys({cys})")
        penalty += 0.30 if (cys % 2 == 1) else 0.12
    if deamid > 0:
        flags.append(f"deamid({deamid})")
        penalty += 0.08 * min(deamid, 4)
    if isomer > 0:
        flags.append(f"isomer({isomer})")
        penalty += 0.08 * min(isomer, 4)
    if nglyco > 0:
        flags.append(f"nglyco({nglyco})")
        penalty += 0.12 * min(nglyco, 3)
    if poly_basic > 0:
        flags.append(f"polybasic({poly_basic})")
        penalty += 0.15 * min(poly_basic, 3)
    if poly_acidic > 0:
        flags.append(f"polyacidic({poly_acidic})")
        penalty += 0.10 * min(poly_acidic, 3)
    if hydro_runs > 0:
        flags.append(f"hydrorun({hydro_runs})")
        penalty += 0.15 * min(hydro_runs, 3)
    if max_aa_frac > 0.25:
        flags.append(f"maxAA({max_aa_frac:.2f})")
        penalty += 0.20 * min(1.0, (max_aa_frac - 0.25) / 0.15)
    if abs(net_q) > 10.0:
        flags.append(f"charge({net_q:+.1f})")
        penalty += 0.10

    total_liabilities = cys + deamid + isomer + nglyco + poly_basic + poly_acidic + hydro_runs
    cleanliness = round(max(0.0, 1.0 - penalty), 4)

    return {
        "cys_count": int(cys),
        "deamidation_count": int(deamid),
        "isomerization_count": int(isomer),
        "nglyco_count": int(nglyco),
        "oxidation_mw_count": int(ox_mw),
        "poly_charge_runs": int(poly_basic + poly_acidic),
        "hydrophobic_runs": int(hydro_runs),
        "max_aa_fraction": round(max_aa_frac, 4),
        "gravy": round(gravy, 3),
        "net_charge_ph74": round(net_q, 2),
        "estimated_pi": pi,
        "liability_count": int(total_liabilities),
        "liability_score": cleanliness,
        "liability_flags": ";".join(flags),
    }
