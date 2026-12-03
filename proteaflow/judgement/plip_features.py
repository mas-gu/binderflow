"""Structured PLIP XML interaction parser.

Promotes PLIP's rich XML contact records (already written to plip_analysis/)
into quantitative CSV columns so interface chemistry feeds directly into the
Interface Physics judgement axis rather than sitting in unstructured text files.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, Optional, Set


def parse_plip_xml(
    xml_path: str | Path,
    *,
    site_resnums: Optional[Iterable[int]] = None,
    rosetta_dsasa: Optional[float] = None,
) -> Dict[str, float]:
    """Parse a PLIP XML report into structured interaction counts and site-specific densities."""
    p = Path(xml_path)
    empty = {
        "plip_hbonds": float("nan"),
        "plip_saltbridges": float("nan"),
        "plip_hydrophobic": float("nan"),
        "plip_pistack": float("nan"),
        "plip_waterbridges": float("nan"),
        "plip_halogen": float("nan"),
        "plip_site_hbonds": float("nan"),
        "plip_hbond_density": float("nan"),
    }
    if not p.is_file():
        return empty

    try:
        root = ET.parse(str(p)).getroot()
    except Exception:
        return empty

    site_set: Optional[Set[int]] = (
        {int(r) for r in site_resnums} if site_resnums is not None else None
    )

    counts = {
        "plip_hbonds": 0,
        "plip_saltbridges": 0,
        "plip_hydrophobic": 0,
        "plip_pistack": 0,
        "plip_waterbridges": 0,
        "plip_halogen": 0,
        "plip_site_hbonds": 0,
    }

    tag_map = {
        "hydrogen_bond": "plip_hbonds",
        "salt_bridge": "plip_saltbridges",
        "hydrophobic_interaction": "plip_hydrophobic",
        "pi_stack": "plip_pistack",
        "water_bridge": "plip_waterbridges",
        "halogen_bond": "plip_halogen",
    }

    for elem in root.iter():
        key = tag_map.get(elem.tag)
        if key is None:
            continue
        counts[key] += 1
        if elem.tag == "hydrogen_bond" and site_set is not None:
            resnr_el = elem.find("resnr")
            if resnr_el is not None and resnr_el.text:
                try:
                    if int(resnr_el.text.strip()) in site_set:
                        counts["plip_site_hbonds"] += 1
                except ValueError:
                    pass

    out: Dict[str, float] = {k: float(v) for k, v in counts.items()}
    if site_set is None:
        out["plip_site_hbonds"] = float("nan")

    if (
        rosetta_dsasa is not None
        and not math.isnan(float(rosetta_dsasa))
        and float(rosetta_dsasa) > 10.0
    ):
        out["plip_hbond_density"] = round(
            counts["plip_hbonds"] / (float(rosetta_dsasa) / 1000.0), 3
        )
    else:
        out["plip_hbond_density"] = float("nan")

    return out


def find_plip_xml_for_design(plip_dir: str | Path, design_id: str) -> Optional[Path]:
    """Locate the PLIP XML report inside plip_analysis/ for a given design_id."""
    base = Path(plip_dir)
    if not base.is_dir():
        return None
    for sub in sorted(base.iterdir()):
        if not sub.is_dir():
            continue
        if sub.name == design_id or sub.name.endswith(f"_{design_id}"):
            xmls = sorted(sub.glob("*.xml"))
            if xmls:
                return xmls[0]
    return None
