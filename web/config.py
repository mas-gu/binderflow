"""Web app configuration — paths, constants, unified from proteaflow.judgement.registry."""

import os
import sys
from pathlib import Path

# Add repo root to sys.path regardless of checkout directory name
REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from proteaflow.judgement.registry import (
    DEFAULT_COLUMNS,
    MOLECULE_TOOL_COLORS,
    SCATTER_PRESETS,
    SCORE_COLUMNS_HIGHER_BETTER,
    SCORE_COLUMNS_LOWER_BETTER,
    TOOL_COLORS,
    TOOL_PREFIXES,
)

# ---------- paths ----------
PROJECT_ROOT = REPO_DIR.parent
WEB_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"
import socket as _socket
from config_loader import cfg as _cfg

_HOST = _socket.gethostname().split(".")[0]
_SHARED_DIR = Path(_cfg.shared_data_dir)
_SHARED_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR = _SHARED_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
# Scratch dir for in-progress launch-form uploads (pocket preview).
# Each entry is a token-keyed sub-directory holding the staged PDB/CIF.
# Promoted into UPLOADS_DIR on submit; orphans wiped on app startup.
SCRATCH_UPLOADS_DIR = UPLOADS_DIR / "_scratch"
SCRATCH_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = _SHARED_DIR / f"proteaflow_{_HOST}.db"
SHARED_JSON = _SHARED_DIR / "shared.json"
HOSTNAME = _HOST

PIPELINE_SCRIPT = REPO_DIR / "generate_binders.py"
RERANK_SCRIPT = REPO_DIR / "rerank_binders.py"
JUDGE_SCRIPT = REPO_DIR / "judge_binders.py"
OUTPUTS_BASE = Path(_cfg.outputs_dir)

CONDA_ENV = os.environ.get("CONDA_PREFIX", _cfg.conda_env("boltz"))
PYTHON_BIN = sys.executable

from proteaflow import metal_backend as _metal

# ---------- defaults for launch form ----------
_IS_MAC_METAL = (sys.platform == "darwin" and _metal.find_metal_binary("cf-rfd4p") is not None)
DEFAULT_TOOLS = (
    ["rfd4p"]
    if _IS_MAC_METAL
    else ["rfdiffusion", "rfdiffusion3", "boltzgen", "bindcraft", "bindcraft2", "pxdesign", "proteina", "proteina_complexa"]
)
DEFAULT_MODE = "test"
DEFAULT_SS_BIAS = "balanced"
DEFAULT_SCORE_WEIGHTS = "0.3,0.6,0.1"
DEFAULT_LENGTH = "60-80"

MODE_ESTIMATES = {
    "test": "~20 min (Apple Metal)" if _IS_MAC_METAL else "~4 hours (1 GPU)",
    "standard": "~2 hours (Apple Metal)" if _IS_MAC_METAL else "~37 hours (1 GPU)",
    "production": "~6 hours (Apple Metal)" if _IS_MAC_METAL else "~5 days (1 GPU)",
}

TOOL_DESCRIPTIONS = {
    "rfdiffusion": "Backbone diffusion design",
    "rfdiffusion3": "All-atom diffusion design (Foundry)",
    "rfd4p": "RFD4-Proteina — native Apple Silicon Metal all-atom design",
    "boltzgen": "Diffusion-based binder design",
    "bindcraft": "Iterative AF2-based binder design",
    "bindcraft2": "BindCraft2 — AF2 design, modality presets",
    "pxdesign": "DiT diffusion + AF2-IG design",
    "proteina": "Flow-based backbone generation",
    "proteina_complexa": "Target-conditioned full-atom design",
}

# ── Molecule design constants ────────────────────────────────────────────────
MOLECULE_SCRIPT = REPO_DIR / "generate_molecules.py"
# Resolved from config.yaml (web.outputs_mol_dir), never hardcoded — falls back
# to a sibling of outputs_dir so a missing key can't reintroduce a dead mount.
MOLECULE_OUTPUTS_BASE = Path(
    _cfg.web("outputs_mol_dir", str(OUTPUTS_BASE.parent / "outputs_mol"))
)

MOLECULE_TOOLS = ["pocketflow", "molcraft", "pocketxmol"]
MOLECULE_TOOL_DESCRIPTIONS = {
    "pocketflow": "Autoregressive flow-based 3D generation",
    "molcraft":   "Bayesian flow network, ICML 2024 (fast, high validity)",
    "pocketxmol": "Foundation model, Cell 2026 (SOTA, from Pocket2Mol authors)",
}
MOLECULE_MODE_ESTIMATES = {
    "test": "~10 min (1 GPU)",
    "standard": "~2-4 hours (1 GPU)",
    "production": "~1-2 days (1 GPU)",
}
MOLECULE_DEFAULT_TOOLS = ["pocketflow", "molcraft", "pocketxmol"]
MOLECULE_SCORE_WEIGHTS = "0.40,0.35,0.15,0.10"  # Vina, QED, SA, PocketFit
RERANK_MOLECULE_SCRIPT = REPO_DIR / "rerank_molecules.py"

# Available compound libraries — paths resolved from config.yaml (libraries_dir)
# Fallback matters: web() returns "" when the key is absent, and
# config.example.yaml did not list it — so a fresh clone got an empty library
# picker with nothing explaining why.
_lib = _cfg.web("libraries_dir", str(PROJECT_ROOT / "libraries"))
COMPOUND_LIBRARIES = {
    "": "(none — de novo only)",
    f"{_lib}/zinc_fda_approved/zinc_fda_approved.smi": "ZINC FDA Approved (103 drugs)",
    f"{_lib}/drugbank_open/drugbank_open_structures.smi": "DrugBank Open (12,309 compounds)",
    f"{_lib}/ppi_compounds/ppi_compounds_combined.smi": "PPI Compounds (5,001)",
    f"{_lib}/ppi_compounds/ppi_500.smi": "PPI Test Set (500)",
    f"{_lib}/zinc_fragments/zinc_fragments_combined.smi": "ZINC Fragments (5,000)",
}
