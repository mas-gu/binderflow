"""ProteaFlow Multi-Axis Judgement Engine.

Provides:
  - registry: single source of truth for tools, metrics, axes, and scoring profiles
  - pae_metrics: free CPU SOTA PAE-derived predictors (ipSAE_min, LIS, actifpTM, pDockQ2, ipSAE*dG/dSASA)
  - liabilities: fast sequence developability & liability scanner
  - plip_features: structured PLIP XML contact extractor
  - axes: 6-axis evaluation, explicit PASS/WARN/FAIL/UNMEASURED gates, Pareto fronts, QD plate picker
  - loader: rankings CSV loader with derived judgement metrics (no PyQt6 dependency)
"""

from .registry import (
    ALL_BINDER_TOOLS,
    ALL_MOLECULE_TOOLS,
    AXIS_DEFINITIONS,
    DEFAULT_COLUMNS,
    METRIC_REGISTRY,
    SCATTER_PRESETS,
    SCORE_COLUMNS_HIGHER_BETTER,
    SCORE_COLUMNS_LOWER_BETTER,
    TASK_PROFILES,
    TOOL_COLORS,
    TOOL_PREFIXES,
    export_ui_schema,
    identify_tool,
)
from .pae_metrics import (
    compute_actifptm,
    compute_all_pae_metrics,
    compute_ipsae,
    compute_ipsae_from_files,
    compute_lis,
    compute_pdockq2,
)
from .liabilities import scan_sequence_liabilities
from .plip_features import parse_plip_xml
from .axes import (
    compute_pareto_fronts,
    evaluate_campaign,
    evaluate_design_axes,
    select_qd_plate,
)

__all__ = [
    "ALL_BINDER_TOOLS",
    "ALL_MOLECULE_TOOLS",
    "AXIS_DEFINITIONS",
    "DEFAULT_COLUMNS",
    "METRIC_REGISTRY",
    "SCATTER_PRESETS",
    "SCORE_COLUMNS_HIGHER_BETTER",
    "SCORE_COLUMNS_LOWER_BETTER",
    "TASK_PROFILES",
    "TOOL_COLORS",
    "TOOL_PREFIXES",
    "export_ui_schema",
    "identify_tool",
    "compute_actifptm",
    "compute_all_pae_metrics",
    "compute_ipsae",
    "compute_ipsae_from_files",
    "compute_lis",
    "compute_pdockq2",
    "scan_sequence_liabilities",
    "parse_plip_xml",
    "compute_pareto_fronts",
    "evaluate_campaign",
    "evaluate_design_axes",
    "select_qd_plate",
]
