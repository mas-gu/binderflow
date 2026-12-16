# ProteaFlow (formerly `binderflow`)

*Multi-algorithm generative protein binder and small-molecule design coupled to unified cross-tool structure validation, physics scoring, and 6-axis candidate judgement.*

> **Note:** Previously developed under the working name `binderflow` (`github.com/mas-gu/binderflow`); renamed `ProteaFlow` to avoid overlap with unrelated SLURM wrappers.

**Author:** Guillaume Mas

ProteaFlow orchestrates eleven generative AI tools (8 protein binder generators + 3 small-molecule SBDD generators), validates every design through uniform re-prediction and physics scoring, and judges candidates across 6 orthogonal axes with Pareto fronts and Quality-Diversity experimental plate selection — all through a FastAPI web interface or CLI built for research labs and HPC clusters.

🌐 **[Visit the ProteaFlow landing page →](https://mas-gu.github.io/binderflow/)**

## Example of designs against biological relevant targets

<p>
  <img src="docs/binders/pdia6linker_rank0003.png" alt="PDIA6" width="263">
  <img src="docs/binders/rasgap_T398.png" alt="Ras" width="318">
</p>

## Pipeline Overview

### Protein Binder Design

![Binder Pipeline](docs/design/pipeline_overview.png)

### Small Molecule Design

![Molecule Pipeline](docs/design/pipeline_overview_molecules.png)

## Overview

Given a target protein PDB and a binding site, the pipeline:

1. **Generates** binder candidates using up to 8 design tools in parallel
2. **Validates** all designs with ESMFold (fast fold quality filter) and Boltz-2 (uniform cross-tool scoring with site pocket constraint, plus free SOTA PAE metrics `ipSAE_min`, `LIS`, `actifpTM`, and `pDockQ2`)
3. **Scores** interfaces with Rosetta (dG, Sc, H-bonds, buried unsats, packstat, binder-only SAP) and NetSolP solubility
4. **Judges** every design across 6 orthogonal axes (Interface Confidence, Epitope Precision, Fold Stability, Interface Physics, Developability & Sequence Liabilities, Biological Context) with explicit `PASS/WARN/FAIL` gates, non-dominated Pareto fronts, and Quality-Diversity plate selection
5. **Filters** off-site binders, sequence liabilities, and designs predicted to perform poorly
6. **Outputs** ranked structures, `judgement.csv`, `scorecard.json`, `plate_selection.csv`, PyMOL scripts, dashboard plots, and structured PLIP reports

## Design Tools

| Tool | Type | What it generates | Reference |
|------|------|-------------------|-----------|
| [RFdiffusion](https://github.com/RosettaCommons/RFdiffusion) | Backbone diffusion | Backbone + LigandMPNN sequences | Watson et al., Nature 2023 |
| [BoltzGen](https://github.com/HannesStark/boltzgen) | Full-atom diffusion | Full-atom binder structures | Stark et al., 2025 |
| [BindCraft](https://github.com/martinpacesa/BindCraft) | AF2-guided optimization | Iterative sequence design | Pacesa et al., 2024 |
| [BindCraft2](https://github.com/martinpacesa/BindCraft) | AF2/MPNN v2 optimization | High-throughput iterative design | Pacesa et al., 2025 |
| [PXDesign](https://github.com/bytedance/PXDesign) | DiT diffusion + AF2-IG | Backbone + sequence + validation | ByteDance, 2024 |
| [Proteina](https://github.com/NVIDIA-Digital-Bio/proteina/) | Flow-based backbone | Unconditional backbones + ProteinMPNN | NVIDIA, 2024 |
| [Proteina Complexa](https://github.com/NVIDIA-Digital-Bio/proteina-complexa) | Flow-based full-atom | Target-conditioned binder design | NVIDIA, ICLR 2026 |
| [RFdiffusion3](https://github.com/RosettaCommons/foundry) | All-atom diffusion | Full-atom binder + sequence (Foundry) | Baker Lab, 2025 |

## Two Ways to Use

ProteaFlow can be used via the **command line** or the **web interface**. Both run the same underlying pipeline scripts and produce identical outputs.

| | Command Line | Web Interface |
|---|---|---|
| **Best for** | Scripting, automation, batch runs | Interactive exploration, team use |
| **Launch jobs** | `python generate_binders.py ...` | Browser form with drag-drop upload |
| **Monitor** | Terminal output / log files | Live log streaming + progress sidebar |
| **View results** | PyMOL scripts + CSV | Interactive plots, 3D viewer, filters |
| **Rerank** | `python rerank_binders.py ...` | Browser form with presets |
| **CPU Judgement** | `python judge_binders.py ...` | Multi-Axis Judgement tab + Plate CSV/FASTA export |
| **GPU management** | `CUDA_VISIBLE_DEVICES=N` | GPU dashboard + auto-assignment |
| **Multi-user** | N/A | Username login + project organization |

### Screenshots — Web Interface

| | |
|---|---|
| ![Dashboard](docs/screenshots/web_dashboard.png) | ![Launch](docs/screenshots/web_launch.png) |
| Dashboard — GPU status, project cards, job history | Launch — target upload, tool/mode selection |
| ![Monitor](docs/screenshots/web_monitor.png) | ![Rankings](docs/screenshots/web_rankings.png) |
| Monitor — live log streaming, tool progress | Rankings — sortable table with color gradients |
| ![Scatter](docs/screenshots/web_scatter.png) | ![Radar](docs/screenshots/web_radar.png) |
| Scatter — 13 presets, colored by tool | Radar — 8-axis developability profile |
| ![Tools](docs/screenshots/web_tools.png) | ![Detail](docs/screenshots/web_detail.png) |
| Tool comparison — box plots, histograms | Design detail — scores, sequence, 3D viewer |
| ![Rerank](docs/screenshots/web_rerank.png) | ![Rerank Binderflow](docs/screenshots/web_rerank_binderflow.png) |
| Rerank — filter presets, reprediction, multi-run merge | Cross-machine rerank — pull completed jobs from any host |
| ![Monitor — multi-job](docs/screenshots/web_monitor_002.png) | |
| Monitor — multi-job project view | |


### Quick Start — Web Interface

```bash
conda activate boltz
uvicorn web.app:app --host 0.0.0.0 --port 8080
# or use ./run_server.sh
```

Open `http://localhost:8080/`, log in with your name, create a project, and launch a job from the browser.

### Quick Start — Command Line

```bash
conda activate boltz

# Test run (6 tools, ~4h, single GPU)
CUDA_VISIBLE_DEVICES=0 python generate_binders.py \
    --target target.pdb \
    --site "A:11-17,119-124" \
    --length 60-80 \
    --tools rfdiffusion,rfdiffusion3,boltzgen,bindcraft,pxdesign,proteina,proteina_complexa \
    --mode test \
    --ss_bias balanced \
    --max_site_dist 8.0 \
    --reprediction \
    --plip_top 10 \
    --out_dir ./output/
```

CLI results can be viewed in the web interface by registering the output directory, or evaluated via the CPU multi-axis judgement CLI (`python judge_binders.py --results_dir ./output/ --profile minibinder_default`).

## Installation

### Prerequisites

- Linux (tested on Ubuntu 22.04)
- Python >= 3.7
- NVIDIA GPU with >= 20 GB VRAM (RTX 3090, A100, etc.)
- Conda (Miniconda or Anaconda)
- ~200 GB disk space (conda envs + weights)

### 1. Host Environment (boltz)

The pipeline runs from the `boltz` conda environment, which also handles Boltz-2 validation.

```bash
conda create -n boltz python=3.12
conda activate boltz
pip install boltz numpy matplotlib gemmi plip
```

### 2. Design Tools

Each tool runs in its own isolated conda environment. Install each tool following its official instructions:

| Tool | Conda env name | Install guide |
|------|---------------|---------------|
| RFdiffusion | `rfdiffusion` | [GitHub](https://github.com/RosettaCommons/RFdiffusion) |
| LigandMPNN | `mpnn` | [GitHub](https://github.com/dauparas/LigandMPNN) |
| BoltzGen | `boltzgen` (prefix env) | [GitHub](https://github.com/HannesStark/boltzgen) |
| BindCraft | `BindCraft` (capital B, C) | [GitHub](https://github.com/martinpacesa/BindCraft) |
| BindCraft2 | `bindcraft2` | [GitHub](https://github.com/martinpacesa/BindCraft) |
| PXDesign | `pxdesign` | [GitHub](https://github.com/bytedance/PXDesign) |
| Proteina | `proteina_env` (prefix env) | [GitHub](https://github.com/NVIDIA-Digital-Bio/proteina/) |
| Proteina Complexa | UV venv (not conda) | [GitHub](https://github.com/NVIDIA-Digital-Bio/proteina-complexa) |
| RFdiffusion3 | `rfdiffusion3` (via Foundry) | [GitHub](https://github.com/RosettaCommons/foundry) — `pip install "rc-foundry[all]"` |
| ESMFold | `esmfold` | [HuggingFace](https://huggingface.co/facebook/esmfold_v1) |

### 3. Optional Dependencies

| Tool | Conda env | Purpose |
|------|-----------|---------|
| PyRosetta | (in boltz env) | Interface energy scoring (dG) + shape complementarity (Sc). Optional but recommended |
| PLIP | (in boltz env) | Interface contact analysis. `pip install plip` |

### 4. Path Configuration

Set environment variables to point to your tool installations:

```bash
# Workstation: copy config.example.yaml -> config.yaml
# HPC / SLURM clusters (e.g., BlueBEAR GPU): copy or point PROTEAFLOW_CONFIG at configs/cluster_example.yaml
export PROTEAFLOW_CONFIG="$PWD/configs/cluster_example.yaml"   # optional custom YAML path
export PROTEAFLOW_SOFTWARE_DIR="$HOME/data/software"           # legacy BINDER_SOFTWARE_DIR also supported
export PROTEAFLOW_WEIGHTS_DIR="$HOME/data/weights"             # legacy BINDER_WEIGHTS_DIR also supported

# Optional: override individual tool paths
export RFDIFFUSION_DIR="$HOME/data/software/RFdiffusion"
export BINDCRAFT_DIR="$HOME/data/software/BindCraft"
export BOLTZGEN_BIN="$HOME/data/software/envs/boltzgen/bin/boltzgen"
# ... etc (see generate_binders.py constants section for all variables)
```

Default layout expected under `BINDER_SOFTWARE_DIR`:
```
$BINDER_SOFTWARE_DIR/
├── RFdiffusion/
├── LigandMPNN/
├── BindCraft/
├── PXDesign/
├── Proteina/
├── Proteina-Complexa/
│   ├── .venv/           # UV virtual environment
│   └── ckpts/           # Proteina Complexa weights
├── NetSolP-1.0/         # Solubility prediction (ONNX models in PredictionServer/models/)
└── envs/
    ├── boltzgen/        # BoltzGen prefix conda env
    └── proteina_env/    # Proteina prefix conda env
```

Default layout expected under `BINDER_WEIGHTS_DIR`:
```
$BINDER_WEIGHTS_DIR/
├── rfdiffusion/
│   └── Complex_base_ckpt.pt
├── ligandmpnn/
│   └── proteinmpnn_v_48_020.pt
└── proteina/
    └── proteina_v1.1_DFS_200M_tri.ckpt
```

## Usage

### Design Modes

| Mode | Total designs | Full pipeline (1 GPU) | Revalidation only |
|------|--------------|----------------------|-------------------|
| test | ~215 | ~4h | ~30 min |
| standard | ~1,510 | ~37h | ~10.5h |
| production | ~4,270 | ~5 days | ~36h |

Boltz-2 MSA is pre-computed once (~60s). Revalidation skips design generation + ESMFold.

Per-tool breakdown:

| Tool | test | standard | production |
|------|------|----------|------------|
| RFdiffusion | 20 | 200 | 500 |
| RFdiffusion3 (×4 models) | 20 (80) | 100 (400) | 250 (1,000) |
| BoltzGen | 50 | 500 | 2,000 |
| BindCraft (no filters) | 5 | 10 | 20 |
| BindCraft (with filters) | 2 | 4 | 10 |
| PXDesign | 20 | 200 | 500 |
| Proteina | 20 | 200 | 500 |
| Proteina Complexa | 20 | 200 | 500 |

BindCraft count auto-reduces when filters are active (strict filters = slow per design).

### Key Flags

| Flag | Description | Recommended |
|------|-------------|-------------|
| `--site "A:11-17,119-124"` | Binding site (chain:residues) | Required |
| `--ss_bias balanced\|beta\|helix` | Secondary structure bias | `balanced` or `beta` |
| `--reprediction` | Boltz-2 validates ALL designs | Yes for quality |
| `--score_weights 0.4,0.5,0.1` | pLDDT, iPTM, dG weights (default). Recommended: `0.3,0.6,0.1` for higher iPTM weight | Higher iPTM = binding quality |
| `--plip_top 10` | PLIP analysis on top N designs | 10 |
| `--boltz_devices 3` | Multi-GPU for Boltz-2 batch validation | All free GPUs |
| `--bindcraft_filters` | BindCraft internal quality filters. Presets: `no_filters` (default), `relaxed`, `default`, `kras_relaxed`, `peptide`, `peptide_relaxed` | `no_filters` or `relaxed` |
| `--esmfold_plddt_threshold` | Min ESMFold pLDDT for pre-filter (default: 80) | 80 |

### Re-ranking Existing Runs

**Two modes:**
- **Without `--reprediction`** (rank-only): loads cached ESMFold/Boltz-2/Rosetta scores from the original run, re-applies filters and re-ranks. Fast, no GPU needed.
- **With `--reprediction`**: runs fresh ESMFold + Boltz-2 + Rosetta, ignoring cached scores from the original run. Uses only its own `out_dir` cache (rerun to same dir reuses cache; new dir starts clean). GPU required.

```bash
# Re-rank with quality + geometric filters (no re-validation, fast)
python rerank_binders.py \
    --target target.pdb \
    --site "A:11-17,119-124" \
    --results_dir ./output/ \
    --out_dir ./output_reranked/ \
    --rank_only \
    --min_site_interface_fraction 0.5 \
    --no_cys \
    --max_aa_fraction 0.3 \
    --min_sc 0.45 \
    --ss_bias helix \
    --plip_top 10

# Revalidate: batch Boltz-2 on ALL designs (finds hidden good designs)
CUDA_VISIBLE_DEVICES=0 python rerank_binders.py \
    --target target.pdb \
    --site "A:11-17,119-124" \
    --results_dir ./output/ \
    --out_dir ./output_revalidated/ \
    --reprediction \
    --min_site_interface_fraction 0.5 \
    --plip_top 10

# Merge multiple runs
python rerank_binders.py \
    --target target.pdb \
    --site "A:11-17,119-124" \
    --results_dir ./out_balanced,./out_beta \
    --out_dir ./merged/ \
    --rank_only

# Re-run Rosetta scoring only (adds SAP without re-running ESMFold/Boltz-2)
python rerank_binders.py \
    --target target.pdb \
    --site "A:11-17,119-124" \
    --results_dir ./output/ \
    --out_dir ./output_reranked/ \
    --rerun_rosetta \
    --min_site_interface_fraction 0.5
```

### Running Specific Tools

```bash
# Only RFdiffusion + BoltzGen (fastest combination)
CUDA_VISIBLE_DEVICES=0 python generate_binders.py \
    --target target.pdb \
    --site "A:11-17" \
    --tools rfdiffusion,boltzgen \
    --mode test \
    --out_dir ./output/
```

## Filters

Quality filters and geometric filters listed below are available in `rerank_binders.py`. The `generate_binders.py` pipeline applies ESMFold pre-filter, Boltz-2 validation, geometric site metrics, Rosetta scoring, and SS/KE composition automatically.

Filters are applied in this order during ranking. Quality filters run first, geometric site filters last.

### BindCraft Internal Filters

BindCraft can apply its own quality filters during design generation (before pipeline scoring). These are set via `--bindcraft_filters`:

| Preset | iPTM | pLDDT | Sc | RMSD | Best for |
|--------|------|-------|-----|------|----------|
| `no_filters` (default) | — | — | — | — | Let pipeline decide |
| `relaxed` | >= 0.4 | >= 0.75 | >= 0.5 | <= 5.0 | Difficult targets |
| `kras_relaxed` | >= 0.3 | >= 0.65 | >= 0.4 | <= 5.0 | Very difficult sites |
| `default` | >= 0.5 | >= 0.8 | >= 0.6 | <= 3.5 | Easy targets (may stall) |
| `peptide` | >= 0.4 | >= 0.8 | >= 0.55 | <= 2.5 | Peptide binders |
| `peptide_relaxed` | >= 0.4 | >= 0.8 | — | <= 3.5 | Peptide, difficult targets |

**Warning:** `default` filters are strict and may cause BindCraft to stall for hours on difficult targets. Use `relaxed` for most cases or `no_filters` to let the pipeline handle quality gating.

### Quality Filters

| Flag | Default | Description |
|------|---------|-------------|
| `--max_refolding_rmsd` | disabled | Max CA RMSD between ESMFold (binder alone) and Boltz-2 (binder in complex). Removes target-dependent binders that don't fold independently. Default: disabled. Typical: 2.5 A |
| `--no_cys` | off | Exclude designs containing cysteine. Unpaired Cys cause aggregation in E.coli expression |
| `--max_aa_fraction` | disabled | Max fraction of any single amino acid. Catches poly-Ala/poly-Glu hallucinations. Typical: 0.3 |
| `--min_sc` | disabled | Min Rosetta shape complementarity (0-1). Natural interfaces ~0.65, designed aim >0.55. **Skip for beta-biased runs** (beta sheets have intrinsically lower Sc on predicted structures) |
| `--max_interface_ke` | disabled | Max K+E fraction at binder-target interface. Typical: 0.25 |
| `--ss_bias` | balanced | SS composition filter. `helix` removes sheet >0.3, `beta` removes helix >0.4 |

### Confidence Filters

| Flag | Default | Description |
|------|---------|-------------|
| `--filter_site_pae` | disabled | Max Boltz-2 predicted aligned error at site residues. Typical: 10-15 |
| `--filter_interface_pae` | disabled | Max Boltz-2 PAE at interface. Typical: 5-10 |

### Geometric Site Filters (applied last)

These filter for binders that sit on top of the specified binding site. Computed in parallel on multiple CPUs.

| Flag | Default | Description |
|------|---------|-------------|
| `--min_site_interface_fraction` | disabled | **SIF: best standalone filter.** Fraction of binder interface residues that contact site residues (vs non-site target residues). 0.5 = at least half the binder's contact surface is on the site. Typical: 0.5-0.7 |
| `--max_site_centroid_dist` | disabled | Distance (A) from binder interface centroid to site CA centroid. Measures how close the binder center is to the site center. Typical: 10-15 A. Note: doesn't distinguish sides — pair with `--min_site_cos` |
| `--centroid_atoms` | CA | Atoms for site centroid: `CA` (1 per residue, equal weight) or `heavy` (all heavy atoms, biased by sidechain size) |
| `--min_site_cos` | disabled | Cosine of angle between target surface normal and binder approach direction. 0.3 = within 72 degrees, 0.5 = within 60 degrees. When used, adds cone visualization to PyMOL scripts |
| `--max_site_dist` | generate_binders: 15.0; rerank: 0 (disabled) | Contact distance cutoff (A) for counting site residues as "contacted" |
| `--min_site_fraction` | 0 | Min fraction of site residues contacted within max_site_dist. Caution: with <5 site residues, 0.4 is too aggressive |
| `--interface_dist` | 5.0 | Distance cutoff defining binder interface residues (for SIF and centroid). 5.0 = direct contacts, 7.0 = broader footprint |

**Recommended for reranking:**
```bash
# Helix designs (with Sc)
--min_site_interface_fraction 0.5 --no_cys --max_aa_fraction 0.3 --min_sc 0.45 --max_interface_ke 0.25

# Beta designs (without Sc — beta sheets have poor Sc on predicted structures)
--min_site_interface_fraction 0.5 --no_cys --max_aa_fraction 0.3 --max_interface_ke 0.25
```

## Output Structure

```
{out_dir}/
├── rfdiffusion/           Backbone PDBs + FASTA sequences
├── boltzgen/              BoltzGen raw outputs
├── bindcraft/             BindCraft accepted designs
├── pxdesign/              PXDesign outputs (merged with full target)
├── proteina/              Proteina backbones + ProteinMPNN sequences
├── proteina_complexa/     Proteina Complexa outputs
├── validation/
│   ├── esmfold/           ESMFold PDBs + pLDDT scores
│   └── boltz/             Boltz-2 CIFs + confidence + PAE
├── top_designs/           Top N ranked complex structures
│   ├── view_by_chain.pml  PyMOL: colored by tool, site in red sticks (+ cone if --min_site_cos)
│   ├── view_by_iptm.pml   PyMOL: colored by iPTM score
│   ├── ke_analysis.csv    K+E composition per design (rank, scores, KE%, sequence)
│   └── {tool}/            Top 20 per tool + per-tool PML scripts
├── plip_analysis/         PLIP interaction reports
│   ├── rank01_{id}/       H-bonds, salt bridges, hydrophobic, .pse
│   └── PLIP_SUMMARY.txt   Per-design interaction counts
├── rankings.csv           All designs with scores + all filter metrics
└── dashboard.png          6-panel summary plot
```

### rankings.csv Columns

Core scoring columns plus per-filter metrics:

| Column | Description |
|--------|-------------|
| `combined_score` | Weighted score (pLDDT + iPTM + dG - penalties) |
| `boltz_iptm` | Boltz-2 interface predicted TM-score |
| `boltz_ipsae_min` | Dunbrack/Overath minimum directional ipSAE (free CPU SOTA predictor from PAE) |
| `boltz_lis` | Local Interaction Score (mean `1 - PAE/12` over PAE < 12 Å pairs) |
| `boltz_actifptm` | pLDDT-weighted interface active pTM |
| `ipsae_x_dg_dsasa` | Overath et al. (2025) combined predictor (`boltz_ipsae_min × rosetta_dg_dsasa`) |
| `esmfold_plddt` | ESMFold binder pLDDT (0-100) |
| `rosetta_dG` | Rosetta interface binding energy |
| `rosetta_sc` | Rosetta shape complementarity (0-1) |
| `rosetta_sap` | Binder-only surface aggregation propensity (lower = less aggregation-prone) |
| `refolding_rmsd` | CA RMSD: ESMFold binder vs Boltz-2 binder |
| `netsolp_solubility` | NetSolP predicted E.coli solubility (0-1, higher = more soluble) |
| `pDockQ` | PAE-based docking quality (pDockQ2, Zhu 2023) from mean interface PAE + interface pLDDT |
| `liability_score` | Sequence developability cleanliness (0-1; Cys, deamidation, isomerization, N-glycan, poly-charge, hydrophobic runs) |
| `plip_hbonds` / `plip_site_hbonds` | Structured H-bond / salt-bridge / hydrophobic counts parsed from PLIP XML |
| `judgement_score` / `judgement_verdict` | 6-axis conservative composite score & explicit `PASS`/`WARN`/`INCOMPLETE`/`FAIL` verdict |
| `pareto_front` | NSGA-II non-dominated Pareto front rank (`1` = Pareto optimal) |
| `site_interface_fraction` | SIF: binder interface at site / total interface |
| `site_contact_fraction` | Site residues contacted / total site residues |
| `site_centroid_dist_CA` | Binder interface centroid to site CA centroid (A) |
| `site_centroid_dist_heavy` | Same, using all heavy atoms for site centroid |
| `site_cos_angle` | Cosine of binder approach angle vs surface normal |
| `interface_KE_fraction` | K+E fraction at binder-target interface |
| `tool` | Design tool (rfdiffusion, boltzgen, etc.) |
| `binder_length` | Binder sequence length (aa) |
| `tier` | Quality tier (1=top 7.5%, 2=top 25%, 3=rest) (browser-only, computed on load) |

## Scoring

```
combined_score = w_plddt * (pLDDT/100) + w_iptm * iPTM + w_dg * dG_norm - site_pae_penalty
```

Default weights: `0.4, 0.5, 0.1` (pLDDT, iPTM, dG). Recommended: `0.3, 0.6, 0.1` to prioritize binding quality over fold confidence.

With `--reprediction`, all tools are scored by Boltz-2 iPTM for uniform cross-tool comparison. Without it, iPTM-native tools (BindCraft, BoltzGen, PXDesign, Proteina Complexa) use their own iPTM scores.

## Validation Pipeline

```
Design (7 tools) → GPU cleanup between tools (auto-retry on failure)
→ ESMFold filter (pLDDT >= 80) → Boltz-2 batch prediction (pre-computed MSA, fast mode)
→ Geometric site metrics (parallel, 12 CPUs) → Rosetta scoring (dG, Sc, SAP)
→ SS + K/E composition → Ranking → PLIP
```

**Note:** Refolding RMSD and NetSolP solubility predictions run during reranking only (`rerank_binders.py`), not during the initial `generate_binders.py` pipeline.

**GPU cleanup:** Between each tool, orphaned GPU processes are detected and killed. On tool failure, GPU is cleaned and the tool is retried once automatically.

**Batch Boltz-2:** All ESMFold-passing designs are validated in a single Boltz-2 invocation (model loads once). With `--boltz_devices N`, inference is distributed across N free GPUs.

**MSA optimization:** The target sequence MSA is computed once via the ColabFold API (~60s), then reused for all designs. Binder sequences use `msa: "empty"` (de novo sequences have no homologs). This eliminates the MSA bottleneck — preprocessing drops from hours to seconds at any scale.

| Scale | MSA time (API, old) | MSA time (pre-computed, new) | Inference time |
|-------|--------------------|-----------------------------|---------------|
| 40 designs (test) | ~20 min | ~60s | ~20 min |
| 1100 designs (standard) | **~34h** | **~60s** | ~10h |

**Reranking ESMFold skip:** When revalidating existing runs, ESMFold results from the original run are reused. Designs that previously failed ESMFold (pLDDT below threshold) are automatically detected and skipped — no redundant re-testing.

**RFdiffusion hotspot subsampling:** When >6 site residues, auto-subsamples to 5 evenly spaced residues prioritizing charged/aromatic (K, R, D, E, F, W, Y). Only affects RFdiffusion.

**Refolding RMSD:** After Boltz-2 validation, the pipeline computes CA RMSD between ESMFold (binder folded alone) and Boltz-2 (binder in complex) using Kabsch superposition. High RMSD (>2.5 A) indicates the binder only adopts its structure when bound to the target — likely disordered on its own.

## K+E Composition Analysis

High lysine (K) + glutamate (E) content in designed binders correlates with poor binding in experimental validation. The pipeline computes K+E metrics for all designs automatically.

**Metrics added to `rankings.csv`:**
- `binder_KE_fraction` — fraction of K + E residues (0-1)
- `binder_K_count` — number of Lys residues
- `binder_E_count` — number of Glu residues

**Reranking log output** includes per-tool K+E summary:
```
K+E composition by tool (high K+E = poor binding risk):
  boltzgen                mean=18%  max=24%  (n=50)
  bindcraft               mean=42%  max=47%  (n=5)   ** 5 above 25%
  proteina                mean=40%  max=62%  (n=20)  ** 15 above 25%
  rfdiffusion             mean=22%  max=72%  (n=20)  ** 3 above 25%
```

**Guidelines:**
- < 20% K+E: good for binding
- 20-25% K+E: acceptable
- \> 25% K+E: poor binding risk — flag for review

**Per-tool observations:**
- **BoltzGen**: cleanest (16-20% typical)
- **PXDesign**: moderate (12-31%)
- **BindCraft**: high (36-47%) — AF2 optimization favors charged interfaces
- **Proteina + ProteinMPNN**: high (37-62%) — ProteinMPNN over-charges on some targets
- **RFdiffusion + LigandMPNN**: variable (1-72%) — some extreme outliers

A separate `ke_analysis.csv` is generated in `top_designs/` with rank, scores, K/E counts, and full sequences for easy filtering in spreadsheet software.

### Interface vs Surface K+E

Total K+E alone is misleading. What matters is **where** the charged residues are:
- **High surface K+E, low interface K+E** — good (soluble + specific binding)
- **High interface K+E** — bad (non-specific electrostatic binding, false positive iPTM)

The pipeline computes interface composition from Boltz-2 complex structures (5A contact threshold):

| Column | Description |
|--------|-------------|
| `interface_KE_fraction` | K+E at interface residues only |
| `interface_K_count`, `interface_E_count` | Counts at interface |
| `interface_n_residues` | Total binder residues at interface |
| `surface_KE_fraction` | K+E on non-interface (surface) residues |

Reranking log shows per-tool breakdown:
```
K+E composition by tool:
  Tool                      Total KE    Interface KE    Surface KE
  pxdesign                   mean=21%        mean=16%      mean=25%
  boltzgen                   mean=18%        mean=10%      mean=22%
```

## SS Bias

| Mode | Avg helix | Avg sheet | Avg loop | Top tools |
|------|-----------|-----------|----------|-----------|
| balanced | ~80% | ~3% | ~17% | PXDesign, RFdiffusion |
| beta | ~26-35% | ~24-28% | ~40-46% | BoltzGen, Proteina Complexa |
| helix | ~85%+ | ~2% | ~13% | PXDesign, RFdiffusion |

Run both `balanced` and `beta` for structural diversity. Beta mode produces lower scores but different binding modes.

**Note:** Most tools produce helical binders regardless of beta bias. Only BoltzGen (~25% sheet) and Proteina Complexa (~16% sheet) respond meaningfully to beta conditioning.

## Small Molecule Design

Structure-based drug design (SBDD) pipeline for de novo molecule generation and virtual screening, with Uni-Dock GPU docking and unified ranking.

### Molecule Design Tools

| Tool | Method | Speed (100 mols) | Validity | Reference |
|------|--------|-------------------|----------|-----------|
| [PocketFlow](https://github.com/Genentech/PocketFlow) | Autoregressive flow | ~5 min | ~98% | Genentech, 2024 |
| [MolCRAFT](https://github.com/AlgoMole/MolCRAFT) (MolPilot) | Bayesian flow network | ~15 min | ~77% | ICML 2024 |
| [PocketXMol](https://github.com/pengxingang/PocketXMol) | Foundation model + AR refinement | ~12 min | ~94% | Cell 2026 |

### Screenshots — Small Molecule Pipeline

| | |
|---|---|
| ![Mol Launch](docs/screenshots/mol_launch.png) | ![Mol Rankings](docs/screenshots/mol_rankings.png) |
| Launch — target, site, library, pocket-size preview | Rankings — unified table with all tools + library |
| ![Mol Scatter](docs/screenshots/mol_scatter.png) | ![Mol Radar](docs/screenshots/mol_radar.png) |
| Scatter — score distribution by tool | Radar — physicochemical + medicinal chemistry profile |
| ![Mol 3D](docs/screenshots/mol_3d_viewer.png) | ![Mol Dashboard](docs/screenshots/mol_dashboard.png) |
| 3D viewer — pocket + molecule + contacts | Dashboard — score distributions, QED vs Vina |
| ![Mol Dashboard Gen](docs/screenshots/mol_dashboard_gen.png) | ![Mol Radar Gen](docs/screenshots/mol_radar_gen.png) |
| Generation dashboard — per-tool yield + validity | Generation radar — drug-likeness profile across designs |

### Quick Start — Small Molecule Design

```bash
conda activate boltz

# De novo design with all 3 tools + multi-library screening
CUDA_VISIBLE_DEVICES=0 python generate_molecules.py \
    --target target.pdb \
    --site "A:340-355" \
    --tools pocketflow,molcraft,pocketxmol \
    --library drugbank.smi,ppi.smi,zinc_fda.smi \
    --mode test \
    --pocket_dist 8.0 \
    --device cuda:0 \
    --out_dir ./molecules/

# Library-only screening (no de novo tools)
python generate_molecules.py \
    --target target.pdb \
    --site "A:340-355" \
    --library drugbank.smi \
    --pocket_dist 8.0 \
    --out_dir ./screening/

# Re-rank and merge multiple runs
python rerank_molecules.py \
    --target target.pdb \
    --site "A:340-355" \
    --results_dir ./denovo/,./drugbank/,./ppi/ \
    --out_dir ./merged/ \
    --min_qed 0.5 --max_sa 4.0
```

### Molecule Design Modes

| Mode | Per tool | ~Time (3 tools + Uni-Dock) |
|------|----------|---------------------------|
| test | 100 | ~25 min |
| standard | 1000 | ~2-4 h |
| production | 5000 | ~1-2 days |

Mode only affects de novo tool counts. Library screening always docks all molecules.

### Molecule Scoring

```
combined_score = 0.40 * vina_norm + 0.35 * QED + 0.15 * SA_norm + 0.10 * pocket_fit_norm
```

- **Vina norm:** `clip(-vina / 12, 0, 1)` — scores outside [-12, -1] are artifacts (NaN)
- **QED:** Quantitative estimate of drug-likeness (0-1)
- **SA norm:** `1 - (SA - 1) / 9` — lower SA = easier to make
- **Pocket fit norm:** `clip((fit - 0.5) / 0.5, 0, 1)` — fraction of molecule atoms within 4A of pocket

Docking: Uni-Dock GPU in chunks of 25 via `--ligand_index`. Per-chunk CPU Vina fallback if GPU segfaults (isolates problematic molecules). DrugBank: ~80% GPU, ~20% CPU fallback.

### Molecule Properties (Design Detail)

Each molecule in `rankings.csv` includes:

**Physicochemical:** Chemical formula, MW, heavy atoms, rotatable bonds, HBD, HBA, TPSA, molar refractivity, Fsp3, LogP

**Medicinal chemistry:** Lipinski rule (pass/fail), Veber rule (pass/fail), Lipinski violations, RDKit PAINS & Brenk structural alerts (`pains_alert`, `brenk_alert`, `medchem_alerts_count`), QED (druglikeness), SA score (synthesis complexity)

### Molecule Output Structure

```
{out_dir}/
├── pocketflow/        Generated SDFs
├── molcraft/          Generated SDFs + ref_ligand.sdf
├── pocketxmol/        Generated SDFs + task config
├── library/           Screened library SDFs (if --library)
├── pocket/            Extracted pocket PDB + center info
├── scoring/           Docked poses (Uni-Dock or Vina)
├── top_molecules/     Top N SDFs + SMILES + view_molecules.pml
├── rankings.csv       All molecules ranked with scores + properties
└── dashboard.png      Score distribution plots
```

### Compound Libraries

| Library | Compounds | MW range | Use case |
|---------|-----------|----------|----------|
| PPI compounds | 5,000 | 300-500 | Protein-protein interaction inhibitors |
| PPI test set | 500 | 300-500 | Quick testing |
| ZINC fragments | 5,000 | 150-300 | Fragment-based discovery |
| DrugBank Open | 12,309 | varied | Approved drug repurposing |
| ChEMBL 35 | 1.6M | varied | Large-scale screening |

## GPU Notes

- Use `CUDA_VISIBLE_DEVICES=N` to pin GPU. Do **not** combine with `--device cuda:0` — the `--device` flag overrides `CUDA_VISIBLE_DEVICES` and can cause all runs to land on GPU 0.
- The pipeline automatically cleans up orphaned GPU processes between tools and retries on failure.
- For multi-GPU Boltz-2 validation, use `--boltz_devices N`.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PROTEAFLOW_SOFTWARE_DIR` / `BINDER_SOFTWARE_DIR` | `~/data/software` | Base directory for all tool installations |
| `PROTEAFLOW_WEIGHTS_DIR` / `BINDER_WEIGHTS_DIR` | `~/data/weights` | Base directory for model weights |
| `RFDIFFUSION_DIR` | `{SOFTWARE}/RFdiffusion` | RFdiffusion installation |
| `RFDIFFUSION_CKPT` | `{WEIGHTS}/rfdiffusion/Complex_base_ckpt.pt` | RFdiffusion checkpoint |
| `LIGANDMPNN_DIR` | `{SOFTWARE}/LigandMPNN` | LigandMPNN installation |
| `LIGANDMPNN_CKPT` | `{WEIGHTS}/ligandmpnn/proteinmpnn_v_48_020.pt` | LigandMPNN checkpoint |
| `BINDCRAFT_DIR` | `{SOFTWARE}/BindCraft` | BindCraft installation |
| `BOLTZGEN_BIN` | `{SOFTWARE}/envs/boltzgen/bin/boltzgen` | BoltzGen binary |
| `PXDESIGN_DIR` | `{SOFTWARE}/PXDesign` | PXDesign installation |
| `PROTEINA_DIR` | `{SOFTWARE}/Proteina` | Proteina installation |
| `PROTEINA_CKPT` | `{WEIGHTS}/proteina/proteina_v1.1_DFS_200M_tri.ckpt` | Proteina checkpoint |
| `PROTEINA_COMPLEXA_DIR` | `{SOFTWARE}/Proteina-Complexa` | Proteina Complexa installation |
| `PROTEINA_COMPLEXA_VENV` | `{SOFTWARE}/Proteina-Complexa/.venv` | Proteina Complexa UV venv |
| `PROTEINA_PYTHON` | `{SOFTWARE}/envs/proteina_env/bin/python` | Proteina Python binary |
| `RFD3_ENV` | `{SOFTWARE}/envs/rfdiffusion3` | RFdiffusion3 (Foundry) conda env |
| `RFD3_WEIGHTS` | `{WEIGHTS}/foundry` | RFdiffusion3 model weights |

## Conda Environment Summary

| Env name | Tool(s) | Key packages |
|----------|---------|-------------|
| `boltz` | Host + Boltz-2 validation | boltz, numpy, matplotlib, gemmi, plip |
| `rfdiffusion` | RFdiffusion | PyTorch, SE3-Transformers |
| `mpnn` | LigandMPNN + ProteinMPNN | PyTorch |
| `boltzgen` (prefix) | BoltzGen | PyTorch (needs `MKL_THREADING_LAYER=GNU`) |
| `BindCraft` | BindCraft | JAX, AlphaFold2 |
| `bindcraft2` | BindCraft2 | JAX, AlphaFold2 v2 |
| `pxdesign` | PXDesign | PyTorch (needs `LAYERNORM_TYPE=torch`) |
| `proteina_env` (prefix) | Proteina | PyTorch |
| `esmfold` | ESMFold | PyTorch, transformers, esm |
| UV venv | Proteina Complexa | PyTorch, AF2, ESM2 (self-contained) |
| `rfdiffusion3` | RFdiffusion3 (Foundry) | PyTorch, rc-foundry (includes RF3, ProteinMPNN, LigandMPNN) |

## Web Interface

Browser-based interface for the full pipeline lifecycle: launch, monitor, analyze, and rerank.

### Starting the server

```bash
conda activate boltz
uvicorn web.app:app --host 0.0.0.0 --port 8080

# Background mode
nohup uvicorn web.app:app --host 0.0.0.0 --port 8080 > /tmp/proteaflow_server.log 2>&1 &
```

### Features

**Job management:**
- Username login (cookie-based, no password) — tracks who launched what
- Project organization — group jobs by target/campaign, filter by project
- GPU dashboard — real-time memory, temperature, utilization per GPU
- Launch form — drag-drop target upload, tool/mode/SS bias selection, all pipeline flags
- Live monitoring — SSE log streaming, per-tool progress sidebar, elapsed time
- Cancel — kills full process tree (BoltzGen, BindCraft, conda subprocesses)

**Results browser:**
- Rankings table — AG Grid with sortable/filterable columns, dynamic **Column Chooser** exposing all CSV columns, color gradients, pDockQ + tier
- **Multi-Axis Judgement tab** — live 6-axis scorecard (`PASS`/`WARN`/`INCOMPLETE`/`FAIL`), failed-gate badges, Pareto fronts, Quality-Diversity plate preview, click-to-inspect in 3D, and one-click **Export Plate CSV / FASTA**
- Scatter plots — 13 presets + custom axes, colored by tool, click to select design
- Radar chart — 8-axis developability profile (iPTM, Sc, RMSD, pDockQ, KE, SAP, solubility, SIF) with tier/tool/top-10 background modes
- Tool comparison — box plots, histograms, score vs length per tool
- 3D structure viewer — 3Dmol.js with tool-colored binder, gray target, red sticks on binding site residues
- Design detail — 16 score cards, SS composition bars, sequence, PLIP interactions
- Filter sidebar — score thresholds, tool toggles, SS bias — updates all views simultaneously
- Rerank — apply quality + geometric filters, launch from browser

### Architecture

- FastAPI + uvicorn, Jinja2 templates, SQLite (aiosqlite)
- Frontend: Tailwind CSS, AG Grid, Plotly.js, 3Dmol.js (all via CDN, no build step)
- Database stored locally per machine at `/tmp/proteaflow/<hostname>/proteaflow.db`
- Multi-machine support — same codebase on shared storage, independent DBs

## Multi-Axis Judgement CLI (`judge_binders.py`)

Evaluate any completed run across 6 orthogonal validation axes (Interface Confidence, Epitope Precision, Fold Stability, Interface Physics, Developability, and Biological Context — cross-reactivity, ortholog retention & pH selectivity), backfill free SOTA PAE metrics (`ipSAE_min`, `LIS`, `actifpTM`, `pDockQ2`, `ipSAE × dG/dSASA`), scan sequence liabilities, parse PLIP XML interactions, compute non-dominated Pareto fronts, and select a diverse Quality-Diversity experimental plate — all on CPU:

```bash
python judge_binders.py --results_dir ./output/ --profile minibinder_default --plate_size 48
```

This writes `judgement.csv`, `scorecard.json`, and `plate_selection.csv` to `--results_dir`. The same multi-axis scorecard, Pareto fronts, and one-click Plate CSV/FASTA export are also available live in the web results browser (**Multi-Axis Judgement** tab).

*(Note: the legacy PyQt6 `binder_browser` desktop app has been retired in favor of the FastAPI web interface and `proteaflow.judgement`.)*

### Running Unit Tests (CPU-Only, No GPU Required)

```bash
pytest
# or with pure Python stdlib unittest:
python3 -m unittest discover -s tests -v
```

### Developability & Judgement Predictions

| Prediction | Tool | When computed |
|-----------|------|--------------|
| `ipSAE_min`, `LIS`, `actifpTM`, `pDockQ2` | `proteaflow.judgement.pae_metrics` | Automatically during Boltz-2 validation & `judge_binders.py` (CPU) |
| Sequence liabilities (Cys, NG/DG, N-glycan, GRAVY, pI) | `proteaflow.judgement.liabilities` | Automatically during ranking & `judge_binders.py` (CPU) |
| SAP (binder-only aggregation) | Rosetta `InterfaceAnalyzerMover` (`ChainSelector`) | During Rosetta scoring step |
| Solubility | [NetSolP](https://github.com/tvinet/NetSolP-1.0) (ESM-based, ONNX) | During reranking (runs in `esmfold` env) |
| pH selectivity / Cross-reactivity / Ortholog retention | `ph_scoring.py`, `crossreactivity_filter.py`, `ortholog_cofold.py` | Merged via `judge_binders.py --ph_csv / --crossreact_csv / --ortholog_csv` |

NetSolP requires ONNX models downloaded from [DTU](https://services.healthtech.dtu.dk/services/NetSolP-1.0/) and `onnxruntime` + `fair-esm` in the esmfold conda env.

## License

The **proteaflow** pipeline code is released under the MIT License. See [LICENSE](LICENSE).

Each design tool has its own license — you are responsible for complying with them:

| Tool | License | Notes |
|------|---------|-------|
| [RFdiffusion](https://github.com/RosettaCommons/RFdiffusion) | BSD 3-clause | Attribution required |
| [LigandMPNN](https://github.com/dauparas/LigandMPNN) | MIT | Attribution required |
| [BoltzGen](https://github.com/HannesStark/boltzgen) | See repo | Check upstream license |
| [BindCraft](https://github.com/martinpacesa/BindCraft) | MIT | Attribution required |
| [PXDesign](https://github.com/bytedance/PXDesign) | Apache 2.0 | Attribution required |
| [Proteina](https://github.com/NVIDIA-Digital-Bio/proteina/) | NVIDIA Custom | **Non-commercial / research use only** |
| [Proteina Complexa](https://github.com/NVIDIA-Digital-Bio/proteina-complexa) | NVIDIA Custom | **Non-commercial / research use only** |
| [Boltz-2](https://github.com/jwohlwend/boltz) | MIT | Attribution required |
| [RFdiffusion3 / Foundry](https://github.com/RosettaCommons/foundry) | BSD 3-clause | Attribution required |
| [ESMFold](https://github.com/facebookresearch/esmfold) | MIT | Attribution required |

> **Note:** Proteina and Proteina Complexa (NVIDIA) are restricted to non-commercial and research/evaluation use. If you use these tools, ensure your use case complies with NVIDIA's license terms.

## Citation

If you use ProteaFlow in your research, please cite this repository (see [`CITATION.cff`](CITATION.cff)) as well as the individual design and validation tools used in your study.
