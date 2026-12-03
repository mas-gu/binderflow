#!/usr/bin/env python3
"""Comprehensive stdlib unit & regression test suite for ProteaFlow.

Runs with zero third-party dependencies (`python3 -m unittest discover -s tests -v`),
exercising:
  - proteaflow.structure (PDB & mmCIF parsing, digit-prefixed H filter, multi-chain
    site specs, Boltz-2 1-based numbering alignment, chain identity when binder > target,
    interface contacts, clean PDB context manager)
  - proteaflow.judgement.registry (tool identification, UI schema export)
  - proteaflow.judgement.pae_metrics (ipSAE, LIS, actifpTM, pDockQ2, tag slicing,
    ipSAE * dG/dSASA)
  - proteaflow.judgement.liabilities (sequence motifs, GRAVY, pI, charge, composite score)
  - proteaflow.judgement.plip_features (PLIP XML interaction parsing & site H-bond counts)
  - proteaflow.judgement.axes (7-axis evaluation, PASS/WARN/FAIL/UNMEASURED, no upward
    crash boost for unmeasured designs, Pareto fronts, Quality-Diversity plate selection)
  - judge_binders.py end-to-end CLI execution
  - Static regression checks for fixed frontend column names & backend safety invariants
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from proteaflow import structure as st
from proteaflow.judgement import axes as ax
from proteaflow.judgement import liabilities as liab
from proteaflow.judgement import loader as ldr
from proteaflow.judgement import pae_metrics as pm
from proteaflow.judgement import plip_features as plip
from proteaflow.judgement import registry as reg


SAMPLE_PDB = """\
ATOM      1  N   ALA A 380       0.000   0.000   0.000  1.00 90.00           N
ATOM      2  CA  ALA A 380       1.458   0.000   0.000  1.00 90.00           C
ATOM      3 1HB  ALA A 380       1.900   0.900   0.000  1.00 90.00           H
ATOM      4  CA  GLY A 381       5.200   0.000   0.000  1.00 90.00           C
ATOM      5  CA  VAL A 382       9.000   0.000   0.000  1.00 90.00           C
ATOM      6  CA  LEU A 383      12.800   0.000   0.000  1.00 90.00           C
ATOM      7  CA  LYS A 384      16.600   0.000   0.000  1.00 90.00           C
ATOM      8  CA  ASP B  10       0.000   8.000   0.000  1.00 88.00           C
ATOM      9  CA  GLU B  11       3.800   8.000   0.000  1.00 88.00           C
ATOM     10  CA  SER C   1       1.500   3.000   0.000  1.00 92.00           C
ATOM     11  CA  THR C   2       5.200   3.200   0.000  1.00 92.00           C
ATOM     12  CA  ASN C   3       9.000   3.400   0.000  1.00 92.00           C
ATOM     13  CA  GLN C   4      12.800   3.500   0.000  1.00 92.00           C
ATOM     14  CA  PHE C   5      16.500   3.200   0.000  1.00 92.00           C
ATOM     15  CA  TYR C   6      20.300   3.500   0.000  1.00 92.00           C
ATOM     16  CA  TRP C   7      24.100   3.500   0.000  1.00 92.00           C
ATOM     17  CA  ILE C   8      27.900   3.500   0.000  1.00 92.00           C
HETATM   18  ZN  ZN  A 500       2.000  -2.000   0.000  1.00 50.00          ZN
END
"""

SAMPLE_CIF = """\
data_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
ATOM 1 C CA ALA A 1 1.458 0.000 0.000 90.0
ATOM 2 H 2HG ALA A 1 1.900 0.900 0.000 90.0
ATOM 3 C CA GLY A 2 5.200 0.000 0.000 90.0
ATOM 4 C CA VAL A 3 9.000 0.000 0.000 90.0
ATOM 5 C CA LEU A 4 12.800 0.000 0.000 90.0
ATOM 6 C CA LYS A 5 16.600 0.000 0.000 90.0
ATOM 7 C CA SER B 1 16.500 3.200 0.000 92.0
ATOM 8 C CA THR B 2 20.300 3.500 0.000 92.0
ATOM 9 C CA ASN B 3 24.100 3.500 0.000 92.0
ATOM 10 C CA GLN B 4 27.900 3.500 0.000 92.0
ATOM 11 C CA PHE B 5 31.700 3.500 0.000 92.0
ATOM 12 C CA TYR B 6 35.500 3.500 0.000 92.0
#
"""

SAMPLE_PLIP_XML = """\
<?xml version='1.0' encoding='ASCII'?>
<report>
  <bindingsite id="1" has_interactions="True">
    <interactions>
      <hydrophobic_interactions>
        <hydrophobic_interaction id="1"><resnr>381</resnr><restype>GLY</restype><reschain>A</reschain><dist>3.7</dist></hydrophobic_interaction>
        <hydrophobic_interaction id="2"><resnr>382</resnr><restype>VAL</restype><reschain>A</reschain><dist>3.8</dist></hydrophobic_interaction>
      </hydrophobic_interactions>
      <hydrogen_bonds>
        <hydrogen_bond id="1"><resnr>380</resnr><restype>ALA</restype><reschain>A</reschain><dist_h-a>2.1</dist_h-a></hydrogen_bond>
        <hydrogen_bond id="2"><resnr>384</resnr><restype>LYS</restype><reschain>A</reschain><dist_h-a>2.3</dist_h-a></hydrogen_bond>
        <hydrogen_bond id="3"><resnr>390</resnr><restype>ASP</restype><reschain>A</reschain><dist_h-a>2.4</dist_h-a></hydrogen_bond>
      </hydrogen_bonds>
      <salt_bridges>
        <salt_bridge id="1"><resnr>384</resnr><restype>LYS</restype><reschain>A</reschain><dist>3.2</dist></salt_bridge>
      </salt_bridges>
      <pi_stacks>
        <pi_stack id="1"><resnr>382</resnr><restype>VAL</restype><reschain>A</reschain><centdist>4.1</centdist></pi_stack>
      </pi_stacks>
    </interactions>
  </bindingsite>
</report>
"""


class TestStructureModule(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.pdb_path = self.tmp_dir / "complex.pdb"
        self.cif_path = self.tmp_dir / "boltz_renum.cif"
        self.pdb_path.write_text(SAMPLE_PDB)
        self.cif_path.write_text(SAMPLE_CIF)

    def tearDown(self):
        self._tmp.cleanup()

    def test_hydrogen_detection_digit_prefixed(self):
        self.assertTrue(st.is_hydrogen_atom("H", ""))
        self.assertTrue(st.is_hydrogen_atom("1HB", ""))
        self.assertTrue(st.is_hydrogen_atom("2HG1", ""))
        self.assertTrue(st.is_hydrogen_atom("HA", "H"))
        self.assertFalse(st.is_hydrogen_atom("CA", "C"))
        self.assertFalse(st.is_hydrogen_atom("HG", "HG"))  # Mercury element

    def test_pdb_and_cif_parsing_strips_hydrogens(self):
        res_a = st.load_chain_residues(self.pdb_path, "A", heavy_only=True)
        self.assertEqual(sorted(res_a.keys()), [380, 381, 382, 383, 384])
        self.assertNotIn("1HB", res_a[380][1])
        self.assertIn("CA", res_a[380][1])

        res_cif = st.load_chain_residues(self.cif_path, "A", heavy_only=True)
        self.assertEqual(sorted(res_cif.keys()), [1, 2, 3, 4, 5])
        self.assertNotIn("2HG", res_cif[1][1])

    def test_parse_site_spec_variants(self):
        self.assertEqual(st.parse_site_spec("A:380-382,384"), {"A": [380, 381, 382, 384]})
        self.assertEqual(
            st.parse_site_spec("A:380-381+B:10,11"),
            {"A": [380, 381], "B": [10, 11]},
        )
        self.assertEqual(st.parse_site_spec("A380,A384"), {"A": [380, 384]})

    def test_boltz_renumbered_alignment_prevents_false_pass(self):
        # Boltz-2 renumbers chain A to 1..5, while target PDB is 380..384
        res_map = st.align_complex_resnums_to_target(
            "AGVLK", [1, 2, 3, 4, 5],
            "AGVLK", [380, 381, 382, 383, 384],
        )
        self.assertEqual(res_map, {1: 380, 2: 381, 3: 382, 4: 383, 5: 384})

        # Verify binder chain B contacts renumbered residue 5 -> maps to PDB 384!
        t_res = st.load_chain_residues(self.cif_path, "A", heavy_only=True)
        b_res = st.load_chain_residues(self.cif_path, "B", heavy_only=True)
        t_coords = {r: list(atoms.values()) for r, (_, atoms) in t_res.items()}
        b_coords = {r: list(atoms.values()) for r, (_, atoms) in b_res.items()}
        t_hit, b_hit = st.compute_interface_contacts(t_coords, b_coords, cutoff=4.5)
        self.assertEqual(t_hit, {5})
        self.assertEqual(b_hit, {1})
        mapped_hits = {res_map[r] for r in t_hit}
        self.assertIn(384, mapped_hits)

    def test_pick_chains_when_binder_is_longer_than_target(self):
        info = st.load_chain_info(self.cif_path)
        # Chain A has 5 residues ("AGVLK"), Chain B has 6 residues ("STNQFY")
        t_ch, b_ch, method = st.pick_binder_and_target_chains(
            info, binder_sequence="STNQFY", target_sequence="AGVLK",
        )
        self.assertEqual(t_ch, "A")
        self.assertEqual(b_ch, "B")
        self.assertEqual(method, "exact_binder_seq")

    def test_cif_unquoted_prime_atom_does_not_crash(self):
        cif_with_gdp = SAMPLE_CIF.replace(
            "#\n",
            "HETATM 13 C C3' GDP A 501 2.000 2.000 2.000 50.0\n#\n",
        )
        p = self.tmp_dir / "holo_gdp.cif"
        p.write_text(cif_with_gdp)
        res_a = st.load_chain_residues(p, "A", heavy_only=True)
        self.assertEqual(sorted(res_a.keys()), [1, 2, 3, 4, 5])

    def test_to_clean_pdb_cleans_up_temp_file(self):
        with st.to_clean_pdb(self.cif_path, keep_chains=["A", "B"]) as tmp_pdb:
            self.assertTrue(tmp_pdb.exists())
            text = tmp_pdb.read_text()
            self.assertIn("ATOM", text)
            saved_path = tmp_pdb
        self.assertFalse(saved_path.exists())


class TestRegistry(unittest.TestCase):
    def test_identify_tool_all_prefixes(self):
        cases = {
            "rfd_001": "rfdiffusion",
            "rfd3_002": "rfdiffusion3",
            "bg_003": "boltzgen",
            "bc_004": "bindcraft",
            "bc2_005": "bindcraft2",
            "px_006": "pxdesign",
            "prot_007": "proteina",
            "pc_008": "proteina_complexa",
            "pf_009": "pocketflow",
            "mc_010": "molcraft",
            "pxm_011": "pocketxmol",
        }
        for did, expected in cases.items():
            self.assertEqual(reg.identify_tool(did), expected, msg=did)

    def test_ui_schema_is_json_serializable(self):
        schema = reg.export_ui_schema()
        raw = json.dumps(schema)
        self.assertGreater(len(raw), 500)
        self.assertEqual(len(schema["axes"]), 6)
        self.assertIn("minibinder_default", schema["profiles"])
        self.assertIn("boltz_ipsae_min", schema["metrics"])


class TestPAEMetrics(unittest.TestCase):
    def _make_pae(self, target_len: int, binder_len: int, inter_val: float,
                  n_tag: int = 0, c_tag: int = 0, tag_val: float = 25.0):
        total_b = n_tag + binder_len + c_tag
        n = target_len + total_b
        pae = [[inter_val] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if (i < target_len and j < target_len) or (i >= target_len and j >= target_len):
                    pae[i][j] = 1.5
        # Corrupt tag rows/cols with high PAE
        tag_indices = list(range(target_len, target_len + n_tag)) + list(
            range(n - c_tag, n)
        )
        for ti in tag_indices:
            for j in range(n):
                pae[ti][j] = tag_val
                pae[j][ti] = tag_val
        plddt = [92.0] * n
        for ti in tag_indices:
            plddt[ti] = 35.0
        return pae, plddt

    def test_strong_vs_weak_interface_and_tag_slicing(self):
        # 60-res target + 47-res tagged binder (4 N-tag + 40 core + 3 C-tag)
        pae_strong, plddt_strong = self._make_pae(60, 40, inter_val=1.0, n_tag=4, c_tag=3)
        m_strong = pm.compute_all_pae_metrics(
            pae_strong, plddt_strong, target_len=60, binder_len=47,
            rosetta_dg_dsasa=-2.0, mean_interface_pae=2.5, interface_plddt=92.0,
            n_tag=4, c_tag=3,
        )
        self.assertGreater(m_strong["boltz_ipsae_min"], 0.70)
        self.assertGreater(m_strong["boltz_lis"], 0.85)
        self.assertGreater(m_strong["boltz_actifptm"], 0.70)
        self.assertGreater(m_strong["pDockQ"], 0.65)
        self.assertAlmostEqual(
            m_strong["ipsae_x_dg_dsasa"],
            round(m_strong["boltz_ipsae_min"] * -2.0, 4),
            places=3,
        )

        # Without tag trimming, the 7 noisy tag residues (PAE=25) would still not
        # break ipSAE (max over residues), but LIS would drop if tags leaked in;
        # verify tag trimming excludes them cleanly.
        m_untrimmed = pm.compute_all_pae_metrics(
            pae_strong, plddt_strong, target_len=60, binder_len=47,
            n_tag=0, c_tag=0,
        )
        self.assertGreaterEqual(m_strong["boltz_ipsae_min"], m_untrimmed["boltz_ipsae_min"])

        # Weak interface should collapse to near-zero
        pae_weak, plddt_weak = self._make_pae(60, 40, inter_val=22.0)
        m_weak = pm.compute_all_pae_metrics(
            pae_weak, plddt_weak, target_len=60, binder_len=40,
        )
        self.assertLess(m_weak["boltz_ipsae_min"], 0.05)
        self.assertEqual(m_weak["boltz_lis"], 0.0)


class TestLiabilitiesAndPLIP(unittest.TestCase):
    def test_sequence_liabilities_detection(self):
        clean_seq = "AEELKKALEELKKALEELKKALEELKKALEELKKALEELKKALEELKKALEELKK"
        bad_seq = "AACKNGKDGKNATKKKRRRKVVVVVVVMMMWWW"
        r_clean = liab.scan_sequence_liabilities(clean_seq)
        r_bad = liab.scan_sequence_liabilities(bad_seq)

        self.assertEqual(r_clean["cys_count"], 0)
        self.assertEqual(r_clean["nglyco_count"], 0)
        self.assertEqual(r_bad["cys_count"], 1)
        self.assertGreaterEqual(r_bad["deamidation_count"], 1)
        self.assertGreaterEqual(r_bad["isomerization_count"], 1)
        self.assertGreaterEqual(r_bad["nglyco_count"], 1)
        self.assertGreaterEqual(r_bad["poly_charge_runs"], 1)
        self.assertGreaterEqual(r_bad["hydrophobic_runs"], 1)
        # liability_score is 0..1 cleanliness (higher = fewer liabilities)
        self.assertGreater(r_clean["liability_score"], r_bad["liability_score"])
        self.assertTrue(r_bad["liability_flags"])

    def test_plip_xml_parsing(self):
        with tempfile.TemporaryDirectory() as td:
            xml_path = Path(td) / "report.xml"
            xml_path.write_text(SAMPLE_PLIP_XML)
            feats = plip.parse_plip_xml(xml_path, site_resnums={380, 384}, rosetta_dsasa=1500.0)
            self.assertEqual(feats["plip_hbonds"], 3)
            self.assertEqual(feats["plip_saltbridges"], 1)
            self.assertEqual(feats["plip_hydrophobic"], 2)
            self.assertEqual(feats["plip_pistack"], 1)
            self.assertEqual(feats["plip_site_hbonds"], 2)
            self.assertAlmostEqual(feats["plip_hbond_density"], 2.0, places=3)


class TestMultiAxisJudgementAndCLI(unittest.TestCase):
    def _sample_designs(self):
        return [
            {
                "design_id": "bc_001",
                "tool": "bindcraft",
                "binder_sequence": "AEELKKALEELKKALEELKKALEELKKALEELKKALEELKKALEELKK",
                "boltz_iptm": 0.90,
                "boltz_ipsae_min": 0.78,
                "boltz_lis": 0.80,
                "boltz_actifptm": 0.82,
                "boltz_pdockq2": 0.76,
                "boltz_mean_interface_pae": 3.2,
                "refolding_rmsd": 0.9,
                "esmfold_plddt": 0.88,
                "boltz_binder_plddt": 0.92,
                "site_interface_fraction": 0.75,
                "site_centroid_dist_CA": 4.2,
                "site_geometric_pass": True,
                "rosetta_dG": -42.0,
                "rosetta_dg_dsasa": -2.2,
                "rosetta_sc": 0.68,
                "rosetta_dsasa": 1650.0,
                "rosetta_bunsats": 1,
                "rosetta_sap": 28.0,
                "netsolp_solubility": 0.82,
                "interface_KE_fraction": 0.12,
                "binder_helix_frac": 0.70,
                "binder_sheet_frac": 0.05,
                "crossreact_divergent": 0,
                "ortholog_retained_frac": 0.95,
            },
            {
                # Crashed Rosetta / missing energetics & developability:
                # Must NOT outrank bc_001 via weight renormalization!
                "design_id": "px_002",
                "tool": "pxdesign",
                "binder_sequence": "SEELRRALSEELRRALSEELRRALSEELRRALSEELRRALSEELRRAL",
                "boltz_iptm": 0.91,
                "boltz_ipsae_min": 0.79,
                "boltz_lis": 0.81,
                "boltz_mean_interface_pae": 3.1,
                "refolding_rmsd": 0.9,
                "site_interface_fraction": 0.76,
                "site_centroid_dist_CA": 4.0,
                "site_geometric_pass": True,
                # Intentionally missing all Rosetta + NetSolP fields!
            },
            {
                # Off-site binder: high iPTM, fails site_geometric_pass
                "design_id": "bg_003",
                "tool": "boltzgen",
                "binder_sequence": "GTTVTVTVTGGTTVTVTVTGGTTVTVTVTGGTTVTVTVTGGTTVTVTV",
                "boltz_iptm": 0.88,
                "boltz_ipsae_min": 0.75,
                "boltz_mean_interface_pae": 4.0,
                "refolding_rmsd": 1.1,
                "site_interface_fraction": 0.05,
                "site_centroid_dist_CA": 18.5,
                "site_geometric_pass": False,
                "rosetta_dG": -38.0,
                "rosetta_sc": 0.65,
                "rosetta_sap": 30.0,
                "netsolp_score": 0.80,
            },
            {
                # Distinct sequence & tool, strong overall (should make QD plate)
                "design_id": "rfd3_004",
                "tool": "rfdiffusion3",
                "binder_sequence": "DQLVAAFNQDLVAAFNQDLVAAFNQDLVAAFNQDLVAAFNQDLVAAFN",
                "boltz_iptm": 0.86,
                "boltz_ipsae_min": 0.72,
                "boltz_lis": 0.74,
                "boltz_mean_interface_pae": 4.1,
                "refolding_rmsd": 1.2,
                "site_interface_fraction": 0.68,
                "site_centroid_dist_CA": 5.0,
                "site_geometric_pass": True,
                "rosetta_dG": -36.0,
                "rosetta_dg_dsasa": -1.8,
                "rosetta_sc": 0.63,
                "rosetta_dsasa": 1500.0,
                "rosetta_bunsats": 2,
                "rosetta_sap": 32.0,
                "netsolp_solubility": 0.78,
                "crossreact_divergent": 0,
            },
            {
                # Cross-reactive failure (evaluated under cross_reactive profile too)
                "design_id": "pc_005",
                "tool": "proteina_complexa",
                "binder_sequence": "KIVDEALRKIVDEALRKIVDEALRKIVDEALRKIVDEALRKIVDEALR",
                "boltz_iptm": 0.87,
                "boltz_ipsae_min": 0.73,
                "boltz_mean_interface_pae": 3.8,
                "refolding_rmsd": 1.0,
                "site_interface_fraction": 0.70,
                "site_centroid_dist_CA": 4.5,
                "site_geometric_pass": True,
                "rosetta_dG": -40.0,
                "rosetta_sc": 0.66,
                "rosetta_sap": 25.0,
                "netsolp_solubility": 0.85,
                "crossreact_divergent": 3,
            },
        ]

    def test_evaluate_campaign_no_crash_boost_and_verdicts(self):
        designs = self._sample_designs()
        evaluated = ax.evaluate_campaign(designs, profile="minibinder_default")
        by_id = {d["design_id"]: d for d in evaluated}

        # Validated top binder beats crashed-Rosetta peer despite slightly lower iPTM
        self.assertGreater(
            by_id["bc_001"]["judgement_score"],
            by_id["px_002"]["judgement_score"],
        )
        px_card = ax.evaluate_design_axes(by_id["px_002"], profile="minibinder_default")
        self.assertEqual(px_card["axes"]["interface_physics"]["status"], "UNMEASURED")
        self.assertEqual(by_id["bc_001"]["judgement_verdict"], "PASS")
        self.assertEqual(by_id["bg_003"]["judgement_verdict"], "FAIL")
        self.assertEqual(by_id["bc_001"]["pareto_front"], 1)

        # Under cross_reactive profile, pc_005 (3 divergent contacts) MUST FAIL
        cr_eval = ax.evaluate_campaign(self._sample_designs(), profile="cross_reactive")
        cr_by_id = {d["design_id"]: d for d in cr_eval}
        self.assertEqual(cr_by_id["pc_005"]["judgement_verdict"], "FAIL")

        # QD plate selection should skip FAIL designs and include diverse PASS/WARN hits
        # Pass designs (carrying binder_sequence) to verify real diversity & tool balancing
        plate = ax.select_qd_plate(designs, n_select=3, require_no_fail=True)
        plate_ids = {d["design_id"] for d in plate}
        self.assertIn("bc_001", plate_ids)
        self.assertIn("rfd3_004", plate_ids)
        self.assertNotIn("bg_003", plate_ids)

    def test_audit_regressions_csv_bool_nan_liab_json_strict_and_all_fail_plate(self):
        # 1. String "False" from CSV must still trigger off_site FAIL
        d_str_false = {
            "design_id": "bc_str",
            "binder_sequence": "AEELKKALEELKKALEELKKALEELKK",
            "boltz_iptm": 0.90,
            "site_geometric_pass": "False",
        }
        ev = ax.evaluate_design_axes(d_str_false)
        self.assertEqual(ev["axes"]["epitope_precision"]["status"], "FAIL")
        self.assertIn("off_site", ev["axes"]["epitope_precision"]["fails"])

        # 2. Pre-existing NaN liability columns must NOT block liability calculation
        d_nan_liab = {
            "design_id": "bc_cys",
            "binder_sequence": "CCAEELKKCCAEELKKCCAEELKK",
            "boltz_iptm": 0.90,
            "liability_score": float("nan"),
            "cys_count": float("nan"),
        }
        ev_cys = ax.evaluate_design_axes(d_nan_liab, profile="strict_therapeutic")
        self.assertEqual(ev_cys["axes"]["developability"]["status"], "FAIL")
        self.assertGreater(d_nan_liab["cys_count"], 0)

        # 3. Empty/unmeasured design must produce RFC-8259 strict JSON (no NaN)
        ev_empty = ax.evaluate_design_axes({"design_id": "empty_1"})
        self.assertIsNone(ev_empty["judgement_score"])
        json.dumps(ev_empty, allow_nan=False)

        # 4. require_no_fail=True must return [] when ALL designs fail
        all_fail = [d_str_false]
        ax.evaluate_campaign(all_fail)
        self.assertEqual(ax.select_qd_plate(all_fail, n_select=5, require_no_fail=True), [])

        # 5. ph_selective profile must mark unmeasured biological_context as INCOMPLETE
        d_no_ph = self._sample_designs()[0]
        d_no_ph.pop("crossreact_divergent", None)
        d_no_ph.pop("ortholog_retained_frac", None)
        ev_ph = ax.evaluate_design_axes(d_no_ph, profile="ph_selective")
        self.assertEqual(ev_ph["judgement_verdict"], "INCOMPLETE")

    def test_all_task_profiles_run_cleanly(self):
        for profile in reg.TASK_PROFILES:
            out = ax.evaluate_campaign(self._sample_designs(), profile=profile)
            self.assertEqual(len(out), 5, msg=profile)
            for d in out:
                self.assertTrue(math.isfinite(d["judgement_score"]), msg=profile)

    def test_judge_binders_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            # Write rankings.csv
            designs = self._sample_designs()
            fieldnames = sorted({k for d in designs for k in d.keys()})
            with open(run_dir / "rankings.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(designs)

            # Add PLIP XML for bc_001
            plip_dir = run_dir / "plip_analysis" / "rank01_bc_001"
            plip_dir.mkdir(parents=True)
            (plip_dir / "report.xml").write_text(SAMPLE_PLIP_XML)

            # Add optional pH CSV using ph_scoring.py's REAL 'complex' column schema!
            ph_csv = run_dir / "ph.csv"
            with open(ph_csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["complex", "ph_selectivity_kcal", "n_switch_his"])
                w.writeheader()
                w.writerow({"complex": "top_designs/rank01_bc_001.cif", "ph_selectivity_kcal": 2.4, "n_switch_his": 2})

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "judge_binders.py"),
                    "--results_dir", str(run_dir),
                    "--profile", "minibinder_default",
                    "--ph_csv", str(ph_csv),
                    "--plate_size", "3",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
            self.assertTrue((run_dir / "judgement.csv").exists())
            self.assertTrue((run_dir / "scorecard.json").exists())
            self.assertTrue((run_dir / "plate_selection.csv").exists())

            scorecard = json.loads((run_dir / "scorecard.json").read_text())
            self.assertEqual(scorecard["profile"], "minibinder_default")
            self.assertEqual(scorecard["n_designs"], 5)
            self.assertEqual(len(scorecard["scorecards"]), 5)

            plate_rows = ldr.load_rankings_dicts(run_dir / "plate_selection.csv")
            self.assertGreaterEqual(len(plate_rows), 2)

            rows = ldr.load_rankings_dicts(run_dir / "judgement.csv")
            by_id = {r["design_id"]: r for r in rows}
            self.assertEqual(by_id["bc_001"]["plip_hbonds"], 3.0)
            self.assertAlmostEqual(by_id["bc_001"]["ph_selectivity_kcal"], 2.4, places=2)
            self.assertEqual(by_id["bc_001"]["n_switch_his"], 2.0)


class TestStaticRegressionChecks(unittest.TestCase):
    def test_frontend_broken_column_names_removed(self):
        lr = (REPO_ROOT / "web" / "static" / "livererank.js").read_text()
        self.assertNotIn("boltz_iptm_pae", lr)
        self.assertNotIn("interface_ke_frac", lr)
        self.assertIn("boltz_mean_interface_pae", lr)
        self.assertIn("interface_KE_fraction", lr)
        self.assertIn("site_centroid_dist_CA", lr)

    def test_deleted_legacy_files_are_gone(self):
        for rel in [
            "binder_browser",
            "web/static/results_mol.js",
            "web/templates/rerank_mol.html",
            "web/static/app.js",
            "web/templates/partials",
        ]:
            self.assertFalse((REPO_ROOT / rel).exists(), msg=f"Should be removed: {rel}")

    def test_web_config_has_no_pyqt6_stub(self):
        wc = (REPO_ROOT / "web" / "config.py").read_text()
        self.assertNotIn("PyQt6", wc)
        self.assertNotIn("binder_browser", wc)
        self.assertIn("proteaflow.judgement.registry", wc)


if __name__ == "__main__":
    unittest.main()
