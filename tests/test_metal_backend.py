#!/usr/bin/env python3
"""Unit tests for Apple Silicon Metal backend (`proteaflow.metal_backend`) and its 6 Hard Rules."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from proteaflow import metal_backend as mb
from proteaflow import structure as st
from proteaflow.judgement import axes as ax
from proteaflow.judgement import registry as reg


MESSY_TARGET_PDB = """\
SEQRES   1 A   12  MET GLY SER SER HIS HIS HIS HIS ALA LYS GLU PHE
ATOM      1  N   ALA A 345       0.000   0.000   0.000  1.00 90.00           N
ATOM      2  CA  ALA A 345       1.458   0.000   0.000  1.00 90.00           C
ATOM      3  C   ALA A 345       2.009   1.420   0.000  1.00 90.00           C
ATOM      4  O   ALA A 345       1.251   2.390   0.000  1.00 90.00           O
ATOM      5  N  ALYS A 346       3.320   1.550   0.000  0.60 88.00           N
ATOM      6  N  BLYS A 346       3.350   1.580   0.050  0.40 88.00           N
ATOM      7  CA  LYS A 346       3.950   2.860   0.000  1.00 88.00           C
ATOM      8  C   LYS A 346       5.460   2.750   0.000  1.00 88.00           C
ATOM      9  O   LYS A 346       6.050   1.670   0.000  1.00 88.00           O
ATOM     10  N   GLU A 347       6.080   3.930   0.000  1.00 92.00           N
ATOM     11  CA  GLU A 347       7.530   4.040   0.000  1.00 92.00           C
ATOM     12  C   GLU A 347       8.140   5.440   0.000  1.00 92.00           C
ATOM     13  O   GLU A 347       7.420   6.440   0.000  1.00 92.00           O
ATOM     14  N   PHE A 348       9.470   5.500   0.000  1.00 85.00           N
ATOM     15  CA  PHE A 348      10.180   6.780   0.000  1.00 85.00           C
ATOM     16  C   PHE A 348      11.690   6.590   0.000  1.00 85.00           C
ATOM     17  O   PHE A 348      12.220   5.480   0.000  1.00 85.00           O
HETATM   18  PG  ATP A 901      20.000  20.000  20.000  1.00 50.00           P
HETATM   19  O   HOH A 999      25.000  25.000  25.000  1.00 30.00           O
END
"""

SYNTHETIC_COMPLEX_PDB = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 92.00           N
ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00 92.00           C
ATOM      3  C   ALA A   1       2.000   1.420   0.000  1.00 92.00           C
ATOM      4  O   ALA A   1       1.250   2.390   0.000  1.00 92.00           O
ATOM      5  N   LYS A   2       3.320   1.550   0.000  1.00 90.00           N
ATOM      6  CA  LYS A   2       3.950   2.860   0.000  1.00 90.00           C
ATOM      7  C   LYS A   2       5.460   2.750   0.000  1.00 90.00           C
ATOM      8  O   LYS A   2       6.050   1.670   0.000  1.00 90.00           O
ATOM      9  N   GLU A   3       6.080   3.930   0.000  1.00 91.00           N
ATOM     10  CA  GLU A   3       7.530   4.040   0.000  1.00 91.00           C
ATOM     11  C   GLU A   3       8.140   5.440   0.000  1.00 91.00           C
ATOM     12  O   GLU A   3       7.420   6.440   0.000  1.00 91.00           O
ATOM     13  N   TRP B   1       1.500   0.000   4.200  1.00 88.00           N
ATOM     14  CA  TRP B   1       2.950   0.000   4.200  1.00 88.00           C
ATOM     15  C   TRP B   1       3.500   1.420   4.200  1.00 88.00           C
ATOM     16  O   TRP B   1       2.750   2.390   4.200  1.00 88.00           O
ATOM     17  N   LEU B   2       4.820   1.550   4.200  1.00 86.00           N
ATOM     18  CA  LEU B   2       5.450   2.860   4.200  1.00 86.00           C
ATOM     19  C   LEU B   2       6.960   2.750   4.200  1.00 86.00           C
ATOM     20  O   LEU B   2       7.550   1.670   4.200  1.00 86.00           O
ATOM     21  N   VAL B   3       7.580   3.930   4.200  1.00 84.00           N
ATOM     22  CA  VAL B   3       9.030   4.040   4.200  1.00 84.00           C
ATOM     23  C   VAL B   3       9.640   5.440   4.200  1.00 84.00           C
ATOM     24  O   VAL B   3       8.920   6.440   4.200  1.00 84.00           O
END
"""


class TestColabFoldMetalHardRules(unittest.TestCase):
    def test_rule1_and_rule2_and_rule3_cf_af3_command_invariants(self):
        # Rule 1: --defaults is mandatory on every model
        for model in ("af3", "boltz2", "protenix2", "intellifold2"):
            cmd = mb.build_cf_af3_cmd(
                "/usr/local/bin/cf-af3",
                model=model,
                job_json="/tmp/job.json",
                out_cif="/tmp/out.cif",
            )
            self.assertIn("--defaults", cmd, f"Missing --defaults for {model}")
            if model == "af3":
                self.assertIn("--accept-model-terms=alphafold3", cmd)

        # Rule 2: --msa-draw=prefix is mandatory on Protenix-2 for single-seq de novo binders
        px2_cmd = mb.build_cf_af3_cmd(
            "/usr/local/bin/cf-af3",
            model="protenix2",
            job_json="/tmp/job.json",
            out_cif="/tmp/out.cif",
            binder_single_seq=True,
        )
        self.assertIn("--msa-draw=prefix", px2_cmd)

        # Rule 3: --batch must ALWAYS be rejected
        with self.assertRaises(ValueError):
            mb.build_cf_af3_cmd(
                "/usr/local/bin/cf-af3",
                model="boltz2",
                job_json="/tmp/job.json",
                out_cif="/tmp/out.cif",
                extra_flags=["--batch=/tmp/jobs.txt"],
            )

    def test_rule4_pocket_vs_unconstrained_separation_and_blind_metrics_meta_axis(self):
        # Pocket-conditioned Boltz-2 job carries explicit pocket constraints + empty binder MSA
        job_pocket = mb.build_af3_complex_job(
            "d01",
            "AKEF",
            "WLV",
            target_a3m=">A\nAKEF\n>hit1\nAKEW\n",
            pocket_indices_1based=[2, 4],
            pocket_max_distance=6.0,
        )
        self.assertEqual(job_pocket["sequences"][1]["protein"]["unpairedMsa"], "")
        self.assertIn("constraints", job_pocket)
        self.assertEqual(
            job_pocket["constraints"][0]["pocket"],
            {"binder": "B", "contacts": [["A", 2], ["A", 4]], "maxDistance": 6.0},
        )

        # Unconstrained blind docking job omits constraints entirely
        job_blind = mb.build_af3_complex_job(
            "d01_blind",
            "AKEF",
            "WLV",
            target_a3m=">A\nAKEF\n",
            pocket_indices_1based=None,
        )
        self.assertNotIn("constraints", job_blind)

        # Every blind metric in METRIC_REGISTRY must be axis="meta" so it NEVER averages into boltz_*
        for col in ("af3_free_iptm", "af3_free_ipsae_min", "af3_free_pose_rmsd",
                    "px2_free_iptm", "px2_free_ipsae_min", "px2_free_pose_rmsd"):
            self.assertEqual(reg.METRIC_REGISTRY[col]["axis"], "meta")

        # Verify evaluate_design_axes gives identical axis_interface_confidence with or without blind fields
        row_base = {
            "design_id": "rfd4p_0001",
            "binder_sequence": "AEAAKEAAKEAAKEAAKEAA",
            "boltz_iptm": 0.85,
            "boltz_ipsae_min": 0.62,
            "boltz_lis": 0.52,
            "pDockQ": 0.55,
            "boltz_site_mean_pae": 5.5,
        }
        row_with_blind = {
            **row_base,
            "af3_free_iptm": 0.20,
            "af3_free_ipsae_min": 0.05,
            "px2_free_iptm": 0.15,
            "px2_free_ipsae_min": 0.02,
        }
        r1 = [dict(row_base)]
        r2 = [dict(row_with_blind)]
        ax.evaluate_campaign(r1)
        ax.evaluate_campaign(r2)
        self.assertEqual(r1[0]["axis_interface_confidence"], r2[0]["axis_interface_confidence"])
        self.assertEqual(r1[0]["judgement_score"], r2[0]["judgement_score"])

    def test_rule6_sanitize_target_for_rfd4p_strips_seqres_tags_waters_ligands_and_verifies_hotspots(self):
        with tempfile.TemporaryDirectory() as td:
            in_pdb = Path(td) / "messy_8cpq_like.pdb"
            out_cif = Path(td) / "sanitized.cif"
            in_pdb.write_text(MESSY_TARGET_PDB, encoding="utf-8")

            san = mb.sanitize_target_for_rfd4p(in_pdb, "A", [346, 348], out_cif)
            self.assertEqual(san.n_residues, 4)
            self.assertEqual(san.sequence, "AKEF")
            self.assertEqual(san.old_to_new, {345: 1, 346: 2, 347: 3, 348: 4})
            self.assertEqual(san.remapped_hotspots, [2, 4])
            self.assertEqual(san.hotspot_identities, {2: "K", 4: "F"})

            # Re-parse written mmCIF via canonical structure parser: 1 chain A, 4 residues 1..4, no ATP/HOH
            cinfo = st.load_chain_info(out_cif)
            self.assertEqual(list(cinfo.keys()), ["A"])
            self.assertEqual(cinfo["A"]["sequence"], "AKEF")
            self.assertEqual(cinfo["A"]["residues"], [1, 2, 3, 4])

            # Check RFD4P spec generation
            spec = mb.build_rfd4p_binder_spec(out_cif, san.n_residues, 65, san.remapped_hotspots)
            self.assertEqual(spec["contig"], "A1-4, /0, b1:65-65P")
            self.assertEqual(spec["conditions"]["C_HOT"]["true"][0]["select"], "sel('A/*/[2,4]/*')")

    def test_parse_cf_af3_complex_metrics_and_holo_protein_iptm(self):
        with tempfile.TemporaryDirectory() as td:
            cif_p = Path(td) / "test_out.cif"
            # Write PDB bytes with .cif or .pdb — parse_structure_atoms auto-detects format from content!
            pdb_p = Path(td) / "test_out.pdb"
            pdb_p.write_text(SYNTHETIC_COMPLEX_PDB, encoding="utf-8")
            conf_p, sum_p = mb._cf_af3_stem_paths(pdb_p)

            # 3 target tokens + 3 binder tokens + 1 ligand token (7x7 PAE)
            pae = [[2.0 if (i < 3) == (j < 3) else 4.0 for j in range(7)] for i in range(7)]
            conf_p.write_text(
                json.dumps({
                    "pae": pae,
                    "token_chain_ids": ["A", "A", "A", "B", "B", "B", "C"],
                    "token_res_ids": [1, 2, 3, 1, 2, 3, 1],
                }),
                encoding="utf-8",
            )
            sum_p.write_text(
                json.dumps({
                    "chain_ids": ["A", "B", "C"],
                    "chain_pair_iptm": [
                        [0.90, 0.88, 0.70],
                        [0.88, 0.85, 0.30],
                        [0.70, 0.30, 0.95],
                    ],
                    "chain_plddt": [91.0, 86.0, 75.0],
                    "iptm": 0.62,  # global diluted by ligand C
                    "ptm": 0.84,
                    "ranking_score": 0.79,
                    "mean_plddt": 88.5,
                    "fraction_disordered": 0.0,
                    "has_clash": 0.0,
                }),
                encoding="utf-8",
            )

            m = mb.parse_cf_af3_complex_metrics(
                pdb_p,
                target_len=3,
                binder_core_len=3,
                site_row_indices_0based=[0, 2],
                has_holo_ligands=True,
            )
            # In holo mode, protein-protein pair ipTM (0.88) overrides ligand-diluted global ipTM (0.62)
            self.assertAlmostEqual(m["iptm"], 0.88, places=3)
            self.assertAlmostEqual(m["protein_iptm"], 0.88, places=3)
            self.assertAlmostEqual(m["binder_plddt"], 86.0, places=1)
            self.assertAlmostEqual(m["mean_interface_pae"], 4.0, places=2)
            self.assertAlmostEqual(m["site_mean_pae"], 4.0, places=2)

    def test_pose_rmsd_when_numpy_available(self):
        if mb.np is None:
            self.skipTest("numpy not installed in bare stdlib python")
        with tempfile.TemporaryDirectory() as td:
            ref_p = Path(td) / "ref.pdb"
            off_p = Path(td) / "off.pdb"
            ref_p.write_text(SYNTHETIC_COMPLEX_PDB, encoding="utf-8")

            # Identical pose -> 0.0 A
            self.assertAlmostEqual(mb.compute_target_anchored_pose_rmsd(ref_p, ref_p), 0.0, places=3)

            # Shift binder Chain B by +15 A in z -> pose RMSD == 15.0 A
            shifted_lines = []
            for ln in SYNTHETIC_COMPLEX_PDB.splitlines():
                if ln.startswith("ATOM") and ln[21] == "B":
                    z = float(ln[46:54]) + 15.0
                    ln = f"{ln[:46]}{z:8.3f}{ln[54:]}"
                shifted_lines.append(ln)
            off_p.write_text("\n".join(shifted_lines) + "\n", encoding="utf-8")
            self.assertAlmostEqual(mb.compute_target_anchored_pose_rmsd(ref_p, off_p), 15.0, places=2)

    def test_registry_recognizes_rfd4p_tool(self):
        self.assertIn("rfd4p", reg.ALL_BINDER_TOOLS)
        self.assertEqual(reg.identify_tool("rfd4p_0012"), "rfd4p")
        self.assertEqual(reg.identify_tool("runA__rfd4p_0003"), "rfd4p")

    def test_collect_rfd4p_designs_handles_nan_bfactors_in_cif(self):
        with tempfile.TemporaryDirectory() as td:
            out_sub = Path(td) / "rfd4p_output"
            out_sub.mkdir(parents=True)
            cif_lines = [
                "data_rfd4p_design",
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
                "_atom_site.auth_seq_id",
                "_atom_site.auth_comp_id",
                "_atom_site.auth_asym_id",
                "_atom_site.auth_atom_id",
                "_atom_site.B_iso_or_equiv",
                "_atom_site.Cartn_x",
                "_atom_site.Cartn_y",
                "_atom_site.Cartn_z",
                "_atom_site.pdbx_PDB_model_num",
            ]
            aid = 0
            for i in range(1, 21):
                aid += 1
                cif_lines.append(f"ATOM {aid} C CA . ALA A 0 {i} {i} ALA A CA 25.0 {float(i):.2f} 0.0 0.0 1")
            for j in range(1, 16):
                aid += 1
                cif_lines.append(f"ATOM {aid} C CA . GLU B 1 {j} {j} GLU B CA nan {float(j):.2f} 4.0 0.0 1")
            (out_sub / "batch00_L15.cif").write_text("\n".join(cif_lines) + "\n", encoding="utf-8")

            designs = mb.collect_rfd4p_designs(td, target_seq="A" * 20, chain_id="A")
            self.assertEqual(len(designs), 1)
            self.assertEqual(designs[0]["design_id"], "rfd4p_0000")
            self.assertEqual(designs[0]["binder_sequence"], "E" * 15)

    def test_audit_regressions_multisample_filter_natural_sort_nan_backfill_and_blind_reload(self):
        # 1. Multi-sample filter rejects all _sample<k> and _seed<s>_sample<k> files
        self.assertTrue(mb.is_cf_af3_primary_cif("rfd4p_0000_abcdef123456.cif"))
        self.assertTrue(mb.is_cf_af3_primary_cif("rfd4p_0000_abcdef123456_af3_free.cif"))
        for sname in (
            "rfd4p_0000_abcdef123456_sample0.cif",
            "rfd4p_0000_abcdef123456_sample4.cif",
            "rfd4p_0000_abcdef123456_seed2_sample3.cif",
            "rfd4p_0000_abcdef123456_af3_free_sample1.cif",
        ):
            self.assertFalse(mb.is_cf_af3_primary_cif(sname), msg=f"Should reject {sname}")

        # 2. Natural sort places _2.cif before _10.cif
        names = ["batch00_L60_10.cif", "batch00_L60_2.cif", "batch00_L60_1.cif"]
        self.assertEqual(
            sorted(names, key=mb.natural_sort_key),
            ["batch00_L60_1.cif", "batch00_L60_2.cif", "batch00_L60_10.cif"],
        )

        # 3. validate_boltz_metal backfills NaN on designs whose esmfold_plddt is NaN
        with tempfile.TemporaryDirectory() as td:
            d_ok = {"design_id": "rfd4p_0000", "binder_sequence": "WLV", "esmfold_plddt": 85.0}
            d_skip = {"design_id": "rfd4p_0001", "binder_sequence": "WLV", "esmfold_plddt": float("nan")}
            mb.validate_boltz_metal([d_ok, d_skip], "AKE", td, dry_run=True)
            self.assertAlmostEqual(d_ok["boltz_iptm"], 0.60, places=2)
            self.assertTrue(math.isnan(d_skip["boltz_iptm"]))
            self.assertTrue(math.isnan(d_skip["boltz_ipsae_min"]))

        # 4. Web API route declares backend, blind_models, blind_top, no_msa_server Form params
        api_jobs_src = (REPO_ROOT / "web" / "routes" / "api_jobs.py").read_text(encoding="utf-8")
        for field in ("backend:", "blind_models:", "blind_top:", "no_msa_server:"):
            self.assertIn(field, api_jobs_src)

        # 5. Reversed-chain reference pose RMSD & load_existing_blind_metal cache reload
        if mb.np is None:
            return
        with tempfile.TemporaryDirectory() as td:
            val_dir = Path(td) / "validation"
            blind_dir = val_dir / "metal_blind"
            blind_dir.mkdir(parents=True)

            # Build reversed-chain reference PDB (Chain A = binder WLV, Chain B = target AKE, like raw BoltzGen)
            rev_lines = []
            for ln in SYNTHETIC_COMPLEX_PDB.splitlines():
                if ln.startswith("ATOM"):
                    old_ch = ln[21]
                    new_ch = "B" if old_ch == "A" else "A"
                    ln = ln[:21] + new_ch + ln[22:]
                rev_lines.append(ln)
            ref_rev_pdb = Path(td) / "ref_reversed.pdb"
            ref_rev_pdb.write_text("\n".join(rev_lines) + "\n", encoding="utf-8")

            mob_std_pdb = Path(td) / "mob_standard.pdb"
            mob_std_pdb.write_text(SYNTHETIC_COMPLEX_PDB, encoding="utf-8")

            # Without sequence hints chains would mismatch, WITH sequence hints RMSD is 0.0 A!
            rmsd_rev = mb.compute_target_anchored_pose_rmsd(
                ref_rev_pdb, mob_std_pdb, target_seq="AKE", binder_seq="WLV"
            )
            self.assertAlmostEqual(rmsd_rev, 0.0, places=3)

            # Write cached blind AF3 + Protenix-2 files (plus decoy _sample1.cif) and test reload
            pae = [[0.8 if (i < 3) == (j < 3) else 1.2 for j in range(6)] for i in range(6)]
            sum_obj = {
                "chain_ids": ["A", "B"],
                "chain_pair_iptm": [[0.92, 0.87], [0.87, 0.89]],
                "chain_plddt": [91.0, 86.0],
                "iptm": 0.87, "ptm": 0.90, "ranking_score": 0.88,
                "mean_plddt": 88.5, "fraction_disordered": 0.0, "has_clash": 0.0,
            }
            for pfx in ("af3_free", "px2_free"):
                cif_f = blind_dir / f"rfd4p_0000_deadbeef1234_{pfx}.cif"
                # Write minimal valid mmCIF matching SYNTHETIC_COMPLEX_PDB coordinates
                cif_body = ["data_test", "loop_",
                            "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol",
                            "_atom_site.label_atom_id", "_atom_site.label_alt_id", "_atom_site.label_comp_id",
                            "_atom_site.label_asym_id", "_atom_site.label_entity_id", "_atom_site.label_seq_id",
                            "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z",
                            "_atom_site.B_iso_or_equiv", "_atom_site.auth_seq_id", "_atom_site.auth_comp_id",
                            "_atom_site.auth_asym_id", "_atom_site.pdbx_PDB_model_num"]
                idx_a = 0
                for ln in SYNTHETIC_COMPLEX_PDB.splitlines():
                    if not ln.startswith("ATOM"):
                        continue
                    idx_a += 1
                    an = ln[12:16].strip()
                    rn = ln[17:20].strip()
                    ch = ln[21].strip()
                    rs = int(ln[22:26])
                    x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
                    bf = float(ln[60:66])
                    ent = 1 if ch == "A" else 2
                    cif_body.append(
                        f"ATOM {idx_a} {an[0]} {an} . {rn} {ch} {ent} {rs} {x:.3f} {y:.3f} {z:.3f} {bf:.2f} {rs} {rn} {ch} 1"
                    )
                cif_f.write_text("\n".join(cif_body) + "\n", encoding="utf-8")
                # Decoy sample1 file with terrible coordinates — must be ignored!
                (blind_dir / f"rfd4p_0000_deadbeef1234_{pfx}_sample1.cif").write_text("CORRUPT", encoding="utf-8")
                cp, sp = mb._cf_af3_stem_paths(cif_f)
                cp.write_text(json.dumps({"pae": pae, "token_chain_ids": ["A", "A", "A", "B", "B", "B"]}), encoding="utf-8")
                sp.write_text(json.dumps(sum_obj), encoding="utf-8")

            design_row = {
                "design_id": "rfd4p_0000",
                "binder_sequence": "WLV",
                "complex_cif": str(ref_rev_pdb),
            }
            n_loaded = mb.load_existing_blind_metal([design_row], val_dir, target_seq="AKE")
            self.assertEqual(n_loaded, 1)
            self.assertTrue(design_row["blind_converged"])
            self.assertEqual(design_row["blind_models_on_epitope"], 2)
            self.assertAlmostEqual(design_row["af3_free_pose_rmsd"], 0.0, places=3)
            self.assertAlmostEqual(design_row["px2_free_pose_rmsd"], 0.0, places=3)


if __name__ == "__main__":
    unittest.main()
