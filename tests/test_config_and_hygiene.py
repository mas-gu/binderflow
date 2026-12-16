#!/usr/bin/env python3
"""CPU-only configuration, metadata, and IP-hygiene regression tests for ProteaFlow."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config_loader import ProteaFlowConfig


class TestConfigLoader(unittest.TestCase):
    def test_workstation_config_example_loads(self):
        cfg_path = REPO_ROOT / "config.example.yaml"
        self.assertTrue(cfg_path.exists())
        with mock.patch.dict(os.environ, {}, clear=True):
            cfg = ProteaFlowConfig(config_path=cfg_path)
            self.assertTrue(cfg.tool("rfdiffusion_dir").endswith("/RFdiffusion"))
            self.assertEqual(cfg.conda_run_args("boltz"), ["-n", "boltz"])
            self.assertEqual(cfg.web("libraries_dir"), "./libraries")

    def test_cluster_example_and_env_overrides(self):
        cfg_path = REPO_ROOT / "configs" / "cluster_example.yaml"
        self.assertTrue(cfg_path.exists())
        with mock.patch.dict(os.environ, {}, clear=True):
            cfg = ProteaFlowConfig(config_path=cfg_path)
            self.assertEqual(cfg.software_dir, "/rds/projects/shared_group/proteaflow/software")
            self.assertEqual(
                cfg.tool("rfdiffusion_ckpt"),
                "/rds/projects/shared_group/proteaflow/weights/rfdiffusion/Complex_base_ckpt.pt",
            )
            # Prefix conda env resolves to `-p`
            self.assertEqual(
                cfg.conda_run_args("boltz"),
                ["-p", "/rds/projects/shared_group/proteaflow/software/envs/boltz"],
            )

        # Verify PROTEAFLOW_CONFIG and PROTEAFLOW_SOFTWARE_DIR / PROTEAFLOW_WEIGHTS_DIR overrides
        env_overrides = {
            "PROTEAFLOW_CONFIG": str(cfg_path),
            "PROTEAFLOW_SOFTWARE_DIR": "/scratch/hpc/sw",
            "PROTEAFLOW_WEIGHTS_DIR": "/scratch/hpc/weights",
        }
        with mock.patch.dict(os.environ, env_overrides, clear=True):
            cfg_env = ProteaFlowConfig()
            self.assertEqual(cfg_env.software_dir, "/scratch/hpc/sw")
            self.assertEqual(cfg_env.tool("bindcraft_dir"), "/scratch/hpc/sw/BindCraft")
            self.assertEqual(cfg_env.tool("rfd3_weights"), "/scratch/hpc/weights/foundry")


class TestRepoMetadataAndIPGuardrails(unittest.TestCase):
    def test_readme_naming_bridge_and_metadata_files(self):
        readme = (REPO_ROOT / "README.md").read_text()
        self.assertIn("# ProteaFlow (formerly `binderflow`)", readme)
        self.assertIn("github.com/mas-gu/binderflow", readme)
        self.assertTrue((REPO_ROOT / "LICENSE").exists())
        self.assertTrue((REPO_ROOT / "CITATION.cff").exists())
        self.assertTrue((REPO_ROOT / "pyproject.toml").exists())

        citation = (REPO_ROOT / "CITATION.cff").read_text()
        self.assertIn("ProteaFlow (formerly binderflow)", citation)
        self.assertIn("https://github.com/mas-gu/binderflow", citation)

    def test_no_tracked_proprietary_sequences_or_coordinates(self):
        git_dir = REPO_ROOT / ".git"
        if not git_dir.exists():
            self.skipTest("Not inside a git checkout")
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "ls-files"],
            text=True,
        )
        forbidden_exts = (".pdb", ".cif", ".mmcif", ".fasta", ".fa", ".ckpt", ".pt", ".pth")
        offenders = []
        for rel in out.splitlines():
            low = rel.lower()
            if low.endswith(forbidden_exts) and not low.startswith("examples/reference_structures/"):
                offenders.append(rel)
        self.assertEqual(offenders, [], msg=f"Tracked sequence/coordinate/checkpoint files detected: {offenders}")


if __name__ == "__main__":
    unittest.main()
