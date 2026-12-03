#!/usr/bin/env python3
"""
One-command reproducibility and verification script for `et-aci-nowcasting`:
  1. Verify SHA-256 checksums of all 5 standalone data archives (`data/data_manifest.json`)
  2. Run all 18 theoretical, accounting, and causality unit tests (`tests/test_etaci_core.py`)
  3. Regenerate all experiment results, 9 LaTeX tables, and 4 figures
     (`experiments/run_all_experiments.py`)
  4. Verify key manuscript numbers against results/manifest, hygiene, and BibTeX bijectivity
     (`code/verify_paper_numbers.py`)
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.abspath(__file__))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest() -> None:
    print("\n=== [1. Standalone Data SHA-256 Verification] ===", flush=True)
    man = json.load(open(os.path.join(ROOT, "data", "data_manifest.json"), encoding="utf-8"))
    for k, info in man["datasets"].items():
        p = os.path.join(ROOT, info["file"])
        assert os.path.exists(p), f"Missing dataset: {info['file']}"
        actual = sha256_file(p)
        assert actual == info["sha256"], f"SHA mismatch on {info['file']}: {actual} != {info['sha256']}"
        print(f"  [OK] {info['file']} ({actual[:16]}...)")


def run_step(cmd: list[str], label: str) -> None:
    print(f"\n=== [{label}] ===", flush=True)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def main() -> None:
    py = sys.executable
    verify_manifest()
    run_step([py, "-B", "tests/test_etaci_core.py"], "2. Core Theoretical & Causality Unit Tests (18 checks)")
    run_step([py, "-B", "experiments/run_all_experiments.py"], "3. Full Experiments, 9 Tables & 4 Figures")
    run_step([py, "-B", "code/verify_paper_numbers.py"], "4. Manuscript Numbers & BibTeX Verification")
    print("\nALL ET-ACI REPRODUCIBILITY & VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
