#!/usr/bin/env python3
"""
Generate results/manifest_sha256.json for the public certificate repository
(nagata-3d-cap-cert, v1.0.0): locks all tracked standalone CPU verifiers,
scripts, configuration specs, locked certificates, manuscript artifacts,
figures, and the 12 binary release assets (.npz / .log) with zero GPU source code.
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO_DIR, "results")

RELEASE_ASSET_FILES = [
    "results/nagata_Re140_exact_shen.npz",
    "results/arb_exact_tables_and_modes.npz",
    "results/sm80_a100_arb_spotcheck.npz",
    "results/sm80_a100_g1_b2.npz",
    "results/sm80_a100_gpu.log",
    "results/sm90_h100_arb_spotcheck.npz",
    "results/sm90_h100_g1_b2.npz",
    "results/sm90_h100_far_tail_bundle.npz",
    "results/sm90_h100_svd256_bundle.npz",
    "results/arb_spotcheck_unified.npz",
    "results/g1_arb_test_unified.npz",
    "results/gpu_run.log",
]

TRACKED_FILES = [
    "configs/verification_spec.json",
    "CITATION.cff",
    "LICENSE",
    "README.md",
    "reproduce.sh",
    "data/nagata_Re140_final.npz",
    "data/nagata_LB_Re140_a05625_b1125.npz",
    "data/nagata_LB_Re136_a05625_b1125.npz",
    "src/prep_exact_nagata_arb.py",
    "src/verify_arb_cpu_nagata.py",
    "src/verify_far_tail_arb_independent.py",
    "src/verify_nagata_branch_id.py",
    "src/find_nagata_equilibrium.py",
    "src/waleffe_continuation_nagata.py",
    "scripts/diff_rerun_vs_locked.py",
    "scripts/make_tables_and_figs.py",
    "scripts/verify_paper_numbers.py",
    "scripts/lock_release_manifest.py",
    "results/arb_precert_constants.json",
    "results/nagata_unified_cert.json",
    "results/sass_audit_unified.json",
    "results/arb_cpu_verification_unified.json",
    "results/certification_verdict.json",
    "results/branch_id_coarse.json",
    "results/sm80_a100_cert.json",
    "results/sm80_a100_sass.json",
    "results/sm80_a100_arb_cpu_verification.json",
    "results/sm90_h100_cert.json",
    "results/sm90_h100_sass.json",
    "results/sm90_h100_arb_cpu_verification.json",
    "results/sm90_h100_arb_far_tail_core256.json",
    "results/verdict_dual_gpu.json",
    "results/sm90_h100_arb_far_tail_full5075.json",
    "results/sm90_h100_arb_far_tail_bundle256.json",
    "results/branch_id_multigrid.json",
    "results/verdict_far_tail_and_branch.json",
    "paper/manuscript.tex",
    "paper/manuscript.bbl",
    "paper/references.bib",
    "paper/tab_summary_bounds.tex",
    "paper/tab_shell_decomposition.tex",
    "paper/tab_arb_verification.tex",
    "paper/abstract_plain.txt",
    "paper/manuscript.pdf",
    "paper/figures/fig1_nagata_hero.pdf",
    "paper/figures/fig1_nagata_hero.png",
    "paper/figures/fig2_spectral_shells.pdf",
    "paper/figures/fig2_spectral_shells.png",
    "paper/figures/fig3_contraction_budget.pdf",
    "paper/figures/fig3_contraction_budget.png",
    "nagata3d_cap_arxiv.tar.gz",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if sys.flags.optimize != 0:
        raise RuntimeError("Refusing to run under Python -O/-OO optimization.")
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", type=str, default=RES_DIR, help="Directory holding the 12 binary release assets.")
    args = ap.parse_args()

    files_map = {}
    for rel in TRACKED_FILES:
        p = os.path.join(REPO_DIR, rel)
        if not os.path.exists(p):
            raise RuntimeError(f"Missing tracked file: {rel}")
        files_map[rel] = sha256_file(p)
    for rel in RELEASE_ASSET_FILES:
        fname = os.path.basename(rel)
        p = os.path.join(args.assets_dir, fname)
        if not os.path.exists(p):
            raise RuntimeError(f"Missing release asset: {p}")
        files_map[rel] = sha256_file(p)

    manifest = {
        "project_id": "nagata-3d-cap-cert",
        "release_tag": "v1.0.0",
        "release_scope": "Public certificate archive & standalone CPU FLINT/Arb verifiers (MIT License; zero GPU source)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(files_map),
        "github_release_assets": RELEASE_ASSET_FILES,
        "files": files_map,
    }
    m_path = os.path.join(RES_DIR, "manifest_sha256.json")
    with open(m_path, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"Wrote {m_path} ({len(files_map)} files locked, incl. {len(RELEASE_ASSET_FILES)} binary assets)")
    print(f"  results/manifest_sha256.json: {sha256_file(m_path)}")


if __name__ == "__main__":
    main()
