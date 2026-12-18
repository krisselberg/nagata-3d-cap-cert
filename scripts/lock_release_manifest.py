#!/usr/bin/env python3
"""
Generate results/manifest_sha256.json for nagata-3d-cap-cert v2.1.0:
locks all tracked open-source CPU C/Python verifier sources, locked
cold-replay verification certificates, manuscript, tables, and figures.
Runs cleanly under both normal Python and python3 -OO.
"""
import hashlib
import json
import os
from datetime import datetime, timezone

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO_DIR, "results")

TRACKED_FILES = [
    "configs/verification_spec.json",
    "CITATION.cff",
    "LICENSE",
    "Makefile",
    "README.md",
    "reproduce.sh",
    "data/nagata_Re140_final.npz",
    "data/nagata_LB_Re140_a05625_b1125.npz",
    "data/nagata_LB_Re136_a05625_b1125.npz",
    "src/rump_blas_cap.c",
    "src/rump_blas_cap.h",
    "src/rump_blas_py.py",
    "src/nagata_prep_arb.py",
    "src/verify_nagata_open_cpu.py",
    "src/audit_core_g0.py",
    "src/verify_nagata_branch_id.py",
    "src/find_nagata_equilibrium.py",
    "src/waleffe_continuation_nagata.py",
    "scripts/diff_rerun_vs_locked.py",
    "scripts/make_tables_and_figs.py",
    "scripts/verify_paper_numbers.py",
    "scripts/lock_release_manifest.py",
    "results/cold_replay_v2/g0_core_audit_x86_64_v2.json",
    "results/cold_replay_v2/nagata_Re140_open_cpu_cold_v2_cert.json",
    "results/cold_replay_v2/nagata_Re140_open_cpu_cold_v2.log",
    "results/cold_replay_v2/remote_sha256.txt",
    "results/cold_replay_v2/local_sha256.txt",
    "results/arb_precert_constants.json",
    "results/branch_id_coarse.json",
    "results/branch_id_multigrid.json",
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
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    files_map = {}
    for rel in TRACKED_FILES:
        p = os.path.join(REPO_DIR, rel)
        if not os.path.exists(p):
            raise RuntimeError(f"Missing tracked file: {rel}")
        files_map[rel] = sha256_file(p)

    manifest = {
        "project_id": "nagata-3d-cap-cert",
        "release_tag": "v2.1.0",
        "release_scope": "Self-contained open-source CPU cold from-source proof verifier, locked certificates, and FoCM manuscript sources (MIT License)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(files_map),
        "files": files_map,
    }
    m_path = os.path.join(RES_DIR, "manifest_sha256.json")
    with open(m_path, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"Wrote {m_path} ({len(files_map)} tracked files locked)")
    print(f"  results/manifest_sha256.json: {sha256_file(m_path)}")


if __name__ == "__main__":
    main()
