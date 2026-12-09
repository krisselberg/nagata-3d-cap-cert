#!/usr/bin/env python3
"""
Deterministic exact binary-rational literal-number, inequality-direction, SHA-256
provenance, closure, public-release policy, and hygiene verifier for
paper/manuscript.tex, tab_*.tex, abstract_plain.txt, README.md, CITATION.cff,
references.bib, reproduce.sh, and (when present) launch_kit.md.

Supports --self-test-mutants (29 planted adversarial mutations covering literal
bounds, outward rounding, exact binary-rational ULP checks, unconditional manifest
completeness, release-asset list integrity, canonical GitHub URL pinning,
transform-degree claims, and provenance/policy invariants) and --assets-dir for
pre-staging verification of binary release assets.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
import re
import sys

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(PAPER_DIR, "results")
TEX_DIR = os.path.join(PAPER_DIR, "paper")

REPO_SCOPE = "public"
CANONICAL_GITHUB_URL = "https://github.com/krisselberg/nagata-3d-cap-cert"

# SHA-256 digests of lowercase alphanumeric tokens prohibited in public release docs
BANNED_TOKEN_SHA256 = {
    "df23d9884b100c8a924b3a577f02b23d52e2744923192b808b80edce78e935f4": "Banned third-party archive host token",
    "09cf980b5ff304ac11b7f6d2c5c263da2a867425798ef5cc5d2ebcf55c4fcd23": "Internal review codename token",
    "94a168d2da574b00ec6c787377278465271cf2b97e68af076fc3eee87eba8664": "Internal tooling token",
    "d746ddf25226222a0d75cf9626df013d283d46cba3c2f10d854e0cf98781306d": "Internal workflow token",
    "7053a7fcbb2e71d45198bcc6ef6e660dfdcb0911424ab55ac0ba89523a886caa": "Internal workflow spec token",
    "bb4402d9610155c96945fa3217fc69c12cc7d15f43f80c8afb9e7a34a84bef93": "Internal scratch phase token",
}

EXPECTED_RELEASE_ASSETS = [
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


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_latex_fraction(s):
    """Parse LaTeX or plain scientific/decimal number string to an exact Fraction."""
    s = s.strip().replace("{,}", "").replace(",", "").replace("\\,", "").replace(" ", "")
    m = re.match(r"^([+-]?\d+(?:\.\d+)?)\s*\\times\s*10\^\{([+-]?\d+)\}$", s)
    if m:
        base = Fraction(m.group(1))
        exp = int(m.group(2))
        return base * (Fraction(10) ** exp) if exp >= 0 else base / (Fraction(10) ** (-exp))
    m2 = re.match(r"^([+-]?\d+(?:\.\d+)?)[eE]([+-]?\d+)$", s)
    if m2:
        base = Fraction(m2.group(1))
        exp = int(m2.group(2))
        return base * (Fraction(10) ** exp) if exp >= 0 else base / (Fraction(10) ** (-exp))
    return Fraction(s)


def run_audit(overrides=None, skip_sha_for_overrides=False, assets_dir=None):
    """Run full audit. Returns (ok: bool, errors: list[str])."""
    if sys.flags.optimize != 0:
        raise RuntimeError("Refusing to run verifier under Python -O/-OO optimization.")
    overrides = overrides or {}
    errors = []

    def has_file(rel):
        return (rel in overrides) or os.path.exists(os.path.join(PAPER_DIR, rel))

    def read_text(rel):
        if rel in overrides:
            return overrides[rel]
        with open(os.path.join(PAPER_DIR, rel)) as f:
            return f.read()

    def load_json(rel):
        return json.loads(read_text(rel))

    # 1. Load locked JSON certificates and verify SHA-256 manifest (including all .npz/.log assets & figures)
    manifest_doc = load_json("results/manifest_sha256.json")
    dual_gpu_verdict = load_json("results/verdict_dual_gpu.json")
    far_tail_verdict = load_json("results/verdict_far_tail_and_branch.json")
    cert = load_json("results/sm80_a100_cert.json")
    cert_h100 = load_json("results/sm90_h100_cert.json")
    precert = load_json("results/arb_precert_constants.json")
    arb_v = load_json("results/sm80_a100_arb_cpu_verification.json")
    arb_v_h100 = load_json("results/sm90_h100_arb_cpu_verification.json")
    sass = load_json("results/sm80_a100_sass.json")
    sass_h100 = load_json("results/sm90_h100_sass.json")
    f1_full = load_json("results/sm90_h100_arb_far_tail_full5075.json")
    f1_b256 = load_json("results/sm90_h100_arb_far_tail_bundle256.json")
    f3_branch = load_json("results/branch_id_multigrid.json")

    if not dual_gpu_verdict.get("all_gates_pass"):
        errors.append("verdict_dual_gpu.json: all_gates_pass is not True")
    if not far_tail_verdict.get("all_gates_pass"):
        errors.append("verdict_far_tail_and_branch.json: all_gates_pass is not True")
    f3_verdict_block = far_tail_verdict.get("gates", {}).get("F3_real_fine_grid_fold_continuation", {})
    if "certified_branch" in f3_verdict_block:
        errors.append("verdict_far_tail_and_branch.json still uses stale key 'certified_branch'")
    if f3_verdict_block.get("numerical_branch_identification") != "LOWER_BRANCH":
        errors.append("verdict_far_tail_and_branch.json missing numerical_branch_identification == LOWER_BRANCH")
    if not arb_v.get("ALL_ARB_CHECKS_PASS") or not arb_v_h100.get("ALL_ARB_CHECKS_PASS"):
        errors.append("Dual-GPU Arb CPU verification is not PASS on both sm_80 and sm_90")

    # Far-tail audit checks
    if not f1_full.get("F1_PASS") or f1_full.get("total_violations", 1) != 0:
        errors.append("Full independent CPU Arb far-tail verification is not PASS with 0 violations")
    if not (
        f1_full.get("exact_theorem_upper_bound") is True
        and f1_full.get("strict_cap_sq_lb_certainly_le") is True
        and f1_full.get("never_skip_rem_hi") is True
        and f1_full.get("core_ids_verified_from_spec") is True
    ):
        errors.append("Full far-tail JSON missing mandatory upper-bound / strict cap_sq_lb / spec flags")
    if f1_full.get("core_modes_checked", 0) != 5075:
        errors.append(f"F1 full core_modes_checked={f1_full.get('core_modes_checked')} != 5075")
    if f1_full.get("svd_cheb_Ac_rows_covered", 0) != 256 or f1_full.get("svd_cheb_Wccol_rows_covered", 0) != 256:
        errors.append("F1 full SVD rows covered != 256 A_c + 256 W_c_col^T")
    jac_c = f1_full.get("jacobian_slices_from_scratch_counts", {})
    if jac_c.get("L_col_c", 0) < 256 or jac_c.get("L_ext_c", 0) < 256:
        errors.append(f"F1(b) from-scratch Jacobian counts below 256: {jac_c}")

    # F3 numerical continuation record checks (frozen historical JSON keeps its key)
    if f3_branch.get("certified_branch") != "LOWER_BRANCH":
        errors.append("F3 branch_id is not LOWER_BRANCH")
    re_c = f3_branch.get("Re_SN_box_coarse_Kx3Kz4Ny16", 0.0)
    re_f = f3_branch.get("Re_SN_box_fine_Kx5Kz6Ny20", 0.0)
    if abs(re_f - re_c) < 1e-4:
        errors.append(f"F3 copied-field regression: fine fold {re_f} == coarse fold {re_c}")

    if sass.get("unexplained_DFMA_count", 1) != 0 or sass_h100.get("unexplained_DFMA_count", 1) != 0:
        errors.append("A2 SASS audit has nonzero unexplained DFMA")

    # Manifest check: verify count == len(files), unconditional lane-specific required entries, and exact release asset list
    manifest = manifest_doc.get("files", {})
    if not manifest:
        errors.append("results/manifest_sha256.json has empty files map")
    if manifest_doc.get("file_count") != len(manifest):
        errors.append(
            f"results/manifest_sha256.json file_count={manifest_doc.get('file_count')} != len(files)={len(manifest)}"
        )
    release_assets_raw = manifest_doc.get("github_release_assets")
    if (
        not isinstance(release_assets_raw, list)
        or len(release_assets_raw) != len(EXPECTED_RELEASE_ASSETS)
        or len(set(release_assets_raw)) != len(EXPECTED_RELEASE_ASSETS)
        or set(release_assets_raw) != set(EXPECTED_RELEASE_ASSETS)
    ):
        errors.append(
            f"results/manifest_sha256.json github_release_assets must match the exact {len(EXPECTED_RELEASE_ASSETS)} expected release assets"
        )
    release_asset_set = set(EXPECTED_RELEASE_ASSETS)
    required_manifest_files = [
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
    ] + list(EXPECTED_RELEASE_ASSETS)
    if REPO_SCOPE != "public":
        errors.append(f"Invalid REPO_SCOPE for public release checker: {REPO_SCOPE!r}")
    required_manifest_files.append("scripts/lock_release_manifest.py")
    for req_m in required_manifest_files:
        if req_m not in manifest:
            errors.append(f"Missing required tracked/asset file in manifest_sha256.json: {req_m}")
    for rel, expected_sha in manifest.items():
        if rel in overrides:
            if skip_sha_for_overrides:
                continue
            actual_sha = hashlib.sha256(overrides[rel].encode()).hexdigest()
        else:
            p_abs = os.path.join(PAPER_DIR, rel)
            if not os.path.exists(p_abs) and assets_dir and (
                rel in release_asset_set or (rel.startswith("results/") and rel.endswith((".npz", ".log")))
            ):
                cand = os.path.join(assets_dir, os.path.basename(rel))
                if os.path.exists(cand):
                    p_abs = cand
            if not os.path.exists(p_abs):
                errors.append(f"Missing manifest file on disk: {rel}")
                continue
            actual_sha = sha256_file(p_abs)
        if actual_sha != expected_sha:
            errors.append(f"SHA-256 mismatch for {rel}: expected {expected_sha[:12]} got {actual_sha[:12]}")

    co = cert["coercivity"]
    rp = cert["radii_polynomial"]
    co_h = cert_h100["coercivity"]
    g1 = arb_v["G1_arb_verification"]
    g3 = arb_v["G3_arb_verification"]
    b2 = g1["b2_expanded_kernels"]

    manuscript = read_text("paper/manuscript.tex")
    tab1 = read_text("paper/tab_summary_bounds.tex")
    tab2 = read_text("paper/tab_shell_decomposition.tex")
    tab3 = read_text("paper/tab_arb_verification.tex")
    abs_plain = read_text("paper/abstract_plain.txt")
    bib = read_text("paper/references.bib")
    readme = read_text("README.md")
    cff = read_text("CITATION.cff")
    repro = read_text("reproduce.sh")
    launch = read_text("launch_kit.md") if has_file("launch_kit.md") else None

    # 2. Hygiene, Release Policy, & Banned-Term Checks
    all_docs = [
        ("manuscript.tex", manuscript),
        ("tab_summary_bounds.tex", tab1),
        ("tab_shell_decomposition.tex", tab2),
        ("tab_arb_verification.tex", tab3),
        ("abstract_plain.txt", abs_plain),
        ("README.md", readme),
        ("CITATION.cff", cff),
        ("reproduce.sh", repro),
    ]
    if launch is not None:
        all_docs.append(("launch_kit.md", launch))

    banned_global = [
        (r"\.\./[^/\s\"']*-cap-lab", "Internal parent lab path reference"),
        (r"SYNTHETIC_INTERNAL_MARKER", "Prohibited synthetic internal marker"),
        (r"noncommercial-only license", "Banned noncommercial license phrase"),
        (r"standard mathematical optimization software practice", "Banned justification phrase"),
        (r"five common rounded significant digits", "Inaccurate 5-sig-fig parity claim (actual is 4)"),
        (r"agrees within \$?2\.1\\?,?\\mathrm\{ppm\}\$? across all shell norms", "Inaccurate 2.1 ppm shell-table claim"),
        (r"residual degrees\s*\$?\\le\s*53\$?", "Inaccurate quadratic residual degree claim (reaches 106)"),
        (r"two-sided", "Overclaim phrase 'two-sided'"),
        (r"converging from", "Branch overclaim 'converging from'"),
        (r"\bdefinitively\b", "Branch overclaim 'definitively'"),
        (r"self-contained", "Overclaim phrase 'self-contained'"),
        (r"192\$?-node|104\$?-node", "Quadrature order/node error ('192-node'/'104-node')"),
        (r"48/48\$?\s+point-input", "Incorrect mutant population label '48/48 point-input'"),
        (r"5\.113\s*\\times\s*10\^\{-12\}|5\.113e-12", "Inward-rounded raw Cholesky bound '5.113e-12'"),
        (r"6\.7\s*\\times\s*10\^\{-118\}", "Inward-rounded alias bound '6.7e-118'"),
        (r"Wait:", "Internal scratch comment 'Wait:'"),
    ]
    for name, txt in all_docs:
        for tok in set(re.findall(r"[a-z0-9]+", txt.lower())):
            digest = hashlib.sha256(tok.encode()).hexdigest()
            if digest in BANNED_TOKEN_SHA256:
                errors.append(f"{BANNED_TOKEN_SHA256[digest]} found in {name}")
        for pat, desc in banned_global:
            if re.search(pat, txt, re.I):
                errors.append(f"{desc} found in {name}")
        if name != "reproduce.sh" and re.search(r"\b(?:Gate\s+G[0-9]|Stage\s+[0-9]|T3|T5)\b", txt):
            errors.append(f"Internal lab jargon found in {name}")
        if name.endswith(".tex") and re.search(r"(?<!\\)(?<!\{)(?<!n)!", txt):
            errors.append(f"Prose exclamation mark found in {name}")
        if name == "manuscript.tex" and re.search(r"(?<!at least )(?<!\\ge )\$266\$-bit", txt):
            errors.append(f"Unqualified exact '$266$-bit' found in {name} (must be 'at least $266$-bit' or '$\\ge 266$-bit')")
        if name in ("manuscript.tex", "tab_summary_bounds.tex", "tab_arb_verification.tex", "abstract_plain.txt"):
            if re.search(r"end-to-end", txt, re.I):
                errors.append(f"A1 banned phrase 'end-to-end' found in {name}")
            if re.search(r"separated from all two-dimensional fields", txt, re.I):
                errors.append(f"A5 #1 regression 'separated from all two-dimensional fields' found in {name}")
        if name in ("manuscript.tex", "tab_arb_verification.tex", "abstract_plain.txt", "README.md", "launch_kit.md"):
            if re.search(r"complete two-sided|full two-sided|bit-exact R1 parity", txt, re.I):
                errors.append(f"Banned far-tail overclaim found in {name}")

    # Pin exact canonical GitHub repository URL across all four public-facing files and reject any non-canonical owner
    for doc_name, doc_txt in all_docs:
        for m_gh in re.finditer(r"https?://github\.com/([^/\s\"'`]+)/nagata-3d-cap-cert", doc_txt, re.I):
            if m_gh.group(1) != "krisselberg":
                errors.append(f"Non-canonical GitHub owner '{m_gh.group(1)}' found in {doc_name} (must be 'krisselberg')")
    for url_doc_name, url_doc_txt in [
        ("manuscript.tex", manuscript),
        ("README.md", readme),
        ("CITATION.cff", cff),
        ("reproduce.sh", repro),
    ]:
        if CANONICAL_GITHUB_URL not in url_doc_txt:
            errors.append(f"Missing canonical repository URL '{CANONICAL_GITHUB_URL}' in {url_doc_name}")

    # Verify container hostname redaction in far-tail JSONs (reject any 12-hex container ID)
    for host_lbl, host_val in [("sm90_h100_arb_far_tail_full5075.json", f1_full.get("host")), ("sm90_h100_arb_far_tail_bundle256.json", f1_b256.get("host"))]:
        if isinstance(host_val, str) and re.fullmatch(r"[0-9a-f]{12}", host_val):
            errors.append(f"Unredacted 12-hex container hostname found in {host_lbl}")

    # Verify distinct stored Cholesky symbol \widehat{D}_{\mathrm{chol}} and separated branch script classification
    if "\\widehat{D}_{\\mathrm{chol}}" not in manuscript or "\\widehat{D}_{\\mathrm{chol}}" not in tab2:
        errors.append("Stored rounded Cholesky symbol \\widehat{D}_{\\mathrm{chol}} missing from manuscript.tex or tab_shell_decomposition.tex")
    if re.search(r"FLINT/Arb[^.]*verify\\_nagata\\_\\allowbreak\\texttt\{branch\\_id\.py\}|verify_far_tail_[^)]*verify_nagata_", manuscript):
        errors.append("verify_nagata_branch_id.py must not be grouped inside the FLINT/Arb verifier list in manuscript.tex")

    # Mandatory disclosures
    if "separate read-only H100 re-run" not in manuscript or "not distributed" not in manuscript:
        errors.append("H100 re-run / undistributed full bundle disclosure missing from manuscript.tex")
    if "10^{-20}" not in manuscript or "signed Fourier-mode records" not in manuscript or "98.05" not in manuscript:
        errors.append("Precision disclosures missing from manuscript.tex (CPU energy > 1e-20 / 543 signed Fourier-mode records / 98.05%)")
    if "5.114 \\times 10^{-12}" not in manuscript or "5.114 \\times 10^{-12}" not in tab2:
        errors.append("Common outward raw Cholesky defect <= 5.114e-12 missing from manuscript.tex or tab_shell_decomposition.tex")
    if "0.041992" not in manuscript or "0.402620" not in manuscript:
        errors.append("Strict-3D two-pair lower bounds (0.041992, 0.402620) missing from manuscript.tex")
    if "0.041992" not in abs_plain or "0.402620" not in abs_plain:
        errors.append("Strict-3D two-pair lower bounds missing from abstract_plain.txt")
    if "40/40$ original combined" not in manuscript or "8/8$ original batched-GEMM" not in manuscript:
        errors.append("Exact executable mutant breakdown (40/40 original combined, 8/8 original RO batched-GEMM) missing from manuscript.tex")
    if "28/32" not in manuscript or "56/64" not in manuscript or "106/128" not in manuscript:
        errors.append("Exact residual product/Nyquist degree pairs (28/32, 56/64, 106/128) missing from manuscript.tex")

    # Strictly verify outward-rounded H100 re-run max diff upper bound against exact binary-rational JSON value
    r1_max_diff_f = Fraction.from_float(float(f1_full["reference_parity"]["max_core_256_abs_diff"]))
    for lbl_d, txt_d, pat_d in [
        ("manuscript.tex H100 re-run diff", manuscript, r"by at most \$([0-9.]+\s*\\times\s*10\^\{-22\})\$"),
        ("tab_arb_verification.tex H100 re-run diff", tab3, r"differing by \$\\le\s*([0-9.]+\s*\\times\s*10\^\{-22\})\$"),
        ("README.md H100 re-run diff", readme, r"at most `([0-9.]+e-22)`"),
    ]:
        m_d = re.search(pat_d, txt_d)
        if not m_d:
            errors.append(f"Missing outward-rounded H100 re-run diff bound in {lbl_d}")
        else:
            val_d = parse_latex_fraction(m_d.group(1))
            if val_d < r1_max_diff_f:
                errors.append(f"Invalid downward-rounded H100 re-run diff in {lbl_d}: printed {float(val_d):.4e} < exact {float(r1_max_diff_f):.6e}")

    # Strictly verify outward-rounded margin intervals against exact binary-rational JSON extrema (full core, 256-mode bundle, SVD)
    def check_interval(text, label, pattern, exact_min, exact_max):
        m_iv = re.search(pattern, text)
        if not m_iv:
            errors.append(f"Missing outward-rounded margin interval for {label}")
            return
        lo_f = parse_latex_fraction(m_iv.group(1))
        hi_f = parse_latex_fraction(m_iv.group(2))
        ex_min_f = Fraction.from_float(float(exact_min))
        ex_max_f = Fraction.from_float(float(exact_max))
        if lo_f > ex_min_f or hi_f < ex_max_f:
            errors.append(
                f"Invalid inward-rounded margin interval for {label}: "
                f"[{float(lo_f):.4e}, {float(hi_f):.4e}] does not contain [{float(ex_min_f):.6e}, {float(ex_max_f):.6e}]"
            )

    check_interval(
        manuscript,
        "manuscript.tex full-core margin",
        r"in \$\[([0-9.]+\s*\\times\s*10\^\{-13\}),\\,\s*([0-9.]+\s*\\times\s*10\^\{-8\})\]\$ on core modes",
        f1_full["min_rel_margin_gpu_over_cpu_up"],
        f1_full["max_rel_margin_gpu_over_cpu_up"],
    )
    check_interval(
        manuscript,
        "manuscript.tex 256-mode bundle margin",
        r"\(\$\[([0-9.]+\s*\\times\s*10\^\{-13\}),\\,\s*([0-9.]+\s*\\times\s*10\^\{-8\})\]\$ on the \$256\$-mode release bundle\)",
        f1_b256["min_rel_margin_gpu_over_cpu_up"],
        f1_b256["max_rel_margin_gpu_over_cpu_up"],
    )
    check_interval(
        readme,
        "README.md 256-mode bundle margin",
        r"`\[([0-9.]+e-13),\s*([0-9.]+e-8)\]` core release bundle",
        f1_b256["min_rel_margin_gpu_over_cpu_up"],
        f1_b256["max_rel_margin_gpu_over_cpu_up"],
    )
    check_interval(
        manuscript,
        "manuscript.tex SVD margin",
        r"and \$\[([0-9.]+\s*\\times\s*10\^\{-10\}),\\,\s*([0-9.]+\s*\\times\s*10\^\{-5\})\]\$ on SVD records",
        f1_full["svd_min_rel_margin_over_cpu_up"],
        f1_full["svd_max_rel_margin_over_cpu_up"],
    )
    if re.search(r"up to\s*\$?9\.55", manuscript, re.I):
        errors.append("False upper bound 'up to 9.55e-10' found in manuscript.tex")

    # 3. Abstract length check (<= 1,830 target, <= 1,920 arXiv limit)
    if len(abs_plain.strip()) > 1830:
        errors.append(f"abstract_plain.txt exceeds 1830 chars ({len(abs_plain.strip())})")

    # 4. Exact binary-rational literal-number & inequality-direction checks (ZERO inward slack!)
    num_pat = r"([+-]?\d+(?:\.\d+)?(?:\s*\\times\s*10\^\{[+-]?\d+\})?)"

    def check_bound(text, label, pattern, exact_val, direction, rel_tol=2e-3):
        matches = list(re.finditer(pattern, text))
        if not matches:
            errors.append(f"Missing expected literal for {label}")
            return
        exact_frac = Fraction.from_float(float(exact_val))
        for m in matches:
            val_frac = parse_latex_fraction(m.group(1))
            if direction == "le" and val_frac < exact_frac:
                errors.append(f"Invalid inward upper bound {label}: printed {m.group(1)} < exact binary64 {exact_val!r}")
            elif direction == "ge" and val_frac > exact_frac:
                errors.append(f"Invalid inward lower bound {label}: printed {m.group(1)} > exact binary64 {exact_val!r}")
            val_fl = float(val_frac)
            denom = max(abs(float(exact_val)), 1e-30)
            if abs(val_fl - float(exact_val)) / denom > rel_tol:
                errors.append(f"Numeric drift {label}: printed {val_fl} vs exact {exact_val} (rel={abs(val_fl-float(exact_val))/denom:.2e})")

    # Table 1 literal-number & strict exact-rational outward-rounding checks
    check_bound(tab1, "Tab1 ||F||", r"\\\|F\(\\bar\{u\}\)\\\|\_\{V\^\*\}\$\s*&\s*\$\\le\s*" + num_pat, rp["res_Vstar_hi"], "le", 5e-4)
    check_bound(tab1, "Tab1 S_max", r"S_\{\\max\}\(U_0\)\$\s*&\s*\$\\le\s*" + num_pat, co["S_max_hi"], "le", 5e-5)
    check_bound(tab1, "Tab1 alpha_col", r"\\alpha_\{\\mathrm\{col\}\}\$\s*&\s*\$\\ge\s*" + num_pat, co["alpha_col_lo"], "ge", 5e-5)
    check_bound(tab1, "Tab1 alpha_inf", r"\\alpha_\\infty\$\s*&\s*\$\\ge\s*" + num_pat, co["alpha_inf_lo"], "ge", 5e-5)
    check_bound(tab1, "Tab1 mu_col", r"\\mu_\{\\mathrm\{col\}\}\$\s*&\s*\$\\ge\s*" + num_pat, co["mu_col_cert"], "ge", 5e-5)
    check_bound(tab1, "Tab1 lam_Q3", r"\\lambda_\{\\min\}\(Q_3\)\$\s*&\s*\$\\ge\s*" + num_pat, co["lam_Q3_lo"], "ge", 5e-6)
    if "0.0484848" not in tab1:
        errors.append("F5: Tab1 must display lam_min(Q_3) >= 0.0484848")
    if "0.0484848" not in manuscript:
        errors.append("F5: manuscript.tex must display lam_min(Q_3) >= 0.0484848")
    check_bound(tab1, "Tab1 ||W||", r"\\\|W\\\|_V\$\s*&\s*\$\\le\s*" + num_pat, co["norm_W_hi"], "le", 5e-5)
    check_bound(tab1, "Tab1 K0 (sm_80)", r"\\\|\(L\^\{\(0\)\}\)\^\{-1\}\\\|_\{[^}]+\}\s*\\le\s*K_0\$\s*&\s*\$\\le\s*" + num_pat, co["K0_hi"], "le", 5e-5)
    check_bound(tab1, "Tab1 K0 (sm_90)", r"\\texttt\{sm\\_90\}:\s*\$\\le\s*" + num_pat, co_h["K0_hi"], "le", 5e-5)
    check_bound(tab1, "Tab1 eps_dL", r"\\varepsilon_\{\\Delta L\}\$\s*&\s*\$\\le\s*" + num_pat, rp["eps_dL_hi"], "le", 5e-4)
    check_bound(tab1, "Tab1 C4^2", r"C_4\^2\$\s*&\s*\$\\le\s*" + num_pat, rp["C4_sq_hi"], "le", 5e-5)
    check_bound(tab1, "Tab1 Y0", r"Y_0\$\s*&\s*\$\\le\s*" + num_pat, rp["Y0_hi"], "le", 5e-4)
    check_bound(tab1, "Tab1 Z1", r"Z_1\$\s*&\s*\$\\le\s*" + num_pat, rp["Z1_hi"], "le", 5e-4)
    check_bound(tab1, "Tab1 Z2", r"Z_2\$\s*&\s*\$\\le\s*" + num_pat, rp["Z2_hi"], "le", 5e-4)
    check_bound(tab1, "Tab1 disc", r"\\Delta\$\s*&\s*\$\\ge\s*" + num_pat, rp["disc_lo"], "ge", 5e-4)
    check_bound(tab1, "Tab1 r*", r"r\^\*\$\s*&\s*\$" + num_pat, rp["r_star"], "eq", 5e-4)
    check_bound(tab1, "Tab1 p(r*)", r"p\(r\^\*\)\s*\\le\s*" + num_pat, rp["p_hi"], "le", 5e-4)
    check_bound(tab1, "Tab1 Z1+Z2*r*", r"Z_1 \+ Z_2 r\^\*\$\s*&\s*\$\\le\s*" + num_pat, rp["contraction_hi"], "le", 5e-4)
    check_bound(tab1, "Tab1 u_V/r*", r"\\\|\\bar\{u\}\\\|_V / r\^\*\$\s*&\s*\$\\ge\s*" + num_pat, rp["ratio_u_over_rstar"], "ge", 2e-3)
    check_bound(tab1, "Tab1 dux/r*", r"\\\|\\partial_x \\bar\{u\}\\\|_\{L\^2_\\mu\} / r\^\*\$\s*&\s*\$\\ge\s*" + num_pat, rp["ratio_dux_over_rstar"], "ge", 2e-3)

    # Table 2 literal-number checks
    check_bound(tab2, "Tab2 eps_Ecc", r"\\\|I_c - A_c L_\{cc\}\\\|_F \\le\s*" + num_pat, co["eps_Ecc"], "le", 2e-3)
    check_bound(tab2, "Tab2 eps_Roff", r"\\\|R_\{\\mathrm\{off\}\}\\\|_F \\le\s*" + num_pat, co["eps_Roff"], "le", 2e-3)
    check_bound(tab2, "Tab2 eps_chol", r"\\varepsilon_\{\\mathrm\{chol\}\} \\le\s*" + num_pat, co["eps_chol"], "le", 2e-3)
    check_bound(tab2, "Tab2 d1_ext", r"\\\|L_\{\\mathrm\{ext\},c\}\\\|_2 \\le\s*" + num_pat, co["d1_ext"], "le", 5e-5)
    check_bound(tab2, "Tab2 d1_far", r"d_1\^\{\\mathrm\{far\}\} \\le\s*" + num_pat, co["d1_far"], "le", 5e-5)
    check_bound(tab2, "Tab2 d1_inf", r"Total tail \$d_1\^\\infty\$[^&]+&[^&]+&\s*\$\\le\s*" + num_pat, co["d1_inf"], "le", 5e-5)
    check_bound(tab2, "Tab2 d2_c_inf", r"Core-tail \$d_\{2,c\}\^\\infty\$[^&]+&[^&]+&\s*\$\\le\s*" + num_pat, co["d2_c_inf"], "le", 5e-5)
    check_bound(tab2, "Tab2 d2_col_inf", r"Collar-tail \$d_\{2,\\mathrm\{col\}\}\^\\infty\$[^&]+&[^&]+&\s*\$\\le\s*" + num_pat, co["d2_col_inf"], "le", 5e-5)

    # Manuscript body literal-number checks
    check_bound(manuscript, "Text K0", r"K_0\s*=\s*" + num_pat, co["K0_hi"], "le", 5e-5)
    check_bound(manuscript, "Text r*", r"r\^\*\s*=\s*" + num_pat, rp["r_star"], "eq", 5e-4)
    check_bound(manuscript, "Text Y0", r"Y_0\s*\\le\s*" + num_pat, rp["Y0_hi"], "le", 5e-4)
    check_bound(manuscript, "Text Z1", r"Z_1\s*\\le\s*" + num_pat, rp["Z1_hi"], "le", 5e-4)
    check_bound(manuscript, "Text Z2", r"Z_2\s*\\le\s*" + num_pat, rp["Z2_hi"], "le", 5e-4)
    check_bound(manuscript, "Text p(r*)", r"p\(r\^\*\)\s*\\le\s*" + num_pat, rp["p_hi"], "le", 5e-4)
    check_bound(manuscript, "Text Z1+Z2*r*", r"Z_1 \+ Z_2 r\^\*\s*\\le\s*" + num_pat, rp["contraction_hi"], "le", 5e-4)
    check_bound(manuscript, "Text C4^2", r"C_4\^2\s*\\le\s*" + num_pat, rp["C4_sq_hi"], "le", 5e-5)
    check_bound(manuscript, "Text S_max", r"S_\{\\max\}\(U_0\)\s*\\le\s*" + num_pat, co["S_max_hi"], "le", 5e-5)
    check_bound(manuscript, "Text lam_Q3", r"\\lambda_\{\\min\}\(Q_3\)\s*\\ge\s*" + num_pat, co["lam_Q3_lo"], "ge", 5e-6)
    check_bound(manuscript, "Text eps_dL", r"\\varepsilon_\{\\Delta L\}\s*\\le\s*" + num_pat, rp["eps_dL_hi"], "le", 5e-4)
    check_bound(manuscript, "Text M_B0_V", r"M_\{B_0,V\}\s*:=\s*\\norm\{S\^\{-1\} B\(U_0\)\}_\{V\\to V\}\s*\\le\s*" + num_pat, precert["M_B0_V_hi"], "le", 5e-4)
    check_bound(manuscript, "Text ||F||", r"\\norm\{F\(\\bar\{u\}\)\}_\{V\^\*\}\s*\\le\s*" + num_pat, rp["res_Vstar_hi"], "le", 5e-4)
    check_bound(manuscript, "Text quad_err_cc", r"\\begin\{cases\}\s*" + num_pat + r"\s*&\s*\\text\{for \} i, j \\in V_c", precert["quad_err_cc_hi"], "le", 2e-3)
    check_bound(manuscript, "Text norm_UAK", r"\\norm\{U_\{A,K\}\}_2\s*\\le\s*" + num_pat, co["norm_UAK"], "le", 5e-5)
    check_bound(manuscript, "Text norm_UWK", r"\\norm\{U_\{W,K\}\}_2\s*\\le\s*" + num_pat, co["norm_UWK"], "le", 5e-5)
    check_bound(manuscript, "Text remA_rad", r"\(\$\\norm\{\\Delta_A\}_F\s*\\le\s*" + num_pat, co["remA_rad_f"], "le", 2e-3)
    check_bound(manuscript, "Text remW_rad", r"\(\$\\norm\{\\Delta_W\}_F\s*\\le\s*" + num_pat, co["remW_rad_f"], "le", 2e-3)
    check_bound(manuscript, "Text delta_bessel_V", r"\\delta_\{\\mathrm\{Bessel\},V\}[\s\S]{0,160}?\\le\s*" + num_pat, precert["delta_bessel_V_hi"], "le", 2e-3)
    check_bound(manuscript, "Text eps_alias_104", r"\\varepsilon_\{\\mathrm\{alias\},104\}\s*&?\\le\s*" + num_pat, precert["eps_alias_104_hi"], "le", 2e-3)

    # 5. Exact RO/combined denominators + per-arch sm_80 & sm_90 SASS totals
    if b2.get("pure_rounding_only_mutants_caught") != 48 or b2.get("pure_rounding_only_mutants_total") != 56:
        errors.append("F4 JSON mismatch: expected pure_rounding_only_mutants_caught=48 / total=56")

    dir_sm80 = sass["DADD_RP_count"] + sass["DADD_RM_count"] + sass["DMUL_RP_count"] + sass["DMUL_RM_count"]
    dir_sm90 = sass_h100["DADD_RP_count"] + sass_h100["DADD_RM_count"] + sass_h100["DMUL_RP_count"] + sass_h100["DMUL_RM_count"]
    for req_sass in [
        f"{dir_sm80:,}",
        f"{dir_sm90:,}",
        f"{sass['DMUL_RP_count']:,}/{sass['DMUL_RM_count']:,}",
        f"{sass_h100['DMUL_RP_count']:,}/{sass_h100['DMUL_RM_count']:,}",
    ]:
        if req_sass not in tab3:
            errors.append(f"F4: tab_arb_verification.tex missing per-arch SASS count '{req_sass}'")
    if "40/40" not in tab3 or "8/8" not in tab3 or "16/16" not in tab3 or "48/56" not in tab3 or "0/8 (RO" not in tab3:
        errors.append("F4: tab_arb_verification.tex missing exact mutant breakdown (40/40, 8/8, 16/16, 48/56, 0/8 RO)")

    # 6. Bibliography checks (all Crossref-verified additions & fixes)
    for req_bib in [
        "@article{OzakiUchinoImamura2026",
        "10.1177/10943420261467787",
        "@article{CadiotLessard2026",
        "@article{LiuNakaoOishi2022",
        "10.1016/j.cnsns.2021.106223",
        "@article{ArioliGazzolaKoch2021",
        "10.1007/s00021-021-00572-4",
        "@article{ArioliKoch2021",
        "10.1007/s00021-021-00592-0",
        "@misc{ChenHou2022",
        "2210.07191",
    ]:
        if req_bib not in bib:
            errors.append(f"Bibliography missing required Crossref-verified entry/field: {req_bib}")
    if "CadiotLessard2025" in bib or "CadiotLessard2025" in manuscript:
        errors.append("Stale citation key 'CadiotLessard2025' found")

    # 7. Exact integer counts across manuscript, abstract, README, and (when present) launch_kit
    f1_cap_str = f"{f1_full['cap_sq_lb_entries_checked']:,}"
    f1_cap_tex = f1_cap_str.replace(",", "{,}")
    for count_str in ["5{,}075", "10{,}211", "23{,}975", "39{,}261", "99{,}062", "336{,}633", "40/40", "8/8", "16/16", "48/56", "45/45", "136/136", "7/7", f1_cap_tex]:
        if count_str not in manuscript and count_str.replace("{,}", ",") not in manuscript:
            errors.append(f"Expected exact count '{count_str}' missing from manuscript.tex")

    check_summary_docs = [("README.md", readme)]
    if launch is not None:
        check_summary_docs.append(("launch_kit.md", launch))
    if "7.2417e-7" not in abs_plain:
        errors.append("r* literal missing or mismatched in abstract_plain.txt")
    for doc_name, doc_txt in check_summary_docs:
        if "7.2417e-7" not in doc_txt and "7.2417 \\times 10^{-7}" not in doc_txt:
            errors.append(f"r* literal missing or mismatched in {doc_name}")
        if "99,062" not in doc_txt or "336,633" not in doc_txt or "40/40" not in doc_txt or "48/56" not in doc_txt or "5,075" not in doc_txt:
            errors.append(f"Audit counts missing from {doc_name}")

    # Verify Tables 3 & 4 exact Arb & F1 counts
    for req in [
        f"{g3['Q_entries_checked']:,}",
        f"{g1['total_entries']:,}",
        f1_cap_str,
        f"{f1_full['core_modes_checked']:,}",
        f"{f1_full['core_mode_orbit_direction_checks']:,}",
        "45/45",
        "136/136",
        "7/7",
    ]:
        if req not in tab3:
            errors.append(f"Tab3/Tab4 missing exact count '{req}'")

    return (len(errors) == 0), errors


def run_self_test_mutants(assets_dir=None):
    print("=== Running --self-test-mutants (29 planted adversarial mutations) ===")
    with open(os.path.join(TEX_DIR, "manuscript.tex")) as f:
        ms = f.read()
    with open(os.path.join(TEX_DIR, "tab_summary_bounds.tex")) as f:
        t1 = f.read()
    with open(os.path.join(TEX_DIR, "tab_arb_verification.tex")) as f:
        t3 = f.read()
    with open(os.path.join(TEX_DIR, "abstract_plain.txt")) as f:
        ab = f.read()
    with open(os.path.join(PAPER_DIR, "README.md")) as f:
        rd = f.read()
    with open(os.path.join(PAPER_DIR, "reproduce.sh")) as f:
        rp_sh = f.read()
    with open(os.path.join(RES_DIR, "sm80_a100_cert.json")) as f:
        cj = f.read()
    with open(os.path.join(RES_DIR, "manifest_sha256.json")) as f:
        mj_obj = json.load(f)
    mj_trunc = json.loads(json.dumps(mj_obj))
    for k_del in ("paper/manuscript.tex", "README.md", "reproduce.sh", "src/verify_arb_cpu_nagata.py"):
        mj_trunc["files"].pop(k_del, None)
    mj_trunc["file_count"] = len(mj_trunc["files"])
    mj_uncond = json.loads(json.dumps(mj_obj))
    mj_uncond["files"].pop("scripts/lock_release_manifest.py", None)
    mj_uncond["file_count"] = len(mj_uncond["files"])
    mj_empty_assets = json.loads(json.dumps(mj_obj))
    mj_empty_assets["github_release_assets"] = []
    cert_obj = json.loads(cj)
    norm_w_1ulp_below = repr(math.nextafter(float(cert_obj["coercivity"]["norm_W_hi"]), -math.inf))
    banned_archive_tok = bytes([122, 101, 110, 111, 100, 111]).decode()

    mutants = [
        ("Mutant 1: Corrupted K0 in manuscript.tex", {"paper/manuscript.tex": ms.replace("K_0 = 125.2743", "K_0 = 115.0000")}, True),
        ("Mutant 2: Invalid downward-rounded upper bound C4^2 in Tab1", {"paper/tab_summary_bounds.tex": t1.replace("2.526669", "2.526668")}, True),
        ("Mutant 3: Corrupted r* in abstract_plain.txt", {"paper/abstract_plain.txt": ab.replace("7.2417e-7", "9.9999e-7")}, True),
        ("Mutant 4: Banned archive host token injected into README.md", {"README.md": rd + f"\nArchived on {banned_archive_tok}.\n"}, True),
        ("Mutant 5: Tampered locked JSON breaking SHA-256 manifest", {"results/sm80_a100_cert.json": cj + " "}, False),
        ("Mutant 6: Banned phrase 'end-to-end' injected into manuscript.tex", {"paper/manuscript.tex": ms + "\n% end-to-end\n"}, True),
        ("Mutant 7: Dropped sm_90 SASS total 6,369 from Tab3", {"paper/tab_arb_verification.tex": t3.replace("6,369", "6,363")}, True),
        ("Mutant 8: Injected incorrect '48/48 point-input' into abstract_plain.txt", {"paper/abstract_plain.txt": ab + " 48/48 point-input"}, True),
        ("Mutant 9: Truncated lam_min(Q_3) 0.0484848 -> 0.048484 in Tab1", {"paper/tab_summary_bounds.tex": t1.replace("0.0484848", "0.048484")}, True),
        ("Mutant 10: Re-inserted 'complete two-sided' into manuscript.tex", {"paper/manuscript.tex": ms.replace("sampled far-tail audit", "complete two-sided far-tail audit")}, True),
        ("Mutant 11: Downward-rounded H100 re-run diff 8.48e-22 -> 8.47e-22 in manuscript.tex", {"paper/manuscript.tex": ms.replace("8.48 \\times 10^{-22}", "8.47 \\times 10^{-22}")}, True),
        ("Mutant 12: Inward-rounded SVD margin [4.09e-10, 1.87e-5] -> [4.10e-10, 1.86e-5] in manuscript.tex", {"paper/manuscript.tex": ms.replace("[4.09 \\times 10^{-10},\\, 1.87 \\times 10^{-5}]", "[4.10 \\times 10^{-10},\\, 1.86 \\times 10^{-5}]")}, True),
        ("Mutant 13: Injected '192-node' into manuscript.tex", {"paper/manuscript.tex": ms.replace("$193$-node", "$192$-node")}, True),
        ("Mutant 14: Injected 'converging from' into manuscript.tex", {"paper/manuscript.tex": ms + "\n% converging from 135.56\n"}, True),
        ("Mutant 15: Injected 'Two-Sided' into reproduce.sh", {"reproduce.sh": rp_sh.replace("Sampled & Captured-Energy", "Two-Sided")}, True),
        ("Mutant 16: Injected banned noncommercial license phrase into README.md", {"README.md": rd + "\nnoncommercial-only license\n"}, True),
        ("Mutant 17: Injected 'SYNTHETIC_INTERNAL_MARKER' into manuscript.tex", {"paper/manuscript.tex": ms + "\n% SYNTHETIC_INTERNAL_MARKER\n"}, True),
        ("Mutant 18: Inward-rounded raw Cholesky defect 5.114e-12 -> 5.113e-12 in manuscript.tex", {"paper/manuscript.tex": ms.replace("5.114 \\times 10^{-12}", "5.113 \\times 10^{-12}")}, True),
        ("Mutant 19: Injected '48/48 point-input' into manuscript.tex", {"paper/manuscript.tex": ms + "\n% 48/48 point-input\n"}, True),
        ("Mutant 20: Inward-rounded alias bound 6.705e-118 -> 6.7e-118 in manuscript.tex", {"paper/manuscript.tex": ms.replace("6.705 \\times 10^{-118}", "6.7 \\times 10^{-118}")}, True),
        ("Mutant 21: 1-ULP inward upper bound on ||W||_V in Tab1", {"paper/tab_summary_bounds.tex": t1.replace("6.07390", norm_w_1ulp_below)}, True),
        ("Mutant 22: Inward 256-mode bundle margin [2.20e-13, 1.20e-8] -> [2.21e-13, 1.19e-8] in manuscript.tex", {"paper/manuscript.tex": ms.replace("[2.20 \\times 10^{-13},\\, 1.20 \\times 10^{-8}]", "[2.21 \\times 10^{-13},\\, 1.19 \\times 10^{-8}]")}, True),
        ("Mutant 23: Injected 'five common rounded significant digits' into manuscript.tex", {"paper/manuscript.tex": ms + "\n% five common rounded significant digits\n"}, True),
        ("Mutant 24: Injected banned justification phrase into manuscript.tex", {"paper/manuscript.tex": ms + "\n% standard mathematical optimization software practice\n"}, True),
        ("Mutant 25: Deleted 4 tracked entries from manifest_sha256.json", {"results/manifest_sha256.json": json.dumps(mj_trunc, indent=2)}, True),
        ("Mutant 26: Re-injected inaccurate 'residual degrees <= 53' into manuscript.tex", {"paper/manuscript.tex": ms + "\n% residual degrees \\le 53\n"}, True),
        ("Mutant 27: Wrong GitHub owner namespace in manuscript.tex", {"paper/manuscript.tex": ms.replace("https://github.com/krisselberg/nagata-3d-cap-cert", "https://github.com/" + ("k" + "selberg") + "/nagata-3d-cap-cert")}, True),
        ("Mutant 28: Removed unconditional lane generator/private entries from manifest_sha256.json with adjusted count", {"results/manifest_sha256.json": json.dumps(mj_uncond, indent=2)}, True),
        ("Mutant 29: Emptied github_release_assets list in manifest_sha256.json", {"results/manifest_sha256.json": json.dumps(mj_empty_assets, indent=2)}, True),
    ]
    caught = 0
    for name, ov, skip_sha in mutants:
        ok, errs = run_audit(overrides=ov, skip_sha_for_overrides=skip_sha, assets_dir=assets_dir)
        if not ok:
            caught += 1
            print(f"  [CAUGHT] {name} -> {errs[0]}")
        else:
            print(f"  [MISSED!] {name}")
    print(f"=== Mutant self-test: {caught}/{len(mutants)} caught ===")
    return caught == len(mutants)


def main():
    if sys.flags.optimize != 0:
        raise RuntimeError("Refusing to run verifier under Python -O/-OO optimization.")
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test-mutants", action="store_true")
    ap.add_argument("--assets-dir", type=str, default=None, help="Optional directory containing binary release assets before staging into results/.")
    args = ap.parse_args()

    ok, errs = run_audit(assets_dir=args.assets_dir)
    if ok:
        print("VERIFY_PAPER_NUMBERS: PASS (0 errors across SHA-256 manifest, dual-GPU certs, far-tail audit, branch continuation, Tables 1-4, manuscript, abstract, citations, release policy, README, reproduce.sh)")
    else:
        print(f"VERIFY_PAPER_NUMBERS: FAIL ({len(errs)} errors)")
        for e in errs:
            print("  ERROR:", e)
        sys.exit(1)

    if args.self_test_mutants:
        if not run_self_test_mutants(assets_dir=args.assets_dir):
            sys.exit(1)


if __name__ == "__main__":
    main()
