#!/usr/bin/env python3
"""
Deterministic exact binary-rational literal-number, inequality-direction,
269-bit Arb radii-polynomial & interior-endpoint consistency, exact speedup
ratio binding, SHA-256 source/artifact provenance, zero-AST-assert,
zero-banned-token (tracked files + extracted PDF), and zero-mangled-SASS-symbol
verifier for nagata-3d-cap-cert v2.0.0 (hal-05902713 v2 Open-CPU Revision).

Runs cleanly on a fresh `git clone` with ZERO external binary downloads under
BOTH normal Python AND `python3 -OO` (zero Python AST assert statements
anywhere in the repository).
"""
import argparse
import ast
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from flint import arb, ctx

ctx.dps = 80

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(PAPER_DIR, "results")
TEX_DIR = os.path.join(PAPER_DIR, "paper")
sys.path.insert(0, os.path.join(PAPER_DIR, "src"))
from verify_arb_cpu_nagata import (
    validate_nagata_far_tail_record,
    validate_nagata_sass_record,
)

CANONICAL_GITHUB_URL = "https://github.com/krisselberg/nagata-3d-cap-cert"

# Encoded banned substrings / tokens (checked across ALL tracked files & extracted PDF text)
BANNED_SUBSTRINGS_ALL = [
    (bytes([47, 85, 115, 101, 114, 115, 47]).decode(), "Hardcoded macOS home path"),
    (bytes([47, 119, 111, 114, 107, 115, 112, 97, 99, 101, 47]).decode(), "Hardcoded container workspace path"),
    (bytes([47, 114, 111, 111, 116, 47, 108, 97, 98]).decode(), "Hardcoded remote lab path"),
]

BANNED_LOWER_SUBSTRINGS_ALL = [
    (bytes([116, 101, 110, 115, 111, 114, 99, 97, 112]).decode(), "Closed-source engine codename"),
    (bytes([108, 97, 109, 112, 115, 111, 110]).decode(), "Internal organization name"),
    (bytes([111, 122, 97, 107, 105]).decode(), "Unrelated GPU scheme name"),
    (bytes([112, 105, 112, 101, 95, 115, 116, 114, 97, 105, 110]).decode(), "Unreleased pipe-flow symbol"),
    (bytes([122, 101, 110, 111, 100, 111]).decode(), "Banned third-party archive host"),
    (bytes([105, 118, 95, 115, 105, 110, 99, 111, 115]).decode(), "Internal GPU trap name"),
    (bytes([112, 97, 116, 104, 95, 97, 95]).decode(), "Internal track identifier"),
]

BANNED_TOKEN_SHA256 = {
    "df23d9884b100c8a924b3a577f02b23d52e2744923192b808b80edce78e935f4": "Banned third-party archive host token",
    "09cf980b5ff304ac11b7f6d2c5c263da2a867425798ef5cc5d2ebcf55c4fcd23": "Internal review codename token",
}

REQUIRED_SRC_BOUND_FILES = [
    "Makefile",
    "src/rump_blas_cap.c",
    "src/rump_blas_cap.h",
    "src/rump_blas_py.py",
    "src/nagata_prep_arb.py",
    "src/verify_nagata_open_cpu.py",
    "src/audit_core_g0.py",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_pdf_text(pdf_path):
    """Extract text from paper/manuscript.pdf via pdftotext (with pypdf fallback)."""
    pdftotext_bin = shutil.which("pdftotext")
    if not pdftotext_bin:
        for cand in ("/opt/homebrew/bin/pdftotext", "/usr/local/bin/pdftotext", "/usr/bin/pdftotext"):
            if os.path.exists(cand) and os.access(cand, os.X_OK):
                pdftotext_bin = cand
                break
    if pdftotext_bin:
        return subprocess.check_output([pdftotext_bin, pdf_path, "-"], text=True, stderr=subprocess.STDOUT)
    try:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    except Exception as exc:
        raise RuntimeError(f"Unable to extract text from {pdf_path} (install pdftotext or pypdf): {exc}")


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


def _fmt_int_tex(n):
    return f"{int(n):,}".replace(",", "{,}")


def _fmt_int_plain(n):
    return f"{int(n):,}"


def _fmt_sci_tex(val_str):
    """Format '1.1887e-6' -> '1.1887 \\times 10^{-6}'."""
    m = re.match(r"^([+-]?\d+(?:\.\d+)?)[eE]([+-]?\d+)$", val_str.strip())
    if not m:
        return val_str.strip()
    return f"{m.group(1)} \\times 10^{{{int(m.group(2))}}}"


def run_audit(overrides=None, skip_sha_for_overrides=False, pdf_text_override=None):
    """Run full v2.0.0 audit on a clean repo checkout. Returns (ok: bool, errors: list[str])."""
    overrides = overrides or {}
    errors = []

    def read_text(rel):
        if rel in overrides:
            return overrides[rel]
        with open(os.path.join(PAPER_DIR, rel), encoding="utf-8") as f:
            return f.read()

    def load_json(rel):
        return json.loads(read_text(rel))

    def scan_forbidden(label, txt):
        for pat, desc in BANNED_SUBSTRINGS_ALL:
            if pat in txt:
                errors.append(f"{desc} found in {label}")
        low = txt.lower()
        for pat, desc in BANNED_LOWER_SUBSTRINGS_ALL:
            if pat in low:
                errors.append(f"{desc} found in {label}")
        for tok in set(re.findall(r"[a-z0-9]+", low)):
            digest = hashlib.sha256(tok.encode()).hexdigest()
            if digest in BANNED_TOKEN_SHA256:
                errors.append(f"{BANNED_TOKEN_SHA256[digest]} found in {label}")
        if re.search(r"(?<![A-Za-z0-9_])_Z[0-9]+[A-Za-z][A-Za-z0-9_]*", txt):
            errors.append(f"Mangled C++/CUDA symbol dump found in {label}")

    # 1. Zero Python AST assert statements across the entire repository
    for dirpath, dirnames, filenames in os.walk(PAPER_DIR):
        dirnames[:] = [d for d in dirnames if d not in (".git", "build", "__pycache__")]
        for fn in sorted(filenames):
            if not fn.endswith(".py"):
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, PAPER_DIR)
            src_txt = read_text(rel)
            tree = ast.parse(src_txt, filename=rel)
            asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            if asserts:
                errors.append(f"Python AST assert found in {rel} at lines {asserts}")

    # 2. Scan ALL tracked text/source/TeX/JSON/log files for forbidden paths, tokens, & symbols
    for forbidden_log in ("results/sm80_a100_gpu.log", "results/gpu_run.log"):
        if os.path.exists(os.path.join(PAPER_DIR, forbidden_log)):
            errors.append(f"GPU build/run log must be omitted in v2.0.0: {forbidden_log}")

    for dirpath, dirnames, filenames in os.walk(PAPER_DIR):
        dirnames[:] = [d for d in dirnames if d not in (".git", "build", "__pycache__", "figures")]
        for fn in sorted(filenames):
            if not fn.endswith((".py", ".c", ".h", ".json", ".tex", ".bib", ".bbl", ".md", ".txt", ".sh", ".cff", ".log")) and fn != "Makefile":
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, PAPER_DIR)
            if rel.startswith("results/rerun/"):
                continue
            txt = read_text(rel)
            scan_forbidden(rel, txt)
            if rel.startswith("src/") and re.search(r"pipe|helical|cylindr", txt, re.IGNORECASE):
                errors.append(f"Unreleased pipe/helical/cylindrical identifier found in {rel}")
            if (rel.startswith("results/") or rel.startswith("src/")) and re.search(r"phase\s*1", txt, re.IGNORECASE):
                errors.append(f"Internal 'Phase 1' string found in {rel}")

    # 2b. Scan extracted paper/manuscript.pdf text for forbidden tokens & verify key numbers
    pdf_path = os.path.join(TEX_DIR, "manuscript.pdf")
    if pdf_text_override is not None:
        pdf_txt = pdf_text_override
    elif os.path.exists(pdf_path):
        try:
            pdf_txt = extract_pdf_text(pdf_path)
        except Exception as exc:
            errors.append(f"PDF text extraction failed: {exc}")
            pdf_txt = ""
    else:
        errors.append("Missing compiled paper/manuscript.pdf")
        pdf_txt = ""
    if pdf_txt:
        scan_forbidden("paper/manuscript.pdf", pdf_txt)

    # 3. Load and verify primary Open-CPU Cold v2 certificates + archived GPU v1 cross-checks
    manifest_doc = load_json("results/manifest_sha256.json")
    spec_doc = load_json("configs/verification_spec.json")
    cpu_cert = load_json("results/cold_replay_v2/nagata_Re140_open_cpu_cold_v2_cert.json")
    cpu_g0 = load_json("results/cold_replay_v2/g0_core_audit_x86_64_v2.json")
    cert_a100 = load_json("results/sm80_a100_cert.json")
    cert_h100 = load_json("results/sm90_h100_cert.json")
    sass_a100 = load_json("results/sm80_a100_sass.json")
    sass_h100 = load_json("results/sm90_h100_sass.json")
    sass_uni = load_json("results/sass_audit_unified.json")
    f1_full = load_json("results/sm90_h100_arb_far_tail_full5075.json")
    f1_b256 = load_json("results/sm90_h100_arb_far_tail_bundle256.json")

    if manifest_doc.get("release_tag") != "v2.0.0":
        errors.append(f"manifest_sha256.json release_tag={manifest_doc.get('release_tag')!r} != 'v2.0.0'")
    if spec_doc.get("release_tag") != "v2.0.0":
        errors.append(f"verification_spec.json release_tag={spec_doc.get('release_tag')!r} != 'v2.0.0'")
    if "github_release_assets" in manifest_doc and manifest_doc["github_release_assets"]:
        errors.append("manifest_sha256.json must not depend on external github_release_assets in v2.0.0")

    # Primary Open-CPU Cold v2 invariants
    for flag in ("cold_from_source", "zero_closed_binaries", "zero_gpu_hints", "zero_python_asserts"):
        if cpu_cert.get(flag) is not True:
            errors.append(f"Open-CPU v2 cert {flag} is not literal True")
    if cpu_cert.get("python_optimize_level") != 2:
        errors.append(f"Open-CPU v2 cert python_optimize_level={cpu_cert.get('python_optimize_level')!r} != 2")
    if cpu_cert.get("arb_prec_bits") != 269:
        errors.append(f"Open-CPU v2 cert arb_prec_bits={cpu_cert.get('arb_prec_bits')!r} != 269")

    prov = cpu_cert.get("provenance", {})
    dec_insns = prov.get("objdump_decoded_insns")
    if prov.get("objdump_unguarded_fma") != 0 or not (isinstance(dec_insns, int) and dec_insns >= 1000):
        errors.append(f"Open-CPU v2 cert objdump FMA/insn invalid: fma={prov.get('objdump_unguarded_fma')}, decoded={dec_insns}")
    if cpu_g0.get("objdump_decoded_insns") != dec_insns:
        errors.append(f"G0 decoded insns {cpu_g0.get('objdump_decoded_insns')} != cert decoded insns {dec_insns}")
    if prov.get("fma_positive_control_caught") is not True or prov.get("ivt_verified_os_modes") != 19265:
        errors.append("Open-CPU v2 cert FMA control / IVT mode count mismatch")
    if prov.get("ivt_half_period_checked") != 19265:
        errors.append(f"Open-CPU v2 cert ivt_half_period_checked={prov.get('ivt_half_period_checked')!r} != 19265")
    if cpu_g0.get("G0_PASS") is not True or cpu_g0.get("objdump_unguarded_fma") != 0:
        errors.append("Open-CPU v2 G0 core audit JSON failed")
    if cpu_cert.get("radii_polynomial", {}).get("certified") is not True:
        errors.append("Open-CPU v2 cert radii_polynomial.certified is not True")

    # Bind the exact 7 cold-replay pipeline source files (Makefile + 6 src/ files) inside cold-replay JSON
    src_sha_map = prov.get("src_sha256")
    if not isinstance(src_sha_map, dict):
        errors.append("Open-CPU v2 cert missing provenance.src_sha256 binding map")
    else:
        if set(src_sha_map.keys()) != set(REQUIRED_SRC_BOUND_FILES):
            errors.append(
                f"Open-CPU v2 cert provenance.src_sha256 keys {sorted(src_sha_map.keys())} != exact 7 cold-replay files {sorted(REQUIRED_SRC_BOUND_FILES)}"
            )
        for req_sf in REQUIRED_SRC_BOUND_FILES:
            if req_sf not in src_sha_map:
                errors.append(f"Open-CPU v2 cert provenance.src_sha256 missing {req_sf}")
                continue
            if req_sf in overrides:
                if skip_sha_for_overrides:
                    continue
                ov_v = overrides[req_sf]
                actual_sf_sha = hashlib.sha256(ov_v if isinstance(ov_v, bytes) else ov_v.encode()).hexdigest()
            else:
                actual_sf_sha = sha256_file(os.path.join(PAPER_DIR, req_sf))
            if actual_sf_sha != src_sha_map[req_sf]:
                errors.append(f"Cold-replay provenance src_sha256 mismatch for {req_sf}: cert {src_sha_map[req_sf][:12]} != disk {actual_sf_sha[:12]}")

    # Verify aggregate SASS metadata (and ensure per-kernel dumps are rejected)
    for s_tag, s_arch, s_obj, req45 in (
        ("sm80_a100", "sm_80", sass_a100, True),
        ("sm90_h100", "sm_90", sass_h100, True),
        ("sass_audit_unified", None, sass_uni, False),
    ):
        s_ok, s_reasons = validate_nagata_sass_record(s_obj, expected_arch=s_arch, require_full_45=req45)
        if not s_ok:
            errors.append(f"{s_tag} SASS aggregate validation failed: {'; '.join(s_reasons)}")

    for f_lbl, f_doc, exp_cm in (
        ("sm90_h100_arb_far_tail_full5075.json", f1_full, 5075),
        ("sm90_h100_arb_far_tail_bundle256.json", f1_b256, 256),
    ):
        try:
            validate_nagata_far_tail_record(f_doc, expected_core_modes=exp_cm)
        except Exception as exc:
            errors.append(f"{f_lbl} validation failed: {exc}")

    # 4. SHA-256 manifest completeness & byte integrity (100% self-contained on fresh git clone!)
    manifest = manifest_doc.get("files", {})
    if not manifest:
        errors.append("manifest_sha256.json has empty files map")
    if manifest_doc.get("file_count") != len(manifest):
        errors.append(f"manifest_sha256.json file_count={manifest_doc.get('file_count')} != len(files)={len(manifest)}")

    required_v2_manifest = [
        "Makefile",
        "src/rump_blas_cap.c",
        "src/rump_blas_cap.h",
        "src/rump_blas_py.py",
        "src/nagata_prep_arb.py",
        "src/verify_nagata_open_cpu.py",
        "src/audit_core_g0.py",
        "data/nagata_Re140_final.npz",
        "results/cold_replay_v2/g0_core_audit_x86_64_v2.json",
        "results/cold_replay_v2/nagata_Re140_open_cpu_cold_v2_cert.json",
        "results/cold_replay_v2/nagata_Re140_open_cpu_cold_v2.log",
        "paper/manuscript.tex",
        "paper/manuscript.pdf",
        "paper/references.bib",
        "README.md",
        "CITATION.cff",
        "scripts/verify_paper_numbers.py",
        "scripts/lock_release_manifest.py",
        "scripts/make_tables_and_figs.py",
    ]
    for req_m in required_v2_manifest:
        if req_m not in manifest:
            errors.append(f"Missing required v2 file in manifest_sha256.json: {req_m}")

    for rel, expected_sha in manifest.items():
        if rel.startswith("results/") and rel.endswith(".npz"):
            errors.append(f"Gitignored results/*.npz asset must not be in manifest_sha256.json: {rel}")
        if rel in overrides:
            if skip_sha_for_overrides:
                continue
            ov_v = overrides[rel]
            actual_sha = hashlib.sha256(ov_v if isinstance(ov_v, bytes) else ov_v.encode()).hexdigest()
        else:
            p_abs = os.path.join(PAPER_DIR, rel)
            if not os.path.exists(p_abs):
                errors.append(f"Missing manifest file on disk: {rel}")
                continue
            actual_sha = sha256_file(p_abs)
        if actual_sha != expected_sha:
            errors.append(f"SHA-256 mismatch for {rel}: expected {expected_sha[:12]} got {actual_sha[:12]}")

    # 5. Settled single consistent radius r* = 2.40e-6 + B4 Certified Interior Endpoints in 269-bit Arb
    r_settled = arb(24) / arb(10**7)
    rp_c = cpu_cert["radii_polynomial"]
    co_c = cpu_cert["coercivity"]
    tm_c = cpu_cert["timings_s"]
    rp_a = cert_a100["radii_polynomial"]
    rp_h = cert_h100["radii_polynomial"]
    tm_h = cert_h100["timings_s"]

    for lbl, rp_obj, p_lim, c_lim in (
        ("Open-CPU v2", rp_c, arb("-9.0835e-7"), arb("0.17864")),
        ("GPU sm_80", rp_a, arb("-1.4357e-6"), arb("0.26337")),
        ("GPU sm_90", rp_h, arb("-1.4357e-6"), arb("0.26337")),
    ):
        Y0 = arb(rp_obj["Y0_hi"])
        Z1 = arb(rp_obj["Z1_hi"])
        Z2 = arb(rp_obj["Z2_hi"])
        p_val = Z2 * r_settled * r_settled - (arb(1) - Z1) * r_settled + Y0
        c_val = Z1 + Z2 * r_settled
        if not (bool(p_val < arb(0)) and bool(p_val <= p_lim)):
            errors.append(f"{lbl}: p(2.40e-6)={float(p_val.upper()):.6e} fails <= {float(p_lim.mid()):.6e}")
        if not (bool(c_val < arb(1)) and bool(c_val <= c_lim)):
            errors.append(f"{lbl}: Z1+Z2*r*={float(c_val.upper()):.6f} fails <= {float(c_lim.mid()):.6f}")

    # B4: Explicit 269-bit Arb certification of interior endpoints r_minus_cert and r_plus_cert
    for b4_k in ("r_minus_cert", "r_plus_cert", "p_r_minus_cert_hi", "p_r_plus_cert_hi", "r_minus_cert_str", "r_plus_cert_str"):
        if b4_k not in rp_c:
            errors.append(f"Open-CPU v2 cert missing B4 interior endpoint field: {b4_k}")
    if all(k in rp_c for k in ("r_minus_cert", "r_plus_cert", "p_r_minus_cert_hi", "p_r_plus_cert_hi", "r_minus_cert_str", "r_plus_cert_str")):
        Y0_c, Z1_c, Z2_c = arb(rp_c["Y0_hi"]), arb(rp_c["Z1_hi"]), arb(rp_c["Z2_hi"])
        for ep_lbl, ep_f, ep_s, ep_phi in (
            ("r_minus_cert", rp_c["r_minus_cert"], rp_c["r_minus_cert_str"], rp_c["p_r_minus_cert_hi"]),
            ("r_plus_cert", rp_c["r_plus_cert"], rp_c["r_plus_cert_str"], rp_c["p_r_plus_cert_hi"]),
        ):
            p_ep_f = Z2_c * arb(ep_f) * arb(ep_f) - (arb(1) - Z1_c) * arb(ep_f) + Y0_c
            p_ep_d = Z2_c * arb(ep_s) * arb(ep_s) - (arb(1) - Z1_c) * arb(ep_s) + Y0_c
            if not (bool(p_ep_f < arb(0)) and bool(p_ep_d < arb(0)) and ep_phi < 0.0 and bool(arb(ep_phi) >= p_ep_f) and bool(arb(ep_phi) >= p_ep_d)):
                errors.append(f"B4 interior endpoint {ep_lbl}={ep_s} failed 269-bit Arb p<0 certification!")
        if not (rp_a["r_minus"] < rp_c["r_minus"] < rp_c["r_minus_cert"] < 2.40e-6 < rp_h["r_plus"] < rp_c["r_plus_cert"] < rp_c["r_plus"]):
            errors.append("Uniqueness-ball nesting invariant failed between Open-CPU v2 certified interior endpoints and GPU v1!")

    # 6. Document hygiene, exact outward-rounded literal checks, speedup ratio, & citations
    manuscript = read_text("paper/manuscript.tex")
    tab1 = read_text("paper/tab_summary_bounds.tex")
    tab2 = read_text("paper/tab_shell_decomposition.tex")
    tab3 = read_text("paper/tab_arb_verification.tex")
    abs_plain = read_text("paper/abstract_plain.txt")
    bib = read_text("paper/references.bib")
    readme = read_text("README.md")
    cff = read_text("CITATION.cff")
    repro = read_text("reproduce.sh")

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
    for name, txt in all_docs:
        if name.endswith(".tex") and re.search(r"(?<!\\)(?<!\{)(?<!n)!", txt):
            errors.append(f"Prose exclamation mark found in {name}")
        if "first computer-assisted existence proof" in txt.lower():
            errors.append(f"Overstated 'first computer-assisted existence proof' claim found in {name}")
        if name in ("abstract_plain.txt", "README.md") and "\u2014" in txt:
            errors.append(f"Unicode em dash found in {name}")

    if len(abs_plain.strip()) > 1830:
        errors.append(f"abstract_plain.txt exceeds 1830 chars ({len(abs_plain.strip())})")

    for url_doc_name, url_doc_txt in (("manuscript.tex", manuscript), ("README.md", readme), ("CITATION.cff", cff)):
        if CANONICAL_GITHUB_URL not in url_doc_txt:
            errors.append(f"Missing canonical repository URL in {url_doc_name}")

    # Required v2 citations, decoded-insn consistency, & disclosures
    dec_tex = _fmt_int_tex(dec_insns) if isinstance(dec_insns, int) else ""
    dec_plain = _fmt_int_plain(dec_insns) if isinstance(dec_insns, int) else ""
    rm_tex = _fmt_sci_tex(rp_c.get("r_minus_cert_str", "1.1887e-6"))
    rp_tex = _fmt_sci_tex(rp_c.get("r_plus_cert_str", "1.4874e-5"))

    for req_bib in ("arXiv:2101.03727", "@phdthesis{vanderAalst2026", "10.5463/thesis.1876"):
        if req_bib not in bib:
            errors.append(f"Bibliography missing required v2 entry: {req_bib}")
    for req_ms in ("hal-05902713", "v2.0.0", "2.40 \\times 10^{-6}", dec_tex, "19{,}265", "vanderAalst2026", "arXiv:2101.03727", "unvalidated", rm_tex, rp_tex):
        if req_ms not in manuscript:
            errors.append(f"manuscript.tex missing required v2 element: {req_ms}")
    if dec_plain not in tab3:
        errors.append(f"tab_arb_verification.tex missing decoded insn count {dec_plain}")
    if dec_plain not in readme:
        errors.append(f"README.md missing decoded insn count {dec_plain}")
    if dec_plain not in abs_plain:
        errors.append(f"abstract_plain.txt missing decoded insn count {dec_plain}")
    if 'version: "2.0.0"' not in cff:
        errors.append("CITATION.cff missing version 2.0.0")
    if "2.40e-6" not in abs_plain or "hal-05902713" not in abs_plain:
        errors.append("abstract_plain.txt missing v2 radius or hal-05902713")

    # B5: Exact speedup ratio t_cpu_v2 / t_h100 programmatic verification in manuscript.tex
    t_cpu_v2 = float(tm_c["total_wall_s"])
    t_h100 = float(tm_h["total_wall_s"])
    expected_speedup = t_cpu_v2 / t_h100
    expected_speedup_str = str(Decimal.from_float(expected_speedup).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    m_spd = re.search(r"providing an? \$([0-9]+\.[0-9]+)\\times\$ datacenter speedup on H100", manuscript)
    if not m_spd:
        errors.append("manuscript.tex missing H100 speedup ratio literal")
    else:
        printed_spd = float(m_spd.group(1))
        if m_spd.group(1) != expected_speedup_str or abs(printed_spd - expected_speedup) > 0.011:
            errors.append(
                f"H100 speedup ratio mismatch in manuscript.tex: printed {m_spd.group(1)}x vs exact {expected_speedup:.4f}x (expected {expected_speedup_str}x)"
            )

    # Verify wall-clock minute/second consistency across abstract, README, Tab1, Tab2, manuscript
    cpu_min_str = str(Decimal.from_float(t_cpu_v2 / 60.0).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    cpu_sec_plain = f"{float(Decimal.from_float(t_cpu_v2).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)):,.1f}"
    cpu_sec_tex = cpu_sec_plain.replace(",", "{,}")
    for doc_lbl, doc_txt, need in (
        ("abstract_plain.txt", abs_plain, f"{cpu_min_str} min"),
        ("README.md", readme, f"{cpu_min_str} min"),
        ("README.md", readme, f"{cpu_sec_plain} s"),
        ("tab_summary_bounds.tex", tab1, f"${cpu_min_str}\\,\\mathrm{{min}}$"),
        ("tab_shell_decomposition.tex", tab2, f"= {cpu_min_str}\\,\\mathrm{{min}}$"),
        ("manuscript.tex", manuscript, f"${cpu_sec_tex}\\,\\mathrm{{s}}$"),
        ("manuscript.tex", manuscript, f"${cpu_min_str}\\,\\mathrm{{min}}$"),
    ):
        if need not in doc_txt:
            errors.append(f"{doc_lbl} missing exact cold-replay timing '{need}'")

    # Verify extracted PDF text contains core v2 proof numbers & speedup
    if pdf_txt:
        for pdf_req in ("2.40", "1.1887", "1.4874", "84.9727", "0.17864", "hal-05902713", expected_speedup_str, dec_plain):
            if pdf_req not in pdf_txt:
                errors.append(f"Compiled paper/manuscript.pdf text missing expected v2 value: {pdf_req}")

    # Verify untraceable GPU raw Cholesky residual literal is absent
    if "5.114" in manuscript or (pdf_txt and "5.114" in pdf_txt):
        errors.append("Untraceable '5.114' literal found in manuscript/PDF")

    # Verify no inaccurate claim of calling fesetround(FE_DOWNWARD) in clean build
    if "(\\texttt{FE\\_UPWARD}, \\texttt{FE\\_DOWNWARD}, \\texttt{FE\\_TONEAREST})" in manuscript:
        errors.append("Inaccurate FE_DOWNWARD fesetround wording still present in manuscript.tex")

    # Verify accurate 7-file cold-replay provenance.src_sha256 wording (SF-6) & confirmed thesis year
    if "all \\path{src/} source files" in manuscript:
        errors.append("Overstated 'all src/ source files' provenance wording found in manuscript.tex")
    if "provenance.src\\_sha256" not in manuscript or "seven cold-replay pipeline source files" not in manuscript:
        errors.append("manuscript.tex missing exact 7-file provenance.src_sha256 wording")
    if "exact `src/` SHA-256 hashes" in readme:
        errors.append("Overstated 'exact src/ SHA-256 hashes' provenance wording found in README.md")
    if "`provenance.src_sha256`" not in readme or "7 cold-replay pipeline source files" not in readme:
        errors.append("README.md missing exact 7-file provenance.src_sha256 wording")
    if "November 2026" in manuscript or "month   = {November}" in bib:
        errors.append("Unconfirmed 'November' thesis month still present in manuscript.tex or references.bib")

    # Exact outward-rounding literal checks on Open-CPU Cold v2 Table 1, Table 2, & manuscript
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
                errors.append(f"Invalid inward upper bound {label}: printed {m.group(1)} < exact {exact_val!r}")
            elif direction == "ge" and val_frac > exact_frac:
                errors.append(f"Invalid inward lower bound {label}: printed {m.group(1)} > exact {exact_val!r}")
            val_fl = float(val_frac)
            denom = max(abs(float(exact_val)), 1e-30)
            if abs(val_fl - float(exact_val)) / denom > rel_tol:
                errors.append(f"Numeric drift {label}: printed {val_fl} vs exact {exact_val}")

    m_proof = re.search(r"\\begin\{proof\}\[Proof of Theorem~\\ref\{thm:main\}\]([\s\S]*?)\\end\{proof\}", manuscript)
    m_rem = re.search(r"\\begin\{remark\}\[Independent Dual-GPU Cross-Check([\s\S]*?)\\end\{remark\}", manuscript)
    proof_txt = m_proof.group(1) if m_proof else ""
    rem_txt = m_rem.group(1) if m_rem else ""
    if not proof_txt:
        errors.append("Missing Proof of Theorem 1.1 block in manuscript.tex")
    if not rem_txt:
        errors.append("Missing Independent Dual-GPU Cross-Check Remark in manuscript.tex")

    # Table 1 checks
    check_bound(tab1, "Tab1 CPU ||F||", r"\\\|F\(\\bar\{u\}\)\\\|\_\{V\^\*\}\$\s*&\s*\$\\le\s*" + num_pat, rp_c["res_Vstar_hi"], "le", 5e-4)
    check_bound(tab1, "Tab1 CPU K0", r"Inverse operator bound\s*&\s*\$K_0\$\s*&\s*\$\\le\s*" + num_pat, co_c["K0_hi"], "le", 5e-4)
    check_bound(tab1, "Tab1 CPU Y0", r"Radii-polynomial defect\s*&\s*\$Y_0\$\s*&\s*\$\\le\s*" + num_pat, rp_c["Y0_hi"], "le", 5e-4)
    check_bound(tab1, "Tab1 CPU Z1", r"Linear contraction bound\s*&\s*\$Z_1\$\s*&\s*\$\\le\s*" + num_pat, rp_c["Z1_hi"], "le", 5e-4)
    check_bound(tab1, "Tab1 CPU Z2", r"Quadratic bound\s*&\s*\$Z_2\$\s*&\s*\$\\le\s*" + num_pat, rp_c["Z2_hi"], "le", 5e-4)
    check_bound(tab1, "Tab1 CPU lam_Q3", r"\\lambda_\{\\min\}\(Q_3\)\$\s*&\s*\$\\ge\s*" + num_pat, co_c["lam_Q3_lo"], "ge", 5e-5)
    check_bound(tab1, "Tab1 CPU p(r*)", r"Radii polynomial at \$r\^\*\$\s*&\s*\$p\(r\^\*\)\$\s*&\s*\$\\le\s*" + num_pat, rp_c["p_hi"], "le", 5e-4)
    check_bound(tab1, "Tab1 CPU Z1+Z2*r*", r"Contraction factor at \$r\^\*\$\s*&\s*\$Z_1 \+ Z_2 r\^\*\$\s*&\s*\$\\le\s*" + num_pat, rp_c["contraction_hi"], "le", 5e-4)

    # Table 2 checks
    check_bound(tab2, "Tab2 CPU d1_ext", r"\\\|L_\{\\mathrm\{ext\},c\}\\\|_2\s*\\le\s*" + num_pat, co_c["d1_ext"], "le", 5e-4)
    check_bound(tab2, "Tab2 CPU d1_far", r"d_1\^\{\\mathrm\{far\}\}\s*\\le\s*" + num_pat, co_c["d1_far"], "le", 5e-4)
    check_bound(tab2, "Tab2 CPU d1_inf", r"Total tail \$d_1\^\\infty\$\s*&\s*\$V_c \\to V_\\infty\$\s*&\s*\$\\le\s*" + num_pat, co_c["d1_inf"], "le", 5e-4)
    check_bound(tab2, "Tab2 CPU d2_c_inf", r"Core-tail \$d_\{2,c\}\^\\infty\$\s*&\s*\$V_\\infty \\to V_c\$ \(\$A_c\$-weighted\)\s*&\s*\$\\le\s*" + num_pat, co_c["d2_c_inf"], "le", 5e-4)
    check_bound(tab2, "Tab2 CPU d2_col_inf", r"Collar-tail \$d_\{2,\\mathrm\{col\}\}\^\\infty\$\s*&\s*\$V_\\infty \\to V_\{\\mathrm\{col\}\}\$ \(\$W_\{c,\\mathrm\{col\}\}\^T\$-weighted\)\s*&\s*\$\\le\s*" + num_pat, co_c["d2_col_inf"], "le", 5e-4)

    # Proof & Remark checks
    check_bound(proof_txt, "Proof CPU K0", r"K_0\s*=\s*" + num_pat, co_c["K0_hi"], "le", 5e-4)
    check_bound(proof_txt, "Proof CPU Y0", r"Y_0\s*\\le\s*" + num_pat, rp_c["Y0_hi"], "le", 5e-4)
    check_bound(proof_txt, "Proof CPU Z1", r"Z_1\s*\\le\s*" + num_pat, rp_c["Z1_hi"], "le", 5e-4)
    check_bound(proof_txt, "Proof CPU Z2", r"Z_2\s*\\le\s*" + num_pat, rp_c["Z2_hi"], "le", 5e-4)
    check_bound(proof_txt, "Proof CPU p(r*)", r"p\(r\^\*\)\s*\\le\s*" + num_pat, rp_c["p_hi"], "le", 5e-4)
    check_bound(proof_txt, "Proof CPU Z1+Z2*r*", r"Z_1 \+ Z_2 r\^\*\s*\\le\s*" + num_pat, rp_c["contraction_hi"], "le", 5e-4)
    check_bound(rem_txt, "Remark GPU Y0", r"Y_0\s*\\le\s*" + num_pat, rp_h["Y0_hi"], "le", 5e-4)
    check_bound(rem_txt, "Remark GPU Z1", r"Z_1\s*\\le\s*" + num_pat, rp_h["Z1_hi"], "le", 5e-4)
    check_bound(rem_txt, "Remark GPU Z2", r"Z_2\s*\\le\s*" + num_pat, rp_h["Z2_hi"], "le", 5e-4)

    return (len(errors) == 0), errors


def run_self_test_mutants():
    print("=== Running --self-test-mutants (v2.0.0 planted adversarial mutations) ===")
    with open(os.path.join(TEX_DIR, "manuscript.tex")) as f:
        ms = f.read()
    with open(os.path.join(TEX_DIR, "tab_summary_bounds.tex")) as f:
        t1 = f.read()
    with open(os.path.join(PAPER_DIR, "README.md")) as f:
        rd = f.read()
    with open(os.path.join(RES_DIR, "cold_replay_v2", "nagata_Re140_open_cpu_cold_v2_cert.json")) as f:
        cpu_j = f.read()
    with open(os.path.join(RES_DIR, "sm80_a100_sass.json")) as f:
        sass_j = json.load(f)
    sass_leaked = json.loads(json.dumps(sass_j))
    sass_leaked["per_kernel_sass"] = {"_Z" + "18leaked_kernel": {"FFMA": 0}}
    cpu_fma = json.loads(cpu_j); cpu_fma["provenance"]["objdump_unguarded_fma"] = 1
    cpu_uncert = json.loads(cpu_j); cpu_uncert["radii_polynomial"]["certified"] = False
    cpu_bad_ep = json.loads(cpu_j); cpu_bad_ep["radii_polynomial"]["r_minus_cert"] = 1.0e-6; cpu_bad_ep["radii_polynomial"]["r_minus_cert_str"] = "1.0000e-6"
    cpu_bad_src = json.loads(cpu_j); cpu_bad_src["provenance"]["src_sha256"]["src/rump_blas_cap.c"] = "0" * 64

    tok_archive = bytes([122, 101, 110, 111, 100, 111]).decode()
    tok_engine = bytes([84, 101, 110, 115, 111, 114, 67, 65, 80]).decode()
    tok_home = bytes([47, 85, 115, 101, 114, 115, 47]).decode()
    tok_scheme = bytes([79, 122, 97, 107, 105]).decode()

    m_spd = re.search(r"providing an? \$([0-9]+\.[0-9]+)\\times\$ datacenter speedup on H100", ms)
    ms_bad_spd = ms.replace(m_spd.group(0), "providing a $9.99\\times$ datacenter speedup on H100") if m_spd else ms

    mutants = [
        ("Mutant 1: Corrupted CPU K0 in manuscript.tex", {"paper/manuscript.tex": ms.replace("K_0 = 84.9727", "K_0 = 80.0000")}, True, None),
        ("Mutant 2: Inward-rounded CPU p(r*) in Tab1", {"paper/tab_summary_bounds.tex": t1.replace("-9.0835 \\times 10^{-7}", "-9.0840 \\times 10^{-7}")}, True, None),
        ("Mutant 3: Injected banned archive token in README.md", {"README.md": rd + f"\nArchived on {tok_archive}.\n"}, True, None),
        ("Mutant 4: Tampered cold_replay_v2 JSON breaking SHA-256", {"results/cold_replay_v2/nagata_Re140_open_cpu_cold_v2_cert.json": cpu_j + " "}, False, None),
        ("Mutant 5: Non-zero objdump_unguarded_fma=1", {"results/cold_replay_v2/nagata_Re140_open_cpu_cold_v2_cert.json": json.dumps(cpu_fma, indent=2)}, True, None),
        ("Mutant 6: Leaked per_kernel_sass mangled symbol dump", {"results/sm80_a100_sass.json": json.dumps(sass_leaked, indent=2)}, True, None),
        ("Mutant 7: Hardcoded home path in README.md", {"README.md": rd + f"\n{tok_home}example/leak\n"}, True, None),
        ("Mutant 8: Overstated 'first computer-assisted existence proof' in manuscript.tex", {"paper/manuscript.tex": ms + "\n% first computer-assisted existence proof\n"}, True, None),
        ("Mutant 9: Python AST assert injected in src/nagata_prep_arb.py", {"src/nagata_prep_arb.py": "assert True\n"}, True, None),
        ("Mutant 10: certified=False in cold_replay_v2 JSON", {"results/cold_replay_v2/nagata_Re140_open_cpu_cold_v2_cert.json": json.dumps(cpu_uncert, indent=2)}, True, None),
        ("Mutant 11: Closed-source engine name leaked in PDF text", {}, True, f"Sample PDF text mentioning {tok_engine}."),
        ("Mutant 12: Stale speedup ratio in manuscript.tex", {"paper/manuscript.tex": ms_bad_spd}, True, None),
        ("Mutant 13: Non-interior endpoint r_minus_cert=1.0e-6 (p > 0)", {"results/cold_replay_v2/nagata_Re140_open_cpu_cold_v2_cert.json": json.dumps(cpu_bad_ep, indent=2)}, True, None),
        ("Mutant 14: Unrelated GPU scheme token in manuscript.tex", {"paper/manuscript.tex": ms + f"\n% {tok_scheme}\n"}, True, None),
        ("Mutant 15: Tampered src_sha256 binding in cold_replay_v2 JSON", {"results/cold_replay_v2/nagata_Re140_open_cpu_cold_v2_cert.json": json.dumps(cpu_bad_src, indent=2)}, True, None),
        ("Mutant 16: Overstated 'all src/ source files' provenance wording in manuscript.tex", {"paper/manuscript.tex": ms.replace("seven cold-replay pipeline source files", "all \\path{src/} source files")}, True, None),
    ]
    caught = 0
    for name, ov, skip_sha, pdf_ov in mutants:
        ok, errs = run_audit(overrides=ov, skip_sha_for_overrides=skip_sha, pdf_text_override=pdf_ov)
        if not ok:
            caught += 1
            print(f"  [CAUGHT] {name} -> {errs[0]}")
        else:
            print(f"  [MISSED!] {name}")
    print(f"=== Mutant self-test: {caught}/{len(mutants)} caught ===")
    return caught == len(mutants)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test-mutants", action="store_true")
    args = ap.parse_args()

    ok, errs = run_audit()
    if ok:
        print(
            "VERIFY_PAPER_NUMBERS (v2.0.0, python -O"
            + ("O" if sys.flags.optimize >= 2 else "")
            + f" level={sys.flags.optimize}): PASS (0 errors across AST asserts, banned tokens/paths, PDF text, aggregate SASS, src SHA-256 provenance, manifest, Open-CPU Cold v2 + GPU v1 r*=2.40e-6 & B4 interior endpoints, B5 speedup ratio, Tables 1-3, manuscript, abstract, citations, README)"
        )
    else:
        print(f"VERIFY_PAPER_NUMBERS: FAIL ({len(errs)} errors)")
        for e in errs:
            print("  ERROR:", e)
        sys.exit(1)

    if args.self_test_mutants:
        if not run_self_test_mutants():
            sys.exit(1)


if __name__ == "__main__":
    main()
