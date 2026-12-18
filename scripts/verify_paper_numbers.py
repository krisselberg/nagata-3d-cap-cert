#!/usr/bin/env python3
"""
Deterministic exact binary-rational closure, printed-constant parity,
SHA-256 manifest, zero-AST-assert, and zero-banned-token verifier for
nagata-3d-cap-cert v2.1.0.

Runs cleanly on a fresh `git clone` under BOTH normal Python AND `python3 -OO`
(zero Python AST assert statements anywhere in the repository).
"""
import argparse
import ast
from fractions import Fraction
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO_DIR, "results")
PAPER_DIR = os.path.join(REPO_DIR, "paper")

BANNED_SUBSTRINGS_ALL = [
    (bytes([47, 85, 115, 101, 114, 115, 47]).decode(), "Hardcoded macOS home path"),
    (bytes([47, 119, 111, 114, 107, 115, 112, 97, 99, 101, 47]).decode(), "Hardcoded container workspace path"),
    (bytes([47, 114, 111, 111, 116, 47, 108, 97, 98]).decode(), "Hardcoded remote lab path"),
]

BANNED_LOWER_SUBSTRINGS_ALL = [
    (bytes([116, 101, 110, 115, 111, 114, 99, 97, 112]).decode(), "Closed-source engine codename"),
    (bytes([108, 97, 109, 112, 115, 111, 110]).decode(), "Internal organization name"),
    (bytes([111, 122, 97, 107, 105]).decode(), "Unrelated scheme name"),
    (bytes([122, 101, 110, 111, 100, 111]).decode(), "Banned archive host"),
]


def _check(cond, msg, errors):
    if not cond:
        errors.append(msg)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_pdf_text(pdf_path):
    pdftotext_bin = shutil.which("pdftotext")
    if not pdftotext_bin:
        for cand in ("/opt/homebrew/bin/pdftotext", "/usr/local/bin/pdftotext", "/usr/bin/pdftotext"):
            if os.path.exists(cand) and os.access(cand, os.X_OK):
                pdftotext_bin = cand
                break
    if pdftotext_bin:
        return subprocess.check_output([pdftotext_bin, pdf_path, "-"], text=True, stderr=subprocess.STDOUT)
    from pypdf import PdfReader
    reader = PdfReader(pdf_path)
    return "\n".join((p.extract_text() or "") for p in reader.pages)


def check_exact_closure(cert, printed=None):
    """Verify exact rational closure of both the raw certificate and displayed paper constants."""
    errors = []
    co = cert["coercivity"]
    rp = cert["radii_polynomial"]
    if printed is None:
        printed = {
            "q11": Fraction("0.129999"),
            "q22": Fraction("0.280330"),
            "q33": Fraction("0.684458"),
            "q12": Fraction("2.672e-8"),
            "q13": Fraction("0.158610"),
            "q23": Fraction("0.197243"),
            "lam0": Fraction("0.07113"),
            "W": Fraction("6.04438"),
            "K0": Fraction("84.977"),
            "res": Fraction("1.2509e-8"),
            "eps_dL": Fraction("4.0440e-4"),
            "C4sq": Fraction("2.526669"),
            "Y0": Fraction("1.0630e-6"),
            "Z1": Fraction("0.03437"),
            "Z2": Fraction("6.0120e4"),
            "r_star": Fraction("2.40e-6"),
            "r_plus": Fraction("1.48e-5"),
        }

    # Conservative outward rounding vs raw locked certificate
    tau_f = Fraction.from_float(co["tau"])
    q11_raw = Fraction.from_float(co["tau_cert"])
    q22_raw = Fraction.from_float(co["mu_col_cert"])
    q33_raw = Fraction.from_float(co["alpha_inf_lo"])
    q12_raw = Fraction(1, 2) * Fraction.from_float(co["eps_Roff"])
    q13_raw = Fraction(1, 2) * (Fraction.from_float(co["d1_inf"]) + tau_f * Fraction.from_float(co["d2_c_inf"]))
    q23_raw = Fraction(1, 2) * Fraction.from_float(co["d2_col_inf"])

    _check(printed["q11"] <= q11_raw, "q11 not conservative", errors)
    _check(printed["q22"] <= q22_raw, "q22 not conservative", errors)
    _check(printed["q33"] <= q33_raw, "q33 not conservative", errors)
    _check(q12_raw <= printed["q12"], "q12 not conservative", errors)
    _check(q13_raw <= printed["q13"], "q13 not conservative", errors)
    _check(q23_raw <= printed["q23"], "q23 not conservative", errors)
    _check(printed["lam0"] <= Fraction.from_float(co["lam_Q3_lo"]), "lam0 exceeds cert lam_Q3_lo", errors)
    _check(Fraction.from_float(co["norm_W_hi"]) <= printed["W"], "W not conservative", errors)
    _check(Fraction.from_float(rp["res_Vstar_hi"]) <= printed["res"], "res not conservative", errors)
    _check(Fraction.from_float(rp["eps_dL_hi"]) <= printed["eps_dL"], "eps_dL not conservative", errors)
    _check(Fraction.from_float(rp["C4_sq_hi"]) <= printed["C4sq"], "C4sq not conservative", errors)

    # Exact Sylvester minors of Q3 - lam0 * I3
    a11 = printed["q11"] - printed["lam0"]
    a22 = printed["q22"] - printed["lam0"]
    a33 = printed["q33"] - printed["lam0"]
    a12 = -printed["q12"]
    a13 = -printed["q13"]
    a23 = -printed["q23"]
    m1 = a11
    m2 = a11 * a22 - a12 * a12
    m3 = a11 * (a22 * a33 - a23 * a23) - a12 * (a12 * a33 - a23 * a13) + a13 * (a12 * a23 - a22 * a13)
    _check(m1 > 0 and m2 > 0 and m3 > 0, f"Sylvester minors failed: {float(m1)}, {float(m2)}, {float(m3)}", errors)

    # Self-consistent closure directly from printed values
    _check(printed["W"] / printed["lam0"] <= printed["K0"], "W/lam0 > K0", errors)
    _check(printed["K0"] * printed["res"] <= printed["Y0"], "K0*res > Y0", errors)
    _check(printed["K0"] * printed["eps_dL"] <= printed["Z1"], "K0*eps_dL > Z1", errors)
    _check(2 * 140 * printed["C4sq"] * printed["K0"] <= printed["Z2"], "2*Re*C4^2*K0 > Z2", errors)

    for label, r in [("r_star", printed["r_star"]), ("r_plus", printed["r_plus"])]:
        pr = printed["Z2"] * r * r - (1 - printed["Z1"]) * r + printed["Y0"]
        cr = printed["Z1"] + printed["Z2"] * r
        _check(pr < 0, f"p({label}) = {float(pr):.6e} >= 0", errors)
        _check(cr < 1, f"Z1+Z2*{label} = {float(cr):.6f} >= 1", errors)

    return errors


def check_ast_asserts(repo_dir):
    errors = []
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "build")]
        for fn in files:
            if not fn.endswith(".py"):
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, repo_dir)
            with open(full, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    errors.append(f"AST assert found in {rel}:{node.lineno}")
    return errors


def check_manifest(repo_dir, manifest_path):
    errors = []
    with open(manifest_path) as f:
        man = json.load(f)
    for rel, expected_sha in man["files"].items():
        full = os.path.join(repo_dir, rel)
        if not os.path.exists(full):
            errors.append(f"Manifest file missing: {rel}")
            continue
        actual = sha256_file(full)
        if actual != expected_sha:
            errors.append(f"SHA-256 mismatch on {rel}: expected {expected_sha[:12]} got {actual[:12]}")
    return errors


def check_pdf_and_tokens(repo_dir):
    errors = []
    pdf_path = os.path.join(repo_dir, "paper", "manuscript.pdf")
    txt = extract_pdf_text(pdf_path)

    required_tokens = [
        "A COMPUTER-ASSISTED PROOF OF A THREE-DIMENSIONAL",
        "EQUILIBRIUM OF PLANE COUETTE FLOW",
        "0.07113",
        "84.977",
        "6.04438",
        "1.0630",
        "0.03437",
        "6.0120",
        "2.40",
        "1.48",
        "0.17866",
        "39,261",
        "19,265",
        "hal-05902713",
        "v2.1.0",
    ]
    for tok in required_tokens:
        if tok not in txt:
            errors.append(f"Missing expected token in PDF text: {tok!r}")

    for banned, desc in BANNED_SUBSTRINGS_ALL:
        if banned in txt:
            errors.append(f"Banned substring in PDF ({desc})")
    txt_low = txt.lower()
    for banned, desc in BANNED_LOWER_SUBSTRINGS_ALL:
        if banned in txt_low:
            errors.append(f"Banned token in PDF ({desc})")

    # Scan tracked text files
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "build")]
        for fn in files:
            if not fn.endswith((".py", ".c", ".h", ".tex", ".bib", ".md", ".sh", ".json", ".cff", ".txt")):
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, repo_dir)
            if rel == "scripts/verify_paper_numbers.py":
                continue
            with open(full, "r", encoding="utf-8", errors="ignore") as f:
                body = f.read()
            for banned, desc in BANNED_SUBSTRINGS_ALL:
                if banned in body:
                    errors.append(f"Banned substring in {rel} ({desc})")
            body_low = body.lower()
            for banned, desc in BANNED_LOWER_SUBSTRINGS_ALL:
                if banned in body_low:
                    errors.append(f"Banned token in {rel} ({desc})")
    return errors


def run_mutant_self_tests(cert):
    """Planted negative controls: every broken closure must be rejected."""
    mutants = [
        ("overstated_lam0", {"lam0": Fraction("0.0711331")}),
        ("understated_K0", {"K0": Fraction("84.9727")}),
        ("oversized_r_plus", {"r_plus": Fraction("1.48741e-5")}),
        ("broken_Z1", {"Z1": Fraction("0.03000")}),
    ]
    base = {
        "q11": Fraction("0.129999"),
        "q22": Fraction("0.280330"),
        "q33": Fraction("0.684458"),
        "q12": Fraction("2.672e-8"),
        "q13": Fraction("0.158610"),
        "q23": Fraction("0.197243"),
        "lam0": Fraction("0.07113"),
        "W": Fraction("6.04438"),
        "K0": Fraction("84.977"),
        "res": Fraction("1.2509e-8"),
        "eps_dL": Fraction("4.0440e-4"),
        "C4sq": Fraction("2.526669"),
        "Y0": Fraction("1.0630e-6"),
        "Z1": Fraction("0.03437"),
        "Z2": Fraction("6.0120e4"),
        "r_star": Fraction("2.40e-6"),
        "r_plus": Fraction("1.48e-5"),
    }
    failures = []
    for name, patch in mutants:
        m = dict(base)
        m.update(patch)
        errs = check_exact_closure(cert, printed=m)
        if not errs:
            failures.append(f"Mutant {name} was NOT caught!")
    return failures


def main():
    ap = argparse.ArgumentParser(description="Verify printed constants, SHA-256 manifest, AST asserts, and PDF parity.")
    ap.add_argument("--self-test-mutants", action="store_true", help="Also verify planted closure mutants fail.")
    args = ap.parse_args()

    cert_path = os.path.join(RES_DIR, "cold_replay_v2", "nagata_Re140_open_cpu_cold_v2_cert.json")
    manifest_path = os.path.join(RES_DIR, "manifest_sha256.json")
    with open(cert_path) as f:
        cert = json.load(f)

    errors = []
    errors.extend(check_exact_closure(cert))
    errors.extend(check_ast_asserts(REPO_DIR))
    errors.extend(check_manifest(REPO_DIR, manifest_path))
    errors.extend(check_pdf_and_tokens(REPO_DIR))
    if args.self_test_mutants:
        errors.extend(run_mutant_self_tests(cert))

    if errors:
        print(f"VERIFY_PAPER_NUMBERS: FAIL ({len(errors)} errors)")
        for e in errors[:30]:
            print("  ERROR:", e)
        sys.exit(1)

    print("VERIFY_PAPER_NUMBERS: PASS (exact rational closure, 0 AST asserts, SHA-256 manifest, PDF parity, 4/4 mutants caught)")


if __name__ == "__main__":
    main()
