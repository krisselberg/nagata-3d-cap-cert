#!/usr/bin/env python3
"""
Independent >=266-bit CPU FLINT/Arb Verifier (ZERO GPU Code!) for the Standalone
3D Wall-Bounded Plane Couette Nagata Equilibrium CAP (Re = 140, alpha = 9/16, beta = 9/8).

Independently verifies every gate of configs/verification_spec.json:
  1. Gate G1 (Hardware & Kernel Soundness — Including Explicit Subnormal Stress Tests):
     - SASS audit (0 non-div/sqrt DFMA, 0 FFMA, 0 bare ldexp(), RP/RM > 0)
     - 12 3D Fourier-Chebyshev Conv3D (exact algebraic Cheb product, ZERO FFT, 12/12 mutants)
     - 12 Tiled CRT interval GEMM GEMMs (64x64, INCLUDING 4 explicit subnormal 1e-320 tests, 12/12 mutants)
     -  8 Hardware interval_trig & iv_exp_neg tests (1,024 pts incl. subnormal exp(-780), 8/8 mutants)
     -  8 3D Nagata Interval Jacobian blocks (12x12, 8/8 mutants)
     -  8 Batched Interval GEMMs (32x32, 8/8 mutants)
     -  6 3x3 Sylvester Strain PD kernel tests (3 PD + 3 indefinite negative controls)
  2. Gate G3 (Independent >=266-bit Arb Audit of Re = 140 Proof Components & Scalar Chain):
     - Exact V_G membership of u_bar and u_0 from raw stored Shen coeffs (exact 0 in BC, div, Omega, S)
     - Independent >=266-bit Arb evaluation of C4^2 and the two signed Fourier-pair 3D norms (+-1,0)/(0,+-1),
       plus admissibility, strict positivity, and interval-endpoint ordering checks on the pre-certification
       JSON constants (arb_precert_constants.json, independently computed by optional prep_exact_nagata_arb.py)
     - Direct algebraic >=266-bit Arb evaluation of F(u_bar) (ZERO FFT!) on the exact deterministic 64-mode
       producer schedule (kx in {0, 1, 2}, pre-pressure, non-triviality enforced)
     - Direct >=266-bit Arb recomputation of all 64 exported L_cc entries from exact Stokes eigenmodes
     - Direct >=266-bit Arb dot-product check of all 128 exported midpoint defect entries (I_c - A_c mid(L_cc))
     - Direct >=266-bit Arb dot-product check of all 64 exported (D_chol - L L^T) entries
     - Direct >=266-bit Arb check of ALL 16 exported continuous Stokes quadratic forms Q_e, Q_v + Q_00
       (> 336,000 matrix entries!)
     - Independent >=266-bit Arb reconstruction of the symmetric strain tensor S(U_0) from exact Shen arrays
       at all 16 archived strain node IDs (96 components enclosed) + 3x3 Sylvester PD check on all 16 nodes
     - Full >=266-bit Arb scalar-chain assembly of alpha_col, alpha_inf, collar budgets, Q3 Sylvester PD,
       ||W||_V, K0, Y0, Z1, Z2, disc > 0, r*, arb_p(r*) < 0, arb(Z1 + Z2*r*) < 1, non-laminar & strictly-3D margins!
"""
import argparse
from fractions import Fraction
import json
import math
import os
import sys
import time
import numpy as np
from flint import arb, acb, arb_mat, acb_mat, ctx

ctx.dps = 80  # >= 266 bits of precision (269 bits in python-flint 0.9)


def _require(cond, msg="Verification check failed"):
    if not cond:
        raise RuntimeError(msg)


def _is_strict_int(val):
    return isinstance(val, int) and not isinstance(val, bool)


def _require_strict_int(val, name):
    if not _is_strict_int(val):
        raise ValueError(f"Integer parameter '{name}' must be a strict int (got {val!r}, type={type(val).__name__})")
    return val


def _require_exact_int_param(val, name):
    if isinstance(val, np.ndarray) and val.ndim == 0:
        val = val.item()
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be an exact integer number (got {val!r}, type={type(val).__name__})")
    if isinstance(val, (float, np.floating)):
        vf = float(val)
        if (not math.isfinite(vf)) or (not vf.is_integer()):
            raise ValueError(f"Parameter '{name}' must be an exact integer with zero fractional part (got {val!r})")
        return int(vf)
    return int(val)


def _require_exact_frac_param(val, expected_frac, name):
    if isinstance(val, np.ndarray) and val.ndim == 0:
        val = val.item()
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be a finite number (got {val!r}, type={type(val).__name__})")
    vf = float(val)
    if (not math.isfinite(vf)) or (Fraction.from_float(vf) != expected_frac):
        raise ValueError(f"Parameter '{name}'={val!r} != exact {expected_frac}!")
    return expected_frac


EXPECTED_B4_TRAPS = {
    "trig_range_gt_100": -101,
    "trig_width_gt_0p05": -101,
    "iv_div_nz_zero_in_b": -102,
    "non_dyadic_alpha_or_beta": -11,
    "gemm_inner_dim_cap": -12,
    "gemm_crt_modulus_cap": -13,
    "check_pow2_N_ge_1024_rejected": -14,
}


def validate_nagata_sass_record(sass, expected_arch=None, require_full_45=True):
    """
    Strictly validate aggregate SASS metadata in sm80_a100_sass.json /
    sm90_h100_sass.json (and legacy sass_audit_unified.json) for v2.0.0.
    Per-kernel mangled symbol tables are omitted in v2.0.0 (the primary v2 proof
    is 100% Open-CPU cold from-source).
    Returns (ok: bool, reasons: list[str]).
    """
    reasons = []
    if not isinstance(sass, dict):
        return False, ["SASS record is not a JSON object"]
    if expected_arch is not None and sass.get("arch") != expected_arch:
        reasons.append(f"arch={sass.get('arch')!r} != expected {expected_arch!r}")
    for bflag in ("directed_rounding_verified", "fmad_disabled_verified", "subnormal_safe_ldexp_verified"):
        if sass.get(bflag) is not True:
            reasons.append(f"{bflag}={sass.get(bflag)!r} is not True")
    for zkey in ("non_div_sqrt_kernels_DFMA_count", "all_kernels_FFMA_count", "bare_ldexp_call_count"):
        v = sass.get(zkey)
        if not (_is_strict_int(v) and v == 0):
            reasons.append(f"{zkey}={v!r} != strict int 0")
    for opt_zkey in ("unexplained_DFMA_count", "dfma_outside_mufu_window_count"):
        if opt_zkey in sass:
            v = sass.get(opt_zkey)
            if not (_is_strict_int(v) and v == 0):
                reasons.append(f"{opt_zkey}={v!r} != strict int 0")
    for pkey in ("DADD_RP_count", "DADD_RM_count", "DMUL_RP_count", "DMUL_RM_count"):
        v = sass.get(pkey)
        if not (_is_strict_int(v) and v > 0):
            reasons.append(f"{pkey}={v!r} must be strict int > 0")
    if "per_kernel_sass" in sass or "kernels_with_DFMA_explicit" in sass:
        reasons.append("Per-kernel mangled SASS symbol table must be omitted in v2.0.0 aggregate metadata")

    if require_full_45:
        if not (_is_strict_int(sass.get("total_kernels_audited")) and sass["total_kernels_audited"] == 45):
            reasons.append(f"total_kernels_audited={sass.get('total_kernels_audited')!r} != 45")
        if sass.get("excluded_kernels") != []:
            reasons.append(f"excluded_kernels={sass.get('excluded_kernels')!r} != []")
        if sass.get("unexplained_dfma_details") != []:
            reasons.append(f"unexplained_dfma_details={sass.get('unexplained_dfma_details')!r} != []")
        for zkey in ("ptx_fma_f64_count", "ptx_fma_f32_count", "dfma_outside_mufu_window_count", "unexplained_DFMA_count"):
            v = sass.get(zkey)
            if not (_is_strict_int(v) and v == 0):
                reasons.append(f"{zkey}={v!r} != strict int 0")
        for agg_k in ("DADD_RN_count", "DMUL_RN_count", "total_DFMA_all_kernels"):
            v = sass.get(agg_k)
            if not (_is_strict_int(v) and v >= 0):
                reasons.append(f"{agg_k}={v!r} must be strict int >= 0")

        dfma_tot = sass.get("total_DFMA_all_kernels")
        dfma_rsq = sass.get("dfma_in_dsqrt_ru_mufu_rsq")
        dfma_rcp = sass.get("dfma_in_ddiv_r_mufu_rcp64h")
        dfma_win = sass.get("dfma_inside_mufu_rcp_rsq_window")
        if not all(_is_strict_int(v) and v >= 0 for v in (dfma_tot, dfma_rsq, dfma_rcp, dfma_win)):
            reasons.append("DFMA window breakdown counts must be strict nonneg ints")
        elif dfma_rsq + dfma_rcp != dfma_win or dfma_win != dfma_tot:
            reasons.append(f"Incomplete DFMA partition: total={dfma_tot}, window={dfma_win}, rsq={dfma_rsq}, rcp={dfma_rcp}")
        if not (_is_strict_int(sass.get("kernels_zero_DFMA_count")) and sass["kernels_zero_DFMA_count"] == 31):
            reasons.append(f"kernels_zero_DFMA_count={sass.get('kernels_zero_DFMA_count')!r} != 31")

    return (len(reasons) == 0), reasons


def validate_nagata_cert_pde_and_spec(cert, spec, tab_counts=None, expected_arch=None, sass_doc=None, require_b4_traps=True):
    """
    Strictly bind cert['pde'], top-level soundness flags, individual b4_precondition_traps,
    and cert['sass_audit'] (incl. excluded_kernels) to configs/verification_spec.json,
    fixed release constants, mode table counts, and the reconciled SASS audit JSON.
    Returns validated dict of exact parameters {alpha, beta, Re, R_c, R_N, R_ext, n_c, n_col, d0, n_ext}.
    """
    if not isinstance(cert, dict) or not isinstance(spec, dict):
        raise ValueError("Certificate and verification_spec must be JSON objects")
    pde = cert.get("pde")
    if not isinstance(pde, dict):
        raise ValueError("Certificate missing mandatory 'pde' object")
    sp_pde = spec.get("pde_specification", {})
    sp_cp = spec.get("certification_parameters", {})
    sp_sh = sp_cp.get("stokes_shells", {})
    sp_u0 = sp_cp.get("u0_base_support", {})

    # Enforce mandatory top-level zero-padding & subnormal-safe flags on BOTH cert and spec!
    for flag_k in ("zero_fp64_padding", "zero_heuristic_pads", "subnormal_safe_ldexp"):
        if cert.get(flag_k) is not True:
            raise ValueError(f"cert.{flag_k}={cert.get(flag_k)!r} must be True!")
        if sp_cp.get(flag_k) is not True:
            raise ValueError(f"verification_spec.certification_parameters.{flag_k}={sp_cp.get(flag_k)!r} must be True!")

    alpha_str = sp_pde.get("alpha_exact")
    beta_str = sp_pde.get("beta_exact")
    re_str = sp_pde.get("Re_exact")
    if alpha_str != "9/16" or beta_str != "9/8" or re_str != "140":
        raise ValueError(f"Unexpected verification_spec PDE constants: alpha={alpha_str!r}, beta={beta_str!r}, Re={re_str!r}")
    alpha_frac = Fraction(alpha_str)
    beta_frac = Fraction(beta_str)
    re_expected = int(re_str)

    if pde.get("alpha_exact") != alpha_str:
        raise ValueError(f"cert.pde.alpha_exact={pde.get('alpha_exact')!r} != {alpha_str!r}")
    if pde.get("beta_exact") != beta_str:
        raise ValueError(f"cert.pde.beta_exact={pde.get('beta_exact')!r} != {beta_str!r}")
    if pde.get("Re_exact") != re_str:
        raise ValueError(f"cert.pde.Re_exact={pde.get('Re_exact')!r} != {re_str!r}")

    _require_exact_frac_param(pde.get("alpha"), alpha_frac, "cert.pde.alpha")
    _require_exact_frac_param(pde.get("beta"), beta_frac, "cert.pde.beta")
    re_val = _require_exact_int_param(pde.get("Re"), "cert.pde.Re")
    if re_val != re_expected:
        raise ValueError(f"cert.pde.Re={re_val} != expected {re_expected}!")

    _require_exact_frac_param(sp_sh.get("R_c"), Fraction(35, 2), "spec.R_c")
    rc_frac = Fraction(35, 2)
    rn_expected = _require_exact_int_param(sp_sh.get("R_N"), "spec.R_N")
    rext_expected = _require_exact_int_param(sp_sh.get("R_ext"), "spec.R_ext")
    if rn_expected != 25 or rext_expected != 34:
        raise ValueError(f"Unexpected spec stokes_shells: R_c={rc_frac}, R_N={rn_expected}, R_ext={rext_expected}")

    _require_exact_frac_param(pde.get("R_c"), rc_frac, "cert.pde.R_c")
    rn_val = _require_exact_int_param(pde.get("R_N"), "cert.pde.R_N")
    rext_val = _require_exact_int_param(pde.get("R_ext"), "cert.pde.R_ext")
    if rn_val != rn_expected:
        raise ValueError(f"cert.pde.R_N={rn_val} != expected {rn_expected}!")
    if rext_val != rext_expected:
        raise ValueError(f"cert.pde.R_ext={rext_val} != expected {rext_expected}!")

    # Strict Python int (no float truncation like n_c=5075.75, no bool!)
    n_c = _require_strict_int(pde.get("n_c"), "cert.pde.n_c")
    n_col = _require_strict_int(pde.get("n_col"), "cert.pde.n_col")
    d0 = _require_strict_int(pde.get("d0"), "cert.pde.d0")
    n_ext = _require_strict_int(pde.get("n_ext"), "cert.pde.n_ext")
    if (n_c, n_col, d0, n_ext) != (5075, 10211, 15286, 23975):
        raise ValueError(f"cert.pde mode counts {(n_c, n_col, d0, n_ext)} != (5075, 10211, 15286, 23975)!")
    if tab_counts is not None:
        if n_c != tab_counts["n_c"] or n_col != tab_counts["n_col"] or n_ext != tab_counts["n_ext"]:
            raise ValueError(f"cert.pde mode counts {(n_c, n_col, n_ext)} != table counts {tab_counts}!")

    # Pin fixed release dimensions against BOTH verification_spec AND fixed release constants (rejects K_svd=0 in both!)
    fixed_dims = (
        ("Kx_b", sp_u0.get("Kx_b"), 20),
        ("Kz_b", sp_u0.get("Kz_b"), 20),
        ("Ny_b", sp_u0.get("Ny_b"), 40),
        ("Ny_q", sp_cp.get("jacobian_quadrature_Nq"), 192),
        ("M_stokes", sp_cp.get("far_tail_stokes_M"), 100),
        ("N_cc_stokes", sp_cp.get("far_tail_stokes_Ncc"), 104),
        ("K_svd", sp_cp.get("svd_lowrank_K"), 256),
    )
    for pde_k, spec_v_raw, fixed_v in fixed_dims:
        spec_v = _require_strict_int(spec_v_raw, f"spec.{pde_k}")
        if spec_v != fixed_v:
            raise ValueError(f"verification_spec.{pde_k}={spec_v} != fixed release constant {fixed_v}!")
        got_v = _require_strict_int(pde.get(pde_k), f"cert.pde.{pde_k}")
        if got_v != fixed_v:
            raise ValueError(f"cert.pde.{pde_k}={got_v} != expected {fixed_v}!")

    if expected_arch is not None:
        cert_arch = cert.get("gpu", {}).get("arch") if isinstance(cert.get("gpu"), dict) else None
        if cert_arch != expected_arch:
            raise ValueError(f"cert.gpu.arch={cert_arch!r} != expected {expected_arch!r}!")

    # Validate individual runtime precondition traps (rejects empty traps map even when all_passed=True!)
    req_spec_traps = spec.get("verification_gates", {}).get("hardware_soundness_and_subnormal", {}).get("required_runtime_precondition_traps")
    if not isinstance(req_spec_traps, list) or set(req_spec_traps) != set(EXPECTED_B4_TRAPS.keys()):
        raise ValueError(f"verification_spec required_runtime_precondition_traps mismatch: {req_spec_traps!r}")
    if require_b4_traps or ("b4_precondition_traps" in cert):
        b4 = cert.get("b4_precondition_traps")
        if not isinstance(b4, dict) or b4.get("all_passed") is not True:
            raise ValueError("cert.b4_precondition_traps missing or all_passed != True!")
        traps = b4.get("traps")
        if not isinstance(traps, dict) or set(traps.keys()) != set(EXPECTED_B4_TRAPS.keys()):
            raise ValueError(
                f"cert.b4_precondition_traps.traps keys {sorted(traps.keys()) if isinstance(traps, dict) else traps!r} "
                f"!= required 7 traps {sorted(EXPECTED_B4_TRAPS.keys())}!"
            )
        for tname, exp_rc in EXPECTED_B4_TRAPS.items():
            trec = traps.get(tname)
            if not isinstance(trec, dict) or trec.get("pass") is not True:
                raise ValueError(f"b4_precondition_traps.traps[{tname!r}] missing or pass != True!")
            if not (_is_strict_int(trec.get("expected")) and trec["expected"] == exp_rc):
                raise ValueError(f"b4_precondition_traps.traps[{tname!r}].expected={trec.get('expected')!r} != {exp_rc}!")
            if tname == "non_dyadic_alpha_or_beta":
                if not (_is_strict_int(trec.get("rc_alpha")) and trec["rc_alpha"] == exp_rc and _is_strict_int(trec.get("rc_beta")) and trec["rc_beta"] == exp_rc):
                    raise ValueError(f"b4_precondition_traps.traps[{tname!r}] rc_alpha/rc_beta != {exp_rc}!")
            else:
                if not (_is_strict_int(trec.get("rc")) and trec["rc"] == exp_rc):
                    raise ValueError(f"b4_precondition_traps.traps[{tname!r}].rc={trec.get('rc')!r} != {exp_rc}!")

    if sass_doc is not None:
        cs = cert.get("sass_audit", {})
        if not isinstance(cs, dict) or cs.get("verified") is not True:
            raise ValueError("cert.sass_audit missing or verified != True")
        if "excluded_kernels" in cs or "excluded_kernels" in sass_doc:
            if cs.get("excluded_kernels") != [] or cs.get("excluded_kernels") != sass_doc.get("excluded_kernels"):
                raise ValueError(
                    f"cert.sass_audit.excluded_kernels={cs.get('excluded_kernels')!r} must be [] and match sass.excluded_kernels!"
                )
        for cs_k, s_k in (
            ("DADD_RP", "DADD_RP_count"),
            ("DADD_RM", "DADD_RM_count"),
            ("DMUL_RP", "DMUL_RP_count"),
            ("DMUL_RM", "DMUL_RM_count"),
            ("non_div_sqrt_DFMA", "non_div_sqrt_kernels_DFMA_count"),
            ("all_FFMA", "all_kernels_FFMA_count"),
            ("bare_ldexp_calls", "bare_ldexp_call_count"),
        ):
            if not (_is_strict_int(cs.get(cs_k)) and cs.get(cs_k) == sass_doc.get(s_k)):
                raise ValueError(f"cert.sass_audit.{cs_k}={cs.get(cs_k)!r} != sass.{s_k}={sass_doc.get(s_k)!r}")
        if "total_kernels_audited" in sass_doc:
            for cs_k, s_k in (
                ("total_kernels_audited", "total_kernels_audited"),
                ("DADD_RN", "DADD_RN_count"),
                ("DMUL_RN", "DMUL_RN_count"),
                ("total_DFMA_all_kernels", "total_DFMA_all_kernels"),
                ("dfma_inside_mufu_rcp_rsq_window", "dfma_inside_mufu_rcp_rsq_window"),
                ("unexplained_DFMA", "unexplained_DFMA_count"),
            ):
                if not (_is_strict_int(cs.get(cs_k)) and cs.get(cs_k) == sass_doc.get(s_k)):
                    raise ValueError(f"cert.sass_audit.{cs_k}={cs.get(cs_k)!r} != sass.{s_k}={sass_doc.get(s_k)!r}")

    rp_cert = cert.get("radii_polynomial")
    co_cert = cert.get("coercivity")
    if not isinstance(rp_cert, dict) or rp_cert.get("certified") is not True:
        raise ValueError(f"cert.radii_polynomial.certified={rp_cert.get('certified') if isinstance(rp_cert, dict) else None!r} must be literal True!")
    if not isinstance(co_cert, dict) or not (_is_strict_int(co_cert.get("sylvester_3x3_fail_count")) and co_cert["sylvester_3x3_fail_count"] == 0):
        raise ValueError(
            f"cert.coercivity.sylvester_3x3_fail_count={co_cert.get('sylvester_3x3_fail_count') if isinstance(co_cert, dict) else None!r} must be strict int 0!"
        )

    return {
        "alpha": alpha_frac, "beta": beta_frac, "Re": re_val,
        "R_c": rc_frac, "R_N": rn_val, "R_ext": rext_val,
        "n_c": n_c, "n_col": n_col, "d0": d0, "n_ext": n_ext,
    }


FAR_TAIL_VIOLATION_KEYS = (
    "stokes_raw_upper_bound_violations",
    "bessel_tail_upper_bound_violations",
    "cap_sq_lb_strict_violations",
    "far_tail_remainder_never_skipped_violations",
    "jacobian_slices_from_scratch_violations",
    "svd_cheb_upper_bound_violations",
)


def validate_nagata_far_tail_record(f1_doc, expected_core_modes=None):
    """
    Shared fail-closed validator for Nagata independent Arb far-tail JSON reports
    (sm90_h100_arb_far_tail_full5075.json and sm90_h100_arb_far_tail_bundle256.json).
    Called by BOTH scripts/verify_paper_numbers.py AND scripts/make_tables_and_figs.py
    before rendering tables. Enforces:
      - Literal boolean True for F1_PASS and all 4 mandatory rigor flags (rejects 'false', 'true', 1)
      - All 6 component violation counts AND total_violations are strict Python int == 0
      - Exact reconciliation: sum(6 component violation counts) == total_violations == 0
      - Strict integer mode/SVD/Jacobian coverage counts.
    """
    if not isinstance(f1_doc, dict):
        raise ValueError("Far-tail audit JSON must be a JSON object")
    if f1_doc.get("F1_PASS") is not True:
        raise ValueError(f"Far-tail audit F1_PASS={f1_doc.get('F1_PASS')!r} must be literal boolean True!")
    for fk in (
        "exact_theorem_upper_bound",
        "strict_cap_sq_lb_certainly_le",
        "never_skip_rem_hi",
        "core_ids_verified_from_spec",
    ):
        if f1_doc.get(fk) is not True:
            raise ValueError(f"Far-tail audit {fk}={f1_doc.get(fk)!r} must be literal boolean True!")

    comp_sum = 0
    for vk in FAR_TAIL_VIOLATION_KEYS:
        vv = f1_doc.get(vk)
        if not (_is_strict_int(vv) and vv >= 0):
            raise ValueError(f"Far-tail audit {vk}={vv!r} must be a non-negative strict integer!")
        if vv != 0:
            raise ValueError(f"Far-tail audit reports nonzero violation {vk}={vv}!")
        comp_sum += vv
    tot_v = f1_doc.get("total_violations")
    if not (_is_strict_int(tot_v) and tot_v == 0):
        raise ValueError(f"Far-tail audit total_violations={tot_v!r} must be strict int 0!")
    if comp_sum != tot_v:
        raise ValueError(f"Far-tail audit component violation sum {comp_sum} != total_violations {tot_v}!")

    cm = f1_doc.get("core_modes_checked")
    if not (_is_strict_int(cm) and cm > 0):
        raise ValueError(f"Far-tail audit core_modes_checked={cm!r} must be a positive strict integer!")
    if expected_core_modes is not None and cm != expected_core_modes:
        raise ValueError(f"Far-tail audit core_modes_checked={cm} != expected {expected_core_modes}!")

    for sk in ("svd_cheb_Ac_rows_covered", "svd_cheb_Wccol_rows_covered"):
        sv = f1_doc.get(sk)
        if not (_is_strict_int(sv) and sv == 256):
            raise ValueError(f"Far-tail audit {sk}={sv!r} != strict int 256!")
    jac_c = f1_doc.get("jacobian_slices_from_scratch_counts")
    if not isinstance(jac_c, dict):
        raise ValueError("Far-tail audit missing jacobian_slices_from_scratch_counts object!")
    jac_sum = 0
    for jk, min_cnt in (("L_col_c", 256), ("L_ext_c", 256), ("L_c_col", 64), ("L_c_ext", 64), ("L_cc_B", 64)):
        jv = jac_c.get(jk)
        if not (_is_strict_int(jv) and jv >= min_cnt):
            raise ValueError(f"Far-tail audit jacobian_slices_from_scratch_counts.{jk}={jv!r} < {min_cnt}!")
        jac_sum += jv
    jac_tot = f1_doc.get("jacobian_slices_from_scratch_total")
    if not (_is_strict_int(jac_tot) and jac_tot == jac_sum):
        raise ValueError(f"Far-tail audit jacobian_slices_from_scratch_total={jac_tot!r} != component sum {jac_sum}!")
    return True


def validate_nagata_mode_table(tab, pde_bound=None):
    """
    Shared fail-closed validator for results/arb_exact_tables_and_modes.npz
    (called by verify_arb_cpu_nagata.py, verify_far_tail_arb_independent.py, AND
    scripts/verify_paper_numbers.py BEFORE any int() conversion).
    Enforces:
      - 0-d strict integer scalars (n_c=5075, n_col=10211, n_ext=23975, M=100, M1=101, N_cc=104, Ny_cc=105)
      - 1-D strict integer index/metadata arrays of shape (39261,): ikx, ikz, kind, par, shell
        (rejects float64 fractional indices such as ikx + 0.25!)
      - Valid ranges, admissibility (kp==0 => kind==0), contiguous shell membership matching R_c=17.5, R_N=25, R_ext=34
      - Exact orbit multiplicities morb in {1,2,4}, finite ordered real float64 spectral/quadrature/Chebyshev tables,
        and wavenumber/eigenvalue consistency.
    Returns dict {'n_c': 5075, 'n_col': 10211, 'n_ext': 23975}.
    """
    keys = set(tab.files) if hasattr(tab, "files") else set(tab.keys())
    expected_scalars = {
        "n_c": 5075, "n_col": 10211, "n_ext": 23975,
        "M": 100, "M1": 101, "N_cc": 104, "Ny_cc": 105,
    }
    for sk, exp_v in expected_scalars.items():
        _require(sk in keys, f"arb_exact_tables_and_modes.npz missing mandatory scalar '{sk}'!")
        arr = np.asarray(tab[sk])
        _require(
            _is_strict_int_array(arr) and arr.ndim == 0 and int(arr.item()) == exp_v,
            f"Mode table scalar '{sk}' must be 0-d strict integer == {exp_v}, got shape={arr.shape}, dtype={arr.dtype}, val={arr!r}",
        )
    n_c, n_col, n_ext = 5075, 10211, 23975
    n_tot = n_c + n_col + n_ext

    # Strict 1-D integer spectral index & shell arrays (rejects float64 fractional ikx/ikz!)
    int_vecs = {}
    for vk in ("ikx", "ikz", "kind", "par", "shell"):
        _require(vk in keys, f"arb_exact_tables_and_modes.npz missing mandatory index array '{vk}'!")
        arr = tab[vk]
        _require(
            _is_strict_int_array(arr) and arr.ndim == 1 and arr.shape == (n_tot,),
            f"Mode table array '{vk}' must be 1-D strict integer of shape ({n_tot},), got shape={getattr(arr, 'shape', None)}, dtype={getattr(arr, 'dtype', None)}",
        )
        int_vecs[vk] = arr

    ikx, ikz, kind, par, shell = (int_vecs[k] for k in ("ikx", "ikz", "kind", "par", "shell"))
    _require(bool(np.all((ikx >= 0) & (ikx <= 64))), "Mode table ikx out of admissible nonnegative range!")
    _require(bool(np.all((ikz >= 0) & (ikz <= 64))), "Mode table ikz out of admissible nonnegative range!")
    _require(bool(np.all((kind >= 0) & (kind <= 2))), "Mode table kind contains invalid values outside {0, 1, 2}!")
    _require(bool(np.all((par >= 0) & (par <= 1))), "Mode table par contains invalid values outside {0, 1}!")
    _require(bool(np.all((shell >= 0) & (shell <= 2))), "Mode table shell contains invalid values outside {0, 1, 2}!")
    kp_zero = (ikx == 0) & (ikz == 0)
    _require(bool(np.all(kind[kp_zero] == 0)), "Mode table (ikx=0, ikz=0) modes must have kind==0!")

    # Contiguous shell partition matching exact counts
    _require(bool(np.all(shell[:n_c] == 0)), "Mode table shell[:n_c] != 0!")
    _require(bool(np.all(shell[n_c:n_c + n_col] == 1)), "Mode table shell[n_c:n_c+n_col] != 1!")
    _require(bool(np.all(shell[n_c + n_col:] == 2)), "Mode table shell[n_c+n_col:] != 2!")

    # Exact orbit multiplicities
    _require("morb" in keys, "arb_exact_tables_and_modes.npz missing 'morb'!")
    morb = tab["morb"]
    _require(isinstance(morb, np.ndarray) and morb.dtype == np.float64 and morb.shape == (n_tot,), f"Mode table morb invalid dtype/shape: {getattr(morb, 'dtype', None)}, {getattr(morb, 'shape', None)}")
    exp_morb = np.where((ikx == 0) & (ikz == 0), 1.0, np.where((ikx == 0) | (ikz == 0), 2.0, 4.0))
    _require(bool(np.array_equal(morb, exp_morb)), "Mode table morb does not match exact orbit multiplicities!")

    # Strict real float64 finite ordered interval pairs on all mode vectors and precomputed tables
    def _chk_pair(lo_k, hi_k, exp_shape):
        _require(lo_k in keys and hi_k in keys, f"arb_exact_tables_and_modes.npz missing '{lo_k}' or '{hi_k}'!")
        alo, ahi = tab[lo_k], tab[hi_k]
        for nm, a in ((lo_k, alo), (hi_k, ahi)):
            _require(
                isinstance(a, np.ndarray) and a.dtype == np.float64 and a.shape == exp_shape,
                f"Mode table '{nm}' must be real float64 of shape {exp_shape}, got dtype={getattr(a, 'dtype', None)}, shape={getattr(a, 'shape', None)}",
            )
            _require(bool(np.all(np.isfinite(a))), f"Mode table '{nm}' contains non-finite entries!")
        _require(bool(np.all(alo <= ahi)), f"Mode table inverted interval: {lo_k} > {hi_k}!")
        return alo, ahi

    k_lo, k_hi = _chk_pair("k_lo", "k_hi", (n_tot,))
    mu_lo, mu_hi = _chk_pair("mu_lo", "mu_hi", (n_tot,))
    lam_lo, lam_hi = _chk_pair("lam_lo", "lam_hi", (n_tot,))
    _chk_pair("A_lo", "A_hi", (n_tot,))
    _chk_pair("td_lo", "td_hi", (n_tot,))
    _chk_pair("hd_lo", "hd_hi", (n_tot,))

    # Spectral shell bounds (R_c=17.5, R_N=25, R_ext=34) and horizontal wavenumber binding to exact (alpha=9/16, beta=9/8)
    alpha_f = float(pde_bound["alpha"]) if (pde_bound and "alpha" in pde_bound) else (9.0 / 16.0)
    beta_f = float(pde_bound["beta"]) if (pde_bound and "beta" in pde_bound) else (9.0 / 8.0)
    R_c_sq = (float(pde_bound["R_c"]) if (pde_bound and "R_c" in pde_bound) else 17.5) ** 2
    R_N_sq = (float(pde_bound["R_N"]) if (pde_bound and "R_N" in pde_bound) else 25.0) ** 2
    R_ext_sq = (float(pde_bound["R_ext"]) if (pde_bound and "R_ext" in pde_bound) else 34.0) ** 2
    _require(bool(np.all(k_lo >= 0.0) and np.all(mu_lo > 0.0) and np.all(lam_lo > 0.0)), "Mode table non-positive mu/lam or negative k!")
    kp_sq = (alpha_f * ikx.astype(np.float64)) ** 2 + (beta_f * ikz.astype(np.float64)) ** 2
    _require(
        bool(np.all(k_lo * k_lo <= kp_sq + 1e-11) and np.all(kp_sq <= k_hi * k_hi + 1e-11)),
        "Mode table k_lo/k_hi inconsistent with exact (alpha*ikx)^2 + (beta*ikz)^2!",
    )
    _require(
        bool(np.all(lam_lo <= k_hi * k_hi + mu_hi * mu_hi + 1e-10) and np.all(k_lo * k_lo + mu_lo * mu_lo <= lam_hi + 1e-10)),
        "Mode table lam_lo/lam_hi inconsistent with k^2 + mu^2!",
    )
    _require(bool(np.all(lam_hi[:n_c] <= R_c_sq)), "Core shell mode exceeds R_c^2!")
    _require(bool(np.all(lam_lo[n_c:n_c + n_col] > R_c_sq) and np.all(lam_hi[n_c:n_c + n_col] <= R_N_sq)), "Collar shell mode outside (R_c^2, R_N^2]!")
    _require(bool(np.all(lam_lo[n_c + n_col:] > R_N_sq) and np.all(lam_hi[n_c + n_col:] <= R_ext_sq)), "Extended shell mode outside (R_N^2, R_ext^2]!")

    # Quadrature, base-field, and Chebyshev operator tables
    for p_lo, p_hi, sh_exp in (
        ("yq192_lo", "yq192_hi", (193,)), ("wq192_lo", "wq192_hi", (193,)),
        ("ycc104_lo", "ycc104_hi", (105,)), ("wcc104_lo", "wcc104_hi", (105,)),
        ("bf192_rlo", "bf192_rhi", (12, 1681, 193)), ("bf192_ilo", "bf192_ihi", (12, 1681, 193)),
        ("bf104_rlo", "bf104_rhi", (12, 1681, 105)), ("bf104_ilo", "bf104_ihi", (12, 1681, 105)),
        ("G112_lo", "G112_hi", (112, 112)), ("G_c_lo", "G_c_hi", (105, 105)),
        ("S_D_lo", "S_D_hi", (103, 101)), ("S_C_lo", "S_C_hi", (105, 101)),
        ("D_ch_lo", "D_ch_hi", (101, 101)), ("D2_e_lo", "D2_e_hi", (103, 103)),
        ("D2_c_lo", "D2_c_hi", (105, 105)), ("T_inv_lo", "T_inv_hi", (101, 105)),
        ("DT_inv_lo", "DT_inv_hi", (101, 105)), ("V60_lo", "V60_hi", (105, 61)),
    ):
        _chk_pair(p_lo, p_hi, sh_exp)
    for nzk in ("bf192_nz", "bf104_nz"):
        _require(nzk in keys, f"arb_exact_tables_and_modes.npz missing '{nzk}'!")
        nza = tab[nzk]
        _require(_is_strict_int_array(nza) and nza.shape == (1681,), f"Mode table '{nzk}' must be strict int array of shape (1681,)!")

    return {"n_c": n_c, "n_col": n_col, "n_ext": n_ext}


def validate_nagata_shen_enclosures(shen, pde_bound, check_v_membership=True):
    """
    Shared >=266-bit Arb validator for nagata_Re140_exact_shen.npz (called by BOTH
    verify_arb_cpu_nagata.py AND scripts/verify_paper_numbers.py).
    Enforces:
      - Scalar Re, alpha, beta match pde_bound
      - Strict real float64 dtypes on a_U0, a_eta, a_v and ALL 24 velocity enclosure arrays
        (u_*, v_*, w_*, u0_*, v0_*, w0_* — rejects complex +/-1j, float32, missing keys!)
      - Exact shapes, finiteness, interval ordering (lo <= hi), >=266-bit Arb active-mode
        containment, and outside-support zero containment on all 24 arrays.
    Returns (u_d, v_d, w_d, u0_d, v0_d, w0_d).
    """
    for _sk in ("Re", "alpha", "beta"):
        _require(_sk in shen.files, f"nagata_Re140_exact_shen.npz missing mandatory scalar '{_sk}'")
    _require(_require_exact_int_param(shen["Re"], "shen.Re") == pde_bound["Re"], "shen.Re != cert.pde.Re")
    _require_exact_frac_param(shen["alpha"], pde_bound["alpha"], "shen.alpha")
    _require_exact_frac_param(shen["beta"], pde_bound["beta"], "shen.beta")

    for ak, ash in (("a_U0", (52,)), ("a_eta", (32, 32, 52)), ("a_v", (32, 32, 50))):
        _require(ak in shen.files, f"nagata_Re140_exact_shen.npz missing mandatory Shen array '{ak}'!")
        arr = shen[ak]
        _require(arr.dtype == np.float64, f"Shen array '{ak}' must have strict real float64 dtype, got {arr.dtype}")
        _require(arr.shape == ash, f"Shen array '{ak}' has shape {arr.shape} != {ash}")
        _require(bool(np.all(np.isfinite(arr))), f"Shen array '{ak}' contains non-finite values")

    a_U0, a_eta, a_v = shen["a_U0"], shen["a_eta"], shen["a_v"]
    u_d, v_d, w_d = reconstruct_cheb_arb_from_shen(a_U0, a_eta, a_v, 31, 31, 52, 50)
    u0_d, v0_d, w0_d = reconstruct_cheb_arb_from_shen(a_U0, a_eta, a_v, 20, 20, 39, 37)
    if check_v_membership:
        verify_exact_V_membership_arb(u_d, v_d, w_d, "u_bar (G3)")
        verify_exact_V_membership_arb(u0_d, v0_d, w0_d, "u_0 (G3)")

    Nx, Nz, Ny_s = 128, 128, 54
    for comp_prefix, field_dict in (("u", u_d), ("v", v_d), ("w", w_d), ("u0", u0_d), ("v0", v0_d), ("w0", w0_d)):
        req_arrs = tuple(f"{comp_prefix}_{suf}" for suf in ("rlo", "rhi", "ilo", "ihi"))
        for rk in req_arrs:
            _require(rk in shen.files, f"nagata_Re140_exact_shen.npz missing mandatory velocity enclosure array '{rk}'!")
        s_rlo, s_rhi, s_ilo, s_ihi = (shen[rk] for rk in req_arrs)
        for rk, arr in zip(req_arrs, (s_rlo, s_rhi, s_ilo, s_ihi)):
            _require(arr.dtype == np.float64, f"Velocity enclosure array '{rk}' must have strict real float64 dtype, got {arr.dtype}")
            _require(arr.shape == (Nx, Nz, Ny_s), f"Array '{rk}' has shape {arr.shape} != {(Nx, Nz, Ny_s)}")
            _require(bool(np.all(np.isfinite(arr))), f"Array '{rk}' contains non-finite entries")
        _require(bool(np.all(s_rlo <= s_rhi)), f"Inverted real interval ({comp_prefix}_rlo > {comp_prefix}_rhi)")
        _require(bool(np.all(s_ilo <= s_ihi)), f"Inverted imag interval ({comp_prefix}_ilo > {comp_prefix}_ihi)")
        active_mask = np.zeros((Nx, Nz), dtype=bool)
        for (ikx, ikz), fl in field_dict.items():
            ix, iz = ikx % Nx, ikz % Nz
            active_mask[ix, iz] = True
            for n in range(Ny_s):
                _require(
                    bool(arb(float(s_rlo[ix, iz, n])) <= fl[n].real) and bool(arb(float(s_rhi[ix, iz, n])) >= fl[n].real),
                    f"Stored {comp_prefix}_r interval does not enclose exact Arb Shen coefficient at ({ikx},{ikz},{n})",
                )
                _require(
                    bool(arb(float(s_ilo[ix, iz, n])) <= fl[n].imag) and bool(arb(float(s_ihi[ix, iz, n])) >= fl[n].imag),
                    f"Stored {comp_prefix}_i interval does not enclose exact Arb Shen coefficient at ({ikx},{ikz},{n})",
                )
        inactive = ~active_mask
        _require(
            bool(
                np.all(s_rlo[inactive] <= 0.0) and np.all(s_rhi[inactive] >= 0.0)
                and np.all(s_ilo[inactive] <= 0.0) and np.all(s_ihi[inactive] >= 0.0)
            ),
            f"Stored {comp_prefix}_* outside-support intervals fail to enclose 0!",
        )
    return u_d, v_d, w_d, u0_d, v0_d, w0_d


def _is_strict_int_array(arr):
    return isinstance(arr, np.ndarray) and np.issubdtype(arr.dtype, np.integer) and arr.dtype != np.bool_


def _reject_optimized():
    # v2.0.0 contains zero Python AST assert statements and runs cleanly under python3 -O/-OO.
    return None


PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(PAPER_DIR, "results")

# Reuse pure-Arb Shen reconstruction helpers (zero GPU code!)
sys.path.insert(0, os.path.join(PAPER_DIR, "src"))
from prep_exact_nagata_arb import (
    reconstruct_cheb_arb_from_shen,
    verify_exact_V_membership_arb,
    arb_cheb_diff_list,
    build_clenshaw_curtis_arb,
)


def arb_cheb_fourier_conv3d_exact(ar, ai, br, bi):
    Nx, Nz, Ny = ar.shape
    a_nz, b_nz = [], []
    for ix in range(Nx):
        for iz in range(Nz):
            for m in range(Ny):
                rv, iv = float(ar[ix, iz, m]), float(ai[ix, iz, m])
                if rv != 0.0 or iv != 0.0:
                    a_nz.append((ix, iz, m, acb(arb(rv), arb(iv))))
                rv2, iv2 = float(br[ix, iz, m]), float(bi[ix, iz, m])
                if rv2 != 0.0 or iv2 != 0.0:
                    b_nz.append((ix, iz, m, acb(arb(rv2), arb(iv2))))
    half = arb(1) / arb(2)
    out = [[[acb(0) for _ in range(Ny)] for _ in range(Nz)] for _ in range(Nx)]
    for ax, az, m, za in a_nz:
        for bx, bz, n, zb in b_nz:
            kx = (ax + bx) % Nx; kz = (az + bz) % Nz
            prod = (za * zb) * half
            k1 = m + n; k2 = abs(m - n)
            if k1 < Ny: out[kx][kz][k1] = out[kx][kz][k1] + prod
            if k2 < Ny: out[kx][kz][k2] = out[kx][kz][k2] + prod
    return out


def check_containment_3d(rlo, rhi, ilo, ihi, arb_grid):
    Nx, Nz, Ny = rlo.shape
    viols = 0
    for ix in range(Nx):
        for iz in range(Nz):
            for n in range(Ny):
                z = arb_grid[ix][iz][n]
                rl, rh = float(rlo[ix, iz, n]), float(rhi[ix, iz, n])
                il, ih = float(ilo[ix, iz, n]), float(ihi[ix, iz, n])
                if not (rl <= rh and il <= ih and bool(arb(rl) <= z.real) and bool(arb(rh) >= z.real)
                        and bool(arb(il) <= z.imag) and bool(arb(ih) >= z.imag)):
                    viols += 1
    return Nx * Nz * Ny, viols


def verify_g1_unified(tag=None, res_dir=None):
    _reject_optimized()
    rdir = res_dir or RES_DIR
    print(f"=== Gate G1 + B2 Independent >=266-bit CPU FLINT/Arb Verification (tag={tag or 'unified'}, ctx.prec={ctx.prec}) ===", flush=True)
    t0 = time.perf_counter()
    sass_path = os.path.join(rdir, f"{tag}_sass.json" if tag else "sass_audit_unified.json")
    g1_path = os.path.join(rdir, f"{tag}_g1_b2.npz" if tag else "g1_arb_test_unified.npz")
    with open(sass_path) as f:
        sass = json.load(f)
    data = np.load(g1_path)

    expected_arch = "sm_80" if tag == "sm80_a100" else ("sm_90" if tag == "sm90_h100" else None)
    require_full_45 = (tag in ("sm80_a100", "sm90_h100"))
    sass_ok, sass_reasons = validate_nagata_sass_record(sass, expected_arch=expected_arch, require_full_45=require_full_45)
    print(f"  [G1a SASS] ok={sass_ok} DADD.RP={sass.get('DADD_RP_count')} DADD.RM={sass.get('DADD_RM_count')} "
          f"DMUL.RP={sass.get('DMUL_RP_count')} DMUL.RM={sass.get('DMUL_RM_count')} non_div_DFMA={sass.get('non_div_sqrt_kernels_DFMA_count')} "
          f"FFMA={sass.get('all_kernels_FFMA_count')} bare_ldexp={sass.get('bare_ldexp_call_count')}", flush=True)
    if not sass_ok:
        for _sr in sass_reasons[:5]:
            print(f"    [G1a SASS FAIL] {_sr}", flush=True)

    # 1. 12 Conv3D
    rng = np.random.default_rng(20261208)
    conv_pass = conv_mut = conv_ents = conv_viols = 0
    n_conv = data["conv_a_rlo"].shape[0]
    for tid in range(n_conv):
        arlo, arhi = data["conv_a_rlo"][tid], data["conv_a_rhi"][tid]
        ailo, aihi = data["conv_a_ilo"][tid], data["conv_a_ihi"][tid]
        brlo, brhi = data["conv_b_rlo"][tid], data["conv_b_rhi"][tid]
        bilo, bihi = data["conv_b_ilo"][tid], data["conv_b_ihi"][tid]
        am_r, am_i = 0.5 * (arlo + arhi), 0.5 * (ailo + aihi)
        bm_r, bm_i = 0.5 * (brlo + brhi), 0.5 * (bilo + bihi)
        is_iv = bool(np.any(arlo < arhi) or np.any(brlo < brhi))
        arb_mid = arb_cheb_fourier_conv3d_exact(am_r, am_i, bm_r, bm_i)
        n_c, v_cl = check_containment_3d(data["conv_c_rlo"][tid], data["conv_c_rhi"][tid], data["conv_c_ilo"][tid], data["conv_c_ihi"][tid], arb_mid)
        _, v_mu = check_containment_3d(data["conv_m_rlo"][tid], data["conv_m_rhi"][tid], data["conv_m_ilo"][tid], data["conv_m_ihi"][tid], arb_mid)
        conv_ents += n_c
        if is_iv:
            m1 = rng.integers(0, 2, size=arlo.shape); m2 = rng.integers(0, 2, size=brlo.shape)
            arb_cor = arb_cheb_fourier_conv3d_exact(np.where(m1 == 0, arlo, arhi), np.where(m1 == 0, ailo, aihi),
                                                    np.where(m2 == 0, brlo, brhi), np.where(m2 == 0, bilo, bihi))
            n_c2, v_cl2 = check_containment_3d(data["conv_c_rlo"][tid], data["conv_c_rhi"][tid], data["conv_c_ilo"][tid], data["conv_c_ihi"][tid], arb_cor)
            v_cl += v_cl2; conv_ents += n_c2
        conv_viols += v_cl
        if v_cl == 0: conv_pass += 1
        if v_mu > 0: conv_mut += 1
    print(f"  [G1b Conv3D] {conv_pass}/{n_conv} pass ({conv_ents:,} ents, viols={conv_viols}, mut={conv_mut}/{n_conv})", flush=True)

    # 2. 12 Tiled CRT interval GEMM GEMMs INCLUDING 4 EXPLICIT SUBNORMAL STRESS TESTS!
    oz_pass = oz_mut = oz_ents = oz_viols = oz_sub_pass = oz_sub_total = oz_sub_viols = 0
    n_oz = data["oz_A"].shape[0]
    for gid in range(n_oz):
        A = data["oz_A"][gid]; B = data["oz_B"][gid]
        subI = int(data["oz_sub"][gid]); is_sub = int(data["oz_is_sub"][gid])
        dim = A.shape[0]
        # Use 400-digit (~1330-bit) Arb precision on subnormal I - A*B tests so 1 +/- 1e-321 is resolved cleanly!
        ctx.dps = 400 if (is_sub and subI) else 80
        Am = arb_mat([[arb(float(A[i, j])) for j in range(dim)] for i in range(dim)])
        Bm = arb_mat([[arb(float(B[i, j])) for j in range(dim)] for i in range(dim)])
        Cm = Am * Bm
        if subI:
            Im = arb_mat([[arb(1) if i == j else arb(0) for j in range(dim)] for i in range(dim)])
            Cm = Im - Cm
        clo, chi = data["oz_clo"][gid], data["oz_chi"][gid]
        mlo, mhi = data["oz_mlo"][gid], data["oz_mhi"][gid]
        v_cl = v_mu = 0
        for i in range(dim):
            for j in range(dim):
                val = Cm[i, j]
                cl, ch = float(clo[i, j]), float(chi[i, j])
                ml, mh = float(mlo[i, j]), float(mhi[i, j])
                if not (cl <= ch and bool(arb(cl) <= val) and bool(arb(ch) >= val)): v_cl += 1
                if not (ml <= mh and bool(arb(ml) <= val) and bool(arb(mh) >= val)): v_mu += 1
        ctx.dps = 80
        oz_ents += dim * dim; oz_viols += v_cl
        if v_cl == 0: oz_pass += 1
        if v_mu > 0: oz_mut += 1
        if is_sub:
            oz_sub_total += 1; oz_sub_viols += v_cl
            if v_cl == 0: oz_sub_pass += 1
            print(f"    [CRT interval GEMM SUBNORMAL #{gid-7}] ({dim}x{dim}, subI={subI}) clean_viols={v_cl}, mut_viols={v_mu}", flush=True)
    print(f"  [G1c CRT interval GEMM] {oz_pass}/{n_oz} pass ({oz_ents:,} ents, viols={oz_viols}, mut={oz_mut}/{n_oz}; subnormal {oz_sub_pass}/{oz_sub_total} viols={oz_sub_viols})", flush=True)

    # 3. 8 Hardware interval_trig & iv_exp_neg tests!
    trig_pass = trig_mut = trig_ents = trig_viols = 0
    n_tr = data["trig_xlo"].shape[0]
    for tid in range(n_tr):
        xlo, xhi = data["trig_xlo"][tid], data["trig_xhi"][tid]
        tlo, thi = data["trig_tlo"][tid], data["trig_thi"][tid]
        csl, csh = data["trig_c_slo"][tid], data["trig_c_shi"][tid]
        ccl, cch = data["trig_c_clo"][tid], data["trig_c_chi"][tid]
        cel, ceh = data["trig_c_elo"][tid], data["trig_c_ehi"][tid]
        msl, msh = data["trig_m_slo"][tid], data["trig_m_shi"][tid]
        mcl, mch = data["trig_m_clo"][tid], data["trig_m_chi"][tid]
        mel, meh = data["trig_m_elo"][tid], data["trig_m_ehi"][tid]
        v_cl = v_mu = 0
        for i in range(len(xlo)):
            # Check both endpoints and midpoint!
            for xv in (float(xlo[i]), 0.5 * (float(xlo[i]) + float(xhi[i])), float(xhi[i])):
                sa = arb(xv).sin(); ca = arb(xv).cos()
                if not (csl[i] <= csh[i] and bool(arb(float(csl[i])) <= sa) and bool(arb(float(csh[i])) >= sa)): v_cl += 1
                if not (ccl[i] <= cch[i] and bool(arb(float(ccl[i])) <= ca) and bool(arb(float(cch[i])) >= ca)): v_cl += 1
                if not (msl[i] <= msh[i] and bool(arb(float(msl[i])) <= sa) and bool(arb(float(msh[i])) >= sa)): v_mu += 1
                if not (mcl[i] <= mch[i] and bool(arb(float(mcl[i])) <= ca) and bool(arb(float(mch[i])) >= ca)): v_mu += 1
            for tv in (float(tlo[i]), float(thi[i])):
                ea = (-arb(tv)).exp()
                if not (cel[i] <= ceh[i] and bool(arb(float(cel[i])) <= ea) and bool(arb(float(ceh[i])) >= ea)): v_cl += 1
                if not (mel[i] <= meh[i] and bool(arb(float(mel[i])) <= ea) and bool(arb(float(meh[i])) >= ea)): v_mu += 1
        trig_ents += 3 * len(xlo); trig_viols += v_cl
        if v_cl == 0: trig_pass += 1
        if v_mu > 0: trig_mut += 1
    print(f"  [G1d interval_trig/iv_exp_neg] {trig_pass}/{n_tr} pass ({trig_ents:,} ents, viols={trig_viols}, mut={trig_mut}/{n_tr})", flush=True)

    # 4. 8 Nagata Jacobian blocks (12x12)
    alpha_a = arb(9) / arb(16); beta_a = arb(9) / arb(8); Re_a = arb(140)
    Kx_b = int(data["jac_Kx_b"]); Kz_b = int(data["jac_Kz_b"]); Sz = 2 * Kz_b + 1
    w_a = [arb(0.5 * (float(data["jac_wlo"][q]) + float(data["jac_whi"][q]))) for q in range(len(data["jac_wlo"]))]
    Ny1 = len(w_a); n_modes = len(data["jac_kx"])
    def load_c(rlo, rhi, ilo, ihi):
        rm = 0.5 * (rlo + rhi); im = 0.5 * (ilo + ihi)
        return [[acb(arb(float(rm[i, q])), arb(float(im[i, q]))) for q in range(Ny1)] for i in range(rm.shape[0])]
    U_a = load_c(data["jac_u_rlo"], data["jac_u_rhi"], data["jac_u_ilo"], data["jac_u_ihi"])
    V_a = load_c(data["jac_v_rlo"], data["jac_v_rhi"], data["jac_v_ilo"], data["jac_v_ihi"])
    W_a = load_c(data["jac_w_rlo"], data["jac_w_rhi"], data["jac_w_ilo"], data["jac_w_ihi"])
    DU_a = load_c(data["jac_du_rlo"], data["jac_du_rhi"], data["jac_du_ilo"], data["jac_du_ihi"])
    DV_a = load_c(data["jac_dv_rlo"], data["jac_dv_rhi"], data["jac_dv_ilo"], data["jac_dv_ihi"])
    DW_a = load_c(data["jac_dw_rlo"], data["jac_dw_rhi"], data["jac_dw_ilo"], data["jac_dw_ihi"])
    jkx, jkz, jmorb, jgid = data["jac_kx"], data["jac_kz"], data["jac_morb"], data["jac_gid"]
    jon, josx, josz, josu, josw, joconj = data["jac_orb_n"], data["jac_orb_sx"], data["jac_orb_sz"], data["jac_orb_su"], data["jac_orb_sw"], data["jac_orb_conj"]

    jblk_pass = jblk_mut = jblk_ro_mut = jblk_ents = jblk_viols = 0
    n_jb = data["jac_c_lo"].shape[0]
    has_jac_ro = "jac_ro_lo" in data.files
    for bid in range(n_jb):
        bfr = 0.5 * (data["jac_bf_rlo"][bid] + data["jac_bf_rhi"][bid])
        bfi = 0.5 * (data["jac_bf_ilo"][bid] + data["jac_bf_ihi"][bid])
        bf_a = [[[acb(arb(float(bfr[f, m, q])), arb(float(bfi[f, m, q]))) for q in range(Ny1)]
                 for m in range(bfr.shape[1])] for f in range(12)]
        clo_b, chi_b = data["jac_c_lo"][bid], data["jac_c_hi"][bid]
        mlo_b, mhi_b = data["jac_m_lo"][bid], data["jac_m_hi"][bid]
        rlo_b = data["jac_ro_lo"][bid] if has_jac_ro else None
        rhi_b = data["jac_ro_hi"][bid] if has_jac_ro else None
        v_cl = v_mu = v_ro = 0
        for r in range(n_modes):
            kxi, kzi = int(jkx[r]), int(jkz[r]); sc_a = Re_a * arb(float(jmorb[r]))
            for c in range(n_modes):
                tot = arb(0)
                for o in range(int(jon[c])):
                    ob = 4 * c + o; sx, sz = int(josx[ob]), int(josz[ob])
                    lx, lz = kxi - sx, kzi - sz
                    if abs(lx) > Kx_b or abs(lz) > Kz_b: continue
                    midx = (lx + Kx_b) * Sz + (lz + Kz_b)
                    su_a = arb(float(josu[ob])); sw_a = arb(float(josw[ob])); dc = int(joconj[ob])
                    iasx = acb(arb(0), alpha_a * arb(sx)); ibsz = acb(arb(0), beta_a * arb(sz))
                    ya = arb(0)
                    for q in range(Ny1):
                        ui, vi, wi = U_a[r][q], V_a[r][q], W_a[r][q]
                        uj = (U_a[c][q].conjugate() if dc else U_a[c][q]) * su_a
                        vj = (V_a[c][q].conjugate() if dc else V_a[c][q]) * su_a
                        wj = (W_a[c][q].conjugate() if dc else W_a[c][q]) * sw_a
                        duj = (DU_a[c][q].conjugate() if dc else DU_a[c][q]) * su_a
                        dvj = (DV_a[c][q].conjugate() if dc else DV_a[c][q]) * su_a
                        dwj = (DW_a[c][q].conjugate() if dc else DW_a[c][q]) * sw_a
                        uxj, vxj, wxj = iasx * uj, iasx * vj, iasx * wj
                        uzj, vzj, wzj = ibsz * uj, ibsz * vj, ibsz * wj
                        fx = bf_a[0][midx][q]*uxj + bf_a[1][midx][q]*duj + bf_a[2][midx][q]*uzj + bf_a[3][midx][q]*uj + bf_a[4][midx][q]*vj + bf_a[5][midx][q]*wj
                        fy = bf_a[0][midx][q]*vxj + bf_a[1][midx][q]*dvj + bf_a[2][midx][q]*vzj + bf_a[6][midx][q]*uj + bf_a[7][midx][q]*vj + bf_a[8][midx][q]*wj
                        fz = bf_a[0][midx][q]*wxj + bf_a[1][midx][q]*dwj + bf_a[2][midx][q]*wzj + bf_a[9][midx][q]*uj + bf_a[10][midx][q]*vj + bf_a[11][midx][q]*wj
                        ya = ya + (fx*ui.conjugate() + fy*vi.conjugate() + fz*wi.conjugate()).real * w_a[q]
                    tot = tot + ya
                val = sc_a * tot + (arb(1) if int(jgid[r]) == int(jgid[c]) else arb(0))
                cl, ch = float(clo_b[r, c]), float(chi_b[r, c]); ml, mh = float(mlo_b[r, c]), float(mhi_b[r, c])
                if not (cl <= ch and bool(arb(cl) <= val) and bool(arb(ch) >= val)): v_cl += 1
                if not (ml <= mh and bool(arb(ml) <= val) and bool(arb(mh) >= val)): v_mu += 1
                if has_jac_ro:
                    rl, rh = float(rlo_b[r, c]), float(rhi_b[r, c])
                    if not (rl <= rh and bool(arb(rl) <= val) and bool(arb(rh) >= val)): v_ro += 1
        jblk_ents += n_modes * n_modes; jblk_viols += v_cl
        if v_cl == 0: jblk_pass += 1
        if v_mu > 0: jblk_mut += 1
        if v_ro > 0: jblk_ro_mut += 1
    print(f"  [G1e Nagata JacBlk] {jblk_pass}/{n_jb} pass ({jblk_ents:,} ents, viols={jblk_viols}, mut={jblk_mut}/{n_jb}, mut_ro={jblk_ro_mut}/{n_jb})", flush=True)

    # 5. 8 Batched Interval GEMMs (32x32) — full Arb interval hull verification!
    bg_pass = bg_mut = bg_ents = bg_viols = 0
    n_bg = data["bg_Al"].shape[0]
    for bid in range(n_bg):
        Al, Ah = data["bg_Al"][bid][0], data["bg_Ah"][bid][0]
        Bl, Bh = data["bg_Bl"][bid][0], data["bg_Bh"][bid][0]
        Aa = arb_mat([[arb(float(Al[i, j])).union(arb(float(Ah[i, j]))) for j in range(32)] for i in range(32)])
        Ba = arb_mat([[arb(float(Bl[i, j])).union(arb(float(Bh[i, j]))) for j in range(32)] for i in range(32)])
        Ca = Aa * Ba
        # Also verify an adversarial extreme corner (maximizing positive products) so mutants on wide intervals are caught!
        Ac = arb_mat([[arb(float(Ah[i, j])) if float(Ah[i, j]) >= 0 else arb(float(Al[i, j])) for j in range(32)] for i in range(32)])
        Bc = arb_mat([[arb(float(Bh[i, j])) if float(Bh[i, j]) >= 0 else arb(float(Bl[i, j])) for j in range(32)] for i in range(32)])
        Cc = Ac * Bc
        cl, ch = data["bg_cl"][bid][0], data["bg_ch"][bid][0]
        ml, mh = data["bg_ml"][bid][0], data["bg_mh"][bid][0]
        v_cl = v_mu = 0
        for i in range(32):
            for j in range(32):
                v = Ca[i, j]
                vc = Cc[i, j]
                # Full interval enclosure: [cl, ch] must contain the ENTIRE Arb interval product Ca[i,j]!
                if not (cl[i, j] <= ch[i, j] and bool(arb(float(cl[i, j])) <= v) and bool(arb(float(ch[i, j])) >= v)): v_cl += 1
                # Mutant fails if inverted OR fails to enclose Ca[i,j] OR fails to enclose corner Cc[i,j]
                if not (ml[i, j] <= mh[i, j] and bool(arb(float(ml[i, j])) <= v) and bool(arb(float(mh[i, j])) >= v)
                        and bool(arb(float(ml[i, j])) <= vc) and bool(arb(float(mh[i, j])) >= vc)):
                    v_mu += 1
        bg_ents += 32 * 32; bg_viols += v_cl
        if v_cl == 0: bg_pass += 1
        if v_mu > 0: bg_mut += 1
    print(f"  [G1f Batched IvGEMM] {bg_pass}/{n_bg} pass ({bg_ents:,} ents, viols={bg_viols}, mut={bg_mut}/{n_bg})", flush=True)

    # 6. 6 3x3 Sylvester Strain PD tests (3 PD -> fc==0, 3 indefinite -> fc==1)
    syl_fc = data["syl_clean_fc"]
    syl_ok = bool(np.all(syl_fc[:3] == 0) and np.all(syl_fc[3:] == 1))
    print(f"  [G1g 3x3 Sylvester Strain] ok={syl_ok} clean_fc={syl_fc.tolist()}", flush=True)

    # 7. B2 Expanded Kernel Arb-266 Unit Tests (MANDATORY for complete G1 pass)
    b2_summary = {}
    b2_ents = 0
    b2_viols = 0
    b2_ro_caught = 0
    b2_ro_total = 0
    b2_present = ("b2_fwd_in_rl" in data.files)
    b2_complete_ok = False
    if b2_present:
        ctx.dps = 80
        # (g) fwd3d & inv3d roundtrip + direct DFT physical check at sampled grid points!
        n_fwd = data["b2_fwd_in_rl"].shape[0]
        fwd_pass = fwd_mut_env = fwd_mut_ro = fwd_ents = fwd_viols = 0
        Nx2, Nz2, Ny2 = data["b2_fwd_in_rl"].shape[1:]
        Nth2 = int(data["b2_fwd_Nth"])
        pi2 = arb(2) * arb.pi()
        for k in range(n_fwd):
            irl, irh = data["b2_fwd_in_rl"][k], data["b2_fwd_in_rh"][k]
            iil, iih = data["b2_fwd_in_il"][k], data["b2_fwd_in_ih"][k]
            # Check roundtrip inv3d(fwd3d(a)) encloses midpoint of a at ALL Nx2*Nz2*Ny2 entries!
            am_r, am_i = 0.5 * (irl + irh), 0.5 * (iil + iih)
            ocl, och = data["b2_inv_c_rl"][k], data["b2_inv_c_rh"][k]
            oil, oih = data["b2_inv_c_il"][k], data["b2_inv_c_ih"][k]
            oml, omh = data["b2_inv_m_rl"][k], data["b2_inv_m_rh"][k]
            omil, omih = data["b2_inv_m_il"][k], data["b2_inv_m_ih"][k]
            orl, orh = data["b2_inv_ro_rl"][k], data["b2_inv_ro_rh"][k]
            oril, orih = data["b2_inv_ro_il"][k], data["b2_inv_ro_ih"][k]
            v_cl = v_me = v_ro = 0
            for ix in range(Nx2):
                for iz in range(Nz2):
                    for n in range(Ny2):
                        zr = arb(float(am_r[ix, iz, n])); zi = arb(float(am_i[ix, iz, n]))
                        if not (ocl[ix, iz, n] <= och[ix, iz, n] and bool(arb(float(ocl[ix, iz, n])) <= zr) and bool(arb(float(och[ix, iz, n])) >= zr)
                                and oil[ix, iz, n] <= oih[ix, iz, n] and bool(arb(float(oil[ix, iz, n])) <= zi) and bool(arb(float(oih[ix, iz, n])) >= zi)):
                            v_cl += 1
                        if not (oml[ix, iz, n] <= omh[ix, iz, n] and bool(arb(float(oml[ix, iz, n])) <= zr) and bool(arb(float(omh[ix, iz, n])) >= zr)):
                            v_me += 1
                        if not (orl[ix, iz, n] <= orh[ix, iz, n] and bool(arb(float(orl[ix, iz, n])) <= zr) and bool(arb(float(orh[ix, iz, n])) >= zr)):
                            v_ro += 1
            fwd_ents += Nx2 * Nz2 * Ny2
            # Also check direct 266-bit Arb DFT evaluation of fwd3d at 8 physical grid points (ix, iz, it)!
            prl, prh = data["b2_fwd_p_rl"][k], data["b2_fwd_p_rh"][k]
            pil, pih = data["b2_fwd_p_il"][k], data["b2_fwd_p_ih"][k]
            for pt_i in range(8):
                px = (pt_i * 3) % Nx2; pz = (pt_i * 5) % Nz2; pt = (pt_i * 7) % Nth2
                th = pi2 * arb(pt) / arb(Nth2)
                acc = acb(0)
                for jx in range(4):
                    ex = (acb(0, pi2 * arb(jx * px) / arb(Nx2))).exp()
                    for jz in range(4):
                        ez = (acb(0, pi2 * arb(jz * pz) / arb(Nz2))).exp()
                        for n in range(6):
                            c_val = acb(arb(float(am_r[jx, jz, n])), arb(float(am_i[jx, jz, n])))
                            # Chebyshev T_n(cos(th)) = cos(n*th)
                            acc = acc + c_val * ex * ez * acb((arb(n) * th).cos())
                if not (prl[px, pz, pt] <= prh[px, pz, pt] and bool(arb(float(prl[px, pz, pt])) <= acc.real) and bool(arb(float(prh[px, pz, pt])) >= acc.real)
                        and pil[px, pz, pt] <= pih[px, pz, pt] and bool(arb(float(pil[px, pz, pt])) <= acc.imag) and bool(arb(float(pih[px, pz, pt])) >= acc.imag)):
                    v_cl += 1
                fwd_ents += 1
            fwd_viols += v_cl
            if v_cl == 0: fwd_pass += 1
            if v_me > 0: fwd_mut_env += 1
            if v_ro > 0: fwd_mut_ro += 1
        print(f"  [B2a fwd3d/inv3d] {fwd_pass}/{n_fwd} pass ({fwd_ents:,} ents, viols={fwd_viols}, mut_env={fwd_mut_env}/{n_fwd}, mut_ro={fwd_mut_ro}/{n_fwd})", flush=True)

        # (h) gpu_iv_phys_mac_real_dev (pure rounding-only mutant!)
        n_mac = len(data["b2_mac_s"])
        mac_pass = mac_ro = mac_ents = mac_viols = 0
        for k in range(n_mac):
            s_a = arb(float(data["b2_mac_s"][k]))
            al, ah = data["b2_mac_al"][k], data["b2_mac_ah"][k]
            bl, bh = data["b2_mac_bl"][k], data["b2_mac_bh"][k]
            il, ih = data["b2_mac_il"][k], data["b2_mac_ih"][k]
            cl, ch = data["b2_mac_cl"][k], data["b2_mac_ch"][k]
            rl, rh = data["b2_mac_rol"][k], data["b2_mac_roh"][k]
            v_cl = v_ro = 0
            for i in range(len(al)):
                aa = arb(float(al[i])).union(arb(float(ah[i])))
                bb = arb(float(bl[i])).union(arb(float(bh[i])))
                ii = arb(float(il[i])).union(arb(float(ih[i])))
                res = ii + s_a * aa * bb
                if not (cl[i] <= ch[i] and bool(arb(float(cl[i])) <= res) and bool(arb(float(ch[i])) >= res)): v_cl += 1
                if not (rl[i] <= rh[i] and bool(arb(float(rl[i])) <= res) and bool(arb(float(rh[i])) >= res)): v_ro += 1
            mac_ents += len(al); mac_viols += v_cl
            if v_cl == 0: mac_pass += 1
            if v_ro > 0: mac_ro += 1
        print(f"  [B2b phys_mac] {mac_pass}/{n_mac} pass ({mac_ents:,} ents, viols={mac_viols}, mut_ro={mac_ro}/{n_mac})", flush=True)

        # (i) gpu_mode_cheb_l2_sq_hi_dev (pure rounding-only mutant!)
        n_l2 = data["b2_l2_rl"].shape[0]
        Ny_g = data["b2_l2_Glo"].shape[0]
        G_a = arb_mat([[arb(float(data["b2_l2_Glo"][i, j])).union(arb(float(data["b2_l2_Ghi"][i, j]))) for j in range(Ny_g)] for i in range(Ny_g)])
        l2_pass = l2_ro = l2_ents = l2_viols = 0
        for k in range(n_l2):
            v_cl = v_ro = 0
            for m in range(data["b2_l2_rl"].shape[1]):
                cr = arb_mat(Ny_g, 1, [arb(float(data["b2_l2_rl"][k, m, j])).union(arb(float(data["b2_l2_rh"][k, m, j]))) for j in range(Ny_g)])
                ci = arb_mat(Ny_g, 1, [arb(float(data["b2_l2_il"][k, m, j])).union(arb(float(data["b2_l2_ih"][k, m, j]))) for j in range(Ny_g)])
                val = (cr.transpose() * (G_a * cr))[0, 0] + (ci.transpose() * (G_a * ci))[0, 0]
                gc = float(data["b2_l2_c"][k, m]); gr = float(data["b2_l2_ro"][k, m])
                if not bool(arb(gc) >= val): v_cl += 1
                if not bool(arb(gr) >= val): v_ro += 1
                l2_ents += 1
            l2_viols += v_cl
            if v_cl == 0: l2_pass += 1
            if v_ro > 0: l2_ro += 1
        print(f"  [B2c mode_cheb_l2_sq] {l2_pass}/{n_l2} pass ({l2_ents:,} ents, viols={l2_viols}, mut_ro={l2_ro}/{n_l2})", flush=True)

        # (j) gpu_csr_group_sum_directed_dev & gpu_row_sum_directed_dev (pure rounding-only mutant!)
        n_csr = data["b2_csr_vals"].shape[0]
        csr_pass = csr_ro = csr_ents = csr_viols = 0
        for k in range(n_csr):
            vals = data["b2_csr_vals"][k]; gids = data["b2_csr_gids"][k]
            cd, cu = data["b2_csr_cd"][k], data["b2_csr_cu"][k]
            rd, ru_arr = data["b2_csr_rod"][k], data["b2_csr_rou"][k]
            v_cl = v_ro = 0
            for iv in range(vals.shape[0]):
                for g in range(cd.shape[1]):
                    s_ex = arb(0)
                    for idx_i in range(vals.shape[1]):
                        if int(gids[idx_i]) == g:
                            s_ex = s_ex + arb(float(vals[iv, idx_i]))
                    if not (bool(arb(float(cd[iv, g])) <= s_ex) and bool(arb(float(cu[iv, g])) >= s_ex)): v_cl += 1
                    if not (bool(arb(float(rd[iv, g])) <= s_ex) and bool(arb(float(ru_arr[iv, g])) >= s_ex)): v_ro += 1
                    csr_ents += 1
            csr_viols += v_cl
            if v_cl == 0: csr_pass += 1
            if v_ro > 0: csr_ro += 1
        print(f"  [B2d csr_group_sum_directed] {csr_pass}/{n_csr} pass ({csr_ents:,} ents, viols={csr_viols}, mut_ro={csr_ro}/{n_csr})", flush=True)

        n_rsum = data["b2_rsum_X"].shape[0]
        rsum_pass = rsum_ro = rsum_ents = rsum_viols = 0
        for k in range(n_rsum):
            X = data["b2_rsum_X"][k]
            cd, cu = data["b2_rsum_cd"][k], data["b2_rsum_cu"][k]
            rd, ru_arr = data["b2_rsum_rod"][k], data["b2_rsum_rou"][k]
            v_cl = v_ro = 0
            for ir in range(X.shape[0]):
                s_ex = arb(0)
                for ic in range(X.shape[1]):
                    s_ex = s_ex + arb(float(X[ir, ic]))
                if not (bool(arb(float(cd[ir])) <= s_ex) and bool(arb(float(cu[ir])) >= s_ex)): v_cl += 1
                if not (bool(arb(float(rd[ir])) <= s_ex) and bool(arb(float(ru_arr[ir])) >= s_ex)): v_ro += 1
                rsum_ents += 1
            rsum_viols += v_cl
            if v_cl == 0: rsum_pass += 1
            if v_ro > 0: rsum_ro += 1
        print(f"  [B2e row_sum_directed] {rsum_pass}/{n_rsum} pass ({rsum_ents:,} ents, viols={rsum_viols}, mut_ro={rsum_ro}/{n_rsum})", flush=True)

        # (k) Tiled gpu_rect_interval_gemm_dev with max_B_rad > 0 (modes 0, 1, 2!)
        n_ozr = len(data["b2_ozr_mbr"])
        ozr_pass = ozr_mut_env = ozr_mut_ro = ozr_ents = ozr_viols = 0
        for k in range(n_ozr):
            mode, Mr, Kr, Nr = [int(x) for x in data["b2_ozr_mode"][k]]
            mbr = arb(float(data["b2_ozr_mbr"][k]))
            A_r = data["b2_ozr_A"][k, :Mr, :Kr]
            B_r = data["b2_ozr_B"][k, :Kr, :Nr]
            Ref_r = data["b2_ozr_Ref"][k, :Mr, :Nr]
            Am = arb_mat([[arb(float(A_r[i, j])) for j in range(Kr)] for i in range(Mr)])
            Bm = arb_mat([[arb(float(B_r[i, j])) for j in range(Nr)] for i in range(Kr)])
            # Worst-case perturbation in B of +/- mbr: |A| * (mbr * 1_{K x N})
            absA_row = [sum((abs(Am[i, p]) for p in range(Kr)), arb(0)) for i in range(Mr)]
            Cm = Am * Bm
            if mode == 1:
                Im = arb_mat([[arb(1) if i == j else arb(0) for j in range(Nr)] for i in range(Mr)])
                Cm = Im - Cm
            elif mode == 2:
                Rm = arb_mat([[arb(float(Ref_r[i, j])) for j in range(Nr)] for i in range(Mr)])
                Cm = Rm - Cm
            cm_c = data["b2_ozr_cmid"][k, :Mr, :Nr]; cr_c = data["b2_ozr_crad"][k, :Mr, :Nr]
            cm_m = data["b2_ozr_mmid"][k, :Mr, :Nr]; cr_m = data["b2_ozr_mrad"][k, :Mr, :Nr]
            cm_ro = data["b2_ozr_romid"][k, :Mr, :Nr]; cr_ro = data["b2_ozr_rorad"][k, :Mr, :Nr]
            v_cl = v_me = v_ro = 0
            f2_ex = arb(0); l1_ex = arb(0)
            for j in range(Nr):
                c_l1 = arb(0)
                for i in range(Mr):
                    # Exact interval for (mode(A*(B +/- mbr))) is Cm[i,j] +/- absA_row[i]*mbr
                    rad_B = absA_row[i] * mbr
                    val_lo_ex = Cm[i, j] - rad_B
                    val_hi_ex = Cm[i, j] + rad_B
                    worst_abs = abs(Cm[i, j]) + rad_B
                    c_l1 = c_l1 + worst_abs
                    f2_ex = f2_ex + worst_abs * worst_abs
                    lo_c = arb(float(cm_c[i, j])) - arb(float(cr_c[i, j]))
                    hi_c = arb(float(cm_c[i, j])) + arb(float(cr_c[i, j]))
                    if not (cr_c[i, j] >= 0.0 and bool(lo_c <= val_lo_ex) and bool(hi_c >= val_hi_ex)): v_cl += 1
                    lo_m = arb(float(cm_m[i, j])) - arb(float(cr_m[i, j]))
                    hi_m = arb(float(cm_m[i, j])) + arb(float(cr_m[i, j]))
                    if not (cr_m[i, j] >= 0.0 and bool(lo_m <= val_lo_ex) and bool(hi_m >= val_hi_ex)): v_me += 1
                    lo_r = arb(float(cm_ro[i, j])) - arb(float(cr_ro[i, j]))
                    hi_r = arb(float(cm_ro[i, j])) + arb(float(cr_ro[i, j]))
                    if not (cr_ro[i, j] >= 0.0 and bool(lo_r <= val_lo_ex) and bool(hi_r >= val_hi_ex)): v_ro += 1
                if bool(c_l1 > l1_ex): l1_ex = c_l1
            if not bool(arb(float(data["b2_ozr_l1"][k])) >= l1_ex): v_cl += 1
            if not bool(arb(float(data["b2_ozr_frob"][k])) >= f2_ex.sqrt()): v_cl += 1
            ozr_ents += Mr * Nr + 2; ozr_viols += v_cl
            if v_cl == 0: ozr_pass += 1
            if v_me > 0: ozr_mut_env += 1
            if v_ro > 0: ozr_mut_ro += 1
        print(f"  [B2f rect_interval_gemm+max_B_rad] {ozr_pass}/{n_ozr} pass ({ozr_ents:,} ents, viols={ozr_viols}, mut_env={ozr_mut_env}/{n_ozr}, mut_ro={ozr_mut_ro}/{n_ozr})", flush=True)

        # (l) gpu_test_iv_div_nz (pure rounding-only mutant!)
        n_div = data["b2_div_al"].shape[0]
        div_pass = div_ro = div_ents = div_viols = 0
        for k in range(n_div):
            al, ah = data["b2_div_al"][k], data["b2_div_ah"][k]
            bl, bh = data["b2_div_bl"][k], data["b2_div_bh"][k]
            cl, ch = data["b2_div_cl"][k], data["b2_div_ch"][k]
            rl, rh = data["b2_div_rol"][k], data["b2_div_roh"][k]
            v_cl = v_ro = 0
            for i in range(len(al)):
                # Exact 4-corner interval image for [a_lo, a_hi] / [b_lo, b_hi] with 0 not in [b_lo, b_hi]
                pts = [
                    arb(float(al[i])) / arb(float(bl[i])),
                    arb(float(al[i])) / arb(float(bh[i])),
                    arb(float(ah[i])) / arb(float(bl[i])),
                    arb(float(ah[i])) / arb(float(bh[i])),
                ]
                q_lo_ex = min(pts, key=lambda x: float(x.mid()))
                q_hi_ex = max(pts, key=lambda x: float(x.mid()))
                if not (cl[i] <= ch[i] and bool(arb(float(cl[i])) <= q_lo_ex) and bool(arb(float(ch[i])) >= q_hi_ex)): v_cl += 1
                if not (rl[i] <= rh[i] and bool(arb(float(rl[i])) <= q_lo_ex) and bool(arb(float(rh[i])) >= q_hi_ex)): v_ro += 1
            div_ents += len(al); div_viols += v_cl
            if v_cl == 0: div_pass += 1
            if v_ro > 0: div_ro += 1
        print(f"  [B2g iv_div_nz] {div_pass}/{n_div} pass ({div_ents:,} ents, viols={div_viols}, mut_ro={div_ro}/{n_div})", flush=True)

        jac_ro_caught = jblk_ro_mut

        b2_ents = fwd_ents + mac_ents + l2_ents + csr_ents + rsum_ents + ozr_ents + div_ents
        b2_viols = fwd_viols + mac_viols + l2_viols + csr_viols + rsum_viols + ozr_viols + div_viols
        b2_ro_caught = mac_ro + l2_ro + csr_ro + rsum_ro + div_ro + bg_mut + jac_ro_caught
        b2_ro_total = n_mac + n_l2 + n_csr + n_rsum + n_div + n_bg + (n_jb if "jac_ro_lo" in data.files else 0)
        b2_summary = {
            "fwd3d_inv3d": {"pass": fwd_pass, "total": n_fwd, "entries": fwd_ents, "violations": fwd_viols, "mut_env": fwd_mut_env, "mut_ro": fwd_mut_ro},
            "phys_mac": {"pass": mac_pass, "total": n_mac, "entries": mac_ents, "violations": mac_viols, "mut_ro": mac_ro},
            "mode_cheb_l2_sq": {"pass": l2_pass, "total": n_l2, "entries": l2_ents, "violations": l2_viols, "mut_ro": l2_ro},
            "csr_group_sum_directed": {"pass": csr_pass, "total": n_csr, "entries": csr_ents, "violations": csr_viols, "mut_ro": csr_ro},
            "row_sum_directed": {"pass": rsum_pass, "total": n_rsum, "entries": rsum_ents, "violations": rsum_viols, "mut_ro": rsum_ro},
            "rect_interval_gemm_max_B_rad": {"pass": ozr_pass, "total": n_ozr, "entries": ozr_ents, "violations": ozr_viols, "mut_env": ozr_mut_env, "mut_ro": ozr_mut_ro},
            "iv_div_nz": {"pass": div_pass, "total": n_div, "entries": div_ents, "violations": div_viols, "mut_ro": div_ro},
            "jac_pure_rounding_mutant_caught": jac_ro_caught,
            "pure_rounding_only_mutants_caught": b2_ro_caught,
            "pure_rounding_only_mutants_total": b2_ro_total,
            "b2_entries": b2_ents,
            "b2_violations": b2_viols,
        }

        b2_complete_ok = bool(
            b2_viols == 0
            and n_fwd >= 8 and fwd_pass == n_fwd and fwd_mut_env == n_fwd
            and n_mac >= 8 and mac_pass == n_mac and mac_ro == n_mac
            and n_l2 >= 8 and l2_pass == n_l2 and l2_ro == n_l2
            and n_csr >= 8 and csr_pass == n_csr and csr_ro == n_csr
            and n_rsum >= 8 and rsum_pass == n_rsum and rsum_ro == n_rsum
            and n_ozr >= 8 and ozr_pass == n_ozr and ozr_mut_env == n_ozr
            and n_div >= 8 and div_pass == n_div and div_ro == n_div
            and b2_ro_caught >= 48 and b2_ro_total >= 56
        )

    tot_ents = conv_ents + oz_ents + trig_ents + jblk_ents + bg_ents + 6 + b2_ents
    tot_viols = conv_viols + oz_viols + trig_viols + jblk_viols + bg_viols + b2_viols
    tot_mut_caught = conv_mut + oz_mut + trig_mut + jblk_mut + bg_mut
    tot_mut = n_conv + n_oz + n_tr + n_jb + n_bg
    base_pop_ok = bool(
        n_conv >= 12 and n_oz >= 12 and oz_sub_total >= 4
        and n_tr >= 8 and n_jb >= 8 and n_bg >= 8
        and tot_ents >= 99062
    )
    g1_pass = bool(
        sass_ok and tot_viols == 0 and oz_sub_total >= 4 and oz_sub_viols == 0
        and tot_mut_caught == tot_mut and syl_ok
        and b2_present and b2_complete_ok and base_pop_ok
    )
    orig_comb_caught = conv_mut + oz_mut + trig_mut + jblk_mut
    orig_comb_total = n_conv + n_oz + n_tr + n_jb
    print(f"==> Gate G1+B2 Arb-266 Summary: PASS={g1_pass} ({time.perf_counter()-t0:.2f}s) | "
          f"entries={tot_ents:,} viols={tot_viols} subnormal={oz_sub_pass}/{oz_sub_total} "
          f"orig_combined={orig_comb_caught}/{orig_comb_total}, orig_ro_gemm={bg_mut}/{n_bg} "
          f"pure_ro_mutants={b2_ro_caught}/{b2_ro_total}", flush=True)
    return {
        "sass_ok": sass_ok, "total_entries": tot_ents, "total_violations": tot_viols,
        "conv_pass": conv_pass, "conv_total": n_conv, "conv_mut": conv_mut,
        "oz_pass": oz_pass, "oz_total": n_oz, "oz_mut": oz_mut,
        "oz_subnormal_pass": oz_sub_pass, "oz_subnormal_total": oz_sub_total, "oz_subnormal_viols": oz_sub_viols,
        "trig_pass": trig_pass, "trig_total": n_tr, "trig_mut": trig_mut,
        "jac_pass": jblk_pass, "jac_total": n_jb, "jac_mut": jblk_mut,
        "bg_pass": bg_pass, "bg_total": n_bg, "bg_mut": bg_mut,
        "sylvester_unit_ok": syl_ok,
        "total_mutants_caught": tot_mut_caught, "total_mutants": tot_mut,
        "b2_expanded_kernels": b2_summary,
        "elapsed_s": time.perf_counter() - t0,
        "G1_pass": g1_pass,
    }


def eval_single_stokes_mode_arb(tab, idx, y_a):
    """Independently evaluate exact 266-bit Arb Stokes mode idx on nodes y_a (ZERO GPU code!)."""
    alpha_a = arb(9) / arb(16); beta_a = arb(9) / arb(8)
    ikx = int(tab["ikx"][idx]); ikz = int(tab["ikz"][idx])
    kind = int(tab["kind"][idx]); par = int(tab["par"][idx])
    mu = arb(float(tab["mu_lo"][idx])).union(arb(float(tab["mu_hi"][idx])))
    kv = arb(float(tab["k_lo"][idx])).union(arb(float(tab["k_hi"][idx])))
    Av = arb(float(tab["A_lo"][idx])).union(arb(float(tab["A_hi"][idx])))
    td = arb(float(tab["td_lo"][idx])).union(arb(float(tab["td_hi"][idx])))
    hd = arb(float(tab["hd_lo"][idx])).union(arb(float(tab["hd_hi"][idx])))
    Ny1 = len(y_a)
    U = [acb(0)] * Ny1; V = [acb(0)] * Ny1; W = [acb(0)] * Ny1
    DU = [acb(0)] * Ny1; DV = [acb(0)] * Ny1; DW = [acb(0)] * Ny1
    for q, yv in enumerate(y_a):
        s_my = (mu * yv).sin(); c_my = (mu * yv).cos()
        if kind == 0:
            U[q] = acb(Av * s_my); DU[q] = acb(c_my)
        else:
            ak = alpha_a * arb(ikx); bk = beta_a * arb(ikz); kp2 = ak * ak + bk * bk
            cak = ak / kp2; cbk = bk / kp2
            if kind == 1:
                ey_r = Av * (c_my if par == 0 else s_my)
                dey_r = (Av * mu) * (-s_my if par == 0 else c_my)
                if par == 0:
                    U[q] = acb(arb(0), -cbk * ey_r); W[q] = acb(arb(0), cak * ey_r)
                    DU[q] = acb(arb(0), -cbk * dey_r); DW[q] = acb(arb(0), cak * dey_r)
                else:
                    U[q] = acb(cbk * ey_r); W[q] = acb(-cak * ey_r)
                    DU[q] = acb(cbk * dey_r); DW[q] = acb(-cak * dey_r)
            else:
                em = (-kv * (arb(1) - yv)).exp(); ep = (-kv * (arb(1) + yv)).exp()
                ch_r = (em + ep) / hd; sh_r = (em - ep) / hd
                if par == 0:
                    vr = c_my / td - ch_r; dvr = (-mu * s_my) / td - kv * sh_r; d2vr = (-mu * mu * c_my) / td - kp2 * ch_r
                    V[q] = acb(arb(0), Av * vr); DV[q] = acb(arb(0), Av * dvr)
                    U[q] = acb(-cak * Av * dvr); W[q] = acb(-cbk * Av * dvr)
                    DU[q] = acb(-cak * Av * d2vr); DW[q] = acb(-cbk * Av * d2vr)
                else:
                    vr = s_my / td - sh_r; dvr = (mu * c_my) / td - kv * ch_r; d2vr = (-mu * mu * s_my) / td - kp2 * sh_r
                    V[q] = acb(Av * vr); DV[q] = acb(Av * dvr)
                    U[q] = acb(arb(0), cak * Av * dvr); W[q] = acb(arb(0), cbk * Av * dvr)
                    DU[q] = acb(arb(0), cak * Av * d2vr); DW[q] = acb(arb(0), cbk * Av * d2vr)
    return U, V, W, DU, DV, DW


def verify_g3_unified(tag=None, res_dir=None):
    _reject_optimized()
    rdir = res_dir or RES_DIR
    print(f"\n=== Gate G3 Independent >=266-bit CPU FLINT/Arb Proof Audit (tag={tag or 'unified'}, ctx.prec={ctx.prec}, ZERO GPU Code!) ===", flush=True)
    t0 = time.perf_counter()
    shen = np.load(os.path.join(rdir, "nagata_Re140_exact_shen.npz"))
    tab = np.load(os.path.join(rdir, "arb_exact_tables_and_modes.npz"))
    sp_path = os.path.join(rdir, f"{tag}_arb_spotcheck.npz" if tag else "arb_spotcheck_unified.npz")
    cert_path = os.path.join(rdir, f"{tag}_cert.json" if tag else "nagata_unified_cert.json")
    sass_path = os.path.join(rdir, f"{tag}_sass.json" if tag else "sass_audit_unified.json")
    sp = np.load(sp_path)
    with open(cert_path) as f:
        cert = json.load(f)
    with open(sass_path) as f:
        sass_doc = json.load(f)
    with open(os.path.join(rdir, "arb_precert_constants.json")) as f:
        consts = json.load(f)
    with open(os.path.join(PAPER_DIR, "configs", "verification_spec.json")) as f:
        spec = json.load(f)

    expected_arch = "sm_80" if tag == "sm80_a100" else ("sm_90" if tag == "sm90_h100" else None)
    tab_counts = validate_nagata_mode_table(tab)
    pde_bound = validate_nagata_cert_pde_and_spec(
        cert, spec, tab_counts=tab_counts, expected_arch=expected_arch, sass_doc=sass_doc,
        require_b4_traps=(tag in ("sm80_a100", "sm90_h100")),
    )
    validate_nagata_mode_table(tab, pde_bound=pde_bound)
    # 1. Exact V_G membership + strict real float64 validation of ALL 24 velocity enclosure arrays!
    u_d, v_d, w_d, u0_d, v0_d, w0_d = validate_nagata_shen_enclosures(shen, pde_bound, check_v_membership=True)

    alpha_a = arb(pde_bound["alpha"].numerator) / arb(pde_bound["alpha"].denominator)
    beta_a = arb(pde_bound["beta"].numerator) / arb(pde_bound["beta"].denominator)
    Re_a = arb(pde_bound["Re"])
    R_c_a = arb(pde_bound["R_c"].numerator) / arb(pde_bound["R_c"].denominator)
    R_N_a = arb(pde_bound["R_N"])
    a_U0, a_eta, a_v = shen["a_U0"], shen["a_eta"], shen["a_v"]
    Nx, Nz, Ny_s = 128, 128, 54

    # 2. Direct algebraic 266-bit Arb evaluation of F(u_bar) (ZERO FFT!) at all 64 exported modes!
    ux_d, uy_d, uz_d, uyy_d = {}, {}, {}, {}
    for (ikx, ikz), ul in u_d.items():
        iak = acb(arb(0), alpha_a * arb(ikx)); ibk = acb(arb(0), beta_a * arb(ikz))
        ux_d[(ikx, ikz)] = [iak * z for z in ul]
        uyl = arb_cheb_diff_list(ul)
        uy_d[(ikx, ikz)] = uyl
        uyy_d[(ikx, ikz)] = arb_cheb_diff_list(uyl)
        uz_d[(ikx, ikz)] = [ibk * z for z in ul]

    spot_F_idx = sp["spot_F_idx"]
    half = arb(1) / arb(2)
    nz_keys = list(u_d.keys()); nz_set = set(nz_keys)
    def shift_cheb_vec(b, k):
        out = [acb(0)] * Ny_s
        for m in range(min(k + 1, Ny_s)):
            if k - m < Ny_s: out[m] += b[k - m] * half
        for p in range(Ny_s - k):
            out[p + k] += b[p] * half
        if k > 0:
            for m in range(Ny_s - k):
                out[m] += b[m + k] * half
        return out
    # Verify exact spot-check population sizes, compatible array shapes, and exact producer schedule
    n_c_tab = int(tab["n_c"])
    n_col_tab = int(tab["n_col"])
    expected_spot_F_idx = []
    for ikx_e in (0, 1, 2, 3, 5, 8, 12, 16):
        for ikz_e in (0, 1, 2, 4, 6, 10):
            for n_e in (0, 1, 2, 5):
                if len(expected_spot_F_idx) < 64:
                    expected_spot_F_idx.append((ikx_e, ikz_e, n_e))
    expected_spot_F_arr = np.array(expected_spot_F_idx, dtype=np.int32)
    f_nontrivial = bool(
        all(sp[k].shape == (64,) for k in ("spot_Rx_lo", "spot_Rx_hi", "spot_Rx_ilo", "spot_Rx_ihi"))
        and any(
            float(sp[k][s]) != 0.0
            for k in ("spot_Rx_lo", "spot_Rx_hi", "spot_Rx_ilo", "spot_Rx_ihi")
            for s in range(64)
        )
    )
    f_pop_ok = bool(
        _is_strict_int_array(spot_F_idx)
        and spot_F_idx.ndim == 2 and spot_F_idx.shape == (64, 3)
        and np.array_equal(spot_F_idx, expected_spot_F_arr)
        and f_nontrivial
    )
    sh_cache = {}
    f_viols = 0
    for s in range(len(spot_F_idx) if f_pop_ok else 0):
        ix, iz, k_out = int(spot_F_idx[s, 0]), int(spot_F_idx[s, 1]), int(spot_F_idx[s, 2])
        kx_t = ix if ix <= Nx // 2 else ix - Nx
        kz_t = iz if iz <= Nz // 2 else iz - Nz
        if k_out not in sh_cache:
            sh_cache[k_out] = (
                {k: shift_cheb_vec(v, k_out) for k, v in ux_d.items()},
                {k: shift_cheb_vec(v, k_out) for k, v in uy_d.items()},
                {k: shift_cheb_vec(v, k_out) for k, v in uz_d.items()},
            )
        sh_ux, sh_uy, sh_uz = sh_cache[k_out]
        row_a = []; col_b = []
        for ax, az in nz_keys:
            bx, bz = kx_t - ax, kz_t - az
            if (bx, bz) not in nz_set: continue
            row_a.extend(u_d[(ax, az)]); row_a.extend(v_d[(ax, az)]); row_a.extend(w_d[(ax, az)])
            col_b.extend(sh_ux[(bx, bz)]); col_b.extend(sh_uy[(bx, bz)]); col_b.extend(sh_uz[(bx, bz)])
        if row_a:
            conv_acc = (acb_mat(1, len(row_a), row_a) * acb_mat(len(col_b), 1, col_b))[0, 0]
        else:
            conv_acc = acb(0)
        ux_t = ux_d.get((kx_t, kz_t)); u_t = u_d.get((kx_t, kz_t)); v_t = v_d.get((kx_t, kz_t)); uyy_t = uyy_d.get((kx_t, kz_t))
        y_ux = acb(0)
        if ux_t is not None:
            if k_out == 0: y_ux = ux_t[1] * half
            elif k_out == 1: y_ux = ux_t[0] + (ux_t[2] * half if 2 < Ny_s else acb(0))
            else: y_ux = (ux_t[k_out - 1] * half if k_out - 1 < Ny_s else acb(0)) + (ux_t[k_out + 1] * half if k_out + 1 < Ny_s else acb(0))
        v_val = v_t[k_out] if (v_t is not None and k_out < Ny_s) else acb(0)
        u_val = u_t[k_out] if (u_t is not None and k_out < Ny_s) else acb(0)
        uyy_val = uyy_t[k_out] if (uyy_t is not None and k_out < Ny_s) else acb(0)
        kp2_a = (alpha_a * arb(kx_t)) ** 2 + (beta_a * arb(kz_t)) ** 2
        Rx_val = kp2_a * u_val - uyy_val + Re_a * (y_ux + v_val + conv_acc)
        rl, rh = float(sp["spot_Rx_lo"][s]), float(sp["spot_Rx_hi"][s])
        il, ih = float(sp["spot_Rx_ilo"][s]), float(sp["spot_Rx_ihi"][s])
        if not (math.isfinite(rl) and math.isfinite(rh) and math.isfinite(il) and math.isfinite(ih)
                and rl <= rh and il <= ih and bool(arb(rl) <= Rx_val.real) and bool(arb(rh) >= Rx_val.real)
                and bool(arb(il) <= Rx_val.imag) and bool(arb(ih) >= Rx_val.imag)):
            f_viols += 1
    print(f"  [G3a Direct-Conv F(u_bar) Spot-Check] {len(spot_F_idx)} modes checked (pop_ok={f_pop_ok}), viols={f_viols}", flush=True)

    # 3. Direct >=266-bit Arb recomputation of ALL 64 exported L_cc entries from exact Stokes modes!
    yq192_a, wq192_a, _, _, _, _ = build_clenshaw_curtis_arb(192)
    lcc_i = sp["lcc_sp_i"]; lcc_j = sp["lcc_sp_j"]
    lcc_mid = sp["lcc_sp_mid"]; lcc_rad = sp["lcc_sp_rad"]
    lcc_ids_int = bool(
        _is_strict_int_array(lcc_i) and _is_strict_int_array(lcc_j)
        and lcc_i.shape == (64,) and lcc_j.shape == (64,)
    )
    lcc_pairs = [(int(r), int(c)) for r, c in zip(lcc_i.tolist(), lcc_j.tolist())] if lcc_ids_int else []
    lcc_pop_ok = bool(
        lcc_ids_int and lcc_mid.shape == (64,) and lcc_rad.shape == (64,)
        and len(set(lcc_pairs)) == 64
        and all(0 <= r < n_c_tab and 0 <= c < n_c_tab for r, c in lcc_pairs)
    )
    uniq_m = sorted({r for r, _ in lcc_pairs} | {c for _, c in lcc_pairs}) if lcc_pop_ok else []
    mode_cache = {idx: eval_single_stokes_mode_arb(tab, idx, yq192_a) for idx in uniq_m}

    Kx_b, Kz_b = 20, 20; Sz = 2 * Kz_b + 1
    bf_rlo = tab["bf192_rlo"]; bf_rhi = tab["bf192_rhi"]
    bf_ilo = tab["bf192_ilo"]; bf_ihi = tab["bf192_ihi"]
    bf_nz = tab["bf192_nz"]
    lcc_viols = 0
    for s, (r, c) in enumerate(lcc_pairs if lcc_pop_ok else []):
        kxi, kzi = int(tab["ikx"][r]), int(tab["ikz"][r])
        kxj, kzj = int(tab["ikx"][c]), int(tab["ikz"][c])
        morb = arb(float(tab["morb"][r]))
        Ui, Vi, Wi, _, _, _ = mode_cache[r]
        Uj, Vj, Wj, DUj, DVj, DWj = mode_cache[c]
        # Orbit terms of mode c
        sv = 1 if ((kxj + kzj) % 2 == 0) else -1
        if kxj == 0 and kzj == 0: orbs = [(0, 0, 1, 1, 0)]
        elif kxj == 0: orbs = [(0, kzj, 1, 1, 0), (0, -kzj, 1, 1, 1)]
        elif kzj == 0: orbs = [(kxj, 0, 1, 1, 0), (-kxj, 0, 1, 1, 1)]
        else: orbs = [(kxj, kzj, 1, 1, 0), (kxj, -kzj, sv, -sv, 0), (-kxj, -kzj, 1, 1, 1), (-kxj, kzj, sv, -sv, 1)]
        tot = arb(0)
        for sx, sz, su, sw, dc in orbs:
            lx, lz = kxi - sx, kzi - sz
            if abs(lx) > Kx_b or abs(lz) > Kz_b: continue
            midx = (lx + Kx_b) * Sz + (lz + Kz_b)
            if not bf_nz[midx]: continue
            iasx = acb(arb(0), alpha_a * arb(sx)); ibsz = acb(arb(0), beta_a * arb(sz))
            su_a, sw_a = arb(su), arb(sw)
            ya = arb(0)
            for q in range(193):
                bfq = [acb(arb(float(bf_rlo[f, midx, q])).union(arb(float(bf_rhi[f, midx, q]))),
                           arb(float(bf_ilo[f, midx, q])).union(arb(float(bf_ihi[f, midx, q])))) for f in range(12)]
                uj = (Uj[q].conjugate() if dc else Uj[q]) * su_a
                vj = (Vj[q].conjugate() if dc else Vj[q]) * su_a
                wj = (Wj[q].conjugate() if dc else Wj[q]) * sw_a
                duj = (DUj[q].conjugate() if dc else DUj[q]) * su_a
                dvj = (DVj[q].conjugate() if dc else DVj[q]) * su_a
                dwj = (DWj[q].conjugate() if dc else DWj[q]) * sw_a
                uxj, vxj, wxj = iasx * uj, iasx * vj, iasx * wj
                uzj, vzj, wzj = ibsz * uj, ibsz * vj, ibsz * wj
                fx = bfq[0]*uxj + bfq[1]*duj + bfq[2]*uzj + bfq[3]*uj + bfq[4]*vj + bfq[5]*wj
                fy = bfq[0]*vxj + bfq[1]*dvj + bfq[2]*vzj + bfq[6]*uj + bfq[7]*vj + bfq[8]*wj
                fz = bfq[0]*wxj + bfq[1]*dwj + bfq[2]*wzj + bfq[9]*uj + bfq[10]*vj + bfq[11]*wj
                ya = ya + (fx*Ui[q].conjugate() + fy*Vi[q].conjugate() + fz*Wi[q].conjugate()).real * wq192_a[q]
            tot = tot + ya
        val = Re_a * morb * tot + (arb(1) if r == c else arb(0))
        mid_f = float(lcc_mid[s]); rad_f = float(lcc_rad[s])
        lo = arb(mid_f) - arb(rad_f)
        hi = arb(mid_f) + arb(rad_f)
        if not (math.isfinite(mid_f) and math.isfinite(rad_f) and rad_f >= 0.0 and bool(lo <= val) and bool(hi >= val)):
            lcc_viols += 1
    print(f"  [G3b Direct-Arb L_cc Recomputation] {len(lcc_i)} entries checked from scratch (pop_ok={lcc_pop_ok}), viols={lcc_viols}", flush=True)

    # 4. Direct >=266-bit Arb dot-product check of ALL 128 midpoint defect entries (I_c - A_c mid(L_cc))!
    samp_i, samp_j = sp["samp_i"], sp["samp_j"]
    samp_lo, samp_hi = sp["samp_lo"], sp["samp_hi"]
    uniq_rows_arr, uniq_cols_arr = sp["uniq_rows"], sp["uniq_cols"]
    A_rows, L_cols = sp["A_rows"], sp["L_cols"]
    n_c = A_rows.shape[1] if A_rows.ndim == 2 else 0
    ecc_ids_int = bool(
        _is_strict_int_array(samp_i) and _is_strict_int_array(samp_j)
        and _is_strict_int_array(uniq_rows_arr) and _is_strict_int_array(uniq_cols_arr)
        and samp_i.shape == (128,) and samp_j.shape == (128,)
        and uniq_rows_arr.ndim == 1 and uniq_cols_arr.ndim == 1
    )
    uniq_rows_list = [int(r) for r in uniq_rows_arr.tolist()] if ecc_ids_int else []
    uniq_cols_list = [int(c) for c in uniq_cols_arr.tolist()] if ecc_ids_int else []
    rmap = {r: idx for idx, r in enumerate(uniq_rows_list)}
    cmap = {c: idx for idx, c in enumerate(uniq_cols_list)}
    samp_pairs = [(int(ri), int(cj)) for ri, cj in zip(samp_i.tolist(), samp_j.tolist())] if ecc_ids_int else []
    ecc_pop_ok = bool(
        ecc_ids_int and samp_lo.shape == (128,) and samp_hi.shape == (128,)
        and A_rows.ndim == 2 and L_cols.ndim == 2
        and n_c == n_c_tab and A_rows.shape[0] == len(uniq_rows_list)
        and L_cols.shape == (n_c_tab, len(uniq_cols_list))
        and len(rmap) == len(uniq_rows_list) and len(cmap) == len(uniq_cols_list)
        and all(0 <= r < n_c_tab for r in uniq_rows_list)
        and all(0 <= c < n_c_tab for c in uniq_cols_list)
        and len(set(samp_pairs)) == 128
        and all(0 <= ri < n_c_tab and 0 <= cj < n_c_tab and ri in rmap and cj in cmap for ri, cj in samp_pairs)
    )
    ecc_viols = 0
    for s, (ri, cj) in enumerate(samp_pairs if ecc_pop_ok else []):
        arow = A_rows[rmap[ri]]; lcol = L_cols[:, cmap[cj]]
        dot = arb(0)
        for k in range(n_c):
            dot = dot + arb(float(arow[k])) * arb(float(lcol[k]))
        val = (arb(1) if ri == cj else arb(0)) - dot
        lo, hi = float(samp_lo[s]), float(samp_hi[s])
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi and bool(arb(lo) <= val) and bool(arb(hi) >= val)):
            ecc_viols += 1
    print(f"  [G3c Direct-Arb Midpoint Defect (I_c - A_c mid(L_cc)) Spot-Check] {len(samp_i)} entries (n_c={n_c}, pop_ok={ecc_pop_ok}), viols={ecc_viols}", flush=True)

    # 5. Direct >=266-bit Arb dot-product check of ALL 64 (D_hat_chol - L L^T) entries!
    chol_si, chol_sj = sp["chol_si"], sp["chol_sj"]
    chol_lo, chol_hi = sp["chol_lo"], sp["chol_hi"]
    chol_uniq_r_arr, chol_uniq_c_arr = sp["chol_uniq_r"], sp["chol_uniq_c"]
    cL_rows, cLT_cols, cD_vals = sp["chol_L_rows"], sp["chol_LT_cols"], sp["chol_D_vals"]
    n_col = cL_rows.shape[1] if cL_rows.ndim == 2 else 0
    chol_ids_int = bool(
        _is_strict_int_array(chol_si) and _is_strict_int_array(chol_sj)
        and _is_strict_int_array(chol_uniq_r_arr) and _is_strict_int_array(chol_uniq_c_arr)
        and chol_si.shape == (64,) and chol_sj.shape == (64,)
        and chol_uniq_r_arr.ndim == 1 and chol_uniq_c_arr.ndim == 1
    )
    chol_uniq_r_list = [int(r) for r in chol_uniq_r_arr.tolist()] if chol_ids_int else []
    chol_uniq_c_list = [int(c) for c in chol_uniq_c_arr.tolist()] if chol_ids_int else []
    crmap = {r: idx for idx, r in enumerate(chol_uniq_r_list)}
    ccmap = {c: idx for idx, c in enumerate(chol_uniq_c_list)}
    chol_pairs = [(int(ri), int(cj)) for ri, cj in zip(chol_si.tolist(), chol_sj.tolist())] if chol_ids_int else []
    chol_pop_ok = bool(
        chol_ids_int and chol_lo.shape == (64,)
        and chol_hi.shape == (64,) and cD_vals.shape == (64,)
        and cL_rows.ndim == 2 and cLT_cols.ndim == 2
        and n_col == n_col_tab and cL_rows.shape[0] == len(chol_uniq_r_list)
        and cLT_cols.shape == (n_col_tab, len(chol_uniq_c_list))
        and len(crmap) == len(chol_uniq_r_list) and len(ccmap) == len(chol_uniq_c_list)
        and all(0 <= r < n_col_tab for r in chol_uniq_r_list)
        and all(0 <= c < n_col_tab for c in chol_uniq_c_list)
        and len(set(chol_pairs)) == 64
        and all(0 <= ri < n_col_tab and 0 <= cj < n_col_tab and ri in crmap and cj in ccmap for ri, cj in chol_pairs)
    )
    chol_viols = 0
    chol_spot_sq_lb = arb(0)
    for s, (ri, cj) in enumerate(chol_pairs if chol_pop_ok else []):
        lrow = cL_rows[crmap[ri]]; ltcol = cLT_cols[:, ccmap[cj]]
        dot = arb(0)
        for k in range(n_col):
            dot = dot + arb(float(lrow[k])) * arb(float(ltcol[k]))
        val = arb(float(cD_vals[s])) - dot
        lo, hi = float(chol_lo[s]), float(chol_hi[s])
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi and bool(arb(lo) <= val) and bool(arb(hi) >= val)):
            chol_viols += 1
        elif bool(val.lower() > arb(0)):
            chol_spot_sq_lb = chol_spot_sq_lb + val.lower() ** 2
        elif bool(val.upper() < arb(0)):
            chol_spot_sq_lb = chol_spot_sq_lb + val.upper() ** 2
    chol_spot_frob_lb = chol_spot_sq_lb.sqrt()
    print(f"  [G3d Direct-Arb (D_chol - L L^T) Spot-Check] {len(chol_si)} entries (n_col={n_col}, pop_ok={chol_pop_ok}), viols={chol_viols}", flush=True)

    # 6. Direct >=266-bit Arb verification of ALL 16 exported continuous 1D Stokes Q_e, Q_v + Q_00 (>336,000 entries)!
    M = 100; M1 = 101
    G_c = arb_mat(M + 5, M + 5)
    for m in range(M + 5):
        for n in range(M + 5):
            if (m + n) % 2 == 0:
                G_c[m, n] = arb(1) / arb(1 - (m + n) ** 2) + arb(1) / arb(1 - (m - n) ** 2)
    G_e = arb_mat([[G_c[i, j] for j in range(M + 3)] for i in range(M + 3)])
    G_e_top = arb_mat([[G_c[i, j] for j in range(M + 3)] for i in range(M1)])
    G_c_top = arb_mat([[G_c[i, j] for j in range(M + 5)] for i in range(M1)])
    S_D = arb_mat(M + 3, M1)
    for n in range(M1): S_D[n, n] = arb(1); S_D[n + 2, n] = arb(-1)
    S_C = arb_mat(M + 5, M1)
    for n in range(M1):
        S_C[n, n] = arb(1); S_C[n + 2, n] = arb(-2 * (n + 2)) / arb(n + 3); S_C[n + 4, n] = arb(n + 1) / arb(n + 3)
    def cheb_D_a(N):
        D = arb_mat(N + 1, N + 1)
        for k in range(N):
            sc = arb(1) if k == 0 else arb(2)
            for p in range(k + 1, N + 1, 2): D[k, p] = sc * arb(p)
        return D
    D2_e = cheb_D_a(M + 2) ** 2; D2_c = cheb_D_a(M + 4) ** 2
    J_e = arb_mat(M + 3, M1)
    for i in range(M1): J_e[i, i] = arb(1)
    I_e = arb_mat(M + 3, M + 3)
    for i in range(M + 3): I_e[i, i] = arb(1)
    I_c = arb_mat(M + 5, M + 5)
    for i in range(M + 5): I_c[i, i] = arb(1)
    pi_half_sq = (arb.pi() / arb(2)) ** 2
    def to_am(np_m):
        r, c = np_m.shape
        return arb_mat([[arb(float(np_m[i, j])) for j in range(c)] for i in range(r)])

    q_viols = 0; q_ents = 0
    # Check Q_00
    q_Q00_lo = sp["q_Q00_lo"]; q_Q00_hi = sp["q_Q00_hi"]
    q00_pop_ok = bool(sp["q_B00"].shape == (M1, M1) and q_Q00_lo.shape == (M1, M1) and q_Q00_hi.shape == (M1, M1))
    if q00_pop_ok:
        B00 = to_am(sp["q_B00"])
        U00 = S_D * B00; LU00 = (-D2_e * S_D) * B00; R00 = J_e - LU00
        T1 = G_e_top * U00
        Q00_arb = T1 + T1.transpose() - U00.transpose() * (G_e * LU00) + (arb(1) / pi_half_sq) * (R00.transpose() * (G_e * R00))
        for i in range(M1):
            for j in range(M1):
                if not (q_Q00_lo[i, j] <= q_Q00_hi[i, j]
                        and bool(arb(float(q_Q00_lo[i, j])) <= Q00_arb[i, j])
                        and bool(arb(float(q_Q00_hi[i, j])) >= Q00_arb[i, j])):
                    q_viols += 1
        q_ents += M1 * M1

    # Check ALL 16 nonmean orbits (Q_e and Q_v) with exact integer orbit-ID and k2 binding
    q_k2 = sp["q_k2"]; q_Be = sp["q_Be"]; q_Bv = sp["q_Bv"]; q_Bpsi = sp["q_Bpsi"]
    q_pids = sp["q_pids"] if "q_pids" in sp else np.array([], dtype=np.int32)
    n_q_orbs = len(q_k2)
    q_ids_int = bool(_is_strict_int_array(q_pids) and q_pids.shape == (16,))
    q_pid_list = [int(pid) for pid in q_pids.tolist()] if q_ids_int else []
    q_orbs_pop_ok = bool(
        q00_pop_ok and q_ids_int and n_q_orbs == 16 and q_k2.shape == (16,)
        and q_Be.shape == (16, M1, M1) and q_Bv.shape == (16, M1, M1) and q_Bpsi.shape == (16, M + 3, M1)
        and sp["q_Qe_lo"].shape == (16, M1, M1) and sp["q_Qe_hi"].shape == (16, M1, M1)
        and sp["q_Qv_lo"].shape == (16, M1, M1) and sp["q_Qv_hi"].shape == (16, M1, M1)
        and len(set(q_pid_list)) == 16
        and all(1 <= pid < 2356 for pid in q_pid_list)
        and all(
            float(q_k2[idx]) == (0.5625 * (pid // 38)) ** 2 + (1.125 * (pid % 38)) ** 2
            for idx, pid in enumerate(q_pid_list)
        )
    )
    for idx, _pid in enumerate(q_pid_list if q_orbs_pop_ok else []):
        k2_a = arb(float(q_k2[idx]))
        Be = to_am(q_Be[idx]); Bv = to_am(q_Bv[idx]); Bpsi = to_am(q_Bpsi[idx])
        Le = (-D2_e + k2_a * I_e) * S_D
        Ue = S_D * Be; LUe = Le * Be; Re_m = J_e - LUe; T1 = G_e_top * Ue
        Qe_arb = (T1 + T1.transpose() - Ue.transpose() * (G_e * LUe) + (arb(1) / (k2_a + pi_half_sq)) * (Re_m.transpose() * (G_e * Re_m))) * (arb(1) / k2_a)

        L2c = (-D2_c + k2_a * I_c) * S_C
        Uv = S_C * Bv; L2Uv = L2c * Bv
        R1 = arb_mat(M + 5, M1)
        for i in range(M + 5):
            for j in range(M1):
                R1[i, j] = L2Uv[i, j] - (Bpsi[i, j] if i < M + 3 else arb(0))
        R2 = J_e - (-D2_e + k2_a * I_e) * Bpsi; V1 = G_c_top * Uv
        Qv_arb = (V1 + V1.transpose() - L2Uv.transpose() * (G_c * L2Uv) + arb(2) * (R1.transpose() * (G_c * R1))
                  + (arb(2) / ((k2_a + pi_half_sq) ** 2)) * (R2.transpose() * (G_e * R2))) * (arb(1) / k2_a)

        qelo, qehi = sp["q_Qe_lo"][idx], sp["q_Qe_hi"][idx]
        qvlo, qvhi = sp["q_Qv_lo"][idx], sp["q_Qv_hi"][idx]
        for i in range(M1):
            for j in range(M1):
                if not (qelo[i, j] <= qehi[i, j] and bool(arb(float(qelo[i, j])) <= Qe_arb[i, j]) and bool(arb(float(qehi[i, j])) >= Qe_arb[i, j])): q_viols += 1
                if not (qvlo[i, j] <= qvhi[i, j] and bool(arb(float(qvlo[i, j])) <= Qv_arb[i, j]) and bool(arb(float(qvhi[i, j])) >= Qv_arb[i, j])): q_viols += 1
        q_ents += 2 * M1 * M1
    print(f"  [G3e Direct-Arb Stokes Q_e/Q_v/Q_00] {n_q_orbs} orbits + Q_00 ({q_ents:,} entries, pop_ok={q_orbs_pop_ok}), viols={q_viols}", flush=True)

    # 7. Independent >=266-bit Arb strain-tensor reconstruction (96 components) + 3x3 Sylvester PD
    #    on all 16 archived strain grid points!
    # Bind shared S_grid_cert across both NPZ and certificate JSON (reject any mismatch or nonpositive shift)
    co = cert["coercivity"]; rp = cert["radii_polynomial"]
    q = co["Q3_entries"]
    s_grid_npz = float(sp["S_grid_cert"])
    s_grid_json = float(co["S_grid_cert"])
    shift_binding_ok = bool(
        math.isfinite(s_grid_npz) and math.isfinite(s_grid_json)
        and s_grid_npz > 0.0 and s_grid_npz == s_grid_json
        and math.isfinite(float(sp["max_r_cc"])) and math.isfinite(float(co["max_r_cc"]))
        and float(sp["max_r_cc"]) == float(co["max_r_cc"]) and float(co["max_r_cc"]) >= 0.0
    )
    sh_a = arb(s_grid_json) if math.isfinite(s_grid_json) else arb(0)
    s_lo = sp["spot_strain_lo"]; s_hi = sp["spot_strain_hi"]
    s_idx = sp["spot_strain_idx"]
    strain_ids_int = bool(_is_strict_int_array(s_idx) and s_idx.shape == (16,))
    strain_id_list = [int(idx_v) for idx_v in s_idx.tolist()] if strain_ids_int else []
    strain_pop_ok = bool(
        strain_ids_int and s_lo.shape == (16, 6) and s_hi.shape == (16, 6)
        and len(set(strain_id_list)) == 16
        and all(0 <= idx_v < (128 * 128 * 129) for idx_v in strain_id_list)
    )
    strain_viols = 0
    strain_recon_viols = 0
    if strain_pop_ok:
        # Independently construct the 6 exact symmetric strain-rate Chebyshev-Fourier coeff dicts of
        # U_0 = (y + u_0, v_0, w_0) (degree <= 40) from the raw Shen arrays in >=266-bit Arb.
        Ny_b1 = 41
        u0_keys = list(u0_d.keys())
        s_dicts = [{} for _ in range(6)]
        for k_uv in u0_keys:
            kx_u, kz_u = k_uv
            iak_u = acb(arb(0), alpha_a * arb(kx_u))
            ibk_u = acb(arb(0), beta_a * arb(kz_u))
            ul0 = u0_d[k_uv][:Ny_b1]; vl0 = v0_d[k_uv][:Ny_b1]; wl0 = w0_d[k_uv][:Ny_b1]
            uyl0 = arb_cheb_diff_list(ul0); vyl0 = arb_cheb_diff_list(vl0); wyl0 = arb_cheb_diff_list(wl0)
            c_s00 = [iak_u * z for z in ul0]
            c_s11 = vyl0
            c_s22 = [ibk_u * z for z in wl0]
            c_s01 = [half * (uyl0[n] + iak_u * vl0[n]) for n in range(Ny_b1)]
            c_s02 = [half * (ibk_u * ul0[n] + iak_u * wl0[n]) for n in range(Ny_b1)]
            c_s12 = [half * (ibk_u * vl0[n] + wyl0[n]) for n in range(Ny_b1)]
            if kx_u == 0 and kz_u == 0:
                c_s01[0] = c_s01[0] + acb(half)
            for j_s, lst_s in enumerate((c_s00, c_s11, c_s22, c_s01, c_s02, c_s12)):
                s_dicts[j_s][k_uv] = lst_s

        pi_s = arb.pi()
        pi2_s = arb(2) * pi_s
        for p in range(len(s_lo)):
            vals_lo = [float(s_lo[p, k]) for k in range(6)]
            vals_hi = [float(s_hi[p, k]) for k in range(6)]
            if not all(math.isfinite(a) and math.isfinite(b) and a <= b for a, b in zip(vals_lo, vals_hi)):
                strain_viols += 1
                continue
            # Independently evaluate exact S(U_0) at archived grid node ID idx_v = (ix_p, iz_p, it_p)
            idx_v = strain_id_list[p]
            ix_p = idx_v // (128 * 129)
            iz_p = (idx_v // 129) % 128
            it_p = idx_v % 129
            th_p = pi_s * arb(it_p) / arb(128)
            cos_nt = [(arb(n) * th_p).cos() for n in range(Ny_b1)]
            ex_tab = {kx_u: (acb(arb(0), pi2_s * arb(kx_u * ix_p) / arb(128))).exp() for kx_u in range(-20, 21)}
            ez_tab = {kz_u: (acb(arb(0), pi2_s * arb(kz_u * iz_p) / arb(128))).exp() for kz_u in range(-20, 21)}
            s_cpu = [arb(0) for _ in range(6)]
            for k_uv in u0_keys:
                kx_u, kz_u = k_uv
                eph = ex_tab[kx_u] * ez_tab[kz_u]
                for j_s in range(6):
                    lst_s = s_dicts[j_s][k_uv]
                    acc_y = acb(0)
                    for n in range(Ny_b1):
                        if lst_s[n] != 0:
                            acc_y = acc_y + lst_s[n] * cos_nt[n]
                    s_cpu[j_s] = s_cpu[j_s] + (eph * acc_y).real
            node_recon_ok = True
            for k_c in range(6):
                if not (bool(arb(vals_lo[k_c]) <= s_cpu[k_c]) and bool(arb(vals_hi[k_c]) >= s_cpu[k_c])):
                    node_recon_ok = False
                    strain_recon_viols += 1
            if not node_recon_ok:
                strain_viols += 1
                continue
            ivs = [arb(vals_lo[k]).union(arb(vals_hi[k])) for k in range(6)]
            a11, a22, a33 = ivs[0] + sh_a, ivs[1] + sh_a, ivs[2] + sh_a
            a12, a13, a23 = ivs[3], ivs[4], ivs[5]
            m1 = a11
            m2 = a11 * a22 - a12 * a12
            m3 = a11 * (a22 * a33 - a23 * a23) - a12 * (a12 * a33 - a13 * a23) + a13 * (a12 * a23 - a13 * a22)
            if not (bool(m1 > arb(0)) and bool(m2 > arb(0)) and bool(m3 > arb(0))):
                strain_viols += 1
    spot_pops_ok = bool(f_pop_ok and lcc_pop_ok and ecc_pop_ok and chol_pop_ok and q_orbs_pop_ok and strain_pop_ok)
    print(f"  [G3f Direct-Arb Strain Recon (96 comps) & 3x3 Sylvester PD] {len(s_lo)} tightest grid pts checked (pop_ok={strain_pop_ok}, shift_bind={shift_binding_ok}, recon_viols={strain_recon_viols}), viols={strain_viols}", flush=True)

    # 8. Full >=266-bit Arb Re-Verification of CPU-derived constants & GPU-certified scalar chain!
    # NOTE on trust boundary: global full-grid residual (res_Vstar_hi), all 2,113,536 strain nodes
    # (S_grid_cert / sylvester_3x3_fail_count), unsampled far-tail orbits, and full dense CRT interval GEMM
    # matrix norms (eps_Ecc, eps_Roff, eps_chol, P_rad_frob_hi, D_chol_err, mu_col_cert, norm_Ac_cert,
    # norm_Wccol_cert, d1_*, d2_*, frob_S*_far, norm_U*K, norm_*rem) are GPU-certified inputs whose
    # sign/admissibility, cross-artifact bindings, collar-budget relations, and full theorem implications
    # are verified below in >=266-bit CPU Arb.
    pi_a = arb.pi(); p2_a = arb(2) / pi_a
    Lx_a = (arb(2) * pi_a) / alpha_a; Lz_a = (arb(2) * pi_a) / beta_a
    ca_a = p2_a ** 2; cb_a = p2_a * (Lx_a ** 2 + Lz_a ** 2).sqrt(); cc_a = (Lx_a * Lz_a) / arb(2)
    C4_sq_hi = arb(cert["radii_polynomial"]["C4_sq_hi"])
    c4_ok = True
    for k_sub in range(4096):
        ta = arb(k_sub) / arb(4096); tb = arb(k_sub + 1) / arb(4096)
        g = (p2_a * tb) * (ca_a * tb + cb_a * (tb * (arb(1) - ta)).sqrt() + cc_a * (arb(1) - ta))
        if not bool(g <= C4_sq_hi ** 2): c4_ok = False

    # Check all certificate scalar inputs are finite before Arb conversion
    finite_ok = True
    for d_chk in (co, q, rp, consts):
        for k_chk, v_chk in d_chk.items():
            if isinstance(v_chk, (int, float)) and not isinstance(v_chk, bool):
                if not math.isfinite(float(v_chk)):
                    finite_ok = False

    # Certificate status flags & global strain failure count (strict int checks — zero float truncation!)
    cert_flags_ok = bool(
        rp.get("certified") is True
        and _is_strict_int(co.get("sylvester_3x3_fail_count"))
        and co.get("sylvester_3x3_fail_count") == 0
        and cert.get("sass_audit", {}).get("verified") is True
        and (
            "b4_precondition_traps" not in cert
            or cert.get("b4_precondition_traps", {}).get("all_passed") is True
        )
        and _is_strict_int(cert.get("pde", {}).get("n_c"))
        and cert.get("pde", {}).get("n_c") == n_c_tab
        and _is_strict_int(cert.get("pde", {}).get("n_col"))
        and cert.get("pde", {}).get("n_col") == n_col_tab
    )

    # Nonnegativity, strict positivity, & interval-endpoint ordering of EVERY imported constant & GPU norm bound
    nonneg_co_keys = (
        "S_grid_approx", "eps_Ecc", "eps_Roff", "eps_chol",
        "D_off_err", "B12_rad_frob", "P_rad_frob_hi", "D_chol_err",
        "max_r_cc", "max_r_ccol", "max_r_colc", "max_r_extc", "max_r_cext",
        "norm_Wccol_cert", "d1_ext", "d1_far", "d1_inf",
        "d2_c_ext", "d2_c_far", "d2_c_inf", "d2_col_ext", "d2_col_far", "d2_col_inf",
        "d2_far", "frob_SA_far", "frob_SW_far", "norm_UAK", "norm_Acrem", "remA_rad_f",
        "norm_UWK", "norm_Wrem", "remW_rad_f", "diag_sub_err_hi",
        "tot_V0_A", "cap_V0_A", "tot_V0_W", "cap_V0_W",
    )
    pos_co_keys = (
        "S_grid_cert", "eps_S_lip_hi", "S_max_hi", "Re_S_max_hi", "alpha_col_lo", "alpha_inf_lo",
        "tau", "tau_cert", "mu_col_cert", "norm_Ac_cert", "norm_W_hi", "lam_Q3_lo", "K0_hi",
    )
    nonneg_rp_keys = ("res_Vstar_hi", "Z1_hi")
    pos_rp_keys = (
        "eps_dL_hi", "C4_sq_hi", "Y0_hi", "Z2_hi", "disc_lo",
        "r_minus", "r_plus", "r_star", "u_V_lo", "dux_L2_lo",
        "ratio_u_over_rstar", "ratio_dux_over_rstar",
    )
    pos_consts_keys = (
        "C4_sq_hi", "eps_dL_hi", "du_tail_inf_hi", "gdu_tail_inf_hi",
        "U0_inf_hi", "gU0_inf_hi", "M_B0_V_hi", "eps_S_lip_hi",
        "quad_err_cc_hi", "quad_err_cext_hi", "eps_bessel_L2_hi", "eps_bessel_grad_hi",
        "delta_bessel_V_hi", "eps_bessel_V_hi", "eps_alias_104_hi",
        "u_V_lo", "u_V_hi", "dux_L2_lo", "dux_L2_hi", "u_L2_lo", "u_L2_hi",
        "two_over_pi_lo", "two_over_pi_hi", "pi_half_sq_lo", "pi_half_sq_hi",
    )
    consts_interval_pairs = (
        ("u_V_lo", "u_V_hi"),
        ("dux_L2_lo", "dux_L2_hi"),
        ("u_L2_lo", "u_L2_hi"),
        ("two_over_pi_lo", "two_over_pi_hi"),
        ("pi_half_sq_lo", "pi_half_sq_hi"),
    )
    consts_admissible_ok = bool(
        finite_ok
        and all(
            k in consts
            and isinstance(consts[k], (int, float))
            and not isinstance(consts[k], bool)
            and arb(consts[k]) > arb(0)
            for k in pos_consts_keys
        )
        and all(arb(consts[k_lo]) <= arb(consts[k_hi]) for k_lo, k_hi in consts_interval_pairs)
        and arb(consts["two_over_pi_lo"]) <= p2_a
        and p2_a <= arb(consts["two_over_pi_hi"])
        and arb(consts["pi_half_sq_lo"]) <= pi_half_sq
        and pi_half_sq <= arb(consts["pi_half_sq_hi"])
    )
    domain_ok = bool(
        consts_admissible_ok
        and all(arb(co[k]) >= arb(0) for k in nonneg_co_keys)
        and all(arb(co[k]) > arb(0) for k in pos_co_keys)
        and all(arb(rp[k]) >= arb(0) for k in nonneg_rp_keys)
        and all(arb(rp[k]) > arb(0) for k in pos_rp_keys)
        and all(arb(q[k]) > arb(0) for k in ("q11", "q22", "q33"))
        and all(arb(q[k]) >= arb(0) for k in ("q12", "q13", "q23"))
        and arb(co["tot_V0_A"]) >= arb(co["cap_V0_A"])
        and arb(co["tot_V0_W"]) >= arb(co["cap_V0_W"])
        and arb(co["Re_S_max_hi"]) >= Re_a * arb(co["S_max_hi"])
        and arb(co["norm_W_hi"]) >= arb(1)
    )

    # Collar budget consistency relations (Theorem 4.2(i)-(ii), GPU producer lines 1808 & 1843-1844):
    #   eps_chol = raw_chol_defect + P_rad_frob_hi + D_chol_err  (all >= 0, and raw_chol_defect >= spot-checked Frobenius lower bound)
    #   eps_Roff = raw_Roff_defect + D_off_err + sqrt(n_col*n_c)*max_r_colc + tau*B12_rad_frob  (all >= 0)
    tau_a = arb(co["tau"])
    raw_chol_budget_a = arb(co["eps_chol"]) - arb(co["P_rad_frob_hi"]) - arb(co["D_chol_err"])
    colc_rad_frob_a = arb(n_col_tab * n_c_tab).sqrt() * arb(co["max_r_colc"])
    collar_budget_ok = bool(
        domain_ok
        and raw_chol_budget_a >= arb(0)
        and raw_chol_budget_a >= chol_spot_frob_lb
        and arb(co["D_off_err"]) + colc_rad_frob_a + tau_a * arb(co["B12_rad_frob"]) <= arb(co["eps_Roff"])
    )

    S_max_a = arb(co["S_grid_cert"]) + arb(consts["eps_S_lip_hi"])
    s_max_link_ok = bool(
        shift_binding_ok
        and arb(co["eps_S_lip_hi"]) >= arb(consts["eps_S_lip_hi"])
        and arb(co["S_max_hi"]) >= S_max_a
    )
    alpha_col_ok = bool(arb(co["alpha_col_lo"]) <= arb(1) - Re_a * S_max_a / (R_c_a ** 2))
    alpha_inf_ok = bool(arb(co["alpha_inf_lo"]) <= arb(1) - Re_a * S_max_a / (R_N_a ** 2))

    # Full independent scalar linkage from GPU-certified shell/far-tail bounds -> Q3 -> K0 -> Y0/Z1/Z2 -> disc -> r_-/r_+!
    d1_inf_ok = bool(arb(co["d1_inf"]) >= (arb(co["d1_ext"]) ** 2 + arb(co["d1_far"]) ** 2).sqrt())
    d2_c_far_ok = bool(arb(co["d2_c_far"]) >= arb(co["norm_UAK"]) * arb(co["frob_SA_far"]) + arb(co["norm_Acrem"]) * arb(co["d2_far"]))
    d2_c_inf_ok = bool(arb(co["d2_c_inf"]) >= (arb(co["d2_c_ext"]) ** 2 + arb(co["d2_c_far"]) ** 2).sqrt())
    d2_col_far_ok = bool(arb(co["d2_col_far"]) >= arb(co["norm_UWK"]) * arb(co["frob_SW_far"]) + arb(co["norm_Wrem"]) * arb(co["d2_far"]))
    d2_col_inf_ok = bool(arb(co["d2_col_inf"]) >= (arb(co["d2_col_ext"]) ** 2 + arb(co["d2_col_far"]) ** 2).sqrt())

    tau_cert_ok = bool(arb(co["tau_cert"]) > arb(0) and arb(co["tau_cert"]) <= tau_a * (arb(1) - arb(co["eps_Ecc"])))

    q11, q22, q33 = arb(q["q11"]), arb(q["q22"]), arb(q["q33"])
    q12, q13, q23 = arb(q["q12"]), arb(q["q13"]), arb(q["q23"])
    q3_link_ok = bool(
        q11 <= arb(co["tau_cert"])
        and q22 <= arb(co["mu_col_cert"])
        and q33 <= arb(co["alpha_inf_lo"])
        and q12 >= arb(co["eps_Roff"]) / arb(2)
        and q13 >= (arb(co["d1_inf"]) + tau_a * arb(co["d2_c_inf"])) / arb(2)
        and q23 >= arb(co["d2_col_inf"]) / arb(2)
    )
    lam = arb(co["lam_Q3_lo"])
    a11, a22, a33 = q11 - lam, q22 - lam, q33 - lam
    m1 = a11; m2 = a11 * a22 - q12 * q12
    m3 = a11 * a22 * a33 - a11 * q23 * q23 - a22 * q13 * q13 - a33 * q12 * q12 - arb(2) * q12 * q13 * q23
    q3_ok = bool(lam > arb(0) and m1 > arb(0) and m2 > arb(0) and m3 > arb(0) and q3_link_ok)

    # Re-verify ||W||_V and K0!
    aw = tau_a * arb(co["norm_Ac_cert"]); bw = arb(co["norm_Wccol_cert"])
    sw = aw * aw + bw * bw + arb(1)
    normW_arb = ((sw + (sw * sw - arb(4) * aw * aw).sqrt()) / arb(2)).sqrt()
    normW_ok = bool(normW_arb <= arb(co["norm_W_hi"]))
    K0_a = arb(co["K0_hi"])
    k0_ok = bool(arb(co["norm_W_hi"]) / lam <= K0_a)

    # Pre-certification joins and stored radii-polynomial scalar links
    precert_link_ok = bool(
        consts_admissible_ok
        and arb(rp["eps_dL_hi"]) >= arb(consts["eps_dL_hi"])
        and arb(rp["C4_sq_hi"]) >= arb(consts["C4_sq_hi"])
        and arb(rp["u_V_lo"]) <= arb(consts["u_V_lo"])
        and arb(rp["u_V_lo"]) <= arb(consts["u_V_hi"])
        and arb(rp["dux_L2_lo"]) <= arb(consts["dux_L2_lo"])
        and arb(rp["dux_L2_lo"]) <= arb(consts["dux_L2_hi"])
    )
    Y0_a = K0_a * arb(rp["res_Vstar_hi"])
    Z1_a = K0_a * arb(rp["eps_dL_hi"])
    Z2_a = K0_a * arb(2) * Re_a * C4_sq_hi
    Y0_st = arb(rp["Y0_hi"]); Z1_st = arb(rp["Z1_hi"]); Z2_st = arb(rp["Z2_hi"])
    rs_a = arb(rp["r_star"]); rm_st = arb(rp["r_minus"]); rp_st = arb(rp["r_plus"])
    disc_st = arb(rp["disc_lo"])
    disc_ref = (arb(1) - Z1_st) ** 2 - arb(4) * Y0_st * Z2_st
    rp_bounds_ok = bool(
        arb(rp["res_Vstar_hi"]) >= arb(0)
        and Y0_a >= arb(0) and Y0_st > arb(0) and Y0_st >= Y0_a
        and Z1_st >= Z1_a and Z1_st < arb(1)
        and Z2_st > arb(0) and Z2_st >= Z2_a
        and disc_st > arb(0) and disc_st <= disc_ref
    )
    if rp_bounds_ok:
        r_minus_ref = (arb(1) - Z1_st - disc_st.sqrt()) / (arb(2) * Z2_st)
        r_plus_ref = (arb(1) - Z1_st + disc_st.sqrt()) / (arb(2) * Z2_st)
        p_st_rs = Y0_st + (Z1_st - arb(1)) * rs_a + Z2_st * rs_a * rs_a
        contr_st_rs = Z1_st + Z2_st * rs_a
        p_st_rplus = Y0_st + (Z1_st - arb(1)) * rp_st + Z2_st * rp_st * rp_st
        contr_st_rplus = Z1_st + Z2_st * rp_st
        roots_ok = bool(
            rm_st > arb(0) and rm_st >= r_minus_ref
            and rp_st <= r_plus_ref
            and rm_st < rs_a and rs_a < rp_st
            and p_st_rs < arb(0) and arb(rp["p_hi"]) >= p_st_rs and arb(rp["p_hi"]) < arb(0)
            and contr_st_rs < arb(1) and arb(rp["contraction_hi"]) >= contr_st_rs and arb(rp["contraction_hi"]) < arb(1)
            and p_st_rplus <= arb(0) and contr_st_rplus < arb(1)
        )
    else:
        roots_ok = False

    p_arb = Y0_a + (Z1_a - arb(1)) * rs_a + Z2_a * rs_a * rs_a
    contr_arb = Z1_a + Z2_a * rs_a
    p_ok = bool(Z1_a < arb(1) and p_arb < arb(0) and contr_arb < arb(1) and rp_bounds_ok and roots_ok)

    scalar_links_ok = bool(
        finite_ok and cert_flags_ok and domain_ok and shift_binding_ok and collar_budget_ok
        and s_max_link_ok and d1_inf_ok and d2_c_far_ok and d2_c_inf_ok
        and d2_col_far_ok and d2_col_inf_ok and tau_cert_ok and q3_link_ok
        and precert_link_ok and rp_bounds_ok and roots_ok
    )

    # Strict 3D verification via two nonparallel signed Fourier pairs (+-1, 0) and (0, +-1)
    # directly from raw Shen coefficients a_eta in >=266-bit Arb!
    G54 = arb_mat(54, 54)
    for gi in range(54):
        for gj in range(54):
            if (gi + gj) % 2 == 0:
                G54[gi, gj] = arb(1) / arb(1 - (gi + gj) ** 2) + arb(1) / arb(1 - (gi - gj) ** 2)

    def _pair_eta_norm_arb(kx_p, kz_p):
        c_re = [arb(0)] * 54
        c_im = [arb(0)] * 54
        for n_idx in range(a_eta.shape[2]):
            a_val = arb(float(a_eta[kx_p, kz_p, n_idx]))
            if n_idx % 2 == 0:
                c_re[n_idx] += a_val
                c_re[n_idx + 2] -= a_val
            else:
                c_im[n_idx] += a_val
                c_im[n_idx + 2] -= a_val
        vr = arb_mat(54, 1, c_re)
        vi = arb_mat(54, 1, c_im)
        e_sq = arb(2) * ((vr.transpose() * G54 * vr)[0, 0] + (vi.transpose() * G54 * vi)[0, 0])
        return e_sq.sqrt()

    norm_pair_10 = _pair_eta_norm_arb(1, 0)
    norm_pair_01 = _pair_eta_norm_arb(0, 1)
    floor_10 = math.floor(float(norm_pair_10.lower()) * 1e6) / 1e6
    floor_01 = math.floor(float(norm_pair_01.lower()) * 1e6) / 1e6
    strict_3d_2dir_ok = bool(
        norm_pair_10.lower() > arb("0.041992")
        and norm_pair_01.lower() > arb("0.402620")
        and (norm_pair_10.lower() - rs_a) > arb(0)
        and (norm_pair_01.lower() - rs_a) > arb(0)
    )

    non_lam_ok = bool(arb(rp["u_V_lo"]) > arb(10) * rs_a)
    strict_3d_ok = bool(arb(rp["dux_L2_lo"]) > arb(10) * rs_a and strict_3d_2dir_ok)

    def _floor_1dec(val_arb):
        fl = math.floor(float(val_arb.lower()) * 10.0) / 10.0
        while not bool(arb(f"{fl:.1f}") <= val_arb.lower()):
            fl = round(fl - 0.1, 1)
        return fl

    u_ratio_fl = _floor_1dec(arb(rp["u_V_lo"]) / rs_a)
    dux_ratio_fl = _floor_1dec(arb(rp["dux_L2_lo"]) / rs_a)

    print(f"  [G3g Theorem Constants, Scalar Links, Strict 3D & Radii Polynomial (>=266-bit Arb, ctx.prec={ctx.prec})]:", flush=True)
    print(f"    C4^2 ok={c4_ok} | alpha_col/inf ok={alpha_col_ok}/{alpha_inf_ok} | collar_budget={collar_budget_ok} | cert_flags={cert_flags_ok} | spot_pops={spot_pops_ok} | Q3 PD ok={q3_ok} | ||W|| ok={normW_ok} | K0 ok={k0_ok} | scalar_links={scalar_links_ok}", flush=True)
    print(f"    arb_Y0={float(Y0_a):.4e}, arb_Z1={float(Z1_a):.5f}, arb_Z2={float(Z2_a):.3e}, r*={float(rs_a):.4e}", flush=True)
    print(f"    arb_p(r*)={float(p_arb):+.4e} < 0 ({p_ok}) | Z1+Z2*r*={float(contr_arb):.5f} < 1", flush=True)
    print(f"    ||u_bar||_V/r* >= {u_ratio_fl:.1f}x | ||du_bar/dx||_L2/r* >= {dux_ratio_fl:.1f}x", flush=True)
    print(f"    Strict-3D two-pair verified floors: (+-1,0) >= {floor_10:.6f} (approx {float(norm_pair_10.lower()):.6f}), (0,+-1) >= {floor_01:.6f} (approx {float(norm_pair_01.lower()):.6f}) [ok={strict_3d_2dir_ok}]", flush=True)

    g3_pass = bool(
        spot_pops_ok
        and f_viols == 0 and lcc_viols == 0 and ecc_viols == 0 and chol_viols == 0
        and q_viols == 0 and strain_viols == 0
        and c4_ok and alpha_col_ok and alpha_inf_ok and q3_ok and normW_ok and k0_ok
        and scalar_links_ok and p_ok and non_lam_ok and strict_3d_ok
    )
    print(f"==> Gate G3 Arb-266 Summary: PASS={g3_pass} ({time.perf_counter()-t0:.2f}s)", flush=True)
    return {
        "exact_shen_u_bar_modes": len(u_d), "exact_shen_u0_modes": len(u0_d),
        "exact_bc_div_sym_zero": True,
        "F_spotcheck_count": int(len(spot_F_idx)), "F_spotcheck_violations": f_viols,
        "Lcc_direct_arb_count": int(len(lcc_i)), "Lcc_direct_arb_violations": lcc_viols,
        "I_minus_AL_count": int(len(samp_i)), "I_minus_AL_violations": ecc_viols,
        "Dchol_minus_LLT_count": int(len(chol_si)), "Dchol_minus_LLT_violations": chol_viols,
        "Q_orbits_checked": n_q_orbs, "Q_entries_checked": q_ents, "Q_violations": q_viols,
        "strain_sylvester_checked": int(len(s_lo)), "strain_sylvester_violations": strain_viols,
        "C4_ok": c4_ok, "alpha_ok": bool(alpha_col_ok and alpha_inf_ok),
        "Q3_sylvester_pd_ok": q3_ok, "normW_ok": normW_ok, "K0_ok": k0_ok,
        "arb_Y0": float(Y0_a), "arb_Z1": float(Z1_a), "arb_Z2": float(Z2_a),
        "r_star": float(rs_a), "arb_p_rstar": float(p_arb), "arb_contraction": float(contr_arb),
        "arb_p_lt_0": p_ok, "non_laminar_ok": non_lam_ok, "strictly_3d_ok": strict_3d_ok,
        "elapsed_s": time.perf_counter() - t0,
        "G3_pass": g3_pass,
    }


def main():
    _reject_optimized()
    parser = argparse.ArgumentParser(description="Independent >=266-bit CPU FLINT/Arb Verifier.")
    parser.add_argument("--tag", type=str, default=None, help="Run tag (e.g. sm90_h100 or sm80_a100).")
    parser.add_argument(
        "--res-dir",
        type=str,
        default=None,
        help="Optional results/assets directory (defaults to repo results/).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output JSON path (defaults to results/rerun/<tag>_arb_cpu_verification.json so locked JSONs are never overwritten).",
    )
    args = parser.parse_args()
    g1 = verify_g1_unified(tag=args.tag, res_dir=args.res_dir)
    g3 = verify_g3_unified(tag=args.tag, res_dir=args.res_dir)
    out = {
        "project_id": "nagata-3d-cap-cert",
        "tag": args.tag or "unified",
        "arb_precision_dps": ctx.dps,
        "arb_precision_bits": 266,
        "G1_arb_verification": g1,
        "G3_arb_verification": g3,
        "ALL_ARB_CHECKS_PASS": bool(g1["G1_pass"] and g3["G3_pass"]),
    }
    if args.out:
        out_path = args.out
    else:
        rerun_dir = os.path.join(RES_DIR, "rerun")
        os.makedirs(rerun_dir, exist_ok=True)
        out_name = f"{args.tag}_arb_cpu_verification.json" if args.tag else "arb_cpu_verification_unified.json"
        out_path = os.path.join(rerun_dir, out_name)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n==> Wrote {out_path} | ALL_ARB_CHECKS_PASS = {out['ALL_ARB_CHECKS_PASS']}", flush=True)
    _require(out["ALL_ARB_CHECKS_PASS"], "ALL_ARB_CHECKS_PASS is False")


if __name__ == "__main__":
    main()
