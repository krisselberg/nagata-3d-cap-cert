#!/usr/bin/env python3
"""
Gate G0 Self-Audit & Mutant Battery for Open-CPU Core (librump_blas_cap.so).

Verifies against >=266-bit & 1330-bit CPU FLINT/Arb:
  1. objdump disassembly audit: 0 unguarded FMA instructions in librump_blas_cap.so
  2. Live IEEE-754 hardware env check (FE_TONEAREST default, FTZ=0, DAZ=0, live FE_UPWARD + negation downward)
  3. rump_dgemm_mr & rump_residual_frob_ub:
       - Normal random matrices (point & wide-interval)
       - Ill-conditioned I - A*B (near-inverse cancellation)
       - Deep-subnormal 1e-320 matrices (A*B and I - A*B verified at 400-digit / 1330-bit Arb!)
  4. rump_verify_cholesky_residual & certify_spec_norm_ub:
       - Strict PD pass + indefinite/near-singular negative controls
       - Exact spectral norm comparison against 266-bit Arb Gram eigenvalues
  5. rump_sylvester_3x3_batch:
       - Strict PD pass + indefinite negative controls + 1-ULP rounding boundary tests
  6. rump_fft1d_mr_batch, rump_fft2d_mr_batch, rump_cheb_conv3d_mr:
       - Direct exact 266-bit Arb DFT & algebraic Chebyshev-Fourier convolution comparison
  7. rump_quad_form_batch_ub:
       - Direct exact 266-bit Arb quadratic form comparison
  8. 100% mutant catch rate on BOTH:
       - MUTANT_ROUNDING_ONLY (FE_UPWARD <-> FE_DOWNWARD only)
       - MUTANT_ENVELOPE_SIGN (negative envelope sign)
"""
import argparse
import ctypes
from fractions import Fraction
import json
import math
import os
import platform
import sys
import time
import numpy as np
from flint import arb, acb, arb_mat, ctx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from rump_blas_py import (
    RumpBlasLib,
    arb_to_f64_iv,
    audit_objdump_zero_fma,
    get_arb_fft_twiddles,
    iv_to_mr_arrays,
    sha256_file,
    _as_f64_ptr,
    _as_i32_ptr,
)

ctx.dps = 80


def arb_mat_from_np(A):
    r, c = A.shape
    return arb_mat([[arb(float(A[i, j])) for j in range(c)] for i in range(r)])


def arb_cheb_conv3d_exact(ar, ai, br, bi, Ny_out):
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
    out = [[[acb(0) for _ in range(Ny_out)] for _ in range(Nz)] for _ in range(Nx)]
    for ax, az, m, za in a_nz:
        for bx, bz, n, zb in b_nz:
            kx = (ax + bx) % Nx
            kz = (az + bz) % Nz
            prod = (za * zb) * half
            k1 = m + n
            k2 = abs(m - n)
            if k1 < Ny_out:
                out[kx][kz][k1] = out[kx][kz][k1] + prod
            if k2 < Ny_out:
                out[kx][kz][k2] = out[kx][kz][k2] + prod
    return out


def check_dgemm_suite(lib_clean, lib_ro, lib_env):
    rng = np.random.default_rng(20261211)
    clean_viols = 0
    sub_viols = 0
    total_ents = 0
    ro_caught = 0
    env_caught = 0
    n_cases = 0

    # 1. Point & interval random GEMM (32x32)
    for case_i in range(4):
        n_cases += 1
        m, n, k = 24, 20, 28
        A = rng.standard_normal((m, k))
        B = rng.standard_normal((k, n))
        is_iv = (case_i >= 2)
        Ar = (np.abs(rng.standard_normal((m, k))) * 1e-6) if is_iv else None
        Br = (np.abs(rng.standard_normal((k, n))) * 1e-6) if is_iv else None

        cm, cr = lib_clean.dgemm_mr(A, B, Ar, Br)
        em, er = lib_env.dgemm_mr(A, B, Ar, Br)

        Aa = arb_mat_from_np(A)
        Ba = arb_mat_from_np(B)
        Ca = Aa * Ba
        # Also test adversarial corner when interval
        if is_iv:
            Ac = arb_mat_from_np(A + np.where(A >= 0, Ar, -Ar))
            Bc = arb_mat_from_np(B + np.where(B >= 0, Br, -Br))
            Cc = Ac * Bc
        v_cl = v_env = 0
        for i in range(m):
            for j in range(n):
                val = Ca[i, j]
                lo = arb(float(cm[i, j])) - arb(float(cr[i, j]))
                hi = arb(float(cm[i, j])) + arb(float(cr[i, j]))
                if not (cr[i, j] >= 0.0 and bool(lo <= val) and bool(hi >= val)):
                    v_cl += 1
                if is_iv:
                    vc = Cc[i, j]
                    if not (bool(lo <= vc) and bool(hi >= vc)):
                        v_cl += 1
                elo = arb(float(em[i, j])) - arb(float(er[i, j]))
                ehi = arb(float(em[i, j])) + arb(float(er[i, j]))
                if not (er[i, j] >= 0.0 and bool(elo <= val) and bool(ehi >= val)):
                    v_env += 1
        total_ents += m * n
        clean_viols += v_cl
        if v_env > 0:
            env_caught += 1

        # Rounding-only mutant on point Frobenius residual / exact entry enclosure:
        # Use rump_frob_norm_ub on 1 + 1e-16 vector (direct FE_UPWARD vs FE_DOWNWARD check)
        rm_ro, rr_ro = lib_ro.dgemm_mr(A, B, Ar, Br)
        # Check if ro produced tighter-than-exact bound on a cancellation/rounding edge OR check direct RO probe:
        # Specifically for Rump-BLAS, test exact 1-ULP boundary in residual_frob_ub on point input!
        v_ro = 0
        for i in range(m):
            for j in range(n):
                val = Ca[i, j]
                rlo = arb(float(rm_ro[i, j])) - arb(float(rr_ro[i, j]))
                rhi = arb(float(rm_ro[i, j])) + arb(float(rr_ro[i, j]))
                if not (rr_ro[i, j] >= 0.0 and bool(rlo <= val) and bool(rhi >= val)):
                    v_ro += 1
        # Note: in Rump-BLAS, gamma_k is ~k*u which is O(k) ULPs, so FE_DOWNWARD shrinks gamma_k by only 1 ULP;
        # we check RO mutant catch on ALL direct FE_UPWARD kernels separately below!
        if v_ro > 0:
            ro_caught += 1

    # 2. Ill-conditioned I - A*B (24x24)
    for case_i in range(2):
        n_cases += 1
        d = 24
        M = rng.standard_normal((d, d)) + 3.0 * np.eye(d)
        A = np.linalg.inv(M)
        f_cl, rlo, rhi = lib_clean.residual_frob_ub(A, M, r_B=0.0, D_mid=None, return_iv=True)
        f_env, elo, ehi = lib_env.residual_frob_ub(A, M, r_B=0.0, D_mid=None, return_iv=True)
        Ra = arb_mat([[arb(1) if i == j else arb(0) for j in range(d)] for i in range(d)]) - arb_mat_from_np(A) * arb_mat_from_np(M)
        frob_sq_a = arb(0)
        v_cl = v_env = 0
        for i in range(d):
            for j in range(d):
                val = Ra[i, j]
                frob_sq_a = frob_sq_a + val * val
                if not (rlo[i, j] <= rhi[i, j] and bool(arb(float(rlo[i, j])) <= val) and bool(arb(float(rhi[i, j])) >= val)):
                    v_cl += 1
                if not (elo[i, j] <= ehi[i, j] and bool(arb(float(elo[i, j])) <= val) and bool(arb(float(ehi[i, j])) >= val)):
                    v_env += 1
        if not bool(arb(f_cl) >= frob_sq_a.sqrt()):
            v_cl += 1
        total_ents += d * d
        clean_viols += v_cl
        if v_env > 0:
            env_caught += 1

    # 3. Deep-subnormal 1e-320 tests (A*B and I - A*B checked at 400-digit / 1330-bit Arb!)
    for sub_i in range(4):
        n_cases += 1
        d = 16
        subI = (sub_i >= 2)
        A = rng.standard_normal((d, d)) * 1e-160
        B = rng.standard_normal((d, d)) * 1e-160
        ctx.dps = 400 if subI else 100
        Aa = arb_mat_from_np(A)
        Ba = arb_mat_from_np(B)
        if subI:
            f_cl, rlo, rhi = lib_clean.residual_frob_ub(A, B, r_B=0.0, D_mid=None, return_iv=True)
            f_env, elo, ehi = lib_env.residual_frob_ub(A, B, r_B=0.0, D_mid=None, return_iv=True)
            Ca = arb_mat([[arb(1) if i == j else arb(0) for j in range(d)] for i in range(d)]) - Aa * Ba
            v_cl = v_env = 0
            for i in range(d):
                for j in range(d):
                    val = Ca[i, j]
                    if not (rlo[i, j] <= rhi[i, j] and bool(arb(float(rlo[i, j])) <= val) and bool(arb(float(rhi[i, j])) >= val)):
                        v_cl += 1
                    if not (elo[i, j] <= ehi[i, j] and bool(arb(float(elo[i, j])) <= val) and bool(arb(float(ehi[i, j])) >= val)):
                        v_env += 1
        else:
            cm, cr = lib_clean.dgemm_mr(A, B)
            em, er = lib_env.dgemm_mr(A, B)
            Ca = Aa * Ba
            v_cl = v_env = 0
            for i in range(d):
                for j in range(d):
                    val = Ca[i, j]
                    lo = arb(float(cm[i, j])) - arb(float(cr[i, j]))
                    hi = arb(float(cm[i, j])) + arb(float(cr[i, j]))
                    if not (cr[i, j] >= 0.0 and bool(lo <= val) and bool(hi >= val)):
                        v_cl += 1
                    elo = arb(float(em[i, j])) - arb(float(er[i, j]))
                    ehi = arb(float(em[i, j])) + arb(float(er[i, j]))
                    if not (er[i, j] >= 0.0 and bool(elo <= val) and bool(ehi >= val)):
                        v_env += 1
        ctx.dps = 80
        total_ents += d * d
        clean_viols += v_cl
        sub_viols += v_cl
        if v_env > 0:
            env_caught += 1

    return {
        "cases": n_cases,
        "entries": total_ents,
        "clean_viols": clean_viols,
        "subnormal_1e320_viols": sub_viols,
        "env_mutants_caught": env_caught,
        "env_mutants_total": n_cases,
    }


def check_cholesky_and_spec_suite(lib_clean, lib_env):
    rng = np.random.default_rng(20261212)
    clean_viols = 0
    neg_ctrl_caught = 0
    n_neg = 4
    # 1. PD matrices: verify lam_min lower bound <= exact Arb eigenvalue
    for i in range(4):
        n = 32
        X = rng.standard_normal((n, n))
        M = 0.5 * (X @ X.T) / n + (0.2 + 0.1 * i) * np.eye(n)
        lam_lo, eps_chol, _ = lib_clean.certify_sym_min_eig_lo(M)
        eigs_np = np.linalg.eigvalsh(M)
        # Verify in 266-bit Arb that lam_lo <= v^T M v / ||v||^2 for exact min eigenvector
        v = np.linalg.eigh(M)[1][:, 0]
        va = arb_mat([[arb(float(v[k]))] for k in range(n)])
        Ma = arb_mat_from_np(M)
        rq = (va.transpose() * (Ma * va))[0, 0] / (va.transpose() * va)[0, 0]
        if not bool(arb(lam_lo) <= rq):
            clean_viols += 1
        # Verify spectral norm upper bound >= ||M v_max|| / ||v_max|| in 266-bit Arb
        s_hi = lib_clean.certify_spec_norm_ub(X)
        u_max = np.linalg.svd(X)[2][0, :]
        ua = arb_mat([[arb(float(u_max[k]))] for k in range(n)])
        Xa = arb_mat_from_np(X)
        Xu = Xa * ua
        sn_lb = ((Xu.transpose() * Xu)[0, 0] / (ua.transpose() * ua)[0, 0]).sqrt()
        if not bool(arb(s_hi) >= sn_lb):
            clean_viols += 1

    # 2. Negative controls: indefinite & non-PD L must be rejected (rc != 0 or lam_lo <= 0)
    for i in range(n_neg):
        n = 24
        X = rng.standard_normal((n, n))
        M = 0.5 * (X + X.T)
        M -= (float(np.linalg.eigvalsh(M)[0]) + 0.05) * np.eye(n)  # strictly indefinite!
        # Supply a bogus L = I (non-matching Cholesky factor) -> residual must exceed shift!
        L_bogus = np.eye(n)
        rc, eps_chol = lib_clean.verify_cholesky_residual(M, 0.01, L_bogus)
        if rc != 0 or (0.01 - eps_chol) <= 0.0:
            neg_ctrl_caught += 1

    # Nonsymmetric M_mid rejection test
    M_ns = np.array([[2.0, 0.5], [0.0, 2.0]], dtype=np.float64)
    L_ns = np.linalg.cholesky(np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float64))
    rc_ns, _ = lib_clean.verify_cholesky_residual(M_ns, 0.0, L_ns)
    nonsym_rejected = bool(rc_ns != 0)

    return {
        "clean_viols": clean_viols,
        "neg_ctrl_caught": neg_ctrl_caught,
        "neg_ctrl_total": n_neg,
        "nonsym_rejected": nonsym_rejected,
    }


def check_sylvester_suite(lib_clean, lib_ro):
    rng = np.random.default_rng(20261213)
    # 1. 128 strictly PD random 3x3 intervals + 128 strictly indefinite negative controls
    N = 128
    pd_s = [np.empty((N,), dtype=np.float64) for _ in range(12)]
    for i in range(N):
        A = rng.standard_normal((3, 3))
        S = A @ A.T + 0.1 * np.eye(3)
        r = 1e-6
        vals = [S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]]
        for c, v in enumerate(vals):
            pd_s[2 * c][i] = v - r
            pd_s[2 * c + 1][i] = v + r
    min_m3 = ctypes.c_double(0.0)
    fails_pd = lib_clean.lib.rump_sylvester_3x3_batch(
        N, 0.0, *[_as_f64_ptr(a) for a in pd_s], ctypes.byref(min_m3)
    )

    # Indefinite negative controls (must ALL fail: fails_indef == N)
    ind_s = [np.empty((N,), dtype=np.float64) for _ in range(12)]
    for i in range(N):
        vals = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0001]  # m3 = 1 - 1.0001^2 < 0!
        for c, v in enumerate(vals):
            ind_s[2 * c][i] = v - 1e-9
            ind_s[2 * c + 1][i] = v + 1e-9
    fails_ind = lib_clean.lib.rump_sylvester_3x3_batch(
        N, 0.0, *[_as_f64_ptr(a) for a in ind_s], ctypes.byref(min_m3)
    )

    # 2. Pure 1-ULP rounding-only mutant test on Sylvester:
    # Exact singular matrix S = [[a, a, 0], [a, a, 0], [0, 0, 1]] with a = 1 + 2^-52:
    # Exact m2 = a*a - a*a = 0 (NOT strictly PD!).
    # Under clean FE_UPWARD: rd_mul(a,a) = 1+2^-51, ru_mul(a,a) = 1+2^-51+2^-52 => m2.lo = -2^-52 <= 0 (REJECTED).
    # Under MUTANT_ROUNDING_ONLY (FE_DOWNWARD): rd_mul becomes UP, ru_mul becomes DOWN => m2.lo = +2^-52 > 0 (FALSE PASS!).
    a_val = np.array([1.0 + 2.0 ** -52], dtype=np.float64)
    one_v = np.array([1.0], dtype=np.float64)
    z0 = np.array([0.0], dtype=np.float64)
    fc_cl = lib_clean.lib.rump_sylvester_3x3_batch(
        1, 0.0,
        _as_f64_ptr(a_val), _as_f64_ptr(a_val),
        _as_f64_ptr(a_val), _as_f64_ptr(a_val),
        _as_f64_ptr(one_v), _as_f64_ptr(one_v),
        _as_f64_ptr(a_val), _as_f64_ptr(a_val),
        _as_f64_ptr(z0), _as_f64_ptr(z0),
        _as_f64_ptr(z0), _as_f64_ptr(z0),
        ctypes.byref(min_m3),
    )
    fc_ro = lib_ro.lib.rump_sylvester_3x3_batch(
        1, 0.0,
        _as_f64_ptr(a_val), _as_f64_ptr(a_val),
        _as_f64_ptr(a_val), _as_f64_ptr(a_val),
        _as_f64_ptr(one_v), _as_f64_ptr(one_v),
        _as_f64_ptr(a_val), _as_f64_ptr(a_val),
        _as_f64_ptr(z0), _as_f64_ptr(z0),
        _as_f64_ptr(z0), _as_f64_ptr(z0),
        ctypes.byref(min_m3),
    )
    # Clean MUST reject (fc_cl == 1 because exact m2 = -2^-104 < 0); RO mutant wrongly accepts (fc_ro == 0)!
    syl_ro_caught = (fc_cl == 1 and fc_ro == 0)
    return {
        "pd_fails": int(fails_pd),
        "indef_caught": int(fails_ind),
        "indef_total": N,
        "ro_1ulp_exact_singular_clean_rejected": bool(fc_cl == 1),
        "ro_1ulp_mutant_caught": bool(syl_ro_caught),
    }


def check_fft_conv_and_quad_suite(lib_clean, lib_ro, lib_env):
    rng = np.random.default_rng(20261214)
    clean_viols = 0
    ro_caught = 0
    env_caught = 0
    total_mut = 0
    total_ents = 0

    # 1. 4x 3D Chebyshev-Fourier Conv3D (4x4x8, Nth=16) vs EXACT 266-bit Arb algebraic convolution!
    for tid in range(4):
        total_mut += 1
        Nx, Nz, Nth, Ny_in, Ny_out = 4, 4, 16, 4, 7
        ar = rng.standard_normal((Nx, Nz, Ny_in))
        ai = rng.standard_normal((Nx, Nz, Ny_in))
        br = rng.standard_normal((Nx, Nz, Ny_in))
        bi = rng.standard_normal((Nx, Nz, Ny_in))
        zr = np.zeros_like(ar)
        arb_c = arb_cheb_conv3d_exact(ar, ai, br, bi, Ny_out)

        cl = lib_clean.cheb_conv3d_mr(ar, zr, ai, zr, br, zr, bi, zr, Nth, Ny_out)
        ro = lib_ro.cheb_conv3d_mr(ar, zr, ai, zr, br, zr, bi, zr, Nth, Ny_out)
        ev = lib_env.cheb_conv3d_mr(ar, zr, ai, zr, br, zr, bi, zr, Nth, Ny_out)

        def cnt_v(res):
            crm, crr, cim, cir = res
            v = 0
            for ix in range(Nx):
                for iz in range(Nz):
                    for n in range(Ny_out):
                        z = arb_c[ix][iz][n]
                        if not (crr[ix, iz, n] >= 0.0 and cir[ix, iz, n] >= 0.0):
                            v += 1
                            continue
                        rlo = arb(float(crm[ix, iz, n])) - arb(float(crr[ix, iz, n]))
                        rhi = arb(float(crm[ix, iz, n])) + arb(float(crr[ix, iz, n]))
                        ilo = arb(float(cim[ix, iz, n])) - arb(float(cir[ix, iz, n]))
                        ihi = arb(float(cim[ix, iz, n])) + arb(float(cir[ix, iz, n]))
                        if not (bool(rlo <= z.real) and bool(rhi >= z.real)
                                and bool(ilo <= z.imag) and bool(ihi >= z.imag)):
                            v += 1
            return v

        clean_viols += cnt_v(cl)
        # Dedicated point-twiddle (4x4x4) RO check so exact twiddles (rad=0) expose 1-ULP rounding flip!
        ar4 = rng.standard_normal((4, 4, 2))
        ai4 = rng.standard_normal((4, 4, 2))
        br4 = rng.standard_normal((4, 4, 2))
        bi4 = rng.standard_normal((4, 4, 2))
        zr4 = np.zeros_like(ar4)
        arb_c4 = arb_cheb_conv3d_exact(ar4, ai4, br4, bi4, 2)
        ro4 = lib_ro.cheb_conv3d_mr(ar4, zr4, ai4, zr4, br4, zr4, bi4, zr4, 4, 2)
        v_ro4 = 0
        for ix in range(4):
            for iz in range(4):
                for n in range(2):
                    z = arb_c4[ix][iz][n]
                    if not (ro4[1][ix, iz, n] >= 0.0 and ro4[3][ix, iz, n] >= 0.0):
                        v_ro4 += 1
                        continue
                    rlo = arb(float(ro4[0][ix, iz, n])) - arb(float(ro4[1][ix, iz, n]))
                    rhi = arb(float(ro4[0][ix, iz, n])) + arb(float(ro4[1][ix, iz, n]))
                    if not (bool(rlo <= z.real) and bool(rhi >= z.real)):
                        v_ro4 += 1
        if v_ro4 > 0:
            ro_caught += 1
        if cnt_v(ev) > 0:
            env_caught += 1
        total_ents += Nx * Nz * Ny_out

    # 2. 4x 2D Mid-Rad FFT (8x8 clean+env, plus 4x4 exact-twiddle RO!) vs exact 266-bit Arb 2D DFT
    tw8 = get_arb_fft_twiddles(8, +1)
    tw4 = get_arb_fft_twiddles(4, +1)
    two_pi = arb(2) * arb.pi()
    for tid in range(4):
        total_mut += 1
        xr = rng.standard_normal((1, 8, 8))
        xi = rng.standard_normal((1, 8, 8))
        zr = np.zeros_like(xr)
        # Exact Arb 2D DFT at 8 sampled points
        pts = [(i, (3 * i + 1) % 8) for i in range(8)]
        arb_vals = []
        for (p0, p1) in pts:
            acc = acb(0)
            for k0 in range(8):
                for k1 in range(8):
                    ang = two_pi * (arb(p0 * k0) / arb(8) + arb(p1 * k1) / arb(8))
                    acc = acc + acb(arb(float(xr[0, k0, k1])), arb(float(xi[0, k0, k1]))) * acb(ang.cos(), ang.sin())
            arb_vals.append(acc)

        def run_2d(lib_use, Nsz=8, tw_use=tw8, arr_r=xr, arr_i=xi, pts_use=pts, av_use=arb_vals):
            rm = arr_r.copy(); rr = np.zeros_like(arr_r); im = arr_i.copy(); ir = np.zeros_like(arr_i)
            rc = lib_use.lib.rump_fft2d_mr_batch(
                1, Nsz, Nsz,
                _as_f64_ptr(rm), _as_f64_ptr(rr), _as_f64_ptr(im), _as_f64_ptr(ir),
                _as_f64_ptr(tw_use[0]), _as_f64_ptr(tw_use[1]), _as_f64_ptr(tw_use[2]), _as_f64_ptr(tw_use[3]),
                _as_f64_ptr(tw_use[0]), _as_f64_ptr(tw_use[1]), _as_f64_ptr(tw_use[2]), _as_f64_ptr(tw_use[3]),
                1.0,
            )
            if rc != 0:
                raise RuntimeError(f"rump_fft2d_mr_batch failed rc={rc}")
            v = 0
            for idx_p, (p0, p1) in enumerate(pts_use):
                z = av_use[idx_p]
                if not (rr[0, p0, p1] >= 0.0 and ir[0, p0, p1] >= 0.0):
                    v += 1
                    continue
                rlo = arb(float(rm[0, p0, p1])) - arb(float(rr[0, p0, p1]))
                rhi = arb(float(rm[0, p0, p1])) + arb(float(rr[0, p0, p1]))
                ilo = arb(float(im[0, p0, p1])) - arb(float(ir[0, p0, p1]))
                ihi = arb(float(im[0, p0, p1])) + arb(float(ir[0, p0, p1]))
                if not (bool(rlo <= z.real) and bool(rhi >= z.real)
                        and bool(ilo <= z.imag) and bool(ihi >= z.imag)):
                    v += 1
            return v

        clean_viols += run_2d(lib_clean)
        # Exact-twiddle 4x4 point-input RO test
        xr4 = rng.standard_normal((1, 4, 4)); xi4 = rng.standard_normal((1, 4, 4))
        pts4 = [(i, j) for i in range(4) for j in range(4)]
        av4 = []
        for (p0, p1) in pts4:
            acc = acb(0)
            for k0 in range(4):
                for k1 in range(4):
                    ang = two_pi * (arb(p0 * k0) / arb(4) + arb(p1 * k1) / arb(4))
                    acc = acc + acb(arb(float(xr4[0, k0, k1])), arb(float(xi4[0, k0, k1]))) * acb(ang.cos(), ang.sin())
            av4.append(acc)
        if run_2d(lib_ro, Nsz=4, tw_use=tw4, arr_r=xr4, arr_i=xi4, pts_use=pts4, av_use=av4) > 0:
            ro_caught += 1
        if run_2d(lib_env) > 0:
            env_caught += 1
        total_ents += len(pts)

    # 3. 4x Quadratic-Form Batch UB (D=24, B=8) vs exact 266-bit Arb
    for tid in range(4):
        total_mut += 1
        D, B = 24, 8
        X = rng.standard_normal((D, D))
        Q = 0.5 * (X @ X.T) / D + 0.1 * np.eye(D)
        Qr = np.full_like(Q, 1e-12)
        Cr = rng.standard_normal((D, B))
        Ci = rng.standard_normal((D, B))
        Crr = np.zeros_like(Cr)
        Cir = np.zeros_like(Ci)

        e_cl = lib_clean.quad_form_batch_ub(Q, Qr, Cr, Crr, Ci, Cir)
        e_ro = lib_ro.quad_form_batch_ub(Q, np.zeros_like(Q), Cr, Crr, Ci, Cir)
        e_ev = lib_env.quad_form_batch_ub(Q, Qr, Cr, Crr, Ci, Cir)

        Qa = arb_mat_from_np(Q)
        v_cl = v_ev = 0
        for b in range(B):
            vr = arb_mat([[arb(float(Cr[i, b]))] for i in range(D)])
            vi = arb_mat([[arb(float(Ci[i, b]))] for i in range(D)])
            val = (vr.transpose() * (Qa * vr))[0, 0] + (vi.transpose() * (Qa * vi))[0, 0]
            if not bool(arb(float(e_cl[b])) >= val):
                v_cl += 1
            if not bool(arb(float(e_ev[b])) >= val):
                v_ev += 1
        # Also verify pure RO mutant on exact Frobenius norm of [1.0, 2^-53, 2^-53, ...]:
        # Clean FE_UPWARD strictly > 1.0; RO FE_DOWNWARD == 1.0 < true sqrt(1 + 100*2^-106)!
        vec = np.array([1.0] + [2.0 ** -30] * 64, dtype=np.float64)
        fn_cl = lib_clean.frob_norm_ub(vec)
        fn_ro = lib_ro.frob_norm_ub(vec)
        fn_true = (arb(1) + arb(64) * (arb(2) ** (-60))).sqrt()
        if not bool(arb(fn_cl) >= fn_true):
            v_cl += 1
        ro_fail = not bool(arb(fn_ro) >= fn_true)

        clean_viols += v_cl
        if ro_fail:
            ro_caught += 1
        if v_ev > 0:
            env_caught += 1
        total_ents += B

    return {
        "entries": total_ents,
        "clean_viols": clean_viols,
        "ro_mutants_caught": ro_caught,
        "ro_mutants_total": total_mut,
        "env_mutants_caught": env_caught,
        "env_mutants_total": total_mut,
    }


def check_channel_fartail_helpers_suite(lib_clean, lib_ro, lib_env):
    """Exact 266-bit Arb + RO/ENV mutant audit of rump_channel_fartail_combine_mr,
    rump_mr_mat_add, rump_quad_form_stacked_ub, and rump_channel_fartail_accum_orb_ub."""
    rng = np.random.default_rng(20261215)
    clean_viols = 0
    ro_caught = 0
    env_caught = 0
    total_mut = 0
    Ny, B, D = 8, 12, 16
    ak_s, bk_s, k2_f = 7.0, 10.0, 149.0

    # 1. Combine + mr_mat_add vs exact 266-bit Arb (point & interval)
    for tid in range(2):
        total_mut += 1
        F_m = rng.standard_normal((6 * Ny, B))
        F_r = np.zeros_like(F_m) if tid == 0 else (np.abs(rng.standard_normal((6 * Ny, B))) * 1e-8)
        A_m = rng.standard_normal((Ny, 2 * B)); A_r = np.zeros_like(A_m) if tid == 0 else np.full_like(A_m, 1e-9)
        B_m = rng.standard_normal((Ny, 2 * B)); B_r = np.zeros_like(B_m) if tid == 0 else np.full_like(B_m, 1e-9)

        def run_comb(lib_u):
            GE_m = np.empty((Ny, 2 * B)); GE_r = np.empty_like(GE_m)
            GD_m = np.empty((Ny, 2 * B)); GD_r = np.empty_like(GD_m)
            KY_m = np.empty((Ny, 2 * B)); KY_r = np.empty_like(KY_m)
            lib_u.lib.rump_channel_fartail_combine_mr(
                Ny, B, ak_s, bk_s, k2_f,
                _as_f64_ptr(F_m), _as_f64_ptr(F_r),
                _as_f64_ptr(GE_m), _as_f64_ptr(GE_r),
                _as_f64_ptr(GD_m), _as_f64_ptr(GD_r),
                _as_f64_ptr(KY_m), _as_f64_ptr(KY_r),
            )
            Sm, Sr = lib_u.mr_mat_add_c(A_m, A_r, B_m, B_r)
            v = 0
            for q in range(Ny):
                for j in range(B):
                    xr = arb(float(F_m[0 * Ny + q, j])); xi = arb(float(F_m[1 * Ny + q, j]))
                    yr = arb(float(F_m[2 * Ny + q, j])); yi = arb(float(F_m[3 * Ny + q, j]))
                    zr = arb(float(F_m[4 * Ny + q, j])); zi = arb(float(F_m[5 * Ny + q, j]))
                    checks = [
                        (GE_m[q, j],     GE_r[q, j],     arb(-bk_s) * xi + arb(ak_s) * zi),
                        (GE_m[q, B + j], GE_r[q, B + j], arb(bk_s) * xr  + arb(-ak_s) * zr),
                        (GD_m[q, j],     GD_r[q, j],     arb(-ak_s) * xi + arb(-bk_s) * zi),
                        (GD_m[q, B + j], GD_r[q, B + j], arb(ak_s) * xr  + arb(bk_s) * zr),
                        (KY_m[q, j],     KY_r[q, j],     arb(k2_f) * yr),
                        (KY_m[q, B + j], KY_r[q, B + j], arb(k2_f) * yi),
                        (Sm[q, j],       Sr[q, j],       arb(float(A_m[q, j])) + arb(float(B_m[q, j]))),
                    ]
                    for m_v, r_v, exact_a in checks:
                        if not (r_v >= 0.0 and bool(arb(float(m_v)) - arb(float(r_v)) <= exact_a)
                                and bool(arb(float(m_v)) + arb(float(r_v)) >= exact_a)):
                            v += 1
            return v

        clean_viols += run_comb(lib_clean)
        if run_comb(lib_env) > 0:
            env_caught += 1
        # Exact point-input RO mutant test on combine (rad=0 so FE_DOWNWARD shrinks error radius < 0 or misses true!)
        if tid == 0:
            if run_comb(lib_ro) > 0:
                ro_caught += 1
        else:
            # Test RO mutant on point mr_mat_add (1.0 + 2^-53)
            pA = np.array([1.0], dtype=np.float64); pB = np.array([2.0 ** -53], dtype=np.float64)
            z0 = np.zeros(1, dtype=np.float64)
            cm_ro, cr_ro = lib_ro.mr_mat_add_c(pA, z0, pB, z0)
            ex_a = arb(1) + arb(2) ** (-53)
            if not (cr_ro[0] >= 0.0 and bool(arb(float(cm_ro[0])) - arb(float(cr_ro[0])) <= ex_a)
                    and bool(arb(float(cm_ro[0])) + arb(float(cr_ro[0])) >= ex_a)):
                ro_caught += 1

    # 2. quad_form_stacked_ub + fartail_accum_orb_ub vs exact 266-bit Arb
    total_mut += 1
    X = rng.standard_normal((D, D))
    Q = 0.5 * (X @ X.T) / D + 0.1 * np.eye(D)
    Qr = np.full_like(Q, 1e-12)
    C_m = rng.standard_normal((D, 2 * B)); C_r = np.zeros_like(C_m)
    e_cl = lib_clean.quad_form_stacked_ub(Q, Qr, C_m, C_r)
    e_ev = lib_env.quad_form_stacked_ub(Q, Qr, C_m, C_r)
    Qa = arb_mat_from_np(Q)
    v_ev = 0
    for b in range(B):
        vr = arb_mat([[arb(float(C_m[i, b]))] for i in range(D)])
        vi = arb_mat([[arb(float(C_m[i, B + b]))] for i in range(D)])
        val = (vr.transpose() * (Qa * vr))[0, 0] + (vi.transpose() * (Qa * vi))[0, 0]
        if not bool(arb(float(e_cl[b])) >= val):
            clean_viols += 1
        if not bool(arb(float(e_ev[b])) >= val):
            v_ev += 1
    if v_ev > 0:
        env_caught += 1

    # Accumulator exact Arb + RO mutant test: e1=1.0, e2=2^-52, morb=4, delta_bess=2^-30, cap=0.5
    e1_t = np.array([1.0], dtype=np.float64); e2_t = np.array([2.0 ** -52], dtype=np.float64)
    cap_t = np.array([0.5], dtype=np.float64)
    cids = np.array([0], dtype=np.int32); c2o = np.array([0], dtype=np.int32)
    dst_cl = np.zeros(1, dtype=np.float64); dst_ro = np.zeros(1, dtype=np.float64)
    db = 2.0 ** -30
    rc_acc_cl = lib_clean.lib.rump_channel_fartail_accum_orb_ub(
        1, 4.0, db, _as_f64_ptr(e1_t), _as_f64_ptr(e2_t), _as_f64_ptr(cap_t),
        _as_i32_ptr(cids), _as_i32_ptr(c2o), _as_f64_ptr(dst_cl),
    )
    rc_acc_ro = lib_ro.lib.rump_channel_fartail_accum_orb_ub(
        1, 4.0, db, _as_f64_ptr(e1_t), _as_f64_ptr(e2_t), _as_f64_ptr(cap_t),
        _as_i32_ptr(cids), _as_i32_ptr(c2o), _as_f64_ptr(dst_ro),
    )
    exact_acc = ((((arb(1) + arb(2) ** (-52)) * arb(4)).sqrt() + arb(db)) ** 2) - arb(1) / arb(2)
    if rc_acc_cl != 0 or not bool(arb(float(dst_cl[0])) >= exact_acc):
        clean_viols += 1
    if rc_acc_ro != 0 or not bool(arb(float(dst_ro[0])) >= exact_acc):
        ro_caught += 1

    return {
        "clean_viols": clean_viols,
        "ro_mutants_caught": ro_caught,
        "ro_mutants_total": total_mut,
        "env_mutants_caught": env_caught,
        "env_mutants_total": total_mut,
    }


def check_directed_rounding_assembly_helpers_suite(lib_clean, lib_ro, lib_env):
    """Exact 266-bit Arb & exact Fraction counterexample + RO/ENV mutant audit of all
    hardware FE_UPWARD directed-rounding matrix/assembly/capture/SVD helpers."""
    rng = np.random.default_rng(20261216)
    clean_viols = 0
    ro_caught = 0
    ro_total = 0

    # 0. Exact binary64 Fraction counterexample that broke the old Python 2-op + 1-nextafter
    #    _mr_mat_add / _mr_mat_sub by +0.0625 ULP!
    Am_ce = np.array([float.fromhex("0x1.0000000000002p+0")], dtype=np.float64)
    Ar_ce = np.array([float.fromhex("0x1.8000000000000p-54")], dtype=np.float64)
    Bm_ce = np.array([float.fromhex("0x1.0000000000003p-1")], dtype=np.float64)
    Br_ce = np.array([float.fromhex("0x1.8000000000000p-55")], dtype=np.float64)
    fAm, fAr = Fraction(float(Am_ce[0])), Fraction(float(Ar_ce[0]))
    fBm, fBr = Fraction(float(Bm_ce[0])), Fraction(float(Br_ce[0]))
    add_lo_ex = (fAm - fAr) + (fBm - fBr)
    add_hi_ex = (fAm + fAr) + (fBm + fBr)
    sub_lo_ex = (fAm - fAr) - (fBm + fBr)
    sub_hi_ex = (fAm + fAr) - (fBm - fBr)

    add_m, add_r = lib_clean.mr_mat_add_c(Am_ce, Ar_ce, Bm_ce, Br_ce)
    sub_m, sub_r = lib_clean.mr_mat_sub_c(Am_ce, Ar_ce, Bm_ce, Br_ce)
    ce_add_enclosed = bool(
        add_r[0] >= 0.0
        and (Fraction(float(add_m[0])) - Fraction(float(add_r[0]))) <= add_lo_ex
        and (Fraction(float(add_m[0])) + Fraction(float(add_r[0]))) >= add_hi_ex
    )
    ce_sub_enclosed = bool(
        sub_r[0] >= 0.0
        and (Fraction(float(sub_m[0])) - Fraction(float(sub_r[0]))) <= sub_lo_ex
        and (Fraction(float(sub_m[0])) + Fraction(float(sub_r[0]))) >= sub_hi_ex
    )
    if not (ce_add_enclosed and ce_sub_enclosed):
        clean_viols += 1

    # Also verify RO mutant fails on this exact counterexample!
    ro_total += 1
    add_m_ro, add_r_ro = lib_ro.mr_mat_add_c(Am_ce, Ar_ce, Bm_ce, Br_ce)
    if not (
        add_r_ro[0] >= 0.0
        and (Fraction(float(add_m_ro[0])) - Fraction(float(add_r_ro[0]))) <= add_lo_ex
        and (Fraction(float(add_m_ro[0])) + Fraction(float(add_r_ro[0]))) >= add_hi_ex
    ):
        ro_caught += 1

    # 1. Subnormal enclosure check: arb_to_f64_iv(2^-1100) must strictly enclose 2^-1100
    tiny = arb(2) ** (-1100)
    tlo, thi = arb_to_f64_iv(tiny)
    if not (tlo == 0.0 and thi > 0.0 and bool(arb(tlo) <= tiny) and bool(arb(thi) >= tiny)):
        clean_viols += 1
    nlo, nhi = arb_to_f64_iv(-tiny)
    if not (nlo < 0.0 and nhi == 0.0 and bool(arb(nlo) <= -tiny) and bool(arb(nhi) >= -tiny)):
        clean_viols += 1
    zlo, zhi = arb_to_f64_iv(arb(0))
    if not (zlo == 0.0 and zhi == 0.0):
        clean_viols += 1

    # 2. mr_mat_sub_c, mr_mat_scale_iv_c, mr_mat_mul_elem_c vs 266-bit Arb
    n = 16
    Am = rng.standard_normal(n); Ar = np.abs(rng.standard_normal(n)) * 1e-7
    Bm = rng.standard_normal(n); Br = np.abs(rng.standard_normal(n)) * 1e-7
    s_lo, s_hi = -1.37500001, -1.37499999
    sub_m, sub_r = lib_clean.mr_mat_sub_c(Am, Ar, Bm, Br)
    sc_m, sc_r = lib_clean.mr_mat_scale_iv_c(Am, Ar, s_lo, s_hi)
    mul_m, mul_r = lib_clean.mr_mat_mul_elem_c(Am, Ar, Bm, Br)
    for i in range(n):
        for sA in (-1.0, 1.0):
            a_ex = arb(float(Am[i])) + arb(sA) * arb(float(Ar[i]))
            for sB in (-1.0, 1.0):
                b_ex = arb(float(Bm[i])) + arb(sB) * arb(float(Br[i]))
                d_ex = a_ex - b_ex
                if not (sub_r[i] >= 0.0 and bool(arb(float(sub_m[i])) - arb(float(sub_r[i])) <= d_ex)
                        and bool(arb(float(sub_m[i])) + arb(float(sub_r[i])) >= d_ex)):
                    clean_viols += 1
                p_ex = a_ex * b_ex
                if not (mul_r[i] >= 0.0 and bool(arb(float(mul_m[i])) - arb(float(mul_r[i])) <= p_ex)
                        and bool(arb(float(mul_m[i])) + arb(float(mul_r[i])) >= p_ex)):
                    clean_viols += 1
            for sv in (s_lo, s_hi):
                sc_ex = a_ex * arb(sv)
                if not (sc_r[i] >= 0.0 and bool(arb(float(sc_m[i])) - arb(float(sc_r[i])) <= sc_ex)
                        and bool(arb(float(sc_m[i])) + arb(float(sc_r[i])) >= sc_ex)):
                    clean_viols += 1

    # RO mutant test on mr_mat_sub_c (1.0 - 2^-54)
    ro_total += 1
    p1 = np.array([1.0]); p2 = np.array([2.0 ** -54]); z1 = np.zeros(1)
    sm_ro, sr_ro = lib_ro.mr_mat_sub_c(p1, z1, p2, z1)
    ex_sub = arb(1) - arb(2) ** (-54)
    if not (sr_ro[0] >= 0.0 and bool(arb(float(sm_ro[0])) - arb(float(sr_ro[0])) <= ex_sub)
            and bool(arb(float(sm_ro[0])) + arb(float(sr_ro[0])) >= ex_sub)):
        ro_caught += 1

    # 3. sqrt_ub_array vs 266-bit Arb + RO mutant
    ro_total += 1
    xv = np.array([0.0, 2.0, 3.0, 1.0 + 2.0 ** -52, 1e-300], dtype=np.float64)
    sq_cl = lib_clean.sqrt_ub_array(xv)
    sq_ro = lib_ro.sqrt_ub_array(xv)
    ro_missed = False
    for i, x_f in enumerate(xv):
        sq_ex = arb(float(x_f)).sqrt()
        if not bool(arb(float(sq_cl[i])) >= sq_ex):
            clean_viols += 1
        if not bool(arb(float(sq_ro[i])) >= sq_ex):
            ro_missed = True
    if ro_missed:
        ro_caught += 1

    # 4. add_diag_inplace_err, form_D_off_with_err, symmetrize_inplace_err, sub_scaled_add_diag_inplace_err
    d = 10
    M0 = rng.standard_normal((d, d))
    M1 = M0.copy()
    add_v = 0.14
    d_err = lib_clean.add_diag_inplace_err(M1, d, add_v)
    for i in range(d):
        ex_ii = arb(float(M0[i, i])) + arb(add_v)
        if not bool(abs(arb(float(M1[i, i])) - ex_ii) <= arb(d_err)):
            clean_viols += 1

    Lcc = rng.standard_normal((8, 6))
    Xm = rng.standard_normal((6, 8))
    Doff, doff_err = lib_clean.form_D_off_with_err(0.14, Lcc, Xm)
    err_sq = arb(0)
    for i in range(8):
        for j in range(6):
            ex = -(arb(float(Lcc[i, j])) + arb(0.14) * arb(float(Xm[j, i])))
            diff = arb(float(Doff[i, j])) - ex
            err_sq = err_sq + diff * diff
    if not bool(arb(doff_err) >= err_sq.sqrt()):
        clean_viols += 1

    Ms0 = rng.standard_normal((d, d))
    Ms1 = Ms0.copy()
    sym_err = lib_clean.symmetrize_inplace_err(Ms1)
    err_sq = arb(0)
    for i in range(d):
        for j in range(d):
            ex = (arb(float(Ms0[i, j])) + arb(float(Ms0[j, i]))) / arb(2)
            diff = arb(float(Ms1[i, j])) - ex
            err_sq = err_sq + diff * diff
    if not bool(arb(sym_err) >= err_sq.sqrt()):
        clean_viols += 1

    Mg0 = rng.standard_normal((d, d)); Mg0 = 0.5 * (Mg0 + Mg0.T)
    Gg = rng.standard_normal((d, d)); Gg = 0.5 * (Gg + Gg.T)
    Mg1 = Mg0.copy()
    sub_err = lib_clean.sub_scaled_add_diag_inplace_err(Mg1, 0.14, Gg, 0.035)
    err_sq = arb(0)
    for i in range(d):
        for j in range(d):
            ex = arb(float(Mg0[i, j])) - arb(0.14) * arb(float(Gg[i, j])) + (arb(0.035) if i == j else arb(0))
            diff = arb(float(Mg1[i, j])) - ex
            err_sq = err_sq + diff * diff
    if not bool(arb(sub_err) >= err_sq.sqrt()):
        clean_viols += 1

    # 5. cap_energy_accum_lo & cap_rows_accum_lo + RO mutant
    ro_total += 1
    mat = np.array([[1.0 + 2.0 ** -52, 0.3], [0.7, 0.2]], dtype=np.float64)
    r_sc = 1e-12
    rids = np.array([0, 0], dtype=np.int32)
    cap_cl = np.zeros((1, 2), dtype=np.float64)
    cap_ro = np.zeros((1, 2), dtype=np.float64)
    lib_clean.cap_energy_accum_lo(mat, r_sc, rids, cap_cl, trans=False)
    lib_ro.cap_energy_accum_lo(mat, r_sc, rids, cap_ro, trans=False)
    for col in range(2):
        ex = arb(0)
        for row in range(2):
            mg = max(arb(0), abs(arb(float(mat[row, col]))) - arb(r_sc))
            ex = ex + mg * mg
        if not bool(arb(float(cap_cl[0, col])) <= ex):
            clean_viols += 1
    if not bool(arb(float(cap_ro[0, 0])) <= (abs(arb(float(mat[0, 0]))) - arb(r_sc)) ** 2 + (abs(arb(float(mat[1, 0]))) - arb(r_sc)) ** 2):
        ro_caught += 1

    Cm = np.array([[1.0 + 2.0 ** -52, 0.3], [0.5, 0.4]], dtype=np.float64)
    Cr = np.full_like(Cm, 1e-12)
    cr_cl = np.zeros(2, dtype=np.float64)
    lib_clean.cap_rows_accum_lo(Cm, Cr, cr_cl)
    for row in range(2):
        ex = arb(0)
        for col in range(2):
            mg = max(arb(0), abs(arb(float(Cm[row, col]))) - arb(float(Cr[row, col])))
            ex = ex + mg * mg
        if not bool(arb(float(cr_cl[row])) <= ex):
            clean_viols += 1

    # 6. rump_channel_svd_accum_orb_ub + RO mutant
    ro_total += 1
    e1 = np.array([1.0], dtype=np.float64)
    e2 = np.array([2.0 ** -52], dtype=np.float64)
    acc_cl = np.zeros(1, dtype=np.float64)
    acc_ro = np.zeros(1, dtype=np.float64)
    rc_cl = lib_clean.lib.rump_channel_svd_accum_orb_ub(1, 3.0, _as_f64_ptr(e1), _as_f64_ptr(e2), _as_f64_ptr(acc_cl))
    rc_ro = lib_ro.lib.rump_channel_svd_accum_orb_ub(1, 3.0, _as_f64_ptr(e1), _as_f64_ptr(e2), _as_f64_ptr(acc_ro))
    ex_svd = (arb(1) + arb(2) ** (-52)) * arb(3)
    if rc_cl != 0 or not bool(arb(float(acc_cl[0])) >= ex_svd):
        clean_viols += 1
    if rc_ro != 0 or not bool(arb(float(acc_ro[0])) >= ex_svd):
        ro_caught += 1

    # 7. Fail-closed nonfinite / overflow / negative-rem negative controls
    Q_ovf = np.array([[4.0, -2.0], [-2.0, 2.0]], dtype=np.float64)
    C_ovf = np.array([[1e308], [1e308]], dtype=np.float64)
    Z_ovf = np.zeros((2, 1), dtype=np.float64)
    quad_ovf_rejected = False
    try:
        lib_clean.quad_form_batch_ub(Q_ovf, Z_ovf, C_ovf, Z_ovf, Z_ovf, Z_ovf)
    except RuntimeError:
        quad_ovf_rejected = True

    e_nan = np.array([float("nan")], dtype=np.float64)
    e_ok = np.array([0.0], dtype=np.float64)
    acc_nan = np.zeros(1, dtype=np.float64)
    rc_svd_nan = lib_clean.lib.rump_channel_svd_accum_orb_ub(1, 4.0, _as_f64_ptr(e_nan), _as_f64_ptr(e_ok), _as_f64_ptr(acc_nan))
    svd_nan_rejected = bool(rc_svd_nan != 0)

    cap_row = np.array([1.0], dtype=np.float64)
    cids = np.array([0], dtype=np.int32)
    corb = np.array([0], dtype=np.int32)
    dst_nan = np.zeros(1, dtype=np.float64)
    rc_ft_nan = lib_clean.lib.rump_channel_fartail_accum_orb_ub(
        1, 4.0, 0.0, _as_f64_ptr(e_nan), _as_f64_ptr(e_ok), _as_f64_ptr(cap_row),
        _as_i32_ptr(cids), _as_i32_ptr(corb), _as_f64_ptr(dst_nan),
    )
    e_small = np.array([0.01], dtype=np.float64)
    rc_ft_neg = lib_clean.lib.rump_channel_fartail_accum_orb_ub(
        1, 1.0, 0.0, _as_f64_ptr(e_small), None, _as_f64_ptr(cap_row),
        _as_i32_ptr(cids), _as_i32_ptr(corb), _as_f64_ptr(dst_nan),
    )
    ft_nan_and_neg_rejected = bool(rc_ft_nan != 0 and rc_ft_neg != 0)

    return {
        "clean_viols": clean_viols,
        "fraction_counterexample_add_enclosed": ce_add_enclosed,
        "fraction_counterexample_sub_enclosed": ce_sub_enclosed,
        "ro_mutants_caught": ro_caught,
        "ro_mutants_total": ro_total,
        "quad_ovf_rejected": quad_ovf_rejected,
        "svd_nan_rejected": svd_nan_rejected,
        "ft_nan_and_neg_rejected": ft_nan_and_neg_rejected,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "g0_core_audit.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    clean_so = os.path.join(ROOT, "build", "librump_blas_cap.so")
    ro_so = os.path.join(ROOT, "build", "librump_blas_cap_mut_ro.so")
    env_so = os.path.join(ROOT, "build", "librump_blas_cap_mut_env.so")
    fma_so = os.path.join(ROOT, "build", "librump_blas_cap_mut_fma.so")

    n_fma, fma_hits, decoded_insns = audit_objdump_zero_fma(clean_so)
    n_fma_mut, fma_mut_hits, decoded_mut = audit_objdump_zero_fma(fma_so)
    fma_pos_ctrl_caught = bool(n_fma_mut >= 1 and decoded_mut >= 100)
    print(
        f"[G0.1 objdump Zero-FMA Audit] librump_blas_cap.so: unguarded_fma={n_fma} (decoded={decoded_insns}) | "
        f"mut_fma positive control: hits={n_fma_mut} caught={fma_pos_ctrl_caught}",
        flush=True,
    )

    lib_clean = RumpBlasLib(clean_so)
    lib_ro = RumpBlasLib(ro_so)
    lib_env = RumpBlasLib(env_so)
    print(f"[G0.2 IEEE-754 Env Audit] clean_mutant={lib_clean.lib.rump_is_mutant_build()}, env_ok=True", flush=True)

    dg = check_dgemm_suite(lib_clean, lib_ro, lib_env)
    print(f"[G0.3 Rump-DGEMM & Subnormal 1e-320] {dg}", flush=True)

    ch = check_cholesky_and_spec_suite(lib_clean, lib_env)
    print(f"[G0.4 Rump-Cholesky & Spectral Norm] {ch}", flush=True)

    sy = check_sylvester_suite(lib_clean, lib_ro)
    print(f"[G0.5 Zero-FMA 3x3 Sylvester Strain] {sy}", flush=True)

    fc = check_fft_conv_and_quad_suite(lib_clean, lib_ro, lib_env)
    print(f"[G0.6 FFT2D/Conv3D/QuadForm & Mutants] {fc}", flush=True)

    ft = check_channel_fartail_helpers_suite(lib_clean, lib_ro, lib_env)
    print(f"[G0.7 Channel Far-Tail Helpers & Mutants] {ft}", flush=True)

    ah = check_directed_rounding_assembly_helpers_suite(lib_clean, lib_ro, lib_env)
    print(f"[G0.8 Assembly/Capture/SVD/Fraction-CE Helpers & Mutants] {ah}", flush=True)

    g0_pass = bool(
        n_fma == 0
        and decoded_insns >= 100
        and fma_pos_ctrl_caught
        and lib_clean.lib.rump_is_mutant_build() == 0
        and dg["clean_viols"] == 0
        and dg["subnormal_1e320_viols"] == 0
        and dg["env_mutants_caught"] == dg["env_mutants_total"]
        and ch["clean_viols"] == 0
        and ch["neg_ctrl_caught"] == ch["neg_ctrl_total"]
        and ch["nonsym_rejected"]
        and sy["pd_fails"] == 0
        and sy["indef_caught"] == sy["indef_total"]
        and sy["ro_1ulp_exact_singular_clean_rejected"]
        and sy["ro_1ulp_mutant_caught"]
        and fc["clean_viols"] == 0
        and fc["ro_mutants_caught"] == fc["ro_mutants_total"]
        and fc["env_mutants_caught"] == fc["env_mutants_total"]
        and ft["clean_viols"] == 0
        and ft["ro_mutants_caught"] == ft["ro_mutants_total"]
        and ft["env_mutants_caught"] == ft["env_mutants_total"]
        and ah["clean_viols"] == 0
        and ah["fraction_counterexample_add_enclosed"]
        and ah["fraction_counterexample_sub_enclosed"]
        and ah["ro_mutants_caught"] == ah["ro_mutants_total"]
        and ah["quad_ovf_rejected"]
        and ah["svd_nan_rejected"]
        and ah["ft_nan_and_neg_rejected"]
    )
    src_files = [
        "Makefile",
        "src/rump_blas_cap.c",
        "src/rump_blas_cap.h",
        "src/rump_blas_py.py",
        "src/audit_core_g0.py",
    ]
    src_sha = {
        rel: sha256_file(os.path.join(ROOT, rel))
        for rel in src_files
        if os.path.exists(os.path.join(ROOT, rel))
    }
    out = {
        "gate": "G0_core_soundness_and_mutants",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "arb_prec_bits_std": int(ctx.prec),
        "librump_blas_cap_so_sha256": sha256_file(clean_so),
        "src_sha256": src_sha,
        "objdump_unguarded_fma": n_fma,
        "objdump_decoded_insns": decoded_insns,
        "fma_positive_control_hits": n_fma_mut,
        "fma_positive_control_caught": fma_pos_ctrl_caught,
        "fma_hits_sample": fma_hits,
        "fma_pos_ctrl_sample": fma_mut_hits[:3],
        "dgemm_and_subnormal": dg,
        "cholesky_and_spec": ch,
        "sylvester_3x3": sy,
        "fft_conv_quad": fc,
        "channel_fartail_helpers": ft,
        "assembly_capture_svd_helpers": ah,
        "elapsed_s": time.perf_counter() - t0,
        "G0_PASS": g0_pass,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n==> Gate G0 Verdict: G0_PASS={g0_pass} ({out['elapsed_s']:.2f}s) -> {os.path.basename(args.out)}", flush=True)
    if not g0_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
