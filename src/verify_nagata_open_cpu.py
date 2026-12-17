#!/usr/bin/env python3
"""
100% Open-CPU Rump-BLAS + Zero-FMA Directed-Rounding + >=266-bit FLINT/Arb
Cold From-Source Existence Proof Verifier for Nagata 3D Plane Couette Equilibrium
(Re = 140, alpha = 9/16, beta = 9/8, Nagata order-4 symmetry G).

ZERO closed binaries, ZERO GPU hints, ZERO pre-baked .npz/.json shortcuts, ZERO sampling,
ZERO Python `assert` statements (100% active under `python3 -O` and `python3 -OO`):
  - Cold-regenerates exact Shen coefficients (a_U0, a_eta, a_v), exact V_G membership of
    u_bar & u_0, base-field nodal intervals on CC-192 & CC-104, all 39,261 IVT-certified
    3D Stokes eigenmodes (with half-period root-bracket verification), all analytical Arb
    constants, and spectral tables directly from raw `data/nagata_Re140_final.npz`
  - Evaluates ALL 39,261 analytical 3D Stokes eigenmodes directly in >=266-bit Arb
  - Certifies 3D spectral PDE residual ||F(u_bar)||_{V*} on CPU (zero-FMA 3D mid-rad FFT +
    hardware FE_UPWARD directed-rounding C arithmetic + Rump-BLAS Q_00/Q_e/Q_v)
  - Certifies ALL 2,113,536 strain nodes (128 x 128 x 129) via zero-FMA 3x3 Sylvester PD
  - Assembles ALL 5 dense Jacobian blocks (L_cc, L_col_c, L_ext_c, L_c_col, L_c_ext) via
    orbit-grouped Rump-BLAS
  - Computes A_c = inv(L_cc) and W_ccol^T openly on CPU and certifies E_cc, R_off, Collar
    Rump-Cholesky, spectral norms, and SVD using hardware C directed-rounding helpers
  - Scans 100% of ALL 5,075 core modes x ALL 2,356 canonical orbits x 2 directions + ALL
    512 SVD rows for far-tail R > 34 -> inf
  - Assembles final Radii-Polynomial theorem in >=266-bit FLINT/Arb at settled radius
    r* = 2.40e-6 and certifies strict interior endpoints r_minus_cert, r_plus_cert directly
    from exported binary64 (Y0_hi, Z1_hi, Z2_hi) (recording exact IEEE-754 hex-floats and
    SHA-256 source/binary provenance).
"""
import argparse
import ctypes
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import json
import math
import multiprocessing as mp
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from flint import arb, acb, arb_mat, ctx

ctx.dps = 80

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from rump_blas_py import (
    RumpBlasLib,
    arb_to_f64_iv,
    audit_objdump_zero_fma,
    get_arb_fft_twiddles,
    iv_to_mr_arrays,
    require,
    sha256_file,
    _as_f64_ptr,
    _as_i32_ptr,
)
from nagata_prep_arb import (
    arb_cheb_diff_list,
    prepare_nagata_cold_from_source,
)

DEFAULT_SOL_NPZ = os.path.join(ROOT, "data", "nagata_Re140_final.npz")
DEFAULT_R_STAR = 2.40e-6
DEFAULT_TAU = 0.13
DEFAULT_S_GRID_INIT = 1.382403083468226

_G_TAB = None
_G_YQ = None
_G_YCC = None


def _eval_modes_worker(args_chunk):
    """Evaluate a chunk of Nagata Stokes modes in >=266-bit Arb on y_nodes (with optional derivs)."""
    idxs, need_deriv, grid_kind = args_chunk
    ctx.dps = 80
    tab = _G_TAB
    y_a = _G_YQ if grid_kind == "q" else _G_YCC
    Ny1 = len(y_a)
    n = len(idxs)
    alpha_a = arb(9) / arb(16)
    beta_a = arb(9) / arb(8)

    U_rm = np.zeros((n, Ny1), dtype=np.float64); U_rr = np.zeros_like(U_rm)
    U_im = np.zeros_like(U_rm); U_ir = np.zeros_like(U_rm)
    V_rm = np.zeros_like(U_rm); V_rr = np.zeros_like(U_rm)
    V_im = np.zeros_like(U_rm); V_ir = np.zeros_like(U_rm)
    W_rm = np.zeros_like(U_rm); W_rr = np.zeros_like(U_rm)
    W_im = np.zeros_like(U_rm); W_ir = np.zeros_like(U_rm)

    if need_deriv:
        DU_rm = np.zeros_like(U_rm); DU_rr = np.zeros_like(U_rm)
        DU_im = np.zeros_like(U_rm); DU_ir = np.zeros_like(U_rm)
        DV_rm = np.zeros_like(U_rm); DV_rr = np.zeros_like(U_rm)
        DV_im = np.zeros_like(U_rm); DV_ir = np.zeros_like(U_rm)
        DW_rm = np.zeros_like(U_rm); DW_rr = np.zeros_like(U_rm)
        DW_im = np.zeros_like(U_rm); DW_ir = np.zeros_like(U_rm)
    else:
        DU_rm = DU_rr = DU_im = DU_ir = None
        DV_rm = DV_rr = DV_im = DV_ir = None
        DW_rm = DW_rr = DW_im = DW_ir = None

    def store_acb(arr_rm, arr_rr, arr_im, arr_ir, row, q, z):
        rl, rh = arb_to_f64_iv(z.real)
        il, ih = arb_to_f64_iv(z.imag)
        rm = 0.5 * (rl + rh)
        rr = 0.0 if rl == rh else math.nextafter(max(rh - rm, rm - rl), math.inf)
        for _ in range(3):
            if rm - rr <= rl and rm + rr >= rh:
                break
            rr = math.nextafter(rr, math.inf)
        require(rm - rr <= rl and rm + rr >= rh, "store_acb real enclosure failed")
        im = 0.5 * (il + ih)
        ir = 0.0 if il == ih else math.nextafter(max(ih - im, im - il), math.inf)
        for _ in range(3):
            if im - ir <= il and im + ir >= ih:
                break
            ir = math.nextafter(ir, math.inf)
        require(im - ir <= il and im + ir >= ih, "store_acb imag enclosure failed")
        arr_rm[row, q] = rm; arr_rr[row, q] = rr
        arr_im[row, q] = im; arr_ir[row, q] = ir

    for row, idx in enumerate(idxs):
        ikx = int(tab["ikx"][idx]); ikz = int(tab["ikz"][idx])
        kind = int(tab["kind"][idx]); par = int(tab["par"][idx])
        mu = arb(float(tab["mu_lo"][idx])).union(arb(float(tab["mu_hi"][idx])))
        kv = arb(float(tab["k_lo"][idx])).union(arb(float(tab["k_hi"][idx])))
        Av = arb(float(tab["A_lo"][idx])).union(arb(float(tab["A_hi"][idx])))
        td = arb(float(tab["td_lo"][idx])).union(arb(float(tab["td_hi"][idx])))
        hd = arb(float(tab["hd_lo"][idx])).union(arb(float(tab["hd_hi"][idx])))
        ak = alpha_a * arb(ikx); bk = beta_a * arb(ikz); kp2 = ak * ak + bk * bk
        if kind != 0:
            cak = ak / kp2; cbk = bk / kp2
        for q, yv in enumerate(y_a):
            s_my = (mu * yv).sin(); c_my = (mu * yv).cos()
            if kind == 0:
                store_acb(U_rm, U_rr, U_im, U_ir, row, q, acb(Av * s_my))
                if need_deriv:
                    store_acb(DU_rm, DU_rr, DU_im, DU_ir, row, q, acb(c_my))
            elif kind == 1:
                ey_r = Av * (c_my if par == 0 else s_my)
                if par == 0:
                    store_acb(U_rm, U_rr, U_im, U_ir, row, q, acb(arb(0), -cbk * ey_r))
                    store_acb(W_rm, W_rr, W_im, W_ir, row, q, acb(arb(0), cak * ey_r))
                else:
                    store_acb(U_rm, U_rr, U_im, U_ir, row, q, acb(cbk * ey_r))
                    store_acb(W_rm, W_rr, W_im, W_ir, row, q, acb(-cak * ey_r))
                if need_deriv:
                    dey_r = (Av * mu) * (-s_my if par == 0 else c_my)
                    if par == 0:
                        store_acb(DU_rm, DU_rr, DU_im, DU_ir, row, q, acb(arb(0), -cbk * dey_r))
                        store_acb(DW_rm, DW_rr, DW_im, DW_ir, row, q, acb(arb(0), cak * dey_r))
                    else:
                        store_acb(DU_rm, DU_rr, DU_im, DU_ir, row, q, acb(cbk * dey_r))
                        store_acb(DW_rm, DW_rr, DW_im, DW_ir, row, q, acb(-cak * dey_r))
            else:
                em = (-kv * (arb(1) - yv)).exp(); ep = (-kv * (arb(1) + yv)).exp()
                ch_r = (em + ep) / hd; sh_r = (em - ep) / hd
                if par == 0:
                    vr = c_my / td - ch_r
                    dvr = (-mu * s_my) / td - kv * sh_r
                    store_acb(V_rm, V_rr, V_im, V_ir, row, q, acb(arb(0), Av * vr))
                    store_acb(U_rm, U_rr, U_im, U_ir, row, q, acb(-cak * Av * dvr))
                    store_acb(W_rm, W_rr, W_im, W_ir, row, q, acb(-cbk * Av * dvr))
                    if need_deriv:
                        d2vr = (-mu * mu * c_my) / td - kp2 * ch_r
                        store_acb(DV_rm, DV_rr, DV_im, DV_ir, row, q, acb(arb(0), Av * dvr))
                        store_acb(DU_rm, DU_rr, DU_im, DU_ir, row, q, acb(-cak * Av * d2vr))
                        store_acb(DW_rm, DW_rr, DW_im, DW_ir, row, q, acb(-cbk * Av * d2vr))
                else:
                    vr = s_my / td - sh_r
                    dvr = (mu * c_my) / td - kv * ch_r
                    store_acb(V_rm, V_rr, V_im, V_ir, row, q, acb(Av * vr))
                    store_acb(U_rm, U_rr, U_im, U_ir, row, q, acb(arb(0), cak * Av * dvr))
                    store_acb(W_rm, W_rr, W_im, W_ir, row, q, acb(arb(0), cbk * Av * dvr))
                    if need_deriv:
                        d2vr = (-mu * mu * s_my) / td - kp2 * sh_r
                        store_acb(DV_rm, DV_rr, DV_im, DV_ir, row, q, acb(Av * dvr))
                        store_acb(DU_rm, DU_rr, DU_im, DU_ir, row, q, acb(arb(0), cak * Av * d2vr))
                        store_acb(DW_rm, DW_rr, DW_im, DW_ir, row, q, acb(arb(0), cbk * Av * d2vr))

    return (idxs, U_rm, U_rr, U_im, U_ir, V_rm, V_rr, V_im, V_ir, W_rm, W_rr, W_im, W_ir,
            DU_rm, DU_rr, DU_im, DU_ir, DV_rm, DV_rr, DV_im, DV_ir, DW_rm, DW_rr, DW_im, DW_ir)


def eval_modes_parallel(tab, y_a, idx_list, need_deriv, grid_kind, workers):
    global _G_TAB, _G_YQ, _G_YCC
    _G_TAB = tab
    if grid_kind == "q":
        _G_YQ = y_a
    else:
        _G_YCC = y_a
    N = len(idx_list)
    Ny1 = len(y_a)
    chunk_sz = max(32, (N + workers * 4 - 1) // (workers * 4))
    tasks = [(idx_list[i : i + chunk_sz], need_deriv, grid_kind) for i in range(0, N, chunk_sz)]

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            results = list(ex.map(_eval_modes_worker, tasks))
    else:
        results = [_eval_modes_worker(t) for t in tasks]

    out = {k: np.empty((N, Ny1), dtype=np.float64) for k in
           ("U_rm", "U_rr", "U_im", "U_ir", "V_rm", "V_rr", "V_im", "V_ir", "W_rm", "W_rr", "W_im", "W_ir")}
    if need_deriv:
        for k in ("DU_rm", "DU_rr", "DU_im", "DU_ir", "DV_rm", "DV_rr", "DV_im", "DV_ir", "DW_rm", "DW_rr", "DW_im", "DW_ir"):
            out[k] = np.empty((N, Ny1), dtype=np.float64)
    idx_to_pos = {idx: pos for pos, idx in enumerate(idx_list)}
    for res in results:
        c_idxs = res[0]
        p0 = idx_to_pos[c_idxs[0]]
        p1 = p0 + len(c_idxs)
        names = ("U_rm", "U_rr", "U_im", "U_ir", "V_rm", "V_rr", "V_im", "V_ir", "W_rm", "W_rr", "W_im", "W_ir")
        for ki, kn in enumerate(names):
            out[kn][p0:p1] = res[1 + ki]
        if need_deriv:
            dnames = ("DU_rm", "DU_rr", "DU_im", "DU_ir", "DV_rm", "DV_rr", "DV_im", "DV_ir", "DW_rm", "DW_rr", "DW_im", "DW_ir")
            for ki, kn in enumerate(dnames):
                out[kn][p0:p1] = res[13 + ki]
    return out


def build_cheb_primitives_mr(M):
    """Build exact >=266-bit Arb Chebyshev Gram, Shen S_D/S_C, D2_e, D2_c, D_ch, and convert to MR."""
    M1 = M + 1
    G_c = arb_mat(M + 5, M + 5)
    for m in range(M + 5):
        for n in range(M + 5):
            if (m + n) % 2 == 0:
                G_c[m, n] = arb(1) / arb(1 - (m + n) ** 2) + arb(1) / arb(1 - (m - n) ** 2)
    G_e = arb_mat([[G_c[i, j] for j in range(M + 3)] for i in range(M + 3)])
    G_e_top = arb_mat([[G_c[i, j] for j in range(M + 3)] for i in range(M1)])
    G_c_top = arb_mat([[G_c[i, j] for j in range(M + 5)] for i in range(M1)])

    S_D = arb_mat(M + 3, M1)
    for n in range(M1):
        S_D[n, n] = arb(1); S_D[n + 2, n] = arb(-1)

    S_C = arb_mat(M + 5, M1)
    for n in range(M1):
        S_C[n, n] = arb(1)
        S_C[n + 2, n] = arb(-2 * (n + 2)) / arb(n + 3)
        S_C[n + 4, n] = arb(n + 1) / arb(n + 3)

    def cheb_D(N):
        D = arb_mat(N + 1, N + 1)
        for k in range(N):
            sc = arb(1) if k == 0 else arb(2)
            for p in range(k + 1, N + 1, 2):
                D[k, p] = sc * arb(p)
        return D

    D_ch = cheb_D(M)
    D2_e = cheb_D(M + 2) ** 2
    D2_c = cheb_D(M + 4) ** 2

    def to_mr(A):
        r, c = A.nrows(), A.ncols()
        lo = np.empty((r, c), dtype=np.float64)
        hi = np.empty((r, c), dtype=np.float64)
        for i in range(r):
            for j in range(c):
                lo[i, j], hi[i, j] = arb_to_f64_iv(A[i, j])
        return iv_to_mr_arrays(lo, hi)

    pi_half_sq_lo, pi_half_sq_hi = arb_to_f64_iv((arb.pi() / arb(2)) ** 2)
    return {
        "M": M, "M1": M1,
        "G_c": to_mr(G_c), "G_e": to_mr(G_e), "G_e_top": to_mr(G_e_top), "G_c_top": to_mr(G_c_top),
        "S_D": to_mr(S_D), "S_C": to_mr(S_C), "D_ch": to_mr(D_ch), "D2_e": to_mr(D2_e), "D2_c": to_mr(D2_c),
        "pi_half_sq_lo": pi_half_sq_lo, "pi_half_sq_hi": pi_half_sq_hi,
    }


def build_Q00_Qe_Qv_rump(lib, P, k2_val):
    """Build rigorously certified (Q_mid, Q_rad) for Theorem thm:stokes_comp_energy using
    untrusted FP64 trial matrices certified strictly via Rump-BLAS + C FE_UPWARD directed rounding!"""
    M = P["M"]; M1 = P["M1"]
    G_e_m, G_e_r = P["G_e"]; G_c_m, G_c_r = P["G_c"]
    G_et_m, G_et_r = P["G_e_top"]; G_ct_m, G_ct_r = P["G_c_top"]
    SD_m, SD_r = P["S_D"]; SC_m, SC_r = P["S_C"]
    D2e_m, D2e_r = P["D2_e"]; D2c_m, D2c_r = P["D2_c"]
    J_e = np.zeros((M + 3, M1), dtype=np.float64); J_e[:M1, :M1] = np.eye(M1)
    I_e = np.eye(M + 3, dtype=np.float64)
    I_c = np.eye(M + 5, dtype=np.float64)
    z_Je = np.zeros_like(J_e)

    if k2_val == 0.0:
        L0_f = (-D2e_m) @ SD_m
        A0_f = SD_m.T @ (G_e_m @ L0_f)
        RHS0_f = SD_m.T @ G_et_m.T
        B0 = np.ascontiguousarray(np.linalg.solve(A0_f, RHS0_f), dtype=np.float64)
        L0_m, L0_r = lib.dgemm_mr(-D2e_m, SD_m, D2e_r, SD_r)
        U_m, U_r = lib.dgemm_mr(SD_m, B0, SD_r, None)
        LU_m, LU_r = lib.dgemm_mr(L0_m, B0, L0_r, None)
        R_m, R_r = lib.mr_mat_sub_c(J_e, z_Je, LU_m, LU_r)
        T1_m, T1_r = lib.dgemm_mr(G_et_m, U_m, G_et_r, U_r)
        S1_m, S1_r = lib.mr_mat_add_c(T1_m, T1_r, T1_m.T, T1_r.T)
        GLU_m, GLU_r = lib.dgemm_mr(G_e_m, LU_m, G_e_r, LU_r)
        U_GLU_m, U_GLU_r = lib.dgemm_mr(U_m, GLU_m, U_r, GLU_r, transA=True)
        GR_m, GR_r = lib.dgemm_mr(G_e_m, R_m, G_e_r, R_r)
        RGR_m, RGR_r = lib.dgemm_mr(R_m, GR_m, R_r, GR_r, transA=True)
        inv_p2_lo, inv_p2_hi = arb_to_f64_iv(arb(1) / ((arb.pi() / arb(2)) ** 2))
        termR_m, termR_r = lib.mr_mat_scale_iv_c(RGR_m, RGR_r, inv_p2_lo, inv_p2_hi)
        Q_m, Q_r = lib.mr_mat_sub_c(S1_m, S1_r, U_GLU_m, U_GLU_r)
        Q_m, Q_r = lib.mr_mat_add_c(Q_m, Q_r, termR_m, termR_r)
        return Q_m, Q_r, Q_m, Q_r

    k2_a = arb(float(k2_val))
    inv_k2_lo, inv_k2_hi = arb_to_f64_iv(arb(1) / k2_a)
    pi_h2 = (arb.pi() / arb(2)) ** 2
    w_re_lo, w_re_hi = arb_to_f64_iv(arb(1) / (k2_a + pi_h2))
    w_r2_lo, w_r2_hi = arb_to_f64_iv(arb(2) / ((k2_a + pi_h2) ** 2))

    # 1. Squire Q_e
    Pop_m, Pop_r = lib.mr_mat_add_c(-D2e_m, D2e_r, k2_val * I_e, np.zeros_like(I_e))
    Le_m, Le_r = lib.dgemm_mr(Pop_m, SD_m, Pop_r, SD_r)
    Be = np.ascontiguousarray(np.linalg.solve(SD_m.T @ (G_e_m @ Le_m), SD_m.T @ G_et_m.T), dtype=np.float64)
    Ue_m, Ue_r = lib.dgemm_mr(SD_m, Be, SD_r, None)
    LUe_m, LUe_r = lib.dgemm_mr(Le_m, Be, Le_r, None)
    Re_m, Re_r = lib.mr_mat_sub_c(J_e, z_Je, LUe_m, LUe_r)
    T1_m, T1_r = lib.dgemm_mr(G_et_m, Ue_m, G_et_r, Ue_r)
    S1_m, S1_r = lib.mr_mat_add_c(T1_m, T1_r, T1_m.T, T1_r.T)
    GL_m, GL_r = lib.dgemm_mr(G_e_m, LUe_m, G_e_r, LUe_r)
    UGL_m, UGL_r = lib.dgemm_mr(Ue_m, GL_m, Ue_r, GL_r, transA=True)
    GR_m, GR_r = lib.dgemm_mr(G_e_m, Re_m, G_e_r, Re_r)
    RGR_m, RGR_r = lib.dgemm_mr(Re_m, GR_m, Re_r, GR_r, transA=True)
    tR_m, tR_r = lib.mr_mat_scale_iv_c(RGR_m, RGR_r, w_re_lo, w_re_hi)
    Qe_m, Qe_r = lib.mr_mat_sub_c(S1_m, S1_r, UGL_m, UGL_r)
    Qe_m, Qe_r = lib.mr_mat_add_c(Qe_m, Qe_r, tR_m, tR_r)
    Qe_m, Qe_r = lib.mr_mat_scale_iv_c(Qe_m, Qe_r, inv_k2_lo, inv_k2_hi)

    # 2. Orr-Sommerfeld Q_v
    Popc_m, Popc_r = lib.mr_mat_add_c(-D2c_m, D2c_r, k2_val * I_c, np.zeros_like(I_c))
    L2c_m, L2c_r = lib.dgemm_mr(Popc_m, SC_m, Popc_r, SC_r)
    Bv = np.ascontiguousarray(np.linalg.solve(L2c_m.T @ (G_c_m @ L2c_m), SC_m.T @ G_ct_m.T), dtype=np.float64)
    w_r2_f = 1.0 / ((k2_val + P["pi_half_sq_lo"]) ** 2)
    W_psi = G_e_m + (Pop_m.T @ (G_e_m @ Pop_m)) * w_r2_f
    rhs_psi = G_e_m @ (L2c_m[: M + 3, :] @ Bv) + (Pop_m.T @ (G_e_m @ J_e)) * w_r2_f
    Bpsi = np.ascontiguousarray(np.linalg.solve(W_psi, rhs_psi), dtype=np.float64)

    Uv_m, Uv_r = lib.dgemm_mr(SC_m, Bv, SC_r, None)
    L2U_m, L2U_r = lib.dgemm_mr(L2c_m, Bv, L2c_r, None)
    Bpsi_pad = np.zeros((M + 5, M1), dtype=np.float64); Bpsi_pad[: M + 3, :] = Bpsi
    R1_m, R1_r = lib.mr_mat_sub_c(L2U_m, L2U_r, Bpsi_pad, np.zeros_like(Bpsi_pad))
    PB_m, PB_r = lib.dgemm_mr(Pop_m, Bpsi, Pop_r, None)
    R2_m, R2_r = lib.mr_mat_sub_c(J_e, z_Je, PB_m, PB_r)
    V1_m, V1_r = lib.dgemm_mr(G_ct_m, Uv_m, G_ct_r, Uv_r)
    SV1_m, SV1_r = lib.mr_mat_add_c(V1_m, V1_r, V1_m.T, V1_r.T)
    GL2_m, GL2_r = lib.dgemm_mr(G_c_m, L2U_m, G_c_r, L2U_r)
    LGL_m, LGL_r = lib.dgemm_mr(L2U_m, GL2_m, L2U_r, GL2_r, transA=True)
    GR1_m, GR1_r = lib.dgemm_mr(G_c_m, R1_m, G_c_r, R1_r)
    R1G_m, R1G_r = lib.dgemm_mr(R1_m, GR1_m, R1_r, GR1_r, transA=True)
    t1_m, t1_r = lib.mr_mat_scale_iv_c(R1G_m, R1G_r, 2.0, 2.0)
    GR2_m, GR2_r = lib.dgemm_mr(G_e_m, R2_m, G_e_r, R2_r)
    R2G_m, R2G_r = lib.dgemm_mr(R2_m, GR2_m, R2_r, GR2_r, transA=True)
    t2_m, t2_r = lib.mr_mat_scale_iv_c(R2G_m, R2G_r, w_r2_lo, w_r2_hi)
    Qv_m, Qv_r = lib.mr_mat_sub_c(SV1_m, SV1_r, LGL_m, LGL_r)
    Qv_m, Qv_r = lib.mr_mat_add_c(Qv_m, Qv_r, t1_m, t1_r)
    Qv_m, Qv_r = lib.mr_mat_add_c(Qv_m, Qv_r, t2_m, t2_r)
    Qv_m, Qv_r = lib.mr_mat_scale_iv_c(Qv_m, Qv_r, inv_k2_lo, inv_k2_hi)
    return Qe_m, Qe_r, Qv_m, Qv_r


def compute_nagata_residual_open_cpu(lib, u_d, v_d, w_d):
    """100% Open-CPU 3D spectral PDE residual ||F(u_bar)||_{V*} via zero-FMA 3D mid-rad FFT
    + hardware C FE_UPWARD directed-rounding arithmetic + exact degree-107 Stokes complementary energy!"""
    t0 = time.perf_counter()
    alpha_a = arb(9) / arb(16); beta_a = arb(9) / arb(8); Re_a = arb(140)
    Nx, Nz, Ny_in, Ny_out = 128, 128, 54, 108

    ux_d, uy_d, uz_d, uyy_d = {}, {}, {}, {}
    vx_d, vy_d, vz_d, vyy_d = {}, {}, {}, {}
    wx_d, wy_d, wz_d, wyy_d = {}, {}, {}, {}
    for (ikx, ikz) in u_d:
        iak = acb(arb(0), alpha_a * arb(ikx)); ibk = acb(arb(0), beta_a * arb(ikz))
        for src, dx, dy, dz, dyy in (
            (u_d[(ikx, ikz)], ux_d, uy_d, uz_d, uyy_d),
            (v_d[(ikx, ikz)], vx_d, vy_d, vz_d, vyy_d),
            (w_d[(ikx, ikz)], wx_d, wy_d, wz_d, wyy_d),
        ):
            dx[(ikx, ikz)] = [iak * z for z in src]
            dy_l = arb_cheb_diff_list(src)
            dy[(ikx, ikz)] = dy_l
            dyy[(ikx, ikz)] = arb_cheb_diff_list(dy_l)
            dz[(ikx, ikz)] = [ibk * z for z in src]

    def split_3band(d_map):
        d0, d1, d2 = {}, {}, {}
        for (ikx, ikz), lst in d_map.items():
            in_01 = (abs(ikx) <= 14 and abs(ikz) <= 14)
            in_0 = (abs(ikx) <= 6 and abs(ikz) <= 6)
            l0 = [acb(0)] * 15
            l1 = [acb(0)] * 29
            l2 = [acb(0)] * Ny_in
            has0 = has1 = has2 = False
            for n in range(min(Ny_in, len(lst))):
                z = lst[n]
                if z == 0:
                    continue
                if in_0 and n <= 14:
                    l0[n] = z; has0 = True
                elif in_01 and n <= 28:
                    l1[n] = z; has1 = True
                else:
                    l2[n] = z; has2 = True
            if has0: d0[(ikx, ikz)] = l0
            if has1: d1[(ikx, ikz)] = l1
            if has2: d2[(ikx, ikz)] = l2
        return d0, d1, d2

    def make_mr_grid_sz(d_map, nx_g, nz_g, ny_g):
        rl = np.zeros((nx_g, nz_g, ny_g), dtype=np.float64); rh = np.zeros_like(rl)
        il = np.zeros_like(rl); ih = np.zeros_like(rl)
        for (ikx, ikz), lst in d_map.items():
            ix, iz = ikx % nx_g, ikz % nz_g
            for n in range(min(ny_g, len(lst))):
                z = lst[n]
                if z != 0:
                    rl[ix, iz, n], rh[ix, iz, n] = arb_to_f64_iv(z.real)
                    il[ix, iz, n], ih[ix, iz, n] = arb_to_f64_iv(z.imag)
        rm, rr = iv_to_mr_arrays(rl, rh)
        im, ir = iv_to_mr_arrays(il, ih)
        return rm, rr, im, ir

    def merge_dicts(da, db, ny_g):
        out = {}
        for k in set(da.keys()) | set(db.keys()):
            la = da.get(k); lb = db.get(k)
            lst = [acb(0)] * ny_g
            if la is not None:
                for n in range(min(len(la), ny_g)): lst[n] = lst[n] + la[n]
            if lb is not None:
                for n in range(min(len(lb), ny_g)): lst[n] = lst[n] + lb[n]
            out[k] = lst
        return out

    def scatter_add_into_full(dst, src_tuple, nx_s, nz_s, ny_s):
        s_rm, s_rr, s_im, s_ir = src_tuple
        d_rm, d_rr, d_im, d_ir = dst
        hx, hz = nx_s // 2, nz_s // 2
        for kx in range(-hx + 1, hx):
            ix_s = kx % nx_s; ix_d = kx % Nx
            for kz in range(-hz + 1, hz):
                iz_s = kz % nz_s; iz_d = kz % Nz
                d_rm[ix_d, iz_d, :ny_s], d_rr[ix_d, iz_d, :ny_s] = lib.mr_mat_add_c(
                    d_rm[ix_d, iz_d, :ny_s], d_rr[ix_d, iz_d, :ny_s],
                    s_rm[ix_s, iz_s, :ny_s], s_rr[ix_s, iz_s, :ny_s],
                )
                d_im[ix_d, iz_d, :ny_s], d_ir[ix_d, iz_d, :ny_s] = lib.mr_mat_add_c(
                    d_im[ix_d, iz_d, :ny_s], d_ir[ix_d, iz_d, :ny_s],
                    s_im[ix_s, iz_s, :ny_s], s_ir[ix_s, iz_s, :ny_s],
                )

    def conv3scale(A_d, B_d):
        A0, A1, A2 = split_3band(A_d)
        B0, B1, B2 = split_3band(B_d)
        A01 = merge_dicts(A0, A1, 29)
        B01 = merge_dicts(B0, B1, 29)
        c_low = lib.cheb_conv3d_mr(*make_mr_grid_sz(A0, 32, 32, 15), *make_mr_grid_sz(B0, 32, 32, 15), 64, 29)
        c_m1 = lib.cheb_conv3d_mr(*make_mr_grid_sz(A01, 64, 64, 29), *make_mr_grid_sz(B1, 64, 64, 29), 128, 57)
        c_m2 = lib.cheb_conv3d_mr(*make_mr_grid_sz(A1, 64, 64, 29), *make_mr_grid_sz(B0, 64, 64, 29), 128, 57)
        c_mid = (
            *lib.mr_mat_add_c(c_m1[0], c_m1[1], c_m2[0], c_m2[1]),
            *lib.mr_mat_add_c(c_m1[2], c_m1[3], c_m2[2], c_m2[3]),
        )
        c_h1 = lib.cheb_conv3d_mr(*make_mr_grid_sz(A_d, 128, 128, Ny_in), *make_mr_grid_sz(B2, 128, 128, Ny_in), 256, Ny_out)
        c_h2 = lib.cheb_conv3d_mr(*make_mr_grid_sz(A2, 128, 128, Ny_in), *make_mr_grid_sz(B01, 128, 128, Ny_in), 256, Ny_out)
        dst = (
            *lib.mr_mat_add_c(c_h1[0], c_h1[1], c_h2[0], c_h2[1]),
            *lib.mr_mat_add_c(c_h1[2], c_h1[3], c_h2[2], c_h2[3]),
        )
        scatter_add_into_full(dst, c_low, 32, 32, 29)
        scatter_add_into_full(dst, c_mid, 64, 64, 57)
        return dst

    def conv_sum(dx_d, dy_d, dz_d):
        c1 = conv3scale(u_d, dx_d)
        c2 = conv3scale(v_d, dy_d)
        c3 = conv3scale(w_d, dz_d)
        rm, rr = lib.mr_mat_add_c(c1[0], c1[1], c2[0], c2[1])
        rm, rr = lib.mr_mat_add_c(rm, rr, c3[0], c3[1])
        im, ir = lib.mr_mat_add_c(c1[2], c1[3], c2[2], c2[3])
        im, ir = lib.mr_mat_add_c(im, ir, c3[2], c3[3])
        return rm, rr, im, ir

    N_x = conv_sum(ux_d, uy_d, uz_d)
    N_y = conv_sum(vx_d, vy_d, vz_d)
    N_z = conv_sum(wx_d, wy_d, wz_d)

    half = arb(1) / arb(2)

    def build_lin_and_add(comp, N_c):
        lin_rlo = np.zeros((Nx, Nz, Ny_out), dtype=np.float64); lin_rhi = np.zeros_like(lin_rlo)
        lin_ilo = np.zeros_like(lin_rlo); lin_ihi = np.zeros_like(lin_rlo)
        f_d = (u_d, v_d, w_d)[comp]
        fx_d = (ux_d, vx_d, wx_d)[comp]
        fyy_d = (uyy_d, vyy_d, wyy_d)[comp]
        for (ikx, ikz) in f_d:
            ix, iz = ikx % Nx, ikz % Nz
            kp2_a = (alpha_a * arb(ikx)) ** 2 + (beta_a * arb(ikz)) ** 2
            fl = f_d[(ikx, ikz)]; fxl = fx_d[(ikx, ikz)]; fyyl = fyy_d[(ikx, ikz)]
            vl = v_d[(ikx, ikz)]
            for k in range(Ny_in + 1):
                if k == 0:
                    y_fx = fxl[1] * half
                elif k == 1:
                    y_fx = fxl[0] + (fxl[2] * half if 2 < Ny_in else acb(0))
                else:
                    y_fx = (fxl[k - 1] * half if k - 1 < Ny_in else acb(0)) + (fxl[k + 1] * half if k + 1 < Ny_in else acb(0))
                fv = fl[k] if k < Ny_in else acb(0)
                fyyv = fyyl[k] if k < Ny_in else acb(0)
                vv = vl[k] if (comp == 0 and k < Ny_in) else acb(0)
                val = kp2_a * fv - fyyv + Re_a * (y_fx + vv)
                lin_rlo[ix, iz, k], lin_rhi[ix, iz, k] = arb_to_f64_iv(val.real)
                lin_ilo[ix, iz, k], lin_ihi[ix, iz, k] = arb_to_f64_iv(val.imag)
        lm, lr = iv_to_mr_arrays(lin_rlo, lin_rhi)
        lim, lir = iv_to_mr_arrays(lin_ilo, lin_ihi)
        nrm, nrr = lib.mr_mat_scale_iv_c(N_c[0], N_c[1], 140.0, 140.0)
        nim, nir = lib.mr_mat_scale_iv_c(N_c[2], N_c[3], 140.0, 140.0)
        rm, rr = lib.mr_mat_add_c(lm, lr, nrm, nrr)
        im, ir = lib.mr_mat_add_c(lim, lir, nim, nir)
        return rm, rr, im, ir

    Rx = build_lin_and_add(0, N_x)
    Ry = build_lin_and_add(1, N_y)
    Rz = build_lin_and_add(2, N_z)

    M_res = 107
    P_res = build_cheb_primitives_mr(M_res)
    G108_m, G108_r = P_res["G_c"][0][:108, :108].copy(), P_res["G_c"][1][:108, :108].copy()
    D108_m, D108_r = P_res["D_ch"]
    Q_cache = {}

    tot_sq_arb = arb(0)
    n_orbs_q = 0
    n_orbs_poinc = 0
    max_orb_e = 0.0
    max_orb_k = (0, 0)

    for ak in range(63):
        for bk in range(63):
            if ak + bk > 112:
                continue
            if ak == 0 and bk == 0:
                smodes = [(0, 0)]
            elif ak == 0:
                smodes = [(0, bk), (0, -bk)]
            elif bk == 0:
                smodes = [(ak, 0), (-ak, 0)]
            else:
                smodes = [(ak, bk), (ak, -bk), (-ak, bk), (-ak, -bk)]

            k2_f = (0.5625 * ak) ** 2 + (1.125 * bk) ** 2
            m_cnt = len(smodes)
            Cr = np.empty((108, 3 * m_cnt), dtype=np.float64)
            Crr = np.empty_like(Cr)
            Ci = np.empty_like(Cr)
            Cir = np.empty_like(Cr)
            for si, (kx, kz) in enumerate(smodes):
                ix, iz = kx % Nx, kz % Nz
                for ci, Rc in enumerate((Rx, Ry, Rz)):
                    col = 3 * si + ci
                    Cr[:, col] = Rc[0][ix, iz, :]
                    Crr[:, col] = Rc[1][ix, iz, :]
                    Ci[:, col] = Rc[2][ix, iz, :]
                    Cir[:, col] = Rc[3][ix, iz, :]
            e_l2_vec = lib.quad_form_batch_ub(G108_m, G108_r, Cr, Crr, Ci, Cir)
            lam_lb_a = arb(k2_f) + (arb.pi() / arb(2)) ** 2
            poinc_a = arb(0)
            for v_e in e_l2_vec:
                vf = float(v_e)
                require(math.isfinite(vf) and vf >= 0.0, f"Invalid Poincare energy upper bound {vf}")
                poinc_a = poinc_a + arb(vf)
            poinc_a = poinc_a / lam_lb_a

            if float(poinc_a.upper()) <= 1e-21:
                tot_sq_arb = tot_sq_arb + poinc_a
                n_orbs_poinc += 1
                continue

            if k2_f not in Q_cache:
                Q_cache[k2_f] = build_Q00_Qe_Qv_rump(lib, P_res, k2_f)
            Qe_m, Qe_r, Qv_m, Qv_r = Q_cache[k2_f]

            if ak == 0 and bk == 0:
                c1r = Rx[0][0, 0, :, None]; c1rr = Rx[1][0, 0, :, None]
                c1i = Rx[2][0, 0, :, None]; c1ir = Rx[3][0, 0, :, None]
                c2r = Rz[0][0, 0, :, None]; c2rr = Rz[1][0, 0, :, None]
                c2i = Rz[2][0, 0, :, None]; c2ir = Rz[3][0, 0, :, None]
                e1 = float(lib.quad_form_batch_ub(Qe_m, Qe_r, c1r, c1rr, c1i, c1ir)[0])
                e2 = float(lib.quad_form_batch_ub(Qv_m, Qv_r, c2r, c2rr, c2i, c2ir)[0])
                require(math.isfinite(e1) and e1 >= 0.0 and math.isfinite(e2) and e2 >= 0.0,
                        f"Invalid (0,0) residual quadratic energy: e1={e1}, e2={e2}")
                orb_a = arb(e1) + arb(e2)
            else:
                C1r = np.empty((108, m_cnt), dtype=np.float64); C1rr = np.empty_like(C1r)
                C1i = np.empty_like(C1r); C1ir = np.empty_like(C1r)
                Gdr = np.empty((108, m_cnt), dtype=np.float64); Gdrr = np.empty_like(Gdr)
                Gdi = np.empty_like(Gdr); Gdir = np.empty_like(Gdr)
                Kyr = np.empty((108, m_cnt), dtype=np.float64); Kyrr = np.empty_like(Kyr)
                Kyi = np.empty_like(Kyr); Kyir = np.empty_like(Kyr)
                for si, (kx, kz) in enumerate(smodes):
                    ix, iz = kx % Nx, kz % Nz
                    ak_f = 0.5625 * kx; bk_f = 1.125 * kz
                    rxm, rxr, rxim, rxir = Rx[0][ix, iz], Rx[1][ix, iz], Rx[2][ix, iz], Rx[3][ix, iz]
                    rym, ryr, ryim, ryir = Ry[0][ix, iz], Ry[1][ix, iz], Ry[2][ix, iz], Ry[3][ix, iz]
                    rzm, rzr, rzim, rzir = Rz[0][ix, iz], Rz[1][ix, iz], Rz[2][ix, iz], Rz[3][ix, iz]
                    t1m, t1r = lib.mr_mat_scale_iv_c(rxim, rxir, -bk_f, -bk_f)
                    t2m, t2r = lib.mr_mat_scale_iv_c(rzim, rzir,  ak_f,  ak_f)
                    C1r[:, si], C1rr[:, si] = lib.mr_mat_add_c(t1m, t1r, t2m, t2r)
                    t3m, t3r = lib.mr_mat_scale_iv_c(rxm, rxr,  bk_f,  bk_f)
                    t4m, t4r = lib.mr_mat_scale_iv_c(rzm, rzr, -ak_f, -ak_f)
                    C1i[:, si], C1ir[:, si] = lib.mr_mat_add_c(t3m, t3r, t4m, t4r)
                    d1m, d1r = lib.mr_mat_scale_iv_c(rxim, rxir, -ak_f, -ak_f)
                    d2m, d2r = lib.mr_mat_scale_iv_c(rzim, rzir, -bk_f, -bk_f)
                    Gdr[:, si], Gdrr[:, si] = lib.mr_mat_add_c(d1m, d1r, d2m, d2r)
                    d3m, d3r = lib.mr_mat_scale_iv_c(rxm, rxr, ak_f, ak_f)
                    d4m, d4r = lib.mr_mat_scale_iv_c(rzm, rzr, bk_f, bk_f)
                    Gdi[:, si], Gdir[:, si] = lib.mr_mat_add_c(d3m, d3r, d4m, d4r)
                    Kyr[:, si], Kyrr[:, si] = lib.mr_mat_scale_iv_c(rym, ryr, k2_f, k2_f)
                    Kyi[:, si], Kyir[:, si] = lib.mr_mat_scale_iv_c(ryim, ryir, k2_f, k2_f)
                DGdr, DGdrr = lib.dgemm_mr(D108_m, Gdr, D108_r, Gdrr)
                DGdi, DGdir = lib.dgemm_mr(D108_m, Gdi, D108_r, Gdir)
                C2r, C2rr = lib.mr_mat_add_c(Kyr, Kyrr, DGdr, DGdrr)
                C2i, C2ir = lib.mr_mat_add_c(Kyi, Kyir, DGdi, DGdir)
                ee = lib.quad_form_batch_ub(Qe_m, Qe_r, C1r, C1rr, C1i, C1ir)
                ev = lib.quad_form_batch_ub(Qv_m, Qv_r, C2r, C2rr, C2i, C2ir)
                orb_a = arb(0)
                for si in range(m_cnt):
                    v1, v2 = float(ee[si]), float(ev[si])
                    require(math.isfinite(v1) and v1 >= 0.0 and math.isfinite(v2) and v2 >= 0.0,
                            f"Invalid residual quadratic energy at ({ak},{bk}): e={v1}, v={v2}")
                    orb_a = orb_a + arb(v1) + arb(v2)
            use_a = orb_a if bool(orb_a.upper() <= poinc_a.upper()) else poinc_a
            tot_sq_arb = tot_sq_arb + use_a
            n_orbs_q += 1
            if float(use_a.upper()) > max_orb_e:
                max_orb_e = float(use_a.upper())
                max_orb_k = (ak, bk)

    res_a = tot_sq_arb.sqrt()
    res_hi = arb_to_f64_iv(res_a)[1]
    dt = time.perf_counter() - t0
    print(f"  [Step 2 Open-CPU PDE Residual] ||F(u_bar)||_V* <= {res_hi:.6e} (Q_orbs={n_orbs_q}, poinc={n_orbs_poinc}, max_orb={max_orb_k}:{max_orb_e:.2e}, {dt:.2f}s)", flush=True)
    return res_a, res_hi, dt


def compute_nagata_strain_open_cpu(lib, u0_d, v0_d, w0_d, S_grid_init=DEFAULT_S_GRID_INIT):
    """100% Open-CPU zero-FMA 3x3 Sylvester PD verification across ALL 2,113,536 nodes (128x128x129)!"""
    t0 = time.perf_counter()
    alpha_a = arb(9) / arb(16); beta_a = arb(9) / arb(8); half = arb(1) / arb(2)
    Nx, Nz, Nth, Ny_b1 = 128, 128, 256, 41

    s_rlo = np.zeros((6, Nx, Nz, Ny_b1), dtype=np.float64); s_rhi = np.zeros_like(s_rlo)
    s_ilo = np.zeros_like(s_rlo); s_ihi = np.zeros_like(s_rlo)
    for (kx_u, kz_u) in u0_d:
        ix, iz = kx_u % Nx, kz_u % Nz
        iak_u = acb(arb(0), alpha_a * arb(kx_u))
        ibk_u = acb(arb(0), beta_a * arb(kz_u))
        ul0 = u0_d[(kx_u, kz_u)][:Ny_b1]; vl0 = v0_d[(kx_u, kz_u)][:Ny_b1]; wl0 = w0_d[(kx_u, kz_u)][:Ny_b1]
        uyl0 = arb_cheb_diff_list(ul0); vyl0 = arb_cheb_diff_list(vl0); wyl0 = arb_cheb_diff_list(wl0)
        c_s = [
            [iak_u * z for z in ul0],
            vyl0,
            [ibk_u * z for z in wl0],
            [half * (uyl0[n] + iak_u * vl0[n]) for n in range(Ny_b1)],
            [half * (ibk_u * ul0[n] + iak_u * wl0[n]) for n in range(Ny_b1)],
            [half * (ibk_u * vl0[n] + wyl0[n]) for n in range(Ny_b1)],
        ]
        if kx_u == 0 and kz_u == 0:
            c_s[3][0] = c_s[3][0] + acb(half)
        for comp in range(6):
            for n in range(Ny_b1):
                z = c_s[comp][n]
                if z != 0:
                    s_rlo[comp, ix, iz, n], s_rhi[comp, ix, iz, n] = arb_to_f64_iv(z.real)
                    s_ilo[comp, ix, iz, n], s_ihi[comp, ix, iz, n] = arb_to_f64_iv(z.imag)

    s_rm, s_rr = iv_to_mr_arrays(s_rlo, s_rhi)
    s_im, s_ir = iv_to_mr_arrays(s_ilo, s_ihi)
    twx = get_arb_fft_twiddles(Nx, +1)
    twz = get_arb_fft_twiddles(Nz, +1)
    twt = get_arb_fft_twiddles(Nth, +1)

    S_grid = float(S_grid_init)
    min_m3 = ctypes.c_double(0.0)
    fails = int(lib.lib.rump_nagata_strain_grid_check(
        Nx, Nz, Nth, Ny_b1, S_grid,
        _as_f64_ptr(s_rm), _as_f64_ptr(s_rr), _as_f64_ptr(s_im), _as_f64_ptr(s_ir),
        _as_f64_ptr(twx[0]), _as_f64_ptr(twx[1]), _as_f64_ptr(twx[2]), _as_f64_ptr(twx[3]),
        _as_f64_ptr(twz[0]), _as_f64_ptr(twz[1]), _as_f64_ptr(twz[2]), _as_f64_ptr(twz[3]),
        _as_f64_ptr(twt[0]), _as_f64_ptr(twt[1]), _as_f64_ptr(twt[2]), _as_f64_ptr(twt[3]),
        ctypes.byref(min_m3),
    ))
    dt = time.perf_counter() - t0
    print(f"  [Step 3 Open-CPU Full-Grid Strain (2,113,536 pts)] S_grid={S_grid:.15f} fails={fails} min_m3_lo={min_m3.value:.3e} ({dt:.2f}s)", flush=True)
    if fails != 0:
        raise RuntimeError(f"Nagata strain check failed on {fails} / 2,113,536 nodes!")
    return S_grid, fails, float(min_m3.value), dt


def certify_nonneg_block_spec_norm(lib, M_hi):
    """Rigorous spectral norm upper bound on nonnegative matrix M_hi >= 0 via Rump-Cholesky."""
    return lib.certify_spec_norm_ub(M_hi, err_A_frob=0.0, rel_pad=1e-4)


def run_nagata_full_open_cpu(sol_npz, out_json, workers=8, stop_after_step=0,
                             r_star_target=DEFAULT_R_STAR, tau=DEFAULT_TAU,
                             s_grid_init=DEFAULT_S_GRID_INIT):
    t_all = time.perf_counter()
    so_path = os.path.join(ROOT, "build", "librump_blas_cap.so")
    fma_so_path = os.path.join(ROOT, "build", "librump_blas_cap_mut_fma.so")
    n_fma, _, decoded_insns = audit_objdump_zero_fma(so_path)
    require(n_fma == 0 and decoded_insns >= 100, f"objdump zero-FMA audit failed: n_fma={n_fma}, decoded={decoded_insns}")
    fma_pos_ctrl_caught = False
    if os.path.exists(fma_so_path):
        n_fma_mut, _, dec_mut = audit_objdump_zero_fma(fma_so_path)
        fma_pos_ctrl_caught = bool(n_fma_mut >= 1 and dec_mut >= 100)
        require(fma_pos_ctrl_caught, f"FMA positive control failed on {fma_so_path}: hits={n_fma_mut}, decoded={dec_mut}")
    so_sha256 = sha256_file(so_path)

    lib = RumpBlasLib(so_path)
    require(lib.lib.rump_is_mutant_build() == 0, "Refusing to certify with a mutant librump_blas_cap.so build!")
    require(os.path.exists(sol_npz), f"Raw Nagata solution file not found: {sol_npz}")
    require(math.isfinite(r_star_target) and r_star_target > 0.0, f"Invalid r_star_target={r_star_target}")
    require(math.isfinite(tau) and tau > 0.0, f"Invalid tau={tau}")

    # Step 1: 100% Cold From-Source Regeneration from raw data/nagata_Re140_final.npz
    print(f"=== 100% Open-CPU Cold From-Source Nagata 3D Verifier (Re=140, workers={workers}, r*={r_star_target:.6e}) ===", flush=True)
    need_tables = (stop_after_step == 0 or stop_after_step > 3)
    prep = prepare_nagata_cold_from_source(sol_npz, build_tables=need_tables)
    dt_prep = prep["prep_s"]
    sol_sha256 = prep["sol_sha256"]
    a_eta = prep["a_eta"]
    u_d, v_d, w_d = prep["u_d"], prep["v_d"], prep["w_d"]
    u0_d, v0_d, w0_d = prep["u0_d"], prep["v0_d"], prep["w0_d"]

    # Step 2: 100% Open-CPU PDE Residual ||F(u_bar)||_{V*}
    res_a, res_Vstar_hi, dt_res = compute_nagata_residual_open_cpu(lib, u_d, v_d, w_d)

    # Step 3: 100% Open-CPU Full-Grid Strain Check (2,113,536 nodes)
    S_grid_cert, syl_fails, min_m3_lo, dt_str = compute_nagata_strain_open_cpu(lib, u0_d, v0_d, w0_d, S_grid_init=s_grid_init)

    if stop_after_step == 3:
        print(f"==> Cold From-Source Smoke-Test Steps 1-3 PASSED in {time.perf_counter()-t_all:.2f}s!", flush=True)
        return

    tab = prep["tab"]
    consts = prep["consts"]
    yq192_a = prep["yq192_a"]
    ycc104_a = prep["ycc104_a"]
    n_c = int(tab["n_c"]); n_col = int(tab["n_col"]); n_ext = int(tab["n_ext"])
    n_tot = n_c + n_col + n_ext
    require(n_c == 5075 and n_col == 10211 and n_ext == 23975,
            f"Unexpected Nagata Stokes shell dimensions: ({n_c}, {n_col}, {n_ext})")

    # Step 4: Evaluate ALL 39,261 Stokes modes on yq192 & 5,075 core modes on ycc104 in >=266-bit Arb
    t_m = time.perf_counter()
    wq_m, wq_r = iv_to_mr_arrays(tab["wq192_lo"], tab["wq192_hi"])
    bf192_rm, bf192_rr = iv_to_mr_arrays(tab["bf192_rlo"], tab["bf192_rhi"])
    bf192_im, bf192_ir = iv_to_mr_arrays(tab["bf192_ilo"], tab["bf192_ihi"])
    bf192_nz = np.ascontiguousarray(tab["bf192_nz"], dtype=np.int32)

    core_q = eval_modes_parallel(tab, yq192_a, list(range(n_c)), True, "q", workers)
    rest_q = eval_modes_parallel(tab, yq192_a, list(range(n_c, n_tot)), False, "q", workers)
    core_cc = eval_modes_parallel(tab, ycc104_a, list(range(n_c)), True, "cc", workers)
    dt_modes = time.perf_counter() - t_m
    print(f"  [Step 4a Arb-266 Stokes Modes] Evaluated ALL {n_tot:,} modes on CC-192 + {n_c:,} core on CC-104 in {dt_modes:.2f}s!", flush=True)

    # Project core_cc to exact degree <= 60 via P60_op = V60 @ Tinv60 (Lemma lem:bessel_tail)
    V60_m, V60_r = iv_to_mr_arrays(tab["V60_lo"], tab["V60_hi"])
    Tinv60_m, Tinv60_r = iv_to_mr_arrays(tab["T_inv_lo"][:61, :], tab["T_inv_hi"][:61, :])
    P60_m, P60_r = lib.dgemm_mr(V60_m, Tinv60_m, V60_r, Tinv60_r)
    eps_alias = float(consts["eps_alias_104_hi"])
    z_p60 = np.zeros((n_c, 105), dtype=np.float64)
    a_p60 = np.full((n_c, 105), eps_alias, dtype=np.float64)
    p60_cc = {}
    for nm in ("U", "V", "W", "DU", "DV", "DW"):
        rm, rr = lib.dgemm_mr(core_cc[f"{nm}_rm"], P60_m, core_cc[f"{nm}_rr"], P60_r, transB=True)
        im, ir = lib.dgemm_mr(core_cc[f"{nm}_im"], P60_m, core_cc[f"{nm}_ir"], P60_r, transB=True)
        p60_cc[f"{nm}_rm"], p60_cc[f"{nm}_rr"] = lib.mr_mat_add_c(rm, rr, z_p60, a_p60)
        p60_cc[f"{nm}_im"], p60_cc[f"{nm}_ir"] = lib.mr_mat_add_c(im, ir, z_p60, a_p60)
    del core_cc, z_p60, a_p60

    # Step 4b: Assemble ALL 5 dense Jacobian blocks via orbit-grouped Rump-BLAS!
    t_j = time.perf_counter()
    ikx_all = np.ascontiguousarray(tab["ikx"], dtype=np.int32)
    ikz_all = np.ascontiguousarray(tab["ikz"], dtype=np.int32)
    morb_all = tab["morb"]
    ikx_c = np.ascontiguousarray(ikx_all[:n_c], dtype=np.int32)
    ikz_c = np.ascontiguousarray(ikz_all[:n_c], dtype=np.int32)

    L_cc_mid = np.zeros((n_c, n_c), dtype=np.float64)
    L_col_c_mid = np.zeros((n_col, n_c), dtype=np.float64)
    L_ext_c_mid = np.zeros((n_ext, n_c), dtype=np.float64)
    L_c_col_mid = np.zeros((n_c, n_col), dtype=np.float64)
    L_c_ext_mid = np.zeros((n_c, n_ext), dtype=np.float64)

    max_r_cc = 0.0; max_r_colc = 0.0; max_r_extc = 0.0; max_r_ccol = 0.0; max_r_cext = 0.0
    qerr_cc_a = arb(float(consts["quad_err_cc_hi"]))
    qerr_cext_a = arb(float(consts["quad_err_cext_hi"]))

    orb_to_rows = {}
    for gid in range(n_tot):
        orb_to_rows.setdefault((int(ikx_all[gid]), int(ikz_all[gid])), []).append(gid)

    Ny1 = 193
    alpha_f = 9.0 / 16.0; beta_f = 9.0 / 8.0; Re_f = 140.0

    for (kxi, kzi), gids in orb_to_rows.items():
        mask_c = (np.minimum(np.abs(kxi - ikx_c), np.abs(kxi + ikx_c)) <= 20) & (
            np.minimum(np.abs(kzi - ikz_c), np.abs(kzi + ikz_c)) <= 20
        )
        col_ids = np.ascontiguousarray(np.flatnonzero(mask_c), dtype=np.int32)
        nc_orb = len(col_ids)
        if nc_orb == 0:
            continue
        morb_i = float(morb_all[gids[0]])

        nr_orb = len(gids)
        Phi_m = np.empty((nr_orb, 6 * Ny1), dtype=np.float64)
        Phi_r = np.empty_like(Phi_m)
        for loc_r, gid in enumerate(gids):
            if gid < n_c:
                src, idx = core_q, gid
            else:
                src, idx = rest_q, gid - n_c
            Phi_m[loc_r, 0*Ny1:1*Ny1] = src["U_rm"][idx]; Phi_r[loc_r, 0*Ny1:1*Ny1] = src["U_rr"][idx]
            Phi_m[loc_r, 1*Ny1:2*Ny1] = src["U_im"][idx]; Phi_r[loc_r, 1*Ny1:2*Ny1] = src["U_ir"][idx]
            Phi_m[loc_r, 2*Ny1:3*Ny1] = src["V_rm"][idx]; Phi_r[loc_r, 2*Ny1:3*Ny1] = src["V_rr"][idx]
            Phi_m[loc_r, 3*Ny1:4*Ny1] = src["V_im"][idx]; Phi_r[loc_r, 3*Ny1:4*Ny1] = src["V_ir"][idx]
            Phi_m[loc_r, 4*Ny1:5*Ny1] = src["W_rm"][idx]; Phi_r[loc_r, 4*Ny1:5*Ny1] = src["W_rr"][idx]
            Phi_m[loc_r, 5*Ny1:6*Ny1] = src["W_im"][idx]; Phi_r[loc_r, 5*Ny1:6*Ny1] = src["W_ir"][idx]

        # 1. Direct blocks (adj=0): L_cc, L_col_c, L_ext_c
        F_m = np.empty((6 * Ny1, nc_orb), dtype=np.float64)
        F_r = np.empty_like(F_m)
        lib.lib.rump_nagata_assemble_forcing_orbit(
            kxi, kzi, 0, Ny1, 20, 20, alpha_f, beta_f, Re_f, morb_i,
            _as_f64_ptr(wq_m), _as_f64_ptr(wq_r),
            _as_f64_ptr(bf192_rm), _as_f64_ptr(bf192_rr), _as_f64_ptr(bf192_im), _as_f64_ptr(bf192_ir),
            _as_i32_ptr(bf192_nz),
            nc_orb, _as_i32_ptr(col_ids), _as_i32_ptr(ikx_c), _as_i32_ptr(ikz_c),
            _as_f64_ptr(core_q["U_rm"]), _as_f64_ptr(core_q["U_rr"]), _as_f64_ptr(core_q["U_im"]), _as_f64_ptr(core_q["U_ir"]),
            _as_f64_ptr(core_q["V_rm"]), _as_f64_ptr(core_q["V_rr"]), _as_f64_ptr(core_q["V_im"]), _as_f64_ptr(core_q["V_ir"]),
            _as_f64_ptr(core_q["W_rm"]), _as_f64_ptr(core_q["W_rr"]), _as_f64_ptr(core_q["W_im"]), _as_f64_ptr(core_q["W_ir"]),
            _as_f64_ptr(core_q["DU_rm"]), _as_f64_ptr(core_q["DU_rr"]), _as_f64_ptr(core_q["DU_im"]), _as_f64_ptr(core_q["DU_ir"]),
            _as_f64_ptr(core_q["DV_rm"]), _as_f64_ptr(core_q["DV_rr"]), _as_f64_ptr(core_q["DV_im"]), _as_f64_ptr(core_q["DV_ir"]),
            _as_f64_ptr(core_q["DW_rm"]), _as_f64_ptr(core_q["DW_rr"]), _as_f64_ptr(core_q["DW_im"]), _as_f64_ptr(core_q["DW_ir"]),
            _as_f64_ptr(F_m), _as_f64_ptr(F_r),
        )
        B_m, B_r = lib.dgemm_mr(Phi_m, F_m, Phi_r, F_r)
        for loc_r, gid in enumerate(gids):
            rmx_row = float(np.max(B_r[loc_r]))
            if gid < n_c:
                L_cc_mid[gid, col_ids] = B_m[loc_r]
                r_mx = arb_to_f64_iv(arb(rmx_row) + qerr_cc_a)[1]
                if r_mx > max_r_cc: max_r_cc = r_mx
            elif gid < n_c + n_col:
                L_col_c_mid[gid - n_c, col_ids] = B_m[loc_r]
                r_mx = arb_to_f64_iv(arb(rmx_row) + qerr_cext_a)[1]
                if r_mx > max_r_colc: max_r_colc = r_mx
            else:
                L_ext_c_mid[gid - n_c - n_col, col_ids] = B_m[loc_r]
                r_mx = arb_to_f64_iv(arb(rmx_row) + qerr_cext_a)[1]
                if r_mx > max_r_extc: max_r_extc = r_mx

        # 2. Adjoint blocks (adj=1) for col & ext rows ONLY
        noncore_loc = [loc_r for loc_r, gid in enumerate(gids) if gid >= n_c]
        if noncore_loc:
            lib.lib.rump_nagata_assemble_forcing_orbit(
                kxi, kzi, 1, Ny1, 20, 20, alpha_f, beta_f, Re_f, morb_i,
                _as_f64_ptr(wq_m), _as_f64_ptr(wq_r),
                _as_f64_ptr(bf192_rm), _as_f64_ptr(bf192_rr), _as_f64_ptr(bf192_im), _as_f64_ptr(bf192_ir),
                _as_i32_ptr(bf192_nz),
                nc_orb, _as_i32_ptr(col_ids), _as_i32_ptr(ikx_c), _as_i32_ptr(ikz_c),
                _as_f64_ptr(core_q["U_rm"]), _as_f64_ptr(core_q["U_rr"]), _as_f64_ptr(core_q["U_im"]), _as_f64_ptr(core_q["U_ir"]),
                _as_f64_ptr(core_q["V_rm"]), _as_f64_ptr(core_q["V_rr"]), _as_f64_ptr(core_q["V_im"]), _as_f64_ptr(core_q["V_ir"]),
                _as_f64_ptr(core_q["W_rm"]), _as_f64_ptr(core_q["W_rr"]), _as_f64_ptr(core_q["W_im"]), _as_f64_ptr(core_q["W_ir"]),
                _as_f64_ptr(core_q["DU_rm"]), _as_f64_ptr(core_q["DU_rr"]), _as_f64_ptr(core_q["DU_im"]), _as_f64_ptr(core_q["DU_ir"]),
                _as_f64_ptr(core_q["DV_rm"]), _as_f64_ptr(core_q["DV_rr"]), _as_f64_ptr(core_q["DV_im"]), _as_f64_ptr(core_q["DV_ir"]),
                _as_f64_ptr(core_q["DW_rm"]), _as_f64_ptr(core_q["DW_rr"]), _as_f64_ptr(core_q["DW_im"]), _as_f64_ptr(core_q["DW_ir"]),
                _as_f64_ptr(F_m), _as_f64_ptr(F_r),
            )
            Phi_nc_m = np.ascontiguousarray(Phi_m[noncore_loc])
            Phi_nc_r = np.ascontiguousarray(Phi_r[noncore_loc])
            Ba_m, Ba_r = lib.dgemm_mr(Phi_nc_m, F_m, Phi_nc_r, F_r)
            for k_nc, loc_r in enumerate(noncore_loc):
                gid = gids[loc_r]
                rmx_row = float(np.max(Ba_r[k_nc]))
                r_mx = arb_to_f64_iv(arb(rmx_row) + qerr_cext_a)[1]
                if gid < n_c + n_col:
                    L_c_col_mid[col_ids, gid - n_c] = Ba_m[k_nc]
                    if r_mx > max_r_ccol: max_r_ccol = r_mx
                else:
                    L_c_ext_mid[col_ids, gid - n_c - n_col] = Ba_m[k_nc]
                    if r_mx > max_r_cext: max_r_cext = r_mx

    # Save pure B0 core matrix L_cc_B BEFORE adding +1 on diagonal (strict C FE_UPWARD diag err!)
    L_cc_B_mid = L_cc_mid.copy()
    max_r_cc_B = max_r_cc
    diag_err = lib.add_diag_inplace_err(L_cc_mid, n_c, 1.0)
    max_r_cc = arb_to_f64_iv(arb(max_r_cc) + arb(diag_err))[1]
    dt_jac = time.perf_counter() - t_j
    print(f"  [Step 4b Open-CPU Jacobian Assembly] ALL 5 blocks built in {dt_jac:.2f}s | max_r: cc={max_r_cc:.2e} colc={max_r_colc:.2e} extc={max_r_extc:.2e} ccol={max_r_ccol:.2e} cext={max_r_cext:.2e}", flush=True)
    del core_q, rest_q

    # Step 5: 100% Open-CPU Dense Linear Algebra (ZERO GPU hints, 100% C FE_UPWARD assembly errors!)
    t_la = time.perf_counter()
    A_c = np.ascontiguousarray(np.linalg.inv(L_cc_mid), dtype=np.float64)
    eps_Ecc = lib.residual_frob_ub(A_c, L_cc_mid, r_B=max_r_cc, D_mid=None)

    B12_mid, B12_rad_frob, _ = lib.dgemm_exactA_scradB(A_c, L_c_col_mid, r_B=max_r_ccol)
    # Strict hardware FE_UPWARD directed-rounding D_off = -(L_col_c + tau * B12^T) & Frobenius error!
    D_off_mid, D_off_err = lib.form_D_off_with_err(tau, L_col_c_mid, B12_mid)
    W_ccol_T = np.ascontiguousarray(D_off_mid @ A_c, dtype=np.float64)
    raw_Roff = lib.residual_frob_ub(W_ccol_T, L_cc_mid, r_B=max_r_cc, D_mid=D_off_mid, r_D=0.0)
    colc_frob_a = arb(n_col * n_c).sqrt() * arb(max_r_colc)
    eps_Roff_a = arb(raw_Roff) + arb(D_off_err) + colc_frob_a + arb(tau) * arb(B12_rad_frob)
    eps_Roff = arb_to_f64_iv(eps_Roff_a)[1]
    del D_off_mid

    # Collar Schur Rump-Cholesky with strict C FE_UPWARD symmetrization & diagonal shift error!
    S_max_a = arb(S_grid_cert) + arb(consts["eps_S_lip_hi"])
    S_max_hi = arb_to_f64_iv(S_max_a)[1]
    alpha_col_a = arb(1) - arb(140) * S_max_a / ((arb(35) / arb(2)) ** 2)
    alpha_inf_a = arb(1) - arb(140) * S_max_a / (arb(25) ** 2)
    alpha_col_lo = arb_to_f64_iv(alpha_col_a)[0]
    alpha_inf_lo = arb_to_f64_iv(alpha_inf_a)[0]

    P_mid, P_rad_frob, _ = lib.dgemm_exactA_scradB(W_ccol_T, L_c_col_mid, r_B=max_r_ccol)
    D_sym_err = lib.symmetrize_inplace_err(P_mid)
    D_diag_max_err = lib.add_diag_inplace_err(P_mid, n_col, alpha_col_lo)
    D_diag_frob_a = arb(n_col).sqrt() * arb(D_diag_max_err)
    tot_col_err = arb_to_f64_iv(arb(P_rad_frob) + arb(D_sym_err) + D_diag_frob_a)[1]
    mu_col_cert, eps_chol_raw, _ = lib.certify_sym_min_eig_lo(P_mid, err_M_frob=tot_col_err)
    del P_mid

    # Spectral norms of A_c, W_ccol_T, and explicit tail blocks
    norm_Ac_cert = lib.certify_spec_norm_ub(A_c)
    norm_Wccol_cert = lib.certify_spec_norm_ub(W_ccol_T)
    d1_ext = lib.certify_spec_norm_ub(L_ext_c_mid, err_A_frob=arb_to_f64_iv(arb(n_ext * n_c).sqrt() * arb(max_r_extc))[1])

    ALext_mid, ALext_rad_f, _ = lib.dgemm_exactA_scradB(A_c, L_c_ext_mid, r_B=max_r_cext)
    d2_c_ext = lib.certify_spec_norm_ub(ALext_mid, err_A_frob=ALext_rad_f)
    del ALext_mid

    WLext_mid, WLext_rad_f, _ = lib.dgemm_exactA_scradB(W_ccol_T, L_c_ext_mid, r_B=max_r_cext)
    d2_col_ext = lib.certify_spec_norm_ub(WLext_mid, err_A_frob=WLext_rad_f)
    del WLext_mid

    # Certified top-256 SVD splits of A_c and W_ccol^T
    svd_A = lib.certify_svd_split(A_c, 256)
    svd_W = lib.certify_svd_split(W_ccol_T, 256)
    dt_la = time.perf_counter() - t_la
    print(f"  [Step 5 Open-CPU Dense Rump-BLAS] E_cc={eps_Ecc:.3e} R_off={eps_Roff:.3e} mu_col={mu_col_cert:.6f} (chol_raw={eps_chol_raw:.2e}) "
          f"||A_c||={norm_Ac_cert:.4f} ||W_col||={norm_Wccol_cert:.4f} d1_ext={d1_ext:.5f} d2_c_ext={d2_c_ext:.5f} d2_col_ext={d2_col_ext:.5f} ({dt_la:.2f}s)", flush=True)

    # Step 6: 100% Open-CPU Far-Tail Orbit Scan (ALL 5,075 core modes x ALL 2,356 orbits x 2 dirs + ALL 512 SVD rows!)
    t_ft = time.perf_counter()
    N_kp = 62 * 38
    kpid_all = np.ascontiguousarray(38 * ikx_all + ikz_all, dtype=np.int32)
    kpid_c = kpid_all[:n_c]; kpid_col = kpid_all[n_c : n_c + n_col]; kpid_ext = kpid_all[n_c + n_col :]

    # Strict hardware C negation-under-FE_UPWARD captured energy lower bounds cap_B_lo[pid, c] and cap_Bs_lo[pid, c]!
    cap_B_lo = np.zeros((N_kp, n_c), dtype=np.float64)
    cap_Bs_lo = np.zeros((N_kp, n_c), dtype=np.float64)
    for mat, r_sc, kpids in ((L_cc_B_mid, max_r_cc_B, kpid_c), (L_col_c_mid, max_r_colc, kpid_col), (L_ext_c_mid, max_r_extc, kpid_ext)):
        lib.cap_energy_accum_lo(mat, r_sc, kpids, cap_B_lo, trans=False)
    for mat, r_sc, kpids in ((L_cc_B_mid, max_r_cc_B, kpid_c), (L_c_col_mid, max_r_ccol, kpid_col), (L_c_ext_mid, max_r_cext, kpid_ext)):
        lib.cap_energy_accum_lo(mat, r_sc, kpids, cap_Bs_lo, trans=True)

    # Precompute ALL unique continuous 1D Stokes Q_00, Q_e, Q_v (M=100, M1=101)
    P_ft = build_cheb_primitives_mr(100)
    Tinv_m, Tinv_r = iv_to_mr_arrays(tab["T_inv_lo"], tab["T_inv_hi"])
    DTinv_m, DTinv_r = iv_to_mr_arrays(tab["DT_inv_lo"], tab["DT_inv_hi"])
    bf104_rm, bf104_rr = iv_to_mr_arrays(tab["bf104_rlo"], tab["bf104_rhi"])
    bf104_im, bf104_ir = iv_to_mr_arrays(tab["bf104_ilo"], tab["bf104_ihi"])
    bf104_nz = np.ascontiguousarray(tab["bf104_nz"], dtype=np.int32)
    delta_bess = float(consts["delta_bessel_V_hi"])

    core_orbs = sorted(set((int(ikx_c[j]), int(ikz_c[j])) for j in range(n_c)))
    corb_map = {k: idx for idx, k in enumerate(core_orbs)}
    n_corbs = len(core_orbs)
    c_to_corb = np.array([corb_map[(int(ikx_c[j]), int(ikz_c[j]))] for j in range(n_c)], dtype=np.int32)

    M_B_sq = np.zeros((N_kp, n_corbs), dtype=np.float64)
    M_Bs_sq = np.zeros((N_kp, n_corbs), dtype=np.float64)
    Q_ft_cache = {}
    Ny_cc = 105

    tot_orbs = 62 * 38
    done_orbs = 0
    for ak in range(62):
        for bk in range(38):
            pid = 38 * ak + bk
            done_orbs += 1
            if done_orbs % 200 == 0:
                el = time.perf_counter() - t_ft
                eta = el * (tot_orbs - done_orbs) / done_orbs
                print(f"    [Step 6a progress] {done_orbs}/{tot_orbs} orbits ({el:.1f}s elapsed, obs-ETA ~{eta:.1f}s)", flush=True)
            mask_c = (np.minimum(np.abs(ak - ikx_c), np.abs(ak + ikx_c)) <= 20) & (
                np.minimum(np.abs(bk - ikz_c), np.abs(bk + ikz_c)) <= 20
            )
            col_ids = np.ascontiguousarray(np.flatnonzero(mask_c), dtype=np.int32)
            nc_orb = len(col_ids)
            if nc_orb == 0:
                continue

            morb_f = 1.0 if (ak == 0 and bk == 0) else (2.0 if (ak == 0 or bk == 0) else 4.0)
            k2_f = (0.5625 * ak) ** 2 + (1.125 * bk) ** 2
            if k2_f not in Q_ft_cache:
                Q_ft_cache[k2_f] = build_Q00_Qe_Qv_rump(lib, P_ft, k2_f)
            Qe_m, Qe_r, Qv_m, Qv_r = Q_ft_cache[k2_f]

            F_m = np.empty((6 * Ny_cc, nc_orb), dtype=np.float64)
            F_r = np.empty_like(F_m)
            for adj in (0, 1):
                lib.lib.rump_nagata_assemble_forcing_orbit(
                    ak, bk, adj, Ny_cc, 20, 20, alpha_f, beta_f, Re_f, 1.0,
                    None, None,
                    _as_f64_ptr(bf104_rm), _as_f64_ptr(bf104_rr), _as_f64_ptr(bf104_im), _as_f64_ptr(bf104_ir),
                    _as_i32_ptr(bf104_nz),
                    nc_orb, _as_i32_ptr(col_ids), _as_i32_ptr(ikx_c), _as_i32_ptr(ikz_c),
                    _as_f64_ptr(p60_cc["U_rm"]), _as_f64_ptr(p60_cc["U_rr"]), _as_f64_ptr(p60_cc["U_im"]), _as_f64_ptr(p60_cc["U_ir"]),
                    _as_f64_ptr(p60_cc["V_rm"]), _as_f64_ptr(p60_cc["V_rr"]), _as_f64_ptr(p60_cc["V_im"]), _as_f64_ptr(p60_cc["V_ir"]),
                    _as_f64_ptr(p60_cc["W_rm"]), _as_f64_ptr(p60_cc["W_rr"]), _as_f64_ptr(p60_cc["W_im"]), _as_f64_ptr(p60_cc["W_ir"]),
                    _as_f64_ptr(p60_cc["DU_rm"]), _as_f64_ptr(p60_cc["DU_rr"]), _as_f64_ptr(p60_cc["DU_im"]), _as_f64_ptr(p60_cc["DU_ir"]),
                    _as_f64_ptr(p60_cc["DV_rm"]), _as_f64_ptr(p60_cc["DV_rr"]), _as_f64_ptr(p60_cc["DV_im"]), _as_f64_ptr(p60_cc["DV_ir"]),
                    _as_f64_ptr(p60_cc["DW_rm"]), _as_f64_ptr(p60_cc["DW_rr"]), _as_f64_ptr(p60_cc["DW_im"]), _as_f64_ptr(p60_cc["DW_ir"]),
                    _as_f64_ptr(F_m), _as_f64_ptr(F_r),
                )
                gxr_m, gxr_r = F_m[0*Ny_cc:1*Ny_cc], F_r[0*Ny_cc:1*Ny_cc]
                gxi_m, gxi_r = F_m[1*Ny_cc:2*Ny_cc], F_r[1*Ny_cc:2*Ny_cc]
                gyr_m, gyr_r = F_m[2*Ny_cc:3*Ny_cc], F_r[2*Ny_cc:3*Ny_cc]
                gyi_m, gyi_r = F_m[3*Ny_cc:4*Ny_cc], F_r[3*Ny_cc:4*Ny_cc]
                gzr_m, gzr_r = F_m[4*Ny_cc:5*Ny_cc], F_r[4*Ny_cc:5*Ny_cc]
                gzi_m, gzi_r = F_m[5*Ny_cc:6*Ny_cc], F_r[5*Ny_cc:6*Ny_cc]
                if ak == 0 and bk == 0:
                    c1r_m, c1r_r = lib.dgemm_mr(Tinv_m, gxr_m, Tinv_r, gxr_r)
                    c1i_m, c1i_r = lib.dgemm_mr(Tinv_m, gxi_m, Tinv_r, gxi_r)
                    c2r_m, c2r_r = lib.dgemm_mr(Tinv_m, gzr_m, Tinv_r, gzr_r)
                    c2i_m, c2i_r = lib.dgemm_mr(Tinv_m, gzi_m, Tinv_r, gzi_r)
                else:
                    ak_s = 0.5625 * ak; bk_s = 1.125 * bk
                    t1m, t1r = lib.mr_mat_scale_iv_c(gxi_m, gxi_r, -bk_s, -bk_s)
                    t2m, t2r = lib.mr_mat_scale_iv_c(gzi_m, gzi_r,  ak_s,  ak_s)
                    ger_m, ger_r = lib.mr_mat_add_c(t1m, t1r, t2m, t2r)
                    t3m, t3r = lib.mr_mat_scale_iv_c(gxr_m, gxr_r,  bk_s,  bk_s)
                    t4m, t4r = lib.mr_mat_scale_iv_c(gzr_m, gzr_r, -ak_s, -ak_s)
                    gei_m, gei_r = lib.mr_mat_add_c(t3m, t3r, t4m, t4r)
                    d1m, d1r = lib.mr_mat_scale_iv_c(gxi_m, gxi_r, -ak_s, -ak_s)
                    d2m, d2r = lib.mr_mat_scale_iv_c(gzi_m, gzi_r, -bk_s, -bk_s)
                    gdr_m, gdr_r = lib.mr_mat_add_c(d1m, d1r, d2m, d2r)
                    d3m, d3r = lib.mr_mat_scale_iv_c(gxr_m, gxr_r, ak_s, ak_s)
                    d4m, d4r = lib.mr_mat_scale_iv_c(gzr_m, gzr_r, bk_s, bk_s)
                    gdi_m, gdi_r = lib.mr_mat_add_c(d3m, d3r, d4m, d4r)
                    kyr_m, kyr_r = lib.mr_mat_scale_iv_c(gyr_m, gyr_r, k2_f, k2_f)
                    kyi_m, kyi_r = lib.mr_mat_scale_iv_c(gyi_m, gyi_r, k2_f, k2_f)

                    c1r_m, c1r_r = lib.dgemm_mr(Tinv_m, ger_m, Tinv_r, ger_r)
                    c1i_m, c1i_r = lib.dgemm_mr(Tinv_m, gei_m, Tinv_r, gei_r)
                    a1m, a1r = lib.dgemm_mr(Tinv_m, kyr_m, Tinv_r, kyr_r)
                    b1m, b1r = lib.dgemm_mr(DTinv_m, gdr_m, DTinv_r, gdr_r)
                    c2r_m, c2r_r = lib.mr_mat_add_c(a1m, a1r, b1m, b1r)
                    a2m, a2r = lib.dgemm_mr(Tinv_m, kyi_m, Tinv_r, kyi_r)
                    b2m, b2r = lib.dgemm_mr(DTinv_m, gdi_m, DTinv_r, gdi_r)
                    c2i_m, c2i_r = lib.mr_mat_add_c(a2m, a2r, b2m, b2r)

                e1 = lib.quad_form_batch_ub(Qe_m, Qe_r, c1r_m, c1r_r, c1i_m, c1i_r)
                e2 = lib.quad_form_batch_ub(Qv_m, Qv_r, c2r_m, c2r_r, c2i_m, c2i_r)
                cap_row = cap_B_lo[pid] if adj == 0 else cap_Bs_lo[pid]
                dst_row = M_B_sq[pid] if adj == 0 else M_Bs_sq[pid]
                rc_acc = int(lib.lib.rump_channel_fartail_accum_orb_ub(
                    nc_orb, morb_f, delta_bess,
                    _as_f64_ptr(e1), _as_f64_ptr(e2), _as_f64_ptr(cap_row),
                    _as_i32_ptr(col_ids), _as_i32_ptr(c_to_corb), _as_f64_ptr(dst_row),
                ))
                require(rc_acc == 0, f"rump_channel_fartail_accum_orb_ub failed rc={rc_acc} at ({ak},{bk}) adj={adj}")

    M_B_hi = lib.sqrt_ub_array(M_B_sq)
    M_Bs_hi = lib.sqrt_ub_array(M_Bs_sq)
    d1_far = certify_nonneg_block_spec_norm(lib, M_B_hi)
    d2_far = certify_nonneg_block_spec_norm(lib, M_Bs_hi)
    dt_ft_core = time.perf_counter() - t_ft
    print(f"  [Step 6a Open-CPU 100% Core Far-Tail (ALL 5,075 x 2,356 x 2)] d1_far={d1_far:.6f}, d2_far={d2_far:.6f} ({dt_ft_core:.2f}s)", flush=True)

    # Step 6b: 100% Open-CPU SVD Far-Tail Frobenius Norms (ALL 256 A_c + ALL 256 W_ccol^T rows!)
    t_svd = time.perf_counter()

    Nx_f, Nz_f = 128, 128
    tw128_p = get_arb_fft_twiddles(128, +1)
    tw128_m = get_arb_fft_twiddles(128, -1)
    Sz_b = 41
    bf_phys_rm = np.zeros((12, Ny_cc, Nx_f, Nz_f), dtype=np.float64)
    bf_phys_rr = np.zeros_like(bf_phys_rm)
    bf_phys_im = np.zeros_like(bf_phys_rm)
    bf_phys_ir = np.zeros_like(bf_phys_rm)
    for lx in range(-20, 21):
        for lz in range(-20, 21):
            midx = (lx + 20) * Sz_b + (lz + 20)
            if not bf104_nz[midx]:
                continue
            ix, iz = lx % Nx_f, lz % Nz_f
            for fid in range(12):
                bf_phys_rm[fid, :, ix, iz] = bf104_rm[fid, midx, :]
                bf_phys_rr[fid, :, ix, iz] = bf104_rr[fid, midx, :]
                bf_phys_im[fid, :, ix, iz] = bf104_im[fid, midx, :]
                bf_phys_ir[fid, :, ix, iz] = bf104_ir[fid, midx, :]
    lib.fft2d_mr_batch(12 * Ny_cc, Nx_f, Nz_f, bf_phys_rm, bf_phys_rr, bf_phys_im, bf_phys_ir, tw128_p, tw128_p, 1.0)

    corb_modes = {}
    for j in range(n_c):
        corb_modes.setdefault((int(ikx_c[j]), int(ikz_c[j])), []).append(j)
    corb_items = [(k, np.array(v, dtype=np.int32)) for k, v in corb_modes.items()]

    def eval_svd_far_frob(S_K, tag):
        K_s = S_K.shape[0]
        # 1. Exact hardware C negation-under-FE_UPWARD captured energy lower bound per row!
        cap_rows_lo = np.zeros(K_s, dtype=np.float64)
        for B_mat, r_B in ((L_cc_B_mid, max_r_cc_B), (L_c_col_mid, max_r_ccol), (L_c_ext_mid, max_r_cext)):
            Cm, Cr, _, _ = lib.dgemm_exactA_scradB(S_K, B_mat, r_B=r_B, return_rad=True)
            lib.cap_rows_accum_lo(Cm, Cr, cap_rows_lo)

        # 2. Row L1 norms for Bessel truncation defect
        row_l1 = np.empty(K_s, dtype=np.float64)
        lib.lib.rump_row_l1_ub(_as_f64_ptr(S_K), K_s, n_c, _as_f64_ptr(row_l1))

        inv_128sq = 1.0 / (128.0 * 128.0)
        tot_rows_hi = np.zeros(K_s, dtype=np.float64)

        comb = {}
        for (kxj, kzj), idxs in corb_items:
            Sk_sub = np.ascontiguousarray(S_K[:, idxs])
            d_o = {}
            for nm in ("U", "V", "W", "DU", "DV", "DW"):
                rm, rr = lib.dgemm_mr(Sk_sub, p60_cc[f"{nm}_rm"][idxs], None, p60_cc[f"{nm}_rr"][idxs])
                im, ir = lib.dgemm_mr(Sk_sub, p60_cc[f"{nm}_im"][idxs], None, p60_cc[f"{nm}_ir"][idxs])
                d_o[nm] = (rm, rr, im, ir)
            comb[(kxj, kzj)] = d_o

        s_list = []
        for ak in range(52):
            for bk in range(36):
                morb_f = 1.0 if (ak == 0 and bk == 0) else (2.0 if (ak == 0 or bk == 0) else 4.0)
                k2 = (0.5625 * ak) ** 2 + (1.125 * bk) ** 2
                s_list.append((ak, bk, k2, morb_f))
        ix_s = np.array([k[0] % Nx_f for k in s_list], dtype=np.int32)
        iz_s = np.array([k[1] % Nz_f for k in s_list], dtype=np.int32)
        k2_to_cols = {}
        for col_i, (sx, sz, k2, morb_f) in enumerate(s_list):
            k2_to_cols.setdefault(k2, []).append((col_i, sx, sz, morb_f))

        t_sv_loc = time.perf_counter()
        for a in range(K_s):
            if (a + 1) % 64 == 0:
                el = time.perf_counter() - t_sv_loc
                eta = el * (K_s - a - 1) / (a + 1)
                print(f"    [SVD {tag} progress] {a+1}/{K_s} rows ({el:.1f}s elapsed, obs-ETA ~{eta:.1f}s)", flush=True)
            psi_rm = np.zeros((12, Ny_cc, Nx_f, Nz_f), dtype=np.float64)
            psi_rr = np.zeros_like(psi_rm)
            psi_im = np.zeros_like(psi_rm)
            psi_ir = np.zeros_like(psi_rm)
            for (kxj, kzj), d_o in comb.items():
                sv = 1.0 if ((kxj + kzj) % 2 == 0) else -1.0
                if kxj == 0 and kzj == 0:
                    orbs = [(0, 0, 1.0, 1.0, 0)]
                elif kxj == 0:
                    orbs = [(0, kzj, 1.0, 1.0, 0), (0, -kzj, 1.0, 1.0, 1)]
                elif kzj == 0:
                    orbs = [(kxj, 0, 1.0, 1.0, 0), (-kxj, 0, 1.0, 1.0, 1)]
                else:
                    orbs = [(kxj, kzj, 1.0, 1.0, 0), (kxj, -kzj, sv, -sv, 0), (-kxj, -kzj, 1.0, 1.0, 1), (-kxj, kzj, sv, -sv, 1)]
                for (sx, sz, su, sw, dc) in orbs:
                    ix, iz = sx % Nx_f, sz % Nz_f
                    sg_i = -1.0 if dc else 1.0
                    asx = alpha_f * sx; bsz = beta_f * sz
                    for ci, (nm, sc) in enumerate((("U", su), ("V", su), ("W", sw), ("DU", su), ("DV", su), ("DW", sw))):
                        rm_v, rr_v, im_v, ir_v = d_o[nm]
                        psi_rm[ci, :, ix, iz] = sc * rm_v[a]
                        psi_rr[ci, :, ix, iz] = rr_v[a]
                        psi_im[ci, :, ix, iz] = (sc * sg_i) * im_v[a]
                        psi_ir[ci, :, ix, iz] = ir_v[a]
                    for ci_base in range(3):
                        u_rm = psi_rm[ci_base, :, ix, iz]; u_rr = psi_rr[ci_base, :, ix, iz]
                        u_im = psi_im[ci_base, :, ix, iz]; u_ir = psi_ir[ci_base, :, ix, iz]
                        m1, r1 = lib.mr_mat_scale_iv_c(u_im, u_ir, -asx, -asx)
                        m2, r2 = lib.mr_mat_scale_iv_c(u_rm, u_rr,  asx,  asx)
                        psi_rm[6 + ci_base, :, ix, iz] = m1; psi_rr[6 + ci_base, :, ix, iz] = r1
                        psi_im[6 + ci_base, :, ix, iz] = m2; psi_ir[6 + ci_base, :, ix, iz] = r2
                        m3, r3 = lib.mr_mat_scale_iv_c(u_im, u_ir, -bsz, -bsz)
                        m4, r4 = lib.mr_mat_scale_iv_c(u_rm, u_rr,  bsz,  bsz)
                        psi_rm[9 + ci_base, :, ix, iz] = m3; psi_rr[9 + ci_base, :, ix, iz] = r3
                        psi_im[9 + ci_base, :, ix, iz] = m4; psi_ir[9 + ci_base, :, ix, iz] = r4

            lib.fft2d_mr_batch(12 * Ny_cc, Nx_f, Nz_f, psi_rm, psi_rr, psi_im, psi_ir, tw128_p, tw128_p, 1.0)

            f_rm = np.empty((3, Ny_cc, Nx_f, Nz_f), dtype=np.float64)
            f_rr = np.empty_like(f_rm)
            f_im = np.empty_like(f_rm)
            f_ir = np.empty_like(f_rm)
            lib.lib.rump_nagata_phys_adj_mr(
                Ny_cc * Nx_f * Nz_f, Re_f,
                _as_f64_ptr(bf_phys_rm), _as_f64_ptr(bf_phys_rr), _as_f64_ptr(bf_phys_im), _as_f64_ptr(bf_phys_ir),
                _as_f64_ptr(psi_rm), _as_f64_ptr(psi_rr), _as_f64_ptr(psi_im), _as_f64_ptr(psi_ir),
                _as_f64_ptr(f_rm), _as_f64_ptr(f_rr), _as_f64_ptr(f_im), _as_f64_ptr(f_ir),
            )

            lib.fft2d_mr_batch(3 * Ny_cc, Nx_f, Nz_f, f_rm, f_rr, f_im, f_ir, tw128_m, tw128_m, inv_128sq)

            gx_r_m = np.ascontiguousarray(f_rm[0, :, ix_s, iz_s].T)
            gx_r_r = np.ascontiguousarray(f_rr[0, :, ix_s, iz_s].T)
            gx_i_m = np.ascontiguousarray(f_im[0, :, ix_s, iz_s].T)
            gx_i_r = np.ascontiguousarray(f_ir[0, :, ix_s, iz_s].T)
            gy_r_m = np.ascontiguousarray(f_rm[1, :, ix_s, iz_s].T)
            gy_r_r = np.ascontiguousarray(f_rr[1, :, ix_s, iz_s].T)
            gy_i_m = np.ascontiguousarray(f_im[1, :, ix_s, iz_s].T)
            gy_i_r = np.ascontiguousarray(f_ir[1, :, ix_s, iz_s].T)
            gz_r_m = np.ascontiguousarray(f_rm[2, :, ix_s, iz_s].T)
            gz_r_r = np.ascontiguousarray(f_rr[2, :, ix_s, iz_s].T)
            gz_i_m = np.ascontiguousarray(f_im[2, :, ix_s, iz_s].T)
            gz_i_r = np.ascontiguousarray(f_ir[2, :, ix_s, iz_s].T)

            Txr_m, Txr_r = lib.dgemm_mr(Tinv_m, gx_r_m, Tinv_r, gx_r_r)
            Txi_m, Txi_r = lib.dgemm_mr(Tinv_m, gx_i_m, Tinv_r, gx_i_r)
            Tyr_m, Tyr_r = lib.dgemm_mr(Tinv_m, gy_r_m, Tinv_r, gy_r_r)
            Tyi_m, Tyi_r = lib.dgemm_mr(Tinv_m, gy_i_m, Tinv_r, gy_i_r)
            Tzr_m, Tzr_r = lib.dgemm_mr(Tinv_m, gz_r_m, Tinv_r, gz_r_r)
            Tzi_m, Tzi_r = lib.dgemm_mr(Tinv_m, gz_i_m, Tinv_r, gz_i_r)

            DTxr_m, DTxr_r = lib.dgemm_mr(DTinv_m, gx_r_m, DTinv_r, gx_r_r)
            DTxi_m, DTxi_r = lib.dgemm_mr(DTinv_m, gx_i_m, DTinv_r, gx_i_r)
            DTzr_m, DTzr_r = lib.dgemm_mr(DTinv_m, gz_r_m, DTinv_r, gz_r_r)
            DTzi_m, DTzi_r = lib.dgemm_mr(DTinv_m, gz_i_m, DTinv_r, gz_i_r)

            # Exact >=266-bit Arb orbit sum (zero Python RN sum, zero heuristic 1+1e-11 pad!)
            e_row_a = arb(0)
            for k2_val, items in k2_to_cols.items():
                if k2_val not in Q_ft_cache:
                    Q_ft_cache[k2_val] = build_Q00_Qe_Qv_rump(lib, P_ft, k2_val)
                Qe_m, Qe_r, Qv_m, Qv_r = Q_ft_cache[k2_val]
                cols = [x[0] for x in items]
                if k2_val == 0.0:
                    e1 = lib.quad_form_batch_ub(Qe_m, Qe_r, Txr_m[:, cols], Txr_r[:, cols], Txi_m[:, cols], Txi_r[:, cols])
                    e2 = lib.quad_form_batch_ub(Qv_m, Qv_r, Tzr_m[:, cols], Tzr_r[:, cols], Tzi_m[:, cols], Tzi_r[:, cols])
                    for j_it in range(len(cols)):
                        v1, v2 = float(e1[j_it]), float(e2[j_it])
                        require(math.isfinite(v1) and v1 >= 0.0 and math.isfinite(v2) and v2 >= 0.0,
                                f"Invalid SVD k2=0 energy: {v1}, {v2}")
                        e_row_a = e_row_a + arb(v1) + arb(v2)
                else:
                    ak_v = np.array([0.5625 * x[1] for x in items], dtype=np.float64)[None, :]
                    bk_v = np.array([1.125 * x[2] for x in items], dtype=np.float64)[None, :]
                    t1m, t1r = lib.mr_mat_scale_iv_c(Txi_m[:, cols], Txi_r[:, cols], -bk_v, -bk_v)
                    t2m, t2r = lib.mr_mat_scale_iv_c(Tzi_m[:, cols], Tzi_r[:, cols],  ak_v,  ak_v)
                    c1r_m, c1r_r = lib.mr_mat_add_c(t1m, t1r, t2m, t2r)
                    t3m, t3r = lib.mr_mat_scale_iv_c(Txr_m[:, cols], Txr_r[:, cols],  bk_v,  bk_v)
                    t4m, t4r = lib.mr_mat_scale_iv_c(Tzr_m[:, cols], Tzr_r[:, cols], -ak_v, -ak_v)
                    c1i_m, c1i_r = lib.mr_mat_add_c(t3m, t3r, t4m, t4r)
                    k1m, k1r = lib.mr_mat_scale_iv_c(Tyr_m[:, cols], Tyr_r[:, cols], k2_val, k2_val)
                    d1m, d1r = lib.mr_mat_scale_iv_c(DTxi_m[:, cols], DTxi_r[:, cols], -ak_v, -ak_v)
                    d2m, d2r = lib.mr_mat_scale_iv_c(DTzi_m[:, cols], DTzi_r[:, cols], -bk_v, -bk_v)
                    c2r_m, c2r_r = lib.mr_mat_add_c(k1m, k1r, d1m, d1r)
                    c2r_m, c2r_r = lib.mr_mat_add_c(c2r_m, c2r_r, d2m, d2r)
                    k2m, k2r = lib.mr_mat_scale_iv_c(Tyi_m[:, cols], Tyi_r[:, cols], k2_val, k2_val)
                    d3m, d3r = lib.mr_mat_scale_iv_c(DTxr_m[:, cols], DTxr_r[:, cols], ak_v, ak_v)
                    d4m, d4r = lib.mr_mat_scale_iv_c(DTzr_m[:, cols], DTzr_r[:, cols], bk_v, bk_v)
                    c2i_m, c2i_r = lib.mr_mat_add_c(k2m, k2r, d3m, d3r)
                    c2i_m, c2i_r = lib.mr_mat_add_c(c2i_m, c2i_r, d4m, d4r)
                    e1 = lib.quad_form_batch_ub(Qe_m, Qe_r, c1r_m, c1r_r, c1i_m, c1i_r)
                    e2 = lib.quad_form_batch_ub(Qv_m, Qv_r, c2r_m, c2r_r, c2i_m, c2i_r)
                    for j_it, item in enumerate(items):
                        v1, v2 = float(e1[j_it]), float(e2[j_it])
                        require(math.isfinite(v1) and v1 >= 0.0 and math.isfinite(v2) and v2 >= 0.0,
                                f"Invalid SVD energy at k2={k2_val}: {v1}, {v2}")
                        e_row_a = e_row_a + (arb(v1) + arb(v2)) * arb(float(item[3]))

            tot_a = (e_row_a.sqrt() + arb(float(row_l1[a])) * arb(delta_bess)) ** 2
            tot_rows_hi[a] = arb_to_f64_iv(tot_a)[1]

        rem_sq_a = arb(0)
        tot_sum_a = arb(0)
        cap_sum_a = arb(0)
        for a in range(K_s):
            t_a = arb(float(tot_rows_hi[a]))
            c_a = arb(float(cap_rows_lo[a]))
            tot_sum_a = tot_sum_a + t_a
            cap_sum_a = cap_sum_a + c_a
            diff = t_a - c_a
            require(bool(diff.upper() >= 0), f"SVD far-tail enclosure contradiction at row {a}: tot={t_a} < cap={c_a}")
            if bool(diff.upper() > 0):
                rem_sq_a = rem_sq_a + diff.upper()
        frob_far = arb_to_f64_iv(rem_sq_a.sqrt())[1]
        print(f"    [SVD Far-Tail {tag} (K={K_s})] tot={float(tot_sum_a.mid()):.6f} cap={float(cap_sum_a.mid()):.6f} frob_far={frob_far:.6f}", flush=True)
        return frob_far, float(tot_sum_a.upper()), float(cap_sum_a.lower())

    frob_SA_far, tot_V0_A, cap_V0_A = eval_svd_far_frob(svd_A["S_K"], "A_c")
    frob_SW_far, tot_V0_W, cap_V0_W = eval_svd_far_frob(svd_W["S_K"], "W_ccol")
    dt_svd = time.perf_counter() - t_svd

    # Step 7: Final >=266-bit FLINT/Arb Radii-Polynomial Theorem Assembly at settled r* = r_star_target!
    ctx.dps = 80
    Re_a = arb(140)
    d1_inf_a = (arb(d1_ext) ** 2 + arb(d1_far) ** 2).sqrt()
    d2_c_far_a = arb(svd_A["u_hi"]) * arb(frob_SA_far) + arb(svd_A["rem_hi"]) * arb(d2_far)
    d2_c_inf_a = (arb(d2_c_ext) ** 2 + d2_c_far_a ** 2).sqrt()
    d2_col_far_a = arb(svd_W["u_hi"]) * arb(frob_SW_far) + arb(svd_W["rem_hi"]) * arb(d2_far)
    d2_col_inf_a = (arb(d2_col_ext) ** 2 + d2_col_far_a ** 2).sqrt()

    tau_a = arb(tau)
    tau_cert_a = tau_a * (arb(1) - arb(eps_Ecc))
    q11 = tau_cert_a
    q22 = arb(mu_col_cert)
    q33 = alpha_inf_a
    q12 = arb(eps_Roff) / arb(2)
    q13 = (d1_inf_a + tau_a * d2_c_inf_a) / arb(2)
    q23 = d2_col_inf_a / arb(2)

    Q3_np = np.array([
        [float(q11.lower()), -float(q12.upper()), -float(q13.upper())],
        [-float(q12.upper()), float(q22.lower()), -float(q23.upper())],
        [-float(q13.upper()), -float(q23.upper()), float(q33.lower())],
    ])
    lam_est = float(np.linalg.eigvalsh(Q3_np)[0])
    lam_cand = lam_est * (1.0 - 1e-7)

    def q3_pd_arb(lv):
        l = arb(lv)
        a11, a22, a33 = q11 - l, q22 - l, q33 - l
        m1 = a11
        m2 = a11 * a22 - q12 * q12
        m3 = a11 * a22 * a33 - a11 * q23 * q23 - a22 * q13 * q13 - a33 * q12 * q12 - arb(2) * q12 * q13 * q23
        return bool(l > 0 and m1 > 0 and m2 > 0 and m3 > 0)

    while lam_cand > 0 and not q3_pd_arb(lam_cand):
        lam_cand *= 0.999
    q3_pd = q3_pd_arb(lam_cand)
    lam_Q3_lo = lam_cand if q3_pd else 0.0

    aw = tau_a * arb(norm_Ac_cert); bw = arb(norm_Wccol_cert)
    sw = aw * aw + bw * bw + arb(1)
    normW_a = ((sw + (sw * sw - arb(4) * aw * aw).sqrt()) / arb(2)).sqrt()
    normW_hi = arb_to_f64_iv(normW_a)[1]
    K0_a = normW_a / arb(lam_Q3_lo) if q3_pd else arb("inf")
    K0_hi = arb_to_f64_iv(K0_a)[1] if q3_pd else float("inf")

    C4_sq_a = arb(consts["C4_sq_hi"])
    eps_dL_a = arb(consts["eps_dL_hi"])
    Y0_a = K0_a * res_a
    Z1_a = K0_a * eps_dL_a
    Z2_a = K0_a * arb(2) * Re_a * C4_sq_a
    disc_a = (arb(1) - Z1_a) ** 2 - arb(4) * Y0_a * Z2_a

    certified = False
    r_minus = r_plus = r_star = r_star_auto = p_hi = contr_hi = strict_contr_hi = float("nan")
    r_minus_cert = r_plus_cert = p_r_minus_cert_hi = p_r_plus_cert_hi = float("nan")
    r_minus_cert_str = r_plus_cert_str = ""
    Y0_hi = arb_to_f64_iv(Y0_a)[1] if q3_pd else float("inf")
    Z1_hi = arb_to_f64_iv(Z1_a)[1] if q3_pd else float("inf")
    Z2_hi = arb_to_f64_iv(Z2_a)[1] if q3_pd else float("inf")
    disc_lo = arb_to_f64_iv(disc_a)[0] if q3_pd else float("-inf")

    def _round_sig_dec(val, sig, mode):
        d = Decimal.from_float(float(val))
        exp = abs(d).adjusted()
        q = Decimal("1").scaleb(exp - (sig - 1))
        return d.quantize(q, rounding=mode), q

    if q3_pd and bool(Z1_a < arb(1)) and bool(disc_a > arb(0)):
        r_m_a = (arb(1) - Z1_a - disc_a.sqrt()) / (arb(2) * Z2_a)
        r_p_a = (arb(1) - Z1_a + disc_a.sqrt()) / (arb(2) * Z2_a)
        r_minus = arb_to_f64_iv(r_m_a)[1]
        r_plus = arb_to_f64_iv(r_p_a)[0]
        r_star_auto = min(2.0 * r_minus, 0.5 * (r_minus + r_plus))
        r_star = float(r_star_target)
        rs_a = arb(r_star)
        p_a = Y0_a + (Z1_a - arb(1)) * rs_a + Z2_a * rs_a * rs_a
        c_a = Z1_a + Z2_a * rs_a
        c2_a = Z1_a + arb(2) * Z2_a * rs_a
        p_hi = arb_to_f64_iv(p_a)[1]
        contr_hi = arb_to_f64_iv(c_a)[1]
        strict_contr_hi = arb_to_f64_iv(c2_a)[1]

        # Explicitly certify strict interior endpoints [r_minus_cert, r_plus_cert] in 269-bit Arb
        # directly from the exported binary64 upper bounds (Y0_hi, Z1_hi, Z2_hi)!
        Y0_exp_a = arb(Y0_hi)
        Z1_exp_a = arb(Z1_hi)
        Z2_exp_a = arb(Z2_hi)

        def eval_p_exp_arb(rv_a):
            return Z2_exp_a * rv_a * rv_a - (arb(1) - Z1_exp_a) * rv_a + Y0_exp_a

        rm_dec, rm_step = _round_sig_dec(r_minus, 5, ROUND_CEILING)
        for _ in range(10):
            rm_str = f"{rm_dec:.4e}"
            rm_f = float(rm_str)
            p_rm_f_a = eval_p_exp_arb(arb(rm_f))
            p_rm_d_a = eval_p_exp_arb(arb(rm_str))
            if bool(p_rm_f_a < arb(0)) and bool(p_rm_d_a < arb(0)):
                break
            rm_dec += rm_step
        rp_dec, rp_step = _round_sig_dec(r_plus, 5, ROUND_FLOOR)
        for _ in range(10):
            rp_str = f"{rp_dec:.4e}"
            rp_f = float(rp_str)
            p_rp_f_a = eval_p_exp_arb(arb(rp_f))
            p_rp_d_a = eval_p_exp_arb(arb(rp_str))
            if bool(p_rp_f_a < arb(0)) and bool(p_rp_d_a < arb(0)):
                break
            rp_dec -= rp_step

        r_minus_cert_str = f"{rm_dec:.4e}"
        r_plus_cert_str = f"{rp_dec:.4e}"
        r_minus_cert = float(r_minus_cert_str)
        r_plus_cert = float(r_plus_cert_str)
        p_rm_cert_a = eval_p_exp_arb(arb(r_minus_cert))
        p_rp_cert_a = eval_p_exp_arb(arb(r_plus_cert))
        p_rm_dec_a = eval_p_exp_arb(arb(r_minus_cert_str))
        p_rp_dec_a = eval_p_exp_arb(arb(r_plus_cert_str))
        p_r_minus_cert_hi = max(arb_to_f64_iv(p_rm_cert_a)[1], arb_to_f64_iv(p_rm_dec_a)[1])
        p_r_plus_cert_hi = max(arb_to_f64_iv(p_rp_cert_a)[1], arb_to_f64_iv(p_rp_dec_a)[1])
        p_rs_exp_a = eval_p_exp_arb(rs_a)

        certified = bool(
            r_minus < r_minus_cert < r_star < r_plus_cert < r_plus
            and p_a < arb(0)
            and p_rs_exp_a < arb(0)
            and p_rm_cert_a < arb(0)
            and p_rp_cert_a < arb(0)
            and p_rm_dec_a < arb(0)
            and p_rp_dec_a < arb(0)
            and p_r_minus_cert_hi < 0.0
            and p_r_plus_cert_hi < 0.0
            and c_a < arb(1)
            and c2_a < arb(1)
            and (Z1_exp_a + Z2_exp_a * arb(r_plus_cert)) < arb(1)
        )

    # Non-laminar & strict-3D margins directly in >=266-bit Arb
    u_V_lo = float(consts["u_V_lo"]); dux_L2_lo = float(consts["dux_L2_lo"])
    G54 = arb_mat(54, 54)
    for gi in range(54):
        for gj in range(54):
            if (gi + gj) % 2 == 0:
                G54[gi, gj] = arb(1) / arb(1 - (gi + gj) ** 2) + arb(1) / arb(1 - (gi - gj) ** 2)

    def pair_eta_norm(kx_p, kz_p):
        cr = [arb(0)] * 54; ci = [arb(0)] * 54
        for n_i in range(a_eta.shape[2]):
            v = arb(float(a_eta[kx_p, kz_p, n_i]))
            if n_i % 2 == 0: cr[n_i] += v; cr[n_i + 2] -= v
            else: ci[n_i] += v; ci[n_i + 2] -= v
        vr = arb_mat(54, 1, cr); vi = arb_mat(54, 1, ci)
        return (arb(2) * ((vr.transpose() * G54 * vr)[0, 0] + (vi.transpose() * G54 * vi)[0, 0])).sqrt()

    n10 = float(pair_eta_norm(1, 0).lower()); n01 = float(pair_eta_norm(0, 1).lower())
    strict_3d_ok = bool(certified and n10 > 0.041992 and n01 > 0.402620 and n10 > r_star and n01 > r_star)
    non_lam_ok = bool(certified and u_V_lo > 1e5 * r_star)

    def hex_or_none(v):
        return float(v).hex() if math.isfinite(float(v)) else None

    src_bound_files = [
        "Makefile",
        "src/rump_blas_cap.c",
        "src/rump_blas_cap.h",
        "src/rump_blas_py.py",
        "src/nagata_prep_arb.py",
        "src/verify_nagata_open_cpu.py",
        "src/audit_core_g0.py",
    ]
    src_sha256 = {}
    for rel_sf in src_bound_files:
        abs_sf = os.path.join(ROOT, rel_sf)
        require(os.path.exists(abs_sf), f"Required verifier source missing for provenance binding: {rel_sf}")
        src_sha256[rel_sf] = sha256_file(abs_sf)

    total_wall = time.perf_counter() - t_all
    out = {
        "project_id": "nagata_Re140_open_cpu_cold_v2",
        "cold_from_source": True,
        "zero_closed_binaries": True,
        "zero_gpu_hints": True,
        "zero_python_asserts": True,
        "python_optimize_level": int(sys.flags.optimize),
        "arb_prec_bits": int(ctx.prec),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "workers": workers,
        "provenance": {
            "input_sol_npz": os.path.basename(sol_npz),
            "input_sol_sha256": sol_sha256,
            "librump_blas_cap_so_sha256": so_sha256,
            "src_sha256": src_sha256,
            "objdump_unguarded_fma": n_fma,
            "objdump_decoded_insns": decoded_insns,
            "fma_positive_control_caught": fma_pos_ctrl_caught,
            "ivt_verified_os_modes": int(tab["ivt_verified_os"]),
            "ivt_half_period_checked": int(tab["ivt_half_period_checked"]),
        },
        "pde": {
            "alpha": 0.5625, "beta": 1.125, "Re": 140.0,
            "n_c": n_c, "n_col": n_col, "n_ext": n_ext,
        },
        "coercivity": {
            "S_grid_cert": S_grid_cert,
            "sylvester_3x3_fail_count": syl_fails,
            "sylvester_min_m3_lo": min_m3_lo,
            "S_max_hi": S_max_hi,
            "alpha_col_lo": alpha_col_lo,
            "alpha_inf_lo": alpha_inf_lo,
            "tau": tau,
            "tau_cert": arb_to_f64_iv(tau_cert_a)[0],
            "eps_Ecc": eps_Ecc,
            "eps_Roff": eps_Roff,
            "mu_col_cert": mu_col_cert,
            "eps_chol_raw": eps_chol_raw,
            "P_rad_frob_hi": P_rad_frob,
            "D_off_err_frob_hi": D_off_err,
            "D_sym_err_frob_hi": D_sym_err,
            "D_diag_err_max_hi": D_diag_max_err,
            "max_r_cc": max_r_cc, "max_r_colc": max_r_colc, "max_r_extc": max_r_extc,
            "max_r_ccol": max_r_ccol, "max_r_cext": max_r_cext,
            "norm_Ac_cert": norm_Ac_cert,
            "norm_Wccol_cert": norm_Wccol_cert,
            "norm_W_hi": normW_hi,
            "d1_ext": d1_ext, "d1_far": d1_far, "d1_inf": arb_to_f64_iv(d1_inf_a)[1],
            "d2_c_ext": d2_c_ext, "d2_c_far": arb_to_f64_iv(d2_c_far_a)[1], "d2_c_inf": arb_to_f64_iv(d2_c_inf_a)[1],
            "d2_col_ext": d2_col_ext, "d2_col_far": arb_to_f64_iv(d2_col_far_a)[1], "d2_col_inf": arb_to_f64_iv(d2_col_inf_a)[1],
            "d2_far": d2_far,
            "frob_SA_far": frob_SA_far, "frob_SW_far": frob_SW_far,
            "norm_UAK": svd_A["u_hi"], "norm_Acrem": svd_A["rem_hi"], "remA_rad_f": svd_A["delta_frob_hi"],
            "norm_UWK": svd_W["u_hi"], "norm_Wrem": svd_W["rem_hi"], "remW_rad_f": svd_W["delta_frob_hi"],
            "tot_V0_A": tot_V0_A, "cap_V0_A": cap_V0_A, "tot_V0_W": tot_V0_W, "cap_V0_W": cap_V0_W,
            "lam_Q3_lo": lam_Q3_lo,
            "Q3_PD": q3_pd,
            "K0_hi": K0_hi,
        },
        "radii_polynomial": {
            "res_Vstar_hi": res_Vstar_hi,
            "eps_dL_hi": float(consts["eps_dL_hi"]),
            "C4_sq_hi": float(consts["C4_sq_hi"]),
            "Y0_hi": Y0_hi,
            "Z1_hi": Z1_hi,
            "Z2_hi": Z2_hi,
            "disc_lo": disc_lo,
            "r_minus": r_minus,
            "r_plus": r_plus,
            "r_minus_cert": r_minus_cert,
            "r_minus_cert_str": r_minus_cert_str,
            "r_plus_cert": r_plus_cert,
            "r_plus_cert_str": r_plus_cert_str,
            "p_r_minus_cert_hi": p_r_minus_cert_hi,
            "p_r_plus_cert_hi": p_r_plus_cert_hi,
            "r_star": r_star,
            "r_star_auto": r_star_auto,
            "p_hi": p_hi,
            "contraction_hi": contr_hi,
            "strict_contraction_hi": strict_contr_hi,
            "hex_floats": {
                "res_Vstar_hi": hex_or_none(res_Vstar_hi),
                "K0_hi": hex_or_none(K0_hi),
                "Y0_hi": hex_or_none(Y0_hi),
                "Z1_hi": hex_or_none(Z1_hi),
                "Z2_hi": hex_or_none(Z2_hi),
                "r_minus": hex_or_none(r_minus),
                "r_plus": hex_or_none(r_plus),
                "r_minus_cert": hex_or_none(r_minus_cert),
                "r_plus_cert": hex_or_none(r_plus_cert),
                "p_r_minus_cert_hi": hex_or_none(p_r_minus_cert_hi),
                "p_r_plus_cert_hi": hex_or_none(p_r_plus_cert_hi),
                "r_star": hex_or_none(r_star),
                "p_hi": hex_or_none(p_hi),
                "contraction_hi": hex_or_none(contr_hi),
                "strict_contraction_hi": hex_or_none(strict_contr_hi),
            },
            "u_V_lo": u_V_lo,
            "dux_L2_lo": dux_L2_lo,
            "pair_10_lo": n10,
            "pair_01_lo": n01,
            "non_laminar_ratio": u_V_lo / r_star if certified else 0.0,
            "non_laminar_ok": non_lam_ok,
            "strict_3d_ok": strict_3d_ok,
            "certified": bool(certified and non_lam_ok and strict_3d_ok),
        },
        "timings_s": {
            "cold_prep_arb_s": dt_prep,
            "residual_s": dt_res,
            "strain_2p1M_s": dt_str,
            "stokes_modes_arb_s": dt_modes,
            "jacobian_5blks_s": dt_jac,
            "dense_rump_blas_s": dt_la,
            "fartail_core_100pct_s": dt_ft_core,
            "fartail_svd_512_s": dt_svd,
            "total_wall_s": total_wall,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\n==> NAGATA 100% OPEN-CPU COLD VERDICT: CERTIFIED={out['radii_polynomial']['certified']} ({total_wall:.1f}s)", flush=True)
    print(f"    ||F||_V* <= {res_Vstar_hi:.6e} | lam_Q3 >= {lam_Q3_lo:.7f} | K0 <= {K0_hi:.6f}", flush=True)
    print(f"    Y0 <= {Y0_hi:.6e} ({hex_or_none(Y0_hi)}) | Z1 <= {Z1_hi:.8f} | Z2 <= {Z2_hi:.6e}", flush=True)
    print(f"    [r-_cert, r+_cert] = [{r_minus_cert_str}, {r_plus_cert_str}] (p(r-_cert) <= {p_r_minus_cert_hi:+.3e}, p(r+_cert) <= {p_r_plus_cert_hi:+.3e}) | r* = {r_star:.6e}", flush=True)
    print(f"    p(r*) <= {p_hi:+.6e} < 0 | Z1+Z2*r* <= {contr_hi:.6f} < 1 | Z1+2*Z2*r* <= {strict_contr_hi:.6f} < 1", flush=True)
    if not out["radii_polynomial"]["certified"]:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sol-npz", default=DEFAULT_SOL_NPZ, help="Raw Nagata Re=140 solution .npz")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "cold_replay_v2", "nagata_Re140_open_cpu_cold_v2_cert.json"))
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    ap.add_argument("--stop-after-step", type=int, default=0)
    ap.add_argument("--r-star", type=float, default=DEFAULT_R_STAR)
    ap.add_argument("--tau", type=float, default=DEFAULT_TAU)
    ap.add_argument("--s-grid-init", type=float, default=DEFAULT_S_GRID_INIT)
    args = ap.parse_args()
    run_nagata_full_open_cpu(
        args.sol_npz, args.out, workers=args.workers,
        stop_after_step=args.stop_after_step,
        r_star_target=args.r_star, tau=args.tau, s_grid_init=args.s_grid_init,
    )


if __name__ == "__main__":
    main()
