#!/usr/bin/env python3
"""
Independent >=266-bit CPU FLINT/Arb Far-Tail Verification (ZERO GPU Code!).

Independently verifies in >=266-bit python-flint Arb (ctx.dps = 80, 269 bits) from binary64 midpoints of stored
core enclosures (SVD records carry wider interval relative widths, e.g. 9.55e-10 at [0,7] and 7.46e-7 at [1,21];
relative-margin extrema are recorded for CPU energies > 1e-20) with ZERO GPU code:
  1. Theorem thm:stokes_comp_energy UPPER bounds Q_00_up, Q_e_up(k_perp), Q_v_up(k_perp)
     INCLUDING the complementary-energy residual terms:
       - (4/pi^2) ||r_0||^2                              (eq:Q00_bound)
       - (1 / (k_perp^2 + pi^2/4)) ||r_eta||^2           (eq:Qe_bound)
       - 2 ||r_1||^2 + 2 / (k_perp^2 + pi^2/4)^2 ||r_2||^2  (eq:Qv_bound)
     on ~10 sampled orbits per core mode (4 largest-GPU-remainder per side + 2 random nonzero per side + orbit 0),
     requiring strict GPU_hi >= E_cpu_up.upper().
  2. Independent CPU >=266-bit Arb recomputation of delta_bessel_V from raw Shen arrays and
     core Stokes eigenmodes (NEVER read from the GPU bundle!), requiring:
       - GPU_bess_hi >= ((sqrt(E_cpu_up) + delta_cpu)^2).upper()
       - GPU_rem_hi  >= (bess_up - cap_lo_cpu).upper() AND GPU_rem_hi >= 0 (NEVER skipped on visited orbits!).
  3. Strict "certainly <=" cap_sq_lb check across ALL (mode, orbit, direction) entries:
       - arb(g_lo) <= sums[kp].lower() (ZERO .upper() fallback!).
  4. From-scratch >=266-bit Arb recomputation of fixed-seed (from configs/verification_spec.json) samples of
     L_col_c (>=256), L_ext_c (>=256), L_c_col (64), L_c_ext (64), and L_cc_B (64) entries
     directly from Stokes eigenmodes on 193-node Clenshaw-Curtis quadrature, asserting
     strict GPU interval enclosure (0 violations).
  5. CPU re-derivation of b1_core_ids from configs/verification_spec.json's fixed seed (NEVER from the bundle!),
     asserting exact equality (with required reference parity check in full 5,075-mode mode; distributed 256-mode
     release bundle legitimately omits parity comparison).
  6. Theorem thm:stokes_comp_energy UPPER-bound verification at 2 sample points (midpoint + alternating corner)
     on 543 signed Fourier-mode SVD records across 512 rows (32 signed modes spanning 10 orbit IDs on A_c row 0
     plus 1 signed mode chosen by largest GPU energy on each of the other 511 rows; 1,086 evaluations),
     enforcing valid matrix labels {0 (A_c), 1 (W)} and exact per-row multiplicities.
"""
import argparse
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


def _require(cond, msg="Verification check failed"):
    if not cond:
        raise RuntimeError(msg)


def _reject_optimized():
    if sys.flags.optimize != 0:
        raise RuntimeError("Refusing to run verifier under Python -O/-OO optimization.")


PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(PAPER_DIR, "results")
sys.path.insert(0, os.path.join(PAPER_DIR, "src"))
from verify_arb_cpu_nagata import eval_single_stokes_mode_arb
from prep_exact_nagata_arb import (
    reconstruct_cheb_arb_from_shen,
    arb_cheb_diff_list,
    build_clenshaw_curtis_arb,
)

# Shared state populated once in parent (inherited copy-on-write on Linux fork; initialized per worker on macOS spawn)
_W = {}


def _mat_from_iv_mid(lo, hi):
    r, c = lo.shape
    m = arb_mat(r, c)
    half = arb(1) / arb(2)
    for i in range(r):
        for j in range(c):
            m[i, j] = (arb(float(lo[i, j])) + arb(float(hi[i, j]))) * half
    return m


def _mat_from_iv_ball(lo, hi):
    r, c = lo.shape
    m = arb_mat(r, c)
    for i in range(r):
        for j in range(c):
            m[i, j] = arb(float(lo[i, j])).union(arb(float(hi[i, j])))
    return m


def _build_exact_stokes_primitives_arb(M=100):
    """Build exact 266-bit Arb Chebyshev Gram, Shen S_D/S_C, and second-derivative matrices from scratch."""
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
        S_D[n, n] = arb(1)
        S_D[n + 2, n] = arb(-1)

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

    J_e = arb_mat(M + 3, M1)
    for i in range(M1):
        J_e[i, i] = arb(1)
    I_e = arb_mat(M + 3, M + 3)
    for i in range(M + 3):
        I_e[i, i] = arb(1)
    I_c = arb_mat(M + 5, M + 5)
    for i in range(M + 5):
        I_c[i, i] = arb(1)

    pi_half_sq = (arb.pi() / arb(2)) ** 2
    return {
        "M": M, "M1": M1,
        "G_c": G_c, "G_e": G_e, "G_e_top": G_e_top, "G_c_top": G_c_top,
        "S_D": S_D, "S_C": S_C, "D_ch": D_ch, "D2_e": D2_e, "D2_c": D2_c,
        "J_e": J_e, "I_e": I_e, "I_c": I_c, "pi_half_sq": pi_half_sq,
    }


def _build_exact_Q00_up_arb(P):
    """
    Exact Theorem thm:stokes_comp_energy (eq:Q00_bound) complementary-energy UPPER bound:
      Q_00_up = 2 Re<h, u~> - ||u~'||^2 + (4/pi^2) ||h + u~''||^2.
    """
    G_e, G_e_top, S_D, D2_e, J_e, pi_half_sq, M1 = (
        P["G_e"], P["G_e_top"], P["S_D"], P["D2_e"], P["J_e"], P["pi_half_sq"], P["M1"]
    )
    L0 = (-D2_e) * S_D
    A0 = S_D.transpose() * (G_e * L0)
    RHS0 = S_D.transpose() * G_e_top.transpose()
    B0 = A0.solve(RHS0)
    B0_mid = arb_mat([[arb(B0[i, j].mid()) for j in range(M1)] for i in range(M1)])
    U00 = S_D * B0_mid
    LU00 = L0 * B0_mid
    R00 = J_e - LU00
    T1 = G_e_top * U00
    Q00_up = T1 + T1.transpose() - U00.transpose() * (G_e * LU00) + (arb(1) / pi_half_sq) * (R00.transpose() * (G_e * R00))
    return Q00_up


def _build_exact_Qe_Qv_up_arb(k2_val, P):
    """
    Exact Theorem thm:stokes_comp_energy (eq:Qe_bound, eq:Qv_bound) complementary-energy UPPER bounds:
      Qe_up = (1/k^2) [ 2 Re<g_eta, eta~> - <L2 eta~, eta~> + (1/(k^2 + pi^2/4)) ||r_eta||^2 ]
      Qv_up = (1/k^2) [ 2 Re<g_v, v~> - ||L2 v~||^2 + 2 ||r_1||^2 + (2/(k^2 + pi^2/4)^2) ||r_2||^2 ]
    Using exact midpoint trial matrices (B_e_mid, B_v_mid, B_psi_mid) so EVERY term is an
    266-bit Arb upper bound (from binary64 enclosure midpoints) on the continuous 1D Stokes energy.
    """
    k2 = arb(k2_val)
    inv_k2 = arb(1) / k2
    M, M1 = P["M"], P["M1"]
    G_e, G_c, G_e_top, G_c_top = P["G_e"], P["G_c"], P["G_e_top"], P["G_c_top"]
    S_D, S_C, D2_e, D2_c = P["S_D"], P["S_C"], P["D2_e"], P["D2_c"]
    J_e, I_e, I_c, pi_half_sq = P["J_e"], P["I_e"], P["I_c"], P["pi_half_sq"]

    # 1. Squire Q_e_up (eq:Qe_bound)
    P_op = -D2_e + I_e * k2
    Le = P_op * S_D
    Ae = S_D.transpose() * (G_e * Le)
    RHS_e = S_D.transpose() * G_e_top.transpose()
    Be = Ae.solve(RHS_e)
    Be_mid = arb_mat([[arb(Be[i, j].mid()) for j in range(M1)] for i in range(M1)])
    Ue = S_D * Be_mid
    LUe = Le * Be_mid
    Re_m = J_e - LUe
    T1 = G_e_top * Ue
    Qe_up = (
        T1 + T1.transpose()
        - Ue.transpose() * (G_e * LUe)
        + (arb(1) / (k2 + pi_half_sq)) * (Re_m.transpose() * (G_e * Re_m))
    ) * inv_k2

    # 2. Orr-Sommerfeld Q_v_up (eq:Qv_bound)
    L2c = (-D2_c + I_c * k2) * S_C
    Av = L2c.transpose() * (G_c * L2c)
    RHS_v = S_C.transpose() * G_c_top.transpose()
    Bv = Av.solve(RHS_v)
    Bv_mid = arb_mat([[arb(Bv[i, j].mid()) for j in range(M1)] for i in range(M1)])

    w_r2 = arb(1) / ((k2 + pi_half_sq) ** 2)
    W_psi = G_e + (P_op.transpose() * (G_e * P_op)) * w_r2
    L2_top = arb_mat([[L2c[i, j] for j in range(M1)] for i in range(M + 3)])
    rhs_psi = G_e * (L2_top * Bv_mid) + (P_op.transpose() * (G_e * J_e)) * w_r2
    Bpsi = W_psi.solve(rhs_psi)
    Bpsi_mid = arb_mat([[arb(Bpsi[i, j].mid()) for j in range(M1)] for i in range(M + 3)])

    Uv = S_C * Bv_mid
    L2Uv = L2c * Bv_mid
    R1 = arb_mat(M + 5, M1)
    for i in range(M + 5):
        for j in range(M1):
            R1[i, j] = L2Uv[i, j] - (Bpsi_mid[i, j] if i < M + 3 else arb(0))
    R2 = J_e - P_op * Bpsi_mid
    V1 = G_c_top * Uv
    Qv_up = (
        V1 + V1.transpose()
        - L2Uv.transpose() * (G_c * L2Uv)
        + arb(2) * (R1.transpose() * (G_c * R1))
        + (arb(2) * w_r2) * (R2.transpose() * (G_e * R2))
    ) * inv_k2

    return Qe_up, Qv_up


def compute_delta_bessel_V_cpu_arb(shen, tab):
    """
    Independently recompute delta_bessel_V in 266-bit CPU FLINT/Arb directly from the raw Shen
    coefficients of u_0 (nagata_Re140_exact_shen.npz) and exact core Stokes eigenmode envelopes
    (arb_exact_tables_and_modes.npz) for the P_60 Chebyshev projection (NEVER read from GPU bundle!).
    """
    ctx.dps = 80
    alpha_a = arb(9) / arb(16)
    beta_a = arb(9) / arb(8)
    Re_a = arb(140)
    p2_a = arb(2) / arb.pi()
    R_c_a = arb(35) / arb(2)

    u0_d, v0_d, w0_d = reconstruct_cheb_arb_from_shen(
        shen["a_U0"], shen["a_eta"], shen["a_v"], 20, 20, 39, 37
    )

    def wiener_norm(d_map, add_T1_00=0, add_T0_00=0):
        s = arb(0)
        keys = set(d_map.keys()) | {(0, 0)}
        for k in keys:
            lst = d_map.get(k, [acb(0)] * 54)
            for n, c in enumerate(lst):
                cv = c
                if k == (0, 0) and n == 1 and add_T1_00 != 0:
                    cv = cv + acb(arb(add_T1_00))
                if k == (0, 0) and n == 0 and add_T0_00 != 0:
                    cv = cv + acb(arb(add_T0_00))
                if cv != 0:
                    s = s + abs(cv)
        return s

    def build_grad(ud, vd, wd):
        out = {"u": ({}, {}, {}), "v": ({}, {}, {}), "w": ({}, {}, {})}
        for name, d_map in (("u", ud), ("v", vd), ("w", wd)):
            gx, gy, gz = out[name]
            for (ikx, ikz), lst in d_map.items():
                iak = acb(arb(0), alpha_a * arb(ikx))
                ibk = acb(arb(0), beta_a * arb(ikz))
                gx[(ikx, ikz)] = [iak * z for z in lst]
                gy[(ikx, ikz)] = arb_cheb_diff_list(lst)
                gz[(ikx, ikz)] = [ibk * z for z in lst]
        return out

    g_u0 = build_grad(u0_d, v0_d, w0_d)
    # Total base field U_0 = (y + u0, v0, w0) -> add T_1(y) to u0 and T_0(y) to du0/dy!
    U0_inf = (
        wiener_norm(u0_d, add_T1_00=1) ** 2
        + wiener_norm(v0_d) ** 2
        + wiener_norm(w0_d) ** 2
    ).sqrt()
    gU0_inf = (
        wiener_norm(g_u0["u"][0]) ** 2
        + wiener_norm(g_u0["u"][1], add_T0_00=1) ** 2
        + wiener_norm(g_u0["u"][2]) ** 2
        + wiener_norm(g_u0["v"][0]) ** 2
        + wiener_norm(g_u0["v"][1]) ** 2
        + wiener_norm(g_u0["v"][2]) ** 2
        + wiener_norm(g_u0["w"][0]) ** 2
        + wiener_norm(g_u0["w"][1]) ** 2
        + wiener_norm(g_u0["w"][2]) ** 2
    ).sqrt()

    # Exact core mode envelope across all n_c = 5,075 core modes
    n_c = int(tab["n_c"])
    mv_c = arb(0)
    mg_c = arb(0)
    for m in range(n_c):
        kind = int(tab["kind"][m])
        A_a = arb(float(tab["A_lo"][m])).union(arb(float(tab["A_hi"][m])))
        k_a = arb(float(tab["k_lo"][m])).union(arb(float(tab["k_hi"][m])))
        mu_a = arb(float(tab["mu_lo"][m])).union(arb(float(tab["mu_hi"][m])))
        td_a = arb(float(tab["td_lo"][m])).union(arb(float(tab["td_hi"][m])))
        hd_a = arb(float(tab["hd_lo"][m])).union(arb(float(tab["hd_hi"][m])))
        if kind == 0:
            val_b = A_a
            grad_b = arb(1)
        elif kind == 1:
            val_b = A_a / k_a
            grad_b = (A_a / k_a) * (k_a * k_a + mu_a * mu_a).sqrt()
        else:
            inv_td = arb(1) / abs(td_a)
            ch_fac = arb(2) / abs(hd_a)
            v0_b = A_a * (inv_td + ch_fac)
            v1_b = A_a * (mu_a * inv_td + k_a * ch_fac)
            v2_b = A_a * (mu_a * mu_a * inv_td + k_a * k_a * ch_fac)
            val_b = (v0_b ** 2 + (v1_b / k_a) ** 2).sqrt()
            grad_b = (k_a ** 2 * v0_b ** 2 + arb(2) * v1_b ** 2 + (v2_b / k_a) ** 2).sqrt()
        if bool(val_b.upper() > mv_c.upper()):
            mv_c = arb(val_b.upper())
        if bool(grad_b.upper() > mg_c.upper()):
            mg_c = arb(grad_b.upper())

    # Exact Lemma lem:bessel_tail Jacobi-Anger prefactor: 4 / (1 - exp(-2*alpha)) (= 5.92285... < 6)
    c_ja = arb(4) / (arb(1) - (-arb(2) * alpha_a).exp())
    half_z = R_c_a / arb(2)
    tail_sum_0 = arb(0)
    fact_n = arb(math.factorial(61))
    for n in range(61, 130):
        tail_sum_0 = tail_sum_0 + c_ja * (half_z ** n) / fact_n
        fact_n = fact_n * arb(n + 1)
    q_rem = half_z / arb(120)
    rem_0 = c_ja * (half_z ** 130) / fact_n / (arb(1) - q_rem)
    tail_sum_0 = tail_sum_0 + rem_0

    eps_bessel_L2_a = arb(4) * mv_c * tail_sum_0
    eps_bessel_grad_a = arb(4) * (R_c_a * mv_c + mg_c) * tail_sum_0
    delta_bessel_V_a = p2_a * Re_a * (U0_inf * eps_bessel_grad_a + gU0_inf * eps_bessel_L2_a)
    return delta_bessel_V_a


def _quad_form_arb(Q, cr, ci):
    return (cr.transpose() * (Q * cr))[0, 0] + (ci.transpose() * (Q * ci))[0, 0]


def _precompute_Q_worker(pid):
    ctx.dps = 80
    P = _W["P"]
    if pid == 0:
        Q00 = _build_exact_Q00_up_arb(P)
        return pid, Q00, Q00
    ak, bk = _W["kp_list"][pid]
    alpha_a = arb(9) / arb(16)
    beta_a = arb(9) / arb(8)
    k2 = (alpha_a * arb(ak)) ** 2 + (beta_a * arb(bk)) ** 2
    Qe, Qv = _build_exact_Qe_Qv_up_arb(k2, P)
    return pid, Qe, Qv


def _get_Q(pid):
    cache = _W["Q_cache"]
    if pid in cache:
        return cache[pid]
    _, Q1, Q2 = _precompute_Q_worker(pid)
    cache[pid] = (Q1, Q2)
    return Q1, Q2


def _load_npz_dict(path):
    """Load all arrays eagerly into a plain dict so forked Linux workers never race on a shared ZipFile FD."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _init_shared_state(tab_path, bundle_path, delta_cpu_a, core_sample_seed):
    ctx.dps = 80
    tab = _load_npz_dict(tab_path)
    bun = _load_npz_dict(bundle_path)
    M = int(tab["M"])
    M1 = int(tab["M1"])
    Ny_cc = int(tab["Ny_cc"])
    P = _build_exact_stokes_primitives_arb(M)

    T_inv = _mat_from_iv_mid(tab["T_inv_lo"], tab["T_inv_hi"])
    DT_inv = _mat_from_iv_mid(tab["DT_inv_lo"], tab["DT_inv_hi"])
    V60 = _mat_from_iv_mid(tab["V60_lo"], tab["V60_hi"])
    Tinv60 = _mat_from_iv_mid(tab["T_inv_lo"][:61, :], tab["T_inv_hi"][:61, :])
    P60_op = V60 * Tinv60
    ycc_a = [arb(float(tab["ycc104_lo"][q])).union(arb(float(tab["ycc104_hi"][q]))) for q in range(Ny_cc)]

    bf_rm = 0.5 * (tab["bf104_rlo"] + tab["bf104_rhi"])
    bf_im = 0.5 * (tab["bf104_ilo"] + tab["bf104_ihi"])
    bf_nz = tab["bf104_nz"]

    kp_list = [(ak, bk) for ak in range(62) for bk in range(38)]
    Q00_up = _build_exact_Q00_up_arb(P)

    _W.clear()
    _W.update({
        "tab": tab,
        "bun": bun,
        "P": P,
        "M": M,
        "M1": M1,
        "Ny_cc": Ny_cc,
        "T_inv": T_inv,
        "DT_inv": DT_inv,
        "P60_op": P60_op,
        "ycc_a": ycc_a,
        "Q_cache": {0: (Q00_up, Q00_up)},
        "bf_rm": bf_rm,
        "bf_im": bf_im,
        "bf_nz": bf_nz,
        "kp_list": kp_list,
        "delta_cpu_a": delta_cpu_a,
        "core_sample_seed": int(core_sample_seed),
    })


def _init_spawn_worker(tab_path, bundle_path, delta_cpu_str, core_sample_seed):
    ctx.dps = 80
    delta_cpu_a = arb(delta_cpu_str)
    _init_shared_state(tab_path, bundle_path, delta_cpu_a, core_sample_seed)


def _verify_one_core_mode(pos):
    """
    Independently verify core mode cid = b1_core_ids[pos] in 266-bit CPU FLINT/Arb:
      - Exact Theorem thm:stokes_comp_energy UPPER bound E_cpu_up (including residual terms!)
      - Strict GPU_raw_hi >= E_cpu_up.upper()
      - CPU-recomputed delta_bessel_V -> strict GPU_bess_hi >= ((sqrt(E_cpu_up) + delta_cpu)^2).upper()
      - Strict cap_sq_lb across ALL 2,356 x 2 orbits: arb(g_lo) <= sums[kp].lower() (ZERO .upper() fallback!)
      - NEVER-skipped GPU_rem_hi >= (bess_up - cap_lo_cpu).upper() AND GPU_rem_hi >= 0.0!
    """
    ctx.dps = 80
    tab = _W["tab"]
    bun = _W["bun"]
    Ny_cc = _W["Ny_cc"]
    T_inv = _W["T_inv"]
    DT_inv = _W["DT_inv"]
    P60_op = _W["P60_op"]
    bf_rm = _W["bf_rm"]
    bf_im = _W["bf_im"]
    bf_nz = _W["bf_nz"]
    delta_cpu_a = _W["delta_cpu_a"]
    core_seed = _W["core_sample_seed"]

    alpha_a = arb(9) / arb(16)
    beta_a = arb(9) / arb(8)
    Re_a = arb(140)

    cid = int(bun["b1_core_ids"][pos])
    ikx = int(tab["ikx"][cid])
    ikz = int(tab["ikz"][cid])
    Kx_b, Kz_b = 20, 20
    Sz = 2 * Kz_b + 1

    # 1. Exact 266-bit Arb evaluation of Stokes eigenmode cid on ycc104, then project to deg<=60
    U, V, W, DU, DV, DW = eval_single_stokes_mode_arb(tab, cid, _W["ycc_a"])

    def proj60(vec):
        vr = arb_mat(Ny_cc, 1, [arb(z.real.mid()) for z in vec])
        vi = arb_mat(Ny_cc, 1, [arb(z.imag.mid()) for z in vec])
        pr = P60_op * vr
        pi = P60_op * vi
        return [acb(pr[q, 0], pi[q, 0]) for q in range(Ny_cc)]

    pU, pV, pW = proj60(U), proj60(V), proj60(W)
    pDU, pDV, pDW = proj60(DU), proj60(DV), proj60(DW)

    s_sgn = 1 if ((ikx + ikz) % 2 == 0) else -1
    if ikx == 0 and ikz == 0:
        orbs = [(0, 0, 1, 1, 0)]
    elif ikx == 0:
        orbs = [(0, ikz, 1, 1, 0), (0, -ikz, 1, 1, 1)]
    elif ikz == 0:
        orbs = [(ikx, 0, 1, 1, 0), (-ikx, 0, 1, 1, 1)]
    else:
        orbs = [
            (ikx, ikz, 1, 1, 0),
            (ikx, -ikz, s_sgn, -s_sgn, 0),
            (-ikx, -ikz, 1, 1, 1),
            (-ikx, ikz, s_sgn, -s_sgn, 1),
        ]

    orb_fields = []
    for sx, sz, su, sw, cj in orbs:
        asx = alpha_a * arb(sx)
        bsz = beta_a * arb(sz)
        su_a = arb(su)
        sw_a = arb(sw)

        def tr(arr, sc):
            return [acb(sc * z.real, (-sc if cj else sc) * z.imag) for z in arr]

        uj, vj, wj = tr(pU, su_a), tr(pV, su_a), tr(pW, sw_a)
        duj, dvj, dwj = tr(pDU, su_a), tr(pDV, su_a), tr(pDW, sw_a)
        uxj = [acb(-asx * z.imag, asx * z.real) for z in uj]
        vxj = [acb(-asx * z.imag, asx * z.real) for z in vj]
        wxj = [acb(-asx * z.imag, asx * z.real) for z in wj]
        uzj = [acb(-bsz * z.imag, bsz * z.real) for z in uj]
        vzj = [acb(-bsz * z.imag, bsz * z.real) for z in vj]
        wzj = [acb(-bsz * z.imag, bsz * z.real) for z in wj]
        orb_fields.append((sx, sz, uj, vj, wj, duj, dvj, dwj, uxj, vxj, wxj, uzj, vzj, wzj))

    # 2. Strict "certainly <=" cap_sq_lb verification across ALL 2,356 orbits (direct & adjoint)!
    N_kp = 62 * 38
    kpid_c = bun["kpid_c"]
    kpid_col = bun["kpid_col"]
    kpid_ext = bun["kpid_ext"]

    def check_cap_side(L_c_vec, r_c, L_col_vec, r_col, L_ext_vec, r_ext, gpu_cap_vec):
        sums = [arb(0) for _ in range(N_kp)]
        for vec, r_sc, kpids in (
            (L_c_vec, r_c, kpid_c),
            (L_col_vec, r_col, kpid_col),
            (L_ext_vec, r_ext, kpid_ext),
        ):
            m_pos = np.abs(vec) > r_sc
            idxs = np.nonzero(m_pos)[0]
            r_a = arb(float(r_sc))
            for idx in idxs:
                d = abs(arb(float(vec[idx]))) - r_a
                if bool(d > 0):
                    kp = int(kpids[idx])
                    sums[kp] = sums[kp] + d * d
        v_cnt = 0
        for kp in range(N_kp):
            g_lo = float(gpu_cap_vec[kp])
            # STRICT "certainly <=" check: arb(g_lo) <= sums[kp].lower() (NO .upper() fallback!)
            if not bool(arb(g_lo) <= sums[kp].lower()):
                v_cnt += 1
        return v_cnt, sums

    v_cap_B, arb_cap_B = check_cap_side(
        bun["L_cc_B_cols"][:, pos], float(bun["max_r_cc_B"]),
        bun["L_col_c_cols"][:, pos], float(bun["max_r_colc"]),
        bun["L_ext_c_cols"][:, pos], float(bun["max_r_extc"]),
        bun["b1_cap_B_lo"][pos],
    )
    v_cap_Bs, arb_cap_Bs = check_cap_side(
        bun["L_cc_B_rows"][pos, :], float(bun["max_r_cc_B"]),
        bun["L_c_col_rows"][pos, :], float(bun["max_r_ccol"]),
        bun["L_c_ext_rows"][pos, :], float(bun["max_r_cext"]),
        bun["b1_cap_Bs_lo"][pos],
    )
    cap_viols = v_cap_B + v_cap_Bs
    cap_checked = 2 * N_kp

    # 3. Select dominant + random orbits for exact Theorem thm:stokes_comp_energy UPPER bound check
    gpu_tot_B_raw = bun["b1_tot_B_raw"][pos]
    gpu_tot_B_bess = bun["b1_tot_B_bess"][pos]
    gpu_rem_B = bun["b1_rem_B"][pos]
    gpu_tot_Bs_raw = bun["b1_tot_Bs_raw"][pos]
    gpu_tot_Bs_bess = bun["b1_tot_Bs_bess"][pos]
    gpu_rem_Bs = bun["b1_rem_Bs"][pos]

    nz_B = np.nonzero(gpu_tot_B_raw > 0.0)[0]
    nz_Bs = np.nonzero(gpu_tot_Bs_raw > 0.0)[0]
    top_B = list(np.argsort(-gpu_rem_B)[:4])
    top_Bs = list(np.argsort(-gpu_rem_Bs)[:4])
    rng_m = np.random.default_rng(core_seed + cid * 97)
    extra = []
    if len(nz_B) > 0:
        extra.extend([int(x) for x in rng_m.choice(nz_B, size=min(2, len(nz_B)), replace=False)])
    if len(nz_Bs) > 0:
        extra.extend([int(x) for x in rng_m.choice(nz_Bs, size=min(2, len(nz_Bs)), replace=False)])
    sel_pids = sorted(set([int(x) for x in top_B + top_Bs + extra] + ([0] if (0 in nz_B or 0 in nz_Bs) else [])))

    stokes_raw_viols = 0
    bess_viols = 0
    rem_viols = 0
    orbits_checked = 0
    max_rel_margin_raw = -1e99
    min_rel_margin_raw = 1e99
    max_abs_margin_raw = -1e99
    min_abs_margin_raw = 1e99

    for pid in sel_pids:
        ak_p, bk_p = _W["kp_list"][pid]
        if ak_p == 0 and bk_p == 0:
            signed_modes = [(0, 0)]
        elif ak_p == 0:
            signed_modes = [(0, bk_p), (0, -bk_p)]
        elif bk_p == 0:
            signed_modes = [(ak_p, 0), (-ak_p, 0)]
        else:
            signed_modes = [(ak_p, bk_p), (ak_p, -bk_p), (-ak_p, bk_p), (-ak_p, -bk_p)]

        Q1_up, Q2_up = _get_Q(pid)

        for mode_adj in (0, 1):
            E_cpu_up = arb(0)
            for kxi, kzi in signed_modes:
                hits = []
                for of in orb_fields:
                    sx, sz = of[0], of[1]
                    lx, lz = kxi - sx, kzi - sz
                    if abs(lx) <= Kx_b and abs(lz) <= Kz_b:
                        midx = (lx + Kx_b) * Sz + (lz + Kz_b)
                        if bf_nz[midx]:
                            hits.append((midx, of))
                if not hits:
                    continue

                gx_r = [arb(0)] * Ny_cc
                gx_i = [arb(0)] * Ny_cc
                gy_r = [arb(0)] * Ny_cc
                gy_i = [arb(0)] * Ny_cc
                gz_r = [arb(0)] * Ny_cc
                gz_i = [arb(0)] * Ny_cc

                for midx, of in hits:
                    _, _, uj, vj, wj, duj, dvj, dwj, uxj, vxj, wxj, uzj, vzj, wzj = of
                    for q in range(Ny_cc):
                        bf = [acb(arb(float(bf_rm[K, midx, q])), arb(float(bf_im[K, midx, q]))) for K in range(12)]
                        bUx, bv0, bw0, bux, bUy, buz, bvx, bvy, bvz, bwx, bwy, bwz = bf
                        if mode_adj == 0:
                            fx = bUx * uxj[q] + bv0 * duj[q] + bw0 * uzj[q] + bux * uj[q] + bUy * vj[q] + buz * wj[q]
                            fy = bUx * vxj[q] + bv0 * dvj[q] + bw0 * vzj[q] + bvx * uj[q] + bvy * vj[q] + bvz * wj[q]
                            fz = bUx * wxj[q] + bv0 * dwj[q] + bw0 * wzj[q] + bwx * uj[q] + bwy * vj[q] + bwz * wj[q]
                        else:
                            adv_x = bUx * uxj[q] + bv0 * duj[q] + bw0 * uzj[q]
                            adv_y = bUx * vxj[q] + bv0 * dvj[q] + bw0 * vzj[q]
                            adv_z = bUx * wxj[q] + bv0 * dwj[q] + bw0 * wzj[q]
                            fx = -adv_x + bux * uj[q] + bvx * vj[q] + bwx * wj[q]
                            fy = -adv_y + bUy * uj[q] + bvy * vj[q] + bwy * wj[q]
                            fz = -adv_z + buz * uj[q] + bvz * vj[q] + bwz * wj[q]
                        gx_r[q] += fx.real
                        gx_i[q] += fx.imag
                        gy_r[q] += fy.real
                        gy_i[q] += fy.imag
                        gz_r[q] += fz.real
                        gz_i[q] += fz.imag

                gx_r = [Re_a * x for x in gx_r]
                gx_i = [Re_a * x for x in gx_i]
                gy_r = [Re_a * x for x in gy_r]
                gy_i = [Re_a * x for x in gy_i]
                gz_r = [Re_a * x for x in gz_r]
                gz_i = [Re_a * x for x in gz_i]

                if kxi == 0 and kzi == 0:
                    c1r = T_inv * arb_mat(Ny_cc, 1, gx_r)
                    c1i = T_inv * arb_mat(Ny_cc, 1, gx_i)
                    c2r = T_inv * arb_mat(Ny_cc, 1, gz_r)
                    c2i = T_inv * arb_mat(Ny_cc, 1, gz_i)
                else:
                    ak = alpha_a * arb(kxi)
                    bk = beta_a * arb(kzi)
                    k2_ex = ak * ak + bk * bk
                    ge_r = [-bk * gx_i[q] + ak * gz_i[q] for q in range(Ny_cc)]
                    ge_i = [bk * gx_r[q] - ak * gz_r[q] for q in range(Ny_cc)]
                    gd_r = [-ak * gx_i[q] - bk * gz_i[q] for q in range(Ny_cc)]
                    gd_i = [ak * gx_r[q] + bk * gz_r[q] for q in range(Ny_cc)]
                    c1r = T_inv * arb_mat(Ny_cc, 1, ge_r)
                    c1i = T_inv * arb_mat(Ny_cc, 1, ge_i)
                    c2r = T_inv * arb_mat(Ny_cc, 1, [k2_ex * y for y in gy_r]) + DT_inv * arb_mat(Ny_cc, 1, gd_r)
                    c2i = T_inv * arb_mat(Ny_cc, 1, [k2_ex * y for y in gy_i]) + DT_inv * arb_mat(Ny_cc, 1, gd_i)

                e_mode = _quad_form_arb(Q1_up, c1r, c1i) + _quad_form_arb(Q2_up, c2r, c2i)
                E_cpu_up = E_cpu_up + e_mode

            g_raw = float(gpu_tot_B_raw[pid] if mode_adj == 0 else gpu_tot_Bs_raw[pid])
            g_bess = float(gpu_tot_B_bess[pid] if mode_adj == 0 else gpu_tot_Bs_bess[pid])
            g_rem = float(gpu_rem_B[pid] if mode_adj == 0 else gpu_rem_Bs[pid])
            cap_lo_cpu = arb(arb_cap_B[pid].lower() if mode_adj == 0 else arb_cap_Bs[pid].lower())

            # 1. Exact two-sided UPPER bound check: GPU_hi >= E_cpu_up.upper()
            e_up_f = float(E_cpu_up.upper())
            if not bool(arb(g_raw) >= E_cpu_up.upper()):
                stokes_raw_viols += 1
            elif e_up_f > 1e-20:
                abs_m = g_raw - e_up_f
                rel_m = abs_m / e_up_f
                if rel_m > max_rel_margin_raw:
                    max_rel_margin_raw = rel_m
                if rel_m < min_rel_margin_raw:
                    min_rel_margin_raw = rel_m
                if abs_m > max_abs_margin_raw:
                    max_abs_margin_raw = abs_m
                if abs_m < min_abs_margin_raw:
                    min_abs_margin_raw = abs_m

            # 2. Bessel tail using CPU-recomputed delta_cpu_a: GPU_bess_hi >= ((sqrt(E_cpu_up) + delta_cpu)^2).upper()
            # Guard zero-straddling Arb intervals by taking the upper endpoint before sqrt.
            e_up_pos = E_cpu_up.upper()
            sq_up = e_up_pos.sqrt() if bool(e_up_pos > 0) else arb(0)
            bess_up = (sq_up + delta_cpu_a) ** 2
            if not bool(arb(g_bess) >= bess_up.upper()):
                bess_viols += 1

            # 3. Final remainder: GPU_rem_hi >= (bess_up - cap_lo_cpu).upper() AND >= 0.0, NEVER skipped!
            rem_up = bess_up - cap_lo_cpu
            if not (g_rem >= 0.0 and bool(arb(g_rem) >= rem_up.upper())):
                rem_viols += 1

            orbits_checked += 1

    return {
        "pos": pos,
        "cid": cid,
        "orbits_checked": orbits_checked,
        "stokes_raw_viols": stokes_raw_viols,
        "bess_viols": bess_viols,
        "cap_checked": cap_checked,
        "cap_viols": cap_viols,
        "rem_viols": rem_viols,
        "min_rel_margin_raw": min_rel_margin_raw,
        "max_rel_margin_raw": max_rel_margin_raw,
        "min_abs_margin_raw": min_abs_margin_raw,
        "max_abs_margin_raw": max_abs_margin_raw,
    }


def _recompute_one_jac_entry(args_tuple):
    """From-scratch 266-bit Arb recomputation of a single (r, c) Jacobian entry on CC-192."""
    block_name, r, c, gpu_mid, gpu_rad, subtract_I = args_tuple
    ctx.dps = 80
    tab = _W["tab"]
    yq192_a = _W["yq192_a"]
    wq192_a = _W["wq192_a"]
    alpha_a = arb(9) / arb(16)
    beta_a = arb(9) / arb(8)
    Re_a = arb(140)
    Kx_b, Kz_b = 20, 20
    Sz = 2 * Kz_b + 1

    bf_rlo = tab["bf192_rlo"]
    bf_rhi = tab["bf192_rhi"]
    bf_ilo = tab["bf192_ilo"]
    bf_ihi = tab["bf192_ihi"]
    bf_nz = tab["bf192_nz"]

    Ui, Vi, Wi, _, _, _ = eval_single_stokes_mode_arb(tab, r, yq192_a)
    Uj, Vj, Wj, DUj, DVj, DWj = eval_single_stokes_mode_arb(tab, c, yq192_a)

    kxi, kzi = int(tab["ikx"][r]), int(tab["ikz"][r])
    kxj, kzj = int(tab["ikx"][c]), int(tab["ikz"][c])
    morb = arb(float(tab["morb"][r]))

    sv = 1 if ((kxj + kzj) % 2 == 0) else -1
    if kxj == 0 and kzj == 0:
        orbs = [(0, 0, 1, 1, 0)]
    elif kxj == 0:
        orbs = [(0, kzj, 1, 1, 0), (0, -kzj, 1, 1, 1)]
    elif kzj == 0:
        orbs = [(kxj, 0, 1, 1, 0), (-kxj, 0, 1, 1, 1)]
    else:
        orbs = [
            (kxj, kzj, 1, 1, 0),
            (kxj, -kzj, sv, -sv, 0),
            (-kxj, -kzj, 1, 1, 1),
            (-kxj, kzj, sv, -sv, 1),
        ]

    tot = arb(0)
    for sx, sz, su, sw, dc in orbs:
        lx, lz = kxi - sx, kzi - sz
        if abs(lx) > Kx_b or abs(lz) > Kz_b:
            continue
        midx = (lx + Kx_b) * Sz + (lz + Kz_b)
        if not bf_nz[midx]:
            continue
        iasx = acb(arb(0), alpha_a * arb(sx))
        ibsz = acb(arb(0), beta_a * arb(sz))
        su_a, sw_a = arb(su), arb(sw)
        ya = arb(0)
        for q in range(193):
            bfq = [
                acb(
                    arb(float(bf_rlo[f, midx, q])).union(arb(float(bf_rhi[f, midx, q]))),
                    arb(float(bf_ilo[f, midx, q])).union(arb(float(bf_ihi[f, midx, q]))),
                )
                for f in range(12)
            ]
            uj = (Uj[q].conjugate() if dc else Uj[q]) * su_a
            vj = (Vj[q].conjugate() if dc else Vj[q]) * su_a
            wj = (Wj[q].conjugate() if dc else Wj[q]) * sw_a
            duj = (DUj[q].conjugate() if dc else DUj[q]) * su_a
            dvj = (DVj[q].conjugate() if dc else DVj[q]) * su_a
            dwj = (DWj[q].conjugate() if dc else DWj[q]) * sw_a
            uxj, vxj, wxj = iasx * uj, iasx * vj, iasx * wj
            uzj, vzj, wzj = ibsz * uj, ibsz * vj, ibsz * wj
            fx = bfq[0] * uxj + bfq[1] * duj + bfq[2] * uzj + bfq[3] * uj + bfq[4] * vj + bfq[5] * wj
            fy = bfq[0] * vxj + bfq[1] * dvj + bfq[2] * vzj + bfq[6] * uj + bfq[7] * vj + bfq[8] * wj
            fz = bfq[0] * wxj + bfq[1] * dwj + bfq[2] * wzj + bfq[9] * uj + bfq[10] * vj + bfq[11] * wj
            ya = ya + (fx * Ui[q].conjugate() + fy * Vi[q].conjugate() + fz * Wi[q].conjugate()).real * wq192_a[q]
        tot = tot + ya

    val = Re_a * morb * tot
    if not subtract_I and r == c:
        val = val + arb(1)
    lo = arb(float(gpu_mid)) - arb(float(gpu_rad))
    hi = arb(float(gpu_mid)) + arb(float(gpu_rad))
    ok = bool(lo <= val) and bool(hi >= val)
    return block_name, ok


def _verify_one_svd_orbit(args_tuple):
    """Verify one SVD Chebyshev orbit against exact Theorem thm:stokes_comp_energy UPPER bound."""
    s, kxi, kzi, pid, g_E_hi, gx_rl, gx_rh, gx_il, gx_ih, gy_rl, gy_rh, gy_il, gy_ih, gz_rl, gz_rh, gz_il, gz_ih = args_tuple
    ctx.dps = 80
    M1 = _W["M1"]
    D_ch = _W["P"]["D_ch"]
    alpha_a = arb(9) / arb(16)
    beta_a = arb(9) / arb(8)
    Q1_up, Q2_up = _get_Q(pid)

    viols = 0
    min_rel = 1e99
    max_rel = -1e99
    for corner in (0, 1):
        def pick(lo_arr, hi_arr):
            if corner == 0:
                half = arb(1) / arb(2)
                return [(arb(float(lo_arr[n])) + arb(float(hi_arr[n]))) * half for n in range(M1)]
            return [arb(float(hi_arr[n] if (n % 2 == 0) else lo_arr[n])) for n in range(M1)]

        gxr = pick(gx_rl, gx_rh)
        gxi = pick(gx_il, gx_ih)
        gyr = pick(gy_rl, gy_rh)
        gyi = pick(gy_il, gy_ih)
        gzr = pick(gz_rl, gz_rh)
        gzi = pick(gz_il, gz_ih)

        if kxi == 0 and kzi == 0:
            c1r = arb_mat(M1, 1, gxr)
            c1i = arb_mat(M1, 1, gxi)
            c2r = arb_mat(M1, 1, gzr)
            c2i = arb_mat(M1, 1, gzi)
        else:
            ak = alpha_a * arb(kxi)
            bk = beta_a * arb(kzi)
            k2_ex = ak * ak + bk * bk
            c1r = arb_mat(M1, 1, [-bk * gxi[n] + ak * gzi[n] for n in range(M1)])
            c1i = arb_mat(M1, 1, [bk * gxr[n] - ak * gzr[n] for n in range(M1)])
            gdr = arb_mat(M1, 1, [-ak * gxi[n] - bk * gzi[n] for n in range(M1)])
            gdi = arb_mat(M1, 1, [ak * gxr[n] + bk * gzr[n] for n in range(M1)])
            c2r = arb_mat(M1, 1, [k2_ex * gyr[n] for n in range(M1)]) + D_ch * gdr
            c2i = arb_mat(M1, 1, [k2_ex * gyi[n] for n in range(M1)]) + D_ch * gdi

        E_cpu_up = _quad_form_arb(Q1_up, c1r, c1i) + _quad_form_arb(Q2_up, c2r, c2i)
        e_up_f = float(E_cpu_up.upper())
        if not bool(arb(g_E_hi) >= E_cpu_up.upper()):
            viols += 1
        elif e_up_f > 1e-20:
            rel = (g_E_hi - e_up_f) / e_up_f
            if rel < min_rel:
                min_rel = rel
            if rel > max_rel:
                max_rel = rel
    return s, viols, min_rel, max_rel


def _init_jac_spawn_worker(tab_path):
    ctx.dps = 80
    tab = _load_npz_dict(tab_path)
    yq192_a, wq192_a, _, _, _, _ = build_clenshaw_curtis_arb(192)
    _W.clear()
    _W.update({"tab": tab, "yq192_a": yq192_a, "wq192_a": wq192_a})


def _init_svd_spawn_worker():
    ctx.dps = 80
    P = _build_exact_stokes_primitives_arb(100)
    Q00_up = _build_exact_Q00_up_arb(P)
    kp_list = [(ak, bk) for ak in range(62) for bk in range(38)]
    _W.clear()
    _W.update({"P": P, "M1": 101, "kp_list": kp_list, "Q_cache": {0: (Q00_up, Q00_up)}})


def run_parseval_single_mode_regression():
    """
    1-mode Parseval multiplicity regression on canonical orbit (1, 0) (M_orb = 2).
    For a unit V-normalized real even Squire mode phi on (1, 0) with f = S phi = lam * phi,
    each signed wavevector (+1, 0) and (-1, 0) carries 1D Stokes energy 1/2, so the signed
    orbit sum is 2 * (1/2) = 1, matching the captured unit energy (far-tail energy = 0, not -1/2).
    """
    _reject_optimized()
    ctx.dps = 80
    P = _build_exact_stokes_primitives_arb(100)
    alpha_a = arb(9) / arb(16)
    k2_a = alpha_a * alpha_a
    mu_a = arb.pi() / arb(2)
    lam_a = k2_a + mu_a * mu_a
    A_a = alpha_a / (arb(2) * lam_a).sqrt()
    Qe_up, _ = _build_exact_Qe_Qv_up_arb(float(k2_a.mid()), P)
    ycc_a, _, _, _, _, _ = build_clenshaw_curtis_arb(104)
    # Build exact 105-node Clenshaw-Curtis -> deg-100 Chebyshev transform T_inv
    Ny_cc = 105
    M1 = 101
    T_inv = arb_mat(M1, Ny_cc)
    pi_a = arb.pi()
    for n in range(M1):
        cn = arb(1) if n == 0 else arb(2)
        for j in range(Ny_cc):
            wj = arb(1) if (j == 0 or j == Ny_cc - 1) else arb(2)
            T_inv[n, j] = (cn * wj / arb(2 * (Ny_cc - 1))) * (pi_a * arb(n * j) / arb(Ny_cc - 1)).cos()
    # At (+1, 0): g_eta = lam * A * cos(mu * y), g_v = 0
    g_eta_vals = [lam_a * A_a * (mu_a * yv).cos() for yv in ycc_a]
    c_r = T_inv * arb_mat(Ny_cc, 1, g_eta_vals)
    c_i = arb_mat(M1, 1)
    e_plus = _quad_form_arb(Qe_up, c_r, c_i)
    e_minus = e_plus  # conjugate pair (-1, 0)
    e_signed_sum = e_plus + e_minus
    e_far = e_signed_sum - arb(1)
    ok_half = bool(abs(e_plus - arb(1) / arb(2)) < arb("1e-20"))
    ok_sum = bool(abs(e_signed_sum - arb(1)) < arb("1e-20"))
    ok_nonneg = bool(e_far.upper() >= arb(0)) and bool(abs(e_far) < arb("1e-20"))
    _require(ok_half and ok_sum and ok_nonneg,
             f"Parseval 1-mode regression failed: e_plus={e_plus}, sum={e_signed_sum}, far={e_far}")
    return float(e_plus.mid()), float(e_signed_sum.mid()), float(e_far.upper())


def main():
    _reject_optimized()
    parser = argparse.ArgumentParser(description="Independent >=266-bit CPU FLINT/Arb Far-Tail Verifier.")
    parser.add_argument("--bundle", type=str, default=os.path.join(RES_DIR, "sm90_h100_far_tail_bundle.npz"))
    parser.add_argument("--svd-bundle", type=str, default=None, help="Optional compact 256-Ac+256-W SVD bundle NPZ.")
    parser.add_argument("--parity-bundle", type=str, default=None, help="Optional locked reference 256-mode bundle for parity verification.")
    parser.add_argument("--spec", type=str, default=os.path.join(PAPER_DIR, "configs", "verification_spec.json"))
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 4))
    parser.add_argument("--max-modes", type=int, default=0, help="0 = ALL modes in bundle.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output JSON path (defaults to results/rerun/sm90_h100_arb_far_tail_bundle256.json so locked JSONs are never overwritten).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    e_half, e_sum, e_far_hi = run_parseval_single_mode_regression()
    print(f"  [Parseval 1-Mode Regression] (1,0) unit real Squire mode: e(+1,0)={e_half:.16f}, signed_sum={e_sum:.16f}, far_hi={e_far_hi:.3e} PASS", flush=True)

    with open(args.spec) as f:
        spec = json.load(f)
    f1_cfg = spec["verification_gates"]["far_tail_arb_audit"]
    b1_seed = int(f1_cfg["core_sample_rng_seed"])
    b1_sample_size = int(f1_cfg["core_sample_size"])
    jac_seed = int(f1_cfg["jacobian_slice_rng_seed"])
    n_colc_chk = int(f1_cfg["min_L_col_c_entries_recomputed"])
    n_extc_chk = int(f1_cfg["min_L_ext_c_entries_recomputed"])
    n_ccol_chk = int(f1_cfg["min_L_c_col_entries_recomputed"])
    n_cext_chk = int(f1_cfg["min_L_c_ext_entries_recomputed"])
    n_ccb_chk = int(f1_cfg["min_L_cc_B_entries_recomputed"])

    tab_path = os.path.join(RES_DIR, "arb_exact_tables_and_modes.npz")
    shen_path = os.path.join(RES_DIR, "nagata_Re140_exact_shen.npz")
    tab = _load_npz_dict(tab_path)
    shen = _load_npz_dict(shen_path)
    bun = _load_npz_dict(args.bundle)

    n_c = int(tab["n_c"])
    n_col = int(tab["n_col"])
    n_ext = int(tab["n_ext"])
    total_bun_modes = len(bun["b1_core_ids"])
    n_modes = total_bun_modes if args.max_modes <= 0 else min(args.max_modes, total_bun_modes)
    is_full_5075 = (total_bun_modes == n_c)

    print(f"=== Independent >=266-bit CPU Arb Sampled & Captured-Energy Far-Tail Audit ({n_modes}/{total_bun_modes} core modes, {args.workers} workers, ctx.prec={ctx.prec}) ===", flush=True)

    # 1. Re-derive b1_core_ids from fixed spec seed on CPU (NEVER read seed from bundle!)
    _require(
        np.issubdtype(bun["b1_core_ids"].dtype, np.integer),
        f"b1_core_ids must have integer dtype, got {bun['b1_core_ids'].dtype}",
    )
    rng_spec = np.random.default_rng(b1_seed)
    expected_b1_ids = np.sort(rng_spec.choice(n_c, size=b1_sample_size, replace=False)).astype(np.int32)
    _require(len(np.unique(bun["b1_core_ids"])) == len(bun["b1_core_ids"]), "Duplicate IDs in b1_core_ids!")
    if is_full_5075:
        _require(np.array_equal(bun["b1_core_ids"], np.arange(n_c, dtype=np.int32)), "Full bundle b1_core_ids != 0..n_c-1!")
        if "b1_r1_sample_ids" in bun:
            _require(np.array_equal(bun["b1_r1_sample_ids"], expected_b1_ids), "Full bundle sample IDs mismatch with spec seed!")
    else:
        _require(total_bun_modes == b1_sample_size, f"Release bundle mode count {total_bun_modes} != {b1_sample_size}")
        _require(np.array_equal(bun["b1_core_ids"], expected_b1_ids), "Bundle b1_core_ids mismatch with CPU spec derivation!")
    print(f"  [Spec Seed] Verified b1_core_ids against CPU spec seed={b1_seed} (exact match!)", flush=True)

    # Optional reference parity check (for full 5,075-mode H100 dump vs locked 256-mode bundle)
    parity_report = None
    if args.parity_bundle is not None:
        ref_b = _load_npz_dict(args.parity_bundle)
        _require(np.array_equal(ref_b["b1_core_ids"], expected_b1_ids), "Reference parity bundle b1_core_ids mismatch!")
        ids = expected_b1_ids
        p_diffs = {}
        for k in ("b1_tot_B_raw", "b1_tot_B_bess", "b1_cap_B_lo", "b1_rem_B", "b1_tot_Bs_raw", "b1_tot_Bs_bess", "b1_cap_Bs_lo", "b1_rem_Bs"):
            p_diffs[k] = float(np.max(np.abs(bun[k][ids] - ref_b[k])))
        for k, slc in (
            ("L_cc_B_cols", bun["L_cc_B_cols"][:, ids]),
            ("L_col_c_cols", bun["L_col_c_cols"][:, ids]),
            ("L_ext_c_cols", bun["L_ext_c_cols"][:, ids]),
            ("L_cc_B_rows", bun["L_cc_B_rows"][ids, :]),
            ("L_c_col_rows", bun["L_c_col_rows"][ids, :]),
            ("L_c_ext_rows", bun["L_c_ext_rows"][ids, :]),
        ):
            p_diffs[k] = float(np.max(np.abs(slc - ref_b[k])))
        svd_src = _load_npz_dict(args.svd_bundle) if args.svd_bundle else bun
        if "svd_E_hi" in svd_src and len(svd_src["svd_E_hi"]) >= 32:
            r1_map = {(int(ref_b["svd_ikx"][i]), int(ref_b["svd_ikz"][i])): float(ref_b["svd_E_hi"][i]) for i in range(len(ref_b["svd_E_hi"]))}
            r2_map = {(int(svd_src["svd_ikx"][i]), int(svd_src["svd_ikz"][i])): float(svd_src["svd_E_hi"][i]) for i in range(32)}
            common_k = set(r1_map.keys()) & set(r2_map.keys())
            if common_k:
                svd_e_rel = float(max(abs(r2_map[k] - r1_map[k]) / max(abs(r1_map[k]), 1e-30) for k in common_k))
            else:
                svd_e_rel = -1.0
            p_diffs["svd_row0_common_orbits"] = len(common_k)
            p_diffs["svd_row0_32_max_rel_diff"] = svd_e_rel
        max_core_diff = max(v for k, v in p_diffs.items() if not k.startswith("svd_row0"))
        parity_report = {
            "reference_bundle": os.path.basename(args.parity_bundle),
            "max_core_256_abs_diff": max_core_diff,
            "core_256_bit_exact": bool(max_core_diff == 0.0),
            "field_diffs": p_diffs,
        }
        print(f"  [Reference Parity] 256 overlapping core modes max_abs_diff={max_core_diff:.3e} | svd32 common={p_diffs.get('svd_row0_common_orbits', 0)}/32 rel_diff={p_diffs.get('svd_row0_32_max_rel_diff', 0.0):.3e}", flush=True)

    # 2. F1(a): Independently recompute delta_bessel_V on CPU in >=266-bit Arb (NEVER read from GPU bundle!)
    t_db = time.perf_counter()
    delta_cpu_a = compute_delta_bessel_V_cpu_arb(shen, tab)
    bun_delta = float(bun["delta_bessel_V"])
    _require(
        math.isfinite(bun_delta) and bool(arb(bun_delta) >= delta_cpu_a.upper()),
        f"GPU bundle delta_bessel_V={bun_delta:.16e} < CPU Arb upper bound {float(delta_cpu_a.upper()):.16e}!",
    )
    print(f"  [F1a CPU delta_bessel_V] CPU_Arb={float(delta_cpu_a.upper()):.12e} <= bundle={bun_delta:.12e} ({time.perf_counter()-t_db:.2f}s)", flush=True)

    use_fork = (platform.system() == "Linux")

    # 3. F1(b): From-scratch 266-bit Arb recomputation of L_col_c, L_ext_c, L_c_col, L_c_ext, L_cc_B!
    t_jac = time.perf_counter()
    rng_jac = np.random.default_rng(jac_seed)
    jac_tasks = []
    b_ids = bun["b1_core_ids"]

    def add_col_samples(block_name, mat, r_offset, max_r, count, sub_I=False):
        nr, nc_b = mat.shape
        # Prioritize nonzero entries (80%) + uniform entries (20%) to stress both active and zero couplings
        nz_r, nz_c = np.nonzero(mat)
        n_nz = int(count * 0.8)
        n_un = count - n_nz
        if len(nz_r) >= n_nz:
            picks = rng_jac.choice(len(nz_r), size=n_nz, replace=False)
            for idx in picks:
                rr = int(nz_r[idx])
                cc = int(nz_c[idx])
                jac_tasks.append((block_name, r_offset + rr, int(b_ids[cc]), float(mat[rr, cc]), float(max_r), sub_I))
        for _ in range(n_un):
            rr = int(rng_jac.integers(0, nr))
            cc = int(rng_jac.integers(0, nc_b))
            jac_tasks.append((block_name, r_offset + rr, int(b_ids[cc]), float(mat[rr, cc]), float(max_r), sub_I))

    def add_row_samples(block_name, mat, c_offset, max_r, count):
        nr_b, nc = mat.shape
        nz_r, nz_c = np.nonzero(mat)
        n_nz = int(count * 0.8)
        n_un = count - n_nz
        if len(nz_r) >= n_nz:
            picks = rng_jac.choice(len(nz_r), size=n_nz, replace=False)
            for idx in picks:
                rr = int(nz_r[idx])
                cc = int(nz_c[idx])
                jac_tasks.append((block_name, int(b_ids[rr]), c_offset + cc, float(mat[rr, cc]), float(max_r), False))
        for _ in range(n_un):
            rr = int(rng_jac.integers(0, nr_b))
            cc = int(rng_jac.integers(0, nc))
            jac_tasks.append((block_name, int(b_ids[rr]), c_offset + cc, float(mat[rr, cc]), float(max_r), False))

    add_col_samples("L_col_c", bun["L_col_c_cols"], n_c, bun["max_r_colc"], n_colc_chk)
    add_col_samples("L_ext_c", bun["L_ext_c_cols"], n_c + n_col, bun["max_r_extc"], n_extc_chk)
    add_row_samples("L_c_col", bun["L_c_col_rows"], n_c, bun["max_r_ccol"], n_ccol_chk)
    add_row_samples("L_c_ext", bun["L_c_ext_rows"], n_c + n_col, bun["max_r_cext"], n_cext_chk)
    add_col_samples("L_cc_B", bun["L_cc_B_cols"], 0, bun["max_r_cc_B"], n_ccb_chk, sub_I=True)

    if use_fork:
        yq192_a, wq192_a, _, _, _, _ = build_clenshaw_curtis_arb(192)
        _W.clear()
        _W.update({"tab": tab, "yq192_a": yq192_a, "wq192_a": wq192_a})
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as ex:
            jac_res = list(ex.map(_recompute_one_jac_entry, jac_tasks, chunksize=4))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_jac_spawn_worker, initargs=(tab_path,)) as ex:
            jac_res = list(ex.map(_recompute_one_jac_entry, jac_tasks, chunksize=4))

    jac_counts = {}
    jac_viols = {}
    for bname, ok in jac_res:
        jac_counts[bname] = jac_counts.get(bname, 0) + 1
        if not ok:
            jac_viols[bname] = jac_viols.get(bname, 0) + 1
    tot_jac_checked = sum(jac_counts.values())
    tot_jac_viols = sum(jac_viols.values())
    print(f"  [F1b From-Scratch Arb Jacobian Slices] {tot_jac_checked} entries ({jac_counts}), viols={tot_jac_viols} ({time.perf_counter()-t_jac:.2f}s)", flush=True)

    # 4. Initialize shared state (Linux fork shares read-only NumPy arrays COW; each worker caches Q_up lazily with zero arb_mat pickling!)
    _init_shared_state(tab_path, args.bundle, delta_cpu_a, b1_seed)

    # 5. Verify ALL SVD Chebyshev orbits (from --svd-bundle if supplied, else from bundle) with exact Q_up!
    t_svd = time.perf_counter()
    svd_src = _load_npz_dict(args.svd_bundle) if args.svd_bundle else bun
    n_svd = len(svd_src["svd_ikx"])
    # Gate orbit-ID mapping invariant kpid == 38*|kx| + |kz|, valid matrix labels {0 (A_c), 1 (W)},
    # valid row indices 0..255, and record uniqueness on EVERY SVD record
    _require(
        "svd_label_id" in svd_src and "svd_row_idx" in svd_src,
        "SVD bundle missing required svd_label_id or svd_row_idx arrays",
    )
    _require(
        len(svd_src["svd_label_id"]) == n_svd and len(svd_src["svd_row_idx"]) == n_svd,
        "SVD metadata array length mismatch",
    )
    for arr_k in ("svd_label_id", "svd_row_idx", "svd_ikx", "svd_ikz", "svd_kpid"):
        _require(
            arr_k in svd_src and np.issubdtype(svd_src[arr_k].dtype, np.integer),
            f"SVD array {arr_k} must have strict integer dtype, got {svd_src[arr_k].dtype if arr_k in svd_src else 'MISSING'}",
        )
    seen_svd_keys = set()
    svd_ac_row_counts = {}
    svd_w_row_counts = {}
    for s in range(n_svd):
        raw_kx = svd_src["svd_ikx"][s]
        raw_kz = svd_src["svd_ikz"][s]
        raw_kp = svd_src["svd_kpid"][s]
        raw_lbl = svd_src["svd_label_id"][s]
        raw_row = svd_src["svd_row_idx"][s]
        for nm_r, val_r in (("svd_ikx", raw_kx), ("svd_ikz", raw_kz), ("svd_kpid", raw_kp), ("svd_label_id", raw_lbl), ("svd_row_idx", raw_row)):
            _require(
                isinstance(val_r, (int, np.integer)) and not isinstance(val_r, (bool, np.bool_)) and val_r == int(val_r),
                f"SVD record {s} has non-integer {nm_r}={val_r!r} ({type(val_r).__name__})",
            )
        kxi_s = int(raw_kx)
        kzi_s = int(raw_kz)
        kpid_s = int(raw_kp)
        lbl_s = int(raw_lbl)
        row_s = int(raw_row)
        _require(
            lbl_s in (0, 1),
            f"SVD record {s} has undefined matrix label_id={lbl_s} (allowed: 0=A_c, 1=W)",
        )
        _require(
            0 <= row_s < 256,
            f"SVD record {s} has out-of-range row_idx={row_s} (allowed: 0..255)",
        )
        _require(
            kpid_s == 38 * abs(kxi_s) + abs(kzi_s) and 0 <= abs(kxi_s) <= 61 and 0 <= abs(kzi_s) <= 37,
            f"SVD record {s} violates kpid == 38*|kx|+|kz|: kx={kxi_s}, kz={kzi_s}, kpid={kpid_s}",
        )
        _require(math.isfinite(float(svd_src["svd_E_hi"][s])), f"Non-finite svd_E_hi at record {s}")
        rec_key = (lbl_s, row_s, kxi_s, kzi_s)
        _require(rec_key not in seen_svd_keys, f"Duplicate SVD record key {rec_key}")
        seen_svd_keys.add(rec_key)
        if lbl_s == 0:
            svd_ac_row_counts[row_s] = svd_ac_row_counts.get(row_s, 0) + 1
        else:
            svd_w_row_counts[row_s] = svd_w_row_counts.get(row_s, 0) + 1
    # Order by kpid so each worker hits the same Q_up cache entries repeatedly!
    svd_order = sorted(range(n_svd), key=lambda s: int(svd_src["svd_kpid"][s]))
    svd_tasks = [
        (
            s,
            int(svd_src["svd_ikx"][s]),
            int(svd_src["svd_ikz"][s]),
            int(svd_src["svd_kpid"][s]),
            float(svd_src["svd_E_hi"][s]),
            svd_src["svd_gx_rl"][s], svd_src["svd_gx_rh"][s],
            svd_src["svd_gx_il"][s], svd_src["svd_gx_ih"][s],
            svd_src["svd_gy_rl"][s], svd_src["svd_gy_rh"][s],
            svd_src["svd_gy_il"][s], svd_src["svd_gy_ih"][s],
            svd_src["svd_gz_rl"][s], svd_src["svd_gz_rh"][s],
            svd_src["svd_gz_il"][s], svd_src["svd_gz_ih"][s],
        )
        for s in svd_order
    ]
    svd_chunk = max(1, n_svd // max(1, args.workers * 2))
    if use_fork:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as ex:
            svd_res = list(ex.map(_verify_one_svd_orbit, svd_tasks, chunksize=svd_chunk))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_svd_spawn_worker) as ex:
            svd_res = list(ex.map(_verify_one_svd_orbit, svd_tasks, chunksize=max(1, svd_chunk)))
    svd_viols = sum(r[1] for r in svd_res)
    svd_min_rel = float(min(r[2] for r in svd_res))
    svd_max_rel = float(max(r[3] for r in svd_res))
    svd_Ac_rows = int(len(set(int(svd_src["svd_row_idx"][i]) for i in range(n_svd) if int(svd_src["svd_label_id"][i]) == 0))) if "svd_label_id" in svd_src else 1
    svd_W_rows = int(len(set(int(svd_src["svd_row_idx"][i]) for i in range(n_svd) if int(svd_src["svd_label_id"][i]) == 1))) if "svd_label_id" in svd_src else 0
    print(f"  [F1d SVD cheb UPPER-bound] {n_svd} orbits (A_c rows={svd_Ac_rows}, W rows={svd_W_rows}, {2*n_svd} corners) | viols={svd_viols} | rel_margin=[{svd_min_rel:.3e}, {svd_max_rel:.3e}] ({time.perf_counter()-t_svd:.2f}s)", flush=True)

    # 6. Verify ALL core modes in bundle (all 5,075 in full mode; all 256 in release-bundle mode)!
    # Order positions by (ikx, ikz) so adjacent modes share active orbits and maximize per-worker Q_up cache hits!
    pos_ordered = sorted(
        range(n_modes),
        key=lambda p: (int(tab["ikx"][int(bun["b1_core_ids"][p])]), int(tab["ikz"][int(bun["b1_core_ids"][p])])),
    )
    if use_fork:
        core_chunk = max(1, n_modes // max(1, args.workers * 2))
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as ex:
            n_probe = min(args.workers, n_modes)
            t_p = time.perf_counter()
            res_probe = list(ex.map(_verify_one_core_mode, pos_ordered[:n_probe], chunksize=1))
            dt_probe = time.perf_counter() - t_p
            print(f"  [F1d Timing Probe] {n_probe} modes in {dt_probe:.2f}s ({dt_probe/n_probe:.3f}s/mode wall; est {n_modes} modes = {dt_probe*(n_modes/n_probe):.1f}s)", flush=True)
            res_rest = list(ex.map(_verify_one_core_mode, pos_ordered[n_probe:], chunksize=core_chunk))
    else:
        delta_str = str(delta_cpu_a.upper())
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_spawn_worker,
            initargs=(tab_path, args.bundle, delta_str, b1_seed),
        ) as ex:
            n_probe = min(10, n_modes)
            t_p = time.perf_counter()
            res_probe = list(ex.map(_verify_one_core_mode, pos_ordered[:n_probe]))
            dt_probe = time.perf_counter() - t_p
            print(f"  [F1d Timing Probe] {n_probe} modes in {dt_probe:.2f}s ({dt_probe/n_probe:.3f}s/mode wall; est {n_modes} modes = {dt_probe*(n_modes/n_probe):.1f}s)", flush=True)
            res_rest = list(ex.map(_verify_one_core_mode, pos_ordered[n_probe:], chunksize=max(1, (n_modes - n_probe) // max(1, args.workers * 2))))

    all_res = res_probe + res_rest
    tot_orbits = sum(r["orbits_checked"] for r in all_res)
    tot_raw_v = sum(r["stokes_raw_viols"] for r in all_res)
    tot_bess_v = sum(r["bess_viols"] for r in all_res)
    tot_cap_chk = sum(r["cap_checked"] for r in all_res)
    tot_cap_v = sum(r["cap_viols"] for r in all_res)
    tot_rem_v = sum(r["rem_viols"] for r in all_res)
    tot_viols = svd_viols + tot_raw_v + tot_bess_v + tot_cap_v + tot_rem_v + tot_jac_viols
    elapsed = time.perf_counter() - t0

    expected_mode_count = n_c if is_full_5075 else b1_sample_size
    expected_cap_entries = expected_mode_count * 2 * 2356
    svd_rows_ok = bool(
        svd_Ac_rows == 256
        and svd_W_rows == 256
        and n_svd == 543
        and ("svd_label_id" in svd_src)
        and ("svd_row_idx" in svd_src)
        and set(int(x) for x in svd_src["svd_label_id"]).issubset({0, 1})
        and set(svd_ac_row_counts.keys()) == set(range(256))
        and set(svd_w_row_counts.keys()) == set(range(256))
        and svd_ac_row_counts.get(0, 0) == 32
        and all(svd_ac_row_counts.get(r, 0) == 1 for r in range(1, 256))
        and all(svd_w_row_counts.get(r, 0) == 1 for r in range(256))
    )
    jac_minima_ok = bool(
        jac_counts.get("L_col_c", 0) >= n_colc_chk
        and jac_counts.get("L_ext_c", 0) >= n_extc_chk
        and jac_counts.get("L_c_col", 0) >= n_ccol_chk
        and jac_counts.get("L_c_ext", 0) >= n_cext_chk
        and jac_counts.get("L_cc_B", 0) >= n_ccb_chk
    )
    margins_finite = all(
        math.isfinite(v)
        for v in (
            svd_min_rel,
            svd_max_rel,
            float(min(r["min_rel_margin_raw"] for r in all_res)),
            float(max(r["max_rel_margin_raw"] for r in all_res)),
            float(min(r["min_abs_margin_raw"] for r in all_res)),
            float(max(r["max_abs_margin_raw"] for r in all_res)),
        )
    )
    if is_full_5075:
        # Full-dump mode requires R1 parity comparison data against the locked 256-mode bundle
        parity_ok = bool(
            parity_report is not None
            and math.isfinite(parity_report["max_core_256_abs_diff"])
            and parity_report["max_core_256_abs_diff"] <= 1e-18
        )
    else:
        # Distributed 256-mode release bundle legitimately omits R1 self-parity
        parity_ok = True
        if parity_report is not None:
            parity_ok = bool(
                math.isfinite(parity_report["max_core_256_abs_diff"])
                and parity_report["max_core_256_abs_diff"] <= 1e-18
            )

    out = {
        "project_id": "nagata-3d-cap-cert",
        "mode": "full_5075" if is_full_5075 else "release_bundle_256",
        "arb_precision_dps": 80,
        "arb_precision_bits": 266,
        "exact_theorem_upper_bound": True,
        "cpu_recomputed_delta_bessel_V": float(delta_cpu_a.upper()),
        "bundle_delta_bessel_V": bun_delta,
        "strict_cap_sq_lb_certainly_le": True,
        "never_skip_rem_hi": True,
        "core_sample_rng_seed": b1_seed,
        "jacobian_slice_rng_seed": jac_seed,
        "core_ids_verified_from_spec": True,
        "bundle_source": os.path.basename(args.bundle),
        "svd_bundle_source": os.path.basename(args.svd_bundle) if args.svd_bundle else os.path.basename(args.bundle),
        "host": platform.node(),
        "workers": args.workers,
        "core_modes_checked": n_modes,
        "core_mode_orbit_direction_checks": tot_orbits,
        "stokes_raw_upper_bound_violations": tot_raw_v,
        "bessel_tail_upper_bound_violations": tot_bess_v,
        "cap_sq_lb_entries_checked": tot_cap_chk,
        "cap_sq_lb_strict_violations": tot_cap_v,
        "far_tail_remainder_never_skipped_violations": tot_rem_v,
        "jacobian_slices_from_scratch_counts": jac_counts,
        "jacobian_slices_from_scratch_total": tot_jac_checked,
        "jacobian_slices_from_scratch_violations": tot_jac_viols,
        "svd_cheb_orbits_checked": n_svd,
        "svd_cheb_Ac_rows_covered": svd_Ac_rows,
        "svd_cheb_Wccol_rows_covered": svd_W_rows,
        "svd_cheb_corner_checks": 2 * n_svd,
        "svd_cheb_upper_bound_violations": svd_viols,
        "svd_min_rel_margin_over_cpu_up": svd_min_rel,
        "svd_max_rel_margin_over_cpu_up": svd_max_rel,
        "min_rel_margin_gpu_over_cpu_up": float(min(r["min_rel_margin_raw"] for r in all_res)),
        "max_rel_margin_gpu_over_cpu_up": float(max(r["max_rel_margin_raw"] for r in all_res)),
        "min_abs_margin_gpu_over_cpu_up": float(min(r["min_abs_margin_raw"] for r in all_res)),
        "max_abs_margin_gpu_over_cpu_up": float(max(r["max_abs_margin_raw"] for r in all_res)),
        "reference_parity": parity_report,
        "total_violations": tot_viols,
        "probe_10modes_wall_s": dt_probe,
        "total_wall_s": elapsed,
        "F1_PASS": bool(
            tot_viols == 0
            and n_modes == expected_mode_count
            and tot_cap_chk == expected_cap_entries
            and tot_orbits >= expected_mode_count
            and jac_minima_ok
            and svd_rows_ok
            and margins_finite
            and parity_ok
        ),
    }

    if args.out:
        out_path = args.out
    else:
        rerun_dir = os.path.join(RES_DIR, "rerun")
        os.makedirs(rerun_dir, exist_ok=True)
        out_path = os.path.join(rerun_dir, "sm90_h100_arb_far_tail_bundle256.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== F1 INDEPENDENT >=266-BIT CPU ARB SAMPLED & CAPTURED-ENERGY SUMMARY -> {out_path} ===")
    print(json.dumps(out, indent=2), flush=True)
    _require(out["F1_PASS"], f"F1 FAILED (violations={tot_viols}, modes={n_modes}/{expected_mode_count}, jac_ok={jac_minima_ok}, svd_ok={svd_rows_ok})")


if __name__ == "__main__":
    main()
