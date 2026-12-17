#!/usr/bin/env python3
"""
Unvalidated Numerical Branch Identification (Lower vs Upper Branch) of
the Certified 3D Nagata Equilibrium at Re = 140, alpha = 9/16, beta = 9/8.

Uses floating-point pseudo-arclength continuation from nagata_LB_Re140_a05625_b1125.npz
around the saddle-node fold Re_SN at (alpha=9/16, beta=9/8) onto Lower (EQ1) and Upper (EQ2)
numerical states at Re = 140, computes kinetic energy E, energy dissipation rate D
(normalized so D_lam = 1), wall shear / energy input I (normalized so I_lam = 1),
perturbation V-norm ||u||_V, and streamwise derivative ||du/dx||_{L2}, and compares against
the locked certified Shen field results/nagata_Re140_exact_shen.npz.
Note: This script provides unvalidated numerical branch identification only; it does not
certify a validated continuation enclosure across parameter space.
"""
import argparse
import json
import math
import os
import sys
import time
import numpy as np
from scipy.linalg import solve


def _require(cond, msg="Branch identification check failed"):
    if not cond:
        raise RuntimeError(msg)

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(PAPER_DIR, "results")
DATA_DIR = os.path.join(PAPER_DIR, "data")
SRC_DIR = os.path.join(PAPER_DIR, "src")
sys.path.insert(0, SRC_DIR)

from find_nagata_equilibrium import build_nagata_basis, embed_solution
from waleffe_continuation_nagata import make_dealiased_ctx, eval_res_pad, build_jac_pad, newton_pad, unpack_pad


def cheb_gram_matrix(N):
    """Exact Gram matrix G_{mn} = int_{-1}^1 T_m(y) T_n(y) dy."""
    G = np.zeros((N, N), dtype=np.float64)
    for m in range(N):
        for n in range(N):
            if (m + n) % 2 == 0:
                k1, k2 = m + n, abs(m - n)
                G[m, n] = 1.0 / (1.0 - k1 * k1) + 1.0 / (1.0 - k2 * k2)
    return G


def cheb_diff_coeffs(c):
    """Differentiate standard Chebyshev series along last axis."""
    M = c.shape[-1] - 1
    d = np.zeros_like(c)
    if M >= 1:
        d[..., M - 1] = 2.0 * M * c[..., M]
    for k in range(M - 2, 0, -1):
        d[..., k] = d[..., k + 2] + 2.0 * (k + 1) * c[..., k + 1]
    if M >= 2:
        d[..., 0] = 0.5 * d[..., 2] + c[..., 1]
    elif M == 1:
        d[..., 0] = c[..., 1]
    return d


def phys_to_std_cheb(f_phys):
    N = f_phys.shape[-1] - 1
    ext = np.concatenate([f_phys, f_phys[..., -2:0:-1]], axis=-1)
    a = np.fft.fft(ext, axis=-1)[..., : N + 1] / (2 * N)
    c = a.copy()
    c[..., 1:N] *= 2.0
    return c


def diagnostics_from_cheb(u_c, v_c, w_c, alpha, beta):
    """
    Compute exact plane Couette diagnostics from Fourier-Chebyshev perturbation coeffs
    u_c, v_c, w_c of shape (Nx, Nz, Ny) with horizontal Parseval measure dmu = dx dy dz / (Lx Lz),
    int_Omega dmu = 2, and laminar base u_lam = (y, 0, 0).

    Standard conventions (Gibson-Halcrow-Cvitanovic 2008 / Waleffe 2003):
      E_pert = (1/2) * (1/2) int_Omega |u|^2 dmu        = (1/4) ||u||_{L2_mu}^2  (vol-avg 1/2 |u|^2)
      E_tot  = (1/4) ||u_tot||_{L2_mu}^2                (laminar = 1/6 = 0.166667)
      D      = (1/2) ||grad u_tot||_{L2_mu}^2           (normalized so D_lam = 1.0)
      I      = 1 + (1/2)*(dU0/dy(+1) + dU0/dy(-1))      (normalized wall shear, I_lam = 1.0)
      ||u||_V = ||grad u||_{L2_mu}
      ||du/dx||_{L2_mu}
    """
    Nx, Nz, Ny = u_c.shape
    G = cheb_gram_matrix(Ny)
    kx = np.fft.fftfreq(Nx, d=1.0 / Nx)[:, None, None]
    kz = np.fft.fftfreq(Nz, d=1.0 / Nz)[None, :, None]
    akx = alpha * kx
    bkz = beta * kz

    def l2_sq(c):
        # sum_{kx,kz} c^* G c
        Gc = np.einsum("mn,abn->abm", G, c)
        return float(np.real(np.sum(np.conj(c) * Gc)))

    u_l2_sq = l2_sq(u_c) + l2_sq(v_c) + l2_sq(w_c)

    u_tot = u_c.copy()
    u_tot[0, 0, 1] += 1.0  # y = T_1(y)
    utot_l2_sq = l2_sq(u_tot) + l2_sq(v_c) + l2_sq(w_c)

    du_x = 1j * akx * u_c; dv_x = 1j * akx * v_c; dw_x = 1j * akx * w_c
    du_z = 1j * bkz * u_c; dv_z = 1j * bkz * v_c; dw_z = 1j * bkz * w_c
    du_y = cheb_diff_coeffs(u_c); dv_y = cheb_diff_coeffs(v_c); dw_y = cheb_diff_coeffs(w_c)

    u_V_sq = (
        l2_sq(du_x) + l2_sq(dv_x) + l2_sq(dw_x)
        + l2_sq(du_y) + l2_sq(dv_y) + l2_sq(dw_y)
        + l2_sq(du_z) + l2_sq(dv_z) + l2_sq(dw_z)
    )
    dux_L2_sq = l2_sq(du_x) + l2_sq(dv_x) + l2_sq(dw_x)

    du_tot_y = du_y.copy()
    du_tot_y[0, 0, 0] += 1.0
    utot_V_sq = (
        l2_sq(du_x) + l2_sq(dv_x) + l2_sq(dw_x)
        + l2_sq(du_tot_y) + l2_sq(dv_y) + l2_sq(dw_y)
        + l2_sq(du_z) + l2_sq(dv_z) + l2_sq(dw_z)
    )

    # Wall shear I = (1/2)*(du_tot/dy(+1) + du_tot/dy(-1)) = sum_{m even} c_{du_tot_y, 0, 0, m}
    dU_mean = np.real(du_tot_y[0, 0, :])
    dU_p1 = float(np.sum(dU_mean))
    dU_m1 = float(np.sum(dU_mean * ((-1.0) ** np.arange(Ny))))
    I_wall = 0.5 * (dU_p1 + dU_m1)

    return {
        "E_pert_volavg": 0.25 * u_l2_sq,
        "E_tot_volavg": 0.25 * utot_l2_sq,
        "u_L2_mu": math.sqrt(u_l2_sq),
        "D_norm": 0.5 * utot_V_sq,
        "I_wall": I_wall,
        "u_V_norm": math.sqrt(u_V_sq),
        "dux_L2_norm": math.sqrt(dux_L2_sq),
    }


def x_to_cheb(x, ctx):
    _, _, _, u_h, v_h, w_h, _ = unpack_pad(x, ctx)
    # u_h has shape (Nx, Nz, Ny_pad+1) on Chebyshev-Lobatto physical grid
    return phys_to_std_cheb(u_h), phys_to_std_cheb(v_h), phys_to_std_cheb(w_h)


def pad_to_common(c, Nx_t, Nz_t, Ny_t):
    Nx, Nz, Ny = c.shape
    out = np.zeros((Nx_t, Nz_t, Ny_t), dtype=np.complex128)
    hx, hz = Nx // 2, Nz // 2
    for ix in range(-hx + 1, hx):
        for iz in range(-hz + 1, hz):
            out[ix % Nx_t, iz % Nz_t, : min(Ny, Ny_t)] = c[ix % Nx, iz % Nz, : min(Ny, Ny_t)]
    return out


def pseudo_arclength_step(xc, rc, tx, tr, ds, ctx, ndof, re_sc=0.02, tol=1e-11):
    """Single pseudo-arclength continuation predictor-corrector step."""
    xp = xc + ds * tx
    rp = rc + ds * tr / re_sc
    for it in range(12):
        F0, Jx = build_jac_pad(xp, ctx, rp, 0.0, 0.0)
        F_re = (eval_res_pad(xp, ctx, rp + 1e-5, 0.0, 0.0) - F0) / 1e-5
        c0 = float(np.dot(tx, xp - xc) + tr * (rp - rc) * re_sc - ds)
        if max(float(np.linalg.norm(F0, np.inf)), abs(c0)) < tol:
            return xp, rp, True, it
        M = np.zeros((ndof + 1, ndof + 1))
        M[:ndof, :ndof] = Jx
        M[:ndof, ndof] = F_re
        M[ndof, :ndof] = tx
        M[ndof, ndof] = tr * re_sc
        d = solve(M, np.concatenate([-F0, [-c0]]))
        xp = xp + d[:ndof]
        rp = rp + float(d[ndof])
    return xp, rp, False, 12


def continue_around_fold(x_start, r_start, x_prev, r_prev, ctx, ndof, alpha, beta,
                         re_sc=0.02, ds_init=0.05, max_steps=100, stop_at_Re=140.0, label=""):
    """
    Genuine pseudo-arclength continuation from lower branch around the saddle-node fold Re_SN
    (with adaptive step growth + local step refinement across the dRe/ds = 0 turning point).
    Returns (Re_SN, x_fold, x_ub_at_stop, fold_steps).
    """
    tx = x_start - x_prev
    tr = (r_start - r_prev) * re_sc
    tn = math.sqrt(float(np.dot(tx, tx)) + tr * tr)
    tx = tx / tn
    tr = tr / tn
    xc, rc = x_start.copy(), float(r_start)
    ds = ds_init
    min_Re = rc
    x_fold = xc.copy()
    fold_bracket = None
    x_ub_stop = None
    steps_done = 0

    for st in range(max_steps):
        xp, rp, conv, iters = pseudo_arclength_step(xc, rc, tx, tr, ds, ctx, ndof, re_sc=re_sc)
        if not conv:
            ds *= 0.5
            if ds < 1e-4:
                break
            continue
        steps_done += 1
        tx_n = xp - xc
        tr_n = (rp - rc) * re_sc
        tn = math.sqrt(float(np.dot(tx_n, tx_n)) + tr_n * tr_n)
        tx_n = tx_n / tn
        tr_n = tr_n / tn

        if rp < min_Re:
            min_Re = rp
            x_fold = xp.copy()

        # Detect turning point (tr transitions from <= 0 to > 0): save bracket for micro-refinement
        if tr <= 0.0 and tr_n > 0.0 and fold_bracket is None:
            fold_bracket = (xc.copy(), rc, tx.copy(), tr, ds)

        print(f"  [{label}] step={st:2d} Re={rp:9.5f} tr={tr_n:+.4f} ds={ds:.4f} it={iters}", flush=True)

        if stop_at_Re is not None and tr_n > 0.0 and rc <= stop_at_Re <= rp:
            x_ub_stop, r_ub, ok_ub = newton_pad(xp.copy(), ctx, stop_at_Re, 0.0, 0.0)
            _require(ok_ub and r_ub < 1e-10, f"Upper branch Newton failed at Re={stop_at_Re}: res={r_ub}")
            print(f"  [{label}] --> Landed Upper Branch at Re={stop_at_Re}! res={r_ub:.2e}", flush=True)
            break

        tx, tr = tx_n, tr_n
        xc, rc = xp, rp
        if iters <= 4 and ds < ds_init:
            ds = min(ds * 1.6, ds_init)
        if stop_at_Re is not None and rp > stop_at_Re + 5.0 and tr > 0.0:
            x_ub_stop, r_ub, ok_ub = newton_pad(xp.copy(), ctx, stop_at_Re, 0.0, 0.0)
            _require(ok_ub and r_ub < 1e-10, f"Upper branch Newton overshoot failed: res={r_ub}")
            break
        if stop_at_Re is None and fold_bracket is not None and tr > 0.10:
            break

    # Require a genuine turning-point tangent sign reversal before accepting a fold estimate
    _require(
        fold_bracket is not None,
        f"[{label}] No genuine fold turning-point bracket detected (no dRe/ds sign reversal from <=0 to >0).",
    )

    # Refine the turning point Re_SN with 4x finer micro-steps + parabolic vertex fit
    if fold_bracket is not None:
        xb, rb, txb, trb, dsb = fold_bracket
        ds_sub = dsb / 4.0
        pts_s = [0.0]
        pts_r = [rb]
        s_acc = 0.0
        for _ in range(10):
            xp, rp, conv, _ = pseudo_arclength_step(xb, rb, txb, trb, ds_sub, ctx, ndof, re_sc=re_sc)
            if not conv:
                break
            s_acc += ds_sub
            pts_s.append(s_acc)
            pts_r.append(rp)
            if rp < min_Re:
                min_Re = rp
                x_fold = xp.copy()
            tx_n = xp - xb
            tr_n = (rp - rb) * re_sc
            tn = math.sqrt(float(np.dot(tx_n, tx_n)) + tr_n * tr_n)
            txb, trb = tx_n / tn, tr_n / tn
            xb, rb = xp, rp
            if trb > 0.02 and len(pts_r) >= 4:
                break
        # Parabolic vertex around discrete minimum for sub-1e-6 fold accuracy
        i_min = int(np.argmin(pts_r))
        if 0 < i_min < len(pts_r) - 1:
            s0, s1, s2 = pts_s[i_min - 1], pts_s[i_min], pts_s[i_min + 1]
            r0, r1, r2 = pts_r[i_min - 1], pts_r[i_min], pts_r[i_min + 1]
            denom = (s0 - s1) * (s0 - s2) * (s1 - s2)
            if abs(denom) > 1e-18:
                A = (s2 * (r1 - r0) + s1 * (r0 - r2) + s0 * (r2 - r1)) / denom
                B = (s2 * s2 * (r0 - r1) + s1 * s1 * (r2 - r0) + s0 * s0 * (r1 - r2)) / denom
                if A > 0.0:
                    s_v = -B / (2.0 * A)
                    if s0 <= s_v <= s2:
                        r_v = r1 + (s_v - s1) * (A * (s_v + s1) + B)
                        if r_v < min_Re:
                            min_Re = float(r_v)

    return float(min_Re), x_fold, x_ub_stop, steps_done


def main():
    parser = argparse.ArgumentParser(description="Unvalidated Numerical Branch Identification & Multi-Grid Fold Continuation.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output JSON path (defaults to results/rerun/branch_id_multigrid.json so locked JSONs are never overwritten).",
    )
    args = parser.parse_args()
    t0 = time.perf_counter()

    alpha = 9.0 / 16.0
    beta = 9.0 / 8.0
    Re_target = 140.0

    # 1. Load certified Shen field directly from data/nagata_Re140_final.npz (or cached exact_shen if present)
    shen_cache = os.path.join(RES_DIR, "nagata_Re140_exact_shen.npz")
    if os.path.exists(shen_cache):
        shen = np.load(shen_cache)
        u_cert = 0.5 * (shen["u_rlo"] + shen["u_rhi"]) + 1j * 0.5 * (shen["u_ilo"] + shen["u_ihi"])
        v_cert = 0.5 * (shen["v_rlo"] + shen["v_rhi"]) + 1j * 0.5 * (shen["v_ilo"] + shen["v_ihi"])
        w_cert = 0.5 * (shen["w_rlo"] + shen["w_rhi"]) + 1j * 0.5 * (shen["w_ilo"] + shen["w_ihi"])
    else:
        from nagata_prep_arb import extract_exact_shen_nagata, reconstruct_cheb_arb_from_shen
        a_U0, a_eta, a_v, _ = extract_exact_shen_nagata(os.path.join(DATA_DIR, "nagata_Re140_final.npz"))
        u_d, v_d, w_d = reconstruct_cheb_arb_from_shen(a_U0, a_eta, a_v)
        u_cert = np.zeros((128, 128, 54), dtype=np.complex128)
        v_cert = np.zeros((128, 128, 54), dtype=np.complex128)
        w_cert = np.zeros((128, 128, 54), dtype=np.complex128)
        for (ikx, ikz), ul in u_d.items():
            ix, iz = ikx % 128, ikz % 128
            vl, wl = v_d[(ikx, ikz)], w_d[(ikx, ikz)]
            for n in range(54):
                u_cert[ix, iz, n] = complex(float(ul[n].real.mid()), float(ul[n].imag.mid()))
                v_cert[ix, iz, n] = complex(float(vl[n].real.mid()), float(vl[n].imag.mid()))
                w_cert[ix, iz, n] = complex(float(wl[n].real.mid()), float(wl[n].imag.mid()))
    diag_cert = diagnostics_from_cheb(u_cert, v_cert, w_cert, alpha, beta)
    print("[Certified Shen u_bar (Re=140, a=9/16, b=9/8)]", json.dumps(diag_cert, indent=2))

    # 2. Level 1 (Coarse): Kx=3, Kz=4, Ny=16 pseudo-arclength continuation around saddle node -> UB Re=140
    d140 = np.load(os.path.join(DATA_DIR, "nagata_LB_Re140_a05625_b1125.npz"))
    d136 = np.load(os.path.join(DATA_DIR, "nagata_LB_Re136_a05625_b1125.npz"))
    b_c = build_nagata_basis(Kx=int(d140["Kx"]), Kz=int(d140["Kz"]), Ny=int(d140["Ny"]))
    ctx_c = make_dealiased_ctx(b_c, alpha, beta, Nx_fft=12, Nz_fft=16, Ny_pad=32)

    x_lb_140, r_lb0, ok = newton_pad(d140["x"].copy(), ctx_c, 140.0, 0.0, 0.0)
    _require(ok and r_lb0 < 1e-10, f"Coarse LB Re=140 Newton failed: {r_lb0}")
    x_lb_136, r_136, ok = newton_pad(d136["x"].copy(), ctx_c, 136.0, 0.0, 0.0)
    _require(ok and r_136 < 1e-10, f"Coarse LB Re=136 Newton failed: {r_136}")

    print(f"\n--- Level 1 Coarse Fold Continuation (Kx=3, Kz=4, Ny=16, ndof={b_c['ndof']}) ---", flush=True)
    min_Re_coarse, _, x_ub_140, steps_c = continue_around_fold(
        x_lb_136, 136.0, x_lb_140, 140.0, ctx_c, b_c["ndof"], alpha, beta,
        ds_init=0.05, max_steps=80, stop_at_Re=140.0, label="Kx3Kz4Ny16",
    )
    _require(x_ub_140 is not None, "Failed to reach Upper Branch at Re=140 on coarse grid!")

    # 3. Level 2 (Fine): Kx=5, Kz=6, Ny=20 — REAL pseudo-arclength continuation around the fold!
    b_f = build_nagata_basis(Kx=5, Kz=6, Ny=20)
    ctx_f = make_dealiased_ctx(b_f, alpha, beta, Nx_fft=16, Nz_fft=24, Ny_pad=40)
    print(f"\n--- Level 2 Fine Fold Continuation (Kx=5, Kz=6, Ny=20, ndof={b_f['ndof']}) ---", flush=True)
    x_lb_f140 = embed_solution(x_lb_140, b_c, b_f)
    x_lb_f140, res_lb_f, ok_lbf = newton_pad(x_lb_f140, ctx_f, 140.0, 0.0, 0.0)
    _require(ok_lbf and res_lb_f < 1e-11, f"Fine LB Re=140 Newton failed: {res_lb_f}")
    x_lb_f138, res_lb_f138, ok_138 = newton_pad(x_lb_f140.copy(), ctx_f, 138.0, 0.0, 0.0)
    _require(ok_138 and res_lb_f138 < 1e-11, f"Fine LB Re=138 Newton failed: {res_lb_f138}")
    min_Re_fine, x_fold_f, x_ub_f140_cont, steps_f = continue_around_fold(
        x_lb_f138, 138.0, x_lb_f140, 140.0, ctx_f, b_f["ndof"], alpha, beta,
        ds_init=0.05, max_steps=100, stop_at_Re=140.0, label="Kx5Kz6Ny20",
    )
    _require(x_ub_f140_cont is not None, "Failed to reach Upper Branch at Re=140 on Kx=5,Kz=6,Ny=20!")
    x_ub_f = x_ub_f140_cont
    x_ub_f, res_ub_f, ok_ubf = newton_pad(x_ub_f, ctx_f, 140.0, 0.0, 0.0)
    _require(ok_ubf and res_ub_f < 1e-11, f"Fine UB Re=140 Newton failed: {res_ub_f}")

    # 4. Level 3 (Ultra-Fine): Kx=6, Kz=8, Ny=24 — REAL pseudo-arclength fold convergence check starting near fold!
    b_uf = build_nagata_basis(Kx=6, Kz=8, Ny=24)
    ctx_uf = make_dealiased_ctx(b_uf, alpha, beta, Nx_fft=20, Nz_fft=28, Ny_pad=48)
    print(f"\n--- Level 3 Ultra-Fine Fold Continuation (Kx=6, Kz=8, Ny=24, ndof={b_uf['ndof']}) ---", flush=True)
    x_lb_uf140 = embed_solution(x_lb_f140, b_f, b_uf)
    x_lb_uf140, res_lb_uf, ok_lbuf = newton_pad(x_lb_uf140, ctx_uf, 140.0, 0.0, 0.0)
    _require(ok_lbuf and res_lb_uf < 1e-11, f"Ultra-fine LB Re=140 Newton failed: {res_lb_uf}")
    # Start near the Level-2 fold (~131 -> 130) to converge to the exact Level-3 fold rapidly!
    x_lb_f131, _, ok_f131 = newton_pad(x_lb_f140.copy(), ctx_f, 134.0, 0.0, 0.0)
    _require(ok_f131, "Fine LB Re=134 Newton failed")
    x_lb_f131, _, ok_f131 = newton_pad(x_lb_f131, ctx_f, 131.0, 0.0, 0.0)
    _require(ok_f131, "Fine LB Re=131 Newton failed")
    x_lb_uf131 = embed_solution(x_lb_f131, b_f, b_uf)
    x_lb_uf131, res_uf131, ok_uf131 = newton_pad(x_lb_uf131, ctx_uf, 131.0, 0.0, 0.0)
    _require(ok_uf131 and res_uf131 < 1e-11, f"Ultra-fine LB Re=131 Newton failed: {res_uf131}")
    x_lb_uf130, res_uf130, ok_uf130 = newton_pad(x_lb_uf131.copy(), ctx_uf, 130.0, 0.0, 0.0)
    _require(ok_uf130 and res_uf130 < 1e-11, f"Ultra-fine LB Re=130 Newton failed: {res_uf130}")
    min_Re_uf, _, _, steps_uf = continue_around_fold(
        x_lb_uf130, 130.0, x_lb_uf131, 131.0, ctx_uf, b_uf["ndof"], alpha, beta,
        ds_init=0.04, max_steps=40, stop_at_Re=None, label="Kx6Kz8Ny24",
    )
    x_ub_uf140 = embed_solution(x_ub_f, b_f, b_uf)
    x_ub_uf140, res_ub_uf, ok_ubuf = newton_pad(x_ub_uf140, ctx_uf, 140.0, 0.0, 0.0)
    _require(ok_ubuf and res_ub_uf < 1e-11, f"Ultra-fine UB Re=140 Newton failed: {res_ub_uf}")

    u_lb, v_lb, w_lb = x_to_cheb(x_lb_f140, ctx_f)
    u_ub, v_ub, w_ub = x_to_cheb(x_ub_f, ctx_f)
    diag_lb = diagnostics_from_cheb(u_lb, v_lb, w_lb, alpha, beta)
    diag_ub = diagnostics_from_cheb(u_ub, v_ub, w_ub, alpha, beta)

    u_lb_uf, v_lb_uf, w_lb_uf = x_to_cheb(x_lb_uf140, ctx_uf)
    u_ub_uf, v_ub_uf, w_ub_uf = x_to_cheb(x_ub_uf140, ctx_uf)
    diag_lb_uf = diagnostics_from_cheb(u_lb_uf, v_lb_uf, w_lb_uf, alpha, beta)
    diag_ub_uf = diagnostics_from_cheb(u_ub_uf, v_ub_uf, w_ub_uf, alpha, beta)

    # Compare direct L2 and V distances to certified Shen field (checking discrete shifts preserving V_G)
    def min_sym_V_dist(u1, v1, w1, u2, v2, w2):
        Nx, Nz, Ny = u2.shape
        u1p = pad_to_common(u1, Nx, Nz, Ny)
        v1p = pad_to_common(v1, Nx, Nz, Ny)
        w1p = pad_to_common(w1, Nx, Nz, Ny)
        kx = np.fft.fftfreq(Nx, d=1.0 / Nx)[:, None, None]
        kz = np.fft.fftfreq(Nz, d=1.0 / Nz)[None, :, None]
        best = 1e99
        best_sh = None
        for sx in (0, 1):
            for sz in (0, 1):
                ph = ((-1.0) ** (sx * kx + sz * kz))
                d = diagnostics_from_cheb(ph * u1p - u2, ph * v1p - v2, ph * w1p - w2, alpha, beta)
                if d["u_V_norm"] < best:
                    best = d["u_V_norm"]
                    best_sh = (sx, sz)
        return best, best_sh

    dist_to_lb, sh_lb = min_sym_V_dist(u_lb, v_lb, w_lb, u_cert, v_cert, w_cert)
    dist_to_ub, sh_ub = min_sym_V_dist(u_ub, v_ub, w_ub, u_cert, v_cert, w_cert)
    dist_to_lb_uf, sh_lb_uf = min_sym_V_dist(u_lb_uf, v_lb_uf, w_lb_uf, u_cert, v_cert, w_cert)
    dist_to_ub_uf, sh_ub_uf = min_sym_V_dist(u_ub_uf, v_ub_uf, w_ub_uf, u_cert, v_cert, w_cert)

    # Branch identification (unvalidated numerical comparison): Lower branch has LOWER D, I, ||u||_V
    _require(diag_lb["D_norm"] < diag_ub["D_norm"], "LB/UB ordering inverted!")
    _require(diag_lb_uf["D_norm"] < diag_ub_uf["D_norm"], "Ultra-fine LB/UB ordering inverted!")
    numerical_branch = "LOWER_BRANCH" if dist_to_lb_uf < dist_to_ub_uf else "UPPER_BRANCH"

    out = {
        "box": {"alpha": alpha, "beta": beta, "alpha_exact": "9/16", "beta_exact": "9/8", "Re": Re_target},
        "Re_SN_box_coarse_Kx3Kz4Ny16": float(min_Re_coarse),
        "Re_SN_box_fine_Kx5Kz6Ny20": float(min_Re_fine),
        "Re_SN_box_ultrafine_Kx6Kz8Ny24": float(min_Re_uf),
        "fold_continuation_steps": {"Kx3Kz4Ny16": steps_c, "Kx5Kz6Ny20": steps_f, "Kx6Kz8Ny24": steps_uf},
        "fold_grid_convergence_diff_fine_vs_ultrafine": abs(float(min_Re_uf) - float(min_Re_fine)),
        "waleffe2003_reference_box": {"alpha": 0.5772, "gamma": 1.1506, "Re_SN": 127.7},
        "certified_shen_Re140": diag_cert,
        "lower_branch_EQ1_Re140_Kx5Kz6Ny20": {**diag_lb, "newton_res_inf": float(res_lb_f)},
        "upper_branch_EQ2_Re140_Kx5Kz6Ny20": {**diag_ub, "newton_res_inf": float(res_ub_f)},
        "lower_branch_EQ1_Re140_Kx6Kz8Ny24": {**diag_lb_uf, "newton_res_inf": float(res_lb_uf)},
        "upper_branch_EQ2_Re140_Kx6Kz8Ny24": {**diag_ub_uf, "newton_res_inf": float(res_ub_uf)},
        "V_dist_cert_to_lower_branch_Kx5Kz6Ny20": float(dist_to_lb),
        "V_dist_cert_to_upper_branch_Kx5Kz6Ny20": float(dist_to_ub),
        "V_dist_cert_to_lower_branch_Kx6Kz8Ny24": float(dist_to_lb_uf),
        "V_dist_cert_to_upper_branch_Kx6Kz8Ny24": float(dist_to_ub_uf),
        "rel_V_dist_to_lower_Kx5Kz6Ny20": float(dist_to_lb / diag_cert["u_V_norm"]),
        "rel_V_dist_to_upper_Kx5Kz6Ny20": float(dist_to_ub / diag_cert["u_V_norm"]),
        "rel_V_dist_to_lower_Kx6Kz8Ny24": float(dist_to_lb_uf / diag_cert["u_V_norm"]),
        "rel_V_dist_to_upper_Kx6Kz8Ny24": float(dist_to_ub_uf / diag_cert["u_V_norm"]),
        "numerical_branch_identification": numerical_branch,
        "elapsed_s": time.perf_counter() - t0,
    }
    if args.out:
        out_path = args.out
    else:
        rerun_dir = os.path.join(RES_DIR, "rerun")
        os.makedirs(rerun_dir, exist_ok=True)
        out_path = os.path.join(rerun_dir, "branch_id_multigrid.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== UNVALIDATED MULTI-GRID NUMERICAL BRANCH IDENTIFICATION -> {out_path} ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
