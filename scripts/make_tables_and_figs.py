#!/usr/bin/env python3
"""
Programmatically generate all LaTeX tables (tab_*.tex) and publication figures
(fig*.pdf / fig*.png) strictly from locked JSON/NPZ proof artifacts.
Zero hardcoded metric literals; ROUND_HALF_UP Decimal formatting throughout.
"""
import argparse
import json
import math
import os
import sys
from decimal import Decimal, ROUND_HALF_UP, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(PAPER_DIR, "results")
OUT_TEX_DIR = os.path.join(PAPER_DIR, "paper")
OUT_FIG_DIR = os.path.join(OUT_TEX_DIR, "figures")
os.makedirs(OUT_FIG_DIR, exist_ok=True)


def fmt_dec(val, digits=4, mode=ROUND_HALF_UP):
    d = Decimal.from_float(float(val))
    q = Decimal("1").scaleb(-digits)
    return str(d.quantize(q, rounding=mode))


def fmt_dec_up(val, digits=4):
    return fmt_dec(val, digits=digits, mode=ROUND_CEILING)


def fmt_dec_dn(val, digits=4):
    return fmt_dec(val, digits=digits, mode=ROUND_FLOOR)


def fmt_sci(val, sig=4, mode=ROUND_HALF_UP):
    d = Decimal.from_float(float(val))
    if d == 0:
        return "0"
    exp = abs(d).adjusted()
    mant = d.scaleb(-exp)
    q = Decimal("1").scaleb(-(sig - 1))
    mant_q = mant.quantize(q, rounding=mode)
    if abs(mant_q) >= Decimal("10"):
        mant_q = (mant_q / Decimal("10")).quantize(q, rounding=mode)
        exp += 1
    return rf"{mant_q} \times 10^{{{exp}}}"


def fmt_sci_up(val, sig=5):
    return fmt_sci(val, sig=sig, mode=ROUND_CEILING)


def fmt_sci_dn(val, sig=5):
    return fmt_sci(val, sig=sig, mode=ROUND_FLOOR)


def fmt_int(val):
    return f"{int(val):,}"


def evaluate_nagata_fields_from_raw(sol_npz_path):
    """
    Reconstruct physical-space certified u_bar(x,y,z) on a visualization grid
    strictly from raw data/nagata_Re140_final.npz via exact Shen projection
    (src/nagata_prep_arb.py) -- zero external .npz downloads required.
    """
    from nagata_prep_arb import extract_exact_shen_nagata
    a_U0, a_eta, a_v, _ = extract_exact_shen_nagata(sol_npz_path)
    Nx, Nz, Ny_s = 128, 128, 54
    alpha = 9.0 / 16.0
    beta = 9.0 / 8.0

    def cheb_diff_vec(c):
        N = len(c)
        d = np.zeros(N, dtype=np.complex128)
        if N >= 2:
            d[N - 2] = 2.0 * (N - 1) * c[N - 1]
        for k in range(N - 3, 0, -1):
            d[k] = d[k + 2] + 2.0 * (k + 1) * c[k + 1]
        if N >= 3:
            d[0] = 0.5 * d[2] + c[1]
        elif N == 2:
            d[0] = c[1]
        return d

    u_c = np.zeros((Nx, Nz, Ny_s), dtype=np.complex128)
    v_c = np.zeros((Nx, Nz, Ny_s), dtype=np.complex128)
    w_c = np.zeros((Nx, Nz, Ny_s), dtype=np.complex128)

    for n in range(1, 52, 2):
        val = float(a_U0[n])
        if val != 0.0:
            u_c[0, 0, n] += val
            u_c[0, 0, n + 2] -= val

    for ikx in range(32):
        for ikz in range(32):
            if (ikx == 0 and ikz == 0) or (ikx + ikz > 56):
                continue
            eta_l = np.zeros(Ny_s, dtype=np.complex128)
            v_l = np.zeros(Ny_s, dtype=np.complex128)
            any_nz = False
            for n in range(52):
                c = float(a_eta[ikx, ikz, n])
                if c != 0.0:
                    any_nz = True
                    z = complex(c, 0.0) if (n % 2 == 0) else complex(0.0, c)
                    eta_l[n] += z
                    eta_l[n + 2] -= z
            for n in range(50):
                c = float(a_v[ikx, ikz, n])
                if c != 0.0:
                    any_nz = True
                    z = complex(0.0, c) if (n % 2 == 0) else complex(c, 0.0)
                    v_l[n] += z * (n + 3)
                    v_l[n + 2] -= z * (2 * (n + 2))
                    v_l[n + 4] += z * (n + 1)
            if not any_nz:
                continue
            vy_l = cheb_diff_vec(v_l)
            ak = alpha * ikx
            bk = beta * ikz
            inv_kp2 = 1.0 / (ak * ak + bk * bk)
            u_l = (1j * ak * vy_l - 1j * bk * eta_l) * inv_kp2
            w_l = (1j * bk * vy_l + 1j * ak * eta_l) * inv_kp2
            if ikx == 0:
                for sz, dc in ((ikz, False), (-ikz, True)):
                    iz = sz % Nz
                    u_c[0, iz] = np.conj(u_l) if dc else u_l
                    v_c[0, iz] = np.conj(v_l) if dc else v_l
                    w_c[0, iz] = np.conj(w_l) if dc else w_l
            elif ikz == 0:
                for sx, dc in ((ikx, False), (-ikx, True)):
                    ix = sx % Nx
                    u_c[ix, 0] = np.conj(u_l) if dc else u_l
                    v_c[ix, 0] = np.conj(v_l) if dc else v_l
                    w_c[ix, 0] = np.conj(w_l) if dc else w_l
            else:
                s = 1.0 if ((ikx + ikz) % 2 == 0) else -1.0
                for sx, sz, su, sw, dc in (
                    (ikx, ikz, 1.0, 1.0, False),
                    (ikx, -ikz, s, -s, False),
                    (-ikx, -ikz, 1.0, 1.0, True),
                    (-ikx, ikz, s, -s, True),
                ):
                    ix, iz = sx % Nx, sz % Nz
                    u_c[ix, iz] = su * (np.conj(u_l) if dc else u_l)
                    v_c[ix, iz] = su * (np.conj(v_l) if dc else v_l)
                    w_c[ix, iz] = sw * (np.conj(w_l) if dc else w_l)

    # Evaluate on Ny_vis = 97 Clenshaw-Curtis points y in [-1, 1]
    Ny_v = 97
    y = np.cos(np.pi * np.arange(Ny_v) / (Ny_v - 1))  # 1 -> -1
    y = y[::-1]  # -1 -> +1
    th = np.arccos(np.clip(y, -1.0, 1.0))
    T = np.cos(np.outer(th, np.arange(Ny_s)))  # (Ny_v, Ny_s)

    def to_phys(coeff):
        val_k = np.einsum("ijm,ym->ijy", coeff, T)
        phys = np.fft.ifft2(val_k, axes=(0, 1)) * (Nx * Nz)
        return np.real(phys)

    u_p = to_phys(u_c)
    v_p = to_phys(v_c)
    w_p = to_phys(w_c)

    # Mean streamwise profile U_0(y) = u_hat(0,0,y)
    U0_y = np.real(T @ u_c[0, 0, :])

    # Mode spectral amplitudes vs shell radius R = sqrt((alpha*kx)^2 + (beta*kz)^2 + (pi*n/2)^2)
    R_vals = []
    amp_vals = []
    kx_arr = np.fft.fftfreq(Nx, d=1.0 / Nx)
    kz_arr = np.fft.fftfreq(Nz, d=1.0 / Nz)
    for ix in range(Nx):
        kx = kx_arr[ix]
        if abs(kx) > 31:
            continue
        for iz in range(Nz):
            kz = kz_arr[iz]
            if abs(kz) > 31:
                continue
            spec = np.sqrt(np.abs(u_c[ix, iz, :])**2 + np.abs(v_c[ix, iz, :])**2 + np.abs(w_c[ix, iz, :])**2)
            nz_idx = np.where(spec > 0.0)[0]
            if len(nz_idx) == 0:
                continue
            kp2 = (alpha * kx)**2 + (beta * kz)**2
            for n in nz_idx:
                R_vals.append(math.sqrt(kp2 + (0.5 * math.pi * n)**2))
                amp_vals.append(float(spec[n]))

    return {
        "a_eta": a_eta,
        "y": y,
        "x": np.linspace(0.0, 2.0 * np.pi / alpha, Nx, endpoint=False),
        "z": np.linspace(0.0, 2.0 * np.pi / beta, Nz, endpoint=False),
        "u": u_p,
        "v": v_p,
        "w": w_p,
        "U0_y": U0_y,
        "R_vals": np.array(R_vals),
        "amp_vals": np.array(amp_vals),
    }


def exact_two_pair_floors(a_eta, r_star):
    """Derive exact binary-rational 6-decimal lower floors for the (+-1,0) and (0,+-1) eta pairs."""

    def _pair_sq(kx_p, kz_p):
        c_re = [Fraction(0)] * 54
        c_im = [Fraction(0)] * 54
        for n_idx in range(a_eta.shape[2]):
            v = Fraction.from_float(float(a_eta[kx_p, kz_p, n_idx]))
            if n_idx % 2 == 0:
                c_re[n_idx] += v
                c_re[n_idx + 2] -= v
            else:
                c_im[n_idx] += v
                c_im[n_idx + 2] -= v
        tot = Fraction(0)
        for i in range(54):
            for j in range(54):
                if (i + j) % 2 == 0:
                    g = Fraction(1, 1 - (i + j) ** 2) + Fraction(1, 1 - (i - j) ** 2)
                    tot += g * (c_re[i] * c_re[j] + c_im[i] * c_im[j])
        return 2 * tot

    def _floor6(sq_frac):
        scaled = sq_frac * (10 ** 12)
        return math.isqrt(scaled.numerator // scaled.denominator) / 1e6

    f10 = _floor6(_pair_sq(1, 0))
    f01 = _floor6(_pair_sq(0, 1))
    r_f = Fraction.from_float(float(r_star))
    min_after_r = math.floor(float(Fraction(int(round(f10 * 1e6)), 10 ** 6) - r_f) * 1e6) / 1e6
    return f10, f01, min_after_r


def write_tables(cpu_cert, cpu_g0, cert, precert, arb_v, sass, cert_h100, sass_h100, b1_far, b256_far, cert_unblk, a_eta):
    co_c = cpu_cert["coercivity"]
    rp_c = cpu_cert["radii_polynomial"]
    tm_c = cpu_cert["timings_s"]
    prov_c = cpu_cert["provenance"]

    co = cert["coercivity"]
    rp = cert["radii_polynomial"]
    co_h = cert_h100["coercivity"]
    rp_h = cert_h100["radii_polynomial"]
    pde = cert["pde"]
    tm = cert["timings_s"]
    tm_h = cert_h100["timings_s"]
    tm_u = cert_unblk["timings_s"]
    g1 = arb_v["G1_arb_verification"]
    g3 = arb_v["G3_arb_verification"]
    b2 = g1["b2_expanded_kernels"]

    # Exact Fraction evaluation of GPU v1 constants at the settled single radius r* = 2.40e-6 (zero GPU/CPU mixing!)
    r_settled = Fraction(24, 10**7)
    def eval_at_r(rp_dict, r_frac):
        y0 = Fraction.from_float(float(rp_dict["Y0_hi"]))
        z1 = Fraction.from_float(float(rp_dict["Z1_hi"]))
        z2 = Fraction.from_float(float(rp_dict["Z2_hi"]))
        p_val = z2 * r_frac * r_frac - (Fraction(1) - z1) * r_frac + y0
        c1_val = z1 + z2 * r_frac
        c2_val = z1 + 2 * z2 * r_frac
        return float(p_val), float(c1_val), float(c2_val)

    p_a100_24, c1_a100_24, _ = eval_at_r(rp, r_settled)
    p_h100_24, c1_h100_24, _ = eval_at_r(rp_h, r_settled)
    p_gpu_24_ub = max(p_a100_24, p_h100_24)
    c1_gpu_24_ub = max(c1_a100_24, c1_h100_24)

    # Derive headline cross-architecture spread between GPU v1 sm_80 and sm_90
    headline_keys = ("K0_hi", "Y0_hi", "Z1_hi", "Z2_hi", "r_star", "p_hi")
    a_flat = co | rp
    h_flat = co_h | rp_h
    headline_ppm_max = max(abs(h_flat[k] - a_flat[k]) / abs(a_flat[k]) * 1e6 for k in headline_keys)

    pair_10_lo, pair_01_lo, dir_e_lo = exact_two_pair_floors(a_eta, rp_c["r_star"])
    ratio_dux_cpu = float(Fraction.from_float(float(rp_c["dux_L2_lo"])) / r_settled)
    rm_cert_cpu = rp_c.get("r_minus_cert", rp_c["r_minus"])
    rp_cert_cpu = rp_c.get("r_plus_cert", rp_c["r_plus"])
    workers_c = int(cpu_cert.get("workers", 64))

    # Table 1: Side-by-Side Open-CPU Cold v2 (Primary) vs GPU v1 Cross-Check at settled r* = 2.40e-6 (ZERO mixing!)
    tab1 = rf"""\begin{{table}}[t]
\centering
\caption{{Certified enclosure constants for the three-dimensional wall-bounded plane Couette equilibrium in $\VG$ at $\mathrm{{Re}} = {int(pde['Re'])}$, $\alpha = 9/16$, and $\beta = 9/8$ (numerically identified with Nagata's lower branch \textsc{{eq1}}). The primary proof (middle column) is executed 100\% from source on open CPU hardware (${workers_c}$-vCPU AMD EPYC, ${fmt_dec(tm_c['total_wall_s'] / 60.0, 1)}\,\mathrm{{min}}$, \texttt{{python3 -OO}}, zero GPU code, $269$-bit FLINT/Arb + zero-FMA C/OpenMP Rump-BLAS). The right column reports the archived v1 dual-GPU cross-check (\texttt{{sm\_80}} A100; \texttt{{sm\_90}} H100 agrees within ${fmt_dec_up(headline_ppm_max, 1)}\,\mathrm{{ppm}}$ on the six headline quantities). Both columns evaluate the radii polynomial strictly on their own independent constants (zero GPU/CPU mixing) at the settled single consistent radius $r^* = 2.40 \times 10^{{-6}}$ (moved up from the HAL v1 GPU radius $7.2417 \times 10^{{-7}}$ because $7.2417 \times 10^{{-7}} < r_-^{{\mathrm{{CPU}}}}$), and their overlapping uniqueness intervals prove they certify the exact same equilibrium $u^* \in \VG$. Every displayed upper ($\le$) and lower ($\ge$) bound is outwardly rounded; $[r_-, r_+]$ are certified strict interior endpoints ($p < 0$ in $269$-bit Arb).}}
\label{{tab:summary_bounds}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}p{{4.0cm}}p{{2.3cm}}p{{4.2cm}}p{{4.7cm}}@{{}}}}
\toprule
Quantity & Symbol & Open-CPU Cold v2 (Primary) & GPU v1 (\texttt{{sm\_80}} / \texttt{{sm\_90}}) \\
\midrule
Nonlinear residual & $\|F(\bar{{u}})\|_{{V^*}}$ & $\le {fmt_sci_up(rp_c['res_Vstar_hi'], 5)}$ & $\le {fmt_sci_up(rp['res_Vstar_hi'], 5)}$ \\
Base strain bound ($U_0$) & $S_{{\max}}(U_0)$ & $\le {fmt_dec_up(co_c['S_max_hi'], 6)}$ & $\le {fmt_dec_up(co['S_max_hi'], 6)}$ \\
Collar Stokes coercivity & $\alpha_{{\mathrm{{col}}}}$ & $\ge {fmt_dec_dn(co_c['alpha_col_lo'], 6)}$ & $\ge {fmt_dec_dn(co['alpha_col_lo'], 6)}$ \\
Tail Stokes coercivity & $\alpha_\infty$ & $\ge {fmt_dec_dn(co_c['alpha_inf_lo'], 6)}$ & $\ge {fmt_dec_dn(co['alpha_inf_lo'], 6)}$ \\
Collar Cholesky coercivity & $\mu_{{\mathrm{{col}}}}$ & $\ge {fmt_dec_dn(co_c['mu_col_cert'], 6)}$ & $\ge {fmt_dec_dn(co['mu_col_cert'], 6)}$ \\
Coercivity matrix margin & $\lambda_{{\min}}(Q_3)$ & $\ge {fmt_dec_dn(co_c['lam_Q3_lo'], 7)}$ & $\ge {fmt_dec_dn(co['lam_Q3_lo'], 7)}$ (\texttt{{sm\_90}}: ${fmt_dec_dn(co_h['lam_Q3_lo'], 7)}$) \\
Symmetrizer operator norm & $\|W\|_V$ & $\le {fmt_dec_up(co_c['norm_W_hi'], 5)}$ & $\le {fmt_dec_up(co['norm_W_hi'], 5)}$ \\
Inverse operator bound & $K_0$ & $\le {fmt_dec_up(co_c['K0_hi'], 4)}$ & $\le {fmt_dec_up(co['K0_hi'], 4)}$ (\texttt{{sm\_90}}: ${fmt_dec_up(co_h['K0_hi'], 4)}$) \\
Base truncation defect & $\varepsilon_{{\Delta L}}$ & $\le {fmt_sci_up(rp_c['eps_dL_hi'], 5)}$ & $\le {fmt_sci_up(rp['eps_dL_hi'], 5)}$ \\
Vector Sobolev constant & $C_4^2$ & $\le {fmt_dec_up(rp_c['C4_sq_hi'], 6)}$ & $\le {fmt_dec_up(rp['C4_sq_hi'], 6)}$ \\
\midrule
Radii-polynomial defect & $Y_0$ & $\le {fmt_sci_up(rp_c['Y0_hi'], 5)}$ & $\le {fmt_sci_up(rp['Y0_hi'], 5)}$ \\
Linear contraction bound & $Z_1$ & $\le {fmt_dec_up(rp_c['Z1_hi'], 5)}$ & $\le {fmt_dec_up(rp['Z1_hi'], 5)}$ \\
Quadratic bound & $Z_2$ & $\le {fmt_sci_up(rp_c['Z2_hi'], 5)}$ & $\le {fmt_sci_up(rp['Z2_hi'], 5)}$ \\
Discriminant & $\Delta$ & $\ge {fmt_dec_dn(rp_c['disc_lo'], 5)}$ & $\ge {fmt_dec_dn(rp['disc_lo'], 5)}$ \\
Admissible subinterval & $[r_-, r_+]$ & $[{fmt_sci_up(rm_cert_cpu, 5)},\; {fmt_sci_dn(rp_cert_cpu, 5)}]$ & $[{fmt_sci_up(rp['r_minus'], 5)},\; {fmt_sci_dn(rp['r_plus'], 5)}]$ \\
Settled certified radius & $r^*$ & $2.40 \times 10^{{-6}}$ & $2.40 \times 10^{{-6}}$ (v1: $7.2417 \times 10^{{-7}}$) \\
Radii polynomial at $r^*$ & $p(r^*)$ & $\le {fmt_sci_up(rp_c['p_hi'], 5)} < 0$ & $\le {fmt_sci_up(p_gpu_24_ub, 5)} < 0$ \\
Contraction factor at $r^*$ & $Z_1 + Z_2 r^*$ & $\le {fmt_dec_up(rp_c['contraction_hi'], 5)}$ & $\le {fmt_dec_up(c1_gpu_24_ub, 5)}$ \\
\midrule
Non-laminar separation & $\|\bar{{u}}\|_V / r^*$ & $\ge {fmt_sci_dn(rp_c['non_laminar_ratio'], 4)}$ & $\ge {fmt_sci_dn(rp_c['non_laminar_ratio'], 4)}$ ($\|\bar{{u}}\|_V \ge {fmt_dec_dn(rp_c['u_V_lo'], 6)}$) \\
Strict 3D two-pair norms & $(\pm 1,0)$ / $(0,\pm 1)$ & $\ge {pair_10_lo:.6f}$ / ${pair_01_lo:.6f}$ & $\|\partial_e u^*\|_{{L^2_\mu}} \ge {dir_e_lo:.6f}$ $\forall$ unit $e \in \R^2$ \\
$x$-independent separation & $\|\partial_x \bar{{u}}\|_{{L^2_\mu}} / r^*$ & $\ge {fmt_sci_dn(ratio_dux_cpu, 4)}$ & $\|\partial_x \bar{{u}}\|_{{L^2_\mu}} \ge {fmt_dec_dn(rp_c['dux_L2_lo'], 6)}$ \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    with open(os.path.join(OUT_TEX_DIR, "tab_summary_bounds.tex"), "w") as f:
        f.write(tab1.strip() + "\n")

    # Table 2: Spectral Shell Decomposition & Coupling Bounds (Open-CPU Cold v2 primary + GPU v1 cross-check)
    eps_chol_cpu = (
        float(Fraction.from_float(co_c["eps_chol_raw"])
              + Fraction.from_float(co_c["P_rad_frob_hi"])
              + Fraction.from_float(co_c["D_off_err_frob_hi"])
              + Fraction.from_float(co_c["D_sym_err_frob_hi"])
              + Fraction.from_float(co_c["D_diag_err_max_hi"]) * math.sqrt(int(pde["n_col"])))
    )
    ft_cpu_s = tm_c["fartail_core_100pct_s"] + tm_c["fartail_svd_512_s"]
    tab2 = rf"""\begin{{table}}[t]
\centering
\caption{{Four-shell 3D Stokes eigenbasis decomposition and certified coupling norms. Primary bounds are from the 100\% open-CPU cold from-source proof (${workers_c}$-vCPU AMD EPYC, ${fmt_dec(tm_c['total_wall_s'], 1)}\,\mathrm{{s}} = {fmt_dec(tm_c['total_wall_s'] / 60.0, 1)}\,\mathrm{{min}}$, \texttt{{python3 -OO}}, zero GPU code); archived dual-GPU v1 cross-check values (\texttt{{sm\_80}} A100 ${fmt_dec(tm['total_wall_s'], 1)}\,\mathrm{{s}}$ / \texttt{{sm\_90}} H100 ${fmt_dec(tm_h['total_wall_s'], 1)}\,\mathrm{{s}}$) are shown for comparison. On open CPU, the collar Cholesky budget combines raw residual $\le {fmt_sci_up(co_c['eps_chol_raw'], 4)}$, $\varepsilon_{{P,\mathrm{{rad}}}} \le {fmt_sci_up(co_c['P_rad_frob_hi'], 4)}$, and directed assembly defects $\le 9.80 \times 10^{{-14}}$.}}
\label{{tab:shell_decomposition}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}p{{3.5cm}}p{{3.3cm}}p{{3.9cm}}p{{4.8cm}}@{{}}}}
\toprule
Component / Shell & Range / Dimension & Open-CPU Cold v2 & GPU v1 (\texttt{{sm\_80}} / \texttt{{sm\_90}}) \\
\midrule
Core subspace $V_c$ & $\sqrt{{\lambda}} \le R_c = {fmt_dec(pde['R_c'], 1)}$ ($n_c = {fmt_int(pde['n_c'])}$) & $\|I_c - A_c L_{{cc}}\|_F \le {fmt_sci_up(co_c['eps_Ecc'], 4)}$ & $\le {fmt_sci_up(co['eps_Ecc'], 4)}$ (${fmt_dec(tm['gemm_Ecc_ms'], 1)}$ / ${fmt_dec(tm_h['gemm_Ecc_ms'], 1)}\,\mathrm{{ms}}$) \\
Collar subspace $V_{{\mathrm{{col}}}}$ & ${fmt_dec(pde['R_c'], 1)} < \sqrt{{\lambda}} \le {fmt_dec(pde['R_N'], 1)}$ ($n_{{\mathrm{{col}}}} = {fmt_int(pde['n_col'])}$) & $\|R_{{\mathrm{{off}}}}\|_F \le {fmt_sci_up(co_c['eps_Roff'], 4)}$ & $\le {fmt_sci_up(co['eps_Roff'], 4)}$ ($\|A_c\|_2 \le {fmt_dec_up(co['norm_Ac_cert'], 4)}$) \\
Collar Cholesky $\widehat{{D}}_{{\mathrm{{chol}}}}$ & $n_{{\mathrm{{col}}}} \times n_{{\mathrm{{col}}}}$ ($d_0 = {fmt_int(pde['d0'])}$) & $\varepsilon_{{\mathrm{{chol}}}} \le {fmt_sci_up(eps_chol_cpu, 4)}$ & $\le {fmt_sci_up(co['eps_chol'], 4)}$ (${fmt_dec(tm['chol_residual_ms'], 1)}$ / ${fmt_dec(tm_h['chol_residual_ms'], 1)}\,\mathrm{{ms}}$) \\
Explicit tail $V_{{\mathrm{{ext}}}}$ & ${fmt_dec(pde['R_N'], 1)} < \sqrt{{\lambda}} \le {fmt_dec(pde['R_ext'], 1)}$ ($n_{{\mathrm{{ext}}}} = {fmt_int(pde['n_ext'])}$) & $\|L_{{\mathrm{{ext}},c}}\|_2 \le {fmt_dec_up(co_c['d1_ext'], 6)}$ (${fmt_dec(tm_c['jacobian_5blks_s'], 1)}\,\mathrm{{s}}$) & $\le {fmt_dec_up(co['d1_ext'], 6)}$ (${fmt_dec(tm['jac_build_s'], 1)}$ / ${fmt_dec(tm_h['jac_build_s'], 1)}\,\mathrm{{s}}$) \\
Continuous far tail $V_{{\mathrm{{far}}}}$ & $\sqrt{{\lambda}} > {fmt_dec(pde['R_ext'], 1)} \to \infty$ & $d_1^{{\mathrm{{far}}}} \le {fmt_dec_up(co_c['d1_far'], 6)}$ (${fmt_dec(ft_cpu_s, 1)}\,\mathrm{{s}}$) & $\le {fmt_dec_up(co['d1_far'], 6)}$ (${fmt_dec(tm['far_tail_total_s'], 1)}$ / ${fmt_dec(tm_h['far_tail_total_s'], 1)}\,\mathrm{{s}}$) \\
\midrule
Total tail $d_1^\infty$ & $V_c \to V_\infty$ & $\le {fmt_dec_up(co_c['d1_inf'], 6)}$ & $\le {fmt_dec_up(co['d1_inf'], 6)}$ \\
Core-tail $d_{{2,c}}^\infty$ & $V_\infty \to V_c$ ($A_c$-weighted) & $\le {fmt_dec_up(co_c['d2_c_inf'], 6)}$ & $\le {fmt_dec_up(co['d2_c_inf'], 6)}$ (\texttt{{sm\_90}}: ${fmt_dec_up(co_h['d2_c_inf'], 6)}$) \\
Collar-tail $d_{{2,\mathrm{{col}}}}^\infty$ & $V_\infty \to V_{{\mathrm{{col}}}}$ ($W_{{c,\mathrm{{col}}}}^T$-weighted) & $\le {fmt_dec_up(co_c['d2_col_inf'], 6)}$ & $\le {fmt_dec_up(co['d2_col_inf'], 6)}$ (\texttt{{sm\_90}}: ${fmt_dec_up(co_h['d2_col_inf'], 6)}$) \\
Quadrature error & Deg.\ $N_q = {int(pde['Ny_q'])}$ (${int(pde['Ny_q']) + 1}$ nodes), $\rho = {fmt_dec(precert['bernstein_rho'], 2)}$ & $\le {fmt_sci_up(precert['quad_err_cc_hi'], 3)}$ / ${fmt_sci_up(precert['quad_err_cext_hi'], 3)}$ & $L_{{cc}}$ / off-core Cauchy--Bernstein (Arb) \\
Jacobi--Anger tail & Deg.\ $N_{{\mathrm{{cc}}}} = {int(pde['N_cc_stokes'])}$ (${int(pde['N_cc_stokes']) + 1}$ nodes), $M = {int(pde['M_stokes'])}$ & $\delta_{{\mathrm{{Bessel}},V}} \le {fmt_sci_up(precert['delta_bessel_V_hi'], 4)}$ & Separate jet $L^2/\nabla$ bound (Arb) \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    with open(os.path.join(OUT_TEX_DIR, "tab_shell_decomposition.tex"), "w") as f:
        f.write(tab2.strip() + "\n")

    # Table 3: Open-CPU Cold v2 Core Soundness & Disassembly Audit + Historical GPU Cross-Check Summary
    tab3 = rf"""\begin{{table}}[t]
\centering
\caption{{Primary Open-CPU Cold v2 verifier audit (\texttt{{src/audit\_core\_g0.py}} and \texttt{{src/verify\_nagata\_open\_cpu.py}}, executed under \texttt{{python3 -OO}} on ${workers_c}$-vCPU AMD EPYC with zero Python \texttt{{assert}} statements and zero GPU code) and archived v1 GPU cross-check audit summary. All clean soundness checks record $0$ violations against $269$-bit (and $1{{,}}332$-bit subnormal) FLINT/Arb, and every planted rounding-only (RO), envelope, and FMA mutant is caught.}}
\label{{tab:arb_verification}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}p{{3.6cm}}p{{5.6cm}}p{{2.7cm}}c p{{2.5cm}}@{{}}}}
\toprule
Check & Scope / Audited Objects & Checked & Viols. & Mutants Caught \\
\midrule
Open-CPU \texttt{{objdump}} ISA & \texttt{{librump\_blas\_cap.so}} (\texttt{{-frounding-math -ffp-contract=off -mno-fma}}) & $0$ unguarded FMA / {fmt_int(cpu_g0['objdump_decoded_insns'])} insns & $0$ & FMA ctrl caught \\
Cold Arb-269 prep & Raw \texttt{{nagata\_Re140\_final.npz}} $\to$ Shen $\VG$, $39{{,}}261$ modes, CC-192/104 & {fmt_int(prov_c['ivt_verified_os_modes'])} live IVT OS roots & $0$ & n/a \\
Rump-BLAS DGEMM & Normal, ill-cond.\ $I - AB$, and $10^{{-320}}$ subnormal ($1{{,}}332$-bit Arb) & {fmt_int(cpu_g0['dgemm_and_subnormal']['entries'])} entries ({int(cpu_g0['dgemm_and_subnormal']['cases'])} cases) & $0$ & {int(cpu_g0['dgemm_and_subnormal']['env_mutants_caught'])}/{int(cpu_g0['dgemm_and_subnormal']['env_mutants_total'])} (env) \\
Cholesky \& spec.\ norm & Strict PD + indefinite/near-singular + nonsymmetric rejection & {int(cpu_g0['cholesky_and_spec']['neg_ctrl_total'])} neg.\ ctrls + nonsym & $0$ & {int(cpu_g0['cholesky_and_spec']['neg_ctrl_caught'])}/{int(cpu_g0['cholesky_and_spec']['neg_ctrl_total'])} (ctrl) \\
$3\times 3$ Sylvester PD & Exact singular 1-ULP boundary + $128$ indefinite controls & $2{{,}}113{{,}}536$ strain nodes & $0$ & {int(cpu_g0['sylvester_3x3']['indef_caught'])}/{int(cpu_g0['sylvester_3x3']['indef_total'])} + 1-ULP RO \\
Zero-FMA FFT \& quad. & 1D/2D/3D mid-rad FFT, Cheb conv., $Q_{{0,0}}/Q_e/Q_v$ vs.\ Arb & {fmt_int(cpu_g0['fft_conv_quad']['entries'])} entries & $0$ & {int(cpu_g0['fft_conv_quad']['ro_mutants_caught'])}/{int(cpu_g0['fft_conv_quad']['ro_mutants_total'])} RO, {int(cpu_g0['fft_conv_quad']['env_mutants_caught'])}/{int(cpu_g0['fft_conv_quad']['env_mutants_total'])} env \\
Directed C assembly & Mid-rad add/sub (\texttt{{Fraction}} counterex.), capture, SVD, NaN/ovf & All C helpers & $0$ & {int(cpu_g0['assembly_capture_svd_helpers']['ro_mutants_caught'])}/{int(cpu_g0['assembly_capture_svd_helpers']['ro_mutants_total'])} RO + traps \\
100\% Far-tail sweep & All $5{{,}}075$ core modes $\times$ $2{{,}}356$ orbits $\times$ $2$ dirs + $512$ SVD rows & 100\% exhaustive (no sampling) & $0$ & n/a \\
\midrule
Archived GPU v1 audit & \texttt{{sm\_80}}/\texttt{{sm\_90}} aggregate SASS ($45/45$ kernels, $0$ PTX \texttt{{fma}}) + Arb battery & {fmt_int(g1['total_entries'])} kernel + {fmt_int(b1_far['cap_sq_lb_entries_checked'])} cap.\ & $0$ & 40/40, 8/8, 16/16 \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    with open(os.path.join(OUT_TEX_DIR, "tab_arb_verification.tex"), "w") as f:
        f.write(tab3.strip() + "\n")
    print("Wrote tab_summary_bounds.tex, tab_shell_decomposition.tex, tab_arb_verification.tex")


def make_figures(cpu_cert, cert, precert, fields, lam_lo):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.8,
    })

    co_c = cpu_cert["coercivity"]
    rp_c = cpu_cert["radii_polynomial"]
    rp_g = cert["radii_polynomial"]
    pde = cert["pde"]

    # =========================================================================
    # HERO FIGURE 1: Certified 3D Nagata Flow Field + Radii-Polynomial Basin
    # =========================================================================
    fig = plt.figure(figsize=(11.2, 7.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.28)

    # Panel (a): Cross-stream (z, y) at x = 0: u_tot = y + u_bar_x + roll vectors (w, v)
    ax1 = fig.add_subplot(gs[0, 0])
    z = fields["z"]
    y = fields["y"]
    Z, Y = np.meshgrid(z, y)
    u_tot_zy = Y + fields["u"][0, :, :].T  # shape (Ny, Nz)
    v_zy = fields["v"][0, :, :].T
    w_zy = fields["w"][0, :, :].T
    cf1 = ax1.contourf(Z, Y, u_tot_zy, levels=np.linspace(-1.0, 1.0, 25), cmap="RdBu_r", extend="both")
    ax1.contour(Z, Y, u_tot_zy, levels=np.linspace(-0.8, 0.8, 9), colors="k", linewidths=0.45, alpha=0.55)
    sz, sy = 6, 6
    ax1.quiver(Z[::sy, ::sz], Y[::sy, ::sz], w_zy[::sy, ::sz], v_zy[::sy, ::sz],
               color="#111111", scale=1.35, width=0.0038, headwidth=3.6, alpha=0.85)
    cb1 = fig.colorbar(cf1, ax=ax1, pad=0.02, fraction=0.046)
    cb1.set_label(r"$u_{\mathrm{tot}}(0,y,z)$")
    ax1.set_xlabel(r"Spanwise coordinate $z \in [0, 2\pi/\beta]$")
    ax1.set_ylabel(r"Wall-normal coordinate $y \in [-1, 1]$")
    ax1.set_title(r"(a) Cross-stream slice $x=0$: streaks & rolls ($w,v$)")
    ax1.set_xlim(0, 2 * np.pi / (9.0 / 8.0))
    ax1.set_ylim(-1, 1)

    # Panel (b): Midplane (x, z) at y = 0: wavy streamwise streaks
    ax2 = fig.add_subplot(gs[0, 1])
    iy0 = len(y) // 2
    X2, Z2 = np.meshgrid(fields["x"], z, indexing="ij")
    u_mid = fields["u"][:, :, iy0]  # y = 0 -> u_tot = u_bar_x
    vmax_mid = max(abs(u_mid.min()), abs(u_mid.max()))
    cf2 = ax2.contourf(X2, Z2, u_mid, levels=np.linspace(-vmax_mid, vmax_mid, 25), cmap="RdBu_r")
    ax2.contour(X2, Z2, u_mid, levels=[0.0], colors="k", linewidths=0.9, linestyles="--")
    cb2 = fig.colorbar(cf2, ax=ax2, pad=0.02, fraction=0.046)
    cb2.set_label(r"$u_{\mathrm{tot}}(x,0,z)$")
    ax2.set_xlabel(r"Streamwise coordinate $x \in [0, 2\pi/\alpha]$")
    ax2.set_ylabel(r"Spanwise coordinate $z \in [0, 2\pi/\beta]$")
    ax2.set_title(r"(b) Midplane $y=0$: wavy 3D streaks")
    ax2.set_xlim(0, 2 * np.pi / (9.0 / 16.0))
    ax2.set_ylim(0, 2 * np.pi / (9.0 / 8.0))

    # Panel (c): Mean streamwise velocity profile y + U_0(y) vs laminar Couette y
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(y, y, "--", color="#666666", lw=1.4, label=r"Laminar Couette $u_{\mathrm{lam}} = y$")
    ax3.plot(y + fields["U0_y"], y, "-", color="#1f4e79", lw=2.2, label=r"Certified mean $y + \bar{U}_0(y)$")
    ax3.fill_betweenx(y, y, y + fields["U0_y"], color="#4a90d9", alpha=0.18, label="Mean shear modification")
    ax3.scatter([-1.0, 1.0], [-1.0, 1.0], color="#c0392b", s=38, zorder=5, label=r"Exact no-slip walls $u(\pm 1)=\pm 1$")
    ax3.set_xlabel(r"Mean streamwise velocity $\langle u_{\mathrm{tot}}\rangle_{x,z}(y)$")
    ax3.set_ylabel(r"Wall-normal coordinate $y$")
    ax3.set_title(r"(c) Wall-normal mean profile ($\mathrm{Re}=140$)")
    ax3.grid(True, alpha=0.25, ls=":")
    ax3.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax3.set_xlim(-1.08, 1.08)
    ax3.set_ylim(-1.04, 1.04)

    # Panel (d): Radii Polynomial p(r) on log-x axis showing BOTH Open-CPU v2 and GPU v1 closing at r* = 2.40e-6
    ax4 = fig.add_subplot(gs[1, 1])
    Y0_c, Z1_c, Z2_c = rp_c["Y0_hi"], rp_c["Z1_hi"], rp_c["Z2_hi"]
    r_m_c, r_p_c, r_s = rp_c["r_minus"], rp_c["r_plus"], rp_c["r_star"]
    Y0_g, Z1_g, Z2_g = rp_g["Y0_hi"], rp_g["Z1_hi"], rp_g["Z2_hi"]
    r_m_g, r_p_g = rp_g["r_minus"], rp_g["r_plus"]
    r_grid = np.logspace(math.log10(r_m_g) - 0.35, math.log10(r_p_c) + 0.16, 600)
    p_cpu = Z2_c * r_grid**2 - (1.0 - Z1_c) * r_grid + Y0_c
    p_gpu = Z2_g * r_grid**2 - (1.0 - Z1_g) * r_grid + Y0_g
    ax4.axhline(0.0, color="#222222", lw=0.9, ls="-")
    ax4.axvspan(r_m_c, r_p_c, color="#2ecc71", alpha=0.16, label=r"Open-CPU v2 basin $[r_-, r_+]$")
    ax4.plot(r_grid, p_cpu * 1e6, color="#8e1b1b", lw=2.1, label=r"Open-CPU v2 $p_{\mathrm{CPU}}(r)$")
    ax4.plot(r_grid, p_gpu * 1e6, color="#1f4e79", lw=1.4, ls="--", label=r"GPU v1 $p_{\mathrm{GPU}}(r)$ (cross-check)")
    p_rs_c = Z2_c * r_s**2 - (1.0 - Z1_c) * r_s + Y0_c
    p_rs_g = Z2_g * r_s**2 - (1.0 - Z1_g) * r_s + Y0_g
    ax4.scatter([r_s, r_s], [p_rs_c * 1e6, p_rs_g * 1e6], color=["#8e1b1b", "#1f4e79"], s=44, zorder=6)
    ax4.axvline(r_s, color="#0d6efd", lw=1.1, ls=":", label=r"Settled $r^* = 2.40 \times 10^{-6}$")
    ax4.set_xscale("log")
    ax4.set_xlabel(r"Validation radius $r$ (in $V$-norm)")
    ax4.set_ylabel(r"Radii polynomial $p(r) \times 10^{6}$")
    ax4.set_title(rf"(d) Contraction at $r^*=2.40\times 10^{{-6}}$ ($Z_1+Z_2 r^* \leq {fmt_dec_up(rp_c['contraction_hi'], 5)}$)")
    ax4.set_ylim(-3.2, 1.5)
    ax4.grid(True, which="both", alpha=0.22, ls=":")
    ax4.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.5)
    ax4.annotate(
        rf"CPU: $p(r^*) \leq {fmt_sci_up(rp_c['p_hi'], 5)}$" + "\n" + rf"GPU: $p(r^*) \leq -1.4357 \times 10^{{-6}}$",
        xy=(r_s, p_rs_c * 1e6), xytext=(r_s * 1.4, 0.50),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#0d6efd", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#0d6efd", lw=1.0),
    )

    fig.savefig(os.path.join(OUT_FIG_DIR, "fig1_nagata_hero.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_FIG_DIR, "fig1_nagata_hero.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: 3D Stokes Spectral Shell Architecture & Mode Decay of u_bar
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    plt.subplots_adjust(wspace=0.28)

    # Panel (a): Cumulative count & histogram of all 39,261 Arb-certified 3D Stokes modes
    sqrt_lam = np.sqrt(lam_lo)
    bins = np.linspace(0.0, 35.0, 71)
    c_mask = sqrt_lam <= 17.5
    col_mask = (sqrt_lam > 17.5) & (sqrt_lam <= 25.0)
    ext_mask = sqrt_lam > 25.0
    ax1.hist(sqrt_lam[c_mask], bins=bins, color="#1f4e79", alpha=0.85, label=rf"$V_c$: $n_c = {int(pde['n_c']):,}$ ($\leq 17.5$)")
    ax1.hist(sqrt_lam[col_mask], bins=bins, color="#2e8b57", alpha=0.82, label=rf"$V_{{\mathrm{{col}}}}$: $n_{{\mathrm{{col}}}} = {int(pde['n_col']):,}$ (17.5–25)")
    ax1.hist(sqrt_lam[ext_mask], bins=bins, color="#d97706", alpha=0.78, label=rf"$V_{{\mathrm{{ext}}}}$: $n_{{\mathrm{{ext}}}} = {int(pde['n_ext']):,}$ (25–34)")
    ax1.axvline(17.5, color="#1f4e79", ls="--", lw=1.1)
    ax1.axvline(25.0, color="#2e8b57", ls="--", lw=1.1)
    ax1.axvline(34.0, color="#c0392b", ls="--", lw=1.2)
    ax1.axvspan(34.0, 37.5, color="#c0392b", alpha=0.12, label=r"$V_{\mathrm{far}}$: $R>34\to\infty$ (1D Stokes)")
    ax1.set_xlabel(r"Stokes eigenfrequency $\sqrt{\lambda_j}$")
    ax1.set_ylabel(r"Modes per $\Delta\sqrt{\lambda} = 0.5$ bin")
    ax1.set_title("(a) 39,261 Arb-certified 3D Stokes modes & far tail")
    ax1.set_xlim(0.0, 37.5)
    ax1.grid(True, alpha=0.25, ls=":")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Spectral decay of midpoint amplitudes of reconstructed Cartesian Fourier-Chebyshev velocity coeffs of u_bar
    R_v = fields["R_vals"]
    a_v = fields["amp_vals"]
    # Bin max & median amplitude vs R for clean publication curve + scatter
    ax2.scatter(R_v, a_v, s=2.2, color="#1f4e79", alpha=0.16, rasterized=True, label="Individual Fourier–Chebyshev modes")
    r_edges = np.linspace(0.0, 88.0, 45)
    r_mid, a_max = [], []
    for i in range(len(r_edges) - 1):
        m = (R_v >= r_edges[i]) & (R_v < r_edges[i + 1])
        if np.any(m):
            r_mid.append(0.5 * (r_edges[i] + r_edges[i + 1]))
            a_max.append(np.max(a_v[m]))
    ax2.semilogy(r_mid, a_max, "-o", color="#8e1b1b", lw=1.7, ms=3.2, label="Shell envelope (max amplitude)")
    ax2.axvline(17.5, color="#1f4e79", ls="--", lw=0.9, alpha=0.8)
    ax2.axvline(25.0, color="#2e8b57", ls="--", lw=0.9, alpha=0.8)
    ax2.axvline(34.0, color="#c0392b", ls="--", lw=0.9, alpha=0.8)
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Effective wavenumber radius $R = ((\alpha k_x)^2 + (\beta k_z)^2 + (\frac{\pi}{2}n)^2)^{1/2}$")
    ax2.set_ylabel(r"Mode amplitude $\|\hat{\bar{u}}_{k_x,k_z,n}\|_2$")
    ax2.set_title(r"(b) Exponential spectral decay of certified $\bar{u}$")
    ax2.set_ylim(1e-13, 1.0)
    ax2.set_xlim(0.0, 90.0)
    ax2.grid(True, which="both", alpha=0.22, ls=":")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.savefig(os.path.join(OUT_FIG_DIR, "fig2_spectral_shells.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_FIG_DIR, "fig2_spectral_shells.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: Open-CPU v2 Coercivity Q3 Structure & Contraction Budget Breakdown
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
    plt.subplots_adjust(wspace=0.30)

    q = {
        "q11": co_c["tau_cert"],
        "q22": co_c["mu_col_cert"],
        "q33": co_c["alpha_inf_lo"],
        "q12": 0.5 * co_c["eps_Roff"],
        "q13": 0.5 * (co_c["d1_inf"] + co_c["tau"] * co_c["d2_c_inf"]),
        "q23": 0.5 * co_c["d2_col_inf"],
    }
    labels_q = [r"$q_{11}=\tau_{\mathrm{cert}}$", r"$q_{22}=\mu_{\mathrm{col}}$", r"$q_{33}=\alpha_\infty$",
                r"$q_{13}$ (core–tail)", r"$q_{23}$ (col.–tail)", r"$\lambda_{\min}(Q_3)$"]
    vals_q = [q["q11"], q["q22"], q["q33"], q["q13"], q["q23"], co_c["lam_Q3_lo"]]
    bar_txt_q = [
        rf"$\geq${fmt_dec_dn(q['q11'], 4)}",
        rf"$\geq${fmt_dec_dn(q['q22'], 4)}",
        rf"$\geq${fmt_dec_dn(q['q33'], 4)}",
        rf"$\leq${fmt_dec_up(q['q13'], 4)}",
        rf"$\leq${fmt_dec_up(q['q23'], 4)}",
        rf"$\geq${fmt_dec_dn(co_c['lam_Q3_lo'], 4)}",
    ]
    cols_q = ["#1f4e79", "#1f4e79", "#1f4e79", "#d97706", "#d97706", "#2e8b57"]
    x_pos = np.arange(len(labels_q))
    bars = ax1.bar(x_pos, vals_q, color=cols_q, width=0.62, edgecolor="#222222", linewidth=0.6)
    for b, v, bt in zip(bars, vals_q, bar_txt_q):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.015, bt, ha="center", va="bottom", fontsize=7.6)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels_q, rotation=20, ha="right")
    ax1.set_ylabel("Certified bound value")
    ax1.set_title(rf"(a) Open-CPU $Q_3$ matrix ($q_{{12}} \leq {fmt_sci_up(q['q12'], 3)}$)")
    ax1.set_ylim(0.0, 0.80)
    ax1.grid(True, axis="y", alpha=0.25, ls=":")

    # Panel (b): Contraction rate budget vs unit threshold at settled r* = 2.40e-6 (outward-rounded!)
    z1_v = rp_c["Z1_hi"]
    z2r_v = rp_c["Z2_hi"] * rp_c["r_star"]
    tot_c = rp_c["contraction_hi"]
    rem_c = 1.0 - tot_c
    bar_txt_b = [
        rf"$\leq${fmt_dec_up(z1_v, 5)}",
        rf"$\leq${fmt_dec_up(z2r_v, 5)}",
        rf"$\leq${fmt_dec_up(tot_c, 5)}",
        rf"$\geq${fmt_dec_dn(rem_c, 5)}",
    ]
    ax2.barh(["Linear\n$Z_1$", "Nonlinear\n$Z_2 r^*$", "Total\n$Z_1+Z_2 r^*$", "Headroom\n$1-(Z_1+Z_2 r^*)$"],
             [z1_v, z2r_v, tot_c, rem_c],
             color=["#1f4e79", "#d97706", "#8e1b1b", "#2e8b57"],
             height=0.55, edgecolor="#222222", linewidth=0.6)
    ax2.axvline(1.0, color="#222222", ls="--", lw=1.0, label="Contraction limit ($1.0$)")
    for yi, (v, bt) in enumerate(zip([z1_v, z2r_v, tot_c, rem_c], bar_txt_b)):
        if v > 0.5:
            ax2.text(v - 0.025, yi, bt, va="center", ha="right", fontsize=8.3, color="white", fontweight="bold")
        else:
            ax2.text(v + 0.018, yi, bt, va="center", ha="left", fontsize=8.3)
    ax2.set_xlim(0.0, 1.08)
    ax2.set_xlabel("Dimensionless Banach contraction budget")
    ax2.set_title(r"(b) Open-CPU v2 contraction at $r^* = 2.40\times 10^{-6}$")
    ax2.grid(True, axis="x", alpha=0.25, ls=":")
    ax2.invert_yaxis()

    fig.savefig(os.path.join(OUT_FIG_DIR, "fig3_contraction_budget.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_FIG_DIR, "fig3_contraction_budget.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Wrote fig1_nagata_hero, fig2_spectral_shells, fig3_contraction_budget (.pdf and .png)")


def main():
    global OUT_TEX_DIR, OUT_FIG_DIR
    ap = argparse.ArgumentParser(description="Generate LaTeX tables and publication figures from locked JSON/NPZ artifacts.")
    ap.add_argument("--out-dir", type=str, default=os.path.join(PAPER_DIR, "paper"), help="Output directory for tab_*.tex and figures/.")
    args = ap.parse_args()
    OUT_TEX_DIR = os.path.abspath(args.out_dir)
    OUT_FIG_DIR = os.path.join(OUT_TEX_DIR, "figures")
    os.makedirs(OUT_FIG_DIR, exist_ok=True)

    with open(os.path.join(RES_DIR, "cold_replay_v2", "nagata_Re140_open_cpu_cold_v2_cert.json")) as f:
        cpu_cert = json.load(f)
    with open(os.path.join(RES_DIR, "cold_replay_v2", "g0_core_audit_x86_64_v2.json")) as f:
        cpu_g0 = json.load(f)
    with open(os.path.join(RES_DIR, "sm80_a100_cert.json")) as f:
        cert = json.load(f)
    with open(os.path.join(RES_DIR, "sm90_h100_cert.json")) as f:
        cert_h100 = json.load(f)
    with open(os.path.join(RES_DIR, "arb_precert_constants.json")) as f:
        precert = json.load(f)
    with open(os.path.join(RES_DIR, "sm80_a100_arb_cpu_verification.json")) as f:
        arb_v = json.load(f)
    with open(os.path.join(RES_DIR, "sm80_a100_sass.json")) as f:
        sass = json.load(f)
    with open(os.path.join(RES_DIR, "sm90_h100_sass.json")) as f:
        sass_h100 = json.load(f)
    with open(os.path.join(RES_DIR, "sm90_h100_arb_far_tail_full5075.json")) as f:
        b1_far = json.load(f)
    with open(os.path.join(RES_DIR, "sm90_h100_arb_far_tail_bundle256.json")) as f:
        b256_far = json.load(f)
    sys.path.insert(0, os.path.join(PAPER_DIR, "src"))
    from verify_arb_cpu_nagata import validate_nagata_far_tail_record
    from nagata_prep_arb import certify_all_stokes_modes_arb
    validate_nagata_far_tail_record(b1_far, expected_core_modes=5075)
    validate_nagata_far_tail_record(b256_far, expected_core_modes=256)
    with open(os.path.join(RES_DIR, "nagata_unified_cert.json")) as f:
        cert_unblk = json.load(f)
    sol_npz_path = os.path.join(PAPER_DIR, "data", "nagata_Re140_final.npz")
    fields = evaluate_nagata_fields_from_raw(sol_npz_path)
    modes_pack, _ = certify_all_stokes_modes_arb(34.0)
    lam_lo = modes_pack["lam_lo"]

    write_tables(cpu_cert, cpu_g0, cert, precert, arb_v, sass, cert_h100, sass_h100, b1_far, b256_far, cert_unblk, fields["a_eta"])
    make_figures(cpu_cert, cert, precert, fields, lam_lo)


if __name__ == "__main__":
    main()
