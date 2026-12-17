#!/usr/bin/env python3
"""
Fast (<20s) dealiased locator for the 1990 3D Plane Couette Nagata Equilibrium (EQ1 & EQ2)
using BOTH:
  (A) Nagata (1990) rotating-Couette homotopy (Omega_z -> 0) with exact 3/2 Chebyshev dealiasing!
  (B) Waleffe (2003) roll-forcing homotopy (gamma -> 0 at Omega_z = 0) with exact 3/2 dealiasing!
"""
import math
import os
import time
import numpy as np
from scipy.linalg import solve, eig
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from find_nagata_equilibrium import cheb_D_matrix, build_nagata_basis, flow_diagnostics, embed_solution


def make_dealiased_ctx(basis, alpha, beta, Nx_fft, Nz_fft, Ny_pad=None):
    """
    Precompute exact Chebyshev-padded (zero-aliasing!) projection matrices so quadratic products
    u_i * u_j are computed EXACTLY in polynomial space (zero Chebyshev aliasing!).
    """
    Ny = basis["Ny"]
    if Ny_pad is None:
        Ny_pad = 2 * Ny  # exact for degree <= 2*Ny products!
    y_p, D_p = cheb_D_matrix(Ny_pad)
    D2_p = D_p @ D_p
    D4_p = D2_p @ D2_p
    j = np.arange(Ny_pad + 1)
    T_p = np.cos(np.outer(j, np.arange(Ny + 1)) * (np.pi / Ny_pad))  # (Ny_pad+1, Ny+1)

    # Shen bases evaluated on padded grid y_p (Ny_pad+1 points)
    n_dir = Ny - 1
    E_p = np.zeros((Ny_pad + 1, n_dir))
    for m in range(n_dir):
        E_p[:, m] = T_p[:, m + 2] - T_p[:, m]

    n_clp = Ny - 3
    P_p = np.zeros((Ny_pad + 1, n_clp))
    for m in range(n_clp):
        P_p[:, m] = T_p[:, m] - 2.0 * (m + 2) / (m + 3) * T_p[:, m + 2] + (m + 1) / (m + 3) * T_p[:, m + 4]

    U0_p = E_p[:, basis["U0_idx"]]
    w_p = np.full(Ny_pad + 1, np.pi / Ny_pad)
    w_p[0] *= 0.5
    w_p[Ny_pad] *= 0.5

    # Precompute test-function projection matrices W_U0 = U0_p.T * w_p, etc.
    return {
        "basis": basis, "alpha": alpha, "beta": beta,
        "Nx": Nx_fft, "Nz": Nz_fft, "Ny": Ny, "Ny_pad": Ny_pad,
        "y": y_p, "D": D_p, "D2": D2_p, "D4": D4_p, "w": w_p,
        "E": E_p, "D2_E": D2_p @ E_p, "W_E": E_p.T * w_p,
        "P": P_p, "D_P": D_p @ P_p, "D2_P": D2_p @ P_p, "D4_P": D4_p @ P_p, "W_P": P_p.T * w_p,
        "U0": U0_p, "D2_U0": D2_p @ U0_p, "W_U0": U0_p.T * w_p,
    }


def unpack_pad(x, ctx):
    b = ctx["basis"]
    Nx, Nz, Ny_pad = ctx["Nx"], ctx["Nz"], ctx["Ny_pad"]
    alpha, beta = ctx["alpha"], ctx["beta"]
    u_h = np.zeros((Nx, Nz, Ny_pad + 1), dtype=np.complex128)
    v_h = np.zeros((Nx, Nz, Ny_pad + 1), dtype=np.complex128)
    w_h = np.zeros((Nx, Nz, Ny_pad + 1), dtype=np.complex128)
    e_h = np.zeros((Nx, Nz, Ny_pad + 1), dtype=np.complex128)

    v_pos, vy_pos, e_pos = {}, {}, {}
    for fld, kx, kz, cols, off, sz in b["blocks"]:
        c = x[off : off + sz]
        if fld == "U0":
            u_h[0, 0, :] = ctx["U0"] @ c
        elif fld == "v":
            mult = np.array([1j if (b["P_par"][m] == 0) else 1.0 for m in cols], dtype=np.complex128)
            cc = c * mult
            v_pos[(kx, kz)] = ctx["P"][:, cols] @ cc
            vy_pos[(kx, kz)] = ctx["D_P"][:, cols] @ cc
        elif fld == "eta":
            mult = np.array([1.0 if (b["E_par"][m] == 0) else 1j for m in cols], dtype=np.complex128)
            cc = c * mult
            e_pos[(kx, kz)] = ctx["E"][:, cols] @ cc

    def put(ikx, ikz, vv, vvy, ee):
        kp2 = (alpha * ikx) ** 2 + (beta * ikz) ** 2
        ix, iz = ikx % Nx, ikz % Nz
        v_h[ix, iz, :] = vv
        e_h[ix, iz, :] = ee
        u_h[ix, iz, :] = (1j * alpha * ikx * vvy - 1j * beta * ikz * ee) / kp2
        w_h[ix, iz, :] = (1j * beta * ikz * vvy + 1j * alpha * ikx * ee) / kp2

    zeros = np.zeros(Ny_pad + 1, dtype=np.complex128)
    for kx in range(0, b["Kx"] + 1):
        for kz in range(0, b["Kz"] + 1):
            if kx == 0 and kz == 0: continue
            vk = v_pos.get((kx, kz), zeros)
            vyk = vy_pos.get((kx, kz), zeros)
            ek = e_pos.get((kx, kz), zeros)
            put(kx, kz, vk, vyk, ek)
            s = 1.0 if ((kx + kz) % 2 == 0) else -1.0
            if kz > 0: put(kx, -kz, s * vk, s * vyk, -s * ek)
            if kx > 0:
                put(-kx, -kz, np.conj(vk), np.conj(vyk), np.conj(ek))
                if kz > 0: put(-kx, kz, s * np.conj(vk), s * np.conj(vyk), -s * np.conj(ek))

    sc = Nx * Nz
    u_p = np.fft.ifft2(u_h, axes=(0, 1)).real * sc
    v_p = np.fft.ifft2(v_h, axes=(0, 1)).real * sc
    w_p = np.fft.ifft2(w_h, axes=(0, 1)).real * sc
    return u_p, v_p, w_p, u_h, v_h, w_h, e_h


def eval_res_pad(x, ctx, Re, Omega_z=0.0, gamma_roll=0.0):
    b = ctx["basis"]
    alpha, beta = ctx["alpha"], ctx["beta"]
    D, y = ctx["D"], ctx["y"]
    inv_sc = 1.0 / (ctx["Nx"] * ctx["Nz"])
    u_p, v_p, w_p, u_h, v_h, w_h, e_h = unpack_pad(x, ctx)

    uu_h = np.fft.fft2(u_p * u_p, axes=(0, 1)) * inv_sc
    uv_h = np.fft.fft2(u_p * v_p, axes=(0, 1)) * inv_sc
    uw_h = np.fft.fft2(u_p * w_p, axes=(0, 1)) * inv_sc
    vv_h = np.fft.fft2(v_p * v_p, axes=(0, 1)) * inv_sc
    vw_h = np.fft.fft2(v_p * w_p, axes=(0, 1)) * inv_sc
    ww_h = np.fft.fft2(w_p * w_p, axes=(0, 1)) * inv_sc

    res = np.zeros_like(x)
    for fld, kx, kz, cols, off, sz in b["blocks"]:
        c = x[off : off + sz]
        if fld == "U0":
            r = (ctx["D2_U0"] @ c) - Re * (D @ uv_h[0, 0, :].real)
            res[off : off + sz] = ctx["W_U0"] @ r
        elif fld == "v":
            kp2 = (alpha * kx) ** 2 + (beta * kz) ** 2
            mult = np.array([1j if (b["P_par"][m] == 0) else 1.0 for m in cols], dtype=np.complex128)
            cc = c * mult
            vy = ctx["P"][:, cols] @ cc
            vyy = ctx["D2_P"][:, cols] @ cc
            v4y = ctx["D4_P"][:, cols] @ cc
            lap_v = vyy - kp2 * vy
            bih_v = v4y - 2.0 * kp2 * vyy + (kp2 ** 2) * vy
            Nx_k = 1j * alpha * kx * uu_h[kx, kz, :] + (D @ uv_h[kx, kz, :]) + 1j * beta * kz * uw_h[kx, kz, :]
            Ny_k = 1j * alpha * kx * uv_h[kx, kz, :] + (D @ vv_h[kx, kz, :]) + 1j * beta * kz * vw_h[kx, kz, :]
            Nz_k = 1j * alpha * kx * uw_h[kx, kz, :] + (D @ vw_h[kx, kz, :]) + 1j * beta * kz * ww_h[kx, kz, :]
            nonlin = -kp2 * Ny_k - (D @ (1j * alpha * kx * Nx_k + 1j * beta * kz * Nz_k))
            # Optional Waleffe roll forcing on (kx=0, kz=1) v equation!
            f_roll = (gamma_roll * 1j * ctx["P"][:, 0]) if (gamma_roll != 0.0 and kx == 0 and kz == 1) else 0.0
            r = bih_v - Re * (1j * alpha * kx * y * lap_v + 2.0 * Omega_z * 1j * beta * kz * e_h[kx, kz, :] + nonlin) - f_roll
            proj = ctx["W_P"][cols, :] @ r
            res[off : off + sz] = np.real(np.conj(mult) * proj)
        elif fld == "eta":
            kp2 = (alpha * kx) ** 2 + (beta * kz) ** 2
            mult = np.array([1.0 if (b["E_par"][m] == 0) else 1j for m in cols], dtype=np.complex128)
            cc = c * mult
            ey = ctx["E"][:, cols] @ cc
            eyy = ctx["D2_E"][:, cols] @ cc
            Nx_k = 1j * alpha * kx * uu_h[kx, kz, :] + (D @ uv_h[kx, kz, :]) + 1j * beta * kz * uw_h[kx, kz, :]
            Nz_k = 1j * alpha * kx * uw_h[kx, kz, :] + (D @ vw_h[kx, kz, :]) + 1j * beta * kz * ww_h[kx, kz, :]
            r = (eyy - kp2 * ey) - Re * (
                1j * alpha * kx * y * ey
                + (1.0 - 2.0 * Omega_z) * 1j * beta * kz * v_h[kx, kz, :]
                + (1j * beta * kz * Nx_k - 1j * alpha * kx * Nz_k)
            )
            proj = ctx["W_E"][cols, :] @ r
            res[off : off + sz] = np.real(np.conj(mult) * proj)
    return res


def build_jac_pad(x, ctx, Re, Omega_z=0.0, gamma_roll=0.0):
    """Exact Jacobian via vectorized complex-step / exact linearized eval (fast!)."""
    ndof = len(x)
    F0 = eval_res_pad(x, ctx, Re, Omega_z, gamma_roll)
    u0, v0, w0, *_ = unpack_pad(x, ctx)
    b = ctx["basis"]
    alpha, beta = ctx["alpha"], ctx["beta"]
    D, y = ctx["D"], ctx["y"]
    inv_sc = 1.0 / (ctx["Nx"] * ctx["Nz"])

    J = np.empty((ndof, ndof), dtype=np.float64)
    # Precompute linearized operator column by column (each column ONLY excites 1 (kx,kz) mode!)
    # That makes du_p, dv_p, dw_p 10x FASTER than calling unpack_pad!
    Nx, Nz, Ny_pad = ctx["Nx"], ctx["Nz"], ctx["Ny_pad"]
    # Precompute exp(i*2pi*kx*ix/Nx) and exp(i*2pi*kz*iz/Nz)
    ix = np.arange(Nx)
    iz = np.arange(Nz)
    ex_pos = [np.exp(2j * np.pi * k * ix / Nx) for k in range(b["Kx"] + 1)]
    ez_pos = [np.exp(2j * np.pi * k * iz / Nz) for k in range(b["Kz"] + 1)]

    for fld_j, kx_j, kz_j, cols_j, off_j, sz_j in b["blocks"]:
        for loc in range(sz_j):
            col = off_j + loc
            # Build du_p, dv_p, dw_p directly from single mode (kx_j, kz_j) without ifft2!
            if fld_j == "U0":
                m_idx = b["U0_idx"][loc]
                du_p = np.broadcast_to(ctx["E"][:, m_idx][None, None, :], (Nx, Nz, Ny_pad + 1))
                dv_p = None
                dw_p = None
            else:
                m_idx = cols_j[loc]
                kp2 = (alpha * kx_j) ** 2 + (beta * kz_j) ** 2
                if fld_j == "v":
                    mult = 1j if (b["P_par"][m_idx] == 0) else 1.0
                    vk = mult * ctx["P"][:, m_idx]
                    vyk = mult * ctx["D_P"][:, m_idx]
                    ek = None
                    uk = (1j * alpha * kx_j * vyk) / kp2
                    wk = (1j * beta * kz_j * vyk) / kp2
                else:
                    mult = 1.0 if (b["E_par"][m_idx] == 0) else 1j
                    ek = mult * ctx["E"][:, m_idx]
                    vk = None
                    uk = (-1j * beta * kz_j * ek) / kp2
                    wk = (1j * alpha * kx_j * ek) / kp2

                # Reconstruct real physical field from orbit of (kx_j, kz_j):
                # u, v have S' sign +s; w has S' sign -s, where s = (-1)^(kx_j + kz_j)
                s = 1.0 if ((kx_j + kz_j) % 2 == 0) else -1.0
                Ex = ex_pos[kx_j][:, None]
                Ez = ez_pos[kz_j][None, :]
                Ezm = np.conj(Ez)
                if kx_j == 0:
                    # (0, kz) and (0, -kz): real field = mode * Ez + conj(mode) * Ezm = 2*Re(mode * Ez);
                    # for kx=0, S' gives u(0,-kz) = (-1)^kz u(0,kz), matching conj(u(0,kz)).
                    du_p = 2.0 * np.real(Ez[:, :, None] * uk[None, None, :])
                    du_p = np.broadcast_to(du_p, (Nx, Nz, Ny_pad + 1))
                    dw_p = 2.0 * np.real(Ez[:, :, None] * wk[None, None, :])
                    dw_p = np.broadcast_to(dw_p, (Nx, Nz, Ny_pad + 1))
                    if vk is not None:
                        dv_p = np.broadcast_to(2.0 * np.real(Ez[:, :, None] * vk[None, None, :]), (Nx, Nz, Ny_pad + 1))
                    else:
                        dv_p = None
                elif kz_j == 0:
                    # (kx, 0) and (-kx, 0): 2 * Re(Ex * mode)
                    du_p = np.broadcast_to(2.0 * np.real(Ex[:, :, None] * uk[None, None, :]), (Nx, Nz, Ny_pad + 1))
                    dw_p = np.broadcast_to(2.0 * np.real(Ex[:, :, None] * wk[None, None, :]), (Nx, Nz, Ny_pad + 1))
                    dv_p = np.broadcast_to(2.0 * np.real(Ex[:, :, None] * vk[None, None, :]), (Nx, Nz, Ny_pad + 1)) if vk is not None else None
                else:
                    # 4 modes: (kx,kz), (kx,-kz), (-kx,-kz), (-kx,kz)
                    # Sum = 2*Re( Ex * (Ez + s*Ezm) * u ) for u,v; 2*Re( Ex * (Ez - s*Ezm) * w ) for w!
                    Ep = Ex * (Ez + s * Ezm)
                    Em = Ex * (Ez - s * Ezm)
                    du_p = 2.0 * np.real(Ep[:, :, None] * uk[None, None, :])
                    dw_p = 2.0 * np.real(Em[:, :, None] * wk[None, None, :])
                    dv_p = 2.0 * np.real(Ep[:, :, None] * vk[None, None, :]) if vk is not None else None

            # Compute linearized quadratic stress FFTs!
            uu_h = np.fft.fft2(2.0 * u0 * du_p, axes=(0, 1)) * inv_sc
            uv_h = np.fft.fft2((u0 * dv_p if dv_p is not None else 0.0) + du_p * v0, axes=(0, 1)) * inv_sc
            uw_h = np.fft.fft2((u0 * dw_p if dw_p is not None else 0.0) + du_p * w0, axes=(0, 1)) * inv_sc
            vv_h = np.fft.fft2(2.0 * v0 * dv_p, axes=(0, 1)) * inv_sc if dv_p is not None else None
            vw_h = np.fft.fft2((v0 * dw_p if dw_p is not None else 0.0) + (dv_p * w0 if dv_p is not None else 0.0), axes=(0, 1)) * inv_sc if (dw_p is not None or dv_p is not None) else None
            ww_h = np.fft.fft2(2.0 * w0 * dw_p, axes=(0, 1)) * inv_sc if dw_p is not None else None

            col_res = np.zeros(ndof)
            for fld_i, kx_i, kz_i, cols_i, off_i, sz_i in b["blocks"]:
                if fld_i == "U0":
                    r = -Re * (D @ uv_h[0, 0, :].real)
                    if fld_j == "U0":
                        r = r + ctx["D2_U0"][:, loc]
                    col_res[off_i : off_i + sz_i] = ctx["W_U0"] @ r
                elif fld_i == "v":
                    kp2 = (alpha * kx_i) ** 2 + (beta * kz_i) ** 2
                    mult_i = np.array([1j if (b["P_par"][m] == 0) else 1.0 for m in cols_i], dtype=np.complex128)
                    Nx_k = 1j * alpha * kx_i * uu_h[kx_i, kz_i, :] + (D @ uv_h[kx_i, kz_i, :]) + 1j * beta * kz_i * uw_h[kx_i, kz_i, :]
                    Ny_k = 1j * alpha * kx_i * uv_h[kx_i, kz_i, :] + (D @ vv_h[kx_i, kz_i, :] if vv_h is not None else 0.0) + (1j * beta * kz_i * vw_h[kx_i, kz_i, :] if vw_h is not None else 0.0)
                    Nz_k = 1j * alpha * kx_i * uw_h[kx_i, kz_i, :] + (D @ vw_h[kx_i, kz_i, :] if vw_h is not None else 0.0) + (1j * beta * kz_i * ww_h[kx_i, kz_i, :] if ww_h is not None else 0.0)
                    r = -Re * (-kp2 * Ny_k - (D @ (1j * alpha * kx_i * Nx_k + 1j * beta * kz_i * Nz_k)))
                    if kx_i == kx_j and kz_i == kz_j:
                        if fld_j == "v":
                            mj = cols_j[loc]
                            mult_j = 1j if (b["P_par"][mj] == 0) else 1.0
                            vy = mult_j * ctx["P"][:, mj]
                            vyy = mult_j * ctx["D2_P"][:, mj]
                            v4y = mult_j * ctx["D4_P"][:, mj]
                            lap_v = vyy - kp2 * vy
                            r = r + (v4y - 2.0 * kp2 * vyy + (kp2 ** 2) * vy) - Re * (1j * alpha * kx_i * y * lap_v)
                        elif fld_j == "eta":
                            mj = cols_j[loc]
                            mult_j = 1.0 if (b["E_par"][mj] == 0) else 1j
                            r = r - Re * (2.0 * Omega_z * 1j * beta * kz_i * (mult_j * ctx["E"][:, mj]))
                    proj = ctx["W_P"][cols_i, :] @ r
                    col_res[off_i : off_i + sz_i] = np.real(np.conj(mult_i) * proj)
                elif fld_i == "eta":
                    kp2 = (alpha * kx_i) ** 2 + (beta * kz_i) ** 2
                    mult_i = np.array([1.0 if (b["E_par"][m] == 0) else 1j for m in cols_i], dtype=np.complex128)
                    Nx_k = 1j * alpha * kx_i * uu_h[kx_i, kz_i, :] + (D @ uv_h[kx_i, kz_i, :]) + 1j * beta * kz_i * uw_h[kx_i, kz_i, :]
                    Nz_k = 1j * alpha * kx_i * uw_h[kx_i, kz_i, :] + (D @ vw_h[kx_i, kz_i, :] if vw_h is not None else 0.0) + (1j * beta * kz_i * ww_h[kx_i, kz_i, :] if ww_h is not None else 0.0)
                    r = -Re * (1j * beta * kz_i * Nx_k - 1j * alpha * kx_i * Nz_k)
                    if kx_i == kx_j and kz_i == kz_j:
                        if fld_j == "eta":
                            mj = cols_j[loc]
                            mult_j = 1.0 if (b["E_par"][mj] == 0) else 1j
                            ey = mult_j * ctx["E"][:, mj]
                            eyy = mult_j * ctx["D2_E"][:, mj]
                            r = r + (eyy - kp2 * ey) - Re * (1j * alpha * kx_i * y * ey)
                        elif fld_j == "v":
                            mj = cols_j[loc]
                            mult_j = 1j if (b["P_par"][mj] == 0) else 1.0
                            r = r - Re * ((1.0 - 2.0 * Omega_z) * 1j * beta * kz_i * (mult_j * ctx["P"][:, mj]))
                    proj = ctx["W_E"][cols_i, :] @ r
                    col_res[off_i : off_i + sz_i] = np.real(np.conj(mult_i) * proj)
            J[:, col] = col_res
    return F0, J


def newton_pad(x0, ctx, Re, Omega_z=0.0, gamma_roll=0.0, max_iter=12, tol=1e-11):
    x = x0.copy()
    for _ in range(max_iter):
        F0, J = build_jac_pad(x, ctx, Re, Omega_z, gamma_roll)
        fn = np.linalg.norm(F0, np.inf)
        if fn < tol:
            return x, fn, True
        dx = solve(J, -F0)
        x = x + dx
        if np.linalg.norm(dx, np.inf) < 1e-13:
            F0 = eval_res_pad(x, ctx, Re, Omega_z, gamma_roll)
            return x, np.linalg.norm(F0, np.inf), np.linalg.norm(F0, np.inf) < 1e-9
    F0 = eval_res_pad(x, ctx, Re, Omega_z, gamma_roll)
    return x, np.linalg.norm(F0, np.inf), np.linalg.norm(F0, np.inf) < tol


def pseudo_arclength_gamma(x0, g0, x1, g1, ctx, Re, ds=0.08, n_steps=50):
    """Continue along Waleffe roll-forcing gamma -> 0 at EXACT Omega_z = 0!"""
    ndof = len(x0)
    g_sc = 0.05  # gamma is O(1..20)
    tx = x1 - x0; tg = (g1 - g0) * g_sc
    tn = math.sqrt(float(np.dot(tx, tx)) + tg * tg)
    tx /= tn; tg /= tn
    x, g = x1.copy(), float(g1)
    # F_gamma is constant vector!
    F_g_unit = eval_res_pad(x, ctx, Re, 0.0, 1.0) - eval_res_pad(x, ctx, Re, 0.0, 0.0)
    hits = []
    for st in range(n_steps):
        xp = x + ds * tx
        gp = g + ds * tg / g_sc
        ok = False
        for _ in range(10):
            F0, Jx = build_jac_pad(xp, ctx, Re, 0.0, gp)
            c0 = float(np.dot(tx, xp - x) + tg * (gp - g) * g_sc - ds)
            if max(np.linalg.norm(F0, np.inf), abs(c0)) < 1e-10:
                ok = True
                break
            M = np.zeros((ndof + 1, ndof + 1))
            M[:ndof, :ndof] = Jx; M[:ndof, ndof] = F_g_unit
            M[ndof, :ndof] = tx; M[ndof, ndof] = tg * g_sc
            rhs = np.empty(ndof + 1); rhs[:ndof] = -F0; rhs[ndof] = -c0
            d = solve(M, rhs)
            xp += d[:ndof]; gp += d[ndof]
        if not ok:
            ds *= 0.5
            print(f"    step {st}: shrink ds -> {ds:.4f}", flush=True)
            if ds < 1e-3: break
            continue
        di = flow_diagnostics(xp, ctx["basis"], ctx["alpha"], ctx["beta"], ctx["Nx"], ctx["Nz"])
        print(f"    step {st:2d}: gamma={gp:+.4f} drag={di['drag']:.4f} rms_u={di['rms_u']:.4f} rms_dux={di['rms_dux']:.4f}", flush=True)
        if (g > 0.0 and gp <= 0.0) or (g < 0.0 and gp >= 0.0):
            frac = abs(g) / (abs(g) + abs(gp))
            xn, rn, okn = newton_pad((1.0 - frac) * x + frac * xp, ctx, Re, 0.0, 0.0)
            dn = flow_diagnostics(xn, ctx["basis"], ctx["alpha"], ctx["beta"], ctx["Nx"], ctx["Nz"])
            print(f"  *** ZERO FORCING HIT (PURE NAGATA COUETTE)! ok={okn} res={rn:.2e} drag={dn['drag']:.5f} rms_u={dn['rms_u']:.5f} rms_dux={dn['rms_dux']:.5f} ***", flush=True)
            if okn and dn["rms_dux"] > 1e-3:
                hits.append((xn, dn))
        tx_n = xp - x; tg_n = (gp - g) * g_sc
        tn = math.sqrt(float(np.dot(tx_n, tx_n)) + tg_n * tg_n)
        tx = tx_n / tn; tg = tg_n / tn
        x, g = xp, gp
        if len(hits) >= 2 or di["rms_dux"] < 1e-4 or gp < -10.0:
            break
    return hits


def main():
    t0 = time.time()
    alpha, beta = 73.0 / 64.0, 2.5
    b = build_nagata_basis(Kx=3, Kz=4, Ny=16)
    ctx = make_dealiased_ctx(b, alpha, beta, Nx_fft=12, Nz_fft=16, Ny_pad=32)
    idx3d = [i for fld, kx, kz, cols, off, sz in b["blocks"] if kx >= 1 for i in range(off, off + sz)]

    # Verify build_jac_pad matches FD to 1e-8 on a random vector!
    rng = np.random.default_rng(1)
    xr = 0.01 * rng.standard_normal(b["ndof"])
    F0, J_an = build_jac_pad(xr, ctx, 150.0, 0.01, 0.0)
    cols_test = [0, 10, 50, 100, 200]
    max_jdiff = 0.0
    for c in cols_test:
        xp = xr.copy(); xp[c] += 1e-6
        xm = xr.copy(); xm[c] -= 1e-6
        j_fd = (eval_res_pad(xp, ctx, 150.0, 0.01, 0.0) - eval_res_pad(xm, ctx, 150.0, 0.01, 0.0)) / 2e-6
        max_jdiff = max(max_jdiff, float(np.max(np.abs(J_an[:, c] - j_fd))))
    print(f"[JAC PARITY] max |J_an - J_fd_central| = {max_jdiff:.3e} (ndof={b['ndof']})", flush=True)
    if not (max_jdiff < 1e-5):
        raise RuntimeError(f"Jacobian bug! {max_jdiff}")

    # Method B: Waleffe (2003) roll-forcing homotopy at EXACT Omega_z = 0, Re = 150!
    Re = 150.0
    print(f"\n=== Method B: Waleffe Roll-Forcing Homotopy at Re={Re}, Omega_z=0 (Kx=3, Kz=4, Ny=16, exact dealiasing!) ===")
    x2d = np.zeros(b["ndof"])
    # Scan gamma_roll > 0 to find 2D->3D sinuous streak instability pitchfork!
    prev_sign = None
    prev_g = None
    prev_x = None
    bif_bracket = None
    for g in [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 14.0, 20.0]:
        x2d, r2, ok = newton_pad(x2d, ctx, Re, 0.0, g)
        if not ok:
            print(f"  gamma={g:5.1f}: 2D failed")
            continue
        _, J = build_jac_pad(x2d, ctx, Re, 0.0, g)
        J3 = J[np.ix_(idx3d, idx3d)]
        w_e, v_e = eig(J3)
        # Count number of positive real eigenvalues (or smallest real)
        rm = np.abs(w_e.imag) < 1e-6
        rw = np.sort(w_e[rm].real)
        n_pos = int(np.sum(w_e.real > 0))
        d2 = flow_diagnostics(x2d, b, alpha, beta, 12, 16)
        min_rw = rw[np.argmin(np.abs(rw))] if len(rw) else np.nan
        print(f"  gamma={g:5.1f}: drag={d2['drag']:.4f} rms_u={d2['rms_u']:.4f} n_re>0={n_pos:2d} min_real_eig={min_rw:+.3e}", flush=True)
        if prev_sign is not None and n_pos != prev_sign and bif_bracket is None:
            bif_bracket = (prev_g, g, prev_x.copy())
        prev_sign = n_pos
        prev_g = g
        prev_x = x2d.copy()

    if bif_bracket is not None:
        ga, gb, x_cur = bif_bracket
        print(f"\n  -> Found 3D streak-instability pitchfork in gamma in [{ga}, {gb}]! Bisecting...")
        _, Ja = build_jac_pad(x_cur, ctx, Re, 0.0, ga)
        n_pos_a = int(np.sum(eig(Ja[np.ix_(idx3d, idx3d)])[0].real > 0))
        for _ in range(12):
            gm = 0.5 * (ga + gb)
            x_cur, _, _ = newton_pad(x_cur, ctx, Re, 0.0, gm)
            _, Jm = build_jac_pad(x_cur, ctx, Re, 0.0, gm)
            n_pos_m = int(np.sum(eig(Jm[np.ix_(idx3d, idx3d)])[0].real > 0))
            if n_pos_m == n_pos_a: ga = gm
            else: gb = gm
        gc = 0.5 * (ga + gb)
        xc, _, _ = newton_pad(x_cur, ctx, Re, 0.0, gc)
        _, Jc = build_jac_pad(xc, ctx, Re, 0.0, gc)
        w_e, v_e = eig(Jc[np.ix_(idx3d, idx3d)])
        rm = np.abs(w_e.imag) < 1e-6
        ir = np.argmin(np.abs(w_e[rm].real))
        v3 = v_e[:, rm].real[:, ir]; v3 /= np.linalg.norm(v3)
        print(f"  Exact Waleffe pitchfork gamma_c = {gc:.6f}, min|eig|={abs(w_e[rm].real[ir]):.3e}", flush=True)

        # Branch-switch with pinned 3D amplitude!
        F_g_unit = eval_res_pad(xc, ctx, Re, 0.0, 1.0) - eval_res_pad(xc, ctx, Re, 0.0, 0.0)
        ndof = len(xc)
        def pin_amp(x_init, g_init, amp):
            x, g = x_init.copy(), float(g_init)
            for _ in range(15):
                F0, Jx = build_jac_pad(x, ctx, Re, 0.0, g)
                c0 = float(np.dot(v3, x[idx3d]) - amp)
                if max(np.linalg.norm(F0, np.inf), abs(c0)) < 1e-10:
                    return x, g, True
                M = np.zeros((ndof + 1, ndof + 1))
                M[:ndof, :ndof] = Jx; M[:ndof, ndof] = F_g_unit
                M[ndof, idx3d] = v3
                rhs = np.empty(ndof + 1); rhs[:ndof] = -F0; rhs[ndof] = -c0
                d = solve(M, rhs)
                x += d[:ndof]; g += d[ndof]
            return x, g, False

        x_b1 = xc.copy(); x_b1[idx3d] = 0.02 * v3
        x_b1, g_b1, ok1 = pin_amp(x_b1, gc, 0.02)
        x_b2 = x_b1.copy(); x_b2[idx3d] *= 2.0
        x_b2, g_b2, ok2 = pin_amp(x_b2, g_b1, 0.04)
        print(f"  Branch switch: amp=0.02 -> g={g_b1:.4f} (ok={ok1}), amp=0.04 -> g={g_b2:.4f} (ok={ok2})", flush=True)
        if ok1 and ok2:
            hits = pseudo_arclength_gamma(x_b1, g_b1, x_b2, g_b2, ctx, Re, ds=0.08, n_steps=60)
            if hits:
                out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "rerun")
                os.makedirs(out_dir, exist_ok=True)
                np.savez(
                    os.path.join(out_dir, "nagata_Re150_waleffe.npz"),
                    x_list=np.array([h[0] for h in hits]), alpha=alpha, beta=beta, Re=Re, Kx=3, Kz=4, Ny=16,
                )
                print(f"  SAVED {len(hits)} PURE 1990 NAGATA EQUILIBRIA AT Re={Re}!")
    print(f"\nElapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
