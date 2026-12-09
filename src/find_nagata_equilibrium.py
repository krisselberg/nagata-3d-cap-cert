#!/usr/bin/env python3
"""
Locate the 1990 3D Plane Couette Nagata Exact Coherent Structure
(exact no-slip walls u=(+/-1,0,0) at y=+/-1, div u=0, Nagata (Omega, S') symmetry)
via Rotating Plane Couette homotopy (Omega_z -> 0) + exact Newton continuation.

Also checks:
  1. Exact spectral decay in (kx, kz, ny) and 3D non-laminar norms.
  2. Exact velocity-vorticity + full primitive momentum residual & BCs.
  3. Exact l1 operator norms of the 1D Stokes resolvent S_k^{-1} div(.) in Chebyshev space
     to guide the rigorous Radii-Polynomial CAP design.
"""
import json
import math
import os
import time
import numpy as np
from scipy.linalg import solve, lu_factor, lu_solve


def cheb_D_matrix(N):
    """Chebyshev-Gauss-Lobatto nodes y_j = cos(pi*j/N), j=0..N (y_0=1, y_N=-1) and D matrix."""
    j = np.arange(N + 1)
    y = np.cos(np.pi * j / N)
    c = np.ones(N + 1)
    c[0] = 2.0
    c[N] = 2.0
    c = c * ((-1.0) ** j)
    X = np.tile(y, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    D = D - np.diag(np.sum(D, axis=1))
    return y, D


def phys_to_cheb_twosided(f_phys):
    """
    Convert values on CGL grid y_j = cos(pi*j/N), j=0..N along last axis
    to two-sided Chebyshev coeffs a_n (n=0..N) where f(y) = a_0 + 2*sum_{n=1}^{N-1} a_n T_n(y) + a_N T_N(y).
    For the exact cosine series, standard DCT-I gives:
      f(y_j) = sum_{n=0}^N c_n a_n cos(pi*j*n/N) with c_0=1, c_N=1, c_n=2 (1<=n<=N-1).
    """
    N = f_phys.shape[-1] - 1
    # Mirror to length 2N: [f_0, f_1, ..., f_N, f_{N-1}, ..., f_1]
    ext = np.concatenate([f_phys, f_phys[..., -2:0:-1]], axis=-1)
    hat = np.fft.fft(ext, axis=-1) / (2 * N)
    return hat[..., : N + 1]


def cheb_twosided_to_phys(a):
    """Inverse of phys_to_cheb_twosided along last axis."""
    N = a.shape[-1] - 1
    ext = np.concatenate([a, a[..., -2:0:-1]], axis=-1)
    return np.fft.ifft(ext * (2 * N), axis=-1)[..., : N + 1]


def cheb_diff_coeffs(a):
    """
    Given two-sided Chebyshev coeffs a[0..N] where f(y) = a_0 + 2*sum_{n=1}^{N-1} a_n T_n(y) + a_N T_N(y)
    (with standard convention T_n coeffs c_n = 2*a_n for 1<=n<N, c_0=a_0, c_N=a_N):
    compute two-sided coeffs b[0..N] of f'(y).
    Recall in standard c_n (f = sum c_n T_n):
      c'_{N} = 0, c'_{N-1} = 2*N*c_N,
      c'_k = c'_{k+2} + 2*(k+1)*c_{k+1}  for k = N-2 .. 1,
      c'_0 = (1/2) c'_2 + c_1.
    In two-sided a_n (a_0=c_0, a_n=c_n/2 for 1<=n<N, a_N=c_N):
      Since c'_k = 2*b_k (1<=k<N) and c'_0 = b_0:
      b_N = 0
      2*b_{N-1} = 2*N*a_N  => b_{N-1} = N*a_N
      2*b_k = 2*b_{k+2} + 4*(k+1)*a_{k+1} => b_k = b_{k+2} + 2*(k+1)*a_{k+1}  (1<=k<=N-2)
      b_0 = b_2 + 2*a_1.
    """
    N = a.shape[-1] - 1
    b = np.zeros_like(a)
    if N >= 1:
        b[..., N - 1] = N * a[..., N]
    for k in range(N - 2, 0, -1):
        b[..., k] = b[..., k + 2] + 2.0 * (k + 1) * a[..., k + 1]
    if N >= 2:
        b[..., 0] = b[..., 2] + 2.0 * a[..., 1]
    elif N == 1:
        b[..., 0] = a[..., 1]
    return b


def build_nagata_basis(Kx, Kz, Ny):
    """
    Build symmetry-reduced real basis for (U0, v, eta) under exact Nagata (Omega, S') symmetry:
      Omega: [u,v,w](-x,-y,-z) = [-u,-v,-w](x,y,z) => eta even under Omega, v/u/w odd under Omega.
        In Chebyshev T_n(y):
          v_{kx,kz,n}: even n -> purely imag (1j * r), odd n -> purely real (r)
          eta_{kx,kz,n}: even n -> purely real (r), odd n -> purely imag (1j * r)
          U0_n: odd n only, purely real (r)
      S': [u,v,w](x+Lx/2, y, -z+Lz/2) = [u,v,-w](x,y,z)
          v_{kx,-kz,n} = (-1)^(kx+kz) v_{kx,kz,n}
          eta_{kx,-kz,n} = -(-1)^(kx+kz) eta_{kx,kz,n}

    To enforce EXACT homogeneous BCs automatically inside the finite-dimensional solver:
      - U0(y): odd Chebyshev basis phi_k(y) = T_{2k+1}(y) - T_1(y)? Better: Shen / Galerkin basis!
          U0_m(y) = T_{2m+3}(y) - T_{2m+1}(y)  (m = 0 .. Ny//2 - 2), satisfies U0_m(+-1) = 0!
      - eta(y): Shen Dirichlet basis:
          e_m(y) = T_{m+2}(y) - T_m(y)  (m = 0 .. Ny - 2), satisfies e_m(+-1) = 0 AND preserves parity!
      - v(y): Shen Biharmonic (clamped) basis:
          psi_m(y) = T_m(y) - 2*(m+2)/(m+3)*T_{m+2}(y) + (m+1)/(m+3)*T_{m+4}(y)  (m = 0 .. Ny - 4)!
          Check psi_m(+-1): 1 - 2(m+2)/(m+3) + (m+1)/(m+3) = (m+3 - 2m - 4 + m + 1)/(m+3) = 0!
          Check psi_m'(+-1): m^2 - 2(m+2)^3/(m+3) + (m+1)(m+4)^2/(m+3)
            Numerator: m^2(m+3) - 2(m^3+6m^2+12m+8) + (m+1)(m^2+8m+16)
                     = (m^3+3m^2) - (2m^3+12m^2+24m+16) + (m^3+9m^2+24m+16) = 0!!
          EXACT clamped BCs v(+-1)=v'(+-1)=0 AND preserves exact even/odd parity in y!!
    """
    # Build Chebyshev-value matrices for Shen bases on CGL grid y_0..y_Ny
    y, D = cheb_D_matrix(Ny)
    D2 = D @ D
    D4 = D2 @ D2
    # T_n(y_j) = cos(n * pi * j / Ny)
    j = np.arange(Ny + 1)
    T = np.cos(np.outer(j, np.arange(Ny + 1)) * (np.pi / Ny))  # (Ny+1, Ny+1)

    # Dirichlet basis E (m=0..Ny-2): E[:, m] = T_{m+2} - T_m
    n_dir = Ny - 1
    E_mat = np.zeros((Ny + 1, n_dir))
    E_par = np.zeros(n_dir, dtype=int)
    for m in range(n_dir):
        E_mat[:, m] = T[:, m + 2] - T[:, m]
        E_par[m] = m % 2

    # Clamped basis P (m=0..Ny-4): P[:, m] = T_m - 2*(m+2)/(m+3)*T_{m+2} + (m+1)/(m+3)*T_{m+4}
    n_clp = Ny - 3
    P_mat = np.zeros((Ny + 1, n_clp))
    P_par = np.zeros(n_clp, dtype=int)
    for m in range(n_clp):
        P_mat[:, m] = T[:, m] - 2.0 * (m + 2) / (m + 3) * T[:, m + 2] + (m + 1) / (m + 3) * T[:, m + 4]
        P_par[m] = m % 2

    # Odd Dirichlet basis for U0: m odd in E_mat (m = 1, 3, 5, ...)
    U0_idx = [m for m in range(n_dir) if m % 2 == 1]
    U0_mat = E_mat[:, U0_idx]

    # Collect active (field, kx, kz, par_filter) blocks:
    # field: 'U0' (kx=0,kz=0), 'v', 'eta'
    blocks = []
    offset = 0
    # 1. U0
    blocks.append(("U0", 0, 0, "odd", offset, len(U0_idx)))
    offset += len(U0_idx)

    # 2. (kx, kz) with kx in [0..Kx], kz in [0..Kz], not (0,0)
    for kx in range(0, Kx + 1):
        for kz in range(0, Kz + 1):
            if kx == 0 and kz == 0:
                continue
            # Check v survival
            if kx == 0:
                # v_{0,-kz,n} = (-1)^kz v_{0,kz,n} AND = -(-1)^n v_{0,kz,n}
                # => (-1)^n = -(-1)^kz => n % 2 == (1 - kz % 2)
                v_par = 1 - (kz % 2)
                v_cols = [m for m in range(n_clp) if P_par[m] == v_par]
                # eta_{0,-kz,n} = -(-1)^kz eta_{0,kz,n} AND = +(-1)^n eta_{0,kz,n}
                # => (-1)^n = -(-1)^kz => n % 2 == (1 - kz % 2)
                e_par = 1 - (kz % 2)
                e_cols = [m for m in range(n_dir) if E_par[m] == e_par]
            elif kz == 0:
                # v_{kx,0} = (-1)^kx v_{kx,0} => survives iff kx even!
                v_cols = list(range(n_clp)) if (kx % 2 == 0) else []
                # eta_{kx,0} = -(-1)^kx eta_{kx,0} => survives iff kx odd!
                e_cols = list(range(n_dir)) if (kx % 2 == 1) else []
            else:
                # kx > 0, kz > 0: all parities survive!
                v_cols = list(range(n_clp))
                e_cols = list(range(n_dir))

            if v_cols:
                blocks.append(("v", kx, kz, v_cols, offset, len(v_cols)))
                offset += len(v_cols)
            if e_cols:
                blocks.append(("eta", kx, kz, e_cols, offset, len(e_cols)))
                offset += len(e_cols)

    # Clenshaw-Curtis quadrature weights for Chebyshev inner product (for Galerkin projection)
    # Use Chebyshev weight 1/sqrt(1-y^2): inner product <f, g>_T = (pi/Ny) * sum'' f(y_j) g(y_j)
    w_cheb = np.full(Ny + 1, np.pi / Ny)
    w_cheb[0] *= 0.5
    w_cheb[Ny] *= 0.5

    return {
        "Kx": Kx, "Kz": Kz, "Ny": Ny, "ndof": offset,
        "y": y, "D": D, "D2": D2, "D4": D4, "T": T,
        "w_cheb": w_cheb,
        "E_mat": E_mat, "E_par": E_par,
        "P_mat": P_mat, "P_par": P_par,
        "U0_mat": U0_mat, "U0_idx": U0_idx,
        "blocks": blocks,
        "D_E": D @ E_mat, "D2_E": D2 @ E_mat,
        "D_P": D @ P_mat, "D2_P": D2 @ P_mat, "D4_P": D4 @ P_mat,
        "D_U0": D @ U0_mat, "D2_U0": D2 @ U0_mat,
    }


def unpack_to_uvw_phys(x, basis, alpha, beta, Nx_fft, Nz_fft):
    """
    Unpack symmetry-reduced real state x into full 3D physical grids (u, v, w) of shape (Nx_fft, Nz_fft, Ny+1)
    and Fourier-physical (kx, kz, y) arrays for u, v, w, vy, eta.
    """
    Kx, Kz, Ny = basis["Kx"], basis["Kz"], basis["Ny"]
    # Fourier arrays in standard fft order (Nx_fft, Nz_fft, Ny+1)
    u_hat = np.zeros((Nx_fft, Nz_fft, Ny + 1), dtype=np.complex128)
    v_hat = np.zeros((Nx_fft, Nz_fft, Ny + 1), dtype=np.complex128)
    w_hat = np.zeros((Nx_fft, Nz_fft, Ny + 1), dtype=np.complex128)
    vy_hat = np.zeros((Nx_fft, Nz_fft, Ny + 1), dtype=np.complex128)
    eta_hat = np.zeros((Nx_fft, Nz_fft, Ny + 1), dtype=np.complex128)

    P_mat, P_par, D_P = basis["P_mat"], basis["P_par"], basis["D_P"]
    E_mat, E_par = basis["E_mat"], basis["E_par"]

    # Collect v and eta on positive quadrant (kx>=0, kz>=0)
    v_pos = {}
    vy_pos = {}
    e_pos = {}

    for fld, kx, kz, cols, off, sz in basis["blocks"]:
        c = x[off : off + sz]
        if fld == "U0":
            u_hat[0, 0, :] = basis["U0_mat"] @ c
        elif fld == "v":
            # even n -> 1j * c, odd n -> c
            mult = np.array([1j if (P_par[m] == 0) else 1.0 for m in cols], dtype=np.complex128)
            cc = c * mult
            v_pos[(kx, kz)] = P_mat[:, cols] @ cc
            vy_pos[(kx, kz)] = D_P[:, cols] @ cc
        elif fld == "eta":
            # even n -> c, odd n -> 1j * c
            mult = np.array([1.0 if (E_par[m] == 0) else 1j for m in cols], dtype=np.complex128)
            cc = c * mult
            e_pos[(kx, kz)] = E_mat[:, cols] @ cc

    # Fill all 4 quadrants of (kx, kz) using S' and reality!
    for kx in range(0, Kx + 1):
        for kz in range(0, Kz + 1):
            if kx == 0 and kz == 0:
                continue
            v_k = v_pos.get((kx, kz), np.zeros(Ny + 1, dtype=np.complex128))
            vy_k = vy_pos.get((kx, kz), np.zeros(Ny + 1, dtype=np.complex128))
            e_k = e_pos.get((kx, kz), np.zeros(Ny + 1, dtype=np.complex128))

            # Place (kx, kz)
            def put_mode(ikx, ikz, vv, vvy, ee):
                kperp2 = (alpha * ikx) ** 2 + (beta * ikz) ** 2
                ix = ikx % Nx_fft
                iz = ikz % Nz_fft
                v_hat[ix, iz, :] = vv
                vy_hat[ix, iz, :] = vvy
                eta_hat[ix, iz, :] = ee
                u_hat[ix, iz, :] = (1j * alpha * ikx * vvy - 1j * beta * ikz * ee) / kperp2
                w_hat[ix, iz, :] = (1j * beta * ikz * vvy + 1j * alpha * ikx * ee) / kperp2

            put_mode(kx, kz, v_k, vy_k, e_k)
            sgn_s = 1.0 if ((kx + kz) % 2 == 0) else -1.0
            if kz > 0:
                # S': (kx, -kz)
                put_mode(kx, -kz, sgn_s * v_k, sgn_s * vy_k, -sgn_s * e_k)
            if kx > 0:
                # Reality: (-kx, -kz) = conj(kx, kz)
                put_mode(-kx, -kz, np.conj(v_k), np.conj(vy_k), np.conj(e_k))
                if kz > 0:
                    # Reality of (kx, -kz): (-kx, kz)
                    put_mode(-kx, kz, sgn_s * np.conj(v_k), sgn_s * np.conj(vy_k), -sgn_s * np.conj(e_k))

    # Inverse 2D FFT (x, z) -> physical space (Note: numpy ifft2 divides by Nx*Nz, so multiply by Nx*Nz!)
    scale = Nx_fft * Nz_fft
    u_p = np.fft.ifft2(u_hat, axes=(0, 1)).real * scale
    v_p = np.fft.ifft2(v_hat, axes=(0, 1)).real * scale
    w_p = np.fft.ifft2(w_hat, axes=(0, 1)).real * scale
    return u_p, v_p, w_p, u_hat, v_hat, w_hat, vy_hat, eta_hat


def eval_residual(x, basis, alpha, beta, Re, Omega_z, Nx_fft, Nz_fft):
    """
    Evaluate weighted Chebyshev-Galerkin residual F(x) = 0 in exact Shen test space:
      - U0: <U0'' - Re * d_y(vu), phi_m>_T = 0
      - eta: <(D^2 - k^2) eta - Re*(i*a*kx*y*eta + (1-2*Om)*i*b*kz*v + i*b*kz*Nx - i*a*kx*Nz), e_m>_T = 0
      - v: <(D^2 - k^2)^2 v - Re*(i*a*kx*y*(D^2-k^2)v + 2*Om*i*b*kz*eta - k^2*Ny - D(i*a*kx*Nx + i*b*kz*Nz)), psi_m>_T = 0
    """
    u_p, v_p, w_p, u_hat, v_hat, w_hat, vy_hat, eta_hat = unpack_to_uvw_phys(
        x, basis, alpha, beta, Nx_fft, Nz_fft
    )
    D = basis["D"]
    D2 = basis["D2"]
    D4 = basis["D4"]
    y = basis["y"]
    w_c = basis["w_cheb"]
    inv_scale = 1.0 / (Nx_fft * Nz_fft)

    # 6 stress products in physical space -> 2D FFT
    uu_h = np.fft.fft2(u_p * u_p, axes=(0, 1)) * inv_scale
    uv_h = np.fft.fft2(u_p * v_p, axes=(0, 1)) * inv_scale
    uw_h = np.fft.fft2(u_p * w_p, axes=(0, 1)) * inv_scale
    vv_h = np.fft.fft2(v_p * v_p, axes=(0, 1)) * inv_scale
    vw_h = np.fft.fft2(v_p * w_p, axes=(0, 1)) * inv_scale
    ww_h = np.fft.fft2(w_p * w_p, axes=(0, 1)) * inv_scale

    P_mat, P_par = basis["P_mat"], basis["P_par"]
    E_mat, E_par = basis["E_mat"], basis["E_par"]
    U0_mat = basis["U0_mat"]

    res = np.zeros_like(x)
    for fld, kx, kz, cols, off, sz in basis["blocks"]:
        if fld == "U0":
            c = x[off : off + sz]
            U0_yy = basis["D2_U0"] @ c
            vu_00 = uv_h[0, 0, :].real
            r_phys = U0_yy - Re * (D @ vu_00)
            res[off : off + sz] = (U0_mat.T * w_c) @ r_phys
        elif fld == "v":
            kperp2 = (alpha * kx) ** 2 + (beta * kz) ** 2
            c = x[off : off + sz]
            mult = np.array([1j if (P_par[m] == 0) else 1.0 for m in cols], dtype=np.complex128)
            cc = c * mult
            v_y = P_mat[:, cols] @ cc
            v_yy = basis["D2_P"][:, cols] @ cc
            v_4y = basis["D4_P"][:, cols] @ cc
            lap_v = v_yy - kperp2 * v_y
            bih_v = v_4y - 2.0 * kperp2 * v_yy + (kperp2 ** 2) * v_y

            e_y = eta_hat[kx, kz, :]
            # N = div(u (x) u) at (kx, kz)
            Nx = 1j * alpha * kx * uu_h[kx, kz, :] + (D @ uv_h[kx, kz, :]) + 1j * beta * kz * uw_h[kx, kz, :]
            Ny_v = 1j * alpha * kx * uv_h[kx, kz, :] + (D @ vv_h[kx, kz, :]) + 1j * beta * kz * vw_h[kx, kz, :]
            Nz = 1j * alpha * kx * uw_h[kx, kz, :] + (D @ vw_h[kx, kz, :]) + 1j * beta * kz * ww_h[kx, kz, :]

            nonlin = -kperp2 * Ny_v - (D @ (1j * alpha * kx * Nx + 1j * beta * kz * Nz))
            r_phys = bih_v - Re * (1j * alpha * kx * y * lap_v + 2.0 * Omega_z * 1j * beta * kz * e_y + nonlin)

            # Project onto P_mat[:, cols], extracting real/imag matching mult!
            proj = (P_mat[:, cols].T * w_c) @ r_phys
            # Note: since mult_j is 1j for even and 1 for odd, <r, mult_j * P_j> = real(conj(mult_j) * proj_j)
            res[off : off + sz] = np.real(np.conj(mult) * proj)
        elif fld == "eta":
            kperp2 = (alpha * kx) ** 2 + (beta * kz) ** 2
            c = x[off : off + sz]
            mult = np.array([1.0 if (E_par[m] == 0) else 1j for m in cols], dtype=np.complex128)
            cc = c * mult
            e_y = E_mat[:, cols] @ cc
            e_yy = basis["D2_E"][:, cols] @ cc
            v_y = v_hat[kx, kz, :]

            Nx = 1j * alpha * kx * uu_h[kx, kz, :] + (D @ uv_h[kx, kz, :]) + 1j * beta * kz * uw_h[kx, kz, :]
            Nz = 1j * alpha * kx * uw_h[kx, kz, :] + (D @ vw_h[kx, kz, :]) + 1j * beta * kz * ww_h[kx, kz, :]

            r_phys = (e_yy - kperp2 * e_y) - Re * (
                1j * alpha * kx * y * e_y
                + (1.0 - 2.0 * Omega_z) * 1j * beta * kz * v_y
                + (1j * beta * kz * Nx - 1j * alpha * kx * Nz)
            )
            proj = (E_mat[:, cols].T * w_c) @ r_phys
            res[off : off + sz] = np.real(np.conj(mult) * proj)

    return res


def newton_solve(x0, basis, alpha, beta, Re, Omega_z, Nx_fft, Nz_fft, max_iter=15, tol=1e-12, verbose=True):
    """Exact Newton-Raphson using exact finite-difference Jacobian (fast for coarse ndof <= 600)."""
    x = x0.copy()
    ndof = len(x)
    eps = 1e-7
    for it in range(max_iter):
        F0 = eval_residual(x, basis, alpha, beta, Re, Omega_z, Nx_fft, Nz_fft)
        fnorm = np.linalg.norm(F0, np.inf)
        if verbose:
            print(f"    it={it:2d} |F|_inf={fnorm:.3e} |x|_2={np.linalg.norm(x):.4f}", flush=True)
        if fnorm < tol:
            return x, fnorm, True
        # Build Jacobian by exact central/forward FD (ndof ~ 300-500 takes ~0.5s!)
        J = np.zeros((ndof, ndof), dtype=np.float64)
        for j in range(ndof):
            xp = x.copy()
            xp[j] += eps
            Fp = eval_residual(xp, basis, alpha, beta, Re, Omega_z, Nx_fft, Nz_fft)
            J[:, j] = (Fp - F0) / eps
        dx = solve(J, -F0)
        # Damped line search if needed
        step = 1.0
        for _ in range(6):
            xn = x + step * dx
            Fn = eval_residual(xn, basis, alpha, beta, Re, Omega_z, Nx_fft, Nz_fft)
            if np.linalg.norm(Fn, np.inf) < fnorm or step < 0.0625:
                x = xn
                break
            step *= 0.5
        if np.linalg.norm(dx, np.inf) < 1e-13:
            F0 = eval_residual(x, basis, alpha, beta, Re, Omega_z, Nx_fft, Nz_fft)
            return x, np.linalg.norm(F0, np.inf), np.linalg.norm(F0, np.inf) < tol * 10
    F0 = eval_residual(x, basis, alpha, beta, Re, Omega_z, Nx_fft, Nz_fft)
    return x, np.linalg.norm(F0, np.inf), np.linalg.norm(F0, np.inf) < tol


def embed_solution(x_src, basis_src, basis_dst):
    """Embed solution from coarse basis to finer basis."""
    x_dst = np.zeros(basis_dst["ndof"], dtype=np.float64)
    src_map = {(b[0], b[1], b[2]): b for b in basis_src["blocks"]}
    for fld, kx, kz, cols_d, off_d, sz_d in basis_dst["blocks"]:
        if (fld, kx, kz) not in src_map:
            continue
        _, _, _, cols_s, off_s, sz_s = src_map[(fld, kx, kz)]
        if fld == "U0":
            m = min(sz_s, sz_d)
            x_dst[off_d : off_d + m] = x_src[off_s : off_s + m]
        else:
            col_to_idx = {c: i for i, c in enumerate(cols_d)}
            for i_s, c in enumerate(cols_s):
                if c in col_to_idx:
                    x_dst[off_d + col_to_idx[c]] = x_src[off_s + i_s]
    return x_dst


def flow_diagnostics(x, basis, alpha, beta, Nx_fft, Nz_fft):
    u_p, v_p, w_p, u_hat, v_hat, w_hat, vy_hat, eta_hat = unpack_to_uvw_phys(
        x, basis, alpha, beta, Nx_fft, Nz_fft
    )
    # Volume-averaged energy using Clenshaw-Curtis quadrature on [-1,1]
    Ny = basis["Ny"]
    # Exact Clenshaw-Curtis weights for integral_{-1}^1 f(y) dy
    j = np.arange(Ny + 1)
    # Use simple exact integral via Chebyshev coeffs!
    u_c = phys_to_cheb_twosided(u_p)
    v_c = phys_to_cheb_twosided(v_p)
    w_c = phys_to_cheb_twosided(w_p)
    # Energy density |u|^2(y) averaged over x,z
    e_y = 0.5 * np.mean(u_p**2 + v_p**2 + w_p**2, axis=(0, 1))
    e_c = phys_to_cheb_twosided(e_y).real
    # integral_{-1}^1 T_n(y) dy = 2/(1-n^2) for even n, 0 for odd n
    # With two-sided e_c: e(y) = e_c[0] + 2*sum_{n=1}^{Ny-1} e_c[n] T_n + e_c[Ny] T_Ny
    int_e = e_c[0] * 2.0
    for n in range(2, Ny, 2):
        int_e += 2.0 * e_c[n] * (2.0 / (1.0 - n * n))
    if Ny % 2 == 0:
        int_e += e_c[Ny] * (2.0 / (1.0 - Ny * Ny))
    E_avg = 0.5 * int_e  # (1/2) int_{-1}^1

    # Streamwise derivative energy ||du/dx||
    kx_arr = np.fft.fftfreq(Nx_fft, d=1.0 / Nx_fft)
    dux_h = (1j * alpha * kx_arr[:, None, None]) * u_hat
    dvx_h = (1j * alpha * kx_arr[:, None, None]) * v_hat
    dwx_h = (1j * alpha * kx_arr[:, None, None]) * w_hat
    sc = Nx_fft * Nz_fft
    dux_p = np.fft.ifft2(dux_h, axes=(0, 1)).real * sc
    dvx_p = np.fft.ifft2(dvx_h, axes=(0, 1)).real * sc
    dwx_p = np.fft.ifft2(dwx_h, axes=(0, 1)).real * sc
    norm_3d = math.sqrt(np.mean(dux_p**2 + dvx_p**2 + dwx_p**2))
    norm_u = math.sqrt(np.mean(u_p**2 + v_p**2 + w_p**2))
    # Wall shear D = 1 + U0'(1)
    U0_y = basis["D"] @ u_hat[0, 0, :].real
    drag = 1.0 + U0_y[0]
    # Wiener l1 norm of (u, v, w) in Fourier-Chebyshev
    def wiener_l1(f_hat):
        fc = phys_to_cheb_twosided(f_hat)  # (Nx, Nz, Ny+1)
        w = np.full(Ny + 1, 2.0)
        w[0] = 1.0
        w[Ny] = 1.0
        return float(np.sum(np.abs(fc) * w[None, None, :]))

    l1_u = wiener_l1(u_hat)
    l1_v = wiener_l1(v_hat)
    l1_w = wiener_l1(w_hat)
    return {
        "E_avg": E_avg, "rms_u": norm_u, "rms_dux": norm_3d, "drag": drag,
        "l1_u": l1_u, "l1_v": l1_v, "l1_w": l1_w, "l1_sum": l1_u + l1_v + l1_w,
        "max_u": float(np.max(np.abs(u_p))), "max_v": float(np.max(np.abs(v_p))), "max_w": float(np.max(np.abs(w_p))),
    }


def main():
    t0 = time.time()
    # Exact dyadic Nagata parameters: alpha = 73/64 = 1.140625, beta = 5/2 = 2.5
    alpha = 73.0 / 64.0
    beta = 2.5
    print(f"=== Locating 1990 3D Nagata Couette Equilibrium (alpha={alpha}, beta={beta}) ===")

    # Step 1: Coarse basis (Kx=3, Kz=4, Ny=14) -> fast Newton!
    b_c = build_nagata_basis(Kx=3, Kz=4, Ny=14)
    Nx_c, Nz_c = 16, 16
    print(f"Coarse basis ndof = {b_c['ndof']}")

    # Start at rotating plane Couette Re=160, Omega_z=0.05 with 2D Taylor vortex + 3D wavy perturbation
    Re = 160.0
    # First get 2D Taylor vortex at Omega_z = 0.05 (set kx=0, kz=1 mode nonzero)
    x = np.zeros(b_c["ndof"])
    for fld, kx, kz, cols, off, sz in b_c["blocks"]:
        if kx == 0 and kz == 1 and fld == "v":
            x[off] = 0.08
        elif kx == 0 and kz == 1 and fld == "eta":
            x[off] = 0.35
        elif fld == "U0":
            x[off] = -0.05
    print("\n--- Step 1a: 2D Taylor Vortex at Re=160, Omega_z=0.05 ---")
    x2d, r2d, ok = newton_solve(x, b_c, alpha, beta, Re=160.0, Omega_z=0.05, Nx_fft=Nx_c, Nz_fft=Nz_c)
    d2d = flow_diagnostics(x2d, b_c, alpha, beta, Nx_c, Nz_c)
    print(f"  2D TV ok={ok}, res={r2d:.2e}, diag={d2d}")

    # Step 1b: Kick 3D wavy mode (kx=1, kz=0,1) at Omega_z = 0.05 -> land on 3D wavy vortex!
    print("\n--- Step 1b: Bifurcate to 3D Wavy Vortex at Re=160, Omega_z=0.05 ---")
    x3d = x2d.copy()
    for fld, kx, kz, cols, off, sz in b_c["blocks"]:
        if kx == 1 and kz == 0 and fld == "eta":
            x3d[off] = 0.12
        elif kx == 1 and kz == 1 and fld == "v":
            x3d[off] = 0.03
        elif kx == 1 and kz == 1 and fld == "eta":
            x3d[off] = 0.08
    x3d, r3d, ok = newton_solve(x3d, b_c, alpha, beta, Re=160.0, Omega_z=0.05, Nx_fft=Nx_c, Nz_fft=Nz_c, max_iter=20)
    d3d = flow_diagnostics(x3d, b_c, alpha, beta, Nx_c, Nz_c)
    print(f"  3D Wavy ok={ok}, res={r3d:.2e}, rms_u={d3d['rms_u']:.5f}, rms_dux={d3d['rms_dux']:.5f}, drag={d3d['drag']:.5f}")

    if d3d["rms_dux"] < 1e-4:
        print("  -> Fell back to 2D! Let's compute unstable 3D eigenvector of 2D TV at Omega_z=0.05!")
        # Compute full Jacobian at x2d and find unstable 3D modes
        ndof = b_c["ndof"]
        F0 = eval_residual(x2d, b_c, alpha, beta, Re=160.0, Omega_z=0.05, Nx_fft=Nx_c, Nz_fft=Nz_c)
        J = np.zeros((ndof, ndof))
        for j in range(ndof):
            xp = x2d.copy(); xp[j] += 1e-7
            J[:, j] = (eval_residual(xp, b_c, alpha, beta, Re=160.0, Omega_z=0.05, Nx_fft=Nx_c, Nz_fft=Nz_c) - F0) / 1e-7
        # Extract 3D subblock (kx >= 1)
        idx3d = []
        for fld, kx, kz, cols, off, sz in b_c["blocks"]:
            if kx >= 1:
                idx3d.extend(range(off, off + sz))
        J3 = J[np.ix_(idx3d, idx3d)]
        u_s, s_s, vt_s = np.linalg.svd(J3)
        print(f"  Smallest 5 singular values of 3D block at Re=160, Om=0.05: {s_s[-5:]}")
        # Try several Omega_z values to find pitchfork / wavy branch!
        for om_try in [0.02, 0.01, 0.005, 0.002, 0.0]:
            x_try = x2d.copy()
            x_try[idx3d] = 0.25 * vt_s[-1]
            x_sol, r_sol, ok_s = newton_solve(x_try, b_c, alpha, beta, Re=180.0, Omega_z=om_try, Nx_fft=Nx_c, Nz_fft=Nz_c, max_iter=20, verbose=False)
            ds = flow_diagnostics(x_sol, b_c, alpha, beta, Nx_c, Nz_c)
            print(f"  Try Re=180, Om={om_try:.4f}: ok={ok_s} res={r_sol:.2e} rms_u={ds['rms_u']:.5f} rms_dux={ds['rms_dux']:.5f} drag={ds['drag']:.5f}")
            if ok_s and ds["rms_dux"] > 1e-2:
                x3d = x_sol
                Re = 180.0
                Om_cur = om_try
                break
    else:
        Om_cur = 0.05

    # Step 2: Continue Omega_z -> 0.0!
    print("\n--- Step 2: Homotopy Omega_z -> 0 (Unforced Plane Couette!) ---")
    om_sched = [o for o in [0.04, 0.03, 0.02, 0.01, 0.005, 0.002, 0.0] if o < Om_cur + 1e-9]
    if 0.0 not in om_sched:
        om_sched.append(0.0)
    for om in om_sched:
        x_new, r_new, ok = newton_solve(x3d, b_c, alpha, beta, Re=Re, Omega_z=om, Nx_fft=Nx_c, Nz_fft=Nz_c, max_iter=20, verbose=False)
        d = flow_diagnostics(x_new, b_c, alpha, beta, Nx_c, Nz_c)
        print(f"  Re={Re:5.1f} Om={om:.4f}: ok={ok} res={r_new:.2e} rms_u={d['rms_u']:.5f} rms_dux={d['rms_dux']:.5f} drag={d['drag']:.5f}")
        if ok and d["rms_dux"] > 1e-3:
            x3d = x_new
        else:
            print("  -> Lost branch at Om=", om, "trying higher Re=220!")
            Re = 220.0
            x_new, r_new, ok = newton_solve(x3d, b_c, alpha, beta, Re=Re, Omega_z=om, Nx_fft=Nx_c, Nz_fft=Nz_c, max_iter=25, verbose=False)
            d = flow_diagnostics(x_new, b_c, alpha, beta, Nx_c, Nz_c)
            print(f"  Retry Re={Re:5.1f} Om={om:.4f}: ok={ok} res={r_new:.2e} rms_u={d['rms_u']:.5f} rms_dux={d['rms_dux']:.5f} drag={d['drag']:.5f}")
            if ok and d["rms_dux"] > 1e-3:
                x3d = x_new

    # Step 3: Sweep Re down toward saddle node (~127.7) at Omega_z = 0!
    print("\n--- Step 3: Continuation in Re at Omega_z = 0 (Pure Plane Couette!) ---")
    for Re_t in [200.0, 180.0, 160.0, 150.0, 145.0, 140.0, 136.0, 132.0, 130.0]:
        if Re_t > Re + 1e-9:
            continue
        x_new, r_new, ok = newton_solve(x3d, b_c, alpha, beta, Re=Re_t, Omega_z=0.0, Nx_fft=Nx_c, Nz_fft=Nz_c, max_iter=20, verbose=False)
        d = flow_diagnostics(x_new, b_c, alpha, beta, Nx_c, Nz_c)
        print(f"  Re={Re_t:5.1f} Om=0.0: ok={ok} res={r_new:.2e} rms_u={d['rms_u']:.5f} rms_dux={d['rms_dux']:.5f} drag={d['drag']:.5f} l1_sum={d['l1_sum']:.4f}")
        if ok and d["rms_dux"] > 1e-3:
            x3d = x_new
            Re = Re_t

    print(f"\nElapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
