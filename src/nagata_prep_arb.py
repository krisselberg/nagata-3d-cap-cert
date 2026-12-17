#!/usr/bin/env python3
"""
Standalone >=266-bit CPU FLINT/Arb Cold From-Source Preparation for the 3D Nagata
Plane Couette Computer-Assisted Proof (Re = 140, alpha = 9/16, beta = 9/8).

Regenerates ALL Shen coefficients, base-field nodal intervals, IVT-certified
Stokes eigenmodes (39,261 modes up to R_ext = 34.0), analytical proof constants,
and Chebyshev spectral tables directly from raw `data/nagata_Re140_final.npz`
with ZERO pre-baked `.npz`/`.json` shortcuts and ZERO `assert` statements
(100% active under `python3 -O` and `python3 -OO`).
"""
import math
import time
import numpy as np
from flint import arb, acb, arb_mat, ctx

from rump_blas_py import (
    arb_to_f64_iv,
    require,
    require_finite_f64,
    require_scalar_f64,
    sha256_file,
)

ctx.dps = 80  # >= 266 bits of precision


def mat_arb_to_f64_iv(A):
    r, c = A.nrows(), A.ncols()
    lo = np.empty((r, c), dtype=np.float64)
    hi = np.empty((r, c), dtype=np.float64)
    for i in range(r):
        for j in range(c):
            lo[i, j], hi[i, j] = arb_to_f64_iv(A[i, j])
    return lo, hi


def cheb_D_arb(N):
    D = arb_mat(N + 1, N + 1)
    for k in range(N):
        sc = arb(1) if k == 0 else arb(2)
        for p in range(k + 1, N + 1, 2):
            D[k, p] = sc * arb(p)
    return D


def arb_cheb_diff_list(c_list):
    N = len(c_list)
    d = [acb(0) for _ in range(N)]
    if N >= 2:
        d[N - 2] = acb(arb(2 * (N - 1))) * c_list[N - 1]
    for k in range(N - 3, 0, -1):
        d[k] = d[k + 2] + acb(arb(2 * (k + 1))) * c_list[k + 1]
    if N >= 3:
        d[0] = d[2] * (arb(1) / arb(2)) + c_list[1]
    elif N == 2:
        d[0] = c_list[1]
    return d


def phys_to_std_cheb(f_phys):
    N = f_phys.shape[-1] - 1
    ext = np.concatenate([f_phys, f_phys[..., -2:0:-1]], axis=-1)
    a = np.fft.fft(ext, axis=-1)[..., : N + 1] / (2 * N)
    c = a.copy()
    c[..., 1:N] *= 2.0
    return c


def to_shen_D(c):
    """Exact inverse of phi_n^D = T_n - T_{n+2} on deg <= 53 -> n = 0..51."""
    M = c.shape[-1]
    a = np.zeros(c.shape[:-1] + (M - 2,), dtype=c.dtype)
    for n in range(M - 3, -1, -1):
        a[..., n] = -c[..., n + 2] + (a[..., n + 2] if n + 2 < M - 2 else 0.0)
    return a


def to_shen_C(c):
    """Exact inverse of phi_n^C = (n+3)T_n - 2(n+2)T_{n+2} + (n+1)T_{n+4} on deg <= 53 -> n = 0..49."""
    M = c.shape[-1]
    a = np.zeros(c.shape[:-1] + (M - 4,), dtype=c.dtype)
    for n in range(M - 5, -1, -1):
        rhs = c[..., n + 4]
        if n + 2 < M - 4:
            rhs = rhs + 2.0 * (n + 4) * a[..., n + 2]
        if n + 4 < M - 4:
            rhs = rhs - (n + 7) * a[..., n + 4]
        a[..., n] = rhs / (n + 1)
    return a


def extract_exact_shen_nagata(sol_npz_path):
    """
    Extract exact canonical Nagata-symmetric Shen coefficients (a_U0, a_eta, a_v)
    directly from raw `nagata_Re140_final.npz` with strict parameter/array validation.
    """
    sol_sha = sha256_file(sol_npz_path)
    with np.load(sol_npz_path, allow_pickle=False) as d:
        for req_k in ("alpha", "beta", "Re", "u_h", "v_h", "w_h"):
            require(req_k in d.files, f"Missing required key {req_k!r} in {sol_npz_path}")
        alpha = require_scalar_f64(d["alpha"], "alpha")
        beta = require_scalar_f64(d["beta"], "beta")
        Re = require_scalar_f64(d["Re"], "Re")
        require(alpha == 9.0 / 16.0 and beta == 9.0 / 8.0 and Re == 140.0,
                f"Unexpected Nagata PDE parameters: alpha={alpha}, beta={beta}, Re={Re}")
        u_h = np.asarray(d["u_h"])
        v_h = np.asarray(d["v_h"])
        w_h = np.asarray(d["w_h"])

    for nm, arr in (("u_h", u_h), ("v_h", v_h), ("w_h", w_h)):
        require(arr.ndim == 3 and arr.shape[0] == 128 and arr.shape[1] == 128 and arr.shape[2] >= 55,
                f"{nm}: unexpected shape {arr.shape}")
        require(np.issubdtype(arr.dtype, np.complexfloating) or np.issubdtype(arr.dtype, np.floating),
                f"{nm}: unexpected dtype {arr.dtype}")
        require(bool(np.all(np.isfinite(arr.real))) and bool(np.all(np.isfinite(arr.imag))),
                f"{nm}: contains non-finite values")

    Nx, Nz, _ = u_h.shape
    u_c = phys_to_std_cheb(u_h)[..., :54].copy()
    v_c = phys_to_std_cheb(v_h)[..., :54].copy()
    w_c = phys_to_std_cheb(w_h)[..., :54].copy()
    kx = np.fft.fftfreq(Nx, d=1.0 / Nx)[:, None, None]
    kz = np.fft.fftfreq(Nz, d=1.0 / Nz)[None, :, None]
    akx = alpha * kx
    bkz = beta * kz
    mask_supp = (
        (np.abs(kx[:, :, 0]) <= 31)
        & (np.abs(kz[:, :, 0]) <= 31)
        & (np.abs(kx[:, :, 0]) + np.abs(kz[:, :, 0]) <= 56)
    )
    u_c[~mask_supp] = 0.0
    v_c[~mask_supp] = 0.0
    w_c[~mask_supp] = 0.0
    eta_c = 1j * bkz * u_c - 1j * akx * w_c

    a_U0 = np.zeros(52, dtype=np.float64)
    u0_shen = to_shen_D(u_c[0, 0].real)
    a_U0[1::2] = u0_shen[1::2]

    a_eta_full = to_shen_D(eta_c)
    a_v_full = to_shen_C(v_c)

    a_eta = np.zeros((32, 32, 52), dtype=np.float64)
    a_v = np.zeros((32, 32, 50), dtype=np.float64)

    for ikx in range(32):
        for ikz in range(32):
            if ikx == 0 and ikz == 0:
                continue
            if ikx + ikz > 56:
                continue
            for n in range(52):
                if ikx == 0:
                    if (ikz % 2 == 0 and n % 2 == 0) or (ikz % 2 == 1 and n % 2 == 1):
                        continue
                elif ikz == 0:
                    if ikx % 2 == 0:
                        continue
                z = a_eta_full[ikx, ikz, n]
                a_eta[ikx, ikz, n] = z.real if (n % 2 == 0) else z.imag
            for n in range(50):
                if ikx == 0:
                    if (ikz % 2 == 0 and n % 2 == 0) or (ikz % 2 == 1 and n % 2 == 1):
                        continue
                elif ikz == 0:
                    if ikx % 2 == 1:
                        continue
                z = a_v_full[ikx, ikz, n]
                a_v[ikx, ikz, n] = z.imag if (n % 2 == 0) else z.real

    require_finite_f64(a_U0, "a_U0", (52,))
    require_finite_f64(a_eta, "a_eta", (32, 32, 52))
    require_finite_f64(a_v, "a_v", (32, 32, 50))
    return a_U0, a_eta, a_v, sol_sha


def reconstruct_cheb_arb_from_shen(a_U0, a_eta, a_v, Kx_lim=31, Kz_lim=31, Ny_D_max=52, Ny_C_max=50):
    """Reconstruct exact >=266-bit Arb Chebyshev-Fourier coefficients (u, v, w) in V_G."""
    alpha_a = arb(9) / arb(16)
    beta_a = arb(9) / arb(8)
    Ny_s = 54
    u_d, v_d, w_d = {}, {}, {}

    u00 = [acb(0) for _ in range(Ny_s)]
    for n in range(1, min(Ny_D_max, len(a_U0)), 2):
        val = arb(float(a_U0[n]))
        if val != 0:
            u00[n] = u00[n] + acb(val)
            u00[n + 2] = u00[n + 2] - acb(val)
    z54 = [acb(0) for _ in range(Ny_s)]
    u_d[(0, 0)] = u00
    v_d[(0, 0)] = z54
    w_d[(0, 0)] = z54

    for ikx in range(min(Kx_lim + 1, 32)):
        for ikz in range(min(Kz_lim + 1, 32)):
            if ikx == 0 and ikz == 0:
                continue
            if ikx + ikz > 56:
                continue
            eta_l = [acb(0) for _ in range(Ny_s)]
            v_l = [acb(0) for _ in range(Ny_s)]
            any_nz = False
            for n in range(min(Ny_D_max, 52)):
                c = float(a_eta[ikx, ikz, n])
                if c != 0.0:
                    any_nz = True
                    z = acb(arb(c)) if (n % 2 == 0) else acb(arb(0), arb(c))
                    eta_l[n] = eta_l[n] + z
                    eta_l[n + 2] = eta_l[n + 2] - z
            for n in range(min(Ny_C_max, 50)):
                c = float(a_v[ikx, ikz, n])
                if c != 0.0:
                    any_nz = True
                    z = acb(arb(0), arb(c)) if (n % 2 == 0) else acb(arb(c))
                    v_l[n] = v_l[n] + z * arb(n + 3)
                    v_l[n + 2] = v_l[n + 2] - z * arb(2 * (n + 2))
                    v_l[n + 4] = v_l[n + 4] + z * arb(n + 1)
            if not any_nz:
                continue

            vy_l = arb_cheb_diff_list(v_l)
            ak = alpha_a * arb(ikx)
            bk = beta_a * arb(ikz)
            inv_kp2 = arb(1) / (ak * ak + bk * bk)
            iak = acb(arb(0), ak) * inv_kp2
            ibk = acb(arb(0), bk) * inv_kp2
            u_l = [iak * vy_l[n] - ibk * eta_l[n] for n in range(Ny_s)]
            w_l = [ibk * vy_l[n] + iak * eta_l[n] for n in range(Ny_s)]

            def conj_l(lst):
                return [z.conjugate() for z in lst]

            def scale_l(s, lst):
                return [z * arb(s) for z in lst]

            if ikx == 0:
                u_d[(0, ikz)] = u_l; v_d[(0, ikz)] = v_l; w_d[(0, ikz)] = w_l
                u_d[(0, -ikz)] = conj_l(u_l); v_d[(0, -ikz)] = conj_l(v_l); w_d[(0, -ikz)] = conj_l(w_l)
            elif ikz == 0:
                u_d[(ikx, 0)] = u_l; v_d[(ikx, 0)] = v_l; w_d[(ikx, 0)] = w_l
                u_d[(-ikx, 0)] = conj_l(u_l); v_d[(-ikx, 0)] = conj_l(v_l); w_d[(-ikx, 0)] = conj_l(w_l)
            else:
                s = 1 if ((ikx + ikz) % 2 == 0) else -1
                u_d[(ikx, ikz)] = u_l; v_d[(ikx, ikz)] = v_l; w_d[(ikx, ikz)] = w_l
                u_d[(ikx, -ikz)] = scale_l(s, u_l); v_d[(ikx, -ikz)] = scale_l(s, v_l); w_d[(ikx, -ikz)] = scale_l(-s, w_l)
                u_d[(-ikx, -ikz)] = conj_l(u_l); v_d[(-ikx, -ikz)] = conj_l(v_l); w_d[(-ikx, -ikz)] = conj_l(w_l)
                u_d[(-ikx, ikz)] = scale_l(s, conj_l(u_l)); v_d[(-ikx, ikz)] = scale_l(s, conj_l(v_l)); w_d[(-ikx, ikz)] = scale_l(-s, conj_l(w_l))

    return u_d, v_d, w_d


def verify_exact_V_membership_arb(u_d, v_d, w_d, label):
    """Verify in >=266-bit Arb that 0 is strictly contained in every BC, div, Omega, and S check."""
    alpha_a = arb(9) / arb(16)
    beta_a = arb(9) / arb(8)
    Ny_s = 54
    for (ikx, ikz), ul in u_d.items():
        vl = v_d[(ikx, ikz)]
        wl = w_d[(ikx, ikz)]
        for val in (
            sum(ul, acb(0)), sum((ul[n] if n % 2 == 0 else -ul[n]) for n in range(Ny_s)),
            sum(vl, acb(0)), sum((vl[n] if n % 2 == 0 else -vl[n]) for n in range(Ny_s)),
            sum(wl, acb(0)), sum((wl[n] if n % 2 == 0 else -wl[n]) for n in range(Ny_s)),
            sum((vl[n] * arb(n * n)) for n in range(Ny_s)),
            sum((vl[n] * arb((1 if (n - 1) % 2 == 0 else -1) * n * n)) for n in range(Ny_s)),
        ):
            require(arb(0) in val.real and arb(0) in val.imag, f"{label} BC nonzero at ({ikx},{ikz}): {val}")
        vy_l = arb_cheb_diff_list(vl)
        iak = acb(arb(0), alpha_a * arb(ikx))
        ibk = acb(arb(0), beta_a * arb(ikz))
        for n in range(Ny_s):
            dv = iak * ul[n] + vy_l[n] + ibk * wl[n]
            require(arb(0) in dv.real and arb(0) in dv.imag, f"{label} div nonzero at ({ikx},{ikz},{n}): {dv}")
        s = arb(1 if ((ikx + ikz) % 2 == 0) else -1)
        um = u_d[(ikx, -ikz)]; vm = v_d[(ikx, -ikz)]; wm = w_d[(ikx, -ikz)]
        for n in range(Ny_s):
            sgn_n = arb(1 if n % 2 == 0 else -1)
            for fl in (ul, vl, wl):
                om = fl[n].conjugate() * sgn_n + fl[n]
                require(arb(0) in om.real and arb(0) in om.imag, f"{label} Omega symmetry nonzero")
            for d_s in (um[n] - s * ul[n], vm[n] - s * vl[n], wm[n] + s * wl[n]):
                require(arb(0) in d_s.real and arb(0) in d_s.imag, f"{label} S symmetry nonzero")
    print(f"  [Arb-266 EXACT V_G CHECK: {label}] {len(u_d)} modes: 0 in BC, 0 in div, 0 in Omega, 0 in S (EXACT IDENTITIES)!", flush=True)


def build_clenshaw_curtis_arb(N):
    """Exact >=266-bit Arb Clenshaw-Curtis nodes y_j = cos(pi*j/N) and weights w_j (j=0..N)."""
    require(N > 0 and N % 2 == 0, f"N must be positive even integer, got {N}")
    pi_a = arb.pi()
    y_a = [(pi_a * arb(j) / arb(N)).cos() for j in range(N + 1)]
    w_a = [arb(0) for _ in range(N + 1)]
    w0 = arb(1) / arb(N * N - 1)
    w_a[0] = w0; w_a[N] = w0
    for j in range(1, N):
        th = pi_a * arb(j) / arb(N)
        v = arb(1) - (arb(N) * th).cos() / arb(N * N - 1)
        for k in range(1, N // 2):
            v = v - (arb(2) * (arb(2 * k) * th).cos()) / arb(4 * k * k - 1)
        w_a[j] = (arb(2) * v) / arb(N)
    require(bool(abs(sum(w_a, arb(0)) - arb(2)) < arb("1e-70")), "Clenshaw-Curtis weight sum check failed")
    ylo = np.empty(N + 1, dtype=np.float64); yhi = np.empty(N + 1, dtype=np.float64)
    wlo = np.empty(N + 1, dtype=np.float64); whi = np.empty(N + 1, dtype=np.float64)
    for j in range(N + 1):
        ylo[j], yhi[j] = arb_to_f64_iv(y_a[j])
        wlo[j], whi[j] = arb_to_f64_iv(w_a[j])
    return y_a, w_a, ylo, yhi, wlo, whi


def eval_bf_on_nodes_arb(u0_d, v0_d, w0_d, y_a, Kx_b=20, Kz_b=20):
    """Evaluate all 12 base fields (U_0 = y e_x + u_0, grad U_0) on Clenshaw-Curtis nodes in >=266-bit Arb."""
    alpha_a = arb(9) / arb(16)
    beta_a = arb(9) / arb(8)
    Ny1 = len(y_a)
    Ny_b1 = 41
    T_mat = arb_mat(Ny_b1, Ny1)
    for q in range(Ny1):
        yq = y_a[q]
        t0 = arb(1); t1 = yq
        T_mat[0, q] = t0; T_mat[1, q] = t1
        for n in range(2, Ny_b1):
            t2 = arb(2) * yq * t1 - t0
            T_mat[n, q] = t2
            t0, t1 = t1, t2

    Sx, Sz = 2 * Kx_b + 1, 2 * Kz_b + 1
    gm = Sx * Sz
    bf_rlo = np.zeros((12, gm, Ny1), dtype=np.float64)
    bf_rhi = np.zeros_like(bf_rlo)
    bf_ilo = np.zeros_like(bf_rlo)
    bf_ihi = np.zeros_like(bf_rlo)
    bf_nz = np.zeros(gm, dtype=np.int32)

    active_modes = [(lx, lz) for (lx, lz) in u0_d.keys() if abs(lx) <= Kx_b and abs(lz) <= Kz_b]
    n_act = len(active_modes)
    midx_list = [(lx + Kx_b) * Sz + (lz + Kz_b) for (lx, lz) in active_modes]
    for m in midx_list:
        bf_nz[m] = 1

    C_re = [arb_mat(n_act, Ny_b1) for _ in range(12)]
    C_im = [arb_mat(n_act, Ny_b1) for _ in range(12)]
    for row, (lx, lz) in enumerate(active_modes):
        ul = u0_d[(lx, lz)]; vl = v0_d[(lx, lz)]; wl = w0_d[(lx, lz)]
        for n in range(41, 54):
            require(ul[n] == 0 and vl[n] == 0 and wl[n] == 0, "u0 degree exceeds 40")
        iak = acb(arb(0), alpha_a * arb(lx))
        ibk = acb(arb(0), beta_a * arb(lz))
        uyl = arb_cheb_diff_list(ul[:Ny_b1])
        vyl = arb_cheb_diff_list(vl[:Ny_b1])
        wyl = arb_cheb_diff_list(wl[:Ny_b1])
        fields = [
            ul[:Ny_b1], vl[:Ny_b1], wl[:Ny_b1],
            [iak * z for z in ul[:Ny_b1]], uyl, [ibk * z for z in ul[:Ny_b1]],
            [iak * z for z in vl[:Ny_b1]], vyl, [ibk * z for z in vl[:Ny_b1]],
            [iak * z for z in wl[:Ny_b1]], wyl, [ibk * z for z in wl[:Ny_b1]],
        ]
        for fid in range(12):
            fl = fields[fid]
            for n in range(Ny_b1):
                z = fl[n]
                if z != 0:
                    C_re[fid][row, n] = z.real
                    C_im[fid][row, n] = z.imag
        if lx == 0 and lz == 0:
            C_re[0][row, 1] = C_re[0][row, 1] + arb(1)
            C_re[4][row, 0] = C_re[4][row, 0] + arb(1)

    for fid in range(12):
        P_re = C_re[fid] * T_mat
        P_im = C_im[fid] * T_mat
        for row, midx in enumerate(midx_list):
            for q in range(Ny1):
                bf_rlo[fid, midx, q], bf_rhi[fid, midx, q] = arb_to_f64_iv(P_re[row, q])
                bf_ilo[fid, midx, q], bf_ihi[fid, midx, q] = arb_to_f64_iv(P_im[row, q])

    return bf_rlo, bf_rhi, bf_ilo, bf_ihi, bf_nz


def certify_all_stokes_modes_arb(R_ext=34.0):
    """
    Certify ALL analytical 3D Stokes eigenmodes up to lam <= R_ext^2 in >=266-bit Arb
    via live IVT sign-change brackets and exact closed-form V-norm identities.
    """
    t0 = time.perf_counter()
    alpha = 9.0 / 16.0
    beta = 9.0 / 8.0
    a_a = arb(9) / arb(16)
    b_a = arb(9) / arb(8)
    pi_a = arb.pi()
    R2_a = arb(R_ext) ** 2
    R2_f = R_ext * R_ext

    modes = []
    ivt_verified_os = 0

    for ikx in range(0, int(R_ext / alpha) + 2):
        for ikz in range(0, int(R_ext / beta) + 2):
            if ikx == 0 and ikz == 0:
                m = 1
                while True:
                    mu_a = arb(m) * pi_a
                    lam_a = mu_a * mu_a
                    if bool(lam_a > R2_a):
                        break
                    require(bool(lam_a <= R2_a), "Boundary eigenvalue near R_ext!")
                    A_a = arb(1) / mu_a
                    modes.append((float(lam_a.mid()), 0, 0, 0, 1, 1.0, mu_a, arb(0), lam_a, A_a, arb(1), arb(1)))
                    m += 1
                continue

            kp2_a = (a_a * arb(ikx)) ** 2 + (b_a * arb(ikz)) ** 2
            if bool(kp2_a + (pi_a / arb(2)) ** 2 > R2_a):
                continue
            k_a = kp2_a.sqrt()
            k_f = float(k_a.mid())
            tk_a = k_a.tanh()
            tk_f = math.tanh(k_f)
            M_orb = 2.0 if (ikx == 0 or ikz == 0) else 4.0
            M_a = arb(M_orb)

            if ikx == 0:
                v_pars = [1 - (ikz % 2)]
                e_pars = [1 - (ikz % 2)]
            elif ikz == 0:
                v_pars = [0, 1] if (ikx % 2 == 0) else []
                e_pars = [0, 1] if (ikx % 2 == 1) else []
            else:
                v_pars = [0, 1]
                e_pars = [0, 1]

            for par in e_pars:
                j = 1
                while True:
                    mu_a = (arb(2 * j - 1) * pi_a) / arb(2) if (par == 0) else (arb(j) * pi_a)
                    lam_a = kp2_a + mu_a * mu_a
                    if bool(lam_a > R2_a):
                        break
                    require(bool(lam_a <= R2_a), "Squire boundary eigenvalue near R_ext!")
                    A_a = k_a / (M_a * lam_a).sqrt()
                    modes.append((float(lam_a.mid()), ikx, ikz, 1, par, M_orb, mu_a, k_a, lam_a, A_a, arb(1), arb(1)))
                    j += 1

            exp_m2k = (-arb(2) * k_a).exp()
            dc_a = arb(1) + exp_m2k
            ds_a = arb(1) - exp_m2k

            for par in v_pars:
                j = 1
                while True:
                    if par == 0:
                        lo_f = (j - 0.5) * math.pi + 1e-12
                        hi_f = j * math.pi - 1e-12
                    else:
                        lo_f = j * math.pi + 1e-12
                        hi_f = (j + 0.5) * math.pi - 1e-12
                    if float(kp2_a.mid()) + lo_f * lo_f > R2_f + 1e-6:
                        break

                    a_b, b_b = lo_f, hi_f
                    if par == 0:
                        fa = a_b * math.sin(a_b) + k_f * tk_f * math.cos(a_b)
                        for _ in range(36):
                            mid = 0.5 * (a_b + b_b)
                            fm = mid * math.sin(mid) + k_f * tk_f * math.cos(mid)
                            if (fa > 0) == (fm > 0):
                                a_b = mid; fa = fm
                            else:
                                b_b = mid
                        m = arb(0.5 * (a_b + b_b))
                        for _ in range(3):
                            s, c = m.sin(), m.cos()
                            f = m * s + k_a * tk_a * c
                            df = (arb(1) - k_a * tk_a) * s + m * c
                            m = (m - f / df).mid()
                        eps = arb("1e-25")
                        ml, mh = m - eps, m + eps
                        hp_lo_a = (arb(2 * j - 1) * pi_a) / arb(2)
                        hp_hi_a = arb(j) * pi_a
                        require(bool(ml > hp_lo_a) and bool(mh < hp_hi_a),
                                f"Even OS root bracket outside j={j} half-period ((j-1/2)*pi, j*pi) ({ikx},{ikz})")
                        fl = ml * ml.sin() + k_a * tk_a * ml.cos()
                        fh = mh * mh.sin() + k_a * tk_a * mh.cos()
                        require(bool(fl * fh < arb(0)), f"IVT failed even OS ({ikx},{ikz},j={j})")
                        mu_a = ml.union(mh)
                        lam_a = kp2_a + mu_a * mu_a
                        if bool(lam_a > R2_a):
                            break
                        require(bool(lam_a <= R2_a), "Even OS boundary eigenvalue near R_ext!")
                        cm_a = mu_a.cos()
                        vnorm2_a = M_a * (lam_a * lam_a) / (kp2_a * cm_a * cm_a) * (arb(1) + (arb(2) * mu_a).sin() / (arb(2) * mu_a))
                        A_a = arb(1) / vnorm2_a.sqrt()
                        modes.append((float(lam_a.mid()), ikx, ikz, 2, 0, M_orb, mu_a, k_a, lam_a, A_a, cm_a, dc_a))
                        ivt_verified_os += 1
                    else:
                        fa = a_b * math.cos(a_b) * tk_f - k_f * math.sin(a_b)
                        for _ in range(36):
                            mid = 0.5 * (a_b + b_b)
                            fm = mid * math.cos(mid) * tk_f - k_f * math.sin(mid)
                            if (fa > 0) == (fm > 0):
                                a_b = mid; fa = fm
                            else:
                                b_b = mid
                        m = arb(0.5 * (a_b + b_b))
                        for _ in range(3):
                            s, c = m.sin(), m.cos()
                            f = m * c * tk_a - k_a * s
                            df = (tk_a - k_a) * c - m * s * tk_a
                            m = (m - f / df).mid()
                        eps = arb("1e-25")
                        ml, mh = m - eps, m + eps
                        hp_lo_a = arb(j) * pi_a
                        hp_hi_a = (arb(2 * j + 1) * pi_a) / arb(2)
                        require(bool(ml > hp_lo_a) and bool(mh < hp_hi_a),
                                f"Odd OS root bracket outside j={j} half-period (j*pi, (j+1/2)*pi) ({ikx},{ikz})")
                        fl = ml * ml.cos() * tk_a - k_a * ml.sin()
                        fh = mh * mh.cos() * tk_a - k_a * mh.sin()
                        require(bool(fl * fh < arb(0)), f"IVT failed odd OS ({ikx},{ikz},j={j})")
                        mu_a = ml.union(mh)
                        lam_a = kp2_a + mu_a * mu_a
                        if bool(lam_a > R2_a):
                            break
                        require(bool(lam_a <= R2_a), "Odd OS boundary eigenvalue near R_ext!")
                        sm_a = mu_a.sin()
                        vnorm2_a = M_a * (lam_a * lam_a) / (kp2_a * sm_a * sm_a) * (arb(1) - (arb(2) * mu_a).sin() / (arb(2) * mu_a))
                        A_a = arb(1) / vnorm2_a.sqrt()
                        modes.append((float(lam_a.mid()), ikx, ikz, 2, 1, M_orb, mu_a, k_a, lam_a, A_a, sm_a, ds_a))
                        ivt_verified_os += 1
                    j += 1

    modes.sort(key=lambda t: t[0])
    N = len(modes)
    R_c2 = arb(35) ** 2 / arb(4)    # 17.5^2 = 306.25 exact
    R_N2 = arb(25) ** 2            # 625 exact
    R_e2 = arb(34) ** 2            # 1156 exact
    shell = np.empty(N, dtype=np.int32)
    for i, m in enumerate(modes):
        lam_a = m[8]
        if bool(lam_a <= R_c2):
            shell[i] = 0
        elif bool(lam_a > R_c2 and lam_a <= R_N2):
            shell[i] = 1
        elif bool(lam_a > R_N2 and lam_a <= R_e2):
            shell[i] = 2
        else:
            raise RuntimeError(f"Ambiguous shell boundary for mode {i}: lam={lam_a}")

    n_c = int(np.sum(shell == 0))
    n_col = int(np.sum(shell == 1))
    n_ext = int(np.sum(shell == 2))
    require(n_c == 5075 and n_col == 10211 and n_ext == 23975 and N == 39261,
            f"Unexpected Nagata Stokes shell counts: n_c={n_c}, n_col={n_col}, n_ext={n_ext}, N={N}")
    print(f"  [Arb-266 Cold Stokes Eigenmodes] Certified ALL {N} modes (n_c={n_c}, n_col={n_col}, n_ext={n_ext}, OS IVT={ivt_verified_os}) in {time.perf_counter()-t0:.2f}s!", flush=True)

    ikx_arr = np.array([m[1] for m in modes], dtype=np.int32)
    ikz_arr = np.array([m[2] for m in modes], dtype=np.int32)
    kind_arr = np.array([m[3] for m in modes], dtype=np.int32)
    par_arr = np.array([m[4] for m in modes], dtype=np.int32)
    morb_arr = np.array([m[5] for m in modes], dtype=np.float64)

    def pack_iv(idx):
        lo = np.empty(N, dtype=np.float64)
        hi = np.empty(N, dtype=np.float64)
        for i, m in enumerate(modes):
            lo[i], hi[i] = arb_to_f64_iv(m[idx])
        return lo, hi

    mu_lo, mu_hi = pack_iv(6)
    k_lo, k_hi = pack_iv(7)
    lam_lo, lam_hi = pack_iv(8)
    A_lo, A_hi = pack_iv(9)
    td_lo, td_hi = pack_iv(10)
    hd_lo, hd_hi = pack_iv(11)

    return {
        "n_c": n_c, "n_col": n_col, "n_ext": n_ext,
        "ivt_verified_os": ivt_verified_os,
        "ivt_half_period_checked": ivt_verified_os,
        "shell": shell, "ikx": ikx_arr, "ikz": ikz_arr,
        "kind": kind_arr, "par": par_arr, "morb": morb_arr,
        "mu_lo": mu_lo, "mu_hi": mu_hi,
        "k_lo": k_lo, "k_hi": k_hi,
        "lam_lo": lam_lo, "lam_hi": lam_hi,
        "A_lo": A_lo, "A_hi": A_hi,
        "td_lo": td_lo, "td_hi": td_hi,
        "hd_lo": hd_lo, "hd_hi": hd_hi,
    }, modes


def compute_all_analytical_constants_arb(u_d, v_d, w_d, u0_d, v0_d, w0_d, modes_arb):
    """Compute ALL Nagata analytical proof constants from scratch in >=266-bit Arb."""
    t0 = time.perf_counter()
    alpha_a = arb(9) / arb(16)
    beta_a = arb(9) / arb(8)
    Re_a = arb(140)
    pi_a = arb.pi()
    p2_a = arb(2) / pi_a

    # 1. Sobolev constant C4^2 (4096 exact subintervals)
    Lx_a = (arb(2) * pi_a) / alpha_a
    Lz_a = (arb(2) * pi_a) / beta_a
    ca_a = p2_a ** 2
    cb_a = p2_a * (Lx_a ** 2 + Lz_a ** 2).sqrt()
    cc_a = (Lx_a * Lz_a) / arb(2)
    N_sub = 4096
    C4_4_max = arb(0)
    for k_sub in range(N_sub):
        ta = arb(k_sub) / arb(N_sub)
        tb = arb(k_sub + 1) / arb(N_sub)
        omt = arb(1) - ta
        g = (p2_a * tb) * (ca_a * tb + cb_a * (tb * omt).sqrt() + cc_a * omt)
        g_up = arb(arb_to_f64_iv(g)[1])
        if bool(g_up > C4_4_max):
            C4_4_max = g_up
    _, C4_sq_hi = arb_to_f64_iv(C4_4_max.sqrt())

    def wiener_l1(d_map):
        s = arb(0)
        for lst in d_map.values():
            for z in lst:
                if z != 0:
                    s = s + abs(z)
        return s

    def build_grad_dicts(du, dv, dw):
        out = {}
        for name, d_map in (("u", du), ("v", dv), ("w", dw)):
            gx, gy, gz = {}, {}, {}
            for (ikx, ikz), lst in d_map.items():
                iak = acb(arb(0), alpha_a * arb(ikx))
                ibk = acb(arb(0), beta_a * arb(ikz))
                gx[(ikx, ikz)] = [iak * z for z in lst]
                gy[(ikx, ikz)] = arb_cheb_diff_list(lst)
                gz[(ikx, ikz)] = [ibk * z for z in lst]
            out[name] = (gx, gy, gz)
        return out

    # 2. Operator difference eps_dL >= ||DF(u_bar) - L^(0)||_{V -> V^*}
    du_d, dv_d, dw_d = {}, {}, {}
    for k in u_d:
        u0l = u0_d.get(k, [acb(0)] * 54)
        v0l = v0_d.get(k, [acb(0)] * 54)
        w0l = w0_d.get(k, [acb(0)] * 54)
        du_d[k] = [u_d[k][n] - u0l[n] for n in range(54)]
        dv_d[k] = [v_d[k][n] - v0l[n] for n in range(54)]
        dw_d[k] = [w_d[k][n] - w0l[n] for n in range(54)]
    g_tail = build_grad_dicts(du_d, dv_d, dw_d)

    du_inf = (wiener_l1(du_d) ** 2 + wiener_l1(dv_d) ** 2 + wiener_l1(dw_d) ** 2).sqrt()
    gdu_inf_sq = arb(0)
    for nm in ("u", "v", "w"):
        for gd in g_tail[nm]:
            gdu_inf_sq = gdu_inf_sq + wiener_l1(gd) ** 2
    gdu_inf = gdu_inf_sq.sqrt()
    eps_dL_a = Re_a * (p2_a * du_inf + (p2_a ** 2) * gdu_inf)
    _, eps_dL_hi = arb_to_f64_iv(eps_dL_a)

    # 3. M_B0_V >= ||S^{-1} B_0||_{V->V}
    g_u0 = build_grad_dicts(u0_d, v0_d, w0_d)
    u0_tot_d = {k: list(v) for k, v in u0_d.items()}
    u0_tot_d[(0, 0)][1] = u0_tot_d[(0, 0)][1] + acb(arb(1))
    u0y_tot_d = {k: list(v) for k, v in g_u0["u"][1].items()}
    u0y_tot_d[(0, 0)][0] = u0y_tot_d[(0, 0)][0] + acb(arb(1))

    U0_inf = (wiener_l1(u0_tot_d) ** 2 + wiener_l1(v0_d) ** 2 + wiener_l1(w0_d) ** 2).sqrt()
    gU0_inf_sq = (
        wiener_l1(g_u0["u"][0]) ** 2 + wiener_l1(u0y_tot_d) ** 2 + wiener_l1(g_u0["u"][2]) ** 2
        + wiener_l1(g_u0["v"][0]) ** 2 + wiener_l1(g_u0["v"][1]) ** 2 + wiener_l1(g_u0["v"][2]) ** 2
        + wiener_l1(g_u0["w"][0]) ** 2 + wiener_l1(g_u0["w"][1]) ** 2 + wiener_l1(g_u0["w"][2]) ** 2
    )
    gU0_inf = gU0_inf_sq.sqrt()
    M_B0_V_a = Re_a * (p2_a * U0_inf + (p2_a ** 2) * gU0_inf)
    _, M_B0_V_hi = arb_to_f64_iv(M_B0_V_a)

    # 4. 2nd-order Peano trilinear interpolation bound eps_S_lip on S(U_0) (128x128x128)
    Nx_s, Nz_s, Nth_s = 128, 128, 128
    half = arb(1) / arb(2)
    w2_x = (pi_a ** 2) / arb(2 * Nx_s * Nx_s)
    w2_z = (pi_a ** 2) / arb(2 * Nz_s * Nz_s)
    w2_t = (pi_a ** 2) / arb(8 * Nth_s * Nth_s)

    def peano_lip(d1, d2=None, add_const_00=arb(0)):
        s = arb(0)
        keys = set(d1.keys()) | (set(d2.keys()) if d2 is not None else set())
        for (ikx, ikz) in keys:
            l1 = d1.get((ikx, ikz), [acb(0)] * 54)
            l2 = d2.get((ikx, ikz), [acb(0)] * 54) if d2 is not None else None
            kx2 = arb(ikx * ikx)
            kz2 = arb(ikz * ikz)
            for n in range(54):
                c = l1[n] if l2 is None else half * (l1[n] + l2[n])
                if ikx == 0 and ikz == 0 and n == 0:
                    c = c + acb(add_const_00)
                if c != 0:
                    wt = w2_x * kx2 + w2_z * kz2 + w2_t * arb(n * n)
                    s = s + abs(c) * wt
        return s

    e00 = peano_lip(g_u0["u"][0])
    e11 = peano_lip(g_u0["v"][1])
    e22 = peano_lip(g_u0["w"][2])
    e01 = peano_lip(u0y_tot_d, g_u0["v"][0])
    e02 = peano_lip(g_u0["u"][2], g_u0["w"][0])
    e12 = peano_lip(g_u0["v"][2], g_u0["w"][1])
    eps_S_lip_a = (e00**2 + e11**2 + e22**2 + arb(2) * (e01**2 + e02**2 + e12**2)).sqrt()
    _, eps_S_lip_hi = arb_to_f64_iv(eps_S_lip_a)

    # 5. Exact Cauchy-Bernstein Ellipse Quadrature Error for Clenshaw-Curtis N_q = 192
    rho = arb(69) / arb(20)
    a_ell = (rho + arb(1) / rho) / arb(2)
    b_ell = (rho - arb(1) / rho) / arb(2)
    require(bool(a_ell - arb(1) < b_ell), "Bernstein ellipse geometry check failed")

    def max_mode_envelope(R_lim_sq):
        max_val = arb(0)
        max_grad = arb(0)
        for m in modes_arb:
            lam_a = m[8]
            if bool(lam_a > R_lim_sq):
                continue
            kind, mu_a, k_a, A_a, td_a, hd_a = m[3], m[6], m[7], m[9], m[10], m[11]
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
                val_b = (v0_b**2 + (v1_b / k_a) ** 2).sqrt()
                grad_b = (k_a**2 * v0_b**2 + arb(2) * v1_b**2 + (v2_b / k_a) ** 2).sqrt()
            if bool(val_b > max_val):
                max_val = val_b
            if bool(grad_b > max_grad):
                max_grad = grad_b
        return max_val, max_grad

    R_c_a = arb(35) / arb(2)
    R_ext_a = arb(34)
    mv_c, mg_c = max_mode_envelope(R_c_a ** 2)
    mv_e, mg_e = max_mode_envelope(R_ext_a ** 2)

    Nq = 192
    M_cc = arb(16) * Re_a * (U0_inf * mg_c + gU0_inf * mv_c) * mv_c * (rho ** 40) * ((arb(2) * R_c_a * b_ell).exp())
    quad_err_cc_a = arb(8) * M_cc * (rho ** (-Nq)) / (rho - arb(1))
    M_cext = arb(16) * Re_a * max(
        (U0_inf * mg_e + gU0_inf * mv_e) * mv_c,
        (U0_inf * mg_c + gU0_inf * mv_c) * mv_e,
    ) * (rho ** 40) * (((R_c_a + R_ext_a) * b_ell).exp())
    quad_err_cext_a = arb(8) * M_cext * (rho ** (-Nq)) / (rho - arb(1))
    _, quad_err_cc_hi = arb_to_f64_iv(quad_err_cc_a)
    _, quad_err_cext_hi = arb_to_f64_iv(quad_err_cext_a)

    # 6. Jacobi-Anger Bessel Tail for degree > 60 on core modes (R_c = 17.5)
    half_z = R_c_a / arb(2)
    tail_sum_0 = arb(0)
    tail_sum_60 = arb(0)
    fact_n = arb(math.factorial(61))
    for n in range(61, 130):
        base_t = arb(6) * (half_z ** n) / fact_n
        tail_sum_0 = tail_sum_0 + base_t
        tail_sum_60 = tail_sum_60 + (arb(1) + R_c_a + arb(n * n)) * base_t
        fact_n = fact_n * arb(n + 1)
    q_rem = half_z / arb(120)
    rem_0 = arb(6) * (half_z ** 130) / fact_n / (arb(1) - q_rem)
    rem_130 = (arb(1) + R_c_a + arb(130 * 130)) * rem_0
    tail_sum_0 = tail_sum_0 + rem_0
    tail_sum_60 = tail_sum_60 + rem_130
    eps_bessel_L2_a = arb(4) * mv_c * tail_sum_0
    eps_bessel_grad_a = arb(4) * (R_c_a * mv_c + mg_c) * tail_sum_0
    delta_bessel_V_a = p2_a * Re_a * (U0_inf * eps_bessel_grad_a + gU0_inf * eps_bessel_L2_a)
    eps_bessel_V_a = arb(4) * (mv_c + mg_c) * tail_sum_60
    _, eps_bessel_L2_hi = arb_to_f64_iv(eps_bessel_L2_a)
    _, eps_bessel_grad_hi = arb_to_f64_iv(eps_bessel_grad_a)
    _, delta_bessel_V_hi = arb_to_f64_iv(delta_bessel_V_a)
    _, eps_bessel_V_hi = arb_to_f64_iv(eps_bessel_V_a)

    fact_148 = arb(math.factorial(148))
    alias_148 = arb(6) * (half_z ** 148) / fact_148 / (arb(1) - half_z / arb(149))
    eps_alias_104_a = arb(4) * (mv_c + mg_c) * alias_148
    _, eps_alias_104_hi = arb_to_f64_iv(eps_alias_104_a)

    # 7. Exact >=266-bit Arb lower bounds ||u_bar||_V and ||du_bar/dx||_L2
    G54 = arb_mat(54, 54)
    for m in range(54):
        for n in range(54):
            if (m + n) % 2 == 0:
                G54[m, n] = arb(1) / arb(1 - (m + n) ** 2) + arb(1) / arb(1 - (m - n) ** 2)

    g_ubar = build_grad_dicts(u_d, v_d, w_d)

    def exact_l2_sq_arb(d_map):
        tot = arb(0)
        for lst in d_map.values():
            nz = [n for n in range(54) if lst[n] != 0]
            if not nz:
                continue
            for m in nz:
                cm = lst[m]
                for n in nz:
                    if (m + n) % 2 == 0:
                        tot = tot + (cm * lst[n].conjugate()).real * G54[m, n]
        return tot

    dux_sq_a = exact_l2_sq_arb(g_ubar["u"][0]) + exact_l2_sq_arb(g_ubar["v"][0]) + exact_l2_sq_arb(g_ubar["w"][0])
    duy_sq_a = exact_l2_sq_arb(g_ubar["u"][1]) + exact_l2_sq_arb(g_ubar["v"][1]) + exact_l2_sq_arb(g_ubar["w"][1])
    duz_sq_a = exact_l2_sq_arb(g_ubar["u"][2]) + exact_l2_sq_arb(g_ubar["v"][2]) + exact_l2_sq_arb(g_ubar["w"][2])
    u_V_a = (dux_sq_a + duy_sq_a + duz_sq_a).sqrt()
    dux_L2_a = dux_sq_a.sqrt()
    u_V_lo, u_V_hi = arb_to_f64_iv(u_V_a)
    dux_L2_lo, dux_L2_hi = arb_to_f64_iv(dux_L2_a)
    u_L2_sq_a = exact_l2_sq_arb(u_d) + exact_l2_sq_arb(v_d) + exact_l2_sq_arb(w_d)
    u_L2_lo, u_L2_hi = arb_to_f64_iv(u_L2_sq_a.sqrt())

    consts = {
        "arb_precision_dps": int(ctx.dps),
        "arb_precision_bits": int(ctx.prec),
        "C4_sq_hi": C4_sq_hi,
        "eps_dL_hi": eps_dL_hi,
        "du_tail_inf_hi": arb_to_f64_iv(du_inf)[1],
        "gdu_tail_inf_hi": arb_to_f64_iv(gdu_inf)[1],
        "U0_inf_hi": arb_to_f64_iv(U0_inf)[1],
        "gU0_inf_hi": arb_to_f64_iv(gU0_inf)[1],
        "M_B0_V_hi": M_B0_V_hi,
        "eps_S_lip_hi": eps_S_lip_hi,
        "bernstein_rho": 3.45,
        "bernstein_Nq": Nq,
        "quad_err_cc_hi": quad_err_cc_hi,
        "quad_err_cext_hi": quad_err_cext_hi,
        "eps_bessel_L2_hi": eps_bessel_L2_hi,
        "eps_bessel_grad_hi": eps_bessel_grad_hi,
        "delta_bessel_V_hi": delta_bessel_V_hi,
        "eps_bessel_V_hi": eps_bessel_V_hi,
        "eps_alias_104_hi": eps_alias_104_hi,
        "u_V_lo": u_V_lo,
        "u_V_hi": u_V_hi,
        "dux_L2_lo": dux_L2_lo,
        "dux_L2_hi": dux_L2_hi,
        "u_L2_lo": u_L2_lo,
        "u_L2_hi": u_L2_hi,
        "two_over_pi_lo": arb_to_f64_iv(p2_a)[0],
        "two_over_pi_hi": arb_to_f64_iv(p2_a)[1],
        "pi_half_sq_lo": arb_to_f64_iv((pi_a / arb(2)) ** 2)[0],
        "pi_half_sq_hi": arb_to_f64_iv((pi_a / arb(2)) ** 2)[1],
        "elapsed_s": time.perf_counter() - t0,
    }
    print(f"  [Arb-266 Cold Analytical Constants ({consts['elapsed_s']:.2f}s)]:", flush=True)
    print(f"    C4^2 <= {C4_sq_hi:.6f} | eps_dL <= {eps_dL_hi:.4e} | eps_S_lip <= {eps_S_lip_hi:.6f}", flush=True)
    print(f"    quad_err: cc <= {quad_err_cc_hi:.3e}, c_ext <= {quad_err_cext_hi:.3e} | delta_bessel_V <= {delta_bessel_V_hi:.3e}", flush=True)
    return consts


def build_spectral_tables_arb():
    """Build exact >=266-bit Arb T_inv, DT_inv, V_eval_60 tables (M=100, N_cc=104)."""
    t0 = time.perf_counter()
    M = 100
    M1 = M + 1
    N_cc = 104
    Ny_cc = N_cc + 1
    pi_a = arb.pi()

    D_ch = cheb_D_arb(M)
    T_inv = arb_mat(M1, Ny_cc)
    for m in range(M1):
        dm = arb(2) if (m == 0 or m == N_cc) else arb(1)
        for q in range(Ny_cc):
            dq = arb(2) if (q == 0 or q == N_cc) else arb(1)
            T_inv[m, q] = (arb(2) / (arb(N_cc) * dm * dq)) * (pi_a * arb(m * q) / arb(N_cc)).cos()
    DT_inv = D_ch * T_inv

    V_eval_60 = arb_mat(Ny_cc, 61)
    for q in range(Ny_cc):
        for n in range(61):
            V_eval_60[q, n] = (pi_a * arb(n * q) / arb(N_cc)).cos()

    Tinv_lo, Tinv_hi = mat_arb_to_f64_iv(T_inv)
    DTinv_lo, DTinv_hi = mat_arb_to_f64_iv(DT_inv)
    V60_lo, V60_hi = mat_arb_to_f64_iv(V_eval_60)
    print(f"  [Arb-266 Cold Spectral Tables] Built T_inv, DT_inv, V60 in {time.perf_counter()-t0:.2f}s!", flush=True)
    return {
        "M": M, "M1": M1, "N_cc": N_cc, "Ny_cc": Ny_cc,
        "T_inv_lo": Tinv_lo, "T_inv_hi": Tinv_hi,
        "DT_inv_lo": DTinv_lo, "DT_inv_hi": DTinv_hi,
        "V60_lo": V60_lo, "V60_hi": V60_hi,
    }


def prepare_nagata_cold_from_source(sol_npz_path, build_tables=True):
    """
    Cold from-source regeneration of ALL Nagata Shen coefficients, V_G membership,
    base-field evaluations, IVT-certified Stokes modes, analytical constants, and
    spectral tables directly from raw `sol_npz_path` (zero pre-baked `.npz` files).
    """
    t0 = time.perf_counter()
    ctx.dps = 80
    a_U0, a_eta, a_v, sol_sha = extract_exact_shen_nagata(sol_npz_path)
    u_d, v_d, w_d = reconstruct_cheb_arb_from_shen(a_U0, a_eta, a_v, Kx_lim=31, Kz_lim=31, Ny_D_max=52, Ny_C_max=50)
    u0_d, v0_d, w0_d = reconstruct_cheb_arb_from_shen(a_U0, a_eta, a_v, Kx_lim=20, Kz_lim=20, Ny_D_max=39, Ny_C_max=37)
    verify_exact_V_membership_arb(u_d, v_d, w_d, "u_bar (Cold From-Source)")
    verify_exact_V_membership_arb(u0_d, v0_d, w0_d, "u_0 (Cold From-Source)")

    out = {
        "sol_sha256": sol_sha,
        "a_U0": a_U0, "a_eta": a_eta, "a_v": a_v,
        "u_d": u_d, "v_d": v_d, "w_d": w_d,
        "u0_d": u0_d, "v0_d": v0_d, "w0_d": w0_d,
    }
    if not build_tables:
        out["prep_s"] = time.perf_counter() - t0
        return out

    yq192_a, _, yq192_lo, yq192_hi, wq192_lo, wq192_hi = build_clenshaw_curtis_arb(192)
    ycc104_a, _, ycc104_lo, ycc104_hi, wcc104_lo, wcc104_hi = build_clenshaw_curtis_arb(104)

    t_bf = time.perf_counter()
    bf192_rlo, bf192_rhi, bf192_ilo, bf192_ihi, bf192_nz = eval_bf_on_nodes_arb(u0_d, v0_d, w0_d, yq192_a, 20, 20)
    bf104_rlo, bf104_rhi, bf104_ilo, bf104_ihi, bf104_nz = eval_bf_on_nodes_arb(u0_d, v0_d, w0_d, ycc104_a, 20, 20)
    print(f"  [Arb-266 Cold Base Fields] Evaluated all 12 base fields on N_q=192 & N_cc=104 in {time.perf_counter()-t_bf:.2f}s!", flush=True)

    modes_pack, modes_arb = certify_all_stokes_modes_arb(34.0)
    consts = compute_all_analytical_constants_arb(u_d, v_d, w_d, u0_d, v0_d, w0_d, modes_arb)
    spec_tab = build_spectral_tables_arb()

    tab = {
        "yq192_lo": yq192_lo, "yq192_hi": yq192_hi,
        "wq192_lo": wq192_lo, "wq192_hi": wq192_hi,
        "ycc104_lo": ycc104_lo, "ycc104_hi": ycc104_hi,
        "wcc104_lo": wcc104_lo, "wcc104_hi": wcc104_hi,
        "bf192_rlo": bf192_rlo, "bf192_rhi": bf192_rhi,
        "bf192_ilo": bf192_ilo, "bf192_ihi": bf192_ihi, "bf192_nz": bf192_nz,
        "bf104_rlo": bf104_rlo, "bf104_rhi": bf104_rhi,
        "bf104_ilo": bf104_ilo, "bf104_ihi": bf104_ihi, "bf104_nz": bf104_nz,
        **modes_pack,
        **spec_tab,
    }
    out["yq192_a"] = yq192_a
    out["ycc104_a"] = ycc104_a
    out["tab"] = tab
    out["consts"] = consts
    out["prep_s"] = time.perf_counter() - t0
    return out
