#!/usr/bin/env python3
"""
Python ctypes + >=266-bit FLINT/Arb driver for librump_blas_cap.so (MIT License).
Provides order-independent Rump-Higham BLAS bounds, Rump-Cholesky SPD / spectral
norm certification, zero-FMA Sylvester strain checks, Arb-twiddle mid-rad FFTs,
hardware FE_UPWARD directed-rounding elementwise/assembly helpers, and strict JSON/array
schema validation.

Zero `assert` statements (100% active under python3 -O / -OO).
"""
import ctypes
import hashlib
import json
import math
import os
import re
import subprocess
import numpy as np
from flint import arb, acb, ctx

ctx.dps = 80  # >= 266 bits (269 bits in python-flint 0.9)

_C_DBL_P = ctypes.POINTER(ctypes.c_double)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)
_C_VOID_P = ctypes.c_void_p


def require(cond, msg="Verification check failed"):
    """Fail-closed invariant check immune to python3 -O / -OO."""
    if not cond:
        raise RuntimeError(msg)


def _check_json_finite(obj, path, loc="<root>"):
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite JSON float at {loc} in {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_json_finite(v, path, f"{loc}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _check_json_finite(v, path, f"{loc}[{idx}]")


def strict_json_load(path):
    """Load JSON while rejecting duplicate object keys, NaN/Inf literals, and exponent overflow."""
    def _reject_dups(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"Duplicate JSON key {k!r} in {path}")
            obj[k] = v
        return obj

    def _reject_const(c):
        raise ValueError(f"Non-standard JSON constant {c!r} in {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f, object_pairs_hook=_reject_dups, parse_constant=_reject_const)
    _check_json_finite(data, path)
    return data


def req_json_float(obj, key, min_val=None, max_val=None, strict_min=False, strict_max=False):
    require(isinstance(obj, dict) and key in obj, f"Missing required numeric key {key!r}")
    v = obj[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"Key {key!r}: expected real number (not bool), got {type(v).__name__} ({v!r})")
    f = float(v)
    require(math.isfinite(f), f"Key {key!r}: non-finite value {f!r}")
    if min_val is not None:
        require((f > min_val) if strict_min else (f >= min_val), f"Key {key!r}={f!r} violates lower bound {min_val!r}")
    if max_val is not None:
        require((f < max_val) if strict_max else (f <= max_val), f"Key {key!r}={f!r} violates upper bound {max_val!r}")
    return f


def req_json_int(obj, key, exact=None, min_val=None):
    require(isinstance(obj, dict) and key in obj, f"Missing required integer key {key!r}")
    v = obj[key]
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"Key {key!r}: expected int (not bool/float), got {type(v).__name__} ({v!r})")
    if exact is not None:
        require(v == exact, f"Key {key!r}={v!r} != expected {exact!r}")
    if min_val is not None:
        require(v >= min_val, f"Key {key!r}={v!r} < min {min_val!r}")
    return v


def req_json_bool(obj, key, exact=None):
    require(isinstance(obj, dict) and key in obj, f"Missing required boolean key {key!r}")
    v = obj[key]
    if not isinstance(v, bool):
        raise ValueError(f"Key {key!r}: expected bool, got {type(v).__name__} ({v!r})")
    if exact is not None:
        require(v is exact, f"Key {key!r}={v!r} != expected {exact!r}")
    return v


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def require_finite_f64(arr, name, expected_shape=None):
    """Validate exact float64 array (rejecting bool, int, object, NaN/Inf)."""
    a = np.asarray(arr)
    require(a.dtype == np.float64, f"{name}: expected float64, got {a.dtype}")
    if expected_shape is not None:
        require(a.shape == expected_shape, f"{name}: expected shape {expected_shape}, got {a.shape}")
    require(bool(np.all(np.isfinite(a))), f"{name}: contains non-finite values")
    return a


def require_exact_int_array(arr, name, expected_shape=None):
    """Validate strict signed integer array (rejecting bool, float, object)."""
    a = np.asarray(arr)
    require(a.dtype.kind == "i", f"{name}: expected signed int array, got {a.dtype}")
    if expected_shape is not None:
        require(a.shape == expected_shape, f"{name}: expected shape {expected_shape}, got {a.shape}")
    return a


def require_scalar_f64(val, name):
    """Validate strict finite real float (rejecting bool/complex)."""
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name}: bool is not a valid float")
    a = np.asarray(val)
    require(a.ndim == 0 and a.dtype.kind == "f", f"{name}: expected float scalar, got shape={a.shape} dtype={a.dtype}")
    f = float(a.item())
    require(math.isfinite(f), f"{name}: non-finite float {f}")
    return f


def require_scalar_int(val, name):
    """Validate strict integer scalar (rejecting bool/float)."""
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name}: bool is not a valid integer")
    a = np.asarray(val)
    require(a.ndim == 0 and a.dtype.kind == "i", f"{name}: expected int scalar, got shape={a.shape} dtype={a.dtype}")
    return int(a.item())


def _as_f64_ptr(arr):
    if arr is None:
        return None
    if not (isinstance(arr, np.ndarray) and arr.dtype == np.float64 and arr.flags["C_CONTIGUOUS"]):
        raise TypeError("Expected C-contiguous float64 numpy array")
    return arr.ctypes.data_as(_C_DBL_P)


def _as_i32_ptr(arr):
    if arr is None:
        return None
    if not (isinstance(arr, np.ndarray) and arr.dtype == np.int32 and arr.flags["C_CONTIGUOUS"]):
        raise TypeError("Expected C-contiguous int32 numpy array")
    return arr.ctypes.data_as(_C_I32_P)


def arb_to_f64_iv(x):
    """Strict outward-rounded FP64 interval [lo, hi] enclosing Arb ball x.
    Underflow-safe: only exact zero Arb balls return (0.0, 0.0); tiny nonzero balls
    such as 2^-1100 enclose strictly using subnormal stepping."""
    if x.is_zero():
        return 0.0, 0.0
    mid = float(x.mid())
    rad = float(x.rad())
    if not (math.isfinite(mid) and math.isfinite(rad)):
        raise RuntimeError(f"Non-finite Arb-to-f64 conversion: {x}")
    lo = mid - rad
    hi = mid + rad
    while not bool(arb(lo) <= x):
        lo = math.nextafter(lo, -math.inf)
        require(math.isfinite(lo), f"Underflow/overflow in arb_to_f64_iv lower bound for {x}")
    while not bool(arb(hi) >= x):
        hi = math.nextafter(hi, math.inf)
        require(math.isfinite(hi), f"Underflow/overflow in arb_to_f64_iv upper bound for {x}")
    require(bool(arb(lo) <= x) and bool(arb(hi) >= x), f"arb_to_f64_iv enclosure failed for {x}")
    return lo, hi


def iv_to_mr_arrays(lo, hi):
    """Convert FP64 interval arrays [lo, hi] to strict enclosing midpoint-radius (mid, rad)
    such that mid - rad <= lo <= hi <= mid + rad holds strictly in IEEE-754."""
    lo = np.ascontiguousarray(lo, dtype=np.float64)
    hi = np.ascontiguousarray(hi, dtype=np.float64)
    if np.any(lo > hi) or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("Invalid or non-finite interval array in iv_to_mr_arrays")
    mid = 0.5 * (lo + hi)
    d1 = np.nextafter(hi - mid, np.inf)
    d2 = np.nextafter(mid - lo, np.inf)
    rad = np.where(lo == hi, 0.0, np.maximum(d1, d2))
    for _ in range(3):
        ok = (mid - rad <= lo) & (mid + rad >= hi)
        if bool(np.all(ok)):
            break
        rad = np.where(ok, rad, np.nextafter(rad, np.inf))
    if not bool(np.all((mid - rad <= lo) & (mid + rad >= hi))):
        raise RuntimeError("iv_to_mr_arrays enclosure check failed")
    return np.ascontiguousarray(mid), np.ascontiguousarray(rad)


_TWIDDLE_CACHE = {}


def get_arb_fft_twiddles(N, sign=+1):
    """Return 266-bit Arb certified midpoint-radius twiddles e^{sign * 2*pi*i*k/N} for k=0..N/2-1."""
    key = (int(N), int(sign))
    if key in _TWIDDLE_CACHE:
        return _TWIDDLE_CACHE[key]
    old_dps = ctx.dps
    ctx.dps = 80
    try:
        half = N // 2
        tw_rlo = np.empty(half, dtype=np.float64)
        tw_rhi = np.empty(half, dtype=np.float64)
        tw_ilo = np.empty(half, dtype=np.float64)
        tw_ihi = np.empty(half, dtype=np.float64)
        two_pi = arb(2) * arb.pi()
        sgn = arb(1 if sign > 0 else -1)
        for k in range(half):
            if k == 0:
                tw_rlo[k] = tw_rhi[k] = 1.0
                tw_ilo[k] = tw_ihi[k] = 0.0
            elif 4 * k == N:
                tw_rlo[k] = tw_rhi[k] = 0.0
                s_val = 1.0 if sign > 0 else -1.0
                tw_ilo[k] = tw_ihi[k] = s_val
            else:
                ang = sgn * two_pi * arb(k) / arb(N)
                tw_rlo[k], tw_rhi[k] = arb_to_f64_iv(ang.cos())
                tw_ilo[k], tw_ihi[k] = arb_to_f64_iv(ang.sin())
        rm, rr = iv_to_mr_arrays(tw_rlo, tw_rhi)
        im, ir = iv_to_mr_arrays(tw_ilo, tw_ihi)
        _TWIDDLE_CACHE[key] = (rm, rr, im, ir)
        return _TWIDDLE_CACHE[key]
    finally:
        ctx.dps = old_dps


def audit_objdump_zero_fma(so_path):
    """Inspect compiled shared library via objdump -d across both GNU Linux and Darwin LLVM formats.
    Returns (n_fma, hits_sample, decoded_insn_count). Raises RuntimeError if disassembly is empty."""
    out = subprocess.check_output(["objdump", "-d", so_path], text=True, stderr=subprocess.STDOUT)
    fma_mnemonics = (
        "fmadd", "fmsub", "fnmadd", "fnmsub", "fmla", "fmls",
        "vfmadd", "vfmsub", "vfnmadd", "vfnmsub",
    )
    hex_bytes_re = re.compile(r"^[0-9a-f]{2}(\s+[0-9a-f]{2})*$")
    addr_re = re.compile(r"^\s*[0-9a-f]+:")
    hits = []
    decoded = 0
    for line in out.splitlines():
        if not addr_re.match(line):
            continue
        low = line.lower()
        if "\t" not in low:
            continue
        parts = [p.strip() for p in low.split("\t") if p.strip()]
        if len(parts) < 2:
            continue
        if len(parts) >= 3 and hex_bytes_re.match(parts[1]):
            insn_field = parts[2]
        else:
            insn_field = parts[1]
        tokens = insn_field.split()
        if not tokens:
            continue
        mnem = tokens[0]
        if hex_bytes_re.match(mnem):
            continue
        decoded += 1
        if any(mnem.startswith(m) for m in fma_mnemonics):
            hits.append(line.strip())
    if decoded < 100:
        raise RuntimeError(f"objdump -d parser decoded only {decoded} instructions on {so_path}; refusing vacuous 0-FMA pass!")
    return len(hits), hits[:10], decoded


class RumpBlasLib:
    """Typed ctypes wrapper around librump_blas_cap.so."""

    def __init__(self, so_path=None):
        if so_path is None:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            so_path = os.path.join(root, "build", "librump_blas_cap.so")
        self.so_path = os.path.abspath(so_path)
        self.lib = ctypes.CDLL(self.so_path)
        self._bind()
        rc = self.lib.rump_check_ieee754_env()
        if rc != 0:
            raise RuntimeError(f"IEEE-754 hardware environment check failed with rc={rc}!")

    def _bind(self):
        L = self.lib
        L.rump_check_ieee754_env.argtypes = []
        L.rump_check_ieee754_env.restype = ctypes.c_int

        L.rump_set_threads.argtypes = [ctypes.c_int, ctypes.c_int]
        L.rump_set_threads.restype = None

        L.rump_is_mutant_build.argtypes = []
        L.rump_is_mutant_build.restype = ctypes.c_int

        L.rump_frob_norm_ub.argtypes = [_C_DBL_P, ctypes.c_size_t]
        L.rump_frob_norm_ub.restype = ctypes.c_double

        L.rump_frob_norm_mr_ub.argtypes = [_C_DBL_P, _C_DBL_P, ctypes.c_size_t]
        L.rump_frob_norm_mr_ub.restype = ctypes.c_double

        L.rump_frob_norm_scrad_ub.argtypes = [_C_DBL_P, ctypes.c_double, ctypes.c_size_t]
        L.rump_frob_norm_scrad_ub.restype = ctypes.c_double

        L.rump_row_l1_ub.argtypes = [_C_DBL_P, ctypes.c_int, ctypes.c_int, _C_DBL_P]
        L.rump_row_l1_ub.restype = None

        L.rump_col_l1_ub.argtypes = [_C_DBL_P, ctypes.c_int, ctypes.c_int, _C_DBL_P]
        L.rump_col_l1_ub.restype = None

        L.rump_mr_mat_add.argtypes = [
            ctypes.c_size_t, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        ]
        L.rump_mr_mat_add.restype = None

        L.rump_mr_mat_sub.argtypes = [
            ctypes.c_size_t, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        ]
        L.rump_mr_mat_sub.restype = None

        L.rump_mr_mat_scale_iv.argtypes = [
            ctypes.c_size_t, _C_DBL_P, _C_DBL_P, ctypes.c_double, ctypes.c_double, _C_DBL_P, _C_DBL_P,
        ]
        L.rump_mr_mat_scale_iv.restype = None

        L.rump_mr_mat_mul_elem.argtypes = [
            ctypes.c_size_t, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        ]
        L.rump_mr_mat_mul_elem.restype = None

        L.rump_sqrt_ub_array.argtypes = [ctypes.c_size_t, _C_DBL_P, _C_DBL_P]
        L.rump_sqrt_ub_array.restype = None

        L.rump_add_diag_inplace_err.argtypes = [
            ctypes.c_int, _C_DBL_P, ctypes.c_int, ctypes.c_double, _C_DBL_P,
        ]
        L.rump_add_diag_inplace_err.restype = None

        L.rump_form_D_off_with_err.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_double, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        ]
        L.rump_form_D_off_with_err.restype = None

        L.rump_symmetrize_inplace_err.argtypes = [ctypes.c_int, _C_DBL_P, _C_DBL_P]
        L.rump_symmetrize_inplace_err.restype = None

        L.rump_sub_scaled_add_diag_inplace_err.argtypes = [
            ctypes.c_int, _C_DBL_P, ctypes.c_double, _C_DBL_P, ctypes.c_double, _C_DBL_P,
        ]
        L.rump_sub_scaled_add_diag_inplace_err.restype = None

        L.rump_cap_energy_accum_lo.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _C_DBL_P, ctypes.c_int, ctypes.c_double, _C_I32_P, _C_DBL_P,
        ]
        L.rump_cap_energy_accum_lo.restype = None

        L.rump_cap_rows_accum_lo.argtypes = [
            ctypes.c_int, ctypes.c_int, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        ]
        L.rump_cap_rows_accum_lo.restype = None

        L.rump_channel_svd_accum_orb_ub.argtypes = [
            ctypes.c_int, ctypes.c_double, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        ]
        L.rump_channel_svd_accum_orb_ub.restype = ctypes.c_int

        L.rump_dgemm_mr.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, ctypes.c_int,
        ]
        L.rump_dgemm_mr.restype = ctypes.c_int

        L.rump_dgemm_exactA_scradB.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _C_DBL_P, ctypes.c_int,
            _C_DBL_P, ctypes.c_double, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, ctypes.c_int,
            _C_DBL_P, _C_DBL_P,
        ]
        L.rump_dgemm_exactA_scradB.restype = ctypes.c_int

        L.rump_residual_frob_ub.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _C_DBL_P, ctypes.c_double,
            _C_DBL_P, ctypes.c_int,
            _C_DBL_P, ctypes.c_double, ctypes.c_int,
            _C_DBL_P, _C_DBL_P,
            _C_DBL_P,
        ]
        L.rump_residual_frob_ub.restype = ctypes.c_int

        L.rump_sym_gram_exact.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _C_DBL_P, ctypes.c_int,
            _C_DBL_P, _C_DBL_P,
        ]
        L.rump_sym_gram_exact.restype = ctypes.c_int

        L.rump_verify_cholesky_residual.argtypes = [
            ctypes.c_int, _C_DBL_P, ctypes.c_double, _C_DBL_P, _C_DBL_P,
        ]
        L.rump_verify_cholesky_residual.restype = ctypes.c_int

        L.rump_sylvester_3x3_batch.argtypes = [
            ctypes.c_int64, ctypes.c_double,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P,
        ]
        L.rump_sylvester_3x3_batch.restype = ctypes.c_int64

        L.rump_fft1d_mr_batch.argtypes = [
            ctypes.c_int, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            ctypes.c_double,
        ]
        L.rump_fft1d_mr_batch.restype = ctypes.c_int

        L.rump_fft2d_mr_batch.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            ctypes.c_double,
        ]
        L.rump_fft2d_mr_batch.restype = ctypes.c_int

        L.rump_cheb_conv3d_mr.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        ]
        L.rump_cheb_conv3d_mr.restype = ctypes.c_int

        L.rump_nagata_strain_grid_check.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P,
        ]
        L.rump_nagata_strain_grid_check.restype = ctypes.c_int64

        L.rump_quad_form_batch_ub.argtypes = [
            ctypes.c_int, ctypes.c_int,
            _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P,
        ]
        L.rump_quad_form_batch_ub.restype = ctypes.c_int

        L.rump_nagata_assemble_forcing_orbit.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_I32_P,
            ctypes.c_int, _C_I32_P,
            _C_I32_P, _C_I32_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P,
        ]
        L.rump_nagata_assemble_forcing_orbit.restype = None

        L.rump_channel_assemble_forcing_orbit.argtypes = L.rump_nagata_assemble_forcing_orbit.argtypes
        L.rump_channel_assemble_forcing_orbit.restype = None

        L.rump_nagata_phys_adj_mr.argtypes = [
            ctypes.c_int64, ctypes.c_double,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P, _C_DBL_P, _C_DBL_P,
        ]
        L.rump_nagata_phys_adj_mr.restype = None

        L.rump_quad_form_stacked_ub.argtypes = [
            ctypes.c_int, ctypes.c_int,
            _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P,
            _C_DBL_P,
        ]
        L.rump_quad_form_stacked_ub.restype = ctypes.c_int

        L.rump_channel_fartail_combine_mr.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P,
            _C_DBL_P, _C_DBL_P,
        ]
        L.rump_channel_fartail_combine_mr.restype = None

        L.rump_channel_fartail_accum_orb_ub.argtypes = [
            ctypes.c_int, ctypes.c_double, ctypes.c_double,
            _C_DBL_P, _C_DBL_P, _C_DBL_P,
            _C_I32_P, _C_I32_P, _C_DBL_P,
        ]
        L.rump_channel_fartail_accum_orb_ub.restype = ctypes.c_int

    def set_threads(self, omp_threads=0, blas_threads=0):
        self.lib.rump_set_threads(int(omp_threads), int(blas_threads))

    def frob_norm_ub(self, M):
        M = np.ascontiguousarray(M, dtype=np.float64)
        return float(self.lib.rump_frob_norm_ub(_as_f64_ptr(M), M.size))

    def mr_mat_add_c(self, Am, Ar, Bm, Br):
        Am = np.ascontiguousarray(Am, dtype=np.float64)
        Ar = np.ascontiguousarray(Ar, dtype=np.float64)
        Bm = np.ascontiguousarray(Bm, dtype=np.float64)
        Br = np.ascontiguousarray(Br, dtype=np.float64)
        if Am.shape != Bm.shape or Ar.shape != Am.shape or Br.shape != Bm.shape:
            raise ValueError("Shape mismatch in mr_mat_add_c")
        Cm = np.empty_like(Am); Cr = np.empty_like(Ar)
        self.lib.rump_mr_mat_add(
            Am.size, _as_f64_ptr(Am), _as_f64_ptr(Ar),
            _as_f64_ptr(Bm), _as_f64_ptr(Br), _as_f64_ptr(Cm), _as_f64_ptr(Cr),
        )
        return Cm, Cr

    def mr_mat_sub_c(self, Am, Ar, Bm, Br):
        Am = np.ascontiguousarray(Am, dtype=np.float64)
        Ar = np.ascontiguousarray(Ar, dtype=np.float64)
        Bm = np.ascontiguousarray(Bm, dtype=np.float64)
        Br = np.ascontiguousarray(Br, dtype=np.float64)
        if Am.shape != Bm.shape or Ar.shape != Am.shape or Br.shape != Bm.shape:
            raise ValueError("Shape mismatch in mr_mat_sub_c")
        Cm = np.empty_like(Am); Cr = np.empty_like(Ar)
        self.lib.rump_mr_mat_sub(
            Am.size, _as_f64_ptr(Am), _as_f64_ptr(Ar),
            _as_f64_ptr(Bm), _as_f64_ptr(Br), _as_f64_ptr(Cm), _as_f64_ptr(Cr),
        )
        return Cm, Cr

    def mr_mat_scale_iv_c(self, Am, Ar, s_lo, s_hi):
        Am = np.ascontiguousarray(Am, dtype=np.float64)
        Ar = np.ascontiguousarray(Ar, dtype=np.float64)
        if Am.shape != Ar.shape:
            raise ValueError("Shape mismatch in mr_mat_scale_iv_c")
        if isinstance(s_lo, np.ndarray) or isinstance(s_hi, np.ndarray):
            slo_b = np.ascontiguousarray(np.broadcast_to(np.asarray(s_lo, dtype=np.float64), Am.shape))
            shi_b = np.ascontiguousarray(np.broadcast_to(np.asarray(s_hi, dtype=np.float64), Am.shape))
            if bool(np.array_equal(slo_b, shi_b)):
                return self.mr_mat_mul_elem_c(Am, Ar, slo_b, np.zeros_like(slo_b))
            sm, sr = iv_to_mr_arrays(slo_b, shi_b)
            return self.mr_mat_mul_elem_c(Am, Ar, sm, sr)
        s_lo_f = float(s_lo); s_hi_f = float(s_hi)
        if not (math.isfinite(s_lo_f) and math.isfinite(s_hi_f) and s_lo_f <= s_hi_f):
            raise ValueError(f"Invalid scale interval [{s_lo_f}, {s_hi_f}]")
        Cm = np.empty_like(Am); Cr = np.empty_like(Ar)
        self.lib.rump_mr_mat_scale_iv(
            Am.size, _as_f64_ptr(Am), _as_f64_ptr(Ar),
            s_lo_f, s_hi_f, _as_f64_ptr(Cm), _as_f64_ptr(Cr),
        )
        return Cm, Cr

    def mr_mat_mul_elem_c(self, Am, Ar, Bm, Br):
        Am = np.ascontiguousarray(Am, dtype=np.float64)
        Ar = np.ascontiguousarray(Ar, dtype=np.float64)
        Bm = np.ascontiguousarray(Bm, dtype=np.float64)
        Br = np.ascontiguousarray(Br, dtype=np.float64)
        if Am.shape != Bm.shape or Ar.shape != Am.shape or Br.shape != Bm.shape:
            raise ValueError("Shape mismatch in mr_mat_mul_elem_c")
        Cm = np.empty_like(Am); Cr = np.empty_like(Ar)
        self.lib.rump_mr_mat_mul_elem(
            Am.size, _as_f64_ptr(Am), _as_f64_ptr(Ar),
            _as_f64_ptr(Bm), _as_f64_ptr(Br), _as_f64_ptr(Cm), _as_f64_ptr(Cr),
        )
        return Cm, Cr

    def sqrt_ub_array(self, X):
        X = np.ascontiguousarray(X, dtype=np.float64)
        out = np.empty_like(X)
        self.lib.rump_sqrt_ub_array(X.size, _as_f64_ptr(X), _as_f64_ptr(out))
        return out

    def add_diag_inplace_err(self, M, n, add_val):
        if not (M.dtype == np.float64 and M.flags["C_CONTIGUOUS"]):
            raise TypeError("Expected C-contiguous float64 array")
        out_err = ctypes.c_double(0.0)
        self.lib.rump_add_diag_inplace_err(int(n), _as_f64_ptr(M), int(M.shape[1]), float(add_val), ctypes.byref(out_err))
        return float(out_err.value)

    def form_D_off_with_err(self, tau, L_col_c_mid, X_mid):
        L_col_c_mid = np.ascontiguousarray(L_col_c_mid, dtype=np.float64)
        X_mid = np.ascontiguousarray(X_mid, dtype=np.float64)
        n_col, nc_aug = L_col_c_mid.shape
        if X_mid.shape != (nc_aug, n_col):
            raise ValueError(f"X_mid shape {X_mid.shape} incompatible with L_col_c_mid {L_col_c_mid.shape}")
        D_off = np.empty((n_col, nc_aug), dtype=np.float64)
        err = ctypes.c_double(0.0)
        self.lib.rump_form_D_off_with_err(
            n_col, nc_aug, float(tau),
            _as_f64_ptr(L_col_c_mid), _as_f64_ptr(X_mid),
            _as_f64_ptr(D_off), ctypes.byref(err),
        )
        return D_off, float(err.value)

    def symmetrize_inplace_err(self, M):
        if not (M.dtype == np.float64 and M.flags["C_CONTIGUOUS"] and M.ndim == 2 and M.shape[0] == M.shape[1]):
            raise TypeError("Expected square C-contiguous float64 array")
        err = ctypes.c_double(0.0)
        self.lib.rump_symmetrize_inplace_err(M.shape[0], _as_f64_ptr(M), ctypes.byref(err))
        return float(err.value)

    def sub_scaled_add_diag_inplace_err(self, M, tau, G, diag_add):
        if not (M.dtype == np.float64 and M.flags["C_CONTIGUOUS"] and M.shape == G.shape and M.ndim == 2 and M.shape[0] == M.shape[1]):
            raise TypeError("Expected matching square C-contiguous float64 arrays")
        G = np.ascontiguousarray(G, dtype=np.float64)
        err = ctypes.c_double(0.0)
        self.lib.rump_sub_scaled_add_diag_inplace_err(
            M.shape[0], _as_f64_ptr(M), float(tau), _as_f64_ptr(G), float(diag_add), ctypes.byref(err)
        )
        return float(err.value)

    def cap_energy_accum_lo(self, mat, r_sc, row_rids, cap_lo, trans=False):
        mat = np.ascontiguousarray(mat, dtype=np.float64)
        row_rids = np.ascontiguousarray(row_rids, dtype=np.int32)
        if not (cap_lo.dtype == np.float64 and cap_lo.flags["C_CONTIGUOUS"]):
            raise TypeError("cap_lo must be C-contiguous float64")
        n_rows = mat.shape[1] if trans else mat.shape[0]
        n_cols = mat.shape[0] if trans else mat.shape[1]
        if len(row_rids) != n_rows or cap_lo.shape[1] != n_cols:
            raise ValueError("Dimension mismatch in cap_energy_accum_lo")
        self.lib.rump_cap_energy_accum_lo(
            n_rows, n_cols, int(trans),
            _as_f64_ptr(mat), int(mat.shape[1]), float(r_sc),
            _as_i32_ptr(row_rids), _as_f64_ptr(cap_lo),
        )

    def cap_rows_accum_lo(self, Cm, Cr, cap_rows_lo):
        Cm = np.ascontiguousarray(Cm, dtype=np.float64)
        Cr = np.ascontiguousarray(Cr, dtype=np.float64)
        if Cm.shape != Cr.shape or len(cap_rows_lo) != Cm.shape[0]:
            raise ValueError("Dimension mismatch in cap_rows_accum_lo")
        self.lib.rump_cap_rows_accum_lo(
            Cm.shape[0], Cm.shape[1], _as_f64_ptr(Cm), _as_f64_ptr(Cr), _as_f64_ptr(cap_rows_lo)
        )

    def fft2d_mr_batch(self, B, N0, N1, re_mid, re_rad, im_mid, im_rad, tw0, tw1, scale):
        rc = int(self.lib.rump_fft2d_mr_batch(
            int(B), int(N0), int(N1),
            _as_f64_ptr(re_mid), _as_f64_ptr(re_rad),
            _as_f64_ptr(im_mid), _as_f64_ptr(im_rad),
            _as_f64_ptr(tw0[0]), _as_f64_ptr(tw0[1]), _as_f64_ptr(tw0[2]), _as_f64_ptr(tw0[3]),
            _as_f64_ptr(tw1[0]), _as_f64_ptr(tw1[1]), _as_f64_ptr(tw1[2]), _as_f64_ptr(tw1[3]),
            float(scale),
        ))
        if rc != 0:
            raise RuntimeError(f"rump_fft2d_mr_batch failed rc={rc}")
        return rc

    def dgemm_mr(self, A_mid, B_mid, A_rad=None, B_rad=None, transA=False, transB=False):
        A_mid = np.ascontiguousarray(A_mid, dtype=np.float64)
        B_mid = np.ascontiguousarray(B_mid, dtype=np.float64)
        if A_rad is not None:
            A_rad = np.ascontiguousarray(A_rad, dtype=np.float64)
        if B_rad is not None:
            B_rad = np.ascontiguousarray(B_rad, dtype=np.float64)
        m = A_mid.shape[1] if transA else A_mid.shape[0]
        k = A_mid.shape[0] if transA else A_mid.shape[1]
        k2 = B_mid.shape[1] if transB else B_mid.shape[0]
        n = B_mid.shape[0] if transB else B_mid.shape[1]
        if k != k2:
            raise ValueError(f"Inner dim mismatch: {k} != {k2}")
        C_mid = np.empty((m, n), dtype=np.float64)
        C_rad = np.empty((m, n), dtype=np.float64)
        rc = self.lib.rump_dgemm_mr(
            int(transA), int(transB), m, n, k,
            _as_f64_ptr(A_mid), _as_f64_ptr(A_rad), A_mid.shape[1],
            _as_f64_ptr(B_mid), _as_f64_ptr(B_rad), B_mid.shape[1],
            _as_f64_ptr(C_mid), _as_f64_ptr(C_rad), n,
        )
        if rc != 0:
            raise RuntimeError(f"rump_dgemm_mr failed rc={rc}")
        return C_mid, C_rad

    def dgemm_exactA_scradB(self, A, B_mid, r_B=0.0, transA=False, transB=False, return_rad=False):
        A = np.ascontiguousarray(A, dtype=np.float64)
        B_mid = np.ascontiguousarray(B_mid, dtype=np.float64)
        m = A.shape[1] if transA else A.shape[0]
        k = A.shape[0] if transA else A.shape[1]
        k2 = B_mid.shape[1] if transB else B_mid.shape[0]
        n = B_mid.shape[0] if transB else B_mid.shape[1]
        if k != k2:
            raise ValueError(f"Inner dim mismatch: {k} != {k2}")
        C_mid = np.empty((m, n), dtype=np.float64)
        C_rad = np.empty((m, n), dtype=np.float64) if return_rad else None
        rad_frob = ctypes.c_double(0.0)
        max_rad = ctypes.c_double(0.0)
        rc = self.lib.rump_dgemm_exactA_scradB(
            int(transA), int(transB), m, n, k,
            _as_f64_ptr(A), A.shape[1],
            _as_f64_ptr(B_mid), float(r_B), B_mid.shape[1],
            _as_f64_ptr(C_mid), _as_f64_ptr(C_rad), n,
            ctypes.byref(rad_frob), ctypes.byref(max_rad),
        )
        if rc != 0:
            raise RuntimeError(f"rump_dgemm_exactA_scradB failed rc={rc}")
        if return_rad:
            return C_mid, C_rad, float(rad_frob.value), float(max_rad.value)
        return C_mid, float(rad_frob.value), float(max_rad.value)

    def residual_frob_ub(self, A, B_mid, r_B=0.0, D_mid=None, r_D=0.0,
                         transA=False, transB=False, return_iv=False):
        """Certify ||D - op(A)*op(B)||_F; if D_mid is None, D = I (identity)."""
        A = np.ascontiguousarray(A, dtype=np.float64)
        B_mid = np.ascontiguousarray(B_mid, dtype=np.float64)
        mode = 0 if D_mid is None else 1
        if D_mid is not None:
            D_mid = np.ascontiguousarray(D_mid, dtype=np.float64)
        m = A.shape[1] if transA else A.shape[0]
        k = A.shape[0] if transA else A.shape[1]
        n = B_mid.shape[0] if transB else B_mid.shape[1]
        R_lo = np.empty((m, n), dtype=np.float64) if return_iv else None
        R_hi = np.empty((m, n), dtype=np.float64) if return_iv else None
        out_frob = ctypes.c_double(0.0)
        rc = self.lib.rump_residual_frob_ub(
            mode, int(transA), int(transB), m, n, k,
            _as_f64_ptr(D_mid), float(r_D),
            _as_f64_ptr(A), A.shape[1],
            _as_f64_ptr(B_mid), float(r_B), B_mid.shape[1],
            _as_f64_ptr(R_lo), _as_f64_ptr(R_hi),
            ctypes.byref(out_frob),
        )
        if rc != 0:
            raise RuntimeError(f"rump_residual_frob_ub failed rc={rc}")
        if return_iv:
            return float(out_frob.value), R_lo, R_hi
        return float(out_frob.value)

    def sym_gram_exact(self, A, transA=False):
        """Certify G = A^T A (transA=True) or G = A A^T (transA=False) for exact A."""
        A = np.ascontiguousarray(A, dtype=np.float64)
        n = A.shape[1] if transA else A.shape[0]
        k = A.shape[0] if transA else A.shape[1]
        G_mid = np.empty((n, n), dtype=np.float64)
        rad_frob = ctypes.c_double(0.0)
        rc = self.lib.rump_sym_gram_exact(
            int(transA), n, k, _as_f64_ptr(A), A.shape[1],
            _as_f64_ptr(G_mid), ctypes.byref(rad_frob),
        )
        if rc != 0:
            raise RuntimeError(f"rump_sym_gram_exact failed rc={rc}")
        return G_mid, float(rad_frob.value)

    def verify_cholesky_residual(self, M_mid, shift, L):
        M_mid = np.ascontiguousarray(M_mid, dtype=np.float64)
        L = np.ascontiguousarray(L, dtype=np.float64)
        n = M_mid.shape[0]
        out = ctypes.c_double(0.0)
        rc = self.lib.rump_verify_cholesky_residual(
            n, _as_f64_ptr(M_mid), float(shift), _as_f64_ptr(L), ctypes.byref(out),
        )
        return rc, float(out.value)

    def certify_sym_min_eig_lo(self, M_mid, err_M_frob=0.0, target_shift=None):
        """Certify lower bound lam_lo <= lam_min(M) via Rump-Cholesky on M_mid - shift*I.
        Returns (lam_lo, eps_chol_frob, shift_used) or raises RuntimeError if not SPD."""
        M_mid = np.ascontiguousarray(M_mid, dtype=np.float64)
        n = M_mid.shape[0]
        if target_shift is None:
            # Untrusted approximate minimum eigenvalue estimate via symmetric shift
            eigs = np.linalg.eigvalsh(M_mid)
            lam_est = float(eigs[0])
            target_shift = lam_est - max(1e-7, 1e-4 * abs(lam_est))
        shift = float(target_shift)
        for attempt in range(8):
            try:
                H = M_mid.copy()
                H.flat[:: n + 1] -= shift
                L = np.linalg.cholesky(H)
            except np.linalg.LinAlgError:
                shift -= max(1e-5, 1e-3 * abs(shift) + 1e-5) * (2.0 ** attempt)
                continue
            rc, eps_chol = self.verify_cholesky_residual(M_mid, shift, L)
            if rc != 0:
                shift -= max(1e-5, 1e-3 * abs(shift) + 1e-5) * (2.0 ** attempt)
                continue
            # Rigorous lower bound in 266-bit Arb: shift - eps_chol - err_M_frob
            lam_lo_a = arb(shift) - arb(eps_chol) - arb(float(err_M_frob))
            lam_lo = arb_to_f64_iv(lam_lo_a)[0]
            return lam_lo, eps_chol, shift
        raise RuntimeError("Rump-Cholesky failed to certify symmetric min eigenvalue!")

    def certify_spec_norm_ub(self, A_mid, err_A_frob=0.0, rel_pad=1e-4):
        """Certify strict spectral norm upper bound ||A||_2 <= gamma_hi via Rump-Cholesky
        on gamma^2 I - G_mid where G_mid ~= A_mid^T A_mid (or A_mid A_mid^T)."""
        A_mid = np.ascontiguousarray(A_mid, dtype=np.float64)
        m, n = A_mid.shape
        transA = (m >= n)
        d = n if transA else m
        G_mid, G_rad_frob = self.sym_gram_exact(A_mid, transA=transA)

        # Untrusted power iteration to estimate ||G_mid||_2 (25 steps)
        rng = np.random.default_rng(20261211)
        v = rng.standard_normal(d)
        v /= max(np.linalg.norm(v), 1e-300)
        lam_est = 0.0
        for _ in range(28):
            w = G_mid @ v
            nw = float(np.linalg.norm(w))
            if nw == 0.0:
                lam_est = 0.0
                break
            v = w / nw
            lam_est = nw

        # Handle exact zero matrix safely
        base_g2 = max(lam_est, 1e-30) * (1.0 + max(rel_pad, 1e-6)) + 16.0 * G_rad_frob
        g2 = base_g2
        for attempt in range(10):
            # Form H = g2 * I - G_mid cleanly: M_mid = -G_mid, shift = -g2
            # Wait: M_mid - shift*I = (-G_mid) - (-g2)*I = g2*I - G_mid!
            # And (-G_mid) is exact bit-flip of G_mid (zero rounding error!).
            neg_G = -G_mid
            H = neg_G.copy()
            H.flat[:: d + 1] += g2
            try:
                L = np.linalg.cholesky(H)
            except np.linalg.LinAlgError:
                g2 = g2 * (1.0 + 0.005 * (2.0 ** attempt)) + 1e-12
                continue
            rc, eps_chol = self.verify_cholesky_residual(neg_G, -g2, L)
            if rc != 0:
                g2 = g2 * (1.0 + 0.005 * (2.0 ** attempt)) + 1e-12
                continue
            # Exact Weyl bound in 266-bit Arb:
            # g2*I - G_true = (g2*I - G_mid) + (G_mid - G_true) >= -(eps_chol + G_rad_frob)*I
            # => G_true <= (g2 + eps_chol + G_rad_frob) * I
            # => ||A_mid||_2 <= sqrt(g2 + eps_chol + G_rad_frob)
            # => ||A||_2 <= ||A_mid||_2 + err_A_frob
            tot_g2_a = arb(g2) + arb(eps_chol) + arb(G_rad_frob)
            norm_a = tot_g2_a.sqrt() + arb(float(err_A_frob))
            return arb_to_f64_iv(norm_a)[1]
        raise RuntimeError("Rump-Cholesky failed to certify spectral norm!")

    def certify_svd_split(self, M, K_svd, n_oversamp=32, n_iter=3):
        """Compute untrusted top-K_svd decomposition M ~= U_K @ S_K + R_K via randomized
        subspace iteration, then rigorously certify:
          M = U_K @ S_K + R_K + Delta_M,
          ||U_K||_2 <= u_hi, ||R_K||_2 + ||Delta_M||_F <= rem_hi, ||Delta_M||_F <= delta_frob_hi.
        Returns dict with U_K, S_K, R_K, u_hi, rem_hi, delta_frob_hi."""
        M = np.ascontiguousarray(M, dtype=np.float64)
        m, n = M.shape
        K_eff = min(int(K_svd), m, n)
        rng = np.random.default_rng(20261211 + K_eff)
        l = min(K_eff + n_oversamp, m, n)
        Omega = rng.standard_normal((n, l))
        Y = M @ Omega
        Q, _ = np.linalg.qr(Y, mode="reduced")
        for _ in range(n_iter):
            Z = M.T @ Q
            Qz, _ = np.linalg.qr(Z, mode="reduced")
            Y = M @ Qz
            Q, _ = np.linalg.qr(Y, mode="reduced")
        B = Q.T @ M
        Ub, sb, Vt = np.linalg.svd(B, full_matrices=False)
        U_K = np.ascontiguousarray(Q @ Ub[:, :K_eff], dtype=np.float64)
        S_K = np.ascontiguousarray((sb[:K_eff, None]) * Vt[:K_eff, :], dtype=np.float64)
        # Untrusted remainder R_K = fl(M - U_K @ S_K)
        R_K = np.ascontiguousarray(M - U_K @ S_K, dtype=np.float64)

        # Rigorous directed-rounding enclosure of D = M - R_K via C mr_mat_sub_c!
        z_r = np.zeros_like(M)
        D_mid, D_rad = self.mr_mat_sub_c(M, z_r, R_K, z_r)
        r_D = float(np.max(D_rad)) if D_rad.size else 0.0
        del z_r, D_rad
        delta_frob_hi = self.residual_frob_ub(U_K, S_K, r_B=0.0, D_mid=D_mid, r_D=r_D)

        u_hi = self.certify_spec_norm_ub(U_K, err_A_frob=0.0, rel_pad=1e-4)
        rem_only_hi = self.certify_spec_norm_ub(R_K, err_A_frob=0.0, rel_pad=1e-4)
        rem_hi = arb_to_f64_iv(arb(rem_only_hi) + arb(delta_frob_hi))[1]
        # Certified subspace orthogonality ||U_K^T R_K||_2 <= eps_orth for exact Pythagoras far-tail bound
        UtR_mid, UtR_rad_frob, _ = self.dgemm_exactA_scradB(U_K, R_K, r_B=0.0, transA=True)
        eps_orth = self.certify_spec_norm_ub(UtR_mid, err_A_frob=UtR_rad_frob, rel_pad=1e-4)
        del D_mid, R_K, UtR_mid
        return {
            "U_K": U_K,
            "S_K": S_K,
            "u_hi": u_hi,
            "rem_hi": rem_hi,
            "rem_only_hi": rem_only_hi,
            "eps_orth": eps_orth,
            "delta_frob_hi": delta_frob_hi,
        }

    def quad_form_batch_ub(self, Q_mid, Q_rad, Cr_mid, Cr_rad, Ci_mid, Ci_rad):
        Q_mid = np.ascontiguousarray(Q_mid, dtype=np.float64)
        Q_rad = np.ascontiguousarray(Q_rad, dtype=np.float64) if Q_rad is not None else None
        Cr_mid = np.ascontiguousarray(Cr_mid, dtype=np.float64)
        Cr_rad = np.ascontiguousarray(Cr_rad, dtype=np.float64) if Cr_rad is not None else None
        Ci_mid = np.ascontiguousarray(Ci_mid, dtype=np.float64)
        Ci_rad = np.ascontiguousarray(Ci_rad, dtype=np.float64) if Ci_rad is not None else None
        D, B = Cr_mid.shape
        E_hi = np.empty(B, dtype=np.float64)
        rc = self.lib.rump_quad_form_batch_ub(
            D, B,
            _as_f64_ptr(Q_mid), _as_f64_ptr(Q_rad),
            _as_f64_ptr(Cr_mid), _as_f64_ptr(Cr_rad),
            _as_f64_ptr(Ci_mid), _as_f64_ptr(Ci_rad),
            _as_f64_ptr(E_hi),
        )
        if rc != 0:
            raise RuntimeError(f"rump_quad_form_batch_ub failed rc={rc}")
        if not bool(np.all(np.isfinite(E_hi))):
            raise RuntimeError("rump_quad_form_batch_ub produced nonfinite energy upper bound!")
        return E_hi

    def quad_form_stacked_ub(self, Q_mid, Q_rad, C_mid, C_rad):
        Q_mid = np.ascontiguousarray(Q_mid, dtype=np.float64)
        Q_rad = np.ascontiguousarray(Q_rad, dtype=np.float64) if Q_rad is not None else None
        C_mid = np.ascontiguousarray(C_mid, dtype=np.float64)
        C_rad = np.ascontiguousarray(C_rad, dtype=np.float64) if C_rad is not None else None
        D, B2 = C_mid.shape
        if B2 % 2 != 0:
            raise ValueError(f"Expected even width 2*B, got {B2}")
        B = B2 // 2
        E_hi = np.empty(B, dtype=np.float64)
        rc = self.lib.rump_quad_form_stacked_ub(
            D, B,
            _as_f64_ptr(Q_mid), _as_f64_ptr(Q_rad),
            _as_f64_ptr(C_mid), _as_f64_ptr(C_rad),
            _as_f64_ptr(E_hi),
        )
        if rc != 0:
            raise RuntimeError(f"rump_quad_form_stacked_ub failed rc={rc}")
        if not bool(np.all(np.isfinite(E_hi))):
            raise RuntimeError("rump_quad_form_stacked_ub produced nonfinite energy upper bound!")
        return E_hi

    def cheb_conv3d_mr(self, a_rm, a_rr, a_im, a_ir, b_rm, b_rr, b_im, b_ir, Nth, Ny_out):
        Nx, Nz, Ny_in = a_rm.shape
        twx = get_arb_fft_twiddles(Nx, +1)
        twz = get_arb_fft_twiddles(Nz, +1)
        twt = get_arb_fft_twiddles(Nth, +1)
        c_rm = np.empty((Nx, Nz, Ny_out), dtype=np.float64)
        c_rr = np.empty((Nx, Nz, Ny_out), dtype=np.float64)
        c_im = np.empty((Nx, Nz, Ny_out), dtype=np.float64)
        c_ir = np.empty((Nx, Nz, Ny_out), dtype=np.float64)
        rc = self.lib.rump_cheb_conv3d_mr(
            Nx, Nz, Nth, Ny_in, Ny_out,
            _as_f64_ptr(np.ascontiguousarray(a_rm)), _as_f64_ptr(np.ascontiguousarray(a_rr)),
            _as_f64_ptr(np.ascontiguousarray(a_im)), _as_f64_ptr(np.ascontiguousarray(a_ir)),
            _as_f64_ptr(np.ascontiguousarray(b_rm)), _as_f64_ptr(np.ascontiguousarray(b_rr)),
            _as_f64_ptr(np.ascontiguousarray(b_im)), _as_f64_ptr(np.ascontiguousarray(b_ir)),
            _as_f64_ptr(c_rm), _as_f64_ptr(c_rr), _as_f64_ptr(c_im), _as_f64_ptr(c_ir),
            _as_f64_ptr(twx[0]), _as_f64_ptr(twx[1]), _as_f64_ptr(twx[2]), _as_f64_ptr(twx[3]),
            _as_f64_ptr(twz[0]), _as_f64_ptr(twz[1]), _as_f64_ptr(twz[2]), _as_f64_ptr(twz[3]),
            _as_f64_ptr(twt[0]), _as_f64_ptr(twt[1]), _as_f64_ptr(twt[2]), _as_f64_ptr(twt[3]),
        )
        if rc != 0:
            raise RuntimeError(f"rump_cheb_conv3d_mr failed rc={rc}")
        return c_rm, c_rr, c_im, c_ir
