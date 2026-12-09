#!/usr/bin/env python3
"""
Compare a freshly rerun verification JSON against its locked reference JSON,
ignoring ONLY non-semantic timing, worker-count, host, and timestamp fields.
"""
import argparse
import json
import math
import sys

IGNORED_KEYS = {
    "elapsed_s",
    "probe_10modes_wall_s",
    "total_wall_s",
    "wall_s",
    "workers",
    "host",
    "timestamp_utc",
    "cost_usd",
}


def _scan_finite(obj, path, label, errors):
    """Recursively reject NaN/Inf anywhere in nested dicts/lists, including ignored metadata."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errors.append(f"{path}: non-finite {label} value {obj!r}")
    elif isinstance(obj, dict):
        for k in sorted(obj.keys()):
            _scan_finite(obj[k], f"{path}.{k}", label, errors)
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _scan_finite(v, f"{path}[{idx}]", label, errors)


def compare_objects(a, b, path="root", errors=None, max_rel_diff=None, rel_tol=1e-13, exact=False):
    if errors is None:
        errors = []
    if max_rel_diff is None:
        max_rel_diff = [0.0]

    # Reject non-finite floats unconditionally (never accept paired NaNs or Infs)
    if isinstance(a, float) and not math.isfinite(a):
        errors.append(f"{path}: non-finite rerun value {a!r}")
        return errors
    if isinstance(b, float) and not math.isfinite(b):
        errors.append(f"{path}: non-finite locked value {b!r}")
        return errors

    if type(a) is not type(b):
        if (not exact) and isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            fa, fb = float(a), float(b)
            if not (math.isfinite(fa) and math.isfinite(fb)):
                errors.append(f"{path}: non-finite numeric value rerun={a!r} locked={b!r}")
                return errors
            if fa != fb:
                if fb == 0.0 or fa == 0.0 or not math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=0.0):
                    errors.append(f"{path}: numeric mismatch rerun={a!r} vs locked={b!r}")
                else:
                    max_rel_diff[0] = max(max_rel_diff[0], abs(fa - fb) / max(abs(fa), abs(fb)))
            return errors
        errors.append(f"{path}: type mismatch rerun={type(a).__name__} vs locked={type(b).__name__}")
        return errors

    if isinstance(a, dict):
        # Recursively reject non-finite values anywhere inside ignored metadata keys too
        for k_meta in sorted((set(a.keys()) | set(b.keys())) & IGNORED_KEYS):
            if k_meta in a:
                _scan_finite(a[k_meta], f"{path}.{k_meta}", "rerun metadata", errors)
            if k_meta in b:
                _scan_finite(b[k_meta], f"{path}.{k_meta}", "locked metadata", errors)
        keys_a = set(a.keys()) - IGNORED_KEYS
        keys_b = set(b.keys()) - IGNORED_KEYS
        if keys_a != keys_b:
            only_a = sorted(keys_a - keys_b)
            only_b = sorted(keys_b - keys_a)
            errors.append(f"{path}: key set mismatch only_in_rerun={only_a} only_in_locked={only_b}")
        for k in sorted(keys_a & keys_b):
            compare_objects(a[k], b[k], f"{path}.{k}", errors, max_rel_diff, rel_tol=rel_tol, exact=exact)
    elif isinstance(a, list):
        if len(a) != len(b):
            errors.append(f"{path}: length mismatch rerun={len(a)} vs locked={len(b)}")
            return errors
        for idx, (va, vb) in enumerate(zip(a, b)):
            compare_objects(va, vb, f"{path}[{idx}]", errors, max_rel_diff, rel_tol=rel_tol, exact=exact)
    elif isinstance(a, float):
        if a != b:
            if exact or a == 0.0 or b == 0.0 or not math.isclose(a, b, rel_tol=rel_tol, abs_tol=0.0):
                errors.append(f"{path}: float mismatch rerun={a!r} vs locked={b!r}")
            else:
                max_rel_diff[0] = max(max_rel_diff[0], abs(a - b) / max(abs(a), abs(b)))
        elif exact and a == 0.0 and math.copysign(1.0, a) != math.copysign(1.0, b):
            errors.append(f"{path}: signed-zero mismatch rerun={a!r} vs locked={b!r}")
    else:
        if a != b:
            errors.append(f"{path}: value mismatch rerun={a!r} vs locked={b!r}")
    return errors


def main():
    if sys.flags.optimize != 0:
        raise RuntimeError("Refusing to run under Python -O/-OO optimization.")
    ap = argparse.ArgumentParser(description="Diff rerun verification JSON vs locked JSON (ignoring timing/worker metadata).")
    ap.add_argument("rerun_json", type=str)
    ap.add_argument("locked_json", type=str)
    ap.add_argument("--exact", action="store_true", help="Require bit-exact float equality (rel_tol=0).")
    args = ap.parse_args()

    with open(args.rerun_json) as f:
        rerun_obj = json.load(f)
    with open(args.locked_json) as f:
        locked_obj = json.load(f)

    max_rel = [0.0]
    rel_tol = 0.0 if args.exact else 1e-13
    errs = compare_objects(rerun_obj, locked_obj, max_rel_diff=max_rel, rel_tol=rel_tol, exact=args.exact)
    if errs:
        print(f"DIFF_RERUN_VS_LOCKED: FAIL ({len(errs)} mismatches between {args.rerun_json} and {args.locked_json})")
        for e in errs[:25]:
            print("  MISMATCH:", e)
        sys.exit(1)
    if max_rel[0] == 0.0:
        print(f"DIFF_RERUN_VS_LOCKED: PASS ({args.rerun_json} == {args.locked_json}, exact equality on all non-metadata fields)")
    else:
        print(f"DIFF_RERUN_VS_LOCKED: PASS ({args.rerun_json} ~= {args.locked_json}, max_rel_diff={max_rel[0]:.3e} <= {rel_tol:.1e}, abs_tol=0)")


if __name__ == "__main__":
    main()
