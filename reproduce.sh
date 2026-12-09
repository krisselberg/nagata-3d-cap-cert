#!/usr/bin/env bash
# Single-command CPU verification & manuscript reproduction pipeline for:
#   "A Computer-Assisted Existence Proof of a Three-Dimensional Wall-Bounded
#    Plane Couette Equilibrium in Nagata's Symmetry Class" (Re = 140, alpha = 9/16, beta = 9/8)
#
# Usage:
#   ./reproduce.sh [--cpu-only] [--assets-dir <DIR>] [--release-url <URL>] [--workers <N>]
#
# Default mode is --cpu-only: verifies all locked certificates, binary assets,
# standalone >=266-bit CPU FLINT/Arb audits, regenerated tables/figures, PDF build,
# and SHA-256 manifest without mutating tracked files (git status stays clean).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

MODE="--cpu-only"
ASSETS_DIR="${ASSETS_DIR:-}"
RELEASE_URL="${RELEASE_URL:-https://github.com/krisselberg/nagata-3d-cap-cert/releases/download/v1.0.0}"
WORKERS="${WORKERS:-$(python3 -c 'import os; print(min(8, os.cpu_count() or 4))')}"
PYTHON="${PYTHON:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu-only)
      MODE="--cpu-only"
      shift
      ;;
    --assets-dir)
      ASSETS_DIR="$2"
      shift 2
      ;;
    --assets-dir=*)
      ASSETS_DIR="${1#*=}"
      shift
      ;;
    --release-url)
      RELEASE_URL="$2"
      shift 2
      ;;
    --workers)
      WORKERS="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      echo "Usage: ./reproduce.sh [--cpu-only] [--assets-dir <DIR>] [--release-url <URL>] [--workers <N>]" >&2
      exit 2
      ;;
  esac
done

# Auto-detect python binaries for python-flint (Arb) and matplotlib (tables/figures)
PYTHON_ARB="${PYTHON_ARB:-$PYTHON}"
PYTHON_PLOT="${PYTHON_PLOT:-$PYTHON}"
if ! "$PYTHON_ARB" -c "import flint" >/dev/null 2>&1; then
  for cand in "$ROOT_DIR/../.venv/bin/python"; do
    if [[ -x "$cand" ]] && "$cand" -c "import flint" >/dev/null 2>&1; then
      PYTHON_ARB="$cand"
      break
    fi
  done
fi
if ! "$PYTHON_PLOT" -c "import matplotlib" >/dev/null 2>&1; then
  for cand in python3 /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import matplotlib" >/dev/null 2>&1; then
      PYTHON_PLOT="$cand"
      break
    fi
  done
fi

# Large binary certificate archives distributed as v1.0.0 release assets (SHA-256 locked in results/manifest_sha256.json)
RELEASE_ASSETS=(
  "nagata_Re140_exact_shen.npz"
  "arb_exact_tables_and_modes.npz"
  "sm80_a100_arb_spotcheck.npz"
  "sm80_a100_g1_b2.npz"
  "sm80_a100_gpu.log"
  "sm90_h100_arb_spotcheck.npz"
  "sm90_h100_g1_b2.npz"
  "sm90_h100_far_tail_bundle.npz"
  "sm90_h100_svd256_bundle.npz"
  "arb_spotcheck_unified.npz"
  "g1_arb_test_unified.npz"
  "gpu_run.log"
)

fetch_release_assets() {
  mkdir -p results
  for fname in "${RELEASE_ASSETS[@]}"; do
    dst="results/${fname}"
    if [[ -f "$dst" ]]; then
      continue
    fi
    if [[ -n "$ASSETS_DIR" && -f "${ASSETS_DIR}/${fname}" ]]; then
      echo "  [assets-dir] Copying ${fname} -> ${dst}"
      cp "${ASSETS_DIR}/${fname}" "$dst"
    else
      echo "  [release] Fetching ${RELEASE_URL}/${fname} -> ${dst}"
      if ! curl -fSL "${RELEASE_URL}/${fname}" -o "$dst"; then
        rm -f "$dst"
        echo "ERROR: Could not download ${fname} from ${RELEASE_URL}." >&2
        echo "  For offline/pre-release verification, pass: ./reproduce.sh --cpu-only --assets-dir /path/to/v1.0.0/assets" >&2
        echo "  Note: nagata_Re140_exact_shen.npz & arb_exact_tables_and_modes.npz are CPU-regenerable via src/prep_exact_nagata_arb.py," >&2
        echo "  while GPU spotcheck & far-tail archives come from the v1.0.0 release assets." >&2
        exit 1
      fi
    fi
  done
}

echo "=== [1/5] Staging Binary Certificate Assets (v1.0.0 Release / --assets-dir) ==="
fetch_release_assets
echo "  (verified presence of all v1.0.0 binary certificate assets in results/)"

echo "=== [2/5] Independent >=266-bit CPU FLINT/Arb Kernel & Proof Verification (sm_80 & sm_90 -> results/rerun/) ==="
"$PYTHON_ARB" src/verify_arb_cpu_nagata.py --tag sm80_a100
"$PYTHON_ARB" scripts/diff_rerun_vs_locked.py --exact \
  results/rerun/sm80_a100_arb_cpu_verification.json \
  results/sm80_a100_arb_cpu_verification.json

"$PYTHON_ARB" src/verify_arb_cpu_nagata.py --tag sm90_h100
"$PYTHON_ARB" scripts/diff_rerun_vs_locked.py --exact \
  results/rerun/sm90_h100_arb_cpu_verification.json \
  results/sm90_h100_arb_cpu_verification.json

echo "=== [3/5] Independent >=266-bit CPU FLINT/Arb Sampled & Captured-Energy Far-Tail Audit (256 Core Modes + 512 SVD Rows -> results/rerun/) ==="
"$PYTHON_ARB" src/verify_far_tail_arb_independent.py \
  --bundle results/sm90_h100_far_tail_bundle.npz \
  --svd-bundle results/sm90_h100_svd256_bundle.npz \
  --spec configs/verification_spec.json \
  --workers "$WORKERS"
"$PYTHON_ARB" scripts/diff_rerun_vs_locked.py --exact \
  results/rerun/sm90_h100_arb_far_tail_bundle256.json \
  results/sm90_h100_arb_far_tail_bundle256.json

echo "=== [4/5] Regenerating Tables/Figures & Compiling Manuscript PDF Cleanly ==="
rm -rf build/rerun_paper
mkdir -p build/rerun_paper/figures
cp paper/manuscript.tex paper/references.bib build/rerun_paper/
"$PYTHON_PLOT" scripts/make_tables_and_figs.py --out-dir build/rerun_paper
for tabf in tab_summary_bounds.tex tab_shell_decomposition.tex tab_arb_verification.tex; do
  diff -u "paper/${tabf}" "build/rerun_paper/${tabf}"
done
(
  cd build/rerun_paper
  pdflatex -interaction=nonstopmode manuscript.tex >/dev/null
  bibtex manuscript >/dev/null
  pdflatex -interaction=nonstopmode manuscript.tex >/dev/null
  pdflatex -interaction=nonstopmode manuscript.tex >/dev/null
)
echo "  (regenerated tables match paper/tab_*.tex byte-for-byte; built build/rerun_paper/manuscript.pdf)"

echo "=== [5/5] Deterministic Number, Inequality, & Full SHA-256 Manifest Verification ==="
"$PYTHON_ARB" scripts/verify_paper_numbers.py --self-test-mutants

echo "=== CPU VERIFICATION & REPRODUCTION COMPLETE ==="
