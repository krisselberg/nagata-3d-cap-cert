#!/usr/bin/env bash
# Single-command CPU verification and manuscript reproduction pipeline for:
#   "A Computer-Assisted Proof of a Three-Dimensional Equilibrium of Plane Couette Flow" (v2.1.0)
#
# Usage:
#   ./reproduce.sh [--quick] [--full-cold-replay]
#
# Default (--quick): builds librump_blas_cap.so and negative-control mutants,
# runs the arithmetic soundness battery under python3 -OO, regenerates LaTeX
# tables and figures, compiles paper/manuscript.pdf, and runs
# python3 -OO scripts/verify_paper_numbers.py --self-test-mutants.
# Pass --full-cold-replay to also re-run the complete ~38.9 min (64-vCPU EPYC)
# cold from-source proof directly from data/nagata_Re140_final.npz.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

RUN_FULL=0
for arg in "$@"; do
  case "$arg" in
    --quick) RUN_FULL=0 ;;
    --full-cold-replay) RUN_FULL=1 ;;
    *)
      echo "Unknown option: $arg" >&2
      echo "Usage: ./reproduce.sh [--quick] [--full-cold-replay]" >&2
      exit 2
      ;;
  esac
done

PYTHON="${PYTHON:-python3}"
PYTHON_ARB="${PYTHON_ARB:-$PYTHON}"
PYTHON_PLOT="${PYTHON_PLOT:-$PYTHON}"

echo "=== [1/4] Building C99 Directed-Rounding / Rump-BLAS Library & Negative Controls ==="
make

echo "=== [2/4] Running Arithmetic Soundness & Negative-Control Battery (python3 -OO) ==="
mkdir -p results/rerun
"$PYTHON_ARB" -OO src/audit_core_g0.py --out results/rerun/g0_core_audit.json

if [[ "$RUN_FULL" -eq 1 ]]; then
  echo "=== [2b/4] Running Full Cold From-Source CPU Proof (python3 -OO) ==="
  "$PYTHON_ARB" -OO src/verify_nagata_open_cpu.py \
    --sol-npz data/nagata_Re140_final.npz \
    --out results/rerun/nagata_Re140_open_cpu_cold_v2_cert.json
fi

echo "=== [3/4] Regenerating Tables/Figures & Compiling Manuscript PDF ==="
rm -rf build/rerun_paper
mkdir -p build/rerun_paper/figures
cp paper/manuscript.tex paper/references.bib build/rerun_paper/
"$PYTHON_PLOT" -OO scripts/make_tables_and_figs.py --out-dir build/rerun_paper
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

echo "=== [4/4] Deterministic Number, Closure, AST-Assert, & SHA-256 Manifest Audit (python3 -OO) ==="
"$PYTHON_PLOT" -OO scripts/verify_paper_numbers.py --self-test-mutants
echo "=== NAGATA v2.1.0 CPU REPRODUCTION COMPLETE ==="
