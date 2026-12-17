# Computer-Assisted Existence Proof of a 3D Wall-Bounded Plane Couette Equilibrium in Nagata's Symmetry Class (`v2.0.0` / `hal-05902713` v2)

This repository provides the **100% open-source CPU cold from-source verifier**, exact Shen-Fourier input data, locked cold-replay proof certificates, archived v1 dual-GPU cross-check JSONs (aggregate SASS metadata only; per-kernel symbol dumps and GPU build logs omitted), unvalidated NumPy/SciPy binary64 multi-grid branch-identification script, table/figure generators, and LaTeX manuscript for:

> **Kristoffer Selberg**, *A Computer-Assisted Existence Proof of a Three-Dimensional Wall-Bounded Plane Couette Equilibrium in Nagata's Symmetry Class* (`hal-05902713`, v2 Open-CPU Revision, 2026).

Public repository: `https://github.com/krisselberg/nagata-3d-cap-cert` (tag `v2.0.0`, MIT License). **Zero closed-source binaries and zero GPU hardware are required to reproduce the complete proof of Theorem 1.1 from raw spectral data (`data/nagata_Re140_final.npz`).**

## Main Theorem Summary (`r* = 2.40e-6`)

At Reynolds number $\mathrm{Re} = 140$ with exact binary-dyadic horizontal wavenumbers $\alpha = 9/16$ and $\beta = 9/8$ on $\Omega = [0, 32\pi/9) \times (-1, 1) \times [0, 16\pi/9)$ and Nagata's order-four symmetry group $\mathcal{G}$, there exists a unique classical $C^\infty(\overline{\Omega})^3$ perturbation $u^* \in V_{\mathcal{G}}$ (solving the homogeneous-wall perturbation equation $u^*|_{y=\pm 1} = 0$, so $u_{\mathrm{tot}}^* = y\,\hat{e}_x + u^*$ solves the unforced steady Navier-Stokes equations classically with moving no-slip walls $u_{\mathrm{tot}}^*|_{y=\pm 1} = (\pm 1, 0, 0)^T$) inside $\overline{B}_{V_{\mathcal{G}}}(\bar{u}, r^*)$ at the **settled single consistent radius $r^* = 2.40 \times 10^{-6}$**.

Both the primary Open-CPU Cold v2 proof and the archived dual-GPU v1 cross-check evaluate the radii polynomial strictly on their **own independent constants** (zero GPU/CPU constant mixing), and their overlapping uniqueness intervals prove they certify the exact same equilibrium $u^* \in V_{\mathcal{G}}$:

| Quantity | Open-CPU Cold v2 (Primary, zero GPU code) | GPU v1 Cross-Check (`sm_80` A100 / `sm_90` H100) |
| :--- | :--- | :--- |
| Execution & Provenance | `38.9 min` (`2,331.3 s`) on 64-vCPU AMD EPYC 7B13 under `python3 -OO`; `0` Python AST `assert`s; `0` unguarded FMAs / `15,775` decoded insns; `39,261` Stokes modes live in 269-bit Arb (`19,265` live IVT half-period OS roots); 7 cold-replay source SHA-256s bound | `480.6 s` (`sm_80`) / `340.2 s` (`sm_90`); max `2.1 ppm` spread on the 6 headline quantities (4 common sig. figs.); aggregate SASS metadata only |
| Approximate perturbation $\bar{u}$ | Exact binary-dyadic Shen-Fourier ($3{,}885$ modes; exact $0$ in BC, $\nabla\cdot$, $\Omega_R$, $\mathcal{S}$) | Same raw `data/nagata_Re140_final.npz` (`sha256: 18690ae6...`) |
| Nonlinear residual $\|F(\bar{u})\|_{V^*}$ | $\le 1.2509 \times 10^{-8}$ (`0x1.adcca5d4ca6fbp-27`) | $\le 2.6512 \times 10^{-9}$ |
| Coercivity matrix margin $\lambda_{\min}(Q_3)$ | $\ge 0.0711331$ ($\|W\|_V \le 6.04438$) | $\ge 0.0484848$ (`sm_80`) / $\ge 0.0484847$ (`sm_90`) ($\|W\|_V \le 6.07390$) |
| Inverse linearized norm $K_0$ | $\le 84.9727$ (`0x1.53e4048045f7ap+6`) | $\le 125.2743$ (`sm_80`) / $\le 125.2745$ (`sm_90`) |
| Radii-polynomial constants $(Y_0, Z_1, Z_2)$ | $Y_0 \le 1.0630 \times 10^{-6}$, $Z_1 \le 0.03437$, $Z_2 \le 6.0116 \times 10^4$ | $Y_0 \le 3.3213 \times 10^{-7}$, $Z_1 \le 0.05067$, $Z_2 \le 8.8628 \times 10^4$ |
| Admissible subinterval $[r_-, r_+]$ (certified interior, $p < 0$) | $[1.1887 \times 10^{-6},\, 1.4874 \times 10^{-5}]$ ($p(r_-) \le -2.822 \times 10^{-12}$, $p(r_+) \le -3.083 \times 10^{-10}$) | $[3.6209 \times 10^{-7},\, 1.0349 \times 10^{-5}]$ (inward-rounded, $p < 0$) |
| Settled certified radius $r^*$ | $2.40 \times 10^{-6}$ (`0x1.421f5f40d8376p-19`) | $2.40 \times 10^{-6}$ (HAL v1: $7.2417 \times 10^{-7}$) |
| Radii polynomial $p(r^*)$ | $\le -9.0835 \times 10^{-7} < 0$ (`-0x1.e7abd4e894c39p-21`) | $\le -1.4357 \times 10^{-6} < 0$ (`-1.435798e-6` / `-1.435796e-6`) |
| Contraction factor $Z_1 + Z_2 r^*$ | $\le 0.17864 < 1$ ($Z_1 + 2 Z_2 r^* \le 0.32292$) | $\le 0.26337 < 1$ ($Z_1 + 2 Z_2 r^* \le 0.47608$) |
| Non-laminar separation $\|\bar{u}\|_V / r^*$ | $\ge 4.829 \times 10^5$ ($\|u^*\|_V \ge 1.159150$) | Same $\bar{u}$ ($\|\bar{u}\|_V \ge 1.159153$) |
| Strict 3D two-pair lower bounds | $(\pm 1,0) \ge 0.041992$, $(0,\pm 1) \ge 0.402620$ ($\|\partial_e u^*\|_{L^2_\mu} \ge 0.041989$ $\forall$ unit $e$) | $\|\partial_x u^*\|_{L^2_\mu} \ge 0.092832 > 3.86 \times 10^4\, r^*$ |
| Numerical branch identification (unvalidated) | Numerically identified with lower branch (`EQ1`) via separate unvalidated NumPy/SciPy binary64 continuation: $0.40\%$ rel. $V$-dist ($\approx 0.0046076$, ${\approx}1{,}920\, r^*$ or $310\, r_+$) to `EQ1` vs. $48.49\%$ to `EQ2` at $(6,8,24)$; unvalidated fold estimates $135.56 \to 128.54 \to 127.63$ | Same unvalidated branch-identification check |

**HAL v1 to v2 Radius Adjustment & Uniqueness-Ball Identity:** HAL v1 (`hal-05902713` v1) used the GPU radius $r^*_{\mathrm{v1}} = 7.2417 \times 10^{-7}$, which lies below the open-CPU lower endpoint $r_-^{\mathrm{CPU}} = 1.1887 \times 10^{-6}$ (because the open-CPU binary64 Rump-BLAS residual is $\le 1.2509 \times 10^{-8}$ versus $\le 2.6512 \times 10^{-9}$ on GPU). This v2 revision moves to the single settled consistent radius $r^* = 2.40 \times 10^{-6}$ where **both** GPU v1 and Open-CPU v2 close strictly on their own independent constants. Since $\overline{B}_{V_{\mathcal{G}}}(\bar{u}, 7.2417 \times 10^{-7}) \subset \overline{B}_{V_{\mathcal{G}}}(\bar{u}, 2.40 \times 10^{-6}) \subset \overline{B}_{V_{\mathcal{G}}}(\bar{u}, 1.0349 \times 10^{-5}) \subset \overline{B}_{V_{\mathcal{G}}}(\bar{u}, 1.4874 \times 10^{-5})$, the open-CPU v2 certificate and both archived dual-GPU v1 certificates are mathematically guaranteed to enclose the exact same equilibrium $u^* \in V_{\mathcal{G}}$.

## Open-CPU Verification Architecture & Core Audit

- **Zero-FMA C/OpenMP Rump-BLAS (`Makefile`, `src/rump_blas_cap.c`, `src/rump_blas_cap.h`, `src/rump_blas_py.py`):** Compiled with `-std=c99 -O2 -fopenmp -frounding-math -ffp-contract=off -mno-fma -fno-fast-math -fno-associative-math -fno-reciprocal-math`. Hardware rounding calls (`FE_UPWARD` and `FE_TONEAREST`, obtaining downward bounds via exact IEEE-754 negation $-\mathrm{RU}(-(x \circ y))$ under `FE_UPWARD`) check `fesetround(...) == 0` and abort on error. Automated `objdump` disassembly verifies `0` unguarded FMA instructions across `15,775` decoded x86_64 instructions, while the `-DMUTANT_FMA_INJECT` positive control (`vfmadd132sd`) is caught automatically. (Note: `15,775` decoded instructions is the `x86_64` GCC figure from the archived cold replay, while Apple Silicon `arm64` decodes `12,460` instructions, both with `0` unguarded FMAs.)
- **Core Soundness & Mutant Battery (`src/audit_core_g0.py`, `results/cold_replay_v2/g0_core_audit_x86_64_v2.json`):** `0` violations across `4,096` DGEMM/subnormal `1e-320` entries (`1,332`-bit Arb, `10/10` env mutants caught), `4/4` Cholesky negative controls + nonsymmetric rejection, `128/128` Sylvester indefinite controls + exact singular 1-ULP RO mutant, `512` FFT/conv/quadratic entries (`12/12` RO + `12/12` env mutants caught), and `5/5` directed C assembly RO mutants + exact binary64 `Fraction` counterexample enclosure.
- **Cold From-Source Replay (`src/nagata_prep_arb.py`, `src/verify_nagata_open_cpu.py`, `results/cold_replay_v2/nagata_Re140_open_cpu_cold_v2_cert.json`):** Cold-regenerates Shen arrays, exact $V_{\mathcal{G}}$ checks, 12 base fields on CC-192/CC-104, all `39,261` Stokes modes (`19,265` live 269-bit Arb IVT OS root verifications, each verified strictly inside its exact $j$-th half-period interval), all `2,113,536` strain nodes, all 5 dense Jacobian blocks, dense Rump-BLAS algebra, and 100% exhaustive far-tail scan (`5,075 x 2,356 x 2` core orbits + `512` SVD rows) directly from `data/nagata_Re140_final.npz` under `python3 -OO` (`0` Python AST `assert` statements across the entire repository; `provenance.src_sha256` inside the certificate JSON binds the 7 cold-replay pipeline source files (`Makefile`, `src/rump_blas_cap.c`, `src/rump_blas_cap.h`, `src/rump_blas_py.py`, `src/nagata_prep_arb.py`, `src/verify_nagata_open_cpu.py`, and `src/audit_core_g0.py`), which constitute the entire code loaded by the cold open-CPU replay, while the 6 auxiliary/legacy scripts in `src/` are not imported by the cold replay and are locked in `results/manifest_sha256.json`).

## Quickstart & Reproduction (Self-Contained on Fresh `git clone`, Zero External Downloads)

```bash
# Single-command fresh-clone verification (builds C core, runs Gate G0, regenerates
# tables/figures, compiles manuscript PDF, and runs full audit + mutant self-tests):
./reproduce.sh

# Or run each stage individually:
# 1. Build zero-FMA Rump-BLAS shared library + planted mutant libraries
make

# 2. Run Gate G0 core soundness, disassembly, and mutant battery under python3 -OO
python3 -OO src/audit_core_g0.py --out results/rerun/g0_core_audit.json

# 3. Run full cold from-source Open-CPU proof (~38.9 min on 64-vCPU EPYC, zero GPU code)
python3 -OO src/verify_nagata_open_cpu.py \
  --sol-npz data/nagata_Re140_final.npz \
  --out results/rerun/nagata_Re140_open_cpu_cold_v2_cert.json

# 4. Run deterministic paper-number, inequality, PDF-text, SHA-256 manifest, & mutant audit
python3 -OO scripts/verify_paper_numbers.py --self-test-mutants
```

## Dependencies

- **C/OpenMP/OpenBLAS:** GCC (Linux x86_64 or macOS Homebrew GCC) + OpenBLAS + `objdump`.
- **Python (`>= 3.10`):** `numpy`, `python-flint` (`FLINT/Arb` 269-bit ball arithmetic), `matplotlib` (table/figure regeneration), `scipy` (optional unvalidated `src/verify_nagata_branch_id.py`).
- **LaTeX:** `pdflatex` + `bibtex`.

## License

All open-CPU verifiers, C/OpenMP Rump-BLAS sources, proof certificates, scripts, and manuscript sources are released under the MIT License (`LICENSE`).
