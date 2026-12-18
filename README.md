# A Computer-Assisted Proof of a Three-Dimensional Equilibrium of Plane Couette Flow

This repository contains the complete, self-contained open-source CPU verification code, exact dyadic Shen--Fourier input data, numerical branch-identification script, locked cold-replay certificate, and manuscript sources for:

> **Kristoffer Selberg**, *A Computer-Assisted Proof of a Three-Dimensional Equilibrium of Plane Couette Flow* (2026).

All computations required for Theorem 1.1 run cold from the raw spectral checkpoint (`data/nagata_Re140_final.npz`) on standard CPU hardware using C99/OpenMP/OpenBLAS and `python-flint` (Arb 269-bit ball arithmetic), under the MIT License.

## Main Theorem Summary

At $\mathrm{Re} = 140$, $\alpha = 9/16$, $\beta = 9/8$ on $\Omega = [0, 32\pi/9) \times (-1, 1) \times [0, 16\pi/9)$ with moving no-slip walls $u_{\mathrm{tot}}|_{y=\pm 1} = (\pm 1, 0, 0)^T$ and Nagata's symmetry group $\mathcal{G}$, there exists a classical $C^\infty(\overline{\Omega})^3$ steady perturbation $u^* \in V_{\mathcal{G}}$ (with horizontally periodic pressure $p^*$, zero imposed mean pressure gradient) satisfying:

- **Existence enclosure:** $\|u^* - \bar{u}\|_V \le r^* = 2.40 \times 10^{-6}$ ($p(r^*) \le -9.0812 \times 10^{-7} < 0$, contraction $Z_1 + Z_2 r^* \le 0.17866 < 1$).
- **Local uniqueness in $V_{\mathcal{G}}$:** Unique within $\overline{B}_{V_{\mathcal{G}}}(\bar{u}, r_+)$ for $r_+ = 1.48 \times 10^{-5}$ ($p(r_+) \le -5.9539 \times 10^{-8} < 0$).
- **Non-laminarity & strict 3D:** $\|u^*\|_V \ge 1.159150$ and $\inf_{e \in S^1} \|\partial_e u^*\|_{L^2_\mu} \ge 0.041989 > 0$.
- **Self-consistent printed constants:** $\lambda_0 = 0.07113$, $\|W\|_V \le 6.04438$, $K_0 \le 84.977$, $\|F(\bar{u})\|_{V^*} \le 1.2509 \times 10^{-8}$, $Y_0 \le 1.0630 \times 10^{-6}$, $Z_1 \le 0.03437$, $Z_2 \le 6.0120 \times 10^{4}$.

## Quickstart & Reproduction

```bash
# 1. Build the C99 directed-rounding / Rump-BLAS library + negative-control builds
make

# 2. Run arithmetic soundness & negative-control battery against 269-bit Arb
python3 -OO src/audit_core_g0.py --out results/rerun/g0_core_audit.json

# 3. Run the complete cold from-source CPU proof (~38.9 min on 64-vCPU AMD EPYC)
python3 -OO src/verify_nagata_open_cpu.py \
  --sol-npz data/nagata_Re140_final.npz \
  --out results/rerun/nagata_Re140_open_cpu_cold_v2_cert.json

# Or run the full quick check (build + soundness battery + tables/PDF + manifest audit):
./reproduce.sh --quick
```

## Arithmetic Model

- **Elementwise primitives (`src/rump_blas_cap.c`):** Hardware upward rounding (`FE_UPWARD`) set/restored per OpenMP thread inside every parallel region, lower bounds via $-\mathrm{RU}(-(x \circ y))$, empty inline-assembly barriers (`asm volatile`) preventing compiler folding/reordering across rounding-mode transitions, and zero `libm` transcendentals.
- **Dense BLAS products:** OpenBLAS `cblas_dgemm` in round-to-nearest enclosed a priori via Rump's error bound (Rump 2012; Higham 2002; Jeannerod & Rump 2013), valid for arbitrary summation order with or without FMA inside the BLAS kernel.
- **Spectral & scalar verification:** 269-bit FLINT/Arb ball arithmetic for all 39,261 Stokes modes (19,265 live IVT Orr--Sommerfeld roots), quadrature/Bessel envelopes, Sylvester minors of $Q_3 - \lambda_0 I_3$, and the radii polynomial.

## License

MIT License (`LICENSE`).
