#ifndef RUMP_BLAS_CAP_H
#define RUMP_BLAS_CAP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Open-CPU Rump-BLAS & Directed-Rounding Verification Core (MIT License)
 *
 * Pure textbook open-CPU methods:
 *   - IEEE-754 binary64 directed rounding under FE_UPWARD (with downward bounds
 *     obtained by exact IEEE-754 negation -RU(-(x op y))), zero-FMA compilation
 *     (-frounding-math -ffp-contract=off), and explicit compiler barriers.
 *   - Order-independent Rump-Higham / Jeannerod-Rump BLAS error bounds:
 *       |fl(A B) - A B| <= gamma_k |A||B| + (k+2)*DBL_MIN
 *     via standard OpenBLAS / CBLAS dgemm/dsyrk in FE_TONEAREST, with all
 *     error envelopes and norm reductions evaluated under strict FE_UPWARD.
 * ============================================================================ */

/* Verify IEEE-754 binary64 environment: round-to-nearest default, live
 * FE_UPWARD switching (with negation-based downward rounding), gradual
 * subnormals (FTZ=0, DAZ=0).
 * Returns 0 on success, negative error code on failure. */
int rump_check_ieee754_env(void);

/* Dynamically configure OpenMP and OpenBLAS thread counts (0 = leave unchanged). */
void rump_set_threads(int omp_threads, int blas_threads);

/* Return 1 if compiled with mutant flags, 0 for clean verified build. */
int rump_is_mutant_build(void);

/* Strict FE_UPWARD Frobenius norm upper bounds. */
double rump_frob_norm_ub(const double *M, size_t n);
double rump_frob_norm_mr_ub(const double *mid, const double *rad, size_t n);
double rump_frob_norm_scrad_ub(const double *mid, double r_sc, size_t n);

/* Strict FE_UPWARD row/column L1 norms of a row-major (m x k) matrix. */
void rump_row_l1_ub(const double *A, int m, int k, double *row_l1);
void rump_col_l1_ub(const double *A, int m, int k, double *col_l1);

/* Strict FE_UPWARD directed-rounding elementwise midpoint-radius arithmetic and assembly helpers. */
void rump_mr_mat_add(
    size_t n,
    const double *Am, const double *Ar,
    const double *Bm, const double *Br,
    double *Cm, double *Cr
);

void rump_mr_mat_sub(
    size_t n,
    const double *Am, const double *Ar,
    const double *Bm, const double *Br,
    double *Cm, double *Cr
);

void rump_mr_mat_scale_iv(
    size_t n,
    const double *Am, const double *Ar,
    double s_lo, double s_hi,
    double *Cm, double *Cr
);

void rump_mr_mat_mul_elem(
    size_t n,
    const double *Am, const double *Ar,
    const double *Bm, const double *Br,
    double *Cm, double *Cr
);

void rump_sqrt_ub_array(size_t n, const double *x, double *out);

void rump_add_diag_inplace_err(
    int n, double *M, int lda, double add_val, double *out_max_err
);

void rump_form_D_off_with_err(
    int n_col, int nc_aug, double tau,
    const double *L_col_c_mid, const double *X_mid,
    double *D_off_mid, double *out_frob_err
);

void rump_symmetrize_inplace_err(
    int n, double *M, double *out_frob_err
);

void rump_sub_scaled_add_diag_inplace_err(
    int n, double *M, double tau, const double *G, double diag_add,
    double *out_frob_err
);

void rump_cap_energy_accum_lo(
    int n_rows, int n_cols, int trans,
    const double *mat, int ldm, double r_sc,
    const int32_t *row_rids,
    double *cap_lo
);

void rump_cap_rows_accum_lo(
    int K_s, int n_cols,
    const double *Cm, const double *Cr,
    double *cap_rows_lo
);

int rump_channel_svd_accum_orb_ub(
    int B, double morb_f,
    const double *e1, const double *e2,
    double *acc_hi
);

/* General midpoint-radius matrix multiply:
 *   C = A * B   where A is (m x k), B is (k x n), all row-major.
 *   A_rad and/or B_rad may be NULL (treated as exact 0).
 *   transA / transB: 0 = NoTrans, 1 = Trans.
 *   Computes C_mid (m x n) and C_rad (m x n) such that
 *     |A_true * B_true - C_mid| <= C_rad  componentwise.
 * Returns 0 on success, negative on precondition failure (e.g. k*u >= 0.25). */
int rump_dgemm_mr(
    int transA, int transB,
    int m, int n, int k,
    const double *A_mid, const double *A_rad, int lda,
    const double *B_mid, const double *B_rad, int ldb,
    double *C_mid, double *C_rad, int ldc
);

/* Fast specialized product for exact A (m x k) and midpoint-scalar-radius B (k x n)
 * with |B_true - B_mid| <= r_B (r_B >= 0):
 *   Computes C_mid = fl(op(A) * op(B_mid)), and returns strict upper bound on
 *   ||op(A) * op(B_true) - C_mid||_F in *out_rad_frob (and max entry rad in *out_max_rad).
 *   If C_rad_out != NULL, writes entrywise C_rad (m x n). */
int rump_dgemm_exactA_scradB(
    int transA, int transB,
    int m, int n, int k,
    const double *A, int lda,
    const double *B_mid, double r_B, int ldb,
    double *C_mid, double *C_rad_out, int ldc,
    double *out_rad_frob, double *out_max_rad
);

/* Certified Frobenius norm of residual R = D - op(A) * op(B), where:
 *   - If mode == 0: D = I (identity, requires m == n)
 *   - If mode == 1: D = D_mid (m x n) with scalar radius r_D >= 0
 *   - A is exact (m x k), B = B_mid +- r_B (k x n).
 * Returns strict upper bound ||D_true - op(A)*op(B_true)||_F in *out_res_frob,
 * and optionally stores entrywise [R_lo, R_hi] if non-NULL. */
int rump_residual_frob_ub(
    int mode, int transA, int transB,
    int m, int n, int k,
    const double *D_mid, double r_D,
    const double *A, int lda,
    const double *B_mid, double r_B, int ldb,
    double *R_lo_out, double *R_hi_out,
    double *out_res_frob
);

/* Certified symmetric Gram matrix G = A^T A (transA=1, A is k x n -> G is n x n)
 * or G = A A^T (transA=0, A is n x k -> G is n x n) for exact A:
 * Writes full symmetric G_mid (n x n) and returns strict Frobenius error bound
 * *out_gram_rad_frob >= ||G_mid - G_true||_F. */
int rump_sym_gram_exact(
    int transA, int n, int k,
    const double *A, int lda,
    double *G_mid,
    double *out_gram_rad_frob
);

/* Verify Rump-Cholesky factorization of symmetric matrix M_mid - shift * I ~= L L^T:
 *   M_mid is (n x n) symmetric row-major, L is (n x n) lower-triangular row-major
 *   (upper triangle ignored/zeroed internally).
 *   Computes strict upper bound eps_chol >= ||(M_mid - shift*I) - L L^T||_F.
 *   Also verifies all diag(L) > 0 and all entries of L are finite.
 *   Returns 0 if valid L with finite eps_chol, negative if L invalid/non-PD. */
int rump_verify_cholesky_residual(
    int n,
    const double *M_mid,
    double shift,
    const double *L,
    double *out_eps_chol_frob
);

/* Verified zero-FMA directed-rounding 3x3 Sylvester PD check on N symmetric
 * strain matrices S(p) + S_grid * I_3, where each entry has [lo, hi] interval:
 *   s00, s11, s22, s01, s02, s12 (each length N).
 * Returns total count of failed points (0 = ALL STRICTLY PD).
 * Writes minimum lower bound of the 3rd principal minor to *out_min_m3_lo. */
int64_t rump_sylvester_3x3_batch(
    int64_t N,
    double S_grid,
    const double *s00_lo, const double *s00_hi,
    const double *s11_lo, const double *s11_hi,
    const double *s22_lo, const double *s22_hi,
    const double *s01_lo, const double *s01_hi,
    const double *s02_lo, const double *s02_hi,
    const double *s12_lo, const double *s12_hi,
    double *out_min_m3_lo
);

/* Verified zero-FMA midpoint-radius 1D radix-2 FFT (power-of-2 length N)
 * on batch B contiguous complex vectors (each length N), using 266-bit Arb
 * precomputed twiddle intervals tw_{re,im}_{mid,rad}[0..N/2-1].
 * If scale != 1.0, multiplies output by exact binary power-of-2 scale (e.g. 1/N).
 * Operates IN-PLACE on (re_mid, re_rad, im_mid, im_rad).
 * Returns 0 on success, negative on invalid N. */
int rump_fft1d_mr_batch(
    int B, int N,
    double *re_mid, double *re_rad,
    double *im_mid, double *im_rad,
    const double *tw_re_mid, const double *tw_re_rad,
    const double *tw_im_mid, const double *tw_im_rad,
    double scale
);

/* Verified zero-FMA midpoint-radius 2D radix-2 FFT (N0 x N1, both power-of-2)
 * on a batch of B 2D arrays, each of size N0*N1 (row-major).
 * Operates IN-PLACE on (re_mid, re_rad, im_mid, im_rad). */
int rump_fft2d_mr_batch(
    int B, int N0, int N1,
    double *re_mid, double *re_rad,
    double *im_mid, double *im_rad,
    const double *tw0_re_mid, const double *tw0_re_rad,
    const double *tw0_im_mid, const double *tw0_im_rad,
    const double *tw1_re_mid, const double *tw1_re_rad,
    const double *tw1_im_mid, const double *tw1_im_rad,
    double scale
);

/* Verified zero-FMA midpoint-radius 3D Fourier-Fourier-Chebyshev convolution
 * (Nx x Nz x Ny_out, with Chebyshev reflected to Nth = 2*(Ny_pad) FFT along y).
 * Transforms A and B to physical space (Nx x Nz x Nth), multiplies pointwise
 * in midpoint-radius arithmetic, and transforms back to Fourier-Chebyshev space.
 * All dimensions Nx, Nz, Nth must be powers of 2. */
int rump_cheb_conv3d_mr(
    int Nx, int Nz, int Nth, int Ny_in, int Ny_out,
    const double *a_rm, const double *a_rr, const double *a_im, const double *a_ir,
    const double *b_rm, const double *b_rr, const double *b_im, const double *b_ir,
    double *c_rm, double *c_rr, double *c_im, double *c_ir,
    const double *twx_rm, const double *twx_rr, const double *twx_im, const double *twx_ir,
    const double *twz_rm, const double *twz_rr, const double *twz_im, const double *twz_ir,
    const double *twt_rm, const double *twt_rr, const double *twt_im, const double *twt_ir
);

/* Verified zero-FMA 3D Nagata full-grid strain check (Nx x Nz x (Nth_half+1))
 * directly from the 6 complex Fourier-Chebyshev strain coefficient arrays
 * S_hat[6, Nx, Nz, Ny_b1] (in midpoint-radius). Evaluates physical S(p) via
 * outward-rounded 3D mid-rad FFT and runs 3x3 Sylvester PD on every node.
 * Returns total failed node count (0 = ALL 2,113,536 NODES STRICTLY PD). */
int64_t rump_nagata_strain_grid_check(
    int Nx, int Nz, int Nth, int Ny_b1,
    double S_grid,
    const double *s_hat_rm, const double *s_hat_rr,
    const double *s_hat_im, const double *s_hat_ir,
    const double *twx_rm, const double *twx_rr, const double *twx_im, const double *twx_ir,
    const double *twz_rm, const double *twz_rr, const double *twz_im, const double *twz_ir,
    const double *twt_rm, const double *twt_rr, const double *twt_im, const double *twt_ir,
    double *out_min_m3_lo
);

/* Certified quadratic-form batch upper bound:
 *   E_hi[b] >= Re(c_b^* Q c_b)  for b = 0..B-1,
 * where Q is real-symmetric (D x D) with midpoint Q_mid and radius Q_rad (or NULL),
 * and C_re, C_im are (D x B) row-major midpoint-radius matrices.
 * Uses Rump-BLAS DGEMM + FE_UPWARD column contraction. */
int rump_quad_form_batch_ub(
    int D, int B,
    const double *Q_mid, const double *Q_rad,
    const double *Cr_mid, const double *Cr_rad,
    const double *Ci_mid, const double *Ci_rad,
    double *E_hi_out
);

/* Certified Nagata Jacobian forcing assembly for a single output canonical orbit (kxi, kzi):
 * Assembles the 6*Ny1 forcing vector (Re/Im of fx, fy, fz weighted by wq) for all
 * n_cols coupled core columns (or adjoint B0^* when adj==1).
 * Output F_mid, F_rad have shape (6*Ny1, n_cols) row-major so they multiply directly
 * against row modes Phi_row (n_rows, 6*Ny1) via rump_dgemm_mr! */
void rump_nagata_assemble_forcing_orbit(
    int kxi, int kzi, int adj,
    int Ny1, int Kx_b, int Kz_b,
    double alpha, double beta, double Re, double morb_scale,
    const double *wq_mid, const double *wq_rad,
    const double *bf_rm, const double *bf_rr, const double *bf_im, const double *bf_ir,
    const int32_t *bf_nz,
    int n_cols, const int32_t *col_ids,
    const int32_t *mode_kx, const int32_t *mode_kz,
    const double *U_rm, const double *U_rr, const double *U_im, const double *U_ir,
    const double *V_rm, const double *V_rr, const double *V_im, const double *V_ir,
    const double *W_rm, const double *W_rr, const double *W_im, const double *W_ir,
    const double *DU_rm, const double *DU_rr, const double *DU_im, const double *DU_ir,
    const double *DV_rm, const double *DV_rr, const double *DV_im, const double *DV_ir,
    const double *DW_rm, const double *DW_rr, const double *DW_im, const double *DW_ir,
    double *F_mid, double *F_rad
);

/* Identical Cartesian orbit-forcing assembler for 3D Plane Poiseuille Channel (Z_y + S_z:
 * sv = (kx % 2 == 0) ? +1 : -1, half-channel y in [0, 1] nodes). */
void rump_channel_assemble_forcing_orbit(
    int kxi, int kzi, int adj,
    int Ny1, int Kx_b, int Kz_b,
    double alpha, double beta, double Re, double morb_scale,
    const double *wq_mid, const double *wq_rad,
    const double *bf_rm, const double *bf_rr, const double *bf_im, const double *bf_ir,
    const int32_t *bf_nz,
    int n_cols, const int32_t *col_ids,
    const int32_t *mode_kx, const int32_t *mode_kz,
    const double *U_rm, const double *U_rr, const double *U_im, const double *U_ir,
    const double *V_rm, const double *V_rr, const double *V_im, const double *V_ir,
    const double *W_rm, const double *W_rr, const double *W_im, const double *W_ir,
    const double *DU_rm, const double *DU_rr, const double *DU_im, const double *DU_ir,
    const double *DV_rm, const double *DV_rr, const double *DV_im, const double *DV_ir,
    const double *DW_rm, const double *DW_rr, const double *DW_im, const double *DW_ir,
    double *F_mid, double *F_rad
);

/* Fast zero-FMA OpenMP physical-space complex midpoint-radius adjoint forcing kernel
 * for SVD far-tail rows (Nagata Cartesian).
 * bf_*: shape (12, N_pts), psi_*: shape (12, N_pts), out f_*: shape (3, N_pts). */
void rump_nagata_phys_adj_mr(
    int64_t N_pts, double Re_f,
    const double *bf_rm, const double *bf_rr, const double *bf_im, const double *bf_ir,
    const double *psi_rm, const double *psi_rr, const double *psi_im, const double *psi_ir,
    double *f_rm, double *f_rr, double *f_im, double *f_ir
);

/* Certified quadratic-form batch upper bound for [Re | Im] horizontally stacked
 * C_mid, C_rad of shape (D x 2*B): computes E_hi_out[b] >= Re(c_b^* Q c_b)
 * using a SINGLE rump_dgemm_mr call + FE_UPWARD contraction. */
int rump_quad_form_stacked_ub(
    int D, int B,
    const double *Q_mid, const double *Q_rad,
    const double *C_mid, const double *C_rad,
    double *E_hi_out
);

/* Fast zero-FMA OpenMP Channel far-tail Stokes vorticity/divergence combination:
 * Given F_m, F_r of shape (6*Ny, B) (blocks: gxr, gxi, gyr, gyi, gzr, gzi) and
 * exact integer scalars (ak_s, bk_s, k2_f), outputs horizontally stacked (Ny, 2*B)
 * [Re | Im] midpoint-radius arrays:
 *   GE = [-bk_s*gxi + ak_s*gzi |  bk_s*gxr - ak_s*gzr]
 *   GD = [-ak_s*gxi - bk_s*gzi |  ak_s*gxr + bk_s*gzr]
 *   KY = [k2_f*gyr             |  k2_f*gyi           ]. */
void rump_channel_fartail_combine_mr(
    int Ny, int B,
    double ak_s, double bk_s, double k2_f,
    const double *F_m, const double *F_r,
    double *GE_m, double *GE_r,
    double *GD_m, double *GD_r,
    double *KY_m, double *KY_r
);

/* Strict FE_UPWARD far-tail Bessel + uncaptured residual orbit accumulation.
 * Fails closed (returns negative error code) on any nonfinite value, negative upper energy,
 * or enclosure contradiction (bess_sq < cap_row). */
int rump_channel_fartail_accum_orb_ub(
    int B, double morb_f, double delta_bess,
    const double *e1, const double *e2,
    const double *cap_row,
    const int32_t *col_ids, const int32_t *c_to_corb,
    double *dst_row
);

#ifdef __cplusplus
}
#endif

#endif /* RUMP_BLAS_CAP_H */
