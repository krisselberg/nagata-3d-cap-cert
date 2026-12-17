#if !defined(__GNUC__) || defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif

#include "rump_blas_cap.h"

#include <cblas.h>
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__) || defined(__APPLE__)
extern void openblas_set_num_threads(int num_threads) __attribute__((weak));
extern int  openblas_get_num_threads(void) __attribute__((weak));
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

static int g_max_blas_threads = 0;
static int g_cur_blas_threads = 0;

void rump_set_threads(int omp_threads, int blas_threads) {
    if (omp_threads > 0) {
        omp_set_num_threads(omp_threads);
    }
    if (blas_threads > 0) {
        g_max_blas_threads = blas_threads;
        g_cur_blas_threads = blas_threads;
        if (openblas_set_num_threads) openblas_set_num_threads(blas_threads);
    }
}

static inline void rump_ensure_blas_threads(int want) {
    if (!openblas_set_num_threads) return;
    if (g_max_blas_threads <= 0) {
        g_max_blas_threads = openblas_get_num_threads ? openblas_get_num_threads() : 1;
        g_cur_blas_threads = g_max_blas_threads;
    }
    int target = (want <= 0 || want > g_max_blas_threads) ? g_max_blas_threads : want;
    if (target != g_cur_blas_threads) {
        openblas_set_num_threads(target);
        g_cur_blas_threads = target;
    }
}

/* ============================================================================
 * Mutant compilation switches (used ONLY for negative-control Gate G0 tests)
 *   - Clean build:          FE_UPWARD (lower bounds via negation), envelope sign +1
 *   - MUTANT_ROUNDING_ONLY: switches RUMP_FE_UP from FE_UPWARD to FE_DOWNWARD
 *   - MUTANT_ENVELOPE_SIGN: flips radius/envelope signs to negative
 *   - MUTANT_FMA_INJECT:    injects FMA probe for objdump positive control
 * ============================================================================ */
#if defined(MUTANT_ROUNDING_ONLY)
#define RUMP_FE_UP FE_DOWNWARD
#define RUMP_FE_DN FE_UPWARD
#else
#define RUMP_FE_UP FE_UPWARD
#define RUMP_FE_DN FE_DOWNWARD
#endif

int rump_is_mutant_build(void) {
#if defined(MUTANT_ROUNDING_ONLY) || defined(MUTANT_ENVELOPE_SIGN) || defined(MUTANT_FMA_INJECT)
    return 1;
#else
    return 0;
#endif
}

#if defined(MUTANT_FMA_INJECT)
/* Positive control for Gate G0 objdump FMA detection on both arm64 and x86_64. */
double rump_mutant_fma_probe(double a, double b, double c) {
#if defined(__aarch64__)
    double out;
    __asm__ volatile("fmadd %d0, %d1, %d2, %d3" : "=w"(out) : "w"(a), "w"(b), "w"(c));
    return out;
#else
    return __builtin_fma(a, b, c);
#endif
}
#endif

/* Compiler optimization barrier for binary64 values: prevents hoisting or
 * folding arithmetic across fesetround() or cancelling -(-x). */
static inline double fp_b(double x) {
#if defined(__x86_64__) || defined(_M_X64)
    __asm__ volatile("" : "+x"(x));
#elif defined(__aarch64__)
    __asm__ volatile("" : "+w"(x));
#else
    volatile double vx = x;
    x = vx;
#endif
    return x;
}

static inline void set_ru(void) {
    if (fesetround(RUMP_FE_UP) != 0) abort();
    __asm__ volatile("" ::: "memory");
}

static inline void set_rn(void) {
    if (fesetround(FE_TONEAREST) != 0) abort();
    __asm__ volatile("" ::: "memory");
}

/* Directed-rounding primitives assuming thread rounding mode == RUMP_FE_UP!
 * Exact IEEE-754 identity: RD(x op y) == -RU(-(x op y)). */
static inline double ru_add(double a, double b) {
    return fp_b(fp_b(a) + fp_b(b));
}
static inline double rd_add(double a, double b) {
    return -fp_b(fp_b(-a) + fp_b(-b));
}
static inline double ru_sub(double a, double b) {
    return fp_b(fp_b(a) + fp_b(-b));
}
static inline double rd_sub(double a, double b) {
    return -fp_b(fp_b(-a) + fp_b(b));
}
static inline double ru_mul(double a, double b) {
    return fp_b(fp_b(a) * fp_b(b));
}
static inline double rd_mul(double a, double b) {
    return -fp_b(fp_b(-a) * fp_b(b));
}
static inline double ru_div(double a, double b) {
    return fp_b(fp_b(a) / fp_b(b));
}
static inline double ru_sqrt(double a) {
    return fp_b(sqrt(fp_b(a)));
}

/* Midpoint-radius scalar ops (assuming active RUMP_FE_UP rounding mode!) */
static inline void mr_add(double am, double ar, double bm, double br,
                          double *cm, double *cr) {
    double hi = ru_add(am, bm);
    double lo = rd_add(am, bm);
    double half_w = ru_mul(0.5, ru_sub(hi, lo));
    double mid = ru_add(lo, half_w);
    double e1 = ru_sub(hi, mid);
    double e2 = ru_sub(mid, lo);
    double er = (e1 > e2) ? e1 : e2;
#if defined(MUTANT_ENVELOPE_SIGN)
    er = -fabs(er);
#endif
    *cm = mid;
    *cr = ru_add(ru_add(ar, br), er);
}

static inline void mr_sub(double am, double ar, double bm, double br,
                          double *cm, double *cr) {
    mr_add(am, ar, -bm, br, cm, cr);
}

static inline void mr_mul(double am, double ar, double bm, double br,
                          double *cm, double *cr) {
    double hi = ru_mul(am, bm);
    double lo = rd_mul(am, bm);
    double half_w = ru_mul(0.5, ru_sub(hi, lo));
    double mid = ru_add(lo, half_w);
    double e1 = ru_sub(hi, mid);
    double e2 = ru_sub(mid, lo);
    double er = (e1 > e2) ? e1 : e2;
    double abs_a = fabs(am);
    double abs_b = fabs(bm);
    double prop = ru_add(ru_mul(abs_a, br), ru_mul(ar, ru_add(abs_b, br)));
#if defined(MUTANT_ENVELOPE_SIGN)
    er = -fabs(er);
    prop = -fabs(prop);
#endif
    *cm = mid;
    *cr = ru_add(prop, er);
}

static inline void mr_cmul(double arm, double arr, double aim, double air,
                           double brm, double brr, double bim, double bir,
                           double *crm, double *crr, double *cim, double *cir) {
    double t1m, t1r, t2m, t2r, t3m, t3r, t4m, t4r;
    mr_mul(arm, arr, brm, brr, &t1m, &t1r);
    mr_mul(aim, air, bim, bir, &t2m, &t2r);
    mr_sub(t1m, t1r, t2m, t2r, crm, crr);
    mr_mul(arm, arr, bim, bir, &t3m, &t3r);
    mr_mul(aim, air, brm, brr, &t4m, &t4r);
    mr_add(t3m, t3r, t4m, t4r, cim, cir);
}

static inline void mr_cmac(double arm, double arr, double aim, double air,
                           double brm, double brr, double bim, double bir,
                           double *acc_rm, double *acc_rr,
                           double *acc_im, double *acc_ir) {
    double pm_r, pr_r, pm_i, pr_i;
    mr_cmul(arm, arr, aim, air, brm, brr, bim, bir, &pm_r, &pr_r, &pm_i, &pr_i);
    mr_add(*acc_rm, *acc_rr, pm_r, pr_r, acc_rm, acc_rr);
    mr_add(*acc_im, *acc_ir, pm_i, pr_i, acc_im, acc_ir);
}

/* Interval [lo, hi] ops assuming active RUMP_FE_UP rounding mode! */
typedef struct {
    double lo;
    double hi;
} iv_t;

static inline iv_t iv_add(iv_t a, iv_t b) {
    iv_t r;
    r.lo = rd_add(a.lo, b.lo);
    r.hi = ru_add(a.hi, b.hi);
    return r;
}

static inline iv_t iv_sub(iv_t a, iv_t b) {
    iv_t r;
    r.lo = rd_sub(a.lo, b.hi);
    r.hi = ru_sub(a.hi, b.lo);
    return r;
}

static inline iv_t iv_mul(iv_t a, iv_t b) {
    double u1 = ru_mul(a.lo, b.lo);
    double u2 = ru_mul(a.lo, b.hi);
    double u3 = ru_mul(a.hi, b.lo);
    double u4 = ru_mul(a.hi, b.hi);
    double hi = u1;
    if (u2 > hi) hi = u2;
    if (u3 > hi) hi = u3;
    if (u4 > hi) hi = u4;

    double d1 = rd_mul(a.lo, b.lo);
    double d2 = rd_mul(a.lo, b.hi);
    double d3 = rd_mul(a.hi, b.lo);
    double d4 = rd_mul(a.hi, b.hi);
    double lo = d1;
    if (d2 < lo) lo = d2;
    if (d3 < lo) lo = d3;
    if (d4 < lo) lo = d4;

    iv_t r = {lo, hi};
    return r;
}

static inline iv_t iv_sqr(iv_t a) {
    iv_t r;
    if (a.lo >= 0.0) {
        r.lo = rd_mul(a.lo, a.lo);
        r.hi = ru_mul(a.hi, a.hi);
    } else if (a.hi <= 0.0) {
        r.lo = rd_mul(a.hi, a.hi);
        r.hi = ru_mul(a.lo, a.lo);
    } else {
        double m = (fabs(a.lo) > fabs(a.hi)) ? fabs(a.lo) : fabs(a.hi);
        r.lo = 0.0;
        r.hi = ru_mul(m, m);
    }
    return r;
}

static inline void iv_to_mr_ru(iv_t iv, double *cm, double *cr) {
    double half_w = ru_mul(0.5, ru_sub(iv.hi, iv.lo));
    double mid = ru_add(iv.lo, half_w);
    double e1 = ru_sub(iv.hi, mid);
    double e2 = ru_sub(mid, iv.lo);
    double rad = (e1 > e2) ? e1 : e2;
#if defined(MUTANT_ENVELOPE_SIGN)
    rad = -fabs(rad);
#endif
    *cm = mid;
    *cr = rad;
}

/* ============================================================================
 * 1. IEEE-754 Hardware Environment Verification
 * ============================================================================ */
int rump_check_ieee754_env(void) {
    if (fegetround() != FE_TONEAREST) return -1;

#if defined(__x86_64__) || defined(_M_X64)
    unsigned int mxcsr = _mm_getcsr();
    /* Bit 15 = FTZ (0x8000), Bit 6 = DAZ (0x0040): both MUST be 0! */
    if ((mxcsr & 0x8040u) != 0u) return -2;
#endif

    /* Subnormal gradual underflow test */
    volatile double s = DBL_MIN;
    volatile double half = 0.5;
    double sub = fp_b(s * half);
    if (!(sub > 0.0 && sub < DBL_MIN && fp_b(sub + sub) == DBL_MIN)) {
        return -3;
    }

    /* Live FE_UPWARD (and negation-based downward) verification (skip check if intentional mutant) */
    if (!rump_is_mutant_build()) {
        set_ru();
        double up = ru_add(1.0, 1e-300);
        double dn = rd_sub(1.0, 1e-300);
        set_rn();
        if (!(up > 1.0 && dn < 1.0)) return -4;
    }
    return 0;
}

/* ============================================================================
 * 2. Directed-Rounding Norms
 * ============================================================================ */
double rump_frob_norm_ub(const double *M, size_t n) {
    double total = 0.0;
    #pragma omp parallel
    {
        set_ru();
        double loc = 0.0;
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++) {
            double v = M[i];
            loc = ru_add(loc, ru_mul(v, v));
        }
        #pragma omp critical
        {
            total = ru_add(total, loc);
        }
        set_rn();
    }
    set_ru();
    double res = ru_sqrt(total);
    set_rn();
    return res;
}

double rump_frob_norm_mr_ub(const double *mid, const double *rad, size_t n) {
    double total = 0.0;
    #pragma omp parallel
    {
        set_ru();
        double loc = 0.0;
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++) {
            double mag = ru_add(fabs(mid[i]), rad[i]);
            loc = ru_add(loc, ru_mul(mag, mag));
        }
        #pragma omp critical
        {
            total = ru_add(total, loc);
        }
        set_rn();
    }
    set_ru();
    double res = ru_sqrt(total);
    set_rn();
    return res;
}

double rump_frob_norm_scrad_ub(const double *mid, double r_sc, size_t n) {
    double total = 0.0;
    #pragma omp parallel
    {
        set_ru();
        double loc = 0.0;
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++) {
            double mag = ru_add(fabs(mid[i]), r_sc);
            loc = ru_add(loc, ru_mul(mag, mag));
        }
        #pragma omp critical
        {
            total = ru_add(total, loc);
        }
        set_rn();
    }
    set_ru();
    double res = ru_sqrt(total);
    set_rn();
    return res;
}

void rump_row_l1_ub(const double *A, int m, int k, double *row_l1) {
    #pragma omp parallel
    {
        set_ru();
        #pragma omp for schedule(static)
        for (int i = 0; i < m; i++) {
            const double *row = A + (size_t)i * (size_t)k;
            double s = 0.0;
            for (int l = 0; l < k; l++) {
                s = ru_add(s, fabs(row[l]));
            }
            row_l1[i] = s;
        }
        set_rn();
    }
}

void rump_col_l1_ub(const double *A, int m, int k, double *col_l1) {
    #pragma omp parallel
    {
        set_ru();
        #pragma omp for schedule(static)
        for (int j = 0; j < k; j++) {
            double s = 0.0;
            for (int i = 0; i < m; i++) {
                s = ru_add(s, fabs(A[(size_t)i * (size_t)k + (size_t)j]));
            }
            col_l1[j] = s;
        }
        set_rn();
    }
}

void rump_mr_mat_add(
    size_t n,
    const double *Am, const double *Ar,
    const double *Bm, const double *Br,
    double *Cm, double *Cr
) {
    #pragma omp parallel if (n >= 65536ULL)
    {
        set_ru();
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++) {
            mr_add(Am[i], Ar[i], Bm[i], Br[i], &Cm[i], &Cr[i]);
        }
        set_rn();
    }
}

void rump_mr_mat_sub(
    size_t n,
    const double *Am, const double *Ar,
    const double *Bm, const double *Br,
    double *Cm, double *Cr
) {
    #pragma omp parallel if (n >= 65536ULL)
    {
        set_ru();
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++) {
            mr_sub(Am[i], Ar[i], Bm[i], Br[i], &Cm[i], &Cr[i]);
        }
        set_rn();
    }
}

void rump_mr_mat_scale_iv(
    size_t n,
    const double *Am, const double *Ar,
    double s_lo, double s_hi,
    double *Cm, double *Cr
) {
    iv_t s = {s_lo, s_hi};
    #pragma omp parallel if (n >= 65536ULL)
    {
        set_ru();
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++) {
            iv_t a = {rd_sub(Am[i], Ar[i]), ru_add(Am[i], Ar[i])};
            iv_t p = iv_mul(a, s);
            iv_to_mr_ru(p, &Cm[i], &Cr[i]);
        }
        set_rn();
    }
}

void rump_mr_mat_mul_elem(
    size_t n,
    const double *Am, const double *Ar,
    const double *Bm, const double *Br,
    double *Cm, double *Cr
) {
    #pragma omp parallel if (n >= 65536ULL)
    {
        set_ru();
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++) {
            mr_mul(Am[i], Ar[i], Bm[i], Br[i], &Cm[i], &Cr[i]);
        }
        set_rn();
    }
}

void rump_sqrt_ub_array(size_t n, const double *x, double *out) {
    #pragma omp parallel if (n >= 65536ULL)
    {
        set_ru();
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; i++) {
            out[i] = (x[i] > 0.0) ? ru_sqrt(x[i]) : 0.0;
        }
        set_rn();
    }
}

void rump_add_diag_inplace_err(
    int n, double *M, int lda, double add_val, double *out_max_err
) {
    double max_e = 0.0;
    set_ru();
    for (int i = 0; i < n; i++) {
        size_t idx = (size_t)i * (size_t)lda + (size_t)i;
        double m = M[idx];
        double hi = ru_add(m, add_val);
        double lo = rd_add(m, add_val);
        double mid = ru_add(lo, ru_mul(0.5, ru_sub(hi, lo)));
        double e1 = ru_sub(hi, mid);
        double e2 = ru_sub(mid, lo);
        double e = (e1 > e2) ? e1 : e2;
#if defined(MUTANT_ENVELOPE_SIGN)
        e = -fabs(e);
#endif
        M[idx] = mid;
        if (e > max_e) max_e = e;
    }
    set_rn();
    if (out_max_err) *out_max_err = max_e;
}

void rump_form_D_off_with_err(
    int n_col, int nc_aug, double tau,
    const double *L_col_c_mid, const double *X_mid,
    double *D_off_mid, double *out_frob_err
) {
    double total_sq = 0.0;
    #pragma omp parallel
    {
        set_ru();
        double loc_sq = 0.0;
        #pragma omp for schedule(static)
        for (int i = 0; i < n_col; i++) {
            const double *lrow = L_col_c_mid + (size_t)i * (size_t)nc_aug;
            double *drow = D_off_mid + (size_t)i * (size_t)nc_aug;
            for (int j = 0; j < nc_aug; j++) {
                double a = lrow[j];
                double b = X_mid[(size_t)j * (size_t)n_col + (size_t)i];
                double tb_lo = rd_mul(tau, b);
                double tb_hi = ru_mul(tau, b);
                double s_lo = rd_add(a, tb_lo);
                double s_hi = ru_add(a, tb_hi);
                double d_lo = -s_hi;
                double d_hi = -s_lo;
                double d_mid = ru_add(d_lo, ru_mul(0.5, ru_sub(d_hi, d_lo)));
                double e1 = ru_sub(d_hi, d_mid);
                double e2 = ru_sub(d_mid, d_lo);
                double e = (e1 > e2) ? e1 : e2;
#if defined(MUTANT_ENVELOPE_SIGN)
                e = -fabs(e);
#endif
                drow[j] = d_mid;
                loc_sq = ru_add(loc_sq, ru_mul(e, e));
            }
        }
        #pragma omp critical
        {
            total_sq = ru_add(total_sq, loc_sq);
        }
        set_rn();
    }
    set_ru();
    if (out_frob_err) *out_frob_err = ru_sqrt(total_sq);
    set_rn();
}

void rump_symmetrize_inplace_err(
    int n, double *M, double *out_frob_err
) {
    double total_sq = 0.0;
    #pragma omp parallel
    {
        set_ru();
        double loc_sq = 0.0;
        #pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < n; i++) {
            double *row_i = M + (size_t)i * (size_t)n;
            for (int j = 0; j <= i; j++) {
                double a = row_i[j];
                double b = M[(size_t)j * (size_t)n + (size_t)i];
                double s_lo = rd_add(a, b);
                double s_hi = ru_add(a, b);
                double h_lo = rd_mul(0.5, s_lo);
                double h_hi = ru_mul(0.5, s_hi);
                double mid = ru_add(h_lo, ru_mul(0.5, ru_sub(h_hi, h_lo)));
                double e1 = ru_sub(h_hi, mid);
                double e2 = ru_sub(mid, h_lo);
                double e = (e1 > e2) ? e1 : e2;
#if defined(MUTANT_ENVELOPE_SIGN)
                e = -fabs(e);
#endif
                row_i[j] = mid;
                M[(size_t)j * (size_t)n + (size_t)i] = mid;
                double e2sq = ru_mul(e, e);
                loc_sq = ru_add(loc_sq, (i == j) ? e2sq : ru_mul(2.0, e2sq));
            }
        }
        #pragma omp critical
        {
            total_sq = ru_add(total_sq, loc_sq);
        }
        set_rn();
    }
    set_ru();
    if (out_frob_err) *out_frob_err = ru_sqrt(total_sq);
    set_rn();
}

void rump_sub_scaled_add_diag_inplace_err(
    int n, double *M, double tau, const double *G, double diag_add,
    double *out_frob_err
) {
    double total_sq = 0.0;
    #pragma omp parallel
    {
        set_ru();
        double loc_sq = 0.0;
        #pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < n; i++) {
            double *mrow = M + (size_t)i * (size_t)n;
            const double *grow = G + (size_t)i * (size_t)n;
            for (int j = 0; j <= i; j++) {
                double m = mrow[j];
                double g = grow[j];
                double tg_lo = rd_mul(tau, g);
                double tg_hi = ru_mul(tau, g);
                double r_lo = rd_sub(m, tg_hi);
                double r_hi = ru_sub(m, tg_lo);
                if (i == j) {
                    r_lo = rd_add(r_lo, diag_add);
                    r_hi = ru_add(r_hi, diag_add);
                }
                double mid = ru_add(r_lo, ru_mul(0.5, ru_sub(r_hi, r_lo)));
                double e1 = ru_sub(r_hi, mid);
                double e2 = ru_sub(mid, r_lo);
                double e = (e1 > e2) ? e1 : e2;
#if defined(MUTANT_ENVELOPE_SIGN)
                e = -fabs(e);
#endif
                mrow[j] = mid;
                M[(size_t)j * (size_t)n + (size_t)i] = mid;
                double e2sq = ru_mul(e, e);
                loc_sq = ru_add(loc_sq, (i == j) ? e2sq : ru_mul(2.0, e2sq));
            }
        }
        #pragma omp critical
        {
            total_sq = ru_add(total_sq, loc_sq);
        }
        set_rn();
    }
    set_ru();
    if (out_frob_err) *out_frob_err = ru_sqrt(total_sq);
    set_rn();
}

void rump_cap_energy_accum_lo(
    int n_rows, int n_cols, int trans,
    const double *mat, int ldm, double r_sc,
    const int32_t *row_rids,
    double *cap_lo
) {
    #pragma omp parallel
    {
        set_ru();
        #pragma omp for schedule(static)
        for (int c = 0; c < n_cols; c++) {
            for (int r = 0; r < n_rows; r++) {
                int rid = row_rids[r];
                if (rid < 0) continue;
                double v = trans ? mat[(size_t)c * (size_t)ldm + (size_t)r]
                                 : mat[(size_t)r * (size_t)ldm + (size_t)c];
                double mag = rd_sub(fabs(v), r_sc);
                if (mag > 0.0) {
                    double sq = rd_mul(mag, mag);
                    size_t dst = (size_t)rid * (size_t)n_cols + (size_t)c;
                    cap_lo[dst] = rd_add(cap_lo[dst], sq);
                }
            }
        }
        set_rn();
    }
}

void rump_cap_rows_accum_lo(
    int K_s, int n_cols,
    const double *Cm, const double *Cr,
    double *cap_rows_lo
) {
    #pragma omp parallel
    {
        set_ru();
        #pragma omp for schedule(static)
        for (int a = 0; a < K_s; a++) {
            const double *cmr = Cm + (size_t)a * (size_t)n_cols;
            const double *crr = Cr + (size_t)a * (size_t)n_cols;
            double acc = cap_rows_lo[a];
            for (int j = 0; j < n_cols; j++) {
                double mag = rd_sub(fabs(cmr[j]), crr[j]);
                if (mag > 0.0) {
                    acc = rd_add(acc, rd_mul(mag, mag));
                }
            }
            cap_rows_lo[a] = acc;
        }
        set_rn();
    }
}

int rump_channel_svd_accum_orb_ub(
    int B, double morb_f,
    const double *e1, const double *e2,
    double *acc_hi
) {
    if (B < 0 || !e1 || !acc_hi || !isfinite(morb_f) || !(morb_f > 0.0)) return -1;
    set_ru();
    for (int b = 0; b < B; b++) {
        double v1 = e1[b];
        if (!isfinite(v1) || !(v1 >= 0.0) || !isfinite(acc_hi[b])) {
            set_rn();
            return -30;
        }
        double ev = v1;
        if (e2 != NULL) {
            double v2 = e2[b];
            if (!isfinite(v2) || !(v2 >= 0.0)) {
                set_rn();
                return -30;
            }
            ev = ru_mul(ru_add(v1, v2), morb_f);
        }
        double nxt = ru_add(acc_hi[b], ev);
        if (!isfinite(ev) || !isfinite(nxt)) {
            set_rn();
            return -30;
        }
        acc_hi[b] = nxt;
    }
    set_rn();
    return 0;
}

/* ============================================================================
 * 3. Order-Independent Rump-Higham / Jeannerod-Rump BLAS Error Bounds
 *
 * For any inner dimension k with k * u < 0.25 (u = 2^-53):
 *   gamma_k  = k*u / (1 - k*u)
 *   |fl(A B) - A B| <= gamma_k |A||B| + (k + 2) * DBL_MIN
 * And because P_hat = fl(|A||B|) >= (1 - gamma_k)|A||B| - (k + 2)*DBL_MIN:
 *   |A||B|          <= (P_hat + (k + 2)*DBL_MIN) / (1 - gamma_k)
 *   |fl(A B) - A B| <= (gamma_k / (1 - gamma_k)) * P_hat
 *                      + ((k + 2) * DBL_MIN) / (1 - gamma_k)
 * All envelope constants are computed under strict FE_UPWARD (downward via negation)!
 * ============================================================================ */
typedef struct {
    double inv_1mgk_hi; /* >= 1 / (1 - gamma_k) */
    double cmul_hi;     /* >= gamma_k / (1 - gamma_k) */
    double uf_hi;       /* >= ((k + 2) * DBL_MIN) / (1 - gamma_k) */
} rump_k_consts_t;

static int compute_rump_k_consts(int k, rump_k_consts_t *out) {
    if (k < 1) return -10;
    const double u = 0x1.0p-53; /* exact 2^-53 */
    set_ru();
    double ku_hi = ru_mul((double)k, u);
    if (!(ku_hi < 0.25)) {
        set_rn();
        return -11;
    }
    double one_m_ku_lo = rd_sub(1.0, ku_hi);
    double gk_hi = ru_div(ku_hi, one_m_ku_lo);
    double one_m_gk_lo = rd_sub(1.0, gk_hi);
    if (!(one_m_gk_lo > 0.5)) {
        set_rn();
        return -12;
    }
    out->inv_1mgk_hi = ru_div(1.0, one_m_gk_lo);
    out->cmul_hi = ru_div(gk_hi, one_m_gk_lo);
    out->uf_hi = ru_div(ru_mul((double)(k + 2), DBL_MIN), one_m_gk_lo);
#if defined(MUTANT_ENVELOPE_SIGN)
    out->cmul_hi = -fabs(out->cmul_hi);
    out->uf_hi = -fabs(out->uf_hi);
#endif
    set_rn();
    return 0;
}

static void copy_abs_block(int rows, int cols, const double *src, int lds, double *dst) {
    #pragma omp parallel for schedule(static) if ((size_t)rows * (size_t)cols >= 262144ULL)
    for (int i = 0; i < rows; i++) {
        const double *srow = src + (size_t)i * (size_t)lds;
        double *drow = dst + (size_t)i * (size_t)cols;
        for (int j = 0; j < cols; j++) {
            drow[j] = fabs(srow[j]);
        }
    }
}

int rump_dgemm_mr(
    int transA, int transB,
    int m, int n, int k,
    const double *A_mid, const double *A_rad, int lda,
    const double *B_mid, const double *B_rad, int ldb,
    double *C_mid, double *C_rad, int ldc
) {
    if (m <= 0 || n <= 0 || k <= 0) return -1;
    rump_k_consts_t kc;
    int rc = compute_rump_k_consts(k, &kc);
    if (rc != 0) return rc;

    if (g_max_blas_threads <= 0) {
        g_max_blas_threads = openblas_get_num_threads ? openblas_get_num_threads() : 1;
        g_cur_blas_threads = g_max_blas_threads;
    }
    size_t work_macs = (size_t)m * (size_t)n * (size_t)k;
    int prev_bt = g_cur_blas_threads;
    if (work_macs < 500000ULL) {
        rump_ensure_blas_threads(1);
    } else if (work_macs < 8000000ULL) {
        rump_ensure_blas_threads(g_max_blas_threads < 8 ? g_max_blas_threads : 8);
    } else {
        rump_ensure_blas_threads(g_max_blas_threads);
    }

    CBLAS_TRANSPOSE tA = transA ? CblasTrans : CblasNoTrans;
    CBLAS_TRANSPOSE tB = transB ? CblasTrans : CblasNoTrans;

    /* 1. Midpoint product in standard FE_TONEAREST OpenBLAS */
    set_rn();
    cblas_dgemm(CblasRowMajor, tA, tB, m, n, k,
                1.0, A_mid, lda, B_mid, ldb, 0.0, C_mid, ldc);

    /* 2. Prepare |A_mid| and |B_mid| */
    int a_rows = transA ? k : m;
    int a_cols = transA ? m : k;
    int b_rows = transB ? n : k;
    int b_cols = transB ? k : n;

    double *absA = (double *)malloc((size_t)a_rows * (size_t)a_cols * sizeof(double));
    double *absB = (double *)malloc((size_t)b_rows * (size_t)b_cols * sizeof(double));
    double *P = (double *)malloc((size_t)m * (size_t)n * sizeof(double));
    if (!absA || !absB || !P) {
        free(absA); free(absB); free(P);
        if (prev_bt > 0) rump_ensure_blas_threads(prev_bt);
        return -20;
    }
    copy_abs_block(a_rows, a_cols, A_mid, lda, absA);
    copy_abs_block(b_rows, b_cols, B_mid, ldb, absB);

    /* P = fl(|A_mid| * |B_mid|) */
    cblas_dgemm(CblasRowMajor, tA, tB, m, n, k,
                1.0, absA, a_cols, absB, b_cols, 0.0, P, n);

    /* Initialize C_rad from midpoint rounding error bound */
    #pragma omp parallel if ((size_t)m * (size_t)n >= 262144ULL)
    {
        set_ru();
        #pragma omp for schedule(static)
        for (int i = 0; i < m; i++) {
            double *cr = C_rad + (size_t)i * (size_t)ldc;
            const double *pr = P + (size_t)i * (size_t)n;
            for (int j = 0; j < n; j++) {
                cr[j] = ru_add(ru_mul(kc.cmul_hi, pr[j]), kc.uf_hi);
            }
        }
        set_rn();
    }

    /* 3. Interval propagation term |A_mid| * B_rad */
    if (B_rad != NULL) {
        cblas_dgemm(CblasRowMajor, tA, tB, m, n, k,
                    1.0, absA, a_cols, B_rad, ldb, 0.0, P, n);
        #pragma omp parallel if ((size_t)m * (size_t)n >= 262144ULL)
        {
            set_ru();
            #pragma omp for schedule(static)
            for (int i = 0; i < m; i++) {
                double *cr = C_rad + (size_t)i * (size_t)ldc;
                const double *pr = P + (size_t)i * (size_t)n;
                for (int j = 0; j < n; j++) {
                    double term = ru_add(ru_mul(kc.inv_1mgk_hi, pr[j]), kc.uf_hi);
#if defined(MUTANT_ENVELOPE_SIGN)
                    term = -fabs(term);
#endif
                    cr[j] = ru_add(cr[j], term);
                }
            }
            set_rn();
        }
    }

    /* 4. Interval propagation term A_rad * (|B_mid| + B_rad) */
    if (A_rad != NULL) {
        if (B_rad != NULL) {
            #pragma omp parallel if ((size_t)b_rows * (size_t)b_cols >= 262144ULL)
            {
                set_ru();
                #pragma omp for schedule(static)
                for (int i = 0; i < b_rows; i++) {
                    double *ab_r = absB + (size_t)i * (size_t)b_cols;
                    const double *br_r = B_rad + (size_t)i * (size_t)ldb;
                    for (int j = 0; j < b_cols; j++) {
                        ab_r[j] = ru_add(ab_r[j], br_r[j]);
                    }
                }
                set_rn();
            }
        }
        cblas_dgemm(CblasRowMajor, tA, tB, m, n, k,
                    1.0, A_rad, lda, absB, b_cols, 0.0, P, n);
        #pragma omp parallel if ((size_t)m * (size_t)n >= 262144ULL)
        {
            set_ru();
            #pragma omp for schedule(static)
            for (int i = 0; i < m; i++) {
                double *cr = C_rad + (size_t)i * (size_t)ldc;
                const double *pr = P + (size_t)i * (size_t)n;
                for (int j = 0; j < n; j++) {
                    double term = ru_add(ru_mul(kc.inv_1mgk_hi, pr[j]), kc.uf_hi);
#if defined(MUTANT_ENVELOPE_SIGN)
                    term = -fabs(term);
#endif
                    cr[j] = ru_add(cr[j], term);
                }
            }
            set_rn();
        }
    }

    free(absA);
    free(absB);
    free(P);
    if (prev_bt > 0) rump_ensure_blas_threads(prev_bt);
    return 0;
}

/* Helper to extract |op(M)[row0..row0+r-1, 0..k-1]| into contiguous (r x k) buffer */
static void extract_abs_A_slab(int transA, const double *A, int lda,
                               int row0, int r, int k, double *buf) {
    if (!transA) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < r; i++) {
            const double *src = A + (size_t)(row0 + i) * (size_t)lda;
            double *dst = buf + (size_t)i * (size_t)k;
            for (int l = 0; l < k; l++) dst[l] = fabs(src[l]);
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < r; i++) {
            double *dst = buf + (size_t)i * (size_t)k;
            int col_orig = row0 + i;
            for (int l = 0; l < k; l++) dst[l] = fabs(A[(size_t)l * (size_t)lda + (size_t)col_orig]);
        }
    }
}

/* Helper to extract |op(B)[0..k-1, col0..col0+c-1]| into contiguous (k x c) buffer */
static void extract_abs_B_slab(int transB, const double *B, int ldb,
                               int col0, int c, int k, double *buf) {
    if (!transB) {
        #pragma omp parallel for schedule(static)
        for (int l = 0; l < k; l++) {
            const double *src = B + (size_t)l * (size_t)ldb + (size_t)col0;
            double *dst = buf + (size_t)l * (size_t)c;
            for (int j = 0; j < c; j++) dst[j] = fabs(src[j]);
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (int l = 0; l < k; l++) {
            double *dst = buf + (size_t)l * (size_t)c;
            for (int j = 0; j < c; j++) dst[j] = fabs(B[(size_t)(col0 + j) * (size_t)ldb + (size_t)l]);
        }
    }
}

int rump_dgemm_exactA_scradB(
    int transA, int transB,
    int m, int n, int k,
    const double *A, int lda,
    const double *B_mid, double r_B, int ldb,
    double *C_mid, double *C_rad_out, int ldc,
    double *out_rad_frob, double *out_max_rad
) {
    if (m <= 0 || n <= 0 || k <= 0 || r_B < 0.0) return -1;
    rump_k_consts_t kc;
    int rc = compute_rump_k_consts(k, &kc);
    if (rc != 0) return rc;

    CBLAS_TRANSPOSE tA = transA ? CblasTrans : CblasNoTrans;
    CBLAS_TRANSPOSE tB = transB ? CblasTrans : CblasNoTrans;

    /* 1. Compute C_mid in FE_TONEAREST */
    set_rn();
    cblas_dgemm(CblasRowMajor, tA, tB, m, n, k,
                1.0, A, lda, B_mid, ldb, 0.0, C_mid, ldc);

    /* 2. Memory-bounded slabbed |op(A)| * |op(B_mid)| + r_B * row_l1(op(A)) */
    const int MB = (m > 2048) ? 2048 : m;
    const int NB = (n > 2048) ? 2048 : n;
    double *absA_slab = (double *)malloc((size_t)MB * (size_t)k * sizeof(double));
    double *absB_slab = (double *)malloc((size_t)k * (size_t)NB * sizeof(double));
    double *P_slab = (double *)malloc((size_t)MB * (size_t)NB * sizeof(double));
    double *row_prop = (double *)malloc((size_t)MB * sizeof(double));
    if (!absA_slab || !absB_slab || !P_slab || !row_prop) {
        free(absA_slab); free(absB_slab); free(P_slab); free(row_prop);
        return -20;
    }

    double frob_sq = 0.0;
    double max_r = 0.0;

    for (int i0 = 0; i0 < m; i0 += MB) {
        int r = (i0 + MB <= m) ? MB : (m - i0);
        extract_abs_A_slab(transA, A, lda, i0, r, k, absA_slab);
        if (r_B > 0.0) {
            #pragma omp parallel
            {
                set_ru();
                #pragma omp for schedule(static)
                for (int i = 0; i < r; i++) {
                    const double *arow = absA_slab + (size_t)i * (size_t)k;
                    double s = 0.0;
                    for (int l = 0; l < k; l++) s = ru_add(s, arow[l]);
                    row_prop[i] = ru_mul(s, r_B);
                }
                set_rn();
            }
        } else {
            memset(row_prop, 0, (size_t)r * sizeof(double));
        }

        for (int j0 = 0; j0 < n; j0 += NB) {
            int c = (j0 + NB <= n) ? NB : (n - j0);
            extract_abs_B_slab(transB, B_mid, ldb, j0, c, k, absB_slab);
            set_rn();
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, r, c, k,
                        1.0, absA_slab, k, absB_slab, c, 0.0, P_slab, c);

            double loc_sq = 0.0;
            double loc_mx = 0.0;
            #pragma omp parallel
            {
                set_ru();
                double t_sq = 0.0;
                double t_mx = 0.0;
                #pragma omp for schedule(static)
                for (int i = 0; i < r; i++) {
                    const double *pr = P_slab + (size_t)i * (size_t)c;
                    double rp = row_prop[i];
                    double *cr_out = C_rad_out ? (C_rad_out + (size_t)(i0 + i) * (size_t)ldc + (size_t)j0) : NULL;
                    for (int j = 0; j < c; j++) {
                        double rad = ru_add(ru_add(ru_mul(kc.cmul_hi, pr[j]), kc.uf_hi), rp);
                        if (cr_out) cr_out[j] = rad;
                        t_sq = ru_add(t_sq, ru_mul(rad, rad));
                        if (rad > t_mx) t_mx = rad;
                    }
                }
                #pragma omp critical
                {
                    loc_sq = ru_add(loc_sq, t_sq);
                    if (t_mx > loc_mx) loc_mx = t_mx;
                }
                set_rn();
            }
            set_ru();
            frob_sq = ru_add(frob_sq, loc_sq);
            if (loc_mx > max_r) max_r = loc_mx;
            set_rn();
        }
    }

    set_ru();
    if (out_rad_frob) *out_rad_frob = ru_sqrt(frob_sq);
    if (out_max_rad) *out_max_rad = max_r;
    set_rn();

    free(absA_slab);
    free(absB_slab);
    free(P_slab);
    free(row_prop);
    return 0;
}

int rump_residual_frob_ub(
    int mode, int transA, int transB,
    int m, int n, int k,
    const double *D_mid, double r_D,
    const double *A, int lda,
    const double *B_mid, double r_B, int ldb,
    double *R_lo_out, double *R_hi_out,
    double *out_res_frob
) {
    if (m <= 0 || n <= 0 || k <= 0 || r_D < 0.0 || r_B < 0.0) return -1;
    if (mode == 0 && m != n) return -2;
    if (mode == 1 && D_mid == NULL) return -3;
    rump_k_consts_t kc;
    int rc = compute_rump_k_consts(k, &kc);
    if (rc != 0) return rc;

    const int MB = (m > 2048) ? 2048 : m;
    const int NB = (n > 2048) ? 2048 : n;
    double *A_slab = (double *)malloc((size_t)MB * (size_t)k * sizeof(double));
    double *B_slab = (double *)malloc((size_t)k * (size_t)NB * sizeof(double));
    double *absA_slab = (double *)malloc((size_t)MB * (size_t)k * sizeof(double));
    double *absB_slab = (double *)malloc((size_t)k * (size_t)NB * sizeof(double));
    double *C_slab = (double *)malloc((size_t)MB * (size_t)NB * sizeof(double));
    double *P_slab = (double *)malloc((size_t)MB * (size_t)NB * sizeof(double));
    double *row_prop = (double *)malloc((size_t)MB * sizeof(double));
    if (!A_slab || !B_slab || !absA_slab || !absB_slab || !C_slab || !P_slab || !row_prop) {
        free(A_slab); free(B_slab); free(absA_slab); free(absB_slab);
        free(C_slab); free(P_slab); free(row_prop);
        return -20;
    }

    double frob_sq = 0.0;

    for (int i0 = 0; i0 < m; i0 += MB) {
        int r = (i0 + MB <= m) ? MB : (m - i0);
        /* Extract A_slab and |A_slab| */
        if (!transA) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < r; i++) {
                const double *src = A + (size_t)(i0 + i) * (size_t)lda;
                double *d1 = A_slab + (size_t)i * (size_t)k;
                double *d2 = absA_slab + (size_t)i * (size_t)k;
                for (int l = 0; l < k; l++) { d1[l] = src[l]; d2[l] = fabs(src[l]); }
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < r; i++) {
                double *d1 = A_slab + (size_t)i * (size_t)k;
                double *d2 = absA_slab + (size_t)i * (size_t)k;
                int col_orig = i0 + i;
                for (int l = 0; l < k; l++) {
                    double v = A[(size_t)l * (size_t)lda + (size_t)col_orig];
                    d1[l] = v; d2[l] = fabs(v);
                }
            }
        }
        if (r_B > 0.0) {
            #pragma omp parallel
            {
                set_ru();
                #pragma omp for schedule(static)
                for (int i = 0; i < r; i++) {
                    const double *arow = absA_slab + (size_t)i * (size_t)k;
                    double s = 0.0;
                    for (int l = 0; l < k; l++) s = ru_add(s, arow[l]);
                    row_prop[i] = ru_mul(s, r_B);
                }
                set_rn();
            }
        } else {
            memset(row_prop, 0, (size_t)r * sizeof(double));
        }

        for (int j0 = 0; j0 < n; j0 += NB) {
            int c = (j0 + NB <= n) ? NB : (n - j0);
            if (!transB) {
                #pragma omp parallel for schedule(static)
                for (int l = 0; l < k; l++) {
                    const double *src = B_mid + (size_t)l * (size_t)ldb + (size_t)j0;
                    double *d1 = B_slab + (size_t)l * (size_t)c;
                    double *d2 = absB_slab + (size_t)l * (size_t)c;
                    for (int j = 0; j < c; j++) { d1[j] = src[j]; d2[j] = fabs(src[j]); }
                }
            } else {
                #pragma omp parallel for schedule(static)
                for (int l = 0; l < k; l++) {
                    double *d1 = B_slab + (size_t)l * (size_t)c;
                    double *d2 = absB_slab + (size_t)l * (size_t)c;
                    for (int j = 0; j < c; j++) {
                        double v = B_mid[(size_t)(j0 + j) * (size_t)ldb + (size_t)l];
                        d1[j] = v; d2[j] = fabs(v);
                    }
                }
            }

            set_rn();
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, r, c, k,
                        1.0, A_slab, k, B_slab, c, 0.0, C_slab, c);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, r, c, k,
                        1.0, absA_slab, k, absB_slab, c, 0.0, P_slab, c);

            double loc_sq = 0.0;
            #pragma omp parallel
            {
                set_ru();
                double t_sq = 0.0;
                #pragma omp for schedule(static)
                for (int i = 0; i < r; i++) {
                    int gi = i0 + i;
                    const double *cr = C_slab + (size_t)i * (size_t)c;
                    const double *pr = P_slab + (size_t)i * (size_t)c;
                    double rp = row_prop[i];
                    const double *dr = (mode == 1) ? (D_mid + (size_t)gi * (size_t)n + (size_t)j0) : NULL;
                    double *rlo_row = R_lo_out ? (R_lo_out + (size_t)gi * (size_t)n + (size_t)j0) : NULL;
                    double *rhi_row = R_hi_out ? (R_hi_out + (size_t)gi * (size_t)n + (size_t)j0) : NULL;
                    for (int j = 0; j < c; j++) {
                        int gj = j0 + j;
                        double d_val = (mode == 0) ? ((gi == gj) ? 1.0 : 0.0) : dr[j];
                        double c_rad = ru_add(ru_add(ru_mul(kc.cmul_hi, pr[j]), kc.uf_hi), rp);
                        double c_hi = ru_add(cr[j], c_rad);
                        double c_lo = rd_sub(cr[j], c_rad);
                        double res_lo = rd_sub(rd_sub(d_val, r_D), c_hi);
                        double res_hi = ru_sub(ru_add(d_val, r_D), c_lo);
                        if (rlo_row) rlo_row[j] = res_lo;
                        if (rhi_row) rhi_row[j] = res_hi;
                        double mag = (fabs(res_lo) > fabs(res_hi)) ? fabs(res_lo) : fabs(res_hi);
                        t_sq = ru_add(t_sq, ru_mul(mag, mag));
                    }
                }
                #pragma omp critical
                {
                    loc_sq = ru_add(loc_sq, t_sq);
                }
                set_rn();
            }
            set_ru();
            frob_sq = ru_add(frob_sq, loc_sq);
            set_rn();
        }
    }

    set_ru();
    *out_res_frob = ru_sqrt(frob_sq);
    set_rn();

    free(A_slab); free(B_slab); free(absA_slab); free(absB_slab);
    free(C_slab); free(P_slab); free(row_prop);
    return 0;
}

int rump_sym_gram_exact(
    int transA, int n, int k,
    const double *A, int lda,
    double *G_mid,
    double *out_gram_rad_frob
) {
    if (n <= 0 || k <= 0) return -1;
    rump_k_consts_t kc;
    int rc = compute_rump_k_consts(k, &kc);
    if (rc != 0) return rc;

    /* G_mid = A^T A (transA=1) or A A^T (transA=0) via cblas_dsyrk (lower tri) */
    CBLAS_TRANSPOSE tA = transA ? CblasTrans : CblasNoTrans;
    set_rn();
    cblas_dsyrk(CblasRowMajor, CblasLower, tA, n, k,
                1.0, A, lda, 0.0, G_mid, n);
    /* Mirror lower triangle to upper triangle */
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            G_mid[(size_t)i * (size_t)n + (size_t)j] = G_mid[(size_t)j * (size_t)n + (size_t)i];
        }
    }

    /* Memory-bounded slabbed |op(A)| * |op(A)|^T lower triangle for Frobenius error */
    const int NB = (n > 2048) ? 2048 : n;
    double *absA_i = (double *)malloc((size_t)NB * (size_t)k * sizeof(double));
    double *absA_j = (double *)malloc((size_t)NB * (size_t)k * sizeof(double));
    double *P_blk = (double *)malloc((size_t)NB * (size_t)NB * sizeof(double));
    if (!absA_i || !absA_j || !P_blk) {
        free(absA_i); free(absA_j); free(P_blk);
        return -20;
    }

    double frob_sq = 0.0;
    for (int i0 = 0; i0 < n; i0 += NB) {
        int r = (i0 + NB <= n) ? NB : (n - i0);
        extract_abs_A_slab(transA, A, lda, i0, r, k, absA_i);
        for (int j0 = 0; j0 <= i0; j0 += NB) {
            int c = (j0 + NB <= n) ? NB : (n - j0);
            if (j0 == i0) {
                set_rn();
                cblas_dsyrk(CblasRowMajor, CblasLower, CblasNoTrans, r, k,
                            1.0, absA_i, k, 0.0, P_blk, c);
                double loc_sq = 0.0;
                #pragma omp parallel
                {
                    set_ru();
                    double t_sq = 0.0;
                    #pragma omp for schedule(static)
                    for (int i = 0; i < r; i++) {
                        for (int j = 0; j <= i; j++) {
                            double rad = ru_add(ru_mul(kc.cmul_hi, P_blk[(size_t)i * (size_t)c + (size_t)j]), kc.uf_hi);
                            double r2 = ru_mul(rad, rad);
                            t_sq = ru_add(t_sq, (i == j) ? r2 : ru_mul(2.0, r2));
                        }
                    }
                    #pragma omp critical
                    { loc_sq = ru_add(loc_sq, t_sq); }
                    set_rn();
                }
                set_ru();
                frob_sq = ru_add(frob_sq, loc_sq);
                set_rn();
            } else {
                extract_abs_A_slab(transA, A, lda, j0, c, k, absA_j);
                set_rn();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, r, c, k,
                            1.0, absA_i, k, absA_j, k, 0.0, P_blk, c);
                double loc_sq = 0.0;
                #pragma omp parallel
                {
                    set_ru();
                    double t_sq = 0.0;
                    #pragma omp for schedule(static)
                    for (int i = 0; i < r; i++) {
                        const double *pr = P_blk + (size_t)i * (size_t)c;
                        for (int j = 0; j < c; j++) {
                            double rad = ru_add(ru_mul(kc.cmul_hi, pr[j]), kc.uf_hi);
                            t_sq = ru_add(t_sq, ru_mul(2.0, ru_mul(rad, rad)));
                        }
                    }
                    #pragma omp critical
                    { loc_sq = ru_add(loc_sq, t_sq); }
                    set_rn();
                }
                set_ru();
                frob_sq = ru_add(frob_sq, loc_sq);
                set_rn();
            }
        }
    }

    set_ru();
    *out_gram_rad_frob = ru_sqrt(frob_sq);
    set_rn();
    free(absA_i); free(absA_j); free(P_blk);
    return 0;
}

int rump_verify_cholesky_residual(
    int n,
    const double *M_mid,
    double shift,
    const double *L,
    double *out_eps_chol_frob
) {
    if (n <= 0 || !M_mid || !L || !out_eps_chol_frob) return -1;
    rump_k_consts_t kc;
    int rc = compute_rump_k_consts(n, &kc);
    if (rc != 0) return rc;

    /* 1. Verify all entries of lower-triangular L are finite, diag(L) > 0, and M_mid is symmetric & finite */
    int bad = 0;
    #pragma omp parallel for schedule(static) reduction(|:bad)
    for (int i = 0; i < n; i++) {
        const double *lrow = L + (size_t)i * (size_t)n;
        if (!(isfinite(lrow[i]) && lrow[i] > 0.0)) bad |= 1;
        if (!isfinite(M_mid[(size_t)i * (size_t)n + (size_t)i])) bad |= 2;
        for (int j = 0; j < i; j++) {
            if (!isfinite(lrow[j])) bad |= 1;
        }
    }
    if (bad & 1) return -2;
    if (bad & 2) return -3;
    const int SB = 64;
    int sym_bad = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(|:sym_bad) if (n >= 256)
    for (int bi = 0; bi < n; bi += SB) {
        int i_end = (bi + SB < n) ? (bi + SB) : n;
        for (int bj = 0; bj <= bi; bj += SB) {
            int j_end = (bj + SB < n) ? (bj + SB) : n;
            for (int i = bi; i < i_end; i++) {
                int j_lim = (bj == bi) ? i : j_end;
                for (int j = bj; j < j_lim; j++) {
                    double a = M_mid[(size_t)i * (size_t)n + (size_t)j];
                    double b = M_mid[(size_t)j * (size_t)n + (size_t)i];
                    if (!isfinite(a) || !isfinite(b) || a != b) sym_bad = 1;
                }
            }
        }
    }
    if (sym_bad) return -3;

    /* 2. Slabbed symmetric residual ||(M_mid - shift*I) - L L^T||_F
     *    Notice L has strict upper triangle = 0; we enforce zeroing in slabs! */
    const int NB = (n > 2048) ? 2048 : n;
    double *L_i = (double *)malloc((size_t)NB * (size_t)n * sizeof(double));
    double *L_j = (double *)malloc((size_t)NB * (size_t)n * sizeof(double));
    double *aL_i = (double *)malloc((size_t)NB * (size_t)n * sizeof(double));
    double *aL_j = (double *)malloc((size_t)NB * (size_t)n * sizeof(double));
    double *C_blk = (double *)malloc((size_t)NB * (size_t)NB * sizeof(double));
    double *P_blk = (double *)malloc((size_t)NB * (size_t)NB * sizeof(double));
    if (!L_i || !L_j || !aL_i || !aL_j || !C_blk || !P_blk) {
        free(L_i); free(L_j); free(aL_i); free(aL_j); free(C_blk); free(P_blk);
        return -20;
    }

    double frob_sq = 0.0;
    for (int i0 = 0; i0 < n; i0 += NB) {
        int r = (i0 + NB <= n) ? NB : (n - i0);
        int k_max_i = i0 + r; /* columns > i0+r-1 are strictly 0 in L[i0..i0+r-1, :] */
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < r; i++) {
            int gi = i0 + i;
            const double *src = L + (size_t)gi * (size_t)n;
            double *d1 = L_i + (size_t)i * (size_t)k_max_i;
            double *d2 = aL_i + (size_t)i * (size_t)k_max_i;
            for (int l = 0; l <= gi; l++) { d1[l] = src[l]; d2[l] = fabs(src[l]); }
            for (int l = gi + 1; l < k_max_i; l++) { d1[l] = 0.0; d2[l] = 0.0; }
        }

        for (int j0 = 0; j0 <= i0; j0 += NB) {
            int c = (j0 + NB <= n) ? NB : (n - j0);
            int k_eff = j0 + c; /* inner product of row gi>=gj stops at <= gj < j0+c! */
            rump_k_consts_t kc_eff;
            compute_rump_k_consts(k_eff, &kc_eff);

            if (j0 == i0) {
                set_rn();
                cblas_dsyrk(CblasRowMajor, CblasLower, CblasNoTrans, r, k_eff,
                            1.0, L_i, k_max_i, 0.0, C_blk, c);
                cblas_dsyrk(CblasRowMajor, CblasLower, CblasNoTrans, r, k_eff,
                            1.0, aL_i, k_max_i, 0.0, P_blk, c);
                double loc_sq = 0.0;
                #pragma omp parallel
                {
                    set_ru();
                    double t_sq = 0.0;
                    #pragma omp for schedule(static)
                    for (int i = 0; i < r; i++) {
                        int gi = i0 + i;
                        const double *mrow = M_mid + (size_t)gi * (size_t)n;
                        for (int j = 0; j <= i; j++) {
                            int gj = j0 + j;
                            double c_val = C_blk[(size_t)i * (size_t)c + (size_t)j];
                            double p_val = P_blk[(size_t)i * (size_t)c + (size_t)j];
                            double c_rad = ru_add(ru_mul(kc_eff.cmul_hi, p_val), kc_eff.uf_hi);
                            double c_hi = ru_add(c_val, c_rad);
                            double c_lo = rd_sub(c_val, c_rad);
                            double m_lo, m_hi;
                            if (gi == gj) {
                                m_lo = rd_sub(mrow[gj], shift);
                                m_hi = ru_sub(mrow[gj], shift);
                            } else {
                                m_lo = mrow[gj];
                                m_hi = mrow[gj];
                            }
                            double r_lo = rd_sub(m_lo, c_hi);
                            double r_hi = ru_sub(m_hi, c_lo);
                            double mag = (fabs(r_lo) > fabs(r_hi)) ? fabs(r_lo) : fabs(r_hi);
                            double m2 = ru_mul(mag, mag);
                            t_sq = ru_add(t_sq, (gi == gj) ? m2 : ru_mul(2.0, m2));
                        }
                    }
                    #pragma omp critical
                    { loc_sq = ru_add(loc_sq, t_sq); }
                    set_rn();
                }
                set_ru();
                frob_sq = ru_add(frob_sq, loc_sq);
                set_rn();
            } else {
                #pragma omp parallel for schedule(static)
                for (int j = 0; j < c; j++) {
                    int gj = j0 + j;
                    const double *src = L + (size_t)gj * (size_t)n;
                    double *d1 = L_j + (size_t)j * (size_t)k_eff;
                    double *d2 = aL_j + (size_t)j * (size_t)k_eff;
                    for (int l = 0; l <= gj; l++) { d1[l] = src[l]; d2[l] = fabs(src[l]); }
                    for (int l = gj + 1; l < k_eff; l++) { d1[l] = 0.0; d2[l] = 0.0; }
                }
                set_rn();
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, r, c, k_eff,
                            1.0, L_i, k_max_i, L_j, k_eff, 0.0, C_blk, c);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, r, c, k_eff,
                            1.0, aL_i, k_max_i, aL_j, k_eff, 0.0, P_blk, c);
                double loc_sq = 0.0;
                #pragma omp parallel
                {
                    set_ru();
                    double t_sq = 0.0;
                    #pragma omp for schedule(static)
                    for (int i = 0; i < r; i++) {
                        int gi = i0 + i;
                        const double *mrow = M_mid + (size_t)gi * (size_t)n + (size_t)j0;
                        const double *crow = C_blk + (size_t)i * (size_t)c;
                        const double *prow = P_blk + (size_t)i * (size_t)c;
                        for (int j = 0; j < c; j++) {
                            double c_rad = ru_add(ru_mul(kc_eff.cmul_hi, prow[j]), kc_eff.uf_hi);
                            double c_hi = ru_add(crow[j], c_rad);
                            double c_lo = rd_sub(crow[j], c_rad);
                            double r_lo = rd_sub(mrow[j], c_hi);
                            double r_hi = ru_sub(mrow[j], c_lo);
                            double mag = (fabs(r_lo) > fabs(r_hi)) ? fabs(r_lo) : fabs(r_hi);
                            t_sq = ru_add(t_sq, ru_mul(2.0, ru_mul(mag, mag)));
                        }
                    }
                    #pragma omp critical
                    { loc_sq = ru_add(loc_sq, t_sq); }
                    set_rn();
                }
                set_ru();
                frob_sq = ru_add(frob_sq, loc_sq);
                set_rn();
            }
        }
    }

    set_ru();
    double res = ru_sqrt(frob_sq);
    set_rn();
    free(L_i); free(L_j); free(aL_i); free(aL_j); free(C_blk); free(P_blk);
    if (!isfinite(res)) return -3;
    *out_eps_chol_frob = res;
    return 0;
}

/* ============================================================================
 * 4. Verified Zero-FMA 3x3 Sylvester Strain PD Checker
 * ============================================================================ */
static inline int check_sylvester_3x3_one(
    iv_t s00, iv_t s11, iv_t s22,
    iv_t s01, iv_t s02, iv_t s12,
    double S_grid, double *m3_lo_out
) {
    iv_t sg = {S_grid, S_grid};
    iv_t a11 = iv_add(s00, sg);
    iv_t a22 = iv_add(s11, sg);
    iv_t a33 = iv_add(s22, sg);
    iv_t a12 = s01;
    iv_t a13 = s02;
    iv_t a23 = s12;

    if (!(isfinite(a11.lo) && isfinite(a11.hi) && isfinite(a22.lo) && isfinite(a22.hi)
          && isfinite(a33.lo) && isfinite(a33.hi) && isfinite(a12.lo) && isfinite(a12.hi)
          && isfinite(a13.lo) && isfinite(a13.hi) && isfinite(a23.lo) && isfinite(a23.hi))) {
        *m3_lo_out = -INFINITY;
        return 0;
    }

    iv_t m1 = a11;
    iv_t m2 = iv_sub(iv_mul(a11, a22), iv_sqr(a12));
    iv_t c1 = iv_sub(iv_mul(a22, a33), iv_sqr(a23));
    iv_t c2 = iv_sub(iv_mul(a12, a33), iv_mul(a13, a23));
    iv_t c3 = iv_sub(iv_mul(a12, a23), iv_mul(a13, a22));
    iv_t m3 = iv_add(iv_sub(iv_mul(a11, c1), iv_mul(a12, c2)), iv_mul(a13, c3));
    *m3_lo_out = m3.lo;
    return (m1.lo > 0.0 && m2.lo > 0.0 && m3.lo > 0.0) ? 1 : 0;
}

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
) {
    int64_t fails = 0;
    double g_min_m3 = INFINITY;

    #pragma omp parallel
    {
        set_ru();
        int64_t loc_fails = 0;
        double loc_min = INFINITY;
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < N; i++) {
            iv_t s00 = {s00_lo[i], s00_hi[i]};
            iv_t s11 = {s11_lo[i], s11_hi[i]};
            iv_t s22 = {s22_lo[i], s22_hi[i]};
            iv_t s01 = {s01_lo[i], s01_hi[i]};
            iv_t s02 = {s02_lo[i], s02_hi[i]};
            iv_t s12 = {s12_lo[i], s12_hi[i]};
            double m3_lo = 0.0;
            if (!check_sylvester_3x3_one(s00, s11, s22, s01, s02, s12, S_grid, &m3_lo)) {
                loc_fails++;
            }
            if (m3_lo < loc_min) loc_min = m3_lo;
        }
        #pragma omp critical
        {
            fails += loc_fails;
            if (loc_min < g_min_m3) g_min_m3 = loc_min;
        }
        set_rn();
    }
    if (out_min_m3_lo) *out_min_m3_lo = g_min_m3;
    return fails;
}

/* ============================================================================
 * 5. Verified Zero-FMA Midpoint-Radius Radix-2 1D/2D/3D FFT & Chebyshev Conv3D
 * ============================================================================ */
static int is_pow2(int n) {
    return (n > 0) && ((n & (n - 1)) == 0);
}

/* Single 1D in-place radix-2 midpoint-radius FFT (thread must ALREADY be in RUMP_FE_UP!) */
static void fft1d_mr_inplace_ru(
    int N, int stride,
    double *rm, double *rr, double *im, double *ir,
    const double *tw_rm, const double *tw_rr,
    const double *tw_im, const double *tw_ir,
    double scale
) {
    /* Bit-reversal permutation */
    int j = 0;
    for (int i = 1; i < N; i++) {
        int bit = N >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            size_t pi = (size_t)i * (size_t)stride;
            size_t pj = (size_t)j * (size_t)stride;
            double t;
            t = rm[pi]; rm[pi] = rm[pj]; rm[pj] = t;
            t = rr[pi]; rr[pi] = rr[pj]; rr[pj] = t;
            t = im[pi]; im[pi] = im[pj]; im[pj] = t;
            t = ir[pi]; ir[pi] = ir[pj]; ir[pj] = t;
        }
    }

    /* Cooley-Tukey butterfly stages */
    for (int len = 2; len <= N; len <<= 1) {
        int half = len >> 1;
        int tw_step = N / len;
        for (int i = 0; i < N; i += len) {
            for (int k = 0; k < half; k++) {
                int tw_idx = k * tw_step;
                size_t p0 = (size_t)(i + k) * (size_t)stride;
                size_t p1 = (size_t)(i + k + half) * (size_t)stride;

                double ur_m = rm[p0], ur_r = rr[p0];
                double ui_m = im[p0], ui_r = ir[p0];
                double vr_m, vr_r, vi_m, vi_r;
                mr_cmul(rm[p1], rr[p1], im[p1], ir[p1],
                        tw_rm[tw_idx], tw_rr[tw_idx], tw_im[tw_idx], tw_ir[tw_idx],
                        &vr_m, &vr_r, &vi_m, &vi_r);

                mr_add(ur_m, ur_r, vr_m, vr_r, &rm[p0], &rr[p0]);
                mr_add(ui_m, ui_r, vi_m, vi_r, &im[p0], &ir[p0]);
                mr_sub(ur_m, ur_r, vr_m, vr_r, &rm[p1], &rr[p1]);
                mr_sub(ui_m, ui_r, vi_m, vi_r, &im[p1], &ir[p1]);
            }
        }
    }

    if (scale != 1.0) {
        double abs_s = fabs(scale);
        for (int i = 0; i < N; i++) {
            size_t p = (size_t)i * (size_t)stride;
            double m1, r1, m2, r2;
            mr_mul(rm[p], rr[p], scale, 0.0, &m1, &r1);
            mr_mul(im[p], ir[p], scale, 0.0, &m2, &r2);
            (void)abs_s;
            rm[p] = m1; rr[p] = r1;
            im[p] = m2; ir[p] = r2;
        }
    }
}

int rump_fft1d_mr_batch(
    int B, int N,
    double *re_mid, double *re_rad,
    double *im_mid, double *im_rad,
    const double *tw_re_mid, const double *tw_re_rad,
    const double *tw_im_mid, const double *tw_im_rad,
    double scale
) {
    if (!is_pow2(N) || B <= 0) return -1;
    #pragma omp parallel if ((size_t)N * (size_t)B >= 32768ULL)
    {
        set_ru();
        #pragma omp for schedule(static)
        for (int b = 0; b < B; b++) {
            size_t off = (size_t)b * (size_t)N;
            fft1d_mr_inplace_ru(N, 1,
                                re_mid + off, re_rad + off,
                                im_mid + off, im_rad + off,
                                tw_re_mid, tw_re_rad, tw_im_mid, tw_im_rad, scale);
        }
        set_rn();
    }
    return 0;
}

int rump_fft2d_mr_batch(
    int B, int N0, int N1,
    double *re_mid, double *re_rad,
    double *im_mid, double *im_rad,
    const double *tw0_re_mid, const double *tw0_re_rad,
    const double *tw0_im_mid, const double *tw0_im_rad,
    const double *tw1_re_mid, const double *tw1_re_rad,
    const double *tw1_im_mid, const double *tw1_im_rad,
    double scale
) {
    if (!is_pow2(N0) || !is_pow2(N1) || B <= 0) return -1;
    size_t plane = (size_t)N0 * (size_t)N1;
    #pragma omp parallel if (plane * (size_t)B >= 32768ULL)
    {
        set_ru();
        #pragma omp for schedule(static)
        for (int b = 0; b < B; b++) {
            size_t off = (size_t)b * plane;
            /* Transform along axis 1 (rows) */
            for (int r = 0; r < N0; r++) {
                size_t roff = off + (size_t)r * (size_t)N1;
                fft1d_mr_inplace_ru(N1, 1,
                                    re_mid + roff, re_rad + roff,
                                    im_mid + roff, im_rad + roff,
                                    tw1_re_mid, tw1_re_rad, tw1_im_mid, tw1_im_rad, 1.0);
            }
            /* Transform along axis 0 (cols) */
            for (int c = 0; c < N1; c++) {
                size_t coff = off + (size_t)c;
                fft1d_mr_inplace_ru(N0, N1,
                                    re_mid + coff, re_rad + coff,
                                    im_mid + coff, im_rad + coff,
                                    tw0_re_mid, tw0_re_rad, tw0_im_mid, tw0_im_rad, scale);
            }
        }
        set_rn();
    }
    return 0;
}

/* Helper: 3D forward (Fourier-Fourier-Chebyshev -> physical Nx x Nz x Nth)
 * Input: hat[Nx, Nz, Ny_in] (Chebyshev c_0..c_{Ny_in-1})
 * Output: phys[Nx, Nz, Nth] (evaluated on x_j, z_k, theta_t = 2*pi*t/Nth)
 * Convention: f(x,z,cos(th)) = sum_{kx,kz} e^{i(kx*2pi*ix/Nx + kz*2pi*iz/Nz)} * sum_{n=0}^{Ny_in-1} c_n cos(n*th)
 * Note: cos(n*th) = 0.5*(e^{i n th} + e^{-i n th}) for n >= 1, and 1 for n = 0!
 * So putting w_0 = c_0, w_n = w_{Nth-n} = 0.5 * c_n (1 <= n < Ny_in), and running
 * an UNSCALED (+1 sign) 3D DFT produces the exact physical values! */
static void cheb_fwd3d_mr(
    int Nx, int Nz, int Nth, int Ny_in,
    const double *h_rm, const double *h_rr, const double *h_im, const double *h_ir,
    double *p_rm, double *p_rr, double *p_im, double *p_ir,
    const double *twx_rm, const double *twx_rr, const double *twx_im, const double *twx_ir,
    const double *twz_rm, const double *twz_rr, const double *twz_im, const double *twz_ir,
    const double *twt_rm, const double *twt_rr, const double *twt_im, const double *twt_ir
) {
    size_t tot = (size_t)Nx * (size_t)Nz * (size_t)Nth;
    memset(p_rm, 0, tot * sizeof(double));
    memset(p_rr, 0, tot * sizeof(double));
    memset(p_im, 0, tot * sizeof(double));
    memset(p_ir, 0, tot * sizeof(double));

    /* 1. Pack Chebyshev symmetric vector & transform along theta (axis 2) */
    #pragma omp parallel
    {
        set_ru();
        #pragma omp for schedule(static)
        for (int xz = 0; xz < Nx * Nz; xz++) {
            size_t in_off = (size_t)xz * (size_t)Ny_in;
            size_t out_off = (size_t)xz * (size_t)Nth;
            if (Ny_in > 0) {
                p_rm[out_off] = h_rm[in_off];
                p_rr[out_off] = h_rr[in_off];
                p_im[out_off] = h_im[in_off];
                p_ir[out_off] = h_ir[in_off];
            }
            for (int n = 1; n < Ny_in; n++) {
                double m_r, r_r, m_i, r_i;
                mr_mul(h_rm[in_off + n], h_rr[in_off + n], 0.5, 0.0, &m_r, &r_r);
                mr_mul(h_im[in_off + n], h_ir[in_off + n], 0.5, 0.0, &m_i, &r_i);
                p_rm[out_off + n] = m_r; p_rr[out_off + n] = r_r;
                p_im[out_off + n] = m_i; p_ir[out_off + n] = r_i;
                p_rm[out_off + (Nth - n)] = m_r; p_rr[out_off + (Nth - n)] = r_r;
                p_im[out_off + (Nth - n)] = m_i; p_ir[out_off + (Nth - n)] = r_i;
            }
            fft1d_mr_inplace_ru(Nth, 1,
                                p_rm + out_off, p_rr + out_off,
                                p_im + out_off, p_ir + out_off,
                                twt_rm, twt_rr, twt_im, twt_ir, 1.0);
        }

        /* 2. Transform along z (axis 1, stride = Nth) */
        #pragma omp for schedule(static)
        for (int ix = 0; ix < Nx; ix++) {
            for (int it = 0; it < Nth; it++) {
                size_t off = (size_t)ix * (size_t)Nz * (size_t)Nth + (size_t)it;
                fft1d_mr_inplace_ru(Nz, Nth,
                                    p_rm + off, p_rr + off,
                                    p_im + off, p_ir + off,
                                    twz_rm, twz_rr, twz_im, twz_ir, 1.0);
            }
        }

        /* 3. Transform along x (axis 0, stride = Nz * Nth) */
        int s0 = Nz * Nth;
        #pragma omp for schedule(static)
        for (int zt = 0; zt < s0; zt++) {
            fft1d_mr_inplace_ru(Nx, s0,
                                p_rm + zt, p_rr + zt,
                                p_im + zt, p_ir + zt,
                                twx_rm, twx_rr, twx_im, twx_ir, 1.0);
        }
        set_rn();
    }
}

int rump_cheb_conv3d_mr(
    int Nx, int Nz, int Nth, int Ny_in, int Ny_out,
    const double *a_rm, const double *a_rr, const double *a_im, const double *a_ir,
    const double *b_rm, const double *b_rr, const double *b_im, const double *b_ir,
    double *c_rm, double *c_rr, double *c_im, double *c_ir,
    const double *twx_rm, const double *twx_rr, const double *twx_im, const double *twx_ir,
    const double *twz_rm, const double *twz_rr, const double *twz_im, const double *twz_ir,
    const double *twt_rm, const double *twt_rr, const double *twt_im, const double *twt_ir
) {
    if (!is_pow2(Nx) || !is_pow2(Nz) || !is_pow2(Nth)) return -1;
    if (Ny_in > Nth / 2 || Ny_out > Nth / 2) return -2;

    size_t tot = (size_t)Nx * (size_t)Nz * (size_t)Nth;
    double *pa_rm = (double *)malloc(tot * sizeof(double));
    double *pa_rr = (double *)malloc(tot * sizeof(double));
    double *pa_im = (double *)malloc(tot * sizeof(double));
    double *pa_ir = (double *)malloc(tot * sizeof(double));
    double *pb_rm = (double *)malloc(tot * sizeof(double));
    double *pb_rr = (double *)malloc(tot * sizeof(double));
    double *pb_im = (double *)malloc(tot * sizeof(double));
    double *pb_ir = (double *)malloc(tot * sizeof(double));
    if (!pa_rm || !pa_rr || !pa_im || !pa_ir || !pb_rm || !pb_rr || !pb_im || !pb_ir) {
        free(pa_rm); free(pa_rr); free(pa_im); free(pa_ir);
        free(pb_rm); free(pb_rr); free(pb_im); free(pb_ir);
        return -20;
    }

    /* Forward 3D transforms (+1 sign twiddles supplied by caller!) */
    cheb_fwd3d_mr(Nx, Nz, Nth, Ny_in, a_rm, a_rr, a_im, a_ir,
                  pa_rm, pa_rr, pa_im, pa_ir,
                  twx_rm, twx_rr, twx_im, twx_ir,
                  twz_rm, twz_rr, twz_im, twz_ir,
                  twt_rm, twt_rr, twt_im, twt_ir);
    cheb_fwd3d_mr(Nx, Nz, Nth, Ny_in, b_rm, b_rr, b_im, b_ir,
                  pb_rm, pb_rr, pb_im, pb_ir,
                  twx_rm, twx_rr, twx_im, twx_ir,
                  twz_rm, twz_rr, twz_im, twz_ir,
                  twt_rm, twt_rr, twt_im, twt_ir);

    /* Pointwise complex multiply in physical space: pa <- pa * pb */
    #pragma omp parallel
    {
        set_ru();
        #pragma omp for schedule(static)
        for (size_t idx = 0; idx < tot; idx++) {
            double rm, rr, im, ir;
            mr_cmul(pa_rm[idx], pa_rr[idx], pa_im[idx], pa_ir[idx],
                    pb_rm[idx], pb_rr[idx], pb_im[idx], pb_ir[idx],
                    &rm, &rr, &im, &ir);
            pa_rm[idx] = rm; pa_rr[idx] = rr;
            pa_im[idx] = im; pa_ir[idx] = ir;
        }
        set_rn();
    }

    /* Inverse 3D transform using conjugate twiddles (-tw_im) and scale = 1/(Nx*Nz*Nth) (exact power of 2!) */
    double *twx_im_neg = (double *)malloc((size_t)(Nx / 2) * sizeof(double));
    double *twz_im_neg = (double *)malloc((size_t)(Nz / 2) * sizeof(double));
    double *twt_im_neg = (double *)malloc((size_t)(Nth / 2) * sizeof(double));
    for (int i = 0; i < Nx / 2; i++) twx_im_neg[i] = -twx_im[i];
    for (int i = 0; i < Nz / 2; i++) twz_im_neg[i] = -twz_im[i];
    for (int i = 0; i < Nth / 2; i++) twt_im_neg[i] = -twt_im[i];

    double inv_scale = 1.0 / (double)tot; /* exact binary power of 2! */

    #pragma omp parallel
    {
        set_ru();
        int s0 = Nz * Nth;
        #pragma omp for schedule(static)
        for (int zt = 0; zt < s0; zt++) {
            fft1d_mr_inplace_ru(Nx, s0, pa_rm + zt, pa_rr + zt, pa_im + zt, pa_ir + zt,
                                twx_rm, twx_rr, twx_im_neg, twx_ir, 1.0);
        }
        #pragma omp for schedule(static)
        for (int ix = 0; ix < Nx; ix++) {
            for (int it = 0; it < Nth; it++) {
                size_t off = (size_t)ix * (size_t)Nz * (size_t)Nth + (size_t)it;
                fft1d_mr_inplace_ru(Nz, Nth, pa_rm + off, pa_rr + off, pa_im + off, pa_ir + off,
                                    twz_rm, twz_rr, twz_im_neg, twz_ir, 1.0);
            }
        }
        #pragma omp for schedule(static)
        for (int xz = 0; xz < Nx * Nz; xz++) {
            size_t p_off = (size_t)xz * (size_t)Nth;
            size_t o_off = (size_t)xz * (size_t)Ny_out;
            fft1d_mr_inplace_ru(Nth, 1, pa_rm + p_off, pa_rr + p_off, pa_im + p_off, pa_ir + p_off,
                                twt_rm, twt_rr, twt_im_neg, twt_ir, inv_scale);
            /* Recover Chebyshev coeffs: c_0 = w_0, c_n = w_n + w_{Nth-n} (1 <= n < Ny_out) */
            if (Ny_out > 0) {
                c_rm[o_off] = pa_rm[p_off]; c_rr[o_off] = pa_rr[p_off];
                c_im[o_off] = pa_im[p_off]; c_ir[o_off] = pa_ir[p_off];
            }
            for (int n = 1; n < Ny_out; n++) {
                mr_add(pa_rm[p_off + n], pa_rr[p_off + n],
                       pa_rm[p_off + (Nth - n)], pa_rr[p_off + (Nth - n)],
                       &c_rm[o_off + n], &c_rr[o_off + n]);
                mr_add(pa_im[p_off + n], pa_ir[p_off + n],
                       pa_im[p_off + (Nth - n)], pa_ir[p_off + (Nth - n)],
                       &c_im[o_off + n], &c_ir[o_off + n]);
            }
        }
        set_rn();
    }

    free(twx_im_neg); free(twz_im_neg); free(twt_im_neg);
    free(pa_rm); free(pa_rr); free(pa_im); free(pa_ir);
    free(pb_rm); free(pb_rr); free(pb_im); free(pb_ir);
    return 0;
}

/* ============================================================================
 * 6. Full-Grid Nagata Strain Sylvester Checker
 * ============================================================================ */
int64_t rump_nagata_strain_grid_check(
    int Nx, int Nz, int Nth, int Ny_b1,
    double S_grid,
    const double *s_hat_rm, const double *s_hat_rr,
    const double *s_hat_im, const double *s_hat_ir,
    const double *twx_rm, const double *twx_rr, const double *twx_im, const double *twx_ir,
    const double *twz_rm, const double *twz_rr, const double *twz_im, const double *twz_ir,
    const double *twt_rm, const double *twt_rr, const double *twt_im, const double *twt_ir,
    double *out_min_m3_lo
) {
    if (!is_pow2(Nx) || !is_pow2(Nz) || !is_pow2(Nth)) return -1;
    size_t hat_stride = (size_t)Nx * (size_t)Nz * (size_t)Ny_b1;
    size_t tot = (size_t)Nx * (size_t)Nz * (size_t)Nth;
    int Nth_half1 = Nth / 2 + 1; /* 129 for Nth = 256 -> covers theta in [0, pi]! */

    double *p_rm[6], *p_rr[6], *p_im[6], *p_ir[6];
    for (int c = 0; c < 6; c++) {
        p_rm[c] = (double *)malloc(tot * sizeof(double));
        p_rr[c] = (double *)malloc(tot * sizeof(double));
        p_im[c] = (double *)malloc(tot * sizeof(double));
        p_ir[c] = (double *)malloc(tot * sizeof(double));
        if (!p_rm[c] || !p_rr[c] || !p_im[c] || !p_ir[c]) return -20;
        cheb_fwd3d_mr(Nx, Nz, Nth, Ny_b1,
                      s_hat_rm + (size_t)c * hat_stride,
                      s_hat_rr + (size_t)c * hat_stride,
                      s_hat_im + (size_t)c * hat_stride,
                      s_hat_ir + (size_t)c * hat_stride,
                      p_rm[c], p_rr[c], p_im[c], p_ir[c],
                      twx_rm, twx_rr, twx_im, twx_ir,
                      twz_rm, twz_rr, twz_im, twz_ir,
                      twt_rm, twt_rr, twt_im, twt_ir);
    }

    int64_t fails = 0;
    double g_min_m3 = INFINITY;

    #pragma omp parallel
    {
        set_ru();
        int64_t loc_fails = 0;
        double loc_min = INFINITY;
        #pragma omp for schedule(static)
        for (int xz = 0; xz < Nx * Nz; xz++) {
            size_t base = (size_t)xz * (size_t)Nth;
            for (int it = 0; it < Nth_half1; it++) {
                size_t idx = base + (size_t)it;
                iv_t s[6];
                for (int c = 0; c < 6; c++) {
                    s[c].lo = rd_sub(p_rm[c][idx], p_rr[c][idx]);
                    s[c].hi = ru_add(p_rm[c][idx], p_rr[c][idx]);
                }
                double m3_lo = 0.0;
                if (!check_sylvester_3x3_one(s[0], s[1], s[2], s[3], s[4], s[5], S_grid, &m3_lo)) {
                    loc_fails++;
                }
                if (m3_lo < loc_min) loc_min = m3_lo;
            }
        }
        #pragma omp critical
        {
            fails += loc_fails;
            if (loc_min < g_min_m3) g_min_m3 = loc_min;
        }
        set_rn();
    }

    for (int c = 0; c < 6; c++) {
        free(p_rm[c]); free(p_rr[c]); free(p_im[c]); free(p_ir[c]);
    }
    if (out_min_m3_lo) *out_min_m3_lo = g_min_m3;
    return fails;
}

/* ============================================================================
 * 7. Certified Quadratic-Form Batch Upper Bound
 * ============================================================================ */
int rump_quad_form_batch_ub(
    int D, int B,
    const double *Q_mid, const double *Q_rad,
    const double *Cr_mid, const double *Cr_rad,
    const double *Ci_mid, const double *Ci_rad,
    double *E_hi_out
) {
    if (D <= 0 || B <= 0) return -1;
    size_t sz = (size_t)D * (size_t)B;
    double *Yr_m = (double *)malloc(sz * sizeof(double));
    double *Yr_r = (double *)malloc(sz * sizeof(double));
    double *Yi_m = (double *)malloc(sz * sizeof(double));
    double *Yi_r = (double *)malloc(sz * sizeof(double));
    if (!Yr_m || !Yr_r || !Yi_m || !Yi_r) {
        free(Yr_m); free(Yr_r); free(Yi_m); free(Yi_r);
        return -20;
    }

    int rc1 = rump_dgemm_mr(0, 0, D, B, D, Q_mid, Q_rad, D, Cr_mid, Cr_rad, B, Yr_m, Yr_r, B);
    int rc2 = (rc1 == 0) ? rump_dgemm_mr(0, 0, D, B, D, Q_mid, Q_rad, D, Ci_mid, Ci_rad, B, Yi_m, Yi_r, B) : rc1;
    if (rc2 != 0) {
        free(Yr_m); free(Yr_r); free(Yi_m); free(Yi_r);
        return rc2;
    }

    int nf_bad = 0;
    #pragma omp parallel reduction(|:nf_bad) if ((size_t)D * (size_t)B >= 262144ULL)
    {
        set_ru();
        #pragma omp for schedule(static)
        for (int b = 0; b < B; b++) {
            double e_hi = 0.0;
            for (int i = 0; i < D; i++) {
                size_t idx = (size_t)i * (size_t)B + (size_t)b;
                double crm = Cr_mid[idx];
                double crr = Cr_rad ? Cr_rad[idx] : 0.0;
                double cim = Ci_mid[idx];
                double cir = Ci_rad ? Ci_rad[idx] : 0.0;
                if (!isfinite(crm) || !isfinite(crr) || !(crr >= 0.0) ||
                    !isfinite(cim) || !isfinite(cir) || !(cir >= 0.0) ||
                    !isfinite(Yr_m[idx]) || !isfinite(Yr_r[idx]) ||
                    !isfinite(Yi_m[idx]) || !isfinite(Yi_r[idx])) {
                    nf_bad = 1;
                    continue;
                }
                double pm1, pr1, pm2, pr2;
                mr_mul(crm, crr, Yr_m[idx], Yr_r[idx], &pm1, &pr1);
                mr_mul(cim, cir, Yi_m[idx], Yi_r[idx], &pm2, &pr2);
                double t1_hi = ru_add(pm1, pr1);
                double t2_hi = ru_add(pm2, pr2);
                e_hi = ru_add(e_hi, ru_add(t1_hi, t2_hi));
            }
            if (!isfinite(e_hi)) nf_bad = 1;
            E_hi_out[b] = e_hi;
        }
        set_rn();
    }

    free(Yr_m); free(Yr_r); free(Yi_m); free(Yi_r);
    return nf_bad ? -30 : 0;
}

/* ============================================================================
 * 8. Certified Nagata Orbit-Forcing Assemblers (Zero-FMA FE_UPWARD)
 * ============================================================================ */
static void cartesian_assemble_forcing_orbit(
    int sym_mode,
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
) {
    int Sz = 2 * Kz_b + 1;
    int gm = (2 * Kx_b + 1) * Sz;
    size_t bf_f_stride = (size_t)gm * (size_t)Ny1;
    double scale_f = Re * morb_scale; /* exact binary64: Re in {140, 940}, morb in {1,2,4} */

    #pragma omp parallel
    {
        set_ru();
        #pragma omp for schedule(static)
        for (int cj = 0; cj < n_cols; cj++) {
            int c = col_ids[cj];
            int kxj = mode_kx[c];
            int kzj = mode_kz[c];
            int sv = (sym_mode == 0) ? ((((kxj + kzj) & 1) == 0) ? 1 : -1)
                                     : (((kxj & 1) == 0) ? 1 : -1);
            int n_orbs = 0;
            int osx[4], osz[4], osu[4], osw[4], odc[4];
            if (kxj == 0 && kzj == 0) {
                n_orbs = 1;
                osx[0] = 0; osz[0] = 0; osu[0] = 1; osw[0] = 1; odc[0] = 0;
            } else if (kxj == 0) {
                n_orbs = 2;
                osx[0] = 0; osz[0] = kzj;  osu[0] = 1; osw[0] = 1; odc[0] = 0;
                osx[1] = 0; osz[1] = -kzj; osu[1] = 1; osw[1] = 1; odc[1] = 1;
            } else if (kzj == 0) {
                n_orbs = 2;
                osx[0] = kxj;  osz[0] = 0; osu[0] = 1; osw[0] = 1; odc[0] = 0;
                osx[1] = -kxj; osz[1] = 0; osu[1] = 1; osw[1] = 1; odc[1] = 1;
            } else {
                n_orbs = 4;
                osx[0] = kxj;  osz[0] = kzj;  osu[0] = 1;  osw[0] = 1;   odc[0] = 0;
                osx[1] = kxj;  osz[1] = -kzj; osu[1] = sv; osw[1] = -sv; odc[1] = 0;
                osx[2] = -kxj; osz[2] = -kzj; osu[2] = 1;  osw[2] = 1;   odc[2] = 1;
                osx[3] = -kxj; osz[3] = kzj;  osu[3] = sv; osw[3] = -sv; odc[3] = 1;
            }

            size_t m_off = (size_t)c * (size_t)Ny1;
            for (int q = 0; q < Ny1; q++) {
                double fx_rm = 0.0, fx_rr = 0.0, fx_im = 0.0, fx_ir = 0.0;
                double fy_rm = 0.0, fy_rr = 0.0, fy_im = 0.0, fy_ir = 0.0;
                double fz_rm = 0.0, fz_rr = 0.0, fz_im = 0.0, fz_ir = 0.0;

                for (int o = 0; o < n_orbs; o++) {
                    int sx = osx[o], sz = osz[o];
                    int lx = kxi - sx, lz = kzi - sz;
                    if (lx < -Kx_b || lx > Kx_b || lz < -Kz_b || lz > Kz_b) continue;
                    int midx = (lx + Kx_b) * Sz + (lz + Kz_b);
                    if (!bf_nz[midx]) continue;

                    double su = (double)osu[o];
                    double sw = (double)osw[o];
                    double sg_i = odc[o] ? -1.0 : 1.0;
                    double asx = alpha * (double)sx; /* exact dyadic */
                    double bsz = beta * (double)sz;  /* exact dyadic */

                    size_t mq = m_off + (size_t)q;
                    double uj_rm = su * U_rm[mq], uj_rr = U_rr[mq];
                    double uj_im = (su * sg_i) * U_im[mq], uj_ir = U_ir[mq];
                    double vj_rm = su * V_rm[mq], vj_rr = V_rr[mq];
                    double vj_im = (su * sg_i) * V_im[mq], vj_ir = V_ir[mq];
                    double wj_rm = sw * W_rm[mq], wj_rr = W_rr[mq];
                    double wj_im = (sw * sg_i) * W_im[mq], wj_ir = W_ir[mq];

                    double duj_rm = su * DU_rm[mq], duj_rr = DU_rr[mq];
                    double duj_im = (su * sg_i) * DU_im[mq], duj_ir = DU_ir[mq];
                    double dvj_rm = su * DV_rm[mq], dvj_rr = DV_rr[mq];
                    double dvj_im = (su * sg_i) * DV_im[mq], dvj_ir = DV_ir[mq];
                    double dwj_rm = sw * DW_rm[mq], dwj_rr = DW_rr[mq];
                    double dwj_im = (sw * sg_i) * DW_im[mq], dwj_ir = DW_ir[mq];

                    /* i * asx * z = (-asx * z_im) + i*(asx * z_re) */
                    double uxj_rm, uxj_rr, uxj_im, uxj_ir;
                    double vxj_rm, vxj_rr, vxj_im, vxj_ir;
                    double wxj_rm, wxj_rr, wxj_im, wxj_ir;
                    double uzj_rm, uzj_rr, uzj_im, uzj_ir;
                    double vzj_rm, vzj_rr, vzj_im, vzj_ir;
                    double wzj_rm, wzj_rr, wzj_im, wzj_ir;
                    mr_mul(-asx, 0.0, uj_im, uj_ir, &uxj_rm, &uxj_rr);
                    mr_mul( asx, 0.0, uj_rm, uj_rr, &uxj_im, &uxj_ir);
                    mr_mul(-asx, 0.0, vj_im, vj_ir, &vxj_rm, &vxj_rr);
                    mr_mul( asx, 0.0, vj_rm, vj_rr, &vxj_im, &vxj_ir);
                    mr_mul(-asx, 0.0, wj_im, wj_ir, &wxj_rm, &wxj_rr);
                    mr_mul( asx, 0.0, wj_rm, wj_rr, &wxj_im, &wxj_ir);

                    mr_mul(-bsz, 0.0, uj_im, uj_ir, &uzj_rm, &uzj_rr);
                    mr_mul( bsz, 0.0, uj_rm, uj_rr, &uzj_im, &uzj_ir);
                    mr_mul(-bsz, 0.0, vj_im, vj_ir, &vzj_rm, &vzj_rr);
                    mr_mul( bsz, 0.0, vj_rm, vj_rr, &vzj_im, &vzj_ir);
                    mr_mul(-bsz, 0.0, wj_im, wj_ir, &wzj_rm, &wzj_rr);
                    mr_mul( bsz, 0.0, wj_rm, wj_rr, &wzj_im, &wzj_ir);

                    size_t bo = (size_t)midx * (size_t)Ny1 + (size_t)q;
                    #define BF(idx) bf_rm[(idx)*bf_f_stride + bo], bf_rr[(idx)*bf_f_stride + bo], bf_im[(idx)*bf_f_stride + bo], bf_ir[(idx)*bf_f_stride + bo]
                    if (adj == 0) {
                        mr_cmac(BF(0), uxj_rm, uxj_rr, uxj_im, uxj_ir, &fx_rm, &fx_rr, &fx_im, &fx_ir);
                        mr_cmac(BF(1), duj_rm, duj_rr, duj_im, duj_ir, &fx_rm, &fx_rr, &fx_im, &fx_ir);
                        mr_cmac(BF(2), uzj_rm, uzj_rr, uzj_im, uzj_ir, &fx_rm, &fx_rr, &fx_im, &fx_ir);
                        mr_cmac(BF(3), uj_rm,  uj_rr,  uj_im,  uj_ir,  &fx_rm, &fx_rr, &fx_im, &fx_ir);
                        mr_cmac(BF(4), vj_rm,  vj_rr,  vj_im,  vj_ir,  &fx_rm, &fx_rr, &fx_im, &fx_ir);
                        mr_cmac(BF(5), wj_rm,  wj_rr,  wj_im,  wj_ir,  &fx_rm, &fx_rr, &fx_im, &fx_ir);

                        mr_cmac(BF(0), vxj_rm, vxj_rr, vxj_im, vxj_ir, &fy_rm, &fy_rr, &fy_im, &fy_ir);
                        mr_cmac(BF(1), dvj_rm, dvj_rr, dvj_im, dvj_ir, &fy_rm, &fy_rr, &fy_im, &fy_ir);
                        mr_cmac(BF(2), vzj_rm, vzj_rr, vzj_im, vzj_ir, &fy_rm, &fy_rr, &fy_im, &fy_ir);
                        mr_cmac(BF(6), uj_rm,  uj_rr,  uj_im,  uj_ir,  &fy_rm, &fy_rr, &fy_im, &fy_ir);
                        mr_cmac(BF(7), vj_rm,  vj_rr,  vj_im,  vj_ir,  &fy_rm, &fy_rr, &fy_im, &fy_ir);
                        mr_cmac(BF(8), wj_rm,  wj_rr,  wj_im,  wj_ir,  &fy_rm, &fy_rr, &fy_im, &fy_ir);

                        mr_cmac(BF(0), wxj_rm, wxj_rr, wxj_im, wxj_ir, &fz_rm, &fz_rr, &fz_im, &fz_ir);
                        mr_cmac(BF(1), dwj_rm, dwj_rr, dwj_im, dwj_ir, &fz_rm, &fz_rr, &fz_im, &fz_ir);
                        mr_cmac(BF(2), wzj_rm, wzj_rr, wzj_im, wzj_ir, &fz_rm, &fz_rr, &fz_im, &fz_ir);
                        mr_cmac(BF(9),  uj_rm, uj_rr,  uj_im,  uj_ir,  &fz_rm, &fz_rr, &fz_im, &fz_ir);
                        mr_cmac(BF(10), vj_rm, vj_rr,  vj_im,  vj_ir,  &fz_rm, &fz_rr, &fz_im, &fz_ir);
                        mr_cmac(BF(11), wj_rm, wj_rr,  wj_im,  wj_ir,  &fz_rm, &fz_rr, &fz_im, &fz_ir);
                    } else {
                        mr_cmac(BF(0), -uxj_rm, uxj_rr, -uxj_im, uxj_ir, &fx_rm, &fx_rr, &fx_im, &fx_ir);
                        mr_cmac(BF(1), -duj_rm, duj_rr, -duj_im, duj_ir, &fx_rm, &fx_rr, &fx_im, &fx_ir);
                        mr_cmac(BF(2), -uzj_rm, uzj_rr, -uzj_im, uzj_ir, &fx_rm, &fx_rr, &fx_im, &fx_ir);
                        mr_cmac(BF(3),  uj_rm,  uj_rr,   uj_im,  uj_ir,  &fx_rm, &fx_rr, &fx_im, &fx_ir);
                        mr_cmac(BF(6),  vj_rm,  vj_rr,   vj_im,  vj_ir,  &fx_rm, &fx_rr, &fx_im, &fx_ir);
                        mr_cmac(BF(9),  wj_rm,  wj_rr,   wj_im,  wj_ir,  &fx_rm, &fx_rr, &fx_im, &fx_ir);

                        mr_cmac(BF(0), -vxj_rm, vxj_rr, -vxj_im, vxj_ir, &fy_rm, &fy_rr, &fy_im, &fy_ir);
                        mr_cmac(BF(1), -dvj_rm, dvj_rr, -dvj_im, dvj_ir, &fy_rm, &fy_rr, &fy_im, &fy_ir);
                        mr_cmac(BF(2), -vzj_rm, vzj_rr, -vzj_im, vzj_ir, &fy_rm, &fy_rr, &fy_im, &fy_ir);
                        mr_cmac(BF(4),  uj_rm,  uj_rr,   uj_im,  uj_ir,  &fy_rm, &fy_rr, &fy_im, &fy_ir);
                        mr_cmac(BF(7),  vj_rm,  vj_rr,   vj_im,  vj_ir,  &fy_rm, &fy_rr, &fy_im, &fy_ir);
                        mr_cmac(BF(10), wj_rm,  wj_rr,   wj_im,  wj_ir,  &fy_rm, &fy_rr, &fy_im, &fy_ir);

                        mr_cmac(BF(0), -wxj_rm, wxj_rr, -wxj_im, wxj_ir, &fz_rm, &fz_rr, &fz_im, &fz_ir);
                        mr_cmac(BF(1), -dwj_rm, dwj_rr, -dwj_im, dwj_ir, &fz_rm, &fz_rr, &fz_im, &fz_ir);
                        mr_cmac(BF(2), -wzj_rm, wzj_rr, -wzj_im, wzj_ir, &fz_rm, &fz_rr, &fz_im, &fz_ir);
                        mr_cmac(BF(5),  uj_rm,  uj_rr,   uj_im,  uj_ir,  &fz_rm, &fz_rr, &fz_im, &fz_ir);
                        mr_cmac(BF(8),  vj_rm,  vj_rr,   vj_im,  vj_ir,  &fz_rm, &fz_rr, &fz_im, &fz_ir);
                        mr_cmac(BF(11), wj_rm,  wj_rr,   wj_im,  wj_ir,  &fz_rm, &fz_rr, &fz_im, &fz_ir);
                    }
                    #undef BF
                }

                /* Multiply by scale_f * wq[q] (or just scale_f if wq_mid == NULL) */
                double sc_m = scale_f, sc_r = 0.0;
                if (wq_mid != NULL) {
                    mr_mul(scale_f, 0.0, wq_mid[q], wq_rad ? wq_rad[q] : 0.0, &sc_m, &sc_r);
                }
                double out_m[6], out_r[6];
                mr_mul(fx_rm, fx_rr, sc_m, sc_r, &out_m[0], &out_r[0]);
                mr_mul(fx_im, fx_ir, sc_m, sc_r, &out_m[1], &out_r[1]);
                mr_mul(fy_rm, fy_rr, sc_m, sc_r, &out_m[2], &out_r[2]);
                mr_mul(fy_im, fy_ir, sc_m, sc_r, &out_m[3], &out_r[3]);
                mr_mul(fz_rm, fz_rr, sc_m, sc_r, &out_m[4], &out_r[4]);
                mr_mul(fz_im, fz_ir, sc_m, sc_r, &out_m[5], &out_r[5]);

                for (int comp = 0; comp < 6; comp++) {
                    size_t dst = ((size_t)comp * (size_t)Ny1 + (size_t)q) * (size_t)n_cols + (size_t)cj;
                    F_mid[dst] = out_m[comp];
                    F_rad[dst] = out_r[comp];
                }
            }
        }
        set_rn();
    }
}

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
) {
    cartesian_assemble_forcing_orbit(
        0, kxi, kzi, adj, Ny1, Kx_b, Kz_b, alpha, beta, Re, morb_scale,
        wq_mid, wq_rad, bf_rm, bf_rr, bf_im, bf_ir, bf_nz, n_cols, col_ids, mode_kx, mode_kz,
        U_rm, U_rr, U_im, U_ir, V_rm, V_rr, V_im, V_ir, W_rm, W_rr, W_im, W_ir,
        DU_rm, DU_rr, DU_im, DU_ir, DV_rm, DV_rr, DV_im, DV_ir, DW_rm, DW_rr, DW_im, DW_ir,
        F_mid, F_rad);
}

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
) {
    cartesian_assemble_forcing_orbit(
        1, kxi, kzi, adj, Ny1, Kx_b, Kz_b, alpha, beta, Re, morb_scale,
        wq_mid, wq_rad, bf_rm, bf_rr, bf_im, bf_ir, bf_nz, n_cols, col_ids, mode_kx, mode_kz,
        U_rm, U_rr, U_im, U_ir, V_rm, V_rr, V_im, V_ir, W_rm, W_rr, W_im, W_ir,
        DU_rm, DU_rr, DU_im, DU_ir, DV_rm, DV_rr, DV_im, DV_ir, DW_rm, DW_rr, DW_im, DW_ir,
        F_mid, F_rad);
}

void rump_nagata_phys_adj_mr(
    int64_t N_pts, double Re_f,
    const double *bf_rm, const double *bf_rr, const double *bf_im, const double *bf_ir,
    const double *psi_rm, const double *psi_rr, const double *psi_im, const double *psi_ir,
    double *f_rm, double *f_rr, double *f_im, double *f_ir
) {
    #pragma omp parallel
    {
        set_ru();
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < N_pts; i++) {
            #define B(k) bf_rm[(k)*N_pts + i], bf_rr[(k)*N_pts + i], bf_im[(k)*N_pts + i], bf_ir[(k)*N_pts + i]
            #define P(k) psi_rm[(k)*N_pts + i], psi_rr[(k)*N_pts + i], psi_im[(k)*N_pts + i], psi_ir[(k)*N_pts + i]
            #define PN(k) -psi_rm[(k)*N_pts + i], psi_rr[(k)*N_pts + i], -psi_im[(k)*N_pts + i], psi_ir[(k)*N_pts + i]

            double fx_rm = 0.0, fx_rr = 0.0, fx_im = 0.0, fx_ir = 0.0;
            mr_cmac(B(0), PN(6),  &fx_rm, &fx_rr, &fx_im, &fx_ir);
            mr_cmac(B(1), PN(3),  &fx_rm, &fx_rr, &fx_im, &fx_ir);
            mr_cmac(B(2), PN(9),  &fx_rm, &fx_rr, &fx_im, &fx_ir);
            mr_cmac(B(3), P(0),   &fx_rm, &fx_rr, &fx_im, &fx_ir);
            mr_cmac(B(6), P(1),   &fx_rm, &fx_rr, &fx_im, &fx_ir);
            mr_cmac(B(9), P(2),   &fx_rm, &fx_rr, &fx_im, &fx_ir);

            double fy_rm = 0.0, fy_rr = 0.0, fy_im = 0.0, fy_ir = 0.0;
            mr_cmac(B(0), PN(7),  &fy_rm, &fy_rr, &fy_im, &fy_ir);
            mr_cmac(B(1), PN(4),  &fy_rm, &fy_rr, &fy_im, &fy_ir);
            mr_cmac(B(2), PN(10), &fy_rm, &fy_rr, &fy_im, &fy_ir);
            mr_cmac(B(4), P(0),   &fy_rm, &fy_rr, &fy_im, &fy_ir);
            mr_cmac(B(7), P(1),   &fy_rm, &fy_rr, &fy_im, &fy_ir);
            mr_cmac(B(10), P(2),  &fy_rm, &fy_rr, &fy_im, &fy_ir);

            double fz_rm = 0.0, fz_rr = 0.0, fz_im = 0.0, fz_ir = 0.0;
            mr_cmac(B(0), PN(8),  &fz_rm, &fz_rr, &fz_im, &fz_ir);
            mr_cmac(B(1), PN(5),  &fz_rm, &fz_rr, &fz_im, &fz_ir);
            mr_cmac(B(2), PN(11), &fz_rm, &fz_rr, &fz_im, &fz_ir);
            mr_cmac(B(5), P(0),   &fz_rm, &fz_rr, &fz_im, &fz_ir);
            mr_cmac(B(8), P(1),   &fz_rm, &fz_rr, &fz_im, &fz_ir);
            mr_cmac(B(11), P(2),  &fz_rm, &fz_rr, &fz_im, &fz_ir);

            mr_mul(fx_rm, fx_rr, Re_f, 0.0, &f_rm[0*N_pts + i], &f_rr[0*N_pts + i]);
            mr_mul(fx_im, fx_ir, Re_f, 0.0, &f_im[0*N_pts + i], &f_ir[0*N_pts + i]);
            mr_mul(fy_rm, fy_rr, Re_f, 0.0, &f_rm[1*N_pts + i], &f_rr[1*N_pts + i]);
            mr_mul(fy_im, fy_ir, Re_f, 0.0, &f_im[1*N_pts + i], &f_ir[1*N_pts + i]);
            mr_mul(fz_rm, fz_rr, Re_f, 0.0, &f_rm[2*N_pts + i], &f_rr[2*N_pts + i]);
            mr_mul(fz_im, fz_ir, Re_f, 0.0, &f_im[2*N_pts + i], &f_ir[2*N_pts + i]);

            #undef B
            #undef P
            #undef PN
        }
        set_rn();
    }
}

int rump_quad_form_stacked_ub(
    int D, int B,
    const double *Q_mid, const double *Q_rad,
    const double *C_mid, const double *C_rad,
    double *E_hi_out
) {
    if (D <= 0 || B <= 0) return -1;
    int B2 = 2 * B;
    size_t sz = (size_t)D * (size_t)B2;
    double *Y_m = (double *)malloc(sz * sizeof(double));
    double *Y_r = (double *)malloc(sz * sizeof(double));
    if (!Y_m || !Y_r) {
        free(Y_m); free(Y_r);
        return -20;
    }

    int rc = rump_dgemm_mr(0, 0, D, B2, D, Q_mid, Q_rad, D, C_mid, C_rad, B2, Y_m, Y_r, B2);
    if (rc != 0) {
        free(Y_m); free(Y_r);
        return rc;
    }

    int nf_bad = 0;
    #pragma omp parallel reduction(|:nf_bad) if ((size_t)D * (size_t)B >= 65536ULL)
    {
        set_ru();
        #pragma omp for schedule(static)
        for (int b = 0; b < B; b++) {
            double e_hi = 0.0;
            for (int i = 0; i < D; i++) {
                size_t idx_r = (size_t)i * (size_t)B2 + (size_t)b;
                size_t idx_i = idx_r + (size_t)B;
                double crm = C_mid[idx_r];
                double crr = C_rad ? C_rad[idx_r] : 0.0;
                double cim = C_mid[idx_i];
                double cir = C_rad ? C_rad[idx_i] : 0.0;
                if (!isfinite(crm) || !isfinite(crr) || !(crr >= 0.0) ||
                    !isfinite(cim) || !isfinite(cir) || !(cir >= 0.0) ||
                    !isfinite(Y_m[idx_r]) || !isfinite(Y_r[idx_r]) ||
                    !isfinite(Y_m[idx_i]) || !isfinite(Y_r[idx_i])) {
                    nf_bad = 1;
                    continue;
                }
                double pm1, pr1, pm2, pr2;
                mr_mul(crm, crr, Y_m[idx_r], Y_r[idx_r], &pm1, &pr1);
                mr_mul(cim, cir, Y_m[idx_i], Y_r[idx_i], &pm2, &pr2);
                double t1_hi = ru_add(pm1, pr1);
                double t2_hi = ru_add(pm2, pr2);
                e_hi = ru_add(e_hi, ru_add(t1_hi, t2_hi));
            }
            if (!isfinite(e_hi)) nf_bad = 1;
            E_hi_out[b] = e_hi;
        }
        set_rn();
    }

    free(Y_m); free(Y_r);
    return nf_bad ? -30 : 0;
}

void rump_channel_fartail_combine_mr(
    int Ny, int B,
    double ak_s, double bk_s, double k2_f,
    const double *F_m, const double *F_r,
    double *GE_m, double *GE_r,
    double *GD_m, double *GD_r,
    double *KY_m, double *KY_r
) {
    size_t blk = (size_t)Ny * (size_t)B;
    size_t B2 = (size_t)2 * (size_t)B;
    const double *gxr_m = F_m + 0 * blk, *gxr_r = F_r + 0 * blk;
    const double *gxi_m = F_m + 1 * blk, *gxi_r = F_r + 1 * blk;
    const double *gyr_m = F_m + 2 * blk, *gyr_r = F_r + 2 * blk;
    const double *gyi_m = F_m + 3 * blk, *gyi_r = F_r + 3 * blk;
    const double *gzr_m = F_m + 4 * blk, *gzr_r = F_r + 4 * blk;
    const double *gzi_m = F_m + 5 * blk, *gzi_r = F_r + 5 * blk;

    #pragma omp parallel if (blk >= 16384ULL)
    {
        set_ru();
        #pragma omp for schedule(static)
        for (int q = 0; q < Ny; q++) {
            size_t s_off = (size_t)q * (size_t)B;
            size_t d_re  = (size_t)q * B2;
            size_t d_im  = d_re + (size_t)B;
            for (int j = 0; j < B; j++) {
                size_t si = s_off + (size_t)j;
                double xr_m = gxr_m[si], xr_r = gxr_r[si];
                double xi_m = gxi_m[si], xi_r = gxi_r[si];
                double yr_m = gyr_m[si], yr_r = gyr_r[si];
                double yi_m = gyi_m[si], yi_r = gyi_r[si];
                double zr_m = gzr_m[si], zr_r = gzr_r[si];
                double zi_m = gzi_m[si], zi_r = gzi_r[si];

                double t1m, t1r, t2m, t2r;
                /* ger = (-bk_s)*gxi + (ak_s)*gzi */
                mr_mul(xi_m, xi_r, -bk_s, 0.0, &t1m, &t1r);
                mr_mul(zi_m, zi_r,  ak_s, 0.0, &t2m, &t2r);
                mr_add(t1m, t1r, t2m, t2r, &GE_m[d_re + j], &GE_r[d_re + j]);

                /* gei = (bk_s)*gxr + (-ak_s)*gzr */
                mr_mul(xr_m, xr_r,  bk_s, 0.0, &t1m, &t1r);
                mr_mul(zr_m, zr_r, -ak_s, 0.0, &t2m, &t2r);
                mr_add(t1m, t1r, t2m, t2r, &GE_m[d_im + j], &GE_r[d_im + j]);

                /* gdr = (-ak_s)*gxi + (-bk_s)*gzi */
                mr_mul(xi_m, xi_r, -ak_s, 0.0, &t1m, &t1r);
                mr_mul(zi_m, zi_r, -bk_s, 0.0, &t2m, &t2r);
                mr_add(t1m, t1r, t2m, t2r, &GD_m[d_re + j], &GD_r[d_re + j]);

                /* gdi = (ak_s)*gxr + (bk_s)*gzr */
                mr_mul(xr_m, xr_r,  ak_s, 0.0, &t1m, &t1r);
                mr_mul(zr_m, zr_r,  bk_s, 0.0, &t2m, &t2r);
                mr_add(t1m, t1r, t2m, t2r, &GD_m[d_im + j], &GD_r[d_im + j]);

                /* kyr = k2_f * gyr; kyi = k2_f * gyi */
                mr_mul(yr_m, yr_r, k2_f, 0.0, &KY_m[d_re + j], &KY_r[d_re + j]);
                mr_mul(yi_m, yi_r, k2_f, 0.0, &KY_m[d_im + j], &KY_r[d_im + j]);
            }
        }
        set_rn();
    }
}

int rump_channel_fartail_accum_orb_ub(
    int B, double morb_f, double delta_bess,
    const double *e1, const double *e2,
    const double *cap_row,
    const int32_t *col_ids, const int32_t *c_to_corb,
    double *dst_row
) {
    if (B < 0 || !e1 || !cap_row || !col_ids || !c_to_corb || !dst_row ||
        !isfinite(morb_f) || !(morb_f > 0.0) || !isfinite(delta_bess) || !(delta_bess >= 0.0)) {
        return -1;
    }
    set_ru();
    for (int j = 0; j < B; j++) {
        double v1 = e1[j];
        if (!isfinite(v1) || !(v1 >= 0.0)) {
            set_rn();
            return -30;
        }
        double e_tot = v1;
        if (e2 != NULL) {
            double v2 = e2[j];
            if (!isfinite(v2) || !(v2 >= 0.0)) {
                set_rn();
                return -30;
            }
            e_tot = ru_mul(ru_add(v1, v2), morb_f);
        }
        double sq_e = ru_sqrt(e_tot);
        double bess_e = ru_add(sq_e, delta_bess);
        double bess_sq = ru_mul(bess_e, bess_e);
        int c_id = col_ids[j];
        double cap_v = cap_row[c_id];
        if (!isfinite(e_tot) || !isfinite(bess_sq) || !isfinite(cap_v) || !(cap_v >= 0.0)) {
            set_rn();
            return -30;
        }
        double rem = ru_sub(bess_sq, cap_v);
        if (!isfinite(rem)) {
            set_rn();
            return -30;
        }
        if (rem < 0.0) {
            set_rn();
            return -32;
        }
        if (rem > 0.0) {
            int co = c_to_corb[c_id];
            double nxt = ru_add(dst_row[co], rem);
            if (!isfinite(nxt)) {
                set_rn();
                return -30;
            }
            dst_row[co] = nxt;
        }
    }
    set_rn();
    return 0;
}
