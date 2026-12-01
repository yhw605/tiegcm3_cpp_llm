#ifndef TIEGCM_NUMERICS_VMATH_H_
#define TIEGCM_NUMERICS_VMATH_H_

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace tiegcm {

// ExpNeg4: y[i] = exp(-x[i]); Exp4: y[i] = exp(x[i]). Uses glibc libmvec
// 4-way AVX2, differing by a few ULPs from scalar std::exp.
// y[i] = log(x[i]) / log10(x[i]), similarly. PowC4 is the batched version of y[i] = pow(x[i], c),
// composed via exp(c*ln(x)) (libmvec has no vector pow), differing by a few ULPs from scalar std::pow.
// Intended only for hot loops covered by tolerance gates (not bit-exact gates); elsewhere keep scalar versions.
// Remainder elements (< 4) always fall back to scalar to guarantee deterministic results for any length.
void Acos4(const double x[4], double y[4]);
void Atan4(const double x[4], double y[4]);
void Cos4(const double x[4], double y[4]);

void ExpNeg8(const double x[8], double y[8]);
void Exp8(const double x[8], double y[8]);
void Log8(const double x[8], double y[8]);
void Log10_8(const double x[8], double y[8]);
void PowC8(const double x[8], double c, double y[8]);

#ifdef __AVX2__
// Pure AVX2 (no FMA, compatible with -mno-fma and LTO inlining) 4-way double exp(x):
// Two-part Cody-Waite reduction (low 20 bits of ln2_hi are 0, so k*ln2_hi is exact for |k|<=1023)
// + 13th-degree Estrin Taylor polynomial (truncation error < 4e-18 < 0.02 ULP for |r|<=ln2/2),
// within <= 1 ULP of std::exp across [-690, 709]; zero function calls, zero YMM spills.
inline __m256d Exp4Vec(__m256d vx) noexcept {
  const __m256d inv_ln2 = _mm256_set1_pd(1.44269504088896340736);
  const __m256d ln2_hi = _mm256_set1_pd(6.93147180369123816490e-01);
  const __m256d ln2_lo = _mm256_set1_pd(1.90821492927058770002e-10);
  const __m256d kd =
      _mm256_round_pd(_mm256_mul_pd(vx, inv_ln2),
                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256d r = _mm256_sub_pd(_mm256_sub_pd(vx, _mm256_mul_pd(kd, ln2_hi)),
                                  _mm256_mul_pd(kd, ln2_lo));
  const __m256d r2 = _mm256_mul_pd(r, r);
  const __m256d r4 = _mm256_mul_pd(r2, r2);
  const __m256d r8 = _mm256_mul_pd(r4, r4);

  const __m256d p01 = _mm256_add_pd(_mm256_set1_pd(1.0), r);
  const __m256d p23 = _mm256_add_pd(
      _mm256_set1_pd(0.5), _mm256_mul_pd(_mm256_set1_pd(1.0 / 6.0), r));
  const __m256d p45 =
      _mm256_add_pd(_mm256_set1_pd(1.0 / 24.0),
                    _mm256_mul_pd(_mm256_set1_pd(1.0 / 120.0), r));
  const __m256d p67 =
      _mm256_add_pd(_mm256_set1_pd(1.0 / 720.0),
                    _mm256_mul_pd(_mm256_set1_pd(1.0 / 5040.0), r));
  const __m256d p89 =
      _mm256_add_pd(_mm256_set1_pd(1.0 / 40320.0),
                    _mm256_mul_pd(_mm256_set1_pd(1.0 / 362880.0), r));
  const __m256d p1011 =
      _mm256_add_pd(_mm256_set1_pd(1.0 / 3628800.0),
                    _mm256_mul_pd(_mm256_set1_pd(1.0 / 39916800.0), r));
  const __m256d p1213 =
      _mm256_add_pd(_mm256_set1_pd(1.0 / 479001600.0),
                    _mm256_mul_pd(_mm256_set1_pd(1.0 / 6227020800.0), r));

  const __m256d q0 = _mm256_add_pd(p01, _mm256_mul_pd(p23, r2));
  const __m256d q1 = _mm256_add_pd(p45, _mm256_mul_pd(p67, r2));
  const __m256d q2 = _mm256_add_pd(p89, _mm256_mul_pd(p1011, r2));
  const __m256d lo = _mm256_add_pd(q0, _mm256_mul_pd(q1, r4));
  const __m256d hi = _mm256_add_pd(q2, _mm256_mul_pd(p1213, r4));
  const __m256d poly = _mm256_add_pd(lo, _mm256_mul_pd(hi, r8));

  const __m128i ki = _mm256_cvtpd_epi32(kd);
  const __m256i ki64 = _mm256_cvtepi32_epi64(ki);
  const __m256i exp_bits =
      _mm256_slli_epi64(_mm256_add_epi64(ki64, _mm256_set1_epi64x(1023)), 52);
  return _mm256_mul_pd(poly, _mm256_castsi256_pd(exp_bits));
}

// Pure AVX2 (no FMA) 4-way double ln(x) (x > 0 normal numbers):
// Reduces m to [sqrt(2)/2, sqrt(2)], sets u=(m-1)/(m+1) (|u|<=0.1716),
// and evaluates 2*u*(1 + s/3 + ... + s^9/19) (truncation error < 8e-18 < 0.04 ULP) plus e*ln2.
inline __m256d Log4Vec(__m256d vx) noexcept {
  const __m256i bits = _mm256_castpd_si256(vx);
  const __m256i e_biased = _mm256_srli_epi64(bits, 52);
  const __m256d e_magic = _mm256_castsi256_pd(
      _mm256_or_si256(e_biased, _mm256_set1_epi64x(0x4330000000000000LL)));
  __m256d ef = _mm256_sub_pd(e_magic, _mm256_set1_pd(4503599627371519.0));

  const __m256i mant_mask = _mm256_set1_epi64x(0x000fffffffffffffLL);
  const __m256i one_bits = _mm256_set1_epi64x(0x3ff0000000000000LL);
  __m256d m = _mm256_castsi256_pd(
      _mm256_or_si256(_mm256_and_si256(bits, mant_mask), one_bits));

  const __m256d sqrt2 = _mm256_set1_pd(1.4142135623730950488);
  const __m256d gt = _mm256_cmp_pd(m, sqrt2, _CMP_GE_OQ);
  m = _mm256_blendv_pd(m, _mm256_mul_pd(m, _mm256_set1_pd(0.5)), gt);
  ef = _mm256_add_pd(ef, _mm256_and_pd(_mm256_set1_pd(1.0), gt));

  const __m256d one = _mm256_set1_pd(1.0);
  const __m256d u = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
  const __m256d s = _mm256_mul_pd(u, u);
  const __m256d s2 = _mm256_mul_pd(s, s);
  const __m256d s4 = _mm256_mul_pd(s2, s2);
  const __m256d s8 = _mm256_mul_pd(s4, s4);

  const __m256d p01 =
      _mm256_add_pd(one, _mm256_mul_pd(_mm256_set1_pd(1.0 / 3.0), s));
  const __m256d p23 = _mm256_add_pd(
      _mm256_set1_pd(1.0 / 5.0), _mm256_mul_pd(_mm256_set1_pd(1.0 / 7.0), s));
  const __m256d p45 = _mm256_add_pd(
      _mm256_set1_pd(1.0 / 9.0), _mm256_mul_pd(_mm256_set1_pd(1.0 / 11.0), s));
  const __m256d p67 = _mm256_add_pd(
      _mm256_set1_pd(1.0 / 13.0), _mm256_mul_pd(_mm256_set1_pd(1.0 / 15.0), s));
  const __m256d p89 = _mm256_add_pd(
      _mm256_set1_pd(1.0 / 17.0), _mm256_mul_pd(_mm256_set1_pd(1.0 / 19.0), s));

  const __m256d q0 = _mm256_add_pd(p01, _mm256_mul_pd(p23, s2));
  const __m256d q1 = _mm256_add_pd(p45, _mm256_mul_pd(p67, s2));
  const __m256d poly = _mm256_add_pd(_mm256_add_pd(q0, _mm256_mul_pd(q1, s4)),
                                     _mm256_mul_pd(p89, s8));
  const __m256d ln_m = _mm256_mul_pd(_mm256_add_pd(u, u), poly);

  const __m256d ln2_hi = _mm256_set1_pd(6.93147180369123816490e-01);
  const __m256d ln2_lo = _mm256_set1_pd(1.90821492927058770002e-10);
  return _mm256_add_pd(_mm256_mul_pd(ef, ln2_hi),
                       _mm256_add_pd(_mm256_mul_pd(ef, ln2_lo), ln_m));
}

inline void ExpNeg4(const double x[4], double y[4]) noexcept {
  const __m256d vx = _mm256_loadu_pd(x);
  const __m256d mask = _mm256_cmp_pd(vx, _mm256_set1_pd(690.0), _CMP_LT_OQ);
  const __m256d clamped = _mm256_and_pd(vx, mask);
  const __m256d v = Exp4Vec(_mm256_sub_pd(_mm256_setzero_pd(), clamped));
  _mm256_storeu_pd(y, _mm256_and_pd(v, mask));
}

inline void Exp4(const double x[4], double y[4]) noexcept {
  const __m256d vx = _mm256_loadu_pd(x);
  const __m256d mask = _mm256_cmp_pd(vx, _mm256_set1_pd(-690.0), _CMP_GT_OQ);
  const __m256d clamped = _mm256_and_pd(vx, mask);
  const __m256d v = Exp4Vec(clamped);
  _mm256_storeu_pd(y, _mm256_and_pd(v, mask));
}

inline void Log4(const double x[4], double y[4]) noexcept {
  _mm256_storeu_pd(y, Log4Vec(_mm256_loadu_pd(x)));
}

inline void Log10_4(const double x[4], double y[4]) noexcept {
  const __m256d inv_ln10 = _mm256_set1_pd(0.4342944819032518276511);
  _mm256_storeu_pd(y, _mm256_mul_pd(Log4Vec(_mm256_loadu_pd(x)), inv_ln10));
}

inline void PowC4(const double x[4], double c, double y[4]) noexcept {
  const __m256d t = Log4Vec(_mm256_loadu_pd(x));
  _mm256_storeu_pd(y, Exp4Vec(_mm256_mul_pd(t, _mm256_set1_pd(c))));
}

inline void PowC4Triple(const double x[4], double c0, double c1, double c2,
                        double y0[4], double y1[4], double y2[4]) noexcept {
  const __m256d t = Log4Vec(_mm256_loadu_pd(x));
  _mm256_storeu_pd(y0, Exp4Vec(_mm256_mul_pd(t, _mm256_set1_pd(c0))));
  _mm256_storeu_pd(y1, Exp4Vec(_mm256_mul_pd(t, _mm256_set1_pd(c1))));
  _mm256_storeu_pd(y2, Exp4Vec(_mm256_mul_pd(t, _mm256_set1_pd(c2))));
}

inline void ExpNeg4Inline(const double x[4], double y[4]) noexcept {
  ExpNeg4(x, y);
}
inline void Exp4Inline(const double x[4], double y[4]) noexcept { Exp4(x, y); }
#else
void ExpNeg4(const double x[4], double y[4]);
void Exp4(const double x[4], double y[4]);
void Log4(const double x[4], double y[4]);
void Log10_4(const double x[4], double y[4]);
void PowC4(const double x[4], double c, double y[4]);
void PowC4Triple(const double x[4], double c0, double c1, double c2,
                 double y0[4], double y1[4], double y2[4]);
inline void ExpNeg4Inline(const double x[4], double y[4]) { ExpNeg4(x, y); }
inline void Exp4Inline(const double x[4], double y[4]) { Exp4(x, y); }
#endif

}  // namespace tiegcm

#endif  // TIEGCM_NUMERICS_VMATH_H_
