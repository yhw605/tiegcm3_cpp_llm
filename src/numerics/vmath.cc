#include "vmath.h"

#include <immintrin.h>

#include <cmath>

// Capture whether the translation unit was compiled without -mavx2 BEFORE
// `#pragma GCC target("avx2")`, since that pragma defines __AVX2__ in GCC and
// would otherwise skip the out-of-line definitions that vmath.h declared.
#ifndef __AVX2__
#define TIEGCM_NEED_VMATH4_OUT_OF_LINE 1
#else
#define TIEGCM_NEED_VMATH4_OUT_OF_LINE 0
#endif

// libmvec added vectorized acos, atan, and log10 in GLIBC 2.35; exp, log, and
// cos have been present since GLIBC 2.22. Fall back to scalar <cmath> on
// older sysroots/hosts so binaries remain linkable and runnable on GLIBC < 2.35.
#ifndef TIEGCM_HAVE_LIBMVEC_2_35
#if defined(__GLIBC__) && \
    (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 35))
#define TIEGCM_HAVE_LIBMVEC_2_35 1
#else
#define TIEGCM_HAVE_LIBMVEC_2_35 0
#endif
#endif

extern "C" __m256d _ZGVdN4v_exp(__m256d);
extern "C" __m256d _ZGVdN4v_log(__m256d);
extern "C" __m256d _ZGVdN4v_cos(__m256d);
extern "C" __m512d _ZGVeN8v_exp(__m512d);
extern "C" __m512d _ZGVeN8v_log(__m512d);
#if TIEGCM_HAVE_LIBMVEC_2_35
extern "C" __m256d _ZGVdN4v_log10(__m256d);
extern "C" __m256d _ZGVdN4v_acos(__m256d);
extern "C" __m256d _ZGVdN4v_atan(__m256d);
extern "C" __m512d _ZGVeN8v_log10(__m512d);
#endif

namespace tiegcm {

#pragma GCC push_options
#pragma GCC target("avx2")
#if TIEGCM_NEED_VMATH4_OUT_OF_LINE
void ExpNeg4(const double x[4], double y[4]) {
  const __m256d vx = _mm256_loadu_pd(x);
  const __m256d mask = _mm256_cmp_pd(vx, _mm256_set1_pd(690.0), _CMP_LT_OQ);
  const __m256d clamped = _mm256_and_pd(vx, mask);
  const __m256d v = _ZGVdN4v_exp(_mm256_sub_pd(_mm256_setzero_pd(), clamped));
  _mm256_storeu_pd(y, _mm256_and_pd(v, mask));
}

void Exp4(const double x[4], double y[4]) {
  const __m256d vx = _mm256_loadu_pd(x);
  const __m256d mask = _mm256_cmp_pd(vx, _mm256_set1_pd(-690.0), _CMP_GT_OQ);
  const __m256d clamped = _mm256_and_pd(vx, mask);
  const __m256d v = _ZGVdN4v_exp(clamped);
  _mm256_storeu_pd(y, _mm256_and_pd(v, mask));
}

void Log4(const double x[4], double y[4]) {
  _mm256_storeu_pd(y, _ZGVdN4v_log(_mm256_loadu_pd(x)));
}

void Log10_4(const double x[4], double y[4]) {
#if TIEGCM_HAVE_LIBMVEC_2_35
  _mm256_storeu_pd(y, _ZGVdN4v_log10(_mm256_loadu_pd(x)));
#else
  for (int i = 0; i < 4; ++i) {
    y[i] = std::log10(x[i]);
  }
#endif
}

void PowC4(const double x[4], double c, double y[4]) {
  const __m256d t = _ZGVdN4v_log(_mm256_loadu_pd(x));
  const __m256d u = _mm256_mul_pd(t, _mm256_set1_pd(c));
  _mm256_storeu_pd(y, _ZGVdN4v_exp(u));
}

void PowC4Triple(const double x[4], double c0, double c1, double c2,
                 double y0[4], double y1[4], double y2[4]) {
  const __m256d t = _ZGVdN4v_log(_mm256_loadu_pd(x));
  _mm256_storeu_pd(y0, _ZGVdN4v_exp(_mm256_mul_pd(t, _mm256_set1_pd(c0))));
  _mm256_storeu_pd(y1, _ZGVdN4v_exp(_mm256_mul_pd(t, _mm256_set1_pd(c1))));
  _mm256_storeu_pd(y2, _ZGVdN4v_exp(_mm256_mul_pd(t, _mm256_set1_pd(c2))));
}
#endif

void Acos4(const double x[4], double y[4]) {
#if TIEGCM_HAVE_LIBMVEC_2_35
  _mm256_storeu_pd(y, _ZGVdN4v_acos(_mm256_loadu_pd(x)));
#else
  for (int i = 0; i < 4; ++i) {
    y[i] = std::acos(x[i]);
  }
#endif
}

void Atan4(const double x[4], double y[4]) {
#if TIEGCM_HAVE_LIBMVEC_2_35
  _mm256_storeu_pd(y, _ZGVdN4v_atan(_mm256_loadu_pd(x)));
#else
  for (int i = 0; i < 4; ++i) {
    y[i] = std::atan(x[i]);
  }
#endif
}

void Cos4(const double x[4], double y[4]) {
  _mm256_storeu_pd(y, _ZGVdN4v_cos(_mm256_loadu_pd(x)));
}
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC target("avx512f,avx2,fma")
void ExpNeg8(const double x[8], double y[8]) {
  const __m512d vx = _mm512_loadu_pd(x);
  // Prevent |x| > 709 from triggering the libmvec scalar slow path and subnormal
  // microcode penalties; for x >= 690, exp(-x) <= 2.7e-300, which underflows
  // double precision once multiplied by the photoabsorption cross section, so
  // set directly to 0.
  const __mmask8 active =
      _mm512_cmp_pd_mask(vx, _mm512_set1_pd(690.0), _CMP_LT_OQ);
  const __m512d clamped = _mm512_mask_mov_pd(_mm512_setzero_pd(), active, vx);
  const __m512d v = _ZGVeN8v_exp(_mm512_sub_pd(_mm512_setzero_pd(), clamped));
  _mm512_storeu_pd(y, _mm512_maskz_mov_pd(active, v));
}

void Exp8(const double x[8], double y[8]) {
  _mm512_storeu_pd(y, _ZGVeN8v_exp(_mm512_loadu_pd(x)));
}

void Log8(const double x[8], double y[8]) {
  _mm512_storeu_pd(y, _ZGVeN8v_log(_mm512_loadu_pd(x)));
}

void Log10_8(const double x[8], double y[8]) {
#if TIEGCM_HAVE_LIBMVEC_2_35
  _mm512_storeu_pd(y, _ZGVeN8v_log10(_mm512_loadu_pd(x)));
#else
  for (int i = 0; i < 8; ++i) {
    y[i] = std::log10(x[i]);
  }
#endif
}

void PowC8(const double x[8], double c, double y[8]) {
  const __m512d t = _ZGVeN8v_log(_mm512_loadu_pd(x));
  const __m512d u = _mm512_mul_pd(t, _mm512_set1_pd(c));
  _mm512_storeu_pd(y, _ZGVeN8v_exp(u));
}
#pragma GCC pop_options

}  // namespace tiegcm
