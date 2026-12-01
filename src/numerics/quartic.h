#ifndef TIEGCM_NUMERICS_QUARTIC_H_
#define TIEGCM_NUMERICS_QUARTIC_H_

#include <cmath>
#include <complex>

#include "vmath.h"

namespace tiegcm {

// Scalar version of vquart from elden.F:246-330: finds the unique positive
// real root of
//   a4*x^4 + 4*a3*x^3 + 6*a2*x^2 + 4*a1*x + a0 = 0.
// This is a specialized Ferrari formulation, not a general quartic solver — it
// assumes real coefficients, four real roots, and exactly one positive root
// (which holds for the electron-density equation); applying it to arbitrary
// quartics makes no sense.
//
// Translated line by line, including the three delta<=0 branches and the final
// copysign. Note on the complex cube root: Fortran's Z**(1/3) takes the principal
// branch exp((1/3)*log(Z)) with Im(log) in (-pi, pi], matching
// std::pow(std::complex, double); writing +0 rather than -0 for the imaginary
// part in cmplx(x) matters because it selects the branch when the base lies on
// the negative real axis, so +0.0 is preserved here.
[[nodiscard]] inline double QuarticPositiveRoot(double a0, double a1, double a2,
                                                double a3, double a4) {
  // w1 = ch, w2 = cg (elden.F:275-281)
  double w1 = -(a4 * a0 - 4.0 * a3 * a1 + 3.0 * a2 * a2) / 12.0;
  double w2 = (a4 * (a2 * a0 - a1 * a1) - a3 * (a3 * a0 - a1 * a2) +
               a2 * (a3 * a1 - a2 * a2)) /
              4.0;

  // root = rlam = -2*Re[(0.5*(cg + sqrt(cg^2+4*ch^3)))^(1/3)] (elden.F:285-286).
  // Evaluate Re of the real/complex cube root analytically to avoid
  // std::pow(complex, 1/3)'s hypot/pow/sin overhead:
  //   D = w2^2 + 4*w1^3 >= 0: base = 0.5*(w2+sqrt(D)) is real (imag +0),
  //     base >= 0 -> cbrt(base); base < 0 -> cbrt(-base)*cos(pi/3) = 0.5*cbrt(-base).
  //   D < 0: w1 < 0 and |base| = sqrt(0.25*(w2^2 - D)) = (-w1)^(3/2),
  //     so |base|^(1/3) = sqrt(-w1), Re = sqrt(-w1)*cos(atan2(sqrt(-D), w2)/3).
  const double d_val = w2 * w2 + 4.0 * w1 * w1 * w1;
  double re_cbrt;
  if (d_val >= 0.0) {
    const double base_re = 0.5 * (w2 + std::sqrt(d_val));
    re_cbrt = base_re >= 0.0 ? std::cbrt(base_re) : 0.5 * std::cbrt(-base_re);
  } else {
    re_cbrt = std::sqrt(-w1) *
              std::cos(std::atan2(std::sqrt(-d_val), w2) * (1.0 / 3.0));
  }
  const double root = -2.0 * re_cbrt;

  // P = sqrt(a4*rlam + a3^2 - a4*a2) (elden.F:290-295); w1 holds P below.
  double delta = a4 * root + a3 * a3 - a4 * a2;
  w1 = delta <= 0.0 ? 0.0 : std::sqrt(delta);

  // Q = sqrt((2*rlam + a2)^2 - a4*a0) (elden.F:299-304); w2 holds Q below.
  delta = (2.0 * root + a2) * (2.0 * root + a2) - a4 * a0;
  w2 = delta <= 0.0 ? 0.0 : std::sqrt(delta);

  // PQ = 2*a3*rlam + a3*a2 - a4*a1, then P = sign(P, Q*PQ) (elden.F:308-313).
  const double pq = 2.0 * a3 * root + a3 * a2 - a4 * a1;
  w1 = std::copysign(w1, w2 * pq);

  // w3 = P - a3, then one final square root (elden.F:317-326).
  const double w3 = w1 - a3;
  delta = w3 * w3 - a4 * (a2 + 2.0 * root - w2);
  if (delta <= 0.0) {
    return w3 / a4;
  }
  return (w3 + std::sqrt(delta)) / a4;
}

// 4-way batched QuarticPositiveRoot: when the quartic has four real roots, the
// discriminant d_val < 0 holds at almost all grid points; the all-negative fast
// path vectorizes via libmvec Atan4 + Cos4 and AVX2 sqrt, avoiding per-point
// scalar atan2/cos.
inline void QuarticPositiveRoot4(const double a0[4], const double a1[4],
                                 const double a2[4], const double a3[4],
                                 const double a4[4], double out[4]) {
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kHalfPi = 1.57079632679489661923;
  double w1[4], w2[4], d_val[4];
#pragma GCC ivdep
  for (int m = 0; m < 4; ++m) {
    w1[m] = -(a4[m] * a0[m] - 4.0 * a3[m] * a1[m] + 3.0 * a2[m] * a2[m]) / 12.0;
    w2[m] = (a4[m] * (a2[m] * a0[m] - a1[m] * a1[m]) -
             a3[m] * (a3[m] * a0[m] - a1[m] * a2[m]) +
             a2[m] * (a3[m] * a1[m] - a2[m] * a2[m])) /
            4.0;
    d_val[m] = w2[m] * w2[m] + 4.0 * w1[m] * w1[m] * w1[m];
  }
  if (d_val[0] < 0.0 && d_val[1] < 0.0 && d_val[2] < 0.0 && d_val[3] < 0.0) {
    double y[4], ratio[4], phi[4], arg[4], cval[4];
    bool swap_xy[4];
#pragma GCC ivdep
    for (int m = 0; m < 4; ++m) {
      y[m] = std::sqrt(-d_val[m]);
      const double ax = std::abs(w2[m]);
      swap_xy[m] = (y[m] > ax);
      ratio[m] = swap_xy[m] ? (w2[m] / y[m]) : (y[m] / ax);
    }
    Atan4(ratio, phi);
#pragma GCC ivdep
    for (int m = 0; m < 4; ++m) {
      const double ang = swap_xy[m] ? (kHalfPi - phi[m])
                                    : (w2[m] >= 0.0 ? phi[m] : (kPi - phi[m]));
      arg[m] = ang * (1.0 / 3.0);
    }
    Cos4(arg, cval);
#pragma GCC ivdep
    for (int m = 0; m < 4; ++m) {
      const double root = -2.0 * std::sqrt(-w1[m]) * cval[m];
      const double d1 = a4[m] * root + a3[m] * a3[m] - a4[m] * a2[m];
      double p = d1 <= 0.0 ? 0.0 : std::sqrt(d1);
      const double t2 = 2.0 * root + a2[m];
      const double d2 = t2 * t2 - a4[m] * a0[m];
      const double q = d2 <= 0.0 ? 0.0 : std::sqrt(d2);
      const double pq = 2.0 * a3[m] * root + a3[m] * a2[m] - a4[m] * a1[m];
      p = std::copysign(p, q * pq);
      const double w3 = p - a3[m];
      const double d3 = w3 * w3 - a4[m] * (t2 - q);
      out[m] = d3 <= 0.0 ? (w3 / a4[m]) : ((w3 + std::sqrt(d3)) / a4[m]);
    }
    return;
  }
  for (int m = 0; m < 4; ++m) {
    out[m] = QuarticPositiveRoot(a0[m], a1[m], a2[m], a3[m], a4[m]);
  }
}

}  // namespace tiegcm

#endif  // TIEGCM_NUMERICS_QUARTIC_H_
