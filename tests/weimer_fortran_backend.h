#ifndef TIEGCM_TEST_WEIMER_FORTRAN_BACKEND_H_
#define TIEGCM_TEST_WEIMER_FORTRAN_BACKEND_H_

#include "weimer.h"

namespace tiegcm {

// 测试专用 Fortran 后端（见 .cc 说明）。生产代码不得引用。
class WeimerFortranBackend {
 public:
  explicit WeimerFortranBackend(const WeimerCoeffs& coeffs);

  static double DipoleTiltDeg(int iyr, int imo, int ida, double ut_hr);
  static void Cvt2md(int iyear, int nda, int* mon, int* day);

  void SetModel(double angle_deg, double bt, double tilt_deg, double swvel,
                double swden, WeimerQuantity q);

  double EpotValue(double lat_deg, double mlt) const;
  double MpFac(double lat_deg, double mlt) const;
  double bndyfitr() const;
};

}  // namespace tiegcm

#endif
