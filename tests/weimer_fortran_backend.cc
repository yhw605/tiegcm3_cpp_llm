#include "weimer_fortran_backend.h"

#include "weimer.h"

// Transitional Fortran backend (test-only): calls the bind(C) entry points
// in cpp/fortran/wei05sc_ref.F90. The production library no longer links
// Fortran (§7 wei05sc unlink), so this file lives only in test targets
// (same pattern as test_apexbackend for apex).
extern "C" {

void tiegcm_wei_init(const double* bndya, const double* ex_bndy,
                     const double* ex_epot, const double* ex_bpot,
                     const double* th0s, const double* allnkm, const int* ab,
                     const int* ls, const int* ms, const double* epot_schfits,
                     const double* bpot_schfits, int maxk, int maxm, int maxl,
                     int maxmpot);

void tiegcm_wei_setmodel(double angle, double bt, double tilt, double swvel,
                         double swden, int use_bpot);

void tiegcm_wei_epotval(double lat, double mlt, double* epot);
void tiegcm_wei_mpfac(double lat, double mlt, double* fac);
void tiegcm_wei_bndyfitr(double* val);
void tiegcm_wei_tilt(int iyr, int imo, int ida, double ut, double* tilt);
void tiegcm_wei_cvt2md(int iyear, int nda, int* mon, int* day);
}

namespace tiegcm {

WeimerFortranBackend::WeimerFortranBackend(const WeimerCoeffs& coeffs) {
  tiegcm_wei_init(
      coeffs.bndya.data(), coeffs.ex_bndy.data(), coeffs.ex_epot.data(),
      coeffs.ex_bpot.data(), coeffs.th0s.data(), coeffs.allnkm.data(),
      coeffs.ab.data(), coeffs.ls.data(), coeffs.ms.data(),
      coeffs.epot_schfits.data(), coeffs.bpot_schfits.data(), coeffs.maxk_scha,
      coeffs.maxm_scha, coeffs.maxl_pot, coeffs.maxm_pot);
}

double WeimerFortranBackend::DipoleTiltDeg(int iyr, int imo, int ida,
                                           double ut_hr) {
  double tilt = 0;
  tiegcm_wei_tilt(iyr, imo, ida, ut_hr, &tilt);
  return tilt;
}

void WeimerFortranBackend::Cvt2md(int iyear, int nda, int* mon, int* day) {
  tiegcm_wei_cvt2md(iyear, nda, mon, day);
}

void WeimerFortranBackend::SetModel(double angle_deg, double bt,
                                    double tilt_deg, double swvel, double swden,
                                    WeimerQuantity q) {
  const int use_bpot = (q == WeimerQuantity::kBpot) ? 1 : 0;
  tiegcm_wei_setmodel(angle_deg, bt, tilt_deg, swvel, swden, use_bpot);
}

double WeimerFortranBackend::EpotValue(double lat_deg, double mlt) const {
  double epot = 0;
  tiegcm_wei_epotval(lat_deg, mlt, &epot);
  return epot;
}

double WeimerFortranBackend::MpFac(double lat_deg, double mlt) const {
  double fac = 0;
  tiegcm_wei_mpfac(lat_deg, mlt, &fac);
  return fac;
}

double WeimerFortranBackend::bndyfitr() const {
  double val = 0;
  tiegcm_wei_bndyfitr(&val);
  return val;
}

}  // namespace tiegcm
