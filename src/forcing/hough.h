#ifndef TIEGCM_FORCING_HOUGH_H_
#define TIEGCM_FORCING_HOUGH_H_

#include <array>
#include <complex>
#include <cstddef>
#include <expected>
#include <string>
#include <vector>

namespace tiegcm {

// lbc.F Hough-mode lower boundary (tide/tide2 analytic tides). Builds lat
// profiles and longitude waves at init, then advances via complex exponential
// each step onto the lower boundary. All arguments are passed explicitly; no COMMON reads.
//
// Formulas and evaluation order match lbc.F (bndry_diurnal/bndry_semidiurnal)
// and sphpac.F (alfk/lfpt, porting only the needed branches) verbatim:
// - sddot is dot product (dot_product on Linux in util.F).
// - Semidiurnal b is 5 cols x 19 rows (Fortran column-major data read column by column);
//   diurnal b is 19x1.
// - alfk's cp has length n/2+1 (0-based size n/2+1, index l-1); for n=20, ma=2
//   Fortran writes up to cp(11), while the caller only allocates 10 -- check this first if diffs mismatch.

// alfk: sphpac associated Legendre coefficients (goto chains linearized, evaluation order preserved).
[[nodiscard]] std::vector<double> HoughAlfk(int n, int m);

// lfpt: sphpac associated Legendre function value; cp is the output of HoughAlfk.
[[nodiscard]] double HoughLfpt(int n, int m, double theta,
                               const std::vector<double>& cp);

[[nodiscard]] inline double HoughSddot(const std::vector<double>& x,
                                       const std::vector<double>& y) {
  double sum = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) sum += x[i] * y[i];
  return sum;
}

// Grid and constants needed to build profiles (cons/lbc module values, passed explicitly by caller).
// Lat profile vectors use Fortran 1-based index j ([0] unused), aligned with cor/cs.
struct HoughGrid {
  int nlat = 0;                // number of latitudes (Fortran nlat)
  int nlonp4 = 0;              // number of longitudes + 4 (periodic columns, Fortran nlonp4)
  double dlamda = 0.0;         // longitude step (radians)
  std::vector<double> cor;     // [j] = 2*omega*sin(phi), size nlat+1
  std::vector<double> cs;      // [j] = cos(phi), size nlat+1
  std::vector<double> tanphi;  // [j] = tan(phi), size nlat+1
};

// Hough constants (cons module values). freq_semidi = 4*pi/(24*3600).
struct HoughConsts {
  double tbound = 181.0;
  double dz = 0.0;
  double tgrad = 6.0;
  double gask = 8.314e7;
  double atm_amu = 28.9;
  double grav = 870.0;
  double re = 6.37122e8;
  double freq_semidi = 0.0;
  double pi = 0.0;
};

// Lat profiles (complex, 1-based [j]) and longitude wave for one tide mode (semidiurnal or diurnal).
struct HoughProfiles {
  std::vector<std::complex<double>> t, u, v, z;  // size nlat+1
  std::vector<std::complex<double>> bnd;         // size nlonp4+1
};

// Hough state used on the lower boundary each step (built once in run_model init, persistent).
// use_* is true when the corresponding GSWM file is absent and no SABER/TIDI/CTMT is active (lbc.F else branch).
// When tide is all zero, profiles are zero and increments are +-0.0; adding them is bitwise identical, so always add as in original.
struct HoughTides {
  HoughProfiles semidiurnal;
  HoughProfiles diurnal;
  bool use_semidiurnal = false;
  bool use_diurnal = false;
  // Same constants used to build profiles, also used for the complex exponential each step (freq_semidi).
  HoughConsts co;
};

// bndry_semidiurnal: tide(10) (first 5 amplitudes, last 5 phases in hours).
// Returns zero profiles directly if tide is all zero (bnd longitude wave is still computed as in original -- multiplying by zero profile still gives zero).
[[nodiscard]] HoughProfiles BuildSemidiurnalTide(
    const std::array<double, 10>& tide, const HoughGrid& grid,
    const HoughConsts& co);

// bndry_diurnal: tide2(2) (amplitude, phase in hours). Returns zero profiles directly if tide2 is all zero.
[[nodiscard]] HoughProfiles BuildDiurnalTide(const std::array<double, 2>& tide2,
                                             const HoughGrid& grid,
                                             const HoughConsts& co);

// Per-step increment (Hough branch of tuvz_lbc): adds real(prof*bnd*expt) to
// the (tn,un,vn,z) surface fields. Surface uses LowerBoundary layout (idx = i + nlonp4*j,
// 0-based). iter is the absolute step count from day 0 (= elapsed/step),
// step_seconds is the time step (Fortran step and dt have the same value, only one is used).
// semidiurnal=true uses freq; false uses freq/2 (diurnal).
void AddHoughTide(const HoughProfiles& prof, bool semidiurnal,
                  std::int64_t iter, double step_seconds, const HoughConsts& co,
                  int nlonp4, int nlat, std::vector<double>& tn,
                  std::vector<double>& un, std::vector<double>& vn,
                  std::vector<double>& z);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_HOUGH_H_
