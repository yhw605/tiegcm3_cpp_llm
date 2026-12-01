#ifndef TIEGCM_ELECTRODYNAMICS_CURRENT_DENSITY_H_
#define TIEGCM_ELECTRODYNAMICS_CURRENT_DENSITY_H_

#include <expected>
#include <string>
#include <vector>

namespace tiegcm {

// noso_coef + noso_crrt from current.F90. Called only when current_kq > 0.
//
// Conductances are full-domain fields before hemisphere folding (the gather at
// pdynamo.F:1613 occurs before foldhem).
// 2D fields are longitude-fastest, [(j-1)*(nmlon+1)+(i-1)], with j=1 south pole
// and j=nmlat north pole. phim is phim2d after high-latitude blending.
//
// r0 uses the caller's length unit. length_to_m converts it to meters: 1e-2 for
// Fortran's cm, 1e3 for this chain's km. Either yields r0[m], matching r0*1e-2
// in the source.
struct ConductanceCurrentInput {
  int nmlat = 0;
  int nmlon = 0;
  double r0 = 0.0;
  double length_to_m = 1.0e-2;
  std::vector<double> zigm11, zigm22, zigmc, zigm2, rim1, rim2, phim;
  std::vector<double> ylatm, dt0dts, rcos0s;
};

struct ConductanceCurrent {
  std::vector<double> jqr;  // nscrrt, upward current, A/m^2
};

[[nodiscard]] std::expected<ConductanceCurrent, std::string>
ConductanceCurrentFromPotential(const ConductanceCurrentInput& in);

// noso_crdens. 3D fields have k fastest, k=1 at mlev0 and k=nmlev at mlev1.
// ed1/ed2 are ed13d/ed23d from pthreed (V/m). zpot uses the same length unit
// as r0/re/h0.
struct ShellCurrentInput {
  int nmlat = 0;
  int nmlon = 0;
  int nmlev = 0;
  double r0 = 0.0;
  double re = 0.0;
  double h0 = 0.0;
  double length_to_m = 1.0e-2;
  bool current_pg = false;
  std::vector<double> jqr;
  std::vector<double> ped, hall, adotv1, adotv2, je1pg, zpot, ed1, ed2;
  std::vector<double> adota1, a1dta2, be3, sini, ylatm;
};

struct ShellCurrent {
  std::vector<double> je1, je2;      // (nmlon+1)*nmlat*nmlev, k fastest
  std::vector<double> kqphi, kqlam;  // (nmlon+1)*nmlat
};

[[nodiscard]] std::expected<ShellCurrent, std::string> ShellCurrentDensity(
    const ShellCurrentInput& in);

// mage_ucurrent from mage_coupling.F. rim1/rim2 are full-domain fields before
// folding, without longitude halos, laid out as [(j-1)*(nmlon+1)+(i-1)].
// Single-task halos are filled per mp_mag_halos: i=0 takes column nmlon and
// i=nmlonp1+1 takes column 2. The north-pole denominator uses cs(0), i.e. the
// halo latitude when mlat0=1. The periodic column is written as column 1 after
// differentiation (matching the multi-task receive; regridding drops that column).
// r0 uses the caller's length unit. dfac = r0*length_to_m, matching r0[cm]*1e-2
// in the source; this chain's km uses 1e3.
[[nodiscard]] std::expected<std::vector<double>, std::string>
MageNeutralCurrent(const std::vector<double>& rim1,
                   const std::vector<double>& rim2, int nmlon, int nmlat,
                   double r0, double length_to_m);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_CURRENT_DENSITY_H_
