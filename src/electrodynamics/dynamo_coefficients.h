#ifndef TIEGCM_ELECTRODYNAMICS_DYNAMO_COEFFICIENTS_H_
#define TIEGCM_ELECTRODYNAMICS_DYNAMO_COEFFICIENTS_H_

#include <expected>
#include <string>
#include <vector>

#include "mag_grid.h"

namespace tiegcm {

// pdynamo coefficient assembly (`pdynamo.F` stencils chain + `colath.F`).
//
// Because 8h replaces mudpack multigrid with an Eigen SparseLU direct solve,
// only the unmodified 9-point stencil `cofum` on the **finest grid** and the
// right-hand side `c0(:,:,10)` are assembled here — coarse multigrid cee levels
// (cnm/ceee/multi-level stencmd) are no longer needed. The solution satisfies
// `cofum·φ = c0(:,:,10)` (the convergence point of mudpack isolve=2; see the
// residual expression in the pdynamo.F solver). The modified stencil c0(:,:,1:9)
// is only used for mudpack relaxation acceleration and does not affect the
// solution, so it is omitted.
//
// Latitude convention (matches 8h PotentialSystem): assembled grid j=1..nmlat0
// (1-based), j=1 magnetic equator, j=nmlat0 north pole. htrpex flips the
// southern hemisphere rows 1..49 of zigm_glb (south pole -> equator) to
// j=1..49 (equator -> pole); pfrac/phihm likewise run equator -> north pole.
//
// Longitude: nmlon0=nmlonp1=nmlon+1=81, with column 81 a periodic copy of
// column 1; the 9-point stencil wraps periodically with period nmlon=80
// (matches 8h).

// Auroral oval parameters from colath.F (from aurora module; non-GAMERA branch).
struct AuroralOvalParams {
  double theta0_n = 0.0, theta0_s = 0.0;  // theta0(1),theta0(2) [rad]
  double offc_n = 0.0, offc_s = 0.0;      // offc(1),offc(2) [rad]
  double dskofc_n = 0.0, dskofc_s = 0.0;  // dskofc(1),dskofc(2) [rad]
  // When iamie>0, aurora.F fixes crit at 35° and 40° instead of computing from theta0.
  bool amie_crit = false;
  // GAMERA branch in colath.F. aurllb is in degrees. Overrides amie_crit when enabled.
  bool gamera_crit = false;
  double aurllb_n_deg = 0;
  double aurllb_s_deg = 0;
};

// colath: fractional presence pfrac of the dynamo equation at northern-hemisphere
// magnetic grid points. Returns nmlonp1*nmlat0 in row-major order [(j*nmlonp1+i)],
// i=0..nmlonp1-1, j=0..nmlat0-1 (j=0 equator -> j=nmlat0-1 north pole).
// pfrac∈[0,1]: 1 at low latitudes (pure dynamo), 0 at high latitudes (pure
// potential model), linear in the transition band.
[[nodiscard]] std::vector<double> Colath(const MagneticGrid& grid,
                                         double sunlon_rad,
                                         const AuroralOvalParams& oval);

// Inputs to the stencils chain: globally gathered field-line integrals and
// high-latitude potential.
struct DynamoCoeffInput {
  // All fields below are (nmlonp1 × nmlat) row-major [(jj*nmlonp1+i)],
  // jj=0..nmlat-1 (jj=0 south pole, jj=nmlath-1 equator, jj=nmlat-1 north pole).
  std::vector<double> zigm11_glb;  // Σ_φφ·cosθ0
  std::vector<double> zigm22_glb;  // Σ_λλ/cosθ0
  std::vector<double> zigmc_glb;   // Σ_c
  std::vector<double> zigm2_glb;   // Σ_2
  std::vector<double> rhs_glb;     // PDE right-hand side (produced by rhspde)
  std::vector<double> phihm;       // High-latitude potential (8g), in V
};

struct DynamoCoeffOutput {
  int nmlon0 = 0, nmlat0 = 0, nmlonp1 = 0, nmlat = 0;
  // cofum: nmlon0*nmlat0*9, row-major [(j*nmlon0+i)*9+slot], where slot 0..8
  // corresponds to Fortran cofum(:,:,1..9): 0=E,1=NE,2=N,3=NW,4=W,5=SW,6=S,7=SE,8=center.
  std::vector<double> cofum;
  // c0rhs: nmlon0*nmlat0 = c0(:,:,10), row-major [j*nmlon0+i].
  std::vector<double> c0rhs;
  // pfrac: nmlonp1*nmlat0, row-major [(j*nmlonp1+i)].
  std::vector<double> pfrac;
};

// Assemble finest-grid coefficients. `grid` provides nmlat/nmlon/ylatm/ylonm;
// sunlon_rad=sunlons(1); `oval` holds auroral oval parameters. Returns an error
// string on failure (e.g., input size mismatch).
[[nodiscard]] std::expected<DynamoCoeffOutput, std::string>
AssembleDynamoCoefficients(const MagneticGrid& grid, const DynamoCoeffInput& in,
                           double sunlon_rad, const AuroralOvalParams& oval);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_DYNAMO_COEFFICIENTS_H_
