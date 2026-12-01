#ifndef TIEGCM_ELECTRODYNAMICS_DYNAMO_H_
#define TIEGCM_ELECTRODYNAMICS_DYNAMO_H_

#include <expected>
#include <string>
#include <vector>

#include "dynamo_coefficients.h"
#include "dynamo_integrals.h"
#include "dynamo_pthreed.h"
#include "mag_grid.h"
#include "potential_solver.h"

namespace tiegcm {

// End-to-end pdynamo orchestration (pdynamo body in pdynamo.F, ~lines 141-271).
//
// Inputs are already on the magnetic grid (geo-to-mag regridding of
// `dynamo_inputs` belongs to ESMF and is outside this module).
// Order: fieldline_integrals + complete_integrals -> rhspde -> gather_pdyn
// rhs reordering -> stencil assembly -> PotentialSolver -> highlat_poten -> pthreed.
//
// `pefield` is not in this chain. advance calls it before this step's pdynamo
// using phim3d from the previous step. 3D differentiation and mag2geo live in
// dynamo_coupling. When zpotm3d is empty, pthreed uses integrals.zpot_mag
// (clamped to 90 km); if an unclamped copy is provided, it uses that instead.
//
// Indexing: 2D fields are longitude-fastest, [(j-1)*(nmlon+1)+(i-1)], with j=1
// at the south pole and j=nmlat at the north pole; column nmlon+1 == column 1.
// pfrac runs equator -> north pole with length nmlonp1*nmlat0.
// PotentialSolver excludes the periodic column (nmlon columns); north pole
// Dirichlet BC = north pole row of phihm. When pfrac=0 at the pole, this
// matches the polar row equation phi = phihm assembled by stenmd.

// highlat_poten (pdynamo.F:1935-1987). rim is the full-latitude mirror of the
// solver solution (already including the periodic column).
// Southern hemisphere (including equator):
//   phim2d(i,j) = rim(i,j) + (1-pfrac(i,js))*(phihm(i,j)-phihm(i,jn))
//   jn = nmlat-j+1, js = nmlath-j+1 (equator->pole index for pfrac).
// Northern hemisphere (excluding equator) keeps rim: high-latitude potential
// there has already entered the system via stenmd.
// fac=1 (mod_heelis is false). Returns phim2d of size (nmlon+1)*nmlat.
[[nodiscard]] std::expected<std::vector<double>, std::string>
BlendHighLatPotential(int nmlat, int nmlon, const std::vector<double>& rim,
                      const std::vector<double>& pfrac,
                      const std::vector<double>& phihm);

// Magnetic-grid inputs for RunPdynamo. re/r0/zpot in integrals must share the
// same units (geometry in km; rhs is multiplied by r0*1e3 at the end to convert
// to meters, matching Fortran's r0*1e-2 from cm).
// dt0dts is used only by pthreed, not by the integral chain.
struct PdynamoInput {
  DynamoIntegralInput integrals;
  std::vector<double> zpotm3d;  // Unclamped height (km); empty uses integrals.zpot_mag
  std::vector<double> dt0dts;   // nmlat
  std::vector<double> phihm;    // (nmlon+1)*nmlat, south pole -> north pole, in V
  double sunlon_rad = 0.0;
  AuroralOvalParams oval;
  // current.F90: compute JQR from pre-folded conductance, then JE/KQ from
  // shell conductance. Off by default; when enabled, pthreed retains ed13d/ed23d.
  bool current_kq = false;
};

struct PdynamoOutput {
  DynamoCoeffOutput coeffs;     // cofum / c0rhs / pfrac including periodic column
  PotentialSolution potential;  // phi: nmlon*nmlat0; phi_full: nmlon*nmlat
  std::vector<double> phim2d;   // After high-latitude blending, (nmlon+1)*nmlat
  PthreedOutput pthreed;
  // Populated only when current_kq is true. jqr/kqphi/kqlam are (nmlon+1)*nmlat;
  // je1/je2 share the ed13d layout (k-fastest).
  std::vector<double> jqr, je1, je2, kqphi, kqlam;
  // Geopotential height on the magnetic grid clamped at 90 km (km), full domain.
  // Used by secondary-history ZMAG; the writer fills the top level with spval.
  std::vector<double> zmag;
  // Pre-folded zigm1/zigm2 and mage_ucurrent's nsrhs; sources for mag2geo_2d.
  // Same layout as phim2d. Retained on every dynamo step, not only current_kq.
  std::vector<double> zigm1, zigm2, nsrhs;
};

// When magnetic_electric is true, runs serial pthreed and also retains
// ed13d/ed23d (secondary-history ED1/ED2). Default uses the distributed path,
// leaving those two fields empty; phim3d is bit-identical to the serial path.
[[nodiscard]] std::expected<PdynamoOutput, std::string> RunPdynamo(
    const MagneticGrid& grid, const PdynamoInput& in,
    bool magnetic_electric = false);
[[nodiscard]] std::expected<void, std::string> RunPdynamoInto(
    const MagneticGrid& grid, const PdynamoInput& in, bool magnetic_electric,
    PdynamoOutput* out, bool allow_shared_phim3d = false);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_DYNAMO_H_
