#ifndef TIEGCM_ELECTRODYNAMICS_DYNAMO_EFIELD_H_
#define TIEGCM_ELECTRODYNAMICS_DYNAMO_EFIELD_H_

#include <expected>
#include <span>
#include <string>
#include <vector>

namespace tiegcm {

// Electric field differentiation kernels for pdynamo (on the magnetic grid).
//
// Two self-contained kernels, both in **serial/global** form (original Fortran
// mp_mag_halos/mp_magpole_2d/mp_magpole_3d/mp_magpoles/mp_mageq_jpm3 reduce on
// global arrays to direct indexing + periodic/cross-pole fetches):
//   - `DynamoEField2D`: pthreed (pdynamo.F:2056-2196), computes
//     ed1/ed2/ephi/elam from 2D potential phim2d (including 4-neighbor polar
//     averaging and equatorial second derivatives).
//   - `DynamoEField3D`: pefield (pdynamo.F:2565-2673), computes
//     ephi3d/elam3d/emz3d from 3D potential phim3d (including polar halo points
//     and cross-pole fetches).
// mag2geo and geographic ex/ey/ez are in dynamo_coupling, not in these two kernels.
//
// Indexing convention: 1-based i=1..nmlonp1 (column nmlonp1 = periodic column 1),
// j=1..nmlat (j=1 south pole, j=nmlath=(nmlat+1)/2 magnetic equator, j=nmlat north
// pole), k=1..nmlev.
// 2D fields are row-major [(j-1)*nmlonp1+(i-1)]; 3D fields [((j-1)*nmlonp1+(i-1))*nmlev+(k-1)].

// 2D electric field for pthreed. Inputs are **borrowed** (`span`): both kernels
// are called every step, and copying 4 MB of `phim3d` when packing arguments is
// pure overhead (that accounts for the 0.0013-0.0020 s/step `pack` cell under
// np16, see §6.109), while the caller's arrays stay alive across the call.
struct EField2DInput {
  int nmlat = 0, nmlon = 0;
  double r0 = 0.0;  // R_E + h0 (km); ed1/ed2 divide by r0*1e-2 (to meters)
  std::span<const double>
      phim2d;  // (nmlonp1 x nmlat) row-major, column nmlonp1 = column 1
  std::span<const double> dt0dts;  // nmlat: d(theta0)/d(theta_s)
  std::span<const double> dt1dts;  // nmlat: d(theta1)/d(theta_s)
  std::span<const double> rcos0s;  // nmlat: cos(theta_0)/cos(theta_a)
};
struct EField2DOutput {
  std::vector<double> ed1, ed2, ephi, elam;  // each (nmlonp1 x nmlat)
};
[[nodiscard]] std::expected<EField2DOutput, std::string> DynamoEField2D(
    const EField2DInput& in);

// 3D electric field for pefield (differentiated directly from phim3d when istep==1).
struct EField3DInput {
  int nmlat = 0, nmlon = 0, nmlev = 0;
  std::span<const double> phim3d;  // (nmlonp1 x nmlat x nmlev) row-major
  std::span<const double> dt0dts;  // nmlat
  std::span<const double> rcos0s;  // nmlat
  // Compute only magnetic latitude rows [j_first, j_last] (1-based inclusive)
  // plus both pole rows; other rows remain 0. Used by GeographicElectricField
  // to crop to the source-row envelope of this rank's rectangle (downstream
  // mag2geo only reads envelope rows => bitwise identical); default 0/0 =
  // full domain (existing callers and unit tests unchanged).
  int j_first = 0;
  int j_last = 0;
};
struct EField3DOutput {
  std::vector<double> ephi3d, elam3d, emz3d;  // each (nmlonp1 x nmlat x nmlev)
};
[[nodiscard]] std::expected<EField3DOutput, std::string> DynamoEField3D(
    const EField3DInput& in);
[[nodiscard]] std::expected<void, std::string> DynamoEField3DInto(
    const EField3DInput& in, EField3DOutput* out);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_DYNAMO_EFIELD_H_
