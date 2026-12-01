#ifndef TIEGCM_ELECTRODYNAMICS_DYNAMO_PTHREED_H_
#define TIEGCM_ELECTRODYNAMICS_DYNAMO_PTHREED_H_

#include <algorithm>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "dynamo_integrals.h"

namespace tiegcm {

// `pthreed` from pdynamo (pdynamo.F:1990-2529) -- vertically interpolates the 3D
// electric field along field lines from the 2D potential `phim2d`.
// Serial/global form: on the global array, `mp_mag_jslot` (fetching required
// latitudes across subdomains) reduces to direct indexing (jslot in [1, nmlat-1],
// jslot+1 in [2, nmlat] are always in-domain), and
// `mp_magpoles`/`mp_mag_halos`/`mp_mag_periodic_f2d` reduce to direct pole/periodic
// array reads.
//
// Steps:
//   1) 2D electric field ed1/ed2/ephi/elam (calls DynamoEField2D, pthreed:2056-2196);
//   2) For each (i,j,k) (j=2..nmlat-1, i=1..nmlon), compute the footpoint magnetic
//      latitude from zpotm3d: thetam = acos(sqrt((re+zpot0)/(re+zpotk))*cos(lam_m)),
//      invert table(:,2) for theta0, locate ylatm grid row jslot and weight qslot,
//      and linearly interpolate phim2d/ed1/ed2/ephi/elam in latitude at **fixed
//      longitude** (pslot=0, islot=i) to get phim3d/ed13d/ed23d/ephi3d/elam3d;
//      then scale elam3d by fac_elam = tan(lam_m)/tan(thetam*sym);
//   3) Poles: phim3d takes the zonal mean phims/phimn; ed13d/ed23d/ephi3d take
//      2D pole values; elam3d(south) = ed2*r0m, elam3d(north) = -ed2*r0m;
//   4) emz3d = -(phim3d(k+1)-phim3d(k-1)) (k=2..nmlev-1), with top/bottom levels
//      copied from adjacent levels;
//   5) Longitudinal periodicity: column nmlonp1 = column 1.
//
// Indexing convention matches DynamoEField*: i=1..nmlonp1, j=1..nmlat (1 = south
// pole, nmlath = equator, nmlat = north pole), k=1..nmlev (1 = mlev0 reference
// base level). 2D row-major [(j-1)*nmlonp1+(i-1)];
// 3D [((j-1)*nmlonp1+(i-1))*nmlev+(k-1)].
// ESMF mag2geo_3d and geographic ex/ey/ez outputs belong to external coupling and
// are intentionally omitted.

struct PthreedInput {
  int nmlat = 0, nmlon = 0, nmlev = 0;
  double re = 0.0;             // Earth radius (same units as zpotm3d)
  double r0 = 0.0;             // R_E+h0; polar elam3d multiplied by r0*1e-2
  std::vector<double> phim2d;  // (nmlonp1 x nmlat) row-major, col nmlonp1 = col 1
  std::vector<double>
      zpotm3d;  // See zpot_window: defaults to full domain (nmlonp1 x nmlat x nmlev)
  // On the production path, zpot is delivered by `PrepareDynamoInputs` per
  // magnetic-latitude window, stored here; empty window = full-domain identity
  // (serial and unit tests).
  MagWindow zpot_window;
  std::vector<double> ylatm;   // nmlat (radians)
  std::vector<double> dt0dts;  // nmlat
  std::vector<double> dt1dts;  // nmlat
  std::vector<double> rcos0s;  // nmlat
  std::vector<double> table2;  // 91: consdyn table(:,2)
};
// `phim3d` is the only output read on the production chain. The other five 3D
// fields and four 2D electric fields are only the namesake outputs of Fortran
// `pthreed`: the serial entry `DynamoPthreed` produces all of them (for
// field-by-field comparison), while the distributed entry
// `DynamoPthreedDistributed` leaves them **empty** -- tested by `ed13d.empty()`.
struct PthreedOutput {
  std::vector<double> phim3d, ed13d, ed23d, ephi3d, elam3d,
      emz3d;                                 // Each (nmlonp1 x nmlat x nmlev)
  std::vector<double> ed1, ed2, ephi, elam;  // Each (nmlonp1 x nmlat) 2D E-field
  std::span<const double> phim3d_view;       // When non-empty, points directly to shared window to avoid full-field copy
};
[[nodiscard]] std::expected<PthreedOutput, std::string> DynamoPthreed(
    const PthreedInput& in);

// Step 2 is split across ranks by magnetic latitude; only `phim3d` is gathered
// back -- of the six 3D outputs on the production path, it is the only one with
// readers (potential written to model levels, and `DynamoEField3D` recomputes
// geographic E-field from it), so the distributed entry skips computing the
// other five fields altogether.
// Every grid point uses the same expression as the serial version and matches
// bit-for-bit; degenerates to serial when np=1.
// Uses the **chain-wide shared** band `DynamoMagBandFor` (even split over
// 1..nmlat): this step only reads same-column zpot (`jslot`/`jslot+1` index 2D
// fields held globally on each rank), so matching bands ensure the window
// delivered by `PrepareDynamoInputs` covers exactly the rows it needs.
// (Previously it split interior rows 2..nmlat-1 differently from the integrals
// band -- delivering along the integrals band caused np16 POTEN to diverge by
// 6.4% of peak.)
// When keep_electric is true, ed13d/ed23d are computed on each rank's band as in
// the serial version and gathered back along the same band as phim3d. Defaults
// to leaving them empty.
[[nodiscard]] std::expected<PthreedOutput, std::string>
DynamoPthreedDistributed(const PthreedInput& in, bool keep_electric = false);
[[nodiscard]] std::expected<void, std::string> DynamoPthreedDistributedInto(
    const PthreedInput& in, bool keep_electric, PthreedOutput* out,
    bool allow_shared_view = false);

// Entry points for the two phases above, split by magnetic-latitude row range:
// `PthreedInterior` clamps the range to 2..nmlat-1, and `PthreedFinish`
// finalizes only the rows within the range (polar rows 1/nmlat, `emz3d`,
// periodic column). `DynamoPthreedDistributed` and the bit-exactness guard
// `PthreedTest.BandsStitchIntoTheWholeDomainBitForBit` rely on this exact order.
void PthreedInterior(const PthreedInput& in, int j_begin, int j_end,
                     PthreedOutput* out);
void PthreedFinish(const PthreedInput& in, PthreedOutput* out, int j_first,
                   int j_last);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_DYNAMO_PTHREED_H_
