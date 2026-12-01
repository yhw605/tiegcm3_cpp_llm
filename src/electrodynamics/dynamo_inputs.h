#ifndef TIEGCM_ELECTRODYNAMICS_DYNAMO_INPUTS_H_
#define TIEGCM_ELECTRODYNAMICS_DYNAMO_INPUTS_H_

#include <expected>
#include <span>
#include <string>
#include <vector>

#include "dynamo_coupling.h"
#include "dynamo_integrals.h"

namespace tiegcm {

// Gather neutral winds, conductivities, and heights on the geographic grid into
// the magnetic-grid inputs required by RunPdynamo.
// Corresponds to dynamo_inputs (pdynamo.F:310-756) plus calc_adotv (758-859).
// Regridding uses ESMF routes in DynamoRegrid. Serial full-domain: the magnetic
// equator is simply row j=(nmlat+1)/2, without mp_mageq.
//
// Geographic fields are interior points i=1..nlon, j=1..nlat, k=1..nlevp1 with k
// fastest. Heights and winds are in cm and cm/s. On the magnetic grid, zpot is
// converted to km and clamped to >= 90 km; zpot_raw_km keeps the unclamped
// copy for pthreed.

struct DynamoGeoColumns {
  int nlon = 0;
  int nlat = 0;
  int nlevp1 = 0;
  int nmlev_diff = 0;
  std::span<const double> un, vn, wn, z, ped, hall, je1, je2;
  // Apex basis on geographic interior points. dvec component order matches
  // MagneticGeometry::DvecIdx, except longitude stops at nlon (excluding periodic
  // columns). be3arr is in nT.
  std::span<const double> dvec, dddarr, be3arr, alatm, zb, bmod;
  std::span<const double> ylatm, rcos0s, dt1dts;
  bool current_pg = false;
};

// Seven dynamic 3D fields are partitioned across ranks for geo->mag regridding
// (f = 0 ped, 1 hall, 2 adotv1, 3 adotv2, 4 je1, 5 je2, 6 z; owner = f % size,
// all 0 when np=1). However, their **inputs** depend on more than just themselves:
// adotv1/adotv2 need un/vn/wn and z, and ped/hall also need z. Thus "who needs
// which geographic field" is a fixed table; the driver's gather (which decides who
// receives each field) and PrepareDynamoInputs (which decides which source arrays
// to build) must share the exact same rule, or a rank may need a field it never
// received.
struct DynamoGeoNeeds {
  std::vector<int> z_roots;     // Ranks that need geopotential height z
  std::vector<int> vel_roots;   // Ranks that need un/vn/wn
  std::vector<int> ped_roots;   // Ranks that need ped
  std::vector<int> hall_roots;  // Ranks that need hall
  // Pressure-gradient current is computed in the driver (not among those seven
  // fields), yet it still has only its owner as consumer: consolidating it into
  // this table keeps `PressureCurrent` and `PrepareDynamoInputs` aligned.
  std::vector<int> je1_roots;
  std::vector<int> je2_roots;
  [[nodiscard]] static bool Contains(const std::vector<int>& v, int rank) {
    for (const int r : v) {
      if (r == rank) {
        return true;
      }
    }
    return false;
  }
};

[[nodiscard]] DynamoGeoNeeds DynamoGeoNeedsSchedule(int size);

struct DynamoPrepared {
  DynamoIntegralInput integrals;
  std::vector<double> zpot_raw_km;
};

[[nodiscard]] std::expected<DynamoPrepared, std::string> PrepareDynamoInputs(
    const DynamoGeoColumns& geo, const DynamoRegrid& routes);

// Intra-node shared-memory window with ten contiguous segments: ped, hall, z,
// un, vn, wn, je1, je2, adotv1, adotv2, each of size `n_one = nlat*nlon*nmlev`.
// Returns false if ranks are not on the same node (or allocation fails), in which
// case callers fall back to the regular full-field gather. The window is reused
// across steps by size.
[[nodiscard]] bool DynamoSharedBase(std::size_t n_one, double** ten);

// Before calling, each rank has written its subdomain's model levels into the
// first six segments (level k above extra); when current is enabled, the two
// roots have written je1/je2 model levels into the 6th and 7th segments.
// Internally extrapolates along latitude rings, computes adotv, and regrids only
// this rank's magnetic latitude band.
[[nodiscard]] std::expected<DynamoPrepared, std::string>
PrepareDynamoInputsShared(const DynamoGeoColumns& geo,
                          const DynamoRegrid& routes, double* const* fields);
[[nodiscard]] std::expected<void, std::string> PrepareDynamoInputsSharedInto(
    const DynamoGeoColumns& geo, const DynamoRegrid& routes,
    double* const* fields, DynamoPrepared* out);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_DYNAMO_INPUTS_H_
