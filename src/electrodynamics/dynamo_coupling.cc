#include "dynamo_coupling.h"

#include <mpi.h>

#include <stdexcept>

#include "dynamo_efield.h"
#include "esmf_regrid.h"
#include "local_comm.h"
#include "phase_timing.h"

namespace tiegcm {

// Phases of GeographicElectricField (TIEGCM_PHASE_TIMING=1): parameter packing,
// DynamoEField3D on the magnetic grid (currently duplicated across full domain),
// and three mag->geo regrids (already partitioned by rank + Allgatherv).
PhaseProbe g_electric_probe("electric3d",
                            {"pack", "efield3d", "mag2geo", "move"});

DynamoRegrid::~DynamoRegrid() = default;

std::expected<DynamoRegrid, std::string> MakeDynamoRegrid(
    const int nlon, const int nlat, const int nlevp1, const int extra,
    const int nmlon, const int nmlat, const int out_nlon, const int out_nlat,
    const std::span<const double> geo_lon_deg,
    const std::span<const double> geo_lat_deg,
    const std::span<const double> mag_lon_deg,
    const std::span<const double> mag_lat_deg,
    const std::span<const double> dest_lon_deg,
    const std::span<const double> dest_lat_deg) {
  if (nlon < 2 || nlat < 2 || nlevp1 < 2 || extra < 0 || nmlon < 2 ||
      nmlat < 2 || out_nlon < 2 || out_nlat < 2) {
    return std::unexpected("MakeDynamoRegrid: 网格尺寸不符");
  }
  const int nmlonp1 = nmlon + 1;
  const std::size_t nmag =
      static_cast<std::size_t>(nmlonp1) * static_cast<std::size_t>(nmlat);
  const std::size_t nout =
      static_cast<std::size_t>(out_nlon) * static_cast<std::size_t>(out_nlat);
  if (geo_lon_deg.size() != static_cast<std::size_t>(nlon) ||
      geo_lat_deg.size() != static_cast<std::size_t>(nlat) ||
      mag_lon_deg.size() != nmag || mag_lat_deg.size() != nmag ||
      dest_lon_deg.size() != nout || dest_lat_deg.size() != nout) {
    return std::unexpected("MakeDynamoRegrid: 坐标长度不符");
  }
  DynamoRegrid map;
  map.nlon = nlon;
  map.nlat = nlat;
  map.nlevp1 = nlevp1;
  map.extra = extra;
  map.nmlev = nlevp1 + extra;
  map.nmlon = nmlon;
  map.nmlat = nmlat;
  map.nmlonp1 = nmlonp1;
  map.out_nlon = out_nlon;
  map.out_nlat = out_nlat;
  map.geo_lon_deg.assign(geo_lon_deg.begin(), geo_lon_deg.end());
  map.geo_lat_deg.assign(geo_lat_deg.begin(), geo_lat_deg.end());
  map.mag_lon_deg.assign(mag_lon_deg.begin(), mag_lon_deg.end());
  map.mag_lat_deg.assign(mag_lat_deg.begin(), mag_lat_deg.end());
  auto routes = OpenEsmfDynamoRoutes(
      nlon, nlat, map.nmlev, nmlon, nmlat, out_nlon, out_nlat, geo_lon_deg,
      geo_lat_deg, mag_lon_deg, mag_lat_deg, dest_lon_deg, dest_lat_deg);
  if (!routes) {
    return std::unexpected(routes.error());
  }
  map.routes = std::move(*routes);
  return map;
}

std::vector<double> PotentialToMagnetic(
    const DynamoRegrid& map, const std::span<const double> poten_geo) {
  const int nlev = map.nlevp1;
  const int extra = map.extra;
  const int nmlev = map.nmlev;
  const std::size_t nhor =
      static_cast<std::size_t>(map.nlon) * static_cast<std::size_t>(map.nlat);
  std::vector<double> packed(nhor * static_cast<std::size_t>(nmlev), 0.0);
  for (std::size_t h = 0; h < nhor; ++h) {
    for (int k = 1; k <= nlev; ++k) {
      packed[h * nmlev + (extra + k - 1)] =
          poten_geo[h * static_cast<std::size_t>(nlev) + (k - 1)];
    }
  }
  std::vector<double> phim(static_cast<std::size_t>(map.nmlonp1) *
                           static_cast<std::size_t>(map.nmlat) * nmlev);
  EsmfGeoToMag(*map.routes, nmlev, packed, phim);
  return phim;
}

void MagneticToModelLevelsInto(const DynamoRegrid& map, const DynamoRect rect,
                               const std::span<const double> mag3d,
                               MagneticToModelScratch* scratch) {
  const int ni = rect.i1 - rect.i0 + 1;
  const int nj = rect.j1 - rect.j0 + 1;
  const int nlev = map.nlevp1;
  std::vector<double>& model = scratch->model;
  model.resize(static_cast<std::size_t>(ni) * nj * nlev);
  // Read the padded magnetic 3D field (with periodic column) directly, evaluate only
  // this rectangle's destination points, and extract only the needed levels:
  // avoids three passes of stripping the periodic column + full-domain apply + level slicing (doc 20 §6.100).
  EsmfMagToGeoRectFromPadded(*map.routes, rect.i0, rect.i1, rect.j0, rect.j1,
                             map.extra, nlev, mag3d, model);
}

std::vector<double> MagneticToModelLevels(const DynamoRegrid& map,
                                          const std::span<const double> mag3d) {
  MagneticToModelScratch scratch;
  MagneticToModelLevelsInto(map, DynamoRect{1, map.out_nlon, 1, map.out_nlat},
                            mag3d, &scratch);
  return scratch.model;
}

namespace {

// Each of the three magnetic 3D fields runs mag->geo regridding for **its own rectangle only**.
}  // namespace

std::expected<void, std::string> GeographicElectricFieldInto(
    const DynamoRegrid& map, const DynamoRect rect,
    const std::span<const double> phim3d, const std::span<const double> dt0dts,
    const std::span<const double> rcos0s, GeographicElectric* out) {
  if (out == nullptr) {
    return std::unexpected("GeographicElectricFieldInto: out 为空");
  }
  g_electric_probe.Restart();
  EField3DInput in;
  in.nmlat = map.nmlat;
  in.nmlon = map.nmlon;
  in.nmlev = map.nmlev;
  in.phim3d = phim3d;
  in.dt0dts = dt0dts;
  in.rcos0s = rcos0s;
  // Compute only the source row envelope needed by this rank's rectangle (fall back
  // to full domain if unavailable). Downstream mag2geo only reads envelope rows
  // => bit-identical, zero extra communication. DynamoRect uses geographic destination
  // indices (1-based, excluding polar rows).
  if (auto rows = EsmfMagToGeoRectSourceRows(*map.routes, rect.i0, rect.i1,
                                             rect.j0, rect.j1);
      rows.has_value()) {
    in.j_first = rows->first;
    in.j_last = rows->second;
  }
  g_electric_probe.Mark(0);
  static thread_local EField3DOutput electric_scratch;
  auto ok = DynamoEField3DInto(in, &electric_scratch);
  g_electric_probe.Mark(1);
  if (!ok) {
    return std::unexpected(ok.error());
  }
  const int ni = rect.i1 - rect.i0 + 1;
  const int nj = rect.j1 - rect.j0 + 1;
  const int nlev = map.nlevp1;
  const std::size_t n = static_cast<std::size_t>(ni) * nj * nlev;
  out->ex.resize(n);
  out->ey.resize(n);
  out->ez.resize(n);
  const double* srcs[3] = {electric_scratch.ephi3d.data(),
                           electric_scratch.elam3d.data(),
                           electric_scratch.emz3d.data()};
  double* dsts[3] = {out->ex.data(), out->ey.data(), out->ez.data()};
  EsmfMagToGeoRectBatchFromPadded(*map.routes, rect.i0, rect.i1, rect.j0,
                                  rect.j1, map.extra, nlev, 3, srcs, dsts);
  g_electric_probe.Mark(2);
  g_electric_probe.Mark(3);
  g_electric_probe.Finish();
  return {};
}

std::expected<GeographicElectric, std::string> GeographicElectricField(
    const DynamoRegrid& map, const DynamoRect rect,
    const std::span<const double> phim3d, const std::span<const double> dt0dts,
    const std::span<const double> rcos0s) {
  GeographicElectric out;
  if (auto ok =
          GeographicElectricFieldInto(map, rect, phim3d, dt0dts, rcos0s, &out);
      !ok) {
    return std::unexpected(ok.error());
  }
  return out;
}

}  // namespace tiegcm
