#ifndef TIEGCM_ELECTRODYNAMICS_REGRID_H_
#define TIEGCM_ELECTRODYNAMICS_REGRID_H_

#include <array>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace tiegcm {

// Pure C++ spherical bilinear regridding (geo->mag and mag->geo) with
// polar-ring averaging.
//
// Coordinates are in degrees. 2D coordinates are ordered (j-1)*nlon+(i-1), j
// south-to-north, i west-to-east. Regular lon-lat sources use index formulas +
// 3D spherical surface parameterization; curvilinear sources (geographic coords
// of the magnetic grid) use a spatial bucket index and 3D tangent-plane Newton
// search for spherical bilinear parameters. When a destination point falls
// outside a regular source latitude range, a degenerate "pole node" at +/-90
// deg (weighted to the outermost latitude ring average) supplies the surface
// blend parameter ring_w.
struct RegridMap {
  int src_nlon = 0;
  int src_nlat = 0;
  int n_dst = 0;
  // Per destination point: pole_row >= 0 means the point is outside the source
  // latitude range, taking ring_w[d] times the source latitude ring average plus
  // (1-ring_w[d]) times the value clamped to that circle and interpolated in
  // longitude; otherwise only i0/j0 (0-based) and fx/fy are used. East/north
  // neighbors wrap periodically in longitude.
  std::vector<int> pole_row;
  std::vector<int> i0, j0;
  std::vector<double> fx, fy;
  std::vector<double> ring_w;
  // Row stride when destination points are row-packed (global map = out_nlon).
  // 0 indicates only ApplyRegrid is used.
  int dst_nlon = 0;
};

// src_lon/src_lat have length src_nlon*src_nlat. dst is also ordered by point, length n_dst.
[[nodiscard]] RegridMap BuildBilinearMap(int src_nlon, int src_nlat,
                                         std::span<const double> src_lon_deg,
                                         std::span<const double> src_lat_deg,
                                         std::span<const double> dst_lon_deg,
                                         std::span<const double> dst_lat_deg);

// Regrid only a rectangle on the global map (`ApplyRegridRect`): destination
// points are specified by 1-based inclusive model i/j ranges with row stride
// `map.dst_nlon`; the source array may carry periodic columns (`src_stride` >
// src_nlon, e.g., nmlonp1 on the magnetic grid), and only `nlev_out` levels
// starting at `k_first` are extracted -- destination layout is
// ((j-j_first)*(i_last-i_first+1)+(i-i_first))*nlev_out+k. Weights at a given
// destination point match the full-domain apply (doc 20, sec 6.72), saving
// both full-domain apply and the two-pass "full-field + extract-levels" copy.
void ApplyRegridRect(const RegridMap& map, int src_stride, int src_nlev,
                     int k_first, int nlev_out, int i_first, int i_last,
                     int j_first, int j_last, std::span<const double> src,
                     std::span<double> dst);
void ApplyRegridRectBatch(const RegridMap& map, int src_stride, int src_nlev,
                          int k_first, int nlev_out, int i_first, int i_last,
                          int j_first, int j_last, int nfields,
                          const double* const* srcs, double* const* dsts);

// Horizontal points of src match the map, with level k fastest:
// ((j-1)*nlon+(i-1))*nlev+(k-1). nlev=1 is 2D. dst has the same layout with map.n_dst points.
void ApplyRegrid(const RegridMap& map, int nlev, std::span<const double> src,
                 std::span<double> dst);

// Pure C++ dynamo coupling routes (geographic <-> magnetic, bilinear with
// spherical surface parameters and polar-ring averaging).
struct DynamoRoutes {
  int nlon = 0;
  int nlat = 0;
  int nmlev = 0;
  int nmlon = 0;
  int nmlat = 0;
  int nmlonp1 = 0;
  int out_nlon = 0;
  int out_nlat = 0;
  RegridMap geo2mag;
  RegridMap mag2geo;
};

[[nodiscard]] std::expected<std::shared_ptr<DynamoRoutes>, std::string>
OpenDynamoRoutes(int nlon, int nlat, int nmlev, int nmlon, int nmlat,
                 int out_nlon, int out_nlat,
                 std::span<const double> geo_lon_deg,
                 std::span<const double> geo_lat_deg,
                 std::span<const double> mag_lon_deg,
                 std::span<const double> mag_lat_deg,
                 std::span<const double> dest_lon_deg,
                 std::span<const double> dest_lat_deg);

[[nodiscard]] const RegridMap* OwnGeoToMag(const DynamoRoutes& routes);

void GeoToMag(const DynamoRoutes& routes, int nlev, std::span<const double> src,
              std::span<double> dst);
void GeoToMag2d(const DynamoRoutes& routes, std::span<const double> src,
                std::span<double> dst);
void MagToGeo(const DynamoRoutes& routes, int nlev, std::span<const double> src,
              std::span<double> dst);

// Geographic destination rectangle variants from a magnetic 3D field with
// periodic columns (((j-1)*nmlonp1+(i-1))*nmlev+(k-1)), extracting nlev_out
// levels starting at k_first. i0..i1 / j0..j1 are 1-based inclusive indices.
void MagToGeoRectFromPadded(const DynamoRoutes& routes, int i0, int i1, int j0,
                            int j1, int k_first, int nlev_out,
                            std::span<const double> padded_src,
                            std::span<double> dst);
void MagToGeoRectBatchFromPadded(const DynamoRoutes& routes, int i0, int i1,
                                 int j0, int j1, int k_first, int nlev_out,
                                 int nfields, const double* const* srcs,
                                 double* const* dsts);
void MagToGeo2dBatchFromMag(const DynamoRoutes& routes, int i0, int i1, int j0,
                            int j1, int nfields, const double* const* srcs,
                            double* const* dsts);
void MagToGeoRect(const DynamoRoutes& routes, int i0, int i1, int j0, int j1,
                  int nlev, std::span<const double> src, std::span<double> dst);

// Envelope [jlo, jhi] (1-based, padded by +-2 rows) of magnetic source rows
// touched by destination rectangle (i0..i1, j0..j1).
[[nodiscard]] std::optional<std::pair<int, int>> MagToGeoRectSourceRows(
    const DynamoRoutes& routes, int i0, int i1, int j0, int j1);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_REGRID_H_
