#ifndef TIEGCM_COUPLING_ESMF_REGRID_H_
#define TIEGCM_COUPLING_ESMF_REGRID_H_

#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>

namespace tiegcm {

struct EsmfDynamoRoutes;
struct RegridMap;
struct RegridMap;

// Two routes from esmf.F: geo->mag and mag->geo. Bilinear, with full-circle averaging on polar rings.
// Geographic source excludes periodic longitudes and poles. Magnetic destination grid includes periodic
// columns. Magnetic source grid drops periodic columns. Geographic destination grid adds one pole row
// (-90, +90) on each side of the caller's rectangle and drops them on return.
// 3D field levels are uninterpolated extra dimensions, k-fastest, matching dynamo_inputs packing.
[[nodiscard]] std::expected<std::shared_ptr<EsmfDynamoRoutes>, std::string>
OpenEsmfDynamoRoutes(int nlon, int nlat, int nmlev, int nmlon, int nmlat,
                     int out_nlon, int out_nlat,
                     std::span<const double> geo_lon_deg,
                     std::span<const double> geo_lat_deg,
                     std::span<const double> mag_lon_deg,
                     std::span<const double> mag_lat_deg,
                     std::span<const double> dest_lon_deg,
                     std::span<const double> dest_lat_deg);

void EsmfGeoToMag(const EsmfDynamoRoutes& routes, int nlev,
                  std::span<const double> src, std::span<double> dst);

// Own geo->mag map (weights inverted from ESMF). Returns null if own map is not enabled.
// `dst_nlon` is already set to the magnetic grid row width, so `ApplyRegridRect` can compute just a range of magnetic latitude rows.
[[nodiscard]] const RegridMap* EsmfOwnGeoToMag(const EsmfDynamoRoutes& routes);
void EsmfGeoToMag2d(const EsmfDynamoRoutes& routes, std::span<const double> src,
                    std::span<double> dst);
void EsmfMagToGeo(const EsmfDynamoRoutes& routes, int nlev,
                  std::span<const double> src, std::span<double> dst);

// Regrid directly onto a geographic rectangle from a magnetic 3D field **with periodic columns**
// (((j-1)*nmlonp1+(i-1))*nmlev+(k-1), i=1..nmlonp1), returning only `nlev_out` levels starting from
// `k_first` of the source field: dst layout is ((j-j0)*(i1-i0+1)+(i-i0))*nlev_out+k. i/j are
// 1-based closed model intervals, excluding the two ±90 pole rows. Own map uses weights inverted from
// the global route and computes only destination points within the rectangle; when `TIEGCM_OWN_REGRID=0`,
// falls back to "strip periodic columns + global apply + extract levels", which is bitwise identical
// (weights for the same destination point match the tiled route, Doc 20 §6.72/§6.100).
void EsmfMagToGeoRectFromPadded(const EsmfDynamoRoutes& routes, int i0, int i1,
                                int j0, int j1, int k_first, int nlev_out,
                                std::span<const double> padded_src,
                                std::span<double> dst);
void EsmfMagToGeoRectBatchFromPadded(const EsmfDynamoRoutes& routes, int i0,
                                     int i1, int j0, int j1, int k_first,
                                     int nlev_out, int nfields,
                                     const double* const* srcs,
                                     double* const* dsts);
void EsmfMagToGeo2dBatchFromMag(const EsmfDynamoRoutes& routes, int i0, int i1,
                                int j0, int j1, int nfields,
                                const double* const* srcs, double* const* dsts);

// Weight inversion for the 2D route itself (five static 2D fields).
int EsmfExtractOwnWeights2d(const EsmfDynamoRoutes& routes, RegridMap* map);

// Temporarily toggle whether geo->mag / mag->geo (including rectangles) use the own map, returning the
// prior state. Comparison tools need ESMF's apply as reference, whereas the own map is default.
bool EsmfSetUseOwn(EsmfDynamoRoutes& routes, bool use_own);

// Invert the four bilinear weights for each destination point from the geo->mag route and fill them into
// the caller's map created by BuildBilinearMap; returns the count of succeeded points (points outside
// source latitude bounds or using pole-node rules are left unfilled). OpenEsmfDynamoRoutes does this
// itself when TIEGCM_OWN_REGRID=1; `TIEGCM_REGRID_CHECK` also uses it to compare "own map + ESMF weights" against ESMF.
int EsmfExtractOwnWeights(const EsmfDynamoRoutes& routes, RegridMap* map);

// Envelope [jlo,jhi] of magnetic-grid source rows touched by rectangle destination points (1-based, capped
// at nmlat, includes ±2 rows of padding to guard ESMF edge cells). Returns nullopt if unavailable
// (rect route creation failure or support inversion failure), in which case caller computes whole domain.
// Purpose: DynamoEField3D only computes the source rows needed by this rank's rectangle, and downstream
// mag2geo only reads the envelope rows => bitwise identical values with zero new communication.
[[nodiscard]] std::optional<std::pair<int, int>> EsmfMagToGeoRectSourceRows(
    EsmfDynamoRoutes& routes, int i0, int i1, int j0, int j1);
// **Destination-side rectangular tiling** for mag->geo. The global route is pure waste for np>1: every
// rank computes mag->geo for the whole globe and keeps only its rectangle (all ranks already pay, so
// splitting strictly wins — see Doc 20 §6.72 for the counterexample where spreading 3 owners' work over
// 16 ranks was slower because the source-side transpose is what is expensive).
// The rectangle uses a destination grid **without periodic dimensions**: a longitude segment is not a full
// circle, and declaring it periodic makes ESMF treat the last column as a copy of the first (nonexistent
// point). Weights for the same destination point depend only on its coordinates and the source grid, so
// values are bitwise invariant (verified bitwise across 37 secondary history variables on np16 2-step in
// §6.72). Routes are cached per rectangle, so repeated Open on the same rectangle is idempotent; i/j are
// 1-based closed model intervals, excluding the two ±90 pole rows.
[[nodiscard]] std::expected<void, std::string> OpenMagToGeoRect(
    EsmfDynamoRoutes& routes, int i0, int i1, int j0, int j1);
// dst layout matches the "before level extraction" layout of EsmfMagToGeo: [(j-j0)*(i1-i0+1)+(i-i0)]*nlev+k.
// Throws if the rectangle was not opened — that is a caller programming error, not a runtime condition.
void EsmfMagToGeoRect(const EsmfDynamoRoutes& routes, int i0, int i1, int j0,
                      int j1, int nlev, std::span<const double> src,
                      std::span<double> dst);

}  // namespace tiegcm

#endif  // TIEGCM_COUPLING_ESMF_REGRID_H_
