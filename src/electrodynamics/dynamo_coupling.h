#ifndef TIEGCM_ELECTRODYNAMICS_DYNAMO_COUPLING_H_
#define TIEGCM_ELECTRODYNAMICS_DYNAMO_COUPLING_H_

#include <expected>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace tiegcm {

struct EsmfDynamoRoutes;

// Regridding for pefield / define_phim3d / prepare_phig3d: ESMF bilinear plus polar-ring average.
// The geographic source is a regular lon-lat grid (glon, glat, excluding periodic columns
// and poles). The magnetic grid is curvilinear and includes the periodic column. Target
// points for mag2geo are the caller-supplied model lon-lat rectangle (includes periodic
// longitude in serial runs, excludes geographic poles; the route adds +/-90 deg rows
// internally and discards them). Level packing matches dynamo_inputs: packed level 1 is
// the base interface, and model level k sits at packed level extra+k.
struct DynamoRegrid {
  std::shared_ptr<EsmfDynamoRoutes> routes;
  int nlon = 0;
  int nlat = 0;
  int nlevp1 = 0;
  int extra = 0;
  int nmlev = 0;
  int nmlon = 0;
  int nmlat = 0;
  int nmlonp1 = 0;
  int out_nlon = 0;
  int out_nlat = 0;
  // Retain coordinates used to build the route: our own bilinear map (`RegridMap`) needs
  // to slice source footprints per target row, which full-field ESMF routes do not expose
  // (doc 20 sec 6.65/6.67).
  std::vector<double> geo_lon_deg, geo_lat_deg, mag_lon_deg, mag_lat_deg;

  ~DynamoRegrid();
};

// geo_lon/geo_lat are 1D of lengths nlon and nlat. mag_lon/mag_lat include the periodic
// column, length nmlonp1*nmlat. dest_lon/dest_lat are mag2geo target points, length
// out_nlon*out_nlat, ordered as (j-1)*out_nlon+(i-1).
[[nodiscard]] std::expected<DynamoRegrid, std::string> MakeDynamoRegrid(
    int nlon, int nlat, int nlevp1, int extra, int nmlon, int nmlat,
    int out_nlon, int out_nlat, std::span<const double> geo_lon_deg,
    std::span<const double> geo_lat_deg, std::span<const double> mag_lon_deg,
    std::span<const double> mag_lat_deg, std::span<const double> dest_lon_deg,
    std::span<const double> dest_lat_deg);

// Geographic electric potential (k fastest, i=1..nlon, j=1..nlat, k=1..nlevp1) -> magnetic grid phim3d.
// Packed levels below the base interface are 0 (fgeotmp in pdynamo.F geo2mag_3d).
[[nodiscard]] std::vector<double> PotentialToMagnetic(
    const DynamoRegrid& map, std::span<const double> poten_geo);

// Target-grid rectangle to be written by a task (inclusive, out-grid coordinates:
// i=1..out_nlon, j=1..out_nlat). mag->geo regridding runs on the full field (ESMF routes
// are built for the full grid), but only each task's own rectangle is written into State,
// so for np>1 only each task's rectangle is exchanged rather than three full-domain fields.
struct DynamoRect {
  int i0 = 1, i1 = 1, j0 = 1, j1 = 1;
};

// 3D magnetic-grid field (with periodic column, k fastest, length nmlonp1*nmlat*nmlev)
// -> target rectangle on model levels. Strips the periodic column before mag2geo, then
// keeps only packed levels extra+1 .. extra+nlevp1.
//
// Intermediates are three full-domain arrays (3.9 MB magnetic grid before packing,
// 5.4 MB full target grid from mag2geo, 4.9 MB after level extraction), so allocating
// per step touches 14 MB of fresh pages -- the same overhead measured on magpres in
// doc 20 sec 6.52. Production therefore uses Into (buffers and outputs owned by caller
// and reused across steps), while the returning version is kept for unit tests and one-offs.
struct MagneticToModelScratch {
  std::vector<double> compact;  // magnetic grid with periodic column stripped
  std::vector<double> full;     // full target grid from mag2geo, nmlev levels
  std::vector<double> model;    // extracted levels extra+1 .. extra+nlevp1
};

// rect is the rectangle this task writes: for np>1 extract only this rectangle (previously
// all 16 ranks extracted the full domain and each used 1/16). Pass full-domain rect for
// np=1; output layout matches the previous version.
void MagneticToModelLevelsInto(const DynamoRegrid& map, DynamoRect rect,
                               std::span<const double> mag3d,
                               MagneticToModelScratch* scratch);

[[nodiscard]] std::vector<double> MagneticToModelLevels(
    const DynamoRegrid& map, std::span<const double> mag3d);

// pefield: mag2geo on ephi/elam/emz after DynamoEField3D.
// ex/ey/ez layout matches MagneticToModelLevels output.
struct GeographicElectric {
  std::vector<double> ex, ey, ez;
};

[[nodiscard]] std::expected<GeographicElectric, std::string>
GeographicElectricField(const DynamoRegrid& map, DynamoRect rect,
                        std::span<const double> phim3d,
                        std::span<const double> dt0dts,
                        std::span<const double> rcos0s);

// In-place variant: reuses capacity of out->{ex,ey,ez} to avoid 3 heap allocations and copies per step.
[[nodiscard]] std::expected<void, std::string> GeographicElectricFieldInto(
    const DynamoRegrid& map, DynamoRect rect, std::span<const double> phim3d,
    std::span<const double> dt0dts, std::span<const double> rcos0s,
    GeographicElectric* out);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_DYNAMO_COUPLING_H_
