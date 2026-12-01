#ifndef TIEGCM_FORCING_GSWM_H_
#define TIEGCM_FORCING_GSWM_H_

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace tiegcm {

// GSWM tidal climatology (rdgswm + mkgswm from gswm.F).
//
// File variables are Z/TN/UN/VN(time, nmonth, lat, lon) with time=24 (0–23 UT) and
// nmonth=12 (mid-month of each month: non-leap day-of-year 15,46,...,349). Converted on
// read to model units: Z m->cm, UN/VN m/s->cm/s, TN stays K.
//
// Storage follows NetCDF C order with longitude fastest:
//   ((hour*12 + month)*nlat + j)*nlon + i
// hour, month, j, i are all 0-based (hour 0 = 0 UT, month 0 = January).

struct GswmClimatology {
  int nlon = 0;
  int nlat = 0;
  std::vector<double> z, tn, un, vn;
};

// One time instant on the file grid (nlon x nlat, longitude fastest).
struct GswmSample {
  int nlon = 0;
  int nlat = 0;
  std::vector<double> z, tn, un, vn;
};

// Same time instant on the model longitude axis (nlonp4 = nlon+4, with 2 periodic points on each side).
// Index (j-1)*nlonp4+(i-1), i=1..nlonp4, j=1..nlat. File longitude k goes to model longitude k+2.
struct GswmModelField {
  int nlonp4 = 0;
  int nlat = 0;
  std::vector<double> z, tn, un, vn;
};

// When expect_nlon/expect_nlat are non-zero, they must match the file (corresponds to rdgswm's nlon/nlat check).
[[nodiscard]] std::expected<GswmClimatology, std::string> LoadGswm(
    const std::filesystem::path& path, int expect_nlon = 0,
    int expect_nlat = 0);

// Monthly + hourly interpolation from mkgswm. iday is non-leap day-of-year 1..365, hour 0..23.
// The hour after 23 UT is 0 UT of the same month (matching Fortran, without advancing to next day).
[[nodiscard]] std::expected<GswmSample, std::string> InterpolateGswm(
    const GswmClimatology& clim, int iday, int hour, int minute, int second);

// set_periodic_f2d: model longitudes 1,2 <- nlon+1,nlon+2; nlon+3,nlon+4 <- 3,4.
[[nodiscard]] GswmModelField PlaceGswmOnModelGrid(const GswmSample& sample);

[[nodiscard]] std::expected<GswmModelField, std::string> GswmOnModelGrid(
    const GswmClimatology& clim, int iday, int hour, int minute, int second);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_GSWM_H_
