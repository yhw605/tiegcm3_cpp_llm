#ifndef TIEGCM_FORCING_HELIUM_H_
#define TIEGCM_FORCING_HELIUM_H_

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace tiegcm {

// init_he_coefs from he_coefs.F90: reads pmn/zmn and generates lat/lon
// coordinates from the file's latitude count. FFT trigs/ifax are populated on
// demand by horizontal Laplace and are not allocated here.
//
// pmn and zmn use NetCDF C order with lat1 fastest, matching Fortran
// column-major pmn(nlat, 0:nlat-2, 0:nlat-1):
//   ((k * (nlat-1) + j) * nlat + i), i=0..nlat-1, j=0..nlat-2, k=0..nlat-1.
struct HeliumCoefs {
  int nlat = 0;
  int nlon = 0;  // 2*nlat
  std::vector<double> pmn;
  std::vector<double> zmn;
  std::vector<double> glat_deg;  // -90 - res/2 + i*res, i=1..nlat, res=180/nlat
  std::vector<double> glon_deg;  // -180 + (i-1)*res, i=1..nlon
};

[[nodiscard]] std::expected<HeliumCoefs, std::string> LoadHeliumCoefs(
    const std::filesystem::path& path);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_HELIUM_H_
