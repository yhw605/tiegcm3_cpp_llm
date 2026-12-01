#ifndef TIEGCM_FORCING_HELIUM_H_
#define TIEGCM_FORCING_HELIUM_H_

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace tiegcm {

// he_coefs.F90 的 init_he_coefs：读 pmn/zmn，并按文件纬度生成经纬坐标。
// FFT 的 trigs/ifax 由水平 Laplace 在使用时填写，这里不分配。
//
// pmn、zmn 用 NetCDF C 顺序，lat1 最快，与 Fortran
// pmn(nlat, 0:nlat-2, 0:nlat-1) 的列主序相同：
//   ((k * (nlat-1) + j) * nlat + i)，i=0..nlat-1，j=0..nlat-2，k=0..nlat-1。
struct HeliumCoefs {
  int nlat = 0;
  int nlon = 0;  // 2*nlat
  std::vector<double> pmn;
  std::vector<double> zmn;
  std::vector<double> glat_deg;  // -90 - res/2 + i*res，i=1..nlat，res=180/nlat
  std::vector<double> glon_deg;  // -180 + (i-1)*res，i=1..nlon
};

[[nodiscard]] std::expected<HeliumCoefs, std::string> LoadHeliumCoefs(
    const std::filesystem::path& path);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_HELIUM_H_
