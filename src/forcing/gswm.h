#ifndef TIEGCM_FORCING_GSWM_H_
#define TIEGCM_FORCING_GSWM_H_

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace tiegcm {

// GSWM 潮汐气候态（gswm.F 的 rdgswm + mkgswm）。
//
// 文件变量是 Z/TN/UN/VN(time, nmonth, lat, lon)，time=24（0–23 UT），
// nmonth=12（各月月中：非闰年积日 15,46,...,349）。读入后换成模式单位：
// Z 米→厘米，UN/VN 米/秒→厘米/秒，TN 保持 K。
//
// 存储与 NetCDF C 顺序一致，经度最快：
//   ((hour*12 + month)*nlat + j)*nlon + i
// hour、month、j、i 都从 0 起（hour 0 = 0 UT，month 0 = 1 月）。

struct GswmClimatology {
  int nlon = 0;
  int nlat = 0;
  std::vector<double> z, tn, un, vn;
};

// 文件网格上的一个时刻（nlon×nlat，经度最快）。
struct GswmSample {
  int nlon = 0;
  int nlat = 0;
  std::vector<double> z, tn, un, vn;
};

// 模式经度轴（nlonp4 = nlon+4，含两侧各 2 个周期点）上的同一时刻。
// 下标 (j-1)*nlonp4+(i-1)，i=1..nlonp4、j=1..nlat。文件经度 k 放在模式经度
// k+2。
struct GswmModelField {
  int nlonp4 = 0;
  int nlat = 0;
  std::vector<double> z, tn, un, vn;
};

// expect_nlon/expect_nlat 非 0 时必须与文件一致（对应 rdgswm 对 nlon/nlat
// 的检查）。
[[nodiscard]] std::expected<GswmClimatology, std::string> LoadGswm(
    const std::filesystem::path& path, int expect_nlon = 0,
    int expect_nlat = 0);

// mkgswm 的月插值 + 小时插值。iday 为非闰年积日 1..365，hour 0..23。
// 23 UT 的下一小时是同月的 0 UT（与 Fortran 一样，不进到下一天）。
[[nodiscard]] std::expected<GswmSample, std::string> InterpolateGswm(
    const GswmClimatology& clim, int iday, int hour, int minute, int second);

// set_periodic_f2d：模式经度 1,2 ← nlon+1,nlon+2，nlon+3,nlon+4 ← 3,4。
[[nodiscard]] GswmModelField PlaceGswmOnModelGrid(const GswmSample& sample);

[[nodiscard]] std::expected<GswmModelField, std::string> GswmOnModelGrid(
    const GswmClimatology& clim, int iday, int hour, int minute, int second);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_GSWM_H_
