#ifndef TIEGCM_FORCING_CLIMATOLOGY_H_
#define TIEGCM_FORCING_CLIMATOLOGY_H_

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

#include "gswm.h"
#include "lower_boundary.h"
#include "model_time.h"

namespace tiegcm {

// saber_tidi.F 的 read_saber / interp_saber。
//
// 文件在模式经纬网格上。年分数 yfrac = year + (day-1 + hour/24) / ndays，
// ndays 在 year%4==0 时为 366，否则 365（文件里的写法，不是公历）。
// 只保留包住 [start, stop] 的那一段。插值用 finterp1：分子分母都是
// (frac1-frac0)，所以结果恒为右端样本，不是线性插值。
struct SaberSeries {
  int nlon = 0;
  int nlat = 0;
  std::vector<double> yfrac;
  std::vector<double> temperature;
  std::vector<double> height;

  [[nodiscard]] static std::expected<SaberSeries, std::string> Load(
      const std::filesystem::path& path, int expect_nlon, int expect_nlat,
      int year, ModelTime start, ModelTime stop);

  // 放到模式经度轴（含周期点）。未使用的风分量为 0。
  [[nodiscard]] std::expected<GswmModelField, std::string> At(
      int year, ModelTime time) const;
};

// read_tidi / interp_tidi。U、V 的单位以 m/s 开头时乘 100 换成 cm/s。
// U 里的缺测只警告（Fortran 把 shutdown 注释掉了）；V 的缺测拒绝。
struct TidiSeries {
  int nlon = 0;
  int nlat = 0;
  std::vector<double> yfrac;
  std::vector<double> zonal;
  std::vector<double> meridional;

  [[nodiscard]] static std::expected<TidiSeries, std::string> Load(
      const std::filesystem::path& path, int expect_nlon, int expect_nlat,
      int year, ModelTime start, ModelTime stop);

  [[nodiscard]] std::expected<GswmModelField, std::string> At(
      int year, ModelTime time) const;
};

// 把一份扰动加上下边界。SABER 的风、TIDI 的温度和位势是 0，加上去不改变背景。
[[nodiscard]] std::expected<void, std::string> AddLowerBoundary(
    const GswmModelField& field, LowerBoundary* boundary);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_CLIMATOLOGY_H_
