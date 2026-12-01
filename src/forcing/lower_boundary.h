#ifndef TIEGCM_FORCING_LOWER_BOUNDARY_H_
#define TIEGCM_FORCING_LOWER_BOUNDARY_H_

#include <cmath>
#include <expected>
#include <string>
#include <vector>

#include "gswm.h"

namespace tiegcm {

// cons.F 的下边界背景：tbound = 181 K，u = v = 0，
// zbound = 136.291/sqrt(2)*1e5 cm。一天算例不打开背景场、SABER、TIDI、CTMT，
// tuvz_lbc 把四份 GSWM 扰动加到这份背景上。GSWM 文件存在时不走 Hough 模态。

inline constexpr double kLowerBoundaryTemperature = 181.0;

[[nodiscard]] inline double LowerBoundaryGeopotential() {
  return 136.291 / std::sqrt(2.0) * 1.0e5;
}

// 模式网格上的 T/U/V/Z 下边界，单位 K、cm/s、cm。下标同 GswmModelField。
struct LowerBoundary {
  int nlonp4 = 0;
  int nlat = 0;
  std::vector<double> tn, un, vn, z;
};

// 背景加上每一份潮汐。tides 为空时只返回背景。
[[nodiscard]] std::expected<LowerBoundary, std::string> AssembleLowerBoundary(
    int nlonp4, int nlat, const std::vector<GswmModelField>& tides);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_LOWER_BOUNDARY_H_
