// 测试共享的 magdyn 一次性装配，对应 Fortran 的 tgcm.F:91 apxparm 加
// tgcm.F:125 magdyn。AdvanceDynamics 现在离不开它（lamdas 已经接线，
// DynamicsStepConfig::magnetic 为空就拒绝执行），所以每个走完整动力学步的测试
// 都要先装配一份。apxparm 在 72x144 的磁网格上要 ~0.9 秒。
#ifndef TIEGCM_TESTS_MAG_SETUP_H_
#define TIEGCM_TESTS_MAG_SETUP_H_

#include <expected>
#include <string>

#include "apex.h"
#include "grid.h"
#include "mag_geometry.h"
#include "mag_grid.h"
#include "magfield.h"

namespace tiegcm::testing {

// 一天算例的 magdyn 派生磁场。date 是年+小数年，与 Fortran 的
// start_year+start_day/366 同口径（起始 2002 年第 81 天）。
// dynamo=0：E=0 降级配置不算发电机，而 lamdas 用的那批派生量与 consdyn 的
// 开关无关。
inline std::expected<tiegcm::MagFieldDerived, std::string> OneDayMagField(
    const tiegcm::Grid& grid, const double date = 2002.0 + 81.0 / 366.0) {
  tiegcm::ApexFortranBackend apex;
  const tiegcm::MagneticGrid mgrid = tiegcm::MagneticGrid::FromGrid(grid);
  auto geom =
      tiegcm::SetupMagneticGeometry(date, grid, mgrid, apex, /*dynamo=*/0);
  if (!geom) {
    return std::unexpected(geom.error());
  }
  return tiegcm::DeriveMagField(*geom);
}

// 同上，但按进程缓存：np=16 下每个 rank 都要跑一次，一个二进制里几个用例共用
// 一份才不拖慢整套。缓存只在第一次调用时装配，之后的 grid 与 date 参数都被
// 忽略——测试都用一天算例的那一套，这一点由调用方保证。
inline const std::expected<tiegcm::MagFieldDerived, std::string>&
CachedMagField(const tiegcm::Grid& grid, const double date) {
  static const std::expected<tiegcm::MagFieldDerived, std::string> cached =
      OneDayMagField(grid, date);
  return cached;
}

}  // namespace tiegcm::testing

#endif  // TIEGCM_TESTS_MAG_SETUP_H_
