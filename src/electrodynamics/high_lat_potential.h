#ifndef TIEGCM_ELECTRODYNAMICS_HIGH_LAT_POTENTIAL_H_
#define TIEGCM_ELECTRODYNAMICS_HIGH_LAT_POTENTIAL_H_

#include <array>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "mag_grid.h"
#include "weimer.h"

namespace tiegcm {

// 高纬经验电位模型的输入。日期供 Weimer 求偶极倾角；IMF/太阳风供 Weimer 定
// SCHA 系数；ctpoten 是 Heelis 的跨极电位输入（Weimer 会用派生值覆盖输出的
// ctpoten）。对应 aurora.F 的 aurora_cons 与 wei05sc.F 的 weimer05 入参。
struct HighLatInput {
  int iyear = 0;       // 4 位年
  int iday = 0;        // 年积日
  double ut_hr = 0;    // 世界时（小时）
  double by_imf = 0;   // IMF By (nT)
  double bz_imf = 0;   // IMF Bz (nT)
  double swvel = 0;    // 太阳风速 (km/s)
  double swden = 0;    // 太阳风密度 (cm^-3)
  double ctpoten = 0;  // Heelis 跨极电位 (kV)
  double power = 0;    // 半球功率 (GW)，wei05loc 用它定极光半径
};

// 输出：磁网格上的高纬电位 phihm（(nmlon+1)*nmlat 列主序，单位 V，下标 (i,j)
// 在 (j-1)*(nmlon+1)+(i-1)；末列 = 首列，经度周期）与跨极电位 ctpoten (kV)。
struct HighLatOutput {
  std::vector<double> phihm;
  double ctpoten = 0;
  // wei05loc（wei05sc.F:1415）。下标 0 = 南半球、1 = 北半球，角度为弧度。
  // Heelis 不写这些：has_weimer_oval 为假，调用方继续用 aurora_cons。
  bool has_weimer_oval = false;
  std::array<double, 2> theta0{};
  std::array<double, 2> offc{};
  std::array<double, 2> dskofc{};
  std::array<double, 2> offa{};
  std::array<double, 2> dskofa{};
  std::array<double, 2> phid{};
  std::array<double, 2> phin{};
  std::array<double, 2> rrad{};
};

// 高纬电位模型的抽象接口：heelis.F / wei05sc.F 两条路径的统一入口，由
// potential_model 选择。最终阶段两者均为纯 C++ 实现。
class HighLatPotential {
 public:
  virtual ~HighLatPotential() = default;
  // sunlon_rad：太阳偶极经度（弧度），即 Fortran 的 sunlons(1)。
  virtual HighLatOutput Compute(const MagneticGrid& grid, double sunlon_rad,
                                const HighLatInput& in) = 0;
};

// Heelis 模型：AuroraConsHeelis(ctpoten, byimf) -> HeelisPotential。
// ctpoten 直接透传（Heelis 不派生跨极电位）。
class HeelisPotentialModel : public HighLatPotential {
 public:
  HighLatOutput Compute(const MagneticGrid& grid, double sunlon_rad,
                        const HighLatInput& in) override;
};

// Weimer 2005 模型：镜像 wei05sc.F 的 weimer05 编排——分南/北半球各调一次
// SetModel(epot) + 逐点 EpotValue，kV->V，末列周期填充，weictpoten/ctpoten
// 取自各半球 phihm 的极值（含 0 基准）。
class WeimerPotentialModel : public HighLatPotential {
 public:
  explicit WeimerPotentialModel(WeimerCoeffs coeffs);
  HighLatOutput Compute(const MagneticGrid& grid, double sunlon_rad,
                        const HighLatInput& in) override;

 private:
  WeimerModel model_;
};

// advance.F 的电位开关。WEIMER / WEIMER05 调 weimer05。WEIMER01 在源码里没有
// 对应子程序，落到 else，把 phihm 清零；名字前六个字符仍是 WEIMER，所以
// 功率、Kp 和 IMF 的检查跟 WEIMER05 走。空名字按 HEELIS。
struct PotentialModelKind {
  bool heelis = false;
  bool weimer05 = false;
  bool weimer01 = false;
  bool none = false;
  // 有 amienh/amiesh 时 input 把名字改成 AMIE。电位本身在 getamie 之后用
  // tiepot 覆盖；这里只表示名字合法，不表示 phihm 已经换成了 AMIE。
  bool amie = false;

  [[nodiscard]] bool WeimerPrefix() const { return weimer05 || weimer01; }
  [[nodiscard]] bool ZeroPotential() const { return none || weimer01; }
  [[nodiscard]] bool Known() const {
    return heelis || weimer05 || weimer01 || none || amie;
  }
};

[[nodiscard]] PotentialModelKind ClassifyPotentialModel(std::string_view name);

// 按 potential_model 名字构造（"HEELIS" / "WEIMER"，大小写不敏感）。WEIMER
// 需要系数文件 wei05sc_ncfile；读取失败返回错误串。
[[nodiscard]] std::expected<std::unique_ptr<HighLatPotential>, std::string>
MakeHighLatPotential(const std::string& potential_model,
                     const std::string& wei05sc_ncfile);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_HIGH_LAT_POTENTIAL_H_
