#ifndef TIEGCM_ELECTRODYNAMICS_APEX_H_
#define TIEGCM_ELECTRODYNAMICS_APEX_H_

#include <array>
#include <cmath>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>

#include "igrf.h"

namespace tiegcm {

// 一个地理格点上的 modified-apex 与磁场量（apex_mall 输出的子集）。
// 磁场单位 nT，角度单位度，与 Fortran getapex.F/apxparm 一致。
struct ApexPoint {
  double bmag = 0;              // 磁场强度 (nT)
  std::array<double, 3> b{};    // (east, north, up) nT
  double si = 0;                // sin(倾角)
  double sim = 0;               // sin(I_m)
  double alon = 0;              // apex 经度 = 准偶极经度 (deg)
  double xlatm = 0;             // modified apex 纬度 (deg)
  double xlatqd = 0;            // 准偶极纬度 (deg)
  double d = 0;                 // Richmond 的 D
  double be3 = 0;               // B_e3 = bmag/D (nT)
  double f = 0;                 // quasi-dipole 的 F
  std::array<double, 3> d1{}, d2{}, e1{}, e2{};  // 基向量分量
  std::array<double, 2> f1{}, f2{};              // (east, north) 基向量
};

// 地磁偶极北极。colat 地心余纬(度)，elon 东经(度)，vp 偶极电位幅值(T.m)。
struct DipolePole {
  double colat = 0;
  double elon = 0;
  double vp = 0;
};

// 太阳位置（对应 magfield.F 的 sunloc_apex）。角度单位度。
struct SunLocation {
  double subsol_lat_deg = 0;  // 日下点地理纬度
  double subsol_lon_deg = 0;  // 日下点地理经度 (-180..180)
  double dipole_lon_deg = 0;  // 太阳的地磁偶极经度 (-180..180)
};

// 准偶极 -> 测地反变换的结果。角度单位度。ier 为 0 表示成功。
struct GeoPoint {
  double gdlat_deg = 0;
  double gdlon_deg = 0;
  int ier = 0;
};

// apex 后端接口。最终阶段用 C++ 实现替换 Fortran 后端，调用方保持不变。
class ApexBackend {
 public:
  virtual ~ApexBackend() = default;

  // 用日期(年+小数)与地理网格初始化磁场系数与插值数组。
  // gplat/gplon 单位度，gpalt 单位 km。返回 ier，0 为成功。
  virtual int Setup(double date, std::span<const double> gplat_deg,
                    std::span<const double> gplon_deg,
                    std::span<const double> gpalt_km) = 0;

  // 单点 modified-apex 量。glat/glon 度，alt/hr km。ier 若非空写回状态。
  virtual ApexPoint Mall(double glat_deg, double glon_deg, double alt_km,
                         double hr_km, int* ier) = 0;

  // 该日期的地磁偶极北极。
  virtual DipolePole Pole(double date) = 0;

  // 给定世界时（year、day、当天秒数），求日下点与太阳的地磁偶极经度。
  virtual SunLocation Sunloc(int year, int day, double secs) = 0;

  // 准偶极 (qdlat,qdlon) -> 测地 (gdlat,gdlon)，apex_mall 的反变换。
  // 需先调 Setup（依赖 apex_mka 建的插值数组）。alt 单位 km。
  virtual GeoPoint Q2g(double qdlat_deg, double qdlon_deg, double alt_km) = 0;
};

// 过渡后端：调用 cpp/fortran/apex_bind.F90 里的 bind(C) 包装。
// 磁场系数默认来自仓库内 pin 的官方 IGRF 系数文件（DefaultIgrfCoeffsPath()），
// 由 C++ 算好 gb/gv 再注入 apex 模块；UseApexBuiltinTable() 可退回 apex.F90 里
// 写死的那张表（与 Fortran 逐位对照、复现旧算例时用）。
class ApexFortranBackend final : public ApexBackend {
 public:
  // 用指定系数表：Setup(date) 先按 date 算出 gb/gv 交给 Fortran 模块，之后模块内
  // 所有 cofrm 调用（含 apex_mall/apex_q2g）都用这份系数，不再查 apex.F90 写死的
  // 表，也不再受它 1900..2035 的区间限制。
  // Pole/Sunloc 复用最近一次 Setup 注入的系数——原版 Fortran 会在每次 sunloc 里
  // 用当前日期重跑 cofrm，一天内的漂移远小于 IGRF 五年插值本身的精度。
  void UseIgrfTable(IgrfTable table);
  // 等价于 IgrfTable::Load(file) + UseIgrfTable，成功返回世代名（写运行日志用）。
  // 配置项 magnetic.igrf_coeffs 走这里；不配则用 DefaultIgrfCoeffsPath()。
  [[nodiscard]] std::expected<std::string, std::string> UseIgrfFile(
      const std::filesystem::path& file);
  // 改用 apex.F90 写死的系数表（Fortran 原版行为）。
  void UseApexBuiltinTable();

  // 最近一次 Setup/注入的提示：越界外推说明，或 date 不在系数覆盖范围内的原因。
  [[nodiscard]] const std::string& note() const { return note_; }

  int Setup(double date, std::span<const double> gplat_deg,
            std::span<const double> gplon_deg,
            std::span<const double> gpalt_km) override;
  ApexPoint Mall(double glat_deg, double glon_deg, double alt_km, double hr_km,
                 int* ier) override;
  DipolePole Pole(double date) override;
  SunLocation Sunloc(int year, int day, double secs) override;
  GeoPoint Q2g(double qdlat_deg, double qdlon_deg, double alt_km) override;

 private:
  bool use_apex_builtin_ = false;
  std::optional<IgrfTable> igrf_;
  std::string note_;
};

// 生产后端：纯 C++ 实现（apex_math.cc），不链接任何 Fortran。
// 系数只支持 IgrfTable（显式文件或仓库 pin 默认）；UseApexBuiltinTable()
// 保留接口对称，调之后 Setup 直接失败并在 note() 里说明（写死表在 Fortran
// 侧，C++ 复刻它不在 P0 里——生产与验收都走文件表）。
// Pole 复用 Setup 日期的偶极（与 Fortran 后端「注入后 cofrm 不看日期」
// 一致，一天内的漂移远小于 IGRF 插值精度）。Sunloc 不在此列：它按
// sunloc_apex 的世界时公式现算偶极（见 apex.cc），与几何缓存脱钩。
class ApexCppBackend final : public ApexBackend {
 public:
  ApexCppBackend();
  ~ApexCppBackend();
  void UseIgrfTable(IgrfTable table);
  [[nodiscard]] std::expected<std::string, std::string> UseIgrfFile(
      const std::filesystem::path& file);
  void UseApexBuiltinTable();

  [[nodiscard]] const std::string& note() const;

  int Setup(double date, std::span<const double> gplat_deg,
            std::span<const double> gplon_deg,
            std::span<const double> gpalt_km) override;
  ApexPoint Mall(double glat_deg, double glon_deg, double alt_km, double hr_km,
                 int* ier) override;
  DipolePole Pole(double date) override;
  SunLocation Sunloc(int year, int day, double secs) override;
  GeoPoint Q2g(double qdlat_deg, double qdlon_deg, double alt_km) override;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_APEX_H_
