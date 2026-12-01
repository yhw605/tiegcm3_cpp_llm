#ifndef TIEGCM_COMPOSITION_SAPS_H_
#define TIEGCM_COMPOSITION_SAPS_H_

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace tiegcm {

// subaur.F90 的一次插值。三个分量都是 m/s。
struct SapsDrift {
  double north = 0;
  double east = 0;
  double vertical = 0;
};

// subaur_data.nc。Drift 按 Numerical Recipes 的 spline/splint，
// 对 Kp、赤道侧距离、磁地方时各做一次三次样条，次序与 subaur_drift 相同。
class SapsTable {
 public:
  [[nodiscard]] static std::expected<SapsTable, std::string> Load(
      const std::filesystem::path& path);

  [[nodiscard]] SapsDrift Drift(double mlt_hours, double alat_deg,
                                double kp) const;

 private:
  SapsTable() = default;

  int nmlt_ = 0;
  int nalat_ = 0;
  int nkp_ = 0;
  // 下标从 1 计，0 不用。与 Fortran 数组一致。
  std::vector<double> mlt_;
  std::vector<double> alat_;
  std::vector<double> kp_;
  // vn(mlt, alat, kp)，C 序与文件 (kp, alat, mlt) 的最快维是 mlt。
  std::vector<double> vn_;
  std::vector<double> ve_;
  std::vector<double> vv_;
};

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_SAPS_H_
