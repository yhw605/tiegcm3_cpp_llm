#ifndef TIEGCM_COMPOSITION_SAPS_H_
#define TIEGCM_COMPOSITION_SAPS_H_

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace tiegcm {

// Single-point interpolation from subaur.F90. All three components are in m/s.
struct SapsDrift {
  double north = 0;
  double east = 0;
  double vertical = 0;
};

// subaur_data.nc. Drift performs 1D cubic splines (Numerical Recipes spline/splint)
// along Kp, equatorward distance, and magnetic local time in the same order as subaur_drift.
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
  // 1-based indexing (index 0 unused), matching Fortran arrays.
  std::vector<double> mlt_;
  std::vector<double> alat_;
  std::vector<double> kp_;
  // vn(mlt, alat, kp); in C order with file dims (kp, alat, mlt), mlt is fastest.
  std::vector<double> vn_;
  std::vector<double> ve_;
  std::vector<double> vv_;
};

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_SAPS_H_
