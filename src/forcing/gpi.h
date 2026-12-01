#ifndef TIEGCM_FORCING_GPI_H_
#define TIEGCM_FORCING_GPI_H_

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace tiegcm {

// getgpi only fills indices not specified in the namelist; constant overrides are left unchanged.
struct GpiNeed {
  bool f107 = false;
  bool f107a = false;
  bool power = false;
  bool ctpoten = false;
  // When rd_kp /= spval, Kp uses this constant instead of interpolating 3-hourly Kp.
  bool kp_constant = false;
  double kp = 0;
};

// Derived formulas from advance.F:292-302; also used when a Kp time series is given.
[[nodiscard]] double HpFromKp(double kp);
[[nodiscard]] double CtpotenFromKp(double kp);

struct GpiSample {
  double f107 = 0;
  double f107a = 0;
  double power = 0;
  double ctpoten = 0;
  double fkp = 0;
};

// rdgpi / getgpi from gpi.F. f107 uses 4-point noon-aligned interpolation over
// +-2 days around the current day; power and ctpoten are derived from 3-hourly Kp
// interpolated to the current time via hp_from_kp and ctpoten_from_kp.
class GpiTable {
 public:
  [[nodiscard]] static std::expected<GpiTable, std::string> Load(
      const std::filesystem::path& path);

  [[nodiscard]] std::expected<GpiSample, std::string> Sample(
      int year, int day, int ut_sec, const GpiNeed& need) const;

 private:
  std::vector<int> year_day_;
  std::vector<double> f107d_;
  std::vector<double> f107a_;
  std::vector<double> kp_;
  int yearday_beg_ = 0;
  int yearday_end_ = 0;
};

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_GPI_H_
