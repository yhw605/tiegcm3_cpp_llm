#ifndef TIEGCM_FORCING_GPI_H_
#define TIEGCM_FORCING_GPI_H_

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace tiegcm {

// getgpi 只补 namelist 没写的那些指数。写了常值的保持不动。
struct GpiNeed {
  bool f107 = false;
  bool f107a = false;
  bool power = false;
  bool ctpoten = false;
  // rd_kp /= spval 时 Kp 用这个常值，不再对 3 小时 Kp 插值。
  bool kp_constant = false;
  double kp = 0;
};

// advance.F:292-302 的派生式。给 kp 时间序列时也走这两个。
[[nodiscard]] double HpFromKp(double kp);
[[nodiscard]] double CtpotenFromKp(double kp);

struct GpiSample {
  double f107 = 0;
  double f107a = 0;
  double power = 0;
  double ctpoten = 0;
  double fkp = 0;
};

// gpi.F 的 rdgpi / getgpi。f107 用当天前后各两天、正午对齐的四点插值；
// power 与 ctpoten 由插到当前时刻的 3 小时 Kp 用 hp_from_kp、ctpoten_from_kp 算出。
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
