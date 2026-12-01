#ifndef TIEGCM_FORCING_IMF_H_
#define TIEGCM_FORCING_IMF_H_

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace tiegcm {

struct ImfSample {
  double bx = 0;
  double by = 0;
  double bz = 0;
  double swvel = 0;
  double swden = 0;
};

// 哪些分量必须来自文件。用户写了常值或时间序列的分量不查缺测，也不覆盖。
struct ImfNeed {
  bool bx = false;
  bool by = false;
  bool bz = false;
  bool swvel = false;
  bool swden = false;
};

struct ImfTable {
  std::vector<double> yfrac;
  std::vector<double> bx;
  std::vector<double> by;
  std::vector<double> bz;
  std::vector<double> swvel;
  std::vector<double> swden;
};

[[nodiscard]] std::expected<ImfTable, std::string> LoadImf(
    const std::filesystem::path& path);

// imf.F getimf。日期超出文件范围就失败。缺测只对 need 里为真的分量失败。
// 文件用 NaN 当填充值时也算缺测（params.F 的 spval 带同样算）。
[[nodiscard]] std::expected<ImfSample, std::string> SampleImf(
    const ImfTable& table, int year, int day, int ut_sec, ImfNeed need);

// 已经折成秒的时间序列点。秒的口径与 ModelTime::Seconds 相同。
struct TimedValue {
  std::int64_t seconds = 0;
  double value = 0;
};

// advance.F set_index。越过末点用末点。interpolate 为假时取左端点。夹不住就失败。
[[nodiscard]] std::expected<double, std::string> InterpIndex(
    const std::vector<TimedValue>& series, std::int64_t msecs,
    bool interpolate);

// util.F hp_from_bz_swvel。返回值已经乘过 fac=2，并有 2.5 的下限。
[[nodiscard]] double HpFromBzSwvel(double bz, double swvel);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_IMF_H_
