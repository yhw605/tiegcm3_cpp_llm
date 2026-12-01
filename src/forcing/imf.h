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

// Which components must come from the file. Components supplied by the user as
// constants or time series are neither checked for missing data nor overwritten.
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

// getimf from imf.F. Fails if date is outside the file range. Missing data fails
// only for components with `need` set to true. NaN fill values in the file also
// count as missing (as does params.F's spval band).
[[nodiscard]] std::expected<ImfSample, std::string> SampleImf(
    const ImfTable& table, int year, int day, int ut_sec, ImfNeed need);

// Time-series point already converted to seconds, matching ModelTime::Seconds.
struct TimedValue {
  std::int64_t seconds = 0;
  double value = 0;
};

// set_index from advance.F. Clamps past the final point to the final point;
// takes the left endpoint when `interpolate` is false; fails if unbracketed.
[[nodiscard]] std::expected<double, std::string> InterpIndex(
    const std::vector<TimedValue>& series, std::int64_t msecs,
    bool interpolate);

// hp_from_bz_swvel from util.F. Return value already includes fac=2 and a 2.5 floor.
[[nodiscard]] double HpFromBzSwvel(double bz, double swvel);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_IMF_H_
