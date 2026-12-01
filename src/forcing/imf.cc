#include "imf.h"

#include <netcdf.h>

#include <cmath>
#include <cstdint>

namespace tiegcm {
namespace {

constexpr double kSpval = 1.0e36;

struct NcFile {
  int id = -1;
  explicit NcFile(const std::filesystem::path& path) {
    if (nc_open(path.c_str(), NC_NOWRITE, &id) != NC_NOERR) id = -1;
  }
  ~NcFile() {
    if (id >= 0) nc_close(id);
  }
  NcFile(const NcFile&) = delete;
  NcFile& operator=(const NcFile&) = delete;
};

std::expected<void, std::string> ReadVar(int ncid, const char* name,
                                         std::vector<double>* out) {
  int var_id = 0;
  if (nc_inq_varid(ncid, name, &var_id) != NC_NOERR) {
    return std::unexpected(std::string("IMF 文件缺少变量 ") + name);
  }
  if (nc_get_var_double(ncid, var_id, out->data()) != NC_NOERR) {
    return std::unexpected(std::string("无法读取 IMF 变量 ") + name);
  }
  return {};
}

bool IsMissing(double x) {
  if (!std::isfinite(x)) return true;
  if (x == kSpval) return true;
  return x >= kSpval - 0.1 * kSpval && x <= kSpval + 0.1;
}

double YearFractionFromDate(double date) {
  const auto yearday = static_cast<std::int64_t>(date);
  const int year = static_cast<int>(yearday / 1000);
  const int day =
      static_cast<int>(yearday - static_cast<std::int64_t>(year) * 1000);
  const double ut_hr = (date - static_cast<double>(yearday)) * 24.0;
  const double length = (year % 4 == 0) ? 366.0 : 365.0;
  return year + (static_cast<double>(day - 1) + ut_hr / 24.0) / length;
}

double ModelYearFraction(int year, int day, int ut_sec) {
  const double ut_hr = static_cast<double>(ut_sec) / 3600.0;
  const double length = (year % 4 == 0) ? 366.0 : 365.0;
  return year + (static_cast<double>(day - 1) + ut_hr / 24.0) / length;
}

// real_bsearch from util.F. Returns 1-based index, or -1 if out of range.
int RealBsearch(const std::vector<double>& values, double key) {
  const int last = static_cast<int>(values.size());
  if (last < 1 || key < values.front() || key > values.back()) return -1;
  int nmin = 1;
  int nmax = last;
  while (true) {
    if (nmin > nmax) return nmin - 1;
    const int nmid = (nmin + nmax) / 2;
    const double mid = values[static_cast<std::size_t>(nmid - 1)];
    if (key > mid) {
      nmin = nmid + 1;
    } else if (key < mid) {
      nmax = nmid - 1;
    } else {
      return nmid;
    }
  }
}

double Lerp(double f0, double f1, double x0, double x1, double x) {
  return f0 + (f1 - f0) * (x - x0) / (x1 - x0);
}

}  // namespace

std::expected<ImfTable, std::string> LoadImf(
    const std::filesystem::path& path) {
  NcFile file(path);
  if (file.id < 0) {
    return std::unexpected("无法打开 IMF 文件 " + path.string());
  }
  int dim_id = 0;
  std::size_t length = 0;
  if (nc_inq_dimid(file.id, "ndata", &dim_id) != NC_NOERR ||
      nc_inq_dimlen(file.id, dim_id, &length) != NC_NOERR || length < 2) {
    return std::unexpected("IMF 文件缺少长度至少为 2 的 ndata");
  }
  ImfTable table;
  std::vector<double> date(length);
  table.bx.assign(length, 0.0);
  table.by.assign(length, 0.0);
  table.bz.assign(length, 0.0);
  table.swvel.assign(length, 0.0);
  table.swden.assign(length, 0.0);
  if (auto err = ReadVar(file.id, "date", &date); !err)
    return std::unexpected(err.error());
  if (auto err = ReadVar(file.id, "bx", &table.bx); !err)
    return std::unexpected(err.error());
  if (auto err = ReadVar(file.id, "by", &table.by); !err)
    return std::unexpected(err.error());
  if (auto err = ReadVar(file.id, "bz", &table.bz); !err)
    return std::unexpected(err.error());
  if (auto err = ReadVar(file.id, "swvel", &table.swvel); !err) {
    return std::unexpected(err.error());
  }
  if (auto err = ReadVar(file.id, "swden", &table.swden); !err) {
    return std::unexpected(err.error());
  }
  table.yfrac.resize(length);
  for (std::size_t i = 0; i < length; ++i) {
    table.yfrac[i] = YearFractionFromDate(date[i]);
  }
  return table;
}

std::expected<ImfSample, std::string> SampleImf(const ImfTable& table, int year,
                                                int day, int ut_sec,
                                                ImfNeed need) {
  if (table.yfrac.size() < 2) {
    return std::unexpected("IMF 表是空的");
  }
  const double yfrac = ModelYearFraction(year, day, ut_sec);
  const int index = RealBsearch(table.yfrac, yfrac);
  if (index < 1) {
    return std::unexpected("IMF 文件没有覆盖这一时刻");
  }
  const int last = static_cast<int>(table.yfrac.size());
  const auto at = [&](const std::vector<double>& values, int one_based) {
    return values[static_cast<std::size_t>(one_based - 1)];
  };
  const auto blend = [&](const std::vector<double>& values) {
    if (index >= last) return at(values, last);
    return Lerp(at(values, index), at(values, index + 1),
                at(table.yfrac, index), at(table.yfrac, index + 1), yfrac);
  };
  const auto missing_bracket = [&](const std::vector<double>& values) {
    if (IsMissing(at(values, index))) return true;
    return index < last && IsMissing(at(values, index + 1));
  };
  if (need.bx && missing_bracket(table.bx))
    return std::unexpected("IMF 缺测 BX");
  if (need.by && missing_bracket(table.by))
    return std::unexpected("IMF 缺测 BY");
  if (need.bz && missing_bracket(table.bz))
    return std::unexpected("IMF 缺测 BZ");
  if (need.swvel && missing_bracket(table.swvel)) {
    return std::unexpected("IMF 缺测 SWVEL");
  }
  if (need.swden && missing_bracket(table.swden)) {
    return std::unexpected("IMF 缺测 SWDEN");
  }
  ImfSample out;
  out.bx = blend(table.bx);
  out.by = blend(table.by);
  out.bz = blend(table.bz);
  out.swvel = blend(table.swvel);
  out.swden = blend(table.swden);
  return out;
}

std::expected<double, std::string> InterpIndex(
    const std::vector<TimedValue>& series, const std::int64_t msecs,
    const bool interpolate) {
  if (series.empty()) return std::unexpected("时间序列是空的");
  const std::int64_t last = series.back().seconds;
  if (msecs > last) return series.back().value;
  if (series.size() == 1) {
    if (msecs == last) return series.front().value;
    return std::unexpected("时间序列夹不住当前时刻");
  }
  for (std::size_t i = 0; i + 1 < series.size(); ++i) {
    const std::int64_t nsec0 = series[i].seconds;
    const std::int64_t nsec1 = series[i + 1].seconds;
    if (nsec0 == msecs) return series[i].value;
    if (nsec1 == msecs) return series[i + 1].value;
    if (msecs >= nsec0 && msecs <= nsec1) {
      if (!interpolate) return series[i].value;
      const double span = static_cast<double>(nsec1 - nsec0);
      const double into = static_cast<double>(msecs - nsec0);
      return series[i].value +
             (series[i + 1].value - series[i].value) * into / span;
    }
  }
  return std::unexpected("时间序列夹不住当前时刻");
}

double HpFromBzSwvel(double bz, double swvel) {
  constexpr double kFac = 2.0;
  const double limited = std::min(swvel, 700.0);
  double hp = 0;
  if (bz < 0.0) {
    const double abs_bz = std::abs(bz);
    hp = 6.0 + 3.3 * abs_bz + (0.05 + 0.003 * abs_bz) * (limited - 300.0);
  } else {
    hp = 5.0 + 0.05 * (limited - 300.0);
  }
  return std::max(2.5, hp) * kFac;
}

}  // namespace tiegcm
