#include "gpi.h"

#include <netcdf.h>

#include <cmath>
#include <cstddef>

namespace tiegcm {
namespace {

constexpr int kKpSlots = 8;
constexpr int kMaxDays = 50000;
constexpr int kNoon = 12 * 3600;

int FortranMod(int value, int period) {
  const int wrapped = value % period;
  return wrapped < 0 ? wrapped + period : wrapped;
}

double Finterp(double f0, double f1, int isec0, int isec1, int isec) {
  if (isec == isec0) return f0;
  if (isec == isec1) return f1;
  return f0 + (f1 - f0) * static_cast<double>(isec - isec0) /
                  static_cast<double>(isec1 - isec0);
}

double TimeTerp(double d1, double d2, double d3, double d4, int ipos,
                int isec_dat, int isec_req) {
  const double frac0 =
      static_cast<double>(FortranMod(isec_req - isec_dat + 86400, 86400)) /
      86400.0;
  if (ipos == 1) {
    return -(((frac0 - 1.0) * (frac0 - 2.0) * (frac0 - 3.0) * d1) / 6.0) +
           ((frac0 * (frac0 - 2.0) * (frac0 - 3.0) * d2) / 2.0) -
           ((frac0 * (frac0 - 1.0) * (frac0 - 3.0) * d3) / 2.0) +
           ((frac0 * (frac0 - 1.0) * (frac0 - 2.0) * d4) / 6.0);
  }
  if (ipos == 2) {
    const double frac1 = 1.0 - frac0;
    return -((frac0 * (1.0 - frac0) * (2.0 - frac0) * d1) / 6.0) +
           (((1.0 + frac0) * (1.0 - frac0) * (2.0 - frac0) * d2) / 2.0) +
           (((1.0 + frac1) * (1.0 - frac1) * (2.0 - frac1) * d3) / 2.0) -
           ((frac1 * (1.0 - frac1) * (2.0 - frac1) * d4) / 6.0);
  }
  return -(((frac0 - 1.0) * (frac0 - 2.0) * (frac0 - 3.0) * d4) / 6.0) +
         ((frac0 * (frac0 - 2.0) * (frac0 - 3.0) * d3) / 2.0) -
         ((frac0 * (frac0 - 1.0) * (frac0 - 3.0) * d2) / 2.0) +
         ((frac0 * (frac0 - 1.0) * (frac0 - 2.0) * d1) / 6.0);
}

}  // namespace

double HpFromKp(double kp) {
  if (kp <= 7.0) return 16.82 * std::exp(0.32 * kp) - 4.86;
  return 153.13 + (kp - 7.0) / (9.0 - 7.0) * (300.0 - 153.13);
}

double CtpotenFromKp(double kp) { return 15.0 + 15.0 * kp + 0.8 * kp * kp; }

std::expected<GpiTable, std::string> GpiTable::Load(
    const std::filesystem::path& path) {
  int ncid = 0;
  if (const int status = nc_open(path.c_str(), NC_NOWRITE, &ncid);
      status != NC_NOERR) {
    return std::unexpected(nc_strerror(status));
  }
  int ndays_dim = 0;
  int nkp_dim = 0;
  int iyd_id = 0;
  int f107d_id = 0;
  int f107a_id = 0;
  int kp_id = 0;
  if (nc_inq_dimid(ncid, "ndays", &ndays_dim) != NC_NOERR ||
      nc_inq_dimid(ncid, "nkp", &nkp_dim) != NC_NOERR ||
      nc_inq_varid(ncid, "year_day", &iyd_id) != NC_NOERR ||
      nc_inq_varid(ncid, "f107d", &f107d_id) != NC_NOERR ||
      nc_inq_varid(ncid, "f107a", &f107a_id) != NC_NOERR ||
      nc_inq_varid(ncid, "kp", &kp_id) != NC_NOERR) {
    nc_close(ncid);
    return std::unexpected(path.string() + " 不是 GPI 指数表");
  }
  std::size_t ndays = 0;
  std::size_t nkp = 0;
  nc_inq_dimlen(ncid, ndays_dim, &ndays);
  nc_inq_dimlen(ncid, nkp_dim, &nkp);
  if (nkp != kKpSlots || ndays == 0 || ndays > kMaxDays) {
    nc_close(ncid);
    return std::unexpected(path.string() + " 的 GPI 维度不对");
  }
  GpiTable table;
  std::vector<long long> year_day(ndays);
  table.f107d_.assign(ndays, 0);
  table.f107a_.assign(ndays, 0);
  table.kp_.assign(ndays * nkp, 0);
  const int read = nc_get_var_longlong(ncid, iyd_id, year_day.data()) |
                   nc_get_var_double(ncid, f107d_id, table.f107d_.data()) |
                   nc_get_var_double(ncid, f107a_id, table.f107a_.data()) |
                   nc_get_var_double(ncid, kp_id, table.kp_.data());
  int beg = 0;
  int end = 0;
  const int atts = nc_get_att_int(ncid, NC_GLOBAL, "yearday_beg", &beg) |
                   nc_get_att_int(ncid, NC_GLOBAL, "yearday_end", &end);
  nc_close(ncid);
  if (read != NC_NOERR || atts != NC_NOERR) {
    return std::unexpected(path.string() + " 的 GPI 变量读不出来");
  }
  table.year_day_.resize(ndays);
  for (std::size_t i = 0; i < ndays; ++i) {
    table.year_day_[i] = static_cast<int>(year_day[i]);
  }
  table.yearday_beg_ = beg;
  table.yearday_end_ = end;
  return table;
}

std::expected<GpiSample, std::string> GpiTable::Sample(
    int year, int day, int ut_sec, const GpiNeed& need) const {
  GpiSample sample;
  if (!need.f107 && !need.f107a && !need.power && !need.ctpoten) return sample;
  if (ut_sec < 0 || ut_sec > 86399) {
    return std::unexpected("GPI 的世界时超出一天");
  }
  const int iyd = year * 1000 + day;
  int loc = -1;
  int count = 0;
  for (int i = 0; i < static_cast<int>(year_day_.size()); ++i) {
    if (year_day_[static_cast<std::size_t>(i)] == iyd) {
      if (loc < 0) loc = i;
      ++count;
    }
  }
  const int last = static_cast<int>(year_day_.size()) - 1;
  auto kp_at = [&](int day_index, int slot) {
    return kp_[static_cast<std::size_t>(day_index * kKpSlots + slot)];
  };
  double fkp_cur[kKpSlots] = {};
  double fkp_prv[kKpSlots] = {};
  double fkp_nxt[kKpSlots] = {};
  const bool found = loc >= 0 && count == 1;
  if (!found) {
    if (need.f107) sample.f107 = f107d_[static_cast<std::size_t>(last)];
    if (need.f107a) sample.f107a = f107a_[static_cast<std::size_t>(last)];
  } else {
    const double f107_cur = f107d_[static_cast<std::size_t>(loc)];
    const double f107a_cur = f107a_[static_cast<std::size_t>(loc)];
    for (int slot = 0; slot < kKpSlots; ++slot)
      fkp_cur[slot] = kp_at(loc, slot);
    if (loc >= 1) {
      for (int slot = 0; slot < kKpSlots; ++slot) {
        fkp_prv[slot] = kp_at(loc - 1, slot);
      }
    }
    if (loc < last) {
      for (int slot = 0; slot < kKpSlots; ++slot) {
        fkp_nxt[slot] = kp_at(loc + 1, slot);
      }
    }
    const bool inside = iyd >= yearday_beg_ && iyd <= yearday_end_;
    if (!inside || loc < 2 || loc > last - 2) {
      if (need.f107) sample.f107 = f107_cur;
      if (need.f107a) sample.f107a = f107a_cur;
    } else if (need.f107 || need.f107a) {
      const double f107_prv = f107d_[static_cast<std::size_t>(loc - 1)];
      const double f107_nxt = f107d_[static_cast<std::size_t>(loc + 1)];
      const double f107_p2d = f107d_[static_cast<std::size_t>(loc - 2)];
      const double f107_n2d = f107d_[static_cast<std::size_t>(loc + 2)];
      const double f107a_prv = f107a_[static_cast<std::size_t>(loc - 1)];
      const double f107a_nxt = f107a_[static_cast<std::size_t>(loc + 1)];
      const double f107a_p2d = f107a_[static_cast<std::size_t>(loc - 2)];
      const double f107a_n2d = f107a_[static_cast<std::size_t>(loc + 2)];
      if (ut_sec == kNoon) {
        if (need.f107) sample.f107 = f107_cur;
        if (need.f107a) sample.f107a = f107a_cur;
      } else if (ut_sec < kNoon) {
        if (need.f107) {
          sample.f107 = TimeTerp(f107_p2d, f107_prv, f107_cur, f107_nxt, 2,
                                 kNoon, ut_sec);
        }
        if (need.f107a) {
          sample.f107a = TimeTerp(f107a_p2d, f107a_prv, f107a_cur, f107a_nxt, 2,
                                  kNoon, ut_sec);
        }
      } else {
        if (need.f107) {
          sample.f107 = TimeTerp(f107_prv, f107_cur, f107_nxt, f107_n2d, 2,
                                 kNoon, ut_sec);
        }
        if (need.f107a) {
          sample.f107a = TimeTerp(f107a_prv, f107a_cur, f107a_nxt, f107a_n2d, 2,
                                  kNoon, ut_sec);
        }
      }
    }
  }
  if (!need.power && !need.ctpoten) return sample;
  double fkp = 0;
  if (need.kp_constant) {
    fkp = need.kp;
  } else if (!found) {
    return std::unexpected("GPI 里没有这一天，无法由 Kp 算 power");
  } else {
    const int isecmin = static_cast<int>(1.5 * 3600.0);
    const int isecmax = static_cast<int>(22.5 * 3600.0);
    double fkp0 = 0;
    double fkp1 = 0;
    int isec0 = 0;
    int isec1 = 0;
    if (ut_sec >= isecmin && ut_sec <= isecmax) {
      bool covered = false;
      for (int i = 1; i <= 7; ++i) {
        isec0 =
            static_cast<int>((static_cast<double>(i - 1) * 3.0 + 1.5) * 3600.0);
        isec1 = isec0 + isecmin * 2;
        if (ut_sec >= isec0 && ut_sec <= isec1) {
          fkp0 = fkp_cur[i - 1];
          fkp1 = fkp_cur[i];
          covered = true;
          break;
        }
      }
      if (!covered) return std::unexpected("GPI 的 3 小时 Kp 没有盖住这个时刻");
    } else if (ut_sec < isecmin) {
      if (loc < 1) return std::unexpected("GPI 这一天没有前一天的 Kp");
      isec0 = -isecmin;
      isec1 = isecmin;
      fkp0 = fkp_prv[7];
      fkp1 = fkp_cur[0];
    } else {
      if (loc >= last) return std::unexpected("GPI 这一天没有后一天的 Kp");
      isec0 = isecmax;
      isec1 = isecmax + static_cast<int>(3.0 * 3600.0);
      fkp0 = fkp_cur[7];
      fkp1 = fkp_nxt[0];
    }
    fkp = Finterp(fkp0, fkp1, isec0, isec1, ut_sec);
    if (fkp < 0.0) fkp = 0.0;
  }
  if (fkp < 0.0 || fkp > 9.0) {
    return std::unexpected("GPI 插出来的 Kp 超出 0 到 9");
  }
  sample.fkp = fkp;
  if (need.power) sample.power = HpFromKp(fkp);
  if (need.ctpoten) sample.ctpoten = CtpotenFromKp(fkp);
  return sample;
}

}  // namespace tiegcm
