#include "bgrddata.h"

#include <netcdf.h>

#include <algorithm>
#include <cmath>

namespace tiegcm {
namespace {

constexpr int kNmonth = 12;
constexpr int kNhour = 24;
// Non-leap-year mid-month days (ndmon_nl in bgrd_data.F, always non-leap year).
constexpr int kMidMonthDay[13] = {15, 46, 74,  105, 135, 166, 196,
                                  227, 258, 288, 319, 349, 380};

double Lerp(double d1, double d2, double dif, double at) {
  return (d2 - d1) * (at / dif) + d1;
}

}  // namespace

std::expected<BgrdTable, std::string> LoadBgrddata(
    const std::filesystem::path& file, int nlon, int nlat) {
  if (nlon <= 0 || nlat <= 0) {
    return std::unexpected("LoadBgrddata: 网格尺寸非法");
  }
  int ncid = -1;
  if (nc_open(file.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) {
    return std::unexpected("LoadBgrddata: 打不开 " + file.string());
  }
  auto dim_len = [&](const char* name, int* len) {
    int id = -1;
    if (nc_inq_dimid(ncid, name, &id) != NC_NOERR) return false;
    size_t n = 0;
    if (nc_inq_dimlen(ncid, id, &n) != NC_NOERR) return false;
    *len = static_cast<int>(n);
    return true;
  };
  int nmonth = 0, nhour = 0, nlon_rd = 0, nlat_rd = 0;
  // Fortran shuts down on mismatched dim names or lengths; here we return expected.
  if (!dim_len("nmonth", &nmonth) || nmonth != kNmonth) {
    nc_close(ncid);
    return std::unexpected("LoadBgrddata: nmonth 维不对");
  }
  if (!dim_len("time", &nhour) || nhour != kNhour) {
    nc_close(ncid);
    return std::unexpected("LoadBgrddata: time 维不对");
  }
  if (!dim_len("lon", &nlon_rd) || nlon_rd != nlon) {
    nc_close(ncid);
    return std::unexpected("LoadBgrddata: lon 维与模式网格不一致（只支 dres）");
  }
  if (!dim_len("lat", &nlat_rd) || nlat_rd != nlat) {
    nc_close(ncid);
    return std::unexpected("LoadBgrddata: lat 维与模式网格不一致（只支 dres）");
  }
  BgrdTable out;
  out.nlon = nlon;
  out.nlat = nlat;
  const std::size_t n =
      static_cast<std::size_t>(nlon) * static_cast<std::size_t>(nlat) *
      kNmonth * kNhour;
  out.z.assign(n, 0.0);
  out.t.assign(n, 0.0);
  out.u.assign(n, 0.0);
  out.v.assign(n, 0.0);
  auto read_var = [&](const char* name, std::vector<double>& dst,
                      double scale) {
    int id = -1;
    if (nc_inq_varid(ncid, name, &id) != NC_NOERR) return false;
    if (nc_get_var_double(ncid, id, dst.data()) != NC_NOERR) return false;
    // Fortran applies unit conversion (*100) on read; interpolation uses converted values.
    if (scale != 1.0) {
      for (double& v : dst) v *= scale;
    }
    return true;
  };
  bool ok = read_var("Z", out.z, 100.0) && read_var("TN", out.t, 1.0) &&
            read_var("UN", out.u, 100.0) && read_var("VN", out.v, 100.0);
  nc_close(ncid);
  if (!ok) {
    return std::unexpected("LoadBgrddata: 读变量失败 " + file.string());
  }
  return out;
}

std::expected<BgrdField, std::string> InterpBgrddata(const BgrdTable& table,
                                                     int iday, int hour,
                                                     int minute, int second,
                                                     int nlonp4) {
  const int nlon = table.nlon;
  const int nlat = table.nlat;
  if (nlon <= 0 || nlat <= 0 || nlonp4 < nlon + 4) {
    return std::unexpected("InterpBgrddata: 网格尺寸非法");
  }
  if (hour < 0 || hour > 23 || minute < 0 || minute > 59 || second < 0 ||
      second > 60) {
    return std::unexpected("InterpBgrddata: 时刻非法");
  }
  if (iday < 1 || iday > 366) {
    return std::unexpected("InterpBgrddata: 年积日超出 1..366");
  }
  auto at = [&](const std::vector<double>& f, int i, int j, int m,
                int h) -> double {
    // File bytes are Fortran column-major (see fortran_order in make_bgrddata.py, same as SEE):
    // lon fastest, followed by lat, nmonth, time.
    // i.e., linear memcpy of Fortran (lon,lat,nmonth,time) without transpose.
    return f[(((static_cast<std::size_t>(h) * static_cast<std::size_t>(kNmonth) +
               static_cast<std::size_t>(m)) *
                  static_cast<std::size_t>(nlat) +
              static_cast<std::size_t>(j)) *
                 static_cast<std::size_t>(nlon) +
             static_cast<std::size_t>(i))];
  };
  auto lerp = [&](double d1, double d2, double dif, double at_t) {
    return (d2 - d1) * (at_t / dif) + d1;
  };
  // Month: the first with iday <= ndmon is the next month (Fortran 1-based i).
  // 0-based months (Fortran: mon_nxt==13 -> 1, mon_cur==0 -> 12).
  int fw = 1;
  for (; fw <= 13; ++fw) {
    if (iday <= kMidMonthDay[fw - 1]) break;
  }
  const int nxt0 = (fw == 13) ? 0 : fw - 1;
  const int cur0 = (fw == 1) ? 11 : fw - 2;
  const int hr0 = hour;
  const int hr1 = (hour + 1) % 24;
  // Interpolate current/next month along hour first (only when isecs/=0; on exact hour use the hourly field directly).
  const double secint =
      static_cast<double>(minute * 60 + second);
  const bool do_hour = (hour * 3600 + minute * 60 + second) != 0;
  // Per grid point: first along hour (for both months separately), then along month.
  const std::size_t npoint =
      static_cast<std::size_t>(nlonp4) * static_cast<std::size_t>(nlat);
  BgrdField out;
  out.z.assign(npoint, 0.0);
  out.t.assign(npoint, 0.0);
  out.u.assign(npoint, 0.0);
  out.v.assign(npoint, 0.0);
  auto idx = [&](int i, int j) {
    return static_cast<std::size_t>(j) * static_cast<std::size_t>(nlonp4) +
           static_cast<std::size_t>(i);
  };
  for (int j = 0; j < nlat; ++j) {
    for (int i = 0; i < nlon; ++i) {
      const std::size_t o = idx(i + 2, j);
      const double zc = do_hour ? lerp(at(table.z, i, j, cur0, hr0),
                                       at(table.z, i, j, cur0, hr1), 3600.0,
                                       secint)
                                : at(table.z, i, j, cur0, hr0);
      const double tc = do_hour ? lerp(at(table.t, i, j, cur0, hr0),
                                       at(table.t, i, j, cur0, hr1), 3600.0,
                                       secint)
                                : at(table.t, i, j, cur0, hr0);
      const double uc = do_hour ? lerp(at(table.u, i, j, cur0, hr0),
                                       at(table.u, i, j, cur0, hr1), 3600.0,
                                       secint)
                                : at(table.u, i, j, cur0, hr0);
      const double vc = do_hour ? lerp(at(table.v, i, j, cur0, hr0),
                                       at(table.v, i, j, cur0, hr1), 3600.0,
                                       secint)
                                : at(table.v, i, j, cur0, hr0);
      const double zn = do_hour ? lerp(at(table.z, i, j, nxt0, hr0),
                                       at(table.z, i, j, nxt0, hr1), 3600.0,
                                       secint)
                                : at(table.z, i, j, nxt0, hr0);
      const double tn = do_hour ? lerp(at(table.t, i, j, nxt0, hr0),
                                       at(table.t, i, j, nxt0, hr1), 3600.0,
                                       secint)
                                : at(table.t, i, j, nxt0, hr0);
      const double un = do_hour ? lerp(at(table.u, i, j, nxt0, hr0),
                                       at(table.u, i, j, nxt0, hr1), 3600.0,
                                       secint)
                                : at(table.u, i, j, nxt0, hr0);
      const double vn = do_hour ? lerp(at(table.v, i, j, nxt0, hr0),
                                       at(table.v, i, j, nxt0, hr1), 3600.0,
                                       secint)
                                : at(table.v, i, j, nxt0, hr0);
      // Month direction: nointp 1/2 takes current/next month directly; otherwise linearly interpolate (including Dec wraparound).
      double zv, tv, uv, vv;
      if (iday == kMidMonthDay[cur0]) {
        zv = zc;
        tv = tc;
        uv = uc;
        vv = vc;
      } else if (iday == kMidMonthDay[nxt0]) {
        zv = zn;
        tv = tn;
        uv = un;
        vv = vn;
      } else {
        double difday = 0.0, dayint = 0.0;
        if (cur0 != 11) {
          difday = kMidMonthDay[nxt0] - kMidMonthDay[cur0];
          dayint = iday - kMidMonthDay[cur0];
        } else {
          difday = kMidMonthDay[12] - kMidMonthDay[11];
          if (iday < kMidMonthDay[nxt0]) {
            dayint = 365.0 - kMidMonthDay[cur0] + iday;
          } else {
            dayint = iday - kMidMonthDay[cur0];
          }
        }
        zv = lerp(zc, zn, difday, dayint);
        tv = lerp(tc, tn, difday, dayint);
        uv = lerp(uc, un, difday, dayint);
        vv = lerp(vc, vn, difday, dayint);
      }
      out.z[o] = zv;
      out.t[o] = tv;
      out.u[o] = uv;
      out.v[o] = vv;
    }
  }
  // Longitude periodic columns (matching mp_periodic_f2d, 0-based):
  // [0,1] <- [nlon, nlon+1]; [nlon+2, nlon+3] <- [2,3].
  for (int j = 0; j < nlat; ++j) {
    out.z[idx(0, j)] = out.z[idx(nlon, j)];
    out.z[idx(1, j)] = out.z[idx(nlon + 1, j)];
    out.z[idx(nlon + 2, j)] = out.z[idx(2, j)];
    out.z[idx(nlon + 3, j)] = out.z[idx(3, j)];
    out.t[idx(0, j)] = out.t[idx(nlon, j)];
    out.t[idx(1, j)] = out.t[idx(nlon + 1, j)];
    out.t[idx(nlon + 2, j)] = out.t[idx(2, j)];
    out.t[idx(nlon + 3, j)] = out.t[idx(3, j)];
    out.u[idx(0, j)] = out.u[idx(nlon, j)];
    out.u[idx(1, j)] = out.u[idx(nlon + 1, j)];
    out.u[idx(nlon + 2, j)] = out.u[idx(2, j)];
    out.u[idx(nlon + 3, j)] = out.u[idx(3, j)];
    out.v[idx(0, j)] = out.v[idx(nlon, j)];
    out.v[idx(1, j)] = out.v[idx(nlon + 1, j)];
    out.v[idx(nlon + 2, j)] = out.v[idx(2, j)];
    out.v[idx(nlon + 3, j)] = out.v[idx(3, j)];
  }
  return out;
}

}  // namespace tiegcm
