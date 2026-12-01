#include "gswm.h"

#include <netcdf.h>

#include <cstddef>
#include <utility>

namespace tiegcm {
namespace {

constexpr int kNmonth = 12;
constexpr int kNhour = 24;
// Mid-month day of year for non-leap years, plus mid-January of the next year (380 = 349+31).
constexpr int kMonthDay[13] = {15,  46,  74,  105, 135, 166, 196,
                               227, 258, 288, 319, 349, 380};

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

std::size_t Index4(int nlon, int nlat, int hour, int month, int j, int i) {
  return ((static_cast<std::size_t>(hour) * kNmonth + month) * nlat + j) *
             nlon +
         i;
}

std::size_t Index2(int nfast, int j, int i) {
  return static_cast<std::size_t>(j) * nfast + i;
}

std::expected<void, std::string> ReadTide(int ncid, const char* name, int nlon,
                                          int nlat, double scale,
                                          std::vector<double>* out) {
  int var_id = 0;
  if (nc_inq_varid(ncid, name, &var_id) != NC_NOERR) {
    return std::unexpected(std::string("GSWM 缺少变量 ") + name);
  }
  const std::size_t n =
      static_cast<std::size_t>(kNhour) * kNmonth * nlat * nlon;
  out->assign(n, 0.0);
  if (nc_get_var_double(ncid, var_id, out->data()) != NC_NOERR) {
    return std::unexpected(std::string("无法读取 GSWM 变量 ") + name);
  }
  if (scale != 1.0) {
    for (double& v : *out) v *= scale;
  }
  return {};
}

double At(const std::vector<double>& v, int nlon, int nlat, int month1,
          int hour, int j, int i) {
  return v[Index4(nlon, nlat, hour, month1 - 1, j, i)];
}

void BlendHour(const std::vector<double>& field, int nlon, int nlat, int month1,
               int hour, int hour_next, double frac, std::vector<double>* out) {
  const std::size_t n = static_cast<std::size_t>(nlon) * nlat;
  out->resize(n);
  for (int j = 0; j < nlat; ++j) {
    for (int i = 0; i < nlon; ++i) {
      const double a = At(field, nlon, nlat, month1, hour, j, i);
      const double b = At(field, nlon, nlat, month1, hour_next, j, i);
      (*out)[Index2(nlon, j, i)] = (b - a) * frac + a;
    }
  }
}

void BlendMonth(const std::vector<double>& cur, const std::vector<double>& nxt,
                double frac, std::vector<double>* out) {
  out->resize(cur.size());
  for (std::size_t t = 0; t < cur.size(); ++t) {
    (*out)[t] = (nxt[t] - cur[t]) * frac + cur[t];
  }
}

struct MonthWeight {
  int mon_cur = 1;
  int mon_nxt = 1;
  int mode = 0;  // 0: interpolate, 1: use current month, 2: use next month
  double frac = 0.0;
};

MonthWeight MonthOf(int iday) {
  int slot = 0;
  for (; slot < 13; ++slot) {
    if (iday <= kMonthDay[slot]) break;
  }
  int mon_nxt = slot + 1;
  int mon_cur = slot;
  if (mon_nxt == 13) mon_nxt = 1;
  if (mon_cur == 0) mon_cur = 12;

  MonthWeight w;
  w.mon_cur = mon_cur;
  w.mon_nxt = mon_nxt;
  if (iday == kMonthDay[mon_cur - 1]) {
    w.mode = 1;
    return w;
  }
  if (iday == kMonthDay[mon_nxt - 1]) {
    w.mode = 2;
    return w;
  }
  double difday = 0.0;
  double dayint = 0.0;
  if (mon_cur != 12) {
    difday =
        static_cast<double>(kMonthDay[mon_nxt - 1] - kMonthDay[mon_cur - 1]);
    dayint = static_cast<double>(iday - kMonthDay[mon_cur - 1]);
  } else {
    difday = static_cast<double>(kMonthDay[12] - kMonthDay[11]);
    if (iday < kMonthDay[mon_nxt - 1]) {
      dayint = 365.0 - kMonthDay[11] + iday;
    } else {
      dayint = static_cast<double>(iday - kMonthDay[11]);
    }
  }
  w.frac = dayint / difday;
  return w;
}

}  // namespace

std::expected<GswmClimatology, std::string> LoadGswm(
    const std::filesystem::path& path, const int expect_nlon,
    const int expect_nlat) {
  NcFile file(path);
  if (file.id < 0)
    return std::unexpected("无法打开 GSWM 文件 " + path.string());

  auto dim = [&](const char* name) -> std::expected<int, std::string> {
    int dim_id = 0;
    std::size_t length = 0;
    if (nc_inq_dimid(file.id, name, &dim_id) != NC_NOERR ||
        nc_inq_dimlen(file.id, dim_id, &length) != NC_NOERR) {
      return std::unexpected(std::string("GSWM 缺少维度 ") + name);
    }
    return static_cast<int>(length);
  };
  auto nmonth = dim("nmonth");
  if (!nmonth) return std::unexpected(nmonth.error());
  auto nhour = dim("time");
  if (!nhour) return std::unexpected(nhour.error());
  auto nlon = dim("lon");
  if (!nlon) return std::unexpected(nlon.error());
  auto nlat = dim("lat");
  if (!nlat) return std::unexpected(nlat.error());
  if (*nmonth != kNmonth || *nhour != kNhour) {
    return std::unexpected("GSWM 的 nmonth/time 必须是 12/24");
  }
  if ((expect_nlon > 0 && *nlon != expect_nlon) ||
      (expect_nlat > 0 && *nlat != expect_nlat)) {
    return std::unexpected("GSWM 经纬格点数与模式网格不一致");
  }

  GswmClimatology out;
  out.nlon = *nlon;
  out.nlat = *nlat;
  if (auto err = ReadTide(file.id, "Z", *nlon, *nlat, 100.0, &out.z); !err) {
    return std::unexpected(err.error());
  }
  if (auto err = ReadTide(file.id, "TN", *nlon, *nlat, 1.0, &out.tn); !err) {
    return std::unexpected(err.error());
  }
  if (auto err = ReadTide(file.id, "UN", *nlon, *nlat, 100.0, &out.un); !err) {
    return std::unexpected(err.error());
  }
  if (auto err = ReadTide(file.id, "VN", *nlon, *nlat, 100.0, &out.vn); !err) {
    return std::unexpected(err.error());
  }
  return out;
}

std::expected<GswmSample, std::string> InterpolateGswm(
    const GswmClimatology& clim, const int iday, const int hour,
    const int minute, const int second) {
  if (clim.nlon < 1 || clim.nlat < 1) {
    return std::unexpected("InterpolateGswm: 气候态为空");
  }
  if (iday < 1 || iday > 365 || hour < 0 || hour > 23 || minute < 0 ||
      minute > 59 || second < 0 || second > 59) {
    return std::unexpected("InterpolateGswm: 日期或时刻超出非闰年范围");
  }
  const std::size_t n4 =
      static_cast<std::size_t>(kNhour) * kNmonth * clim.nlat * clim.nlon;
  if (clim.z.size() != n4 || clim.tn.size() != n4 || clim.un.size() != n4 ||
      clim.vn.size() != n4) {
    return std::unexpected("InterpolateGswm: 气候态数组尺寸不符");
  }

  const MonthWeight month = MonthOf(iday);
  const double hour_frac = (minute * 60.0 + second) / 3600.0;
  const int hour_next = (hour + 1) % kNhour;

  auto hour_blend = [&](const std::vector<double>& field, int month1,
                        std::vector<double>* dest) {
    BlendHour(field, clim.nlon, clim.nlat, month1, hour, hour_next, hour_frac,
              dest);
  };

  std::vector<double> z_cur, t_cur, u_cur, v_cur;
  std::vector<double> z_nxt, t_nxt, u_nxt, v_nxt;
  hour_blend(clim.z, month.mon_cur, &z_cur);
  hour_blend(clim.tn, month.mon_cur, &t_cur);
  hour_blend(clim.un, month.mon_cur, &u_cur);
  hour_blend(clim.vn, month.mon_cur, &v_cur);
  if (month.mode == 0) {
    hour_blend(clim.z, month.mon_nxt, &z_nxt);
    hour_blend(clim.tn, month.mon_nxt, &t_nxt);
    hour_blend(clim.un, month.mon_nxt, &u_nxt);
    hour_blend(clim.vn, month.mon_nxt, &v_nxt);
  }

  GswmSample sample;
  sample.nlon = clim.nlon;
  sample.nlat = clim.nlat;
  if (month.mode == 1 || (month.mode == 0 && month.frac == 0.0)) {
    sample.z = std::move(z_cur);
    sample.tn = std::move(t_cur);
    sample.un = std::move(u_cur);
    sample.vn = std::move(v_cur);
  } else if (month.mode == 2) {
    hour_blend(clim.z, month.mon_nxt, &sample.z);
    hour_blend(clim.tn, month.mon_nxt, &sample.tn);
    hour_blend(clim.un, month.mon_nxt, &sample.un);
    hour_blend(clim.vn, month.mon_nxt, &sample.vn);
  } else {
    BlendMonth(z_cur, z_nxt, month.frac, &sample.z);
    BlendMonth(t_cur, t_nxt, month.frac, &sample.tn);
    BlendMonth(u_cur, u_nxt, month.frac, &sample.un);
    BlendMonth(v_cur, v_nxt, month.frac, &sample.vn);
  }
  return sample;
}

GswmModelField PlaceGswmOnModelGrid(const GswmSample& sample) {
  const int nlon = sample.nlon;
  const int nlat = sample.nlat;
  const int nlonp4 = nlon + 4;
  GswmModelField out;
  out.nlonp4 = nlonp4;
  out.nlat = nlat;
  const std::size_t n = static_cast<std::size_t>(nlonp4) * nlat;
  out.z.assign(n, 0.0);
  out.tn.assign(n, 0.0);
  out.un.assign(n, 0.0);
  out.vn.assign(n, 0.0);

  auto place = [&](const std::vector<double>& src, std::vector<double>* dst) {
    for (int j = 0; j < nlat; ++j) {
      for (int i = 0; i < nlon; ++i) {
        (*dst)[Index2(nlonp4, j, i + 2)] = src[Index2(nlon, j, i)];
      }
      // Model longitudes 1,2 <- nlon+1, nlon+2; nlon+3, nlon+4 <- 3, 4 (0-based).
      (*dst)[Index2(nlonp4, j, 0)] = (*dst)[Index2(nlonp4, j, nlon)];
      (*dst)[Index2(nlonp4, j, 1)] = (*dst)[Index2(nlonp4, j, nlon + 1)];
      (*dst)[Index2(nlonp4, j, nlon + 2)] = (*dst)[Index2(nlonp4, j, 2)];
      (*dst)[Index2(nlonp4, j, nlon + 3)] = (*dst)[Index2(nlonp4, j, 3)];
    }
  };
  place(sample.z, &out.z);
  place(sample.tn, &out.tn);
  place(sample.un, &out.un);
  place(sample.vn, &out.vn);
  return out;
}

std::expected<GswmModelField, std::string> GswmOnModelGrid(
    const GswmClimatology& clim, const int iday, const int hour,
    const int minute, const int second) {
  auto sample = InterpolateGswm(clim, iday, hour, minute, second);
  if (!sample) return std::unexpected(sample.error());
  return PlaceGswmOnModelGrid(*sample);
}

}  // namespace tiegcm
