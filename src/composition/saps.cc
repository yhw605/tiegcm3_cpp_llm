#include "saps.h"

#include <netcdf.h>

#include <cmath>

namespace tiegcm {
namespace {

void Spline(const std::vector<double>& x, const std::vector<double>& y,
            std::vector<double>* y2) {
  const int n = static_cast<int>(x.size()) - 1;
  std::vector<double> u(x.size(), 0.0);
  (*y2)[1] = 0.0;
  u[1] = 0.0;
  for (int i = 2; i <= n - 1; ++i) {
    const double sig =
        (x[static_cast<std::size_t>(i)] - x[static_cast<std::size_t>(i - 1)]) /
        (x[static_cast<std::size_t>(i + 1)] -
         x[static_cast<std::size_t>(i - 1)]);
    const double p = sig * (*y2)[static_cast<std::size_t>(i - 1)] + 2.0;
    (*y2)[static_cast<std::size_t>(i)] = (sig - 1.0) / p;
    const double slope_hi =
        (y[static_cast<std::size_t>(i + 1)] - y[static_cast<std::size_t>(i)]) /
        (x[static_cast<std::size_t>(i + 1)] - x[static_cast<std::size_t>(i)]);
    const double slope_lo =
        (y[static_cast<std::size_t>(i)] - y[static_cast<std::size_t>(i - 1)]) /
        (x[static_cast<std::size_t>(i)] - x[static_cast<std::size_t>(i - 1)]);
    u[static_cast<std::size_t>(i)] =
        (6.0 * ((slope_hi - slope_lo) / (x[static_cast<std::size_t>(i + 1)] -
                                         x[static_cast<std::size_t>(i - 1)])) -
         sig * u[static_cast<std::size_t>(i - 1)]) /
        p;
  }
  constexpr double kQn = 0.0;
  constexpr double kUn = 0.0;
  (*y2)[static_cast<std::size_t>(n)] =
      (kUn - kQn * u[static_cast<std::size_t>(n - 1)]) /
      (kQn * (*y2)[static_cast<std::size_t>(n - 1)] + 1.0);
  for (int i = n - 1; i >= 1; --i) {
    (*y2)[static_cast<std::size_t>(i)] =
        (*y2)[static_cast<std::size_t>(i)] *
            (*y2)[static_cast<std::size_t>(i + 1)] +
        u[static_cast<std::size_t>(i)];
  }
}

double Splint(const std::vector<double>& xa, const std::vector<double>& ya,
              const std::vector<double>& y2a, double x) {
  const int n = static_cast<int>(xa.size()) - 1;
  int klo = 1;
  int khi = n;
  while (khi - klo > 1) {
    const int k = (khi + klo) / 2;
    if (xa[static_cast<std::size_t>(k)] > x) {
      khi = k;
    } else {
      klo = k;
    }
  }
  const double h =
      xa[static_cast<std::size_t>(khi)] - xa[static_cast<std::size_t>(klo)];
  const double a = (xa[static_cast<std::size_t>(khi)] - x) / h;
  const double b = (x - xa[static_cast<std::size_t>(klo)]) / h;
  return a * ya[static_cast<std::size_t>(klo)] +
         b * ya[static_cast<std::size_t>(khi)] +
         ((a * a * a - a) * y2a[static_cast<std::size_t>(klo)] +
          (b * b * b - b) * y2a[static_cast<std::size_t>(khi)]) *
             (h * h) / 6.0;
}

std::vector<double> OneBased(const double* data, int n) {
  std::vector<double> out(static_cast<std::size_t>(n + 1), 0.0);
  for (int i = 1; i <= n; ++i) {
    out[static_cast<std::size_t>(i)] = data[i - 1];
  }
  return out;
}

}  // namespace

std::expected<SapsTable, std::string> SapsTable::Load(
    const std::filesystem::path& path) {
  int ncid = 0;
  if (const int status = nc_open(path.c_str(), NC_NOWRITE, &ncid);
      status != NC_NOERR) {
    return std::unexpected(nc_strerror(status));
  }
  int mlt_dim = 0;
  int alat_dim = 0;
  int kp_dim = 0;
  int mlt_id = 0;
  int alat_id = 0;
  int kp_id = 0;
  int vn_id = 0;
  int ve_id = 0;
  int vv_id = 0;
  if (nc_inq_dimid(ncid, "mlt", &mlt_dim) != NC_NOERR ||
      nc_inq_dimid(ncid, "alat", &alat_dim) != NC_NOERR ||
      nc_inq_dimid(ncid, "kp", &kp_dim) != NC_NOERR ||
      nc_inq_varid(ncid, "mlt", &mlt_id) != NC_NOERR ||
      nc_inq_varid(ncid, "alat", &alat_id) != NC_NOERR ||
      nc_inq_varid(ncid, "kp", &kp_id) != NC_NOERR ||
      nc_inq_varid(ncid, "vn", &vn_id) != NC_NOERR ||
      nc_inq_varid(ncid, "ve", &ve_id) != NC_NOERR ||
      nc_inq_varid(ncid, "vv", &vv_id) != NC_NOERR) {
    nc_close(ncid);
    return std::unexpected(path.string() + " 不是 SAPS 表");
  }
  std::size_t nmlt = 0;
  std::size_t nalat = 0;
  std::size_t nkp = 0;
  nc_inq_dimlen(ncid, mlt_dim, &nmlt);
  nc_inq_dimlen(ncid, alat_dim, &nalat);
  nc_inq_dimlen(ncid, kp_dim, &nkp);
  std::vector<double> mlt(nmlt);
  std::vector<double> alat(nalat);
  std::vector<double> kp(nkp);
  const std::size_t n = nmlt * nalat * nkp;
  SapsTable table;
  table.vn_.assign(n, 0.0);
  table.ve_.assign(n, 0.0);
  table.vv_.assign(n, 0.0);
  const int read = nc_get_var_double(ncid, mlt_id, mlt.data()) |
                   nc_get_var_double(ncid, alat_id, alat.data()) |
                   nc_get_var_double(ncid, kp_id, kp.data()) |
                   nc_get_var_double(ncid, vn_id, table.vn_.data()) |
                   nc_get_var_double(ncid, ve_id, table.ve_.data()) |
                   nc_get_var_double(ncid, vv_id, table.vv_.data());
  nc_close(ncid);
  if (read != NC_NOERR) return std::unexpected(nc_strerror(read));
  table.nmlt_ = static_cast<int>(nmlt);
  table.nalat_ = static_cast<int>(nalat);
  table.nkp_ = static_cast<int>(nkp);
  table.mlt_ = OneBased(mlt.data(), table.nmlt_);
  table.alat_ = OneBased(alat.data(), table.nalat_);
  table.kp_ = OneBased(kp.data(), table.nkp_);
  return table;
}

SapsDrift SapsTable::Drift(const double mlt_hours, const double alat_deg,
                           const double kp) const {
  auto at = [this](int i, int j, int k) {
    return (static_cast<std::size_t>(k - 1) * static_cast<std::size_t>(nalat_) +
            static_cast<std::size_t>(j - 1)) *
               static_cast<std::size_t>(nmlt_) +
           static_cast<std::size_t>(i - 1);
  };
  std::vector<double> yn1(static_cast<std::size_t>(nmlt_ + 1));
  std::vector<double> ye1(static_cast<std::size_t>(nmlt_ + 1));
  std::vector<double> yv1(static_cast<std::size_t>(nmlt_ + 1));
  std::vector<double> y1(static_cast<std::size_t>(nmlt_ + 1));
  std::vector<double> yn2(static_cast<std::size_t>(nalat_ + 1));
  std::vector<double> ye2(static_cast<std::size_t>(nalat_ + 1));
  std::vector<double> yv2(static_cast<std::size_t>(nalat_ + 1));
  std::vector<double> y2(static_cast<std::size_t>(nalat_ + 1));
  std::vector<double> yn3(static_cast<std::size_t>(nkp_ + 1));
  std::vector<double> ye3(static_cast<std::size_t>(nkp_ + 1));
  std::vector<double> yv3(static_cast<std::size_t>(nkp_ + 1));
  std::vector<double> y3(static_cast<std::size_t>(nkp_ + 1));
  for (int i = 1; i <= nmlt_; ++i) {
    for (int j = 1; j <= nalat_; ++j) {
      for (int k = 1; k <= nkp_; ++k) {
        const std::size_t slot = at(i, j, k);
        yn3[static_cast<std::size_t>(k)] = vn_[slot];
        ye3[static_cast<std::size_t>(k)] = ve_[slot];
        yv3[static_cast<std::size_t>(k)] = vv_[slot];
      }
      Spline(kp_, yn3, &y3);
      yn2[static_cast<std::size_t>(j)] = Splint(kp_, yn3, y3, kp);
      Spline(kp_, ye3, &y3);
      ye2[static_cast<std::size_t>(j)] = Splint(kp_, ye3, y3, kp);
      Spline(kp_, yv3, &y3);
      yv2[static_cast<std::size_t>(j)] = Splint(kp_, yv3, y3, kp);
    }
    Spline(alat_, yn2, &y2);
    yn1[static_cast<std::size_t>(i)] = Splint(alat_, yn2, y2, alat_deg);
    Spline(alat_, ye2, &y2);
    ye1[static_cast<std::size_t>(i)] = Splint(alat_, ye2, y2, alat_deg);
    Spline(alat_, yv2, &y2);
    yv1[static_cast<std::size_t>(i)] = Splint(alat_, yv2, y2, alat_deg);
  }
  SapsDrift drift;
  Spline(mlt_, yn1, &y1);
  drift.north = Splint(mlt_, yn1, y1, mlt_hours);
  Spline(mlt_, ye1, &y1);
  drift.east = Splint(mlt_, ye1, y1, mlt_hours);
  Spline(mlt_, yv1, &y1);
  drift.vertical = Splint(mlt_, yv1, y1, mlt_hours);
  return drift;
}

}  // namespace tiegcm
