#include "regrid.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>

namespace tiegcm {
namespace {

constexpr double kRad = 0.0174532925199432955;

std::array<double, 3> Unit3(const double lon_deg, const double lat_deg) {
  const double la = lon_deg * kRad;
  const double phi = lat_deg * kRad;
  const double c = std::cos(phi);
  return {c * std::cos(la), c * std::sin(la), std::sin(phi)};
}

// ESMF bilinear regridding (esmf_RegridEntry) parameterizes not in the lon-lat plane,
// but on the **bilinear surface through the unit vectors of the four source vertices**:
// solving for P(s,t) collinear with the destination unit vector, with weights still
// (1-s)(1-t), s(1-t), st, (1-s)t. Planar fractions differ from this by up to 2.8e-3 cells
// (=0.007 deg position offset; polar ped/hall scale heights are only a few km in latitude,
// so field values can differ by 0.36 relative). Using surface parameters aligns (fx, fy)
// with ESMF to 1e-8 cells across all 7851 destination points of the magnetic grid (doc 20 sec 6.91).
// Initial guess is the planar fraction (in the same cell, inside the basin of convergence),
// with a fixed iteration count -- Newton's method jitters at ~1e-14 after convergence, so a
// fixed count ensures every rank produces the exact same number for the same cell.
void SurfaceParams(const std::array<double, 3>& c00,
                   const std::array<double, 3>& c10,
                   const std::array<double, 3>& c11,
                   const std::array<double, 3>& c01,
                   const std::array<double, 3>& dd, double* s, double* t) {
  double ss = *s;
  double tt = *t;
  for (int iter = 0; iter < 8; ++iter) {
    std::array<double, 3> p{}, ds{}, dt{};
    for (int q = 0; q < 3; ++q) {
      p[q] = (1.0 - ss) * (1.0 - tt) * c00[q] + ss * (1.0 - tt) * c10[q] +
             ss * tt * c11[q] + (1.0 - ss) * tt * c01[q];
      ds[q] = -(1.0 - tt) * c00[q] + (1.0 - tt) * c10[q] + tt * c11[q] -
              tt * c01[q];
      dt[q] = -(1.0 - ss) * c00[q] - ss * c10[q] + ss * c11[q] +
              (1.0 - ss) * c01[q];
    }
    const double pn = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    if (!(pn > 0.0)) return;
    std::array<double, 3> r{}, a{}, b{};
    for (int q = 0; q < 3; ++q) {
      const int q1 = (q + 1) % 3, q2 = (q + 2) % 3;
      r[q] = (p[q1] / pn) * dd[q2] - (p[q2] / pn) * dd[q1];
      a[q] = ds[q1] * dd[q2] - ds[q2] * dd[q1];
      b[q] = dt[q1] * dd[q2] - dt[q2] * dd[q1];
    }
    const double a11 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    const double a12 = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const double a22 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
    const double b1 = -(a[0] * r[0] + a[1] * r[1] + a[2] * r[2]);
    const double b2 = -(b[0] * r[0] + b[1] * r[1] + b[2] * r[2]);
    const double det = a11 * a22 - a12 * a12;
    if (std::fabs(det) < 1e-300) return;
    const double step_s = (b1 * a22 - b2 * a12) / det;
    const double step_t = (a11 * b2 - a12 * b1) / det;
    ss += step_s;
    tt += step_t;
    if (!std::isfinite(ss) || !std::isfinite(tt)) return;
  }
  *s = ss;
  *t = tt;
}

bool IsRegular(int nlon, int nlat, std::span<const double> lon,
               std::span<const double> lat) {
  auto at = [nlon](int i, int j) { return j * nlon + i; };
  for (int i = 0; i < nlon; ++i) {
    if (i > 0 && !(lon[i] > lon[i - 1])) return false;
    for (int j = 0; j < nlat; ++j) {
      if (lon[at(i, j)] != lon[i]) return false;
      if (lat[at(i, j)] != lat[j * nlon]) return false;
    }
  }
  for (int j = 1; j < nlat; ++j) {
    if (!(lat[j * nlon] > lat[(j - 1) * nlon])) return false;
  }
  return nlon >= 2 && nlat >= 2;
}

void LocateRegular(const std::vector<double>& lon,
                   const std::vector<double>& lat, double x, double y, int* i0,
                   int* j0, double* fx, double* fy, int* pole_row,
                   double* ring_w) {
  const int nlon = static_cast<int>(lon.size());
  const int nlat = static_cast<int>(lat.size());
  *pole_row = -1;
  *ring_w = 0.0;

  // Longitude bracket: fold destination longitude into [lon.front(), lon.front()+360), then
  // binary search. Returns the east neighbor's longitude (+360 on the seam cell so the unit
  // vector is unchanged while surface parameterization remains continuous).
  auto lon_bracket = [&](double xx_in, int* ilo, int* ihi,
                         double* f) -> double {
    const double span0 = lon.front() + 360.0;
    double xx = xx_in;
    while (xx < lon.front()) xx += 360.0;
    while (xx >= span0) xx -= 360.0;
    if (xx >= lon.back()) {
      *ilo = nlon - 1;
      *ihi = 0;
      *f = (xx - lon.back()) / (span0 - lon.back());
      return lon.front() + 360.0;
    }
    int ilo0 = 0;
    int ihi0 = nlon - 1;
    while (ihi0 - ilo0 > 1) {
      const int mid = (ilo0 + ihi0) / 2;
      if (lon[mid] <= xx)
        ilo0 = mid;
      else
        ihi0 = mid;
    }
    *ilo = ilo0;
    *ihi = ihi0;
    *f = (xx - lon[ilo0]) / (lon[ihi0] - lon[ilo0]);
    return lon[*ihi];
  };

  // The source is a node grid with no nodes poleward of the outermost two latitude rings.
  // ESMF handles this by adding a "pole node" at +/-90 whose value equals the zonal ring
  // mean of the outermost latitude ring, then doing normal bilinear interpolation -- both
  // the ring-mean blend weight and the longitude fraction are surface parameters of this
  // **degenerate cell**, not a linear latitude ratio (sec 6.95 pinned the structure, sec 6.97
  // added this: linear ratio still differed by 2e-4 at those six points, ~1e-5 in field values).
  if (y > lat.back() || y < lat.front()) {
    const bool north = (y > lat.back());
    const int je = north ? nlat - 1 : 0;
    const double edge = lat[je];
    const double den = north ? (90.0 - edge) : (edge + 90.0);
    *ring_w = den > 0.0 ? (north ? (y - edge) / den : (edge - y) / den) : 1.0;
    *pole_row = je;
    // Degenerate cell: south (north) edge is two nodes on the outermost ring; north (south)
    // edge has both vertices collapsed to the pole.
    int ilo = 0;
    int ihi = 0;
    double s = 0.0;
    const double lon_e = lon_bracket(x, &ilo, &ihi, &s);
    const double t = *ring_w;
    *i0 = ilo;
    // Both longitude parameter and pole fraction for the destination point come from surface params.
    double ss = s;
    double tt = t;
    const std::array<double, 3> pole = Unit3(0.0, north ? 90.0 : -90.0);
    SurfaceParams(Unit3(lon[ilo], edge), Unit3(lon_e, edge), pole, pole,
                  Unit3(x, y), &ss, &tt);
    *fx = ss;
    *ring_w = std::clamp(tt, 0.0, 1.0);
    // Bilinear half uses the outermost latitude ring itself: (j0=nlat-2, fy=1) for NH, (j0=0, fy=0) for SH.
    *j0 = north ? nlat - 2 : 0;
    *fy = north ? 1.0 : 0.0;
    return;
  }

  int jlo = 0;
  int jhi = nlat - 1;
  while (jhi - jlo > 1) {
    const int mid = (jlo + jhi) / 2;
    if (lat[mid] <= y)
      jlo = mid;
    else
      jhi = mid;
  }
  *j0 = jlo;
  *fy = (y - lat[jlo]) / (lat[jhi] - lat[jlo]);

  int ilo = 0;
  int ihi = 0;
  double f = 0.0;
  const double lon_e = lon_bracket(x, &ilo, &ihi, &f);
  *i0 = ilo;
  *fx = f;
  SurfaceParams(Unit3(lon[ilo], lat[jlo]), Unit3(lon_e, lat[jlo]),
                Unit3(lon_e, lat[jhi]), Unit3(lon[ilo], lat[jhi]), Unit3(x, y),
                fx, fy);
}

auto vec = [](const double lon_deg, const double lat_deg) {
  return Unit3(lon_deg, lat_deg);
};

// Solve spherical bilinear parameters (s, t) inside quad (c00, c10, c11, c01)
// for destination unit vector dd, using an orthonormal tangent basis (e1, e2)
// orthogonal to dd. Checks same hemisphere and residual <= 1e-8, permitting
// [-0.05, 1.05] slight overshoot on curved/concave boundary quads.
bool SolveSphereCell(const std::array<double, 3>& c00,
                     const std::array<double, 3>& c10,
                     const std::array<double, 3>& c11,
                     const std::array<double, 3>& c01,
                     const std::array<double, 3>& dd, double* s_out,
                     double* t_out, double* overshoot_out) {
  const std::array<double, 3> up = std::fabs(dd[2]) < 0.9
                                       ? std::array<double, 3>{0.0, 0.0, 1.0}
                                       : std::array<double, 3>{1.0, 0.0, 0.0};
  std::array<double, 3> e1 = {up[1] * dd[2] - up[2] * dd[1],
                              up[2] * dd[0] - up[0] * dd[2],
                              up[0] * dd[1] - up[1] * dd[0]};
  const double n1 = std::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
  if (!(n1 > 0.0)) return false;
  e1[0] /= n1;
  e1[1] /= n1;
  e1[2] /= n1;
  const std::array<double, 3> e2 = {dd[1] * e1[2] - dd[2] * e1[1],
                                    dd[2] * e1[0] - dd[0] * e1[2],
                                    dd[0] * e1[1] - dd[1] * e1[0]};
  auto dot = [](const std::array<double, 3>& a,
                const std::array<double, 3>& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  };

  double ss = 0.5;
  double tt = 0.5;
  for (int iter = 0; iter < 10; ++iter) {
    std::array<double, 3> p{}, ds{}, dt{};
    for (int q = 0; q < 3; ++q) {
      p[q] = (1.0 - ss) * (1.0 - tt) * c00[q] + ss * (1.0 - tt) * c10[q] +
             ss * tt * c11[q] + (1.0 - ss) * tt * c01[q];
      ds[q] = -(1.0 - tt) * c00[q] + (1.0 - tt) * c10[q] + tt * c11[q] -
              tt * c01[q];
      dt[q] = -(1.0 - ss) * c00[q] - ss * c10[q] + ss * c11[q] +
              (1.0 - ss) * c01[q];
    }
    const double f1 = dot(p, e1);
    const double f2 = dot(p, e2);
    const double j11 = dot(ds, e1), j12 = dot(dt, e1);
    const double j21 = dot(ds, e2), j22 = dot(dt, e2);
    const double det = j11 * j22 - j12 * j21;
    if (std::fabs(det) < 1e-18) return false;
    const double dss = -(f1 * j22 - f2 * j12) / det;
    const double dtt = -(j11 * f2 - j21 * f1) / det;
    ss += dss;
    tt += dtt;
    if (!std::isfinite(ss) || !std::isfinite(tt)) return false;
    if (std::fabs(dss) < 1e-13 && std::fabs(dtt) < 1e-13) break;
  }
  std::array<double, 3> p{};
  for (int q = 0; q < 3; ++q) {
    p[q] = (1.0 - ss) * (1.0 - tt) * c00[q] + ss * (1.0 - tt) * c10[q] +
           ss * tt * c11[q] + (1.0 - ss) * tt * c01[q];
  }
  if (!(dot(p, dd) > 0.5)) return false;
  if (std::hypot(dot(p, e1), dot(p, e2)) > 1e-8) return false;
  if (ss < -0.05 || ss > 1.05 || tt < -0.05 || tt > 1.05) return false;
  *s_out = ss;
  *t_out = tt;
  *overshoot_out = std::max({0.0, -ss, ss - 1.0, -tt, tt - 1.0});
  return true;
}

class CurvilinearLocator {
 public:
  CurvilinearLocator(int nlon, int nlat, std::span<const double> lon,
                     std::span<const double> lat)
      : nlon_(nlon), nlat_(nlat) {
    const std::size_t npts = static_cast<std::size_t>(nlon) * nlat;
    src_u_.resize(npts);
    for (std::size_t q = 0; q < npts; ++q) {
      src_u_[q] = Unit3(lon[q], lat[q]);
    }
    for (int i = 0; i < nlon; ++i) {
      south_lat_ += lat[static_cast<std::size_t>(i)];
      north_lat_ += lat[static_cast<std::size_t>(nlat - 1) * nlon + i];
    }
    south_lat_ /= nlon;
    north_lat_ /= nlon;

    cells_.resize(static_cast<std::size_t>(nlon) * (nlat - 1));
    buckets_.resize(kNLonBins * kNLatBins);
    for (int j = 0; j < nlat - 1; ++j) {
      for (int i = 0; i < nlon; ++i) {
        const int ie = (i + 1) % nlon;
        const auto& p00 = src_u_[static_cast<std::size_t>(j) * nlon + i];
        const auto& p10 = src_u_[static_cast<std::size_t>(j) * nlon + ie];
        const auto& p11 = src_u_[static_cast<std::size_t>(j + 1) * nlon + ie];
        const auto& p01 = src_u_[static_cast<std::size_t>(j + 1) * nlon + i];
        std::array<double, 3> c = {p00[0] + p10[0] + p11[0] + p01[0],
                                   p00[1] + p10[1] + p11[1] + p01[1],
                                   p00[2] + p10[2] + p11[2] + p01[2]};
        const double cn = std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
        const int cid = j * nlon + i;
        if (!(cn > 1e-12)) {
          cells_[cid] = {{1.0, 0.0, 0.0}, -1.0};
          for (auto& b : buckets_) b.push_back(cid);
          continue;
        }
        c[0] /= cn;
        c[1] /= cn;
        c[2] /= cn;
        double min_dot = 1.0;
        for (const auto& p : {p00, p10, p11, p01}) {
          min_dot = std::min(min_dot, c[0] * p[0] + c[1] * p[1] + c[2] * p[2]);
        }
        const double ang = std::acos(std::clamp(min_dot, -1.0, 1.0));
        const double cap_ang =
            std::min(3.14159265358979323846, ang * 1.4 + 0.02);
        cells_[cid] = {c, std::cos(cap_ang)};

        const double clat = std::asin(std::clamp(c[2], -1.0, 1.0)) / kRad;
        const double clon = std::atan2(c[1], c[0]) / kRad;
        const double dlat = cap_ang / kRad;
        const int jb0 = LatBin(clat - dlat);
        const int jb1 = LatBin(clat + dlat);
        if (clat - dlat <= -85.0 || clat + dlat >= 85.0) {
          for (int jb = jb0; jb <= jb1; ++jb) {
            for (int ib = 0; ib < kNLonBins; ++ib) {
              buckets_[jb * kNLonBins + ib].push_back(cid);
            }
          }
        } else {
          const double dlon = std::min(
              180.0,
              dlat / std::max(0.05, std::cos((std::fabs(clat) + dlat) * kRad)));
          const int ib0 =
              static_cast<int>(std::floor((clon - dlon + 180.0) / 5.0));
          const int ib1 =
              static_cast<int>(std::floor((clon + dlon + 180.0) / 5.0));
          for (int jb = jb0; jb <= jb1; ++jb) {
            for (int ib = ib0; ib <= ib1; ++ib) {
              const int iw = ((ib % kNLonBins) + kNLonBins) % kNLonBins;
              buckets_[jb * kNLonBins + iw].push_back(cid);
            }
          }
        }
      }
    }
  }

  void Locate(double x, double y, int* i0, int* j0, double* fx, double* fy,
              int* pole_row, double* ring_w) const {
    *pole_row = -1;
    *ring_w = 0.0;
    const auto dd = Unit3(x, y);
    double best_ov = 1e9;
    double best_s = 0.0;
    double best_t = 0.0;
    int best_cid = -1;

    auto try_cell = [&](int cid) -> bool {
      const auto& ci = cells_[cid];
      if (ci.center[0] * dd[0] + ci.center[1] * dd[1] + ci.center[2] * dd[2] <
          ci.cos_radius) {
        return false;
      }
      const int j = cid / nlon_;
      const int i = cid % nlon_;
      const int ie = (i + 1) % nlon_;
      double s = 0.0;
      double t = 0.0;
      double ov = 0.0;
      if (SolveSphereCell(src_u_[static_cast<std::size_t>(j) * nlon_ + i],
                          src_u_[static_cast<std::size_t>(j) * nlon_ + ie],
                          src_u_[static_cast<std::size_t>(j + 1) * nlon_ + ie],
                          src_u_[static_cast<std::size_t>(j + 1) * nlon_ + i],
                          dd, &s, &t, &ov)) {
        if (ov < best_ov) {
          best_ov = ov;
          best_s = s;
          best_t = t;
          best_cid = cid;
          if (ov == 0.0) return true;
        }
      }
      return false;
    };

    const int jb = LatBin(y);
    const int ib = LonBin(x);
    for (int cid : buckets_[jb * kNLonBins + ib]) {
      if (try_cell(cid)) break;
    }
    if (best_cid < 0) {
      for (int cid = 0; cid < static_cast<int>(cells_.size()); ++cid) {
        if (try_cell(cid)) break;
      }
    }
    if (best_cid >= 0) {
      *i0 = best_cid % nlon_;
      *j0 = best_cid / nlon_;
      *fx = best_s;
      *fy = best_t;
      return;
    }
    *pole_row = (std::fabs(y - south_lat_) <= std::fabs(y - north_lat_))
                    ? 0
                    : nlat_ - 1;
    *ring_w = 1.0;
  }

 private:
  static constexpr int kNLonBins = 72;
  static constexpr int kNLatBins = 36;
  struct CellCap {
    std::array<double, 3> center;
    double cos_radius;
  };
  static int LatBin(double lat) {
    return std::clamp(static_cast<int>(std::floor((lat + 90.0) / 5.0)), 0,
                      kNLatBins - 1);
  }
  static int LonBin(double lon) {
    double l = std::fmod(lon + 180.0, 360.0);
    if (l < 0.0) l += 360.0;
    return std::clamp(static_cast<int>(std::floor(l / 5.0)), 0, kNLonBins - 1);
  }

  int nlon_ = 0;
  int nlat_ = 0;
  double south_lat_ = 0.0;
  double north_lat_ = 0.0;
  std::vector<std::array<double, 3>> src_u_;
  std::vector<CellCap> cells_;
  std::vector<std::vector<int>> buckets_;
};

}  // namespace

RegridMap BuildBilinearMap(int src_nlon, int src_nlat,
                           std::span<const double> src_lon_deg,
                           std::span<const double> src_lat_deg,
                           std::span<const double> dst_lon_deg,
                           std::span<const double> dst_lat_deg) {
  RegridMap map;
  map.src_nlon = src_nlon;
  map.src_nlat = src_nlat;
  map.n_dst = static_cast<int>(dst_lon_deg.size());
  map.pole_row.assign(map.n_dst, -1);
  map.i0.assign(map.n_dst, 0);
  map.j0.assign(map.n_dst, 0);
  map.fx.assign(map.n_dst, 0.0);
  map.fy.assign(map.n_dst, 0.0);
  map.ring_w.assign(map.n_dst, 0.0);
  if (src_nlon < 2 || src_nlat < 2 || map.n_dst == 0) return map;

  const bool regular = IsRegular(src_nlon, src_nlat, src_lon_deg, src_lat_deg);
  std::vector<double> lon_1d;
  std::vector<double> lat_1d;
  std::unique_ptr<CurvilinearLocator> curvi;
  if (regular) {
    lon_1d.assign(src_lon_deg.begin(), src_lon_deg.begin() + src_nlon);
    lat_1d.resize(src_nlat);
    for (int j = 0; j < src_nlat; ++j) lat_1d[j] = src_lat_deg[j * src_nlon];
  } else {
    curvi = std::make_unique<CurvilinearLocator>(src_nlon, src_nlat,
                                                 src_lon_deg, src_lat_deg);
  }
  for (int d = 0; d < map.n_dst; ++d) {
    int i0 = 0;
    int j0 = 0;
    int pole = -1;
    double fx = 0.0;
    double fy = 0.0;
    double ring_w = 0.0;
    if (regular) {
      LocateRegular(lon_1d, lat_1d, dst_lon_deg[d], dst_lat_deg[d], &i0, &j0,
                    &fx, &fy, &pole, &ring_w);
    } else {
      curvi->Locate(dst_lon_deg[d], dst_lat_deg[d], &i0, &j0, &fx, &fy, &pole,
                    &ring_w);
    }
    if (regular && pole < 0) {
      while (fy >= 1.0 && j0 + 1 < src_nlat) {
        fy -= 1.0;
        ++j0;
      }
      while (fy < 0.0 && j0 > 0) {
        fy += 1.0;
        --j0;
      }
      while (fx >= 1.0) {
        fx -= 1.0;
        i0 = (i0 + 1) % src_nlon;
      }
      while (fx < 0.0) {
        fx += 1.0;
        i0 = (i0 - 1 + src_nlon) % src_nlon;
      }
    }
    map.pole_row[d] = pole;
    map.ring_w[d] = ring_w;
    map.i0[d] = i0;
    map.j0[d] = j0;
    map.fx[d] = fx;
    map.fy[d] = fy;
  }
  return map;
}

// Apply nlev_out levels at one destination point and blend in the zonal ring mean
// for polar-ring points. `src_stride` is the column stride of src (may exceed
// map.src_nlon to read directly from the array with periodic columns), and
// `k_first` is the first source level to use.
static void ApplyPoint(const RegridMap& map, int d, int src_stride,
                       int src_nlev, int k_first, int nlev_out,
                       const double* src, double* dst) {
  const int nlon = map.src_nlon;
  const int nlat = map.src_nlat;
  const std::size_t colstep = static_cast<std::size_t>(src_stride) * src_nlev;
  const int pole = map.pole_row[d];
  const double ring_w = map.ring_w[d];
  const bool pure_ring = pole >= 0 && ring_w >= 1.0;
  const int i0 = map.i0[d];
  const int i1 = (i0 + 1) % nlon;
  const int j0 = map.j0[d];
  const int j1 = std::min(j0 + 1, nlat - 1);
  const double lo_f = (pole < 0) ? -0.05 : 0.0;
  const double hi_f = (pole < 0) ? 1.05 : 1.0;
  const double fx = std::clamp(map.fx[d], lo_f, hi_f);
  const double fy = std::clamp(map.fy[d], lo_f, hi_f);
  const double w00 = (1.0 - fx) * (1.0 - fy);
  const double w10 = fx * (1.0 - fy);
  const double w11 = fx * fy;
  const double w01 = (1.0 - fx) * fy;
  const std::size_t base = static_cast<std::size_t>(k_first);
  const std::size_t b00 =
      j0 * colstep + static_cast<std::size_t>(i0) * src_nlev + base;
  const std::size_t b10 =
      j0 * colstep + static_cast<std::size_t>(i1) * src_nlev + base;
  const std::size_t b11 =
      j1 * colstep + static_cast<std::size_t>(i1) * src_nlev + base;
  const std::size_t b01 =
      j1 * colstep + static_cast<std::size_t>(i0) * src_nlev + base;
  const std::size_t b_ring =
      static_cast<std::size_t>(pole) * colstep + base;  // unused when pole < 0
  if (pure_ring) {
    const double inv_nlon = 1.0 / nlon;
    std::fill_n(dst, nlev_out, 0.0);
    for (int i = 0; i < nlon; ++i) {
      const double* __restrict__ rp = src + b_ring + i * src_nlev;
#pragma GCC ivdep
      for (int k = 0; k < nlev_out; ++k) {
        dst[k] += rp[k];
      }
    }
#pragma GCC ivdep
    for (int k = 0; k < nlev_out; ++k) {
      dst[k] *= inv_nlon;
    }
    return;
  }
  const double* __restrict__ s00 = src + b00;
  const double* __restrict__ s10 = src + b10;
  const double* __restrict__ s11 = src + b11;
  const double* __restrict__ s01 = src + b01;
  if (pole < 0) {
#pragma GCC ivdep
    for (int k = 0; k < nlev_out; ++k) {
      dst[k] = w00 * s00[k] + w10 * s10[k] + w11 * s11[k] + w01 * s01[k];
    }
  } else {
    const double inv_nlon = 1.0 / nlon;
    const double one_m_rw = 1.0 - ring_w;
    for (int k = 0; k < nlev_out; ++k) {
      const double v =
          w00 * s00[k] + w10 * s10[k] + w11 * s11[k] + w01 * s01[k];
      double sum = 0.0;
      for (int i = 0; i < nlon; ++i) sum += src[b_ring + i * src_nlev + k];
      dst[k] = ring_w * (sum * inv_nlon) + one_m_rw * v;
    }
  }
}

void ApplyRegrid(const RegridMap& map, int nlev, std::span<const double> src,
                 std::span<double> dst) {
  const double* s = src.data();
  double* d = dst.data();
  for (int q = 0; q < map.n_dst; ++q) {
    ApplyPoint(map, q, map.src_nlon, nlev, 0, nlev, s,
               d + static_cast<std::size_t>(q) * nlev);
  }
}

void ApplyRegridRect(const RegridMap& map, int src_stride, int src_nlev,
                     int k_first, int nlev_out, int i_first, int i_last,
                     int j_first, int j_last, std::span<const double> src,
                     std::span<double> dst) {
  const int ncol = map.dst_nlon > 0 ? map.dst_nlon : map.n_dst;
  const double* s = src.data();
  double* d = dst.data();
  std::size_t out = 0;
  for (int j = j_first; j <= j_last; ++j) {
    for (int i = i_first; i <= i_last; ++i, ++out) {
      ApplyPoint(map, (j - 1) * ncol + (i - 1), src_stride, src_nlev, k_first,
                 nlev_out, s, d + out * static_cast<std::size_t>(nlev_out));
    }
  }
}

void ApplyRegridRectBatch(const RegridMap& map, int src_stride, int src_nlev,
                          int k_first, int nlev_out, int i_first, int i_last,
                          int j_first, int j_last, int nfields,
                          const double* const* srcs, double* const* dsts) {
  const int ncol = map.dst_nlon > 0 ? map.dst_nlon : map.n_dst;
  const int nlon = map.src_nlon;
  const int nlat = map.src_nlat;
  const std::size_t colstep = static_cast<std::size_t>(src_stride) * src_nlev;
  const std::size_t base = static_cast<std::size_t>(k_first);
  const double inv_nlon = 1.0 / nlon;

  // Polar zonal mean depends only on the source polar row (pole = 0 or nlat - 1); compute
  // once on demand and reuse across all near-pole destination points, avoiding repeated
  // strided full-ring sums for hundreds of near-pole magnetic grid points (summation order
  // ii=0..nlon-1 is bitwise identical).
  static thread_local std::vector<double> ring_cache;
  const std::size_t ring_stride =
      static_cast<std::size_t>(nfields) * static_cast<std::size_t>(nlev_out);
  ring_cache.resize(2 * ring_stride);
  int cached_pole[2] = {-1, -1};
  auto get_ring = [&](int pole_row) -> const double* {
    const int slot = (pole_row == 0) ? 0 : 1;
    double* dst_ring =
        ring_cache.data() + static_cast<std::size_t>(slot) * ring_stride;
    if (cached_pole[slot] != pole_row) {
      const std::size_t b_ring =
          static_cast<std::size_t>(pole_row) * colstep + base;
      for (int f = 0; f < nfields; ++f) {
        const double* src = srcs[f];
        double* __restrict__ dp =
            dst_ring + static_cast<std::size_t>(f) * nlev_out;
        std::fill_n(dp, nlev_out, 0.0);
        for (int ii = 0; ii < nlon; ++ii) {
          const double* __restrict__ rp =
              src + b_ring + static_cast<std::size_t>(ii) * src_nlev;
#pragma GCC ivdep
          for (int k = 0; k < nlev_out; ++k) {
            dp[k] += rp[k];
          }
        }
#pragma GCC ivdep
        for (int k = 0; k < nlev_out; ++k) {
          dp[k] *= inv_nlon;
        }
      }
      cached_pole[slot] = pole_row;
    }
    return dst_ring;
  };

  std::size_t out = 0;
  for (int j = j_first; j <= j_last; ++j) {
    const int row_off = (j - 1) * ncol;
    for (int i = i_first; i <= i_last; ++i, ++out) {
      const int d = row_off + (i - 1);
      const int pole = map.pole_row[d];
      const double ring_w = map.ring_w[d];
      const bool pure_ring = pole >= 0 && ring_w >= 1.0;
      const int i0 = map.i0[d];
      const int i1 = (i0 + 1) % nlon;
      const int j0 = map.j0[d];
      const int j1 = std::min(j0 + 1, nlat - 1);
      const double lo_f = (pole < 0) ? -0.05 : 0.0;
      const double hi_f = (pole < 0) ? 1.05 : 1.0;
      const double fx = std::clamp(map.fx[d], lo_f, hi_f);
      const double fy = std::clamp(map.fy[d], lo_f, hi_f);
      const double w00 = (1.0 - fx) * (1.0 - fy);
      const double w10 = fx * (1.0 - fy);
      const double w11 = fx * fy;
      const double w01 = (1.0 - fx) * fy;
      const std::size_t b00 =
          j0 * colstep + static_cast<std::size_t>(i0) * src_nlev + base;
      const std::size_t b10 =
          j0 * colstep + static_cast<std::size_t>(i1) * src_nlev + base;
      const std::size_t b11 =
          j1 * colstep + static_cast<std::size_t>(i1) * src_nlev + base;
      const std::size_t b01 =
          j1 * colstep + static_cast<std::size_t>(i0) * src_nlev + base;
      const std::size_t dst_off = out * static_cast<std::size_t>(nlev_out);

      if (pure_ring) {
        const double* rm = get_ring(pole);
        for (int f = 0; f < nfields; ++f) {
          std::copy_n(rm + static_cast<std::size_t>(f) * nlev_out, nlev_out,
                      dsts[f] + dst_off);
        }
      } else if (pole < 0) {
        for (int f = 0; f < nfields; ++f) {
          const double* src = srcs[f];
          const double* __restrict__ s00 = src + b00;
          const double* __restrict__ s10 = src + b10;
          const double* __restrict__ s11 = src + b11;
          const double* __restrict__ s01 = src + b01;
          double* __restrict__ dp = dsts[f] + dst_off;
#pragma GCC ivdep
          for (int k = 0; k < nlev_out; ++k) {
            dp[k] = w00 * s00[k] + w10 * s10[k] + w11 * s11[k] + w01 * s01[k];
          }
        }
      } else {
        const double one_m_rw = 1.0 - ring_w;
        const double* rm = get_ring(pole);
        for (int f = 0; f < nfields; ++f) {
          const double* src = srcs[f];
          const double* __restrict__ s00 = src + b00;
          const double* __restrict__ s10 = src + b10;
          const double* __restrict__ s11 = src + b11;
          const double* __restrict__ s01 = src + b01;
          const double* __restrict__ rmf =
              rm + static_cast<std::size_t>(f) * nlev_out;
          double* __restrict__ dp = dsts[f] + dst_off;
#pragma GCC ivdep
          for (int k = 0; k < nlev_out; ++k) {
            const double v =
                w00 * s00[k] + w10 * s10[k] + w11 * s11[k] + w01 * s01[k];
            dp[k] = ring_w * rmf[k] + one_m_rw * v;
          }
        }
      }
    }
  }
}

std::expected<std::shared_ptr<DynamoRoutes>, std::string> OpenDynamoRoutes(
    const int nlon, const int nlat, const int nmlev, const int nmlon,
    const int nmlat, const int out_nlon, const int out_nlat,
    const std::span<const double> geo_lon_deg,
    const std::span<const double> geo_lat_deg,
    const std::span<const double> mag_lon_deg,
    const std::span<const double> mag_lat_deg,
    const std::span<const double> dest_lon_deg,
    const std::span<const double> dest_lat_deg) {
  const int nmlonp1 = nmlon + 1;
  const std::size_t nmag =
      static_cast<std::size_t>(nmlonp1) * static_cast<std::size_t>(nmlat);
  const std::size_t nout =
      static_cast<std::size_t>(out_nlon) * static_cast<std::size_t>(out_nlat);
  if (nlon < 2 || nlat < 2 || nmlev < 1 || nmlon < 2 || nmlat < 2 ||
      out_nlon < 2 || out_nlat < 2 ||
      geo_lon_deg.size() != static_cast<std::size_t>(nlon) ||
      geo_lat_deg.size() != static_cast<std::size_t>(nlat) ||
      mag_lon_deg.size() != nmag || mag_lat_deg.size() != nmag ||
      dest_lon_deg.size() != nout || dest_lat_deg.size() != nout) {
    return std::unexpected("OpenDynamoRoutes: 网格尺寸不符");
  }
  auto routes = std::make_shared<DynamoRoutes>();
  routes->nlon = nlon;
  routes->nlat = nlat;
  routes->nmlev = nmlev;
  routes->nmlon = nmlon;
  routes->nmlat = nmlat;
  routes->nmlonp1 = nmlonp1;
  routes->out_nlon = out_nlon;
  routes->out_nlat = out_nlat;

  std::vector<double> geo2d_lon(static_cast<std::size_t>(nlon) * nlat);
  std::vector<double> geo2d_lat(geo2d_lon.size());
  for (int j = 0; j < nlat; ++j) {
    for (int i = 0; i < nlon; ++i) {
      geo2d_lon[static_cast<std::size_t>(j) * nlon + i] = geo_lon_deg[i];
      geo2d_lat[static_cast<std::size_t>(j) * nlon + i] = geo_lat_deg[j];
    }
  }
  routes->geo2mag = BuildBilinearMap(nlon, nlat, geo2d_lon, geo2d_lat,
                                     mag_lon_deg, mag_lat_deg);
  routes->geo2mag.dst_nlon = nmlonp1;

  std::vector<double> mag_src_lon(static_cast<std::size_t>(nmlon) * nmlat);
  std::vector<double> mag_src_lat(mag_src_lon.size());
  for (int j = 0; j < nmlat; ++j) {
    for (int i = 0; i < nmlon; ++i) {
      const std::size_t from = static_cast<std::size_t>(j) * nmlonp1 + i;
      const std::size_t to = static_cast<std::size_t>(j) * nmlon + i;
      mag_src_lon[to] = mag_lon_deg[from];
      mag_src_lat[to] = mag_lat_deg[from];
    }
  }
  routes->mag2geo = BuildBilinearMap(nmlon, nmlat, mag_src_lon, mag_src_lat,
                                     dest_lon_deg, dest_lat_deg);
  routes->mag2geo.dst_nlon = out_nlon;
  return routes;
}

const RegridMap* OwnGeoToMag(const DynamoRoutes& routes) {
  return &routes.geo2mag;
}

void GeoToMag(const DynamoRoutes& routes, const int nlev,
              const std::span<const double> src, const std::span<double> dst) {
  const std::size_t nsrc =
      static_cast<std::size_t>(routes.nlon) * routes.nlat * nlev;
  const std::size_t ndst =
      static_cast<std::size_t>(routes.nmlonp1) * routes.nmlat * nlev;
  if (nlev != routes.nmlev || src.size() != nsrc || dst.size() != ndst) return;
  ApplyRegrid(routes.geo2mag, nlev, src, dst);
}

void GeoToMag2d(const DynamoRoutes& routes, const std::span<const double> src,
                const std::span<double> dst) {
  const std::size_t nsrc = static_cast<std::size_t>(routes.nlon) * routes.nlat;
  const std::size_t ndst =
      static_cast<std::size_t>(routes.nmlonp1) * routes.nmlat;
  if (src.size() != nsrc || dst.size() != ndst) return;
  ApplyRegrid(routes.geo2mag, 1, src, dst);
}

void MagToGeo(const DynamoRoutes& routes, const int nlev,
              const std::span<const double> src, const std::span<double> dst) {
  const std::size_t nsrc =
      static_cast<std::size_t>(routes.nmlon) * routes.nmlat * nlev;
  const std::size_t ndst =
      static_cast<std::size_t>(routes.out_nlon) * routes.out_nlat * nlev;
  if (nlev != routes.nmlev || src.size() != nsrc || dst.size() != ndst) return;
  ApplyRegrid(routes.mag2geo, nlev, src, dst);
}

void MagToGeoRectFromPadded(const DynamoRoutes& routes, const int i0,
                            const int i1, const int j0, const int j1,
                            const int k_first, const int nlev_out,
                            const std::span<const double> padded_src,
                            const std::span<double> dst) {
  const int ni = i1 - i0 + 1;
  const int nj = j1 - j0 + 1;
  const std::size_t npad =
      static_cast<std::size_t>(routes.nmlonp1) * routes.nmlat * routes.nmlev;
  if (ni <= 0 || nj <= 0 || nlev_out <= 0 || k_first < 0 ||
      k_first + nlev_out > routes.nmlev || padded_src.size() != npad ||
      dst.size() != static_cast<std::size_t>(ni) * nj * nlev_out) {
    return;
  }
  ApplyRegridRect(routes.mag2geo, routes.nmlonp1, routes.nmlev, k_first,
                  nlev_out, i0, i1, j0, j1, padded_src, dst);
}

void MagToGeoRectBatchFromPadded(const DynamoRoutes& routes, const int i0,
                                 const int i1, const int j0, const int j1,
                                 const int k_first, const int nlev_out,
                                 const int nfields, const double* const* srcs,
                                 double* const* dsts) {
  const int ni = i1 - i0 + 1;
  const int nj = j1 - j0 + 1;
  if (ni <= 0 || nj <= 0 || nlev_out <= 0 || k_first < 0 ||
      k_first + nlev_out > routes.nmlev || nfields <= 0) {
    return;
  }
  ApplyRegridRectBatch(routes.mag2geo, routes.nmlonp1, routes.nmlev, k_first,
                       nlev_out, i0, i1, j0, j1, nfields, srcs, dsts);
}

void MagToGeo2dBatchFromMag(const DynamoRoutes& routes, const int i0,
                            const int i1, const int j0, const int j1,
                            const int nfields, const double* const* srcs,
                            double* const* dsts) {
  const int ni = i1 - i0 + 1;
  const int nj = j1 - j0 + 1;
  if (ni <= 0 || nj <= 0 || routes.nmlev < 1 || nfields <= 0) return;
  ApplyRegridRectBatch(routes.mag2geo, routes.nmlonp1, 1, 0, 1, i0, i1, j0, j1,
                       nfields, srcs, dsts);
}

void MagToGeoRect(const DynamoRoutes& routes, const int i0, const int i1,
                  const int j0, const int j1, const int nlev,
                  const std::span<const double> src,
                  const std::span<double> dst) {
  const int ni = i1 - i0 + 1;
  const int nj = j1 - j0 + 1;
  const std::size_t nsrc =
      static_cast<std::size_t>(routes.nmlon) * routes.nmlat * nlev;
  const std::size_t ndst = static_cast<std::size_t>(ni) * nj * nlev;
  if (ni <= 0 || nj <= 0 || nlev != routes.nmlev || src.size() != nsrc ||
      dst.size() != ndst) {
    return;
  }
  ApplyRegridRect(routes.mag2geo, routes.nmlon, nlev, 0, nlev, i0, i1, j0, j1,
                  src, dst);
}

std::optional<std::pair<int, int>> MagToGeoRectSourceRows(
    const DynamoRoutes& routes, const int i0, const int i1, const int j0,
    const int j1) {
  if (i0 < 1 || j0 < 1 || i1 > routes.out_nlon || j1 > routes.out_nlat) {
    return std::nullopt;
  }
  const RegridMap& own = routes.mag2geo;
  int lo = routes.nmlat;
  int hi = -1;
  for (int j = j0; j <= j1; ++j) {
    const int row_base = (j - 1) * routes.out_nlon;
    for (int i = i0; i <= i1; ++i) {
      const std::size_t d = static_cast<std::size_t>(row_base + (i - 1));
      const int js = own.j0[d];
      lo = std::min(lo, js);
      hi = std::max(hi, std::min(js + 1, routes.nmlat - 1));
      const int pole = own.pole_row[d];
      if (pole >= 0) {
        lo = std::min(lo, pole);
        hi = std::max(hi, pole);
      }
    }
  }
  if (hi < lo) return std::nullopt;
  lo = std::max(lo - 2, 0);
  hi = std::min(hi + 2, routes.nmlat - 1);
  return std::make_pair(lo + 1, hi + 1);
}

}  // namespace tiegcm
