#include "regrid.h"

#include <algorithm>
#include <array>
#include <cmath>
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

double Wrap180(double d) {
  while (d > 180.0) d -= 360.0;
  while (d <= -180.0) d += 360.0;
  return d;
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

bool NewtonCell(double lon_sw, double lat_sw, double lon_se, double lat_se,
                double lon_ne, double lat_ne, double lon_nw, double lat_nw,
                double lon_p, double lat_p, double* s, double* t) {
  const double x_se = Wrap180(lon_se - lon_sw);
  const double x_nw = Wrap180(lon_nw - lon_sw);
  const double x_ne = Wrap180(lon_ne - lon_sw);
  const double x_p = Wrap180(lon_p - lon_sw);
  const double y_sw = lat_sw;
  const double bx = x_se;
  const double by = lat_se - y_sw;
  const double cx = x_nw;
  const double cy = lat_nw - y_sw;
  const double dx = x_ne - x_se - x_nw;
  const double dy = lat_ne - lat_se - lat_nw + y_sw;
  const double px = x_p;
  const double py = lat_p - y_sw;
  double ss = 0.5;
  double tt = 0.5;
  for (int iter = 0; iter < 8; ++iter) {
    const double rx = bx * ss + cx * tt + dx * ss * tt - px;
    const double ry = by * ss + cy * tt + dy * ss * tt - py;
    const double jsx = bx + dx * tt;
    const double jsy = by + dy * tt;
    const double jtx = cx + dx * ss;
    const double jty = cy + dy * ss;
    const double det = jsx * jty - jsy * jtx;
    if (std::fabs(det) < 1e-14) return false;
    ss -= (rx * jty - ry * jtx) / det;
    tt -= (jsx * ry - jsy * rx) / det;
  }
  const double rx = bx * ss + cx * tt + dx * ss * tt - px;
  const double ry = by * ss + cy * tt + dy * ss * tt - py;
  if (std::hypot(rx, ry) > 1e-4) return false;
  if (ss < -1e-6 || ss > 1.0 + 1e-6 || tt < -1e-6 || tt > 1.0 + 1e-6) {
    return false;
  }
  *s = std::clamp(ss, 0.0, 1.0);
  *t = std::clamp(tt, 0.0, 1.0);
  return true;
}

void LocateCurvilinear(int nlon, int nlat, std::span<const double> lon,
                       std::span<const double> lat, double x, double y, int* i0,
                       int* j0, double* fx, double* fy, int* pole_row,
                       double* ring_w) {
  auto at = [nlon](int i, int j) { return j * nlon + i; };
  *pole_row = -1;
  *ring_w = 0.0;
  for (int j = 0; j < nlat - 1; ++j) {
    for (int i = 0; i < nlon; ++i) {
      const int ie = (i + 1) % nlon;
      double s = 0.0;
      double t = 0.0;
      if (!NewtonCell(lon[at(i, j)], lat[at(i, j)], lon[at(ie, j)],
                      lat[at(ie, j)], lon[at(ie, j + 1)], lat[at(ie, j + 1)],
                      lon[at(i, j + 1)], lat[at(i, j + 1)], x, y, &s, &t)) {
        continue;
      }
      *i0 = i;
      *j0 = j;
      *fx = s;
      *fy = t;
      // Once the cell is chosen, re-parameterize on ESMF's surface (planar NewtonCell is only for cell search).
      SurfaceParams(vec(lon[at(i, j)], lat[at(i, j)]),
                    vec(lon[at(ie, j)], lat[at(ie, j)]),
                    vec(lon[at(ie, j + 1)], lat[at(ie, j + 1)]),
                    vec(lon[at(i, j + 1)], lat[at(i, j + 1)]), vec(x, y), fx,
                    fy);
      return;
    }
  }
  double south = 0.0;
  double north = 0.0;
  for (int i = 0; i < nlon; ++i) {
    south += lat[at(i, 0)];
    north += lat[at(i, nlat - 1)];
  }
  south /= nlon;
  north /= nlon;
  *pole_row = (std::fabs(y - south) <= std::fabs(y - north)) ? 0 : nlat - 1;
  // Curvilinear grids have no "pole node" (the outermost ring is not a latitude circle),
  // so points outside the grid can only take the full-ring average.
  *ring_w = 1.0;
}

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
  if (regular) {
    lon_1d.assign(src_lon_deg.begin(), src_lon_deg.begin() + src_nlon);
    lat_1d.resize(src_nlat);
    for (int j = 0; j < src_nlat; ++j) lat_1d[j] = src_lat_deg[j * src_nlon];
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
      LocateCurvilinear(src_nlon, src_nlat, src_lon_deg, src_lat_deg,
                        dst_lon_deg[d], dst_lat_deg[d], &i0, &j0, &fx, &fy,
                        &pole, &ring_w);
    }
    // Surface parameters occasionally fall slightly outside [0,1] (when the destination
    // actually lies inside the surface spanned by an adjacent cell's four corners). Fold
    // back into this cell: otherwise the assumption "support = (i0..i0+1)x(j0..j0+1)"
    // fails and inverting weights from ESMF falls back to analytical at those points
    // (all model-output diffs in doc 20 sec 6.97 came from them).
    if (pole < 0) {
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

namespace {

// Assuming ESMF's support at this destination point is the 4 corners of logical cell
// (iL,jL), solve 4 weights from 5 moments and self-check.
// The 4 first-order moments solve in closed form: mi = w10+w11, mj = w01+w11, and mij
// expands to jL*w10 + iL*w01 + (iL+jL+1)*w11, giving w11 = mij - jL*mi - iL*mj.
// The two second-order moments serve only as validation (4 moments for 4 unknowns always
// have a solution; an extra independent moment detects wrong support). `enc_b` selects
// the column-index encoding.
bool SolveEsmfWeights(const WeightMoments& mom, int d, bool enc_b, double iL,
                      double jL, std::array<double, 4>* out) {
  const double m0 = mom.one[d];
  const double mc = enc_b ? mom.col_b[d] : mom.col_a[d];
  const double mx = enc_b ? mom.cross_b[d] : mom.cross_a[d];
  const double mq = enc_b ? mom.colsq_b[d] : mom.colsq_a[d];
  const double mi = mc - iL * m0;
  const double mj = mom.row[d] - jL * m0;
  const double mij = mx - iL * jL * m0;
  const double w11 = mij - jL * mi - iL * mj;
  const double w10 = mi - w11;
  const double w01 = mj - w11;
  const double w00 = m0 - mi - mj + w11;
  const double pred_r2 =
      (w00 + w10) * jL * jL + (w01 + w11) * (jL + 1.0) * (jL + 1.0);
  const double pred_c2 =
      (w00 + w01) * iL * iL + (w10 + w11) * (iL + 1.0) * (iL + 1.0);
  if (std::fabs(mom.rowsq[d] - pred_r2) > 1e-6 ||
      std::fabs(mq - pred_c2) > 1e-6) {
    return false;
  }
  // ESMF permits small negative weights (it extrapolates when the cell corners do not
  // strictly enclose the destination point), so allow +/-5% instead of [0,1]; anything
  // beyond that truly failed to locate.
  constexpr double kLo = -0.05, kHi = 1.05;
  if (!(std::fabs(m0 - 1.0) < 1e-9 && w00 > kLo && w00 < kHi && w10 > kLo &&
        w10 < kHi && w11 > kLo && w11 < kHi && w01 > kLo && w01 < kHi)) {
    return false;
  }
  *out = {w00, w10, w11, w01};
  return true;
}

}  // namespace

int AttachEsmfWeights(RegridMap* map, const WeightMoments& mom) {
  const int n = map->n_dst;
  const int nlon = map->src_nlon;
  map->esmf_w.assign(n, {std::nan(""), 0.0, 0.0, 0.0});
  int ok = 0;
  for (int d = 0; d < n; ++d) {
    if (map->pole_row[d] >= 0) continue;
    const int i0 = map->i0[d];
    const int j0 = map->j0[d];
    if (j0 + 1 >= map->src_nlat) continue;  // northernmost edge cell has no next row
    // On the seam cell, the east neighbor is column 0, whose index is discontinuous under
    // encoding a, so switch to encoding b.
    const bool seam = (i0 == nlon - 1);
    std::array<double, 4> w{};
    if (!SolveEsmfWeights(mom, d, seam,
                          seam ? double((i0 + 1) % nlon) : double(i0),
                          double(j0), &w)) {
      continue;
    }
    map->esmf_w[d] = w;
    ++ok;
  }
  return ok;
}

int DeriveEsmfSupport(RegridMap* map, const WeightMoments& mom) {
  const int n = map->n_dst;
  const int nlon = map->src_nlon;
  const int nlat = map->src_nlat;
  map->esmf_w.assign(n, {std::nan(""), 0.0, 0.0, 0.0});
  map->i0.assign(n, 0);
  map->j0.assign(n, 0);
  map->fx.assign(n, 0.0);
  map->fy.assign(n, 0.0);
  map->pole_row.assign(n, -1);
  map->ring_w.assign(n, 0.0);
  int bad = 0;
  for (int d = 0; d < n; ++d) {
    const double m0 = mom.one[d];
    if (!(m0 > 0.0)) {
      ++bad;
      continue;
    }
    std::array<double, 4> w{};
    bool found = false;
    // Quotients of first-order moments give i0+fx, j0+fy: floor gives the candidate cell,
    // and +/-1 retries cover slight fx/fy overshoot. Try both column encodings: the seam
    // cell is contiguous only under encoding b.
    const int jr = static_cast<int>(std::floor(mom.row[d] / m0));
    for (int enc = 0; enc < 2 && !found; ++enc) {
      const bool enc_b = (enc == 1);
      const int ir = static_cast<int>(
          std::floor((enc_b ? mom.col_b[d] : mom.col_a[d]) / m0));
      for (int dj = (jr == 0 ? 0 : -1); dj <= 1 && !found; ++dj) {
        const int jL = jr + dj;
        if (jL < 0 || jL + 1 >= nlat) continue;
        for (int di = (ir == 0 ? 0 : -1); di <= 1 && !found; ++di) {
          const int iL = ir + di;
          if (iL < 0 || iL >= nlon) continue;
          if (!enc_b && iL + 1 >= nlon) continue;  // seam cell is discontinuous in encoding a
          if (!SolveEsmfWeights(mom, d, enc_b, double(iL), double(jL), &w)) {
            continue;
          }
          // Map logical column index back to source grid column index: in encoding a, L is
          // column L; in encoding b, L = (c+1) mod nlon.
          map->i0[d] = enc_b ? (iL - 1 + nlon) % nlon : iL;
          map->j0[d] = jL;
          found = true;
        }
      }
    }
    if (!found) {
      ++bad;
      continue;
    }
    map->esmf_w[d] = w;
    map->fx[d] = w[1] + w[2];  // diagnostic only: apply uses esmf_w
    map->fy[d] = w[3] + w[2];
  }
  return bad;
}

// Apply nlev_out levels at one destination point: prefer the four weights inverted from
// ESMF routes, and blend in the zonal ring mean for the polar-ring points. `src_stride`
// is the column stride of src (may exceed map.src_nlon to read directly from the array with
// periodic columns), and `k_first` is the first source level to use.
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
  const double fx = std::clamp(map.fx[d], 0.0, 1.0);
  const double fy = std::clamp(map.fy[d], 0.0, 1.0);
  double w00, w10, w11, w01;
  if (pole < 0 && !map.esmf_w.empty() && std::isfinite(map.esmf_w[d][0])) {
    w00 = map.esmf_w[d][0];
    w10 = map.esmf_w[d][1];
    w11 = map.esmf_w[d][2];
    w01 = map.esmf_w[d][3];
  } else {
    w00 = (1.0 - fx) * (1.0 - fy);
    w10 = fx * (1.0 - fy);
    w11 = fx * fy;
    w01 = (1.0 - fx) * fy;
  }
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
      const double fx = std::clamp(map.fx[d], 0.0, 1.0);
      const double fy = std::clamp(map.fy[d], 0.0, 1.0);
      double w00, w10, w11, w01;
      if (pole < 0 && !map.esmf_w.empty() && std::isfinite(map.esmf_w[d][0])) {
        w00 = map.esmf_w[d][0];
        w10 = map.esmf_w[d][1];
        w11 = map.esmf_w[d][2];
        w01 = map.esmf_w[d][3];
      } else {
        w00 = (1.0 - fx) * (1.0 - fy);
        w10 = fx * (1.0 - fy);
        w11 = fx * fy;
        w01 = (1.0 - fx) * fy;
      }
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

}  // namespace tiegcm
