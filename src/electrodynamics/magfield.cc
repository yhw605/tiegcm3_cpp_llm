#include "magfield.h"

#include <cmath>

namespace tiegcm {
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kDtr = kPi / 180.0;
}  // namespace

double DipminFromNlat(const int nlat) {
  const double dlat_deg = 180.0 / nlat;
  return std::sin(2.0 * dlat_deg * kDtr);
}

int InteriorLon(const int model_lon, const int nlon) {
  if (model_lon <= 2) {
    return model_lon + nlon - 2;
  }
  if (model_lon > nlon + 2) {
    return model_lon - nlon - 2;
  }
  return model_lon - 2;
}

MagFieldDerived DeriveMagField(const MagneticGeometry& geom) {
  MagFieldDerived m;
  m.nlon = geom.nlon;
  m.nlat = geom.nlat;
  const std::size_t n = static_cast<std::size_t>(m.nlon) * m.nlat;
  for (auto* v : {&m.rlatm, &m.rlonm, &m.dipmag, &m.decmag, &m.sndec,
                  &m.csdec, &m.sn2dec, &m.sncsdc, &m.bx, &m.by, &m.bz,
                  &m.bmod2})
    v->assign(n, 0.0);

  const double dipmin = DipminFromNlat(geom.nlat);
  const double cosdipmin = std::sqrt(1.0 - dipmin * dipmin);

  for (int j = 1; j <= m.nlat; ++j) {
    for (int i = 1; i <= m.nlon; ++i) {
      const std::size_t g = geom.Geo(i, j);
      const std::size_t x = m.Idx(i, j);
      const double xb = geom.xb[g];  // north (gauss)
      const double yb = geom.yb[g];  // east  (gauss)
      const double zb = geom.zb[g];  // down  (gauss)
      const double bmod = geom.bmod[g];

      m.rlatm[x] = geom.alatm[g];
      m.rlonm[x] = geom.alonm[g];
      m.dipmag[x] = std::atan2(zb, std::hypot(xb, yb));
      m.decmag[x] = std::atan2(yb, xb);
      m.sndec[x] = std::sin(m.decmag[x]);
      m.csdec[x] = std::cos(m.decmag[x]);
      m.sn2dec[x] = m.sndec[x] * m.sndec[x];
      m.sncsdc[x] = m.sndec[x] * m.csdec[x];

      double bx = yb / bmod;
      double by = xb / bmod;
      double bz = -zb / bmod;
      // Minimum magnetic dip angle cutoff (magdyn).
      if (std::fabs(bz) - dipmin < 0.0) {
        const double scale = cosdipmin / std::sqrt(1.0 - bz * bz);
        bx *= scale;
        by *= scale;
        bz = std::copysign(dipmin, bz);
      }
      m.bx[x] = bx;
      m.by[x] = by;
      m.bz[x] = bz;
      m.bmod2[x] = bmod;
    }
  }
  return m;
}

}  // namespace tiegcm
