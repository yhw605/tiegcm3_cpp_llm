#include "mage_oneway.h"

#include <netcdf.h>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>

#include "geopack.h"

namespace tiegcm {
namespace {

constexpr int kMaxStep = 40000;

double Pi() { return 4.0 * std::atan(1.0); }

double LonAt(const MixGrid& mix, int lon, int lat) {
  return mix.lon[static_cast<std::size_t>(lat - 1) * mix.nlon + (lon - 1)];
}

double LatAt(const MixGrid& mix, int lon, int lat) {
  return mix.lat[static_cast<std::size_t>(lat - 1) * mix.nlon + (lon - 1)];
}

double FieldAt(const std::vector<double>& field, int nlat, int lat, int lon) {
  return field[static_cast<std::size_t>(lon - 1) * nlat + (lat - 1)];
}

int MinAbsLon(const MixGrid& mix, double target) {
  int best = 1;
  double best_abs = std::abs(LonAt(mix, 1, 2) - target);
  for (int lon = 2; lon <= mix.nlon; ++lon) {
    const double gap = std::abs(LonAt(mix, lon, 2) - target);
    if (gap < best_abs) {
      best_abs = gap;
      best = lon;
    }
  }
  return best;
}

int MinAbsLat(const MixGrid& mix, double target) {
  int best = 1;
  double best_abs = std::abs(LatAt(mix, 2, 1) - target);
  for (int lat = 2; lat <= mix.nlat; ++lat) {
    const double gap = std::abs(LatAt(mix, 2, lat) - target);
    if (gap < best_abs) {
      best_abs = gap;
      best = lat;
    }
  }
  return best;
}

struct Cell {
  int lon = 0;
  int lat = 0;
};

std::expected<Cell, std::string> Search(const MixGrid& mix, double lon,
                                        double lat) {
  int j = MinAbsLon(mix, lon);
  int i = MinAbsLat(mix, lat);
  if (LonAt(mix, j, 2) - lon > 0.0) {
    --j;
  }
  if (LatAt(mix, 2, i) - lat > 0.0) {
    ++i;
  }
  if (lon - LonAt(mix, mix.nlon, 1) > 0.0 && lon < 2.0 * Pi()) {
    j = mix.nlon;
  }
  if (i == 1) {
    i = 2;
  }
  if (j < 1 || j > mix.nlon || i < 2 || i > mix.nlat) {
    std::ostringstream why;
    why << "oneway 搜索落在 MIX 网格外 j=" << j << " i=" << i << " lon=" << lon
        << " lat=" << lat;
    return std::unexpected(why.str());
  }
  return Cell{j, i};
}

// matinv4. Both a and b are row-major; a[row][col] corresponds to Fortran
// A(row+1, col+1).
void Invert4(const double a[4][4], double b[4][4]) {
  const double detinv =
      1.0 / (a[0][0] * (a[1][1] * (a[2][2] * a[3][3] - a[2][3] * a[3][2]) +
                        a[1][2] * (a[2][3] * a[3][1] - a[2][1] * a[3][3]) +
                        a[1][3] * (a[2][1] * a[3][2] - a[2][2] * a[3][1])) -
             a[0][1] * (a[1][0] * (a[2][2] * a[3][3] - a[2][3] * a[3][2]) +
                        a[1][2] * (a[2][3] * a[3][0] - a[2][0] * a[3][3]) +
                        a[1][3] * (a[2][0] * a[3][2] - a[2][2] * a[3][0])) +
             a[0][2] * (a[1][0] * (a[2][1] * a[3][3] - a[2][3] * a[3][1]) +
                        a[1][1] * (a[2][3] * a[3][0] - a[2][0] * a[3][3]) +
                        a[1][3] * (a[2][0] * a[3][1] - a[2][1] * a[3][0])) -
             a[0][3] * (a[1][0] * (a[2][1] * a[3][2] - a[2][2] * a[3][1]) +
                        a[1][1] * (a[2][2] * a[3][0] - a[2][0] * a[3][2]) +
                        a[1][2] * (a[2][0] * a[3][1] - a[2][1] * a[3][0])));
  b[0][0] = detinv * (a[1][1] * (a[2][2] * a[3][3] - a[2][3] * a[3][2]) +
                      a[1][2] * (a[2][3] * a[3][1] - a[2][1] * a[3][3]) +
                      a[1][3] * (a[2][1] * a[3][2] - a[2][2] * a[3][1]));
  b[1][0] = detinv * (a[1][0] * (a[2][3] * a[3][2] - a[2][2] * a[3][3]) +
                      a[1][2] * (a[2][0] * a[3][3] - a[2][3] * a[3][0]) +
                      a[1][3] * (a[2][2] * a[3][0] - a[2][0] * a[3][2]));
  b[2][0] = detinv * (a[1][0] * (a[2][1] * a[3][3] - a[2][3] * a[3][1]) +
                      a[1][1] * (a[2][3] * a[3][0] - a[2][0] * a[3][3]) +
                      a[1][3] * (a[2][0] * a[3][1] - a[2][1] * a[3][0]));
  b[3][0] = detinv * (a[1][0] * (a[2][2] * a[3][1] - a[2][1] * a[3][2]) +
                      a[1][1] * (a[2][0] * a[3][2] - a[2][2] * a[3][0]) +
                      a[1][2] * (a[2][1] * a[3][0] - a[2][0] * a[3][1]));
  b[0][1] = detinv * (a[0][1] * (a[2][3] * a[3][2] - a[2][2] * a[3][3]) +
                      a[0][2] * (a[2][1] * a[3][3] - a[2][3] * a[3][1]) +
                      a[0][3] * (a[2][2] * a[3][1] - a[2][1] * a[3][2]));
  b[1][1] = detinv * (a[0][0] * (a[2][2] * a[3][3] - a[2][3] * a[3][2]) +
                      a[0][2] * (a[2][3] * a[3][0] - a[2][0] * a[3][3]) +
                      a[0][3] * (a[2][0] * a[3][2] - a[2][2] * a[3][0]));
  b[2][1] = detinv * (a[0][0] * (a[2][3] * a[3][1] - a[2][1] * a[3][3]) +
                      a[0][1] * (a[2][0] * a[3][3] - a[2][3] * a[3][0]) +
                      a[0][3] * (a[2][1] * a[3][0] - a[2][0] * a[3][1]));
  b[3][1] = detinv * (a[0][0] * (a[2][1] * a[3][2] - a[2][2] * a[3][1]) +
                      a[0][1] * (a[2][2] * a[3][0] - a[2][0] * a[3][2]) +
                      a[0][2] * (a[2][0] * a[3][1] - a[2][1] * a[3][0]));
  b[0][2] = detinv * (a[0][1] * (a[1][2] * a[3][3] - a[1][3] * a[3][2]) +
                      a[0][2] * (a[1][3] * a[3][1] - a[1][1] * a[3][3]) +
                      a[0][3] * (a[1][1] * a[3][2] - a[1][2] * a[3][1]));
  b[1][2] = detinv * (a[0][0] * (a[1][3] * a[3][2] - a[1][2] * a[3][3]) +
                      a[0][2] * (a[1][0] * a[3][3] - a[1][3] * a[3][0]) +
                      a[0][3] * (a[1][2] * a[3][0] - a[1][0] * a[3][2]));
  b[2][2] = detinv * (a[0][0] * (a[1][1] * a[3][3] - a[1][3] * a[3][1]) +
                      a[0][1] * (a[1][3] * a[3][0] - a[1][0] * a[3][3]) +
                      a[0][3] * (a[1][0] * a[3][1] - a[1][1] * a[3][0]));
  b[3][2] = detinv * (a[0][0] * (a[1][2] * a[3][1] - a[1][1] * a[3][2]) +
                      a[0][1] * (a[1][0] * a[3][2] - a[1][2] * a[3][0]) +
                      a[0][2] * (a[1][1] * a[3][0] - a[1][0] * a[3][1]));
  b[0][3] = detinv * (a[0][1] * (a[1][3] * a[2][2] - a[1][2] * a[2][3]) +
                      a[0][2] * (a[1][1] * a[2][3] - a[1][3] * a[2][1]) +
                      a[0][3] * (a[1][2] * a[2][1] - a[1][1] * a[2][2]));
  b[1][3] = detinv * (a[0][0] * (a[1][2] * a[2][3] - a[1][3] * a[2][2]) +
                      a[0][2] * (a[1][3] * a[2][0] - a[1][0] * a[2][3]) +
                      a[0][3] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]));
  b[2][3] = detinv * (a[0][0] * (a[1][3] * a[2][1] - a[1][1] * a[2][3]) +
                      a[0][1] * (a[1][0] * a[2][3] - a[1][3] * a[2][0]) +
                      a[0][3] * (a[1][1] * a[2][0] - a[1][0] * a[2][1]));
  b[3][3] = detinv * (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) +
                      a[0][1] * (a[1][2] * a[2][0] - a[1][0] * a[2][2]) +
                      a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]));
}

// mix_interpolant(j,i,:,:) = Ainv, indexed (lat-1)*nlon+(lon-1), 16 entries
// row-major.
std::vector<double> BuildInterpolant(const MixGrid& mix) {
  const double pi = Pi();
  std::vector<double> out(static_cast<std::size_t>(mix.nlon) * mix.nlat * 16,
                          0.0);
  for (int i = 2; i <= mix.nlat; ++i) {
    for (int j = 1; j <= mix.nlon; ++j) {
      const int jp1 = j == mix.nlon ? 1 : j + 1;
      const double dp = j == mix.nlon ? 2.0 * pi : 0.0;
      const double c0[4] = {1.0, LonAt(mix, j, i), LatAt(mix, j, i),
                            LonAt(mix, j, i) * LatAt(mix, j, i)};
      const double c1[4] = {1.0, LonAt(mix, jp1, i) + dp, LatAt(mix, jp1, i),
                            (LonAt(mix, jp1, i) + dp) * LatAt(mix, jp1, i)};
      const double c2[4] = {1.0, LonAt(mix, j, i - 1), LatAt(mix, j, i - 1),
                            LonAt(mix, j, i - 1) * LatAt(mix, j, i - 1)};
      const double c3[4] = {
          1.0, LonAt(mix, jp1, i - 1) + dp, LatAt(mix, jp1, i - 1),
          (LonAt(mix, jp1, i - 1) + dp) * LatAt(mix, jp1, i - 1)};
      double a[4][4];
      for (int row = 0; row < 4; ++row) {
        a[row][0] = c0[row];
        a[row][1] = c1[row];
        a[row][2] = c2[row];
        a[row][3] = c3[row];
      }
      double b[4][4];
      Invert4(a, b);
      double* cell =
          &out[(static_cast<std::size_t>(i - 1) * mix.nlon + (j - 1)) * 16];
      for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
          cell[row * 4 + col] = b[row][col];
        }
      }
    }
  }
  return out;
}

void MapPoint(const double* cell, double lon, double lat, double out[4]) {
  const double x[4] = {1.0, lon, lat, lat * lon};
  for (int row = 0; row < 4; ++row) {
    out[row] = 0.0;
    for (int col = 0; col < 4; ++col) {
      out[row] += cell[row * 4 + col] * x[col];
    }
  }
}

struct Hemisphere {
  const std::vector<double>* pot = nullptr;
  const std::vector<double>* eng = nullptr;
  const std::vector<double>* flux = nullptr;
  bool south = false;
};

std::string InterpolateHemisphere(
    const MixGrid& mix, const GeopackState& geo, const std::vector<double>& inv,
    const Hemisphere& hemi, double low_lat, std::vector<double>& pot,
    std::vector<double>& eng, std::vector<double>& flux, int nlat_geo,
    const std::vector<double>& xgeo, const std::vector<double>& ygeo,
    const std::vector<double>& zgeo) {
  const int nlon_geo = static_cast<int>(xgeo.size()) / nlat_geo;
  for (int lat = 1; lat <= nlat_geo; ++lat) {
    for (int lon = 1; lon <= nlon_geo; ++lon) {
      const std::size_t at =
          static_cast<std::size_t>(lat - 1) * nlon_geo + (lon - 1);
      double xsm = 0.0;
      double ysm = 0.0;
      double zsm = 0.0;
      GeoToSm(geo, xgeo[at], ygeo[at], zgeo[at], &xsm, &ysm, &zsm);
      double temp_lat = std::asin(zsm);
      double temp_lon = std::atan2(ysm, xsm);
      if (hemi.south) {
        temp_lat = -temp_lat;
        temp_lon = std::atan2(-ysm, xsm);
      }
      if (temp_lon < 0.0) {
        temp_lon += 2.0 * Pi();
      }
      if (temp_lat <= low_lat) {
        continue;
      }
      auto cell = Search(mix, temp_lon, temp_lat);
      if (!cell) {
        return cell.error();
      }
      double mapping[4];
      if (cell->lat == 1) {
        mapping[0] = 0.5 / 3.0;
        mapping[1] = 0.5 / 3.0;
        mapping[2] = 1.0 / 3.0;
        mapping[3] = 1.0 / 3.0;
      } else {
        const double* inv_cell =
            &inv[(static_cast<std::size_t>(cell->lat - 1) * mix.nlon +
                  (cell->lon - 1)) *
                 16];
        MapPoint(inv_cell, temp_lon, temp_lat, mapping);
      }
      const int lon_p = cell->lon == mix.nlon ? 1 : cell->lon + 1;
      const double fpot[4] = {
          FieldAt(*hemi.pot, mix.nlat, cell->lat, cell->lon),
          FieldAt(*hemi.pot, mix.nlat, cell->lat, lon_p),
          FieldAt(*hemi.pot, mix.nlat, cell->lat - 1, cell->lon),
          FieldAt(*hemi.pot, mix.nlat, cell->lat - 1, lon_p)};
      const double feng[4] = {
          FieldAt(*hemi.eng, mix.nlat, cell->lat, cell->lon),
          FieldAt(*hemi.eng, mix.nlat, cell->lat, lon_p),
          FieldAt(*hemi.eng, mix.nlat, cell->lat - 1, cell->lon),
          FieldAt(*hemi.eng, mix.nlat, cell->lat - 1, lon_p)};
      const double fflux[4] = {
          FieldAt(*hemi.flux, mix.nlat, cell->lat, cell->lon),
          FieldAt(*hemi.flux, mix.nlat, cell->lat, lon_p),
          FieldAt(*hemi.flux, mix.nlat, cell->lat - 1, cell->lon),
          FieldAt(*hemi.flux, mix.nlat, cell->lat - 1, lon_p)};
      double pot_v = 0.0;
      double eng_v = 0.0;
      double flux_v = 0.0;
      for (int k = 0; k < 4; ++k) {
        pot_v += mapping[k] * fpot[k];
        eng_v += mapping[k] * feng[k];
        flux_v += mapping[k] * fflux[k];
      }
      const std::size_t ting =
          static_cast<std::size_t>(lon - 1) * nlat_geo + (lat - 1);
      pot[ting] = pot_v;
      eng[ting] = std::max(eng_v, 0.0);
      flux[ting] = std::max(flux_v, 0.0);
    }
  }
  return {};
}

std::string NcFail(const std::string& what) { return "oneway：" + what; }

std::expected<std::vector<double>, std::string> ReadVar(int ncid,
                                                        const char* name,
                                                        int* nlon, int* nlat) {
  int var = 0;
  if (nc_inq_varid(ncid, name, &var) != NC_NOERR) {
    return std::unexpected(NcFail(std::string("缺变量 ") + name));
  }
  int ndims = 0;
  int dimids[2] = {};
  if (nc_inq_varndims(ncid, var, &ndims) != NC_NOERR || ndims != 2 ||
      nc_inq_vardimid(ncid, var, dimids) != NC_NOERR) {
    return std::unexpected(NcFail(std::string(name) + " 不是二维"));
  }
  std::size_t n0 = 0;
  std::size_t n1 = 0;
  if (nc_inq_dimlen(ncid, dimids[0], &n0) != NC_NOERR ||
      nc_inq_dimlen(ncid, dimids[1], &n1) != NC_NOERR) {
    return std::unexpected(NcFail(std::string(name) + " 维长读不出"));
  }
  std::vector<double> values(n0 * n1);
  if (nc_get_var_double(ncid, var, values.data()) != NC_NOERR) {
    return std::unexpected(NcFail(std::string(name) + " 读失败"));
  }
  *nlon = static_cast<int>(n0);
  *nlat = static_cast<int>(n1);
  return values;
}

std::expected<double, std::string> MixTime(double mjd) {
  auto ut = MjdToUt(mjd);
  if (!ut) return std::unexpected(ut.error());
  return static_cast<double>(ut->doy) + static_cast<double>(ut->hour) / 24.0 +
         static_cast<double>(ut->minute) / (24.0 * 60.0) + ut->second / 86400.0;
}

bool GroupExists(int ncid, const std::string& name) {
  int gid = 0;
  return nc_inq_grp_ncid(ncid, name.c_str(), &gid) == NC_NOERR;
}

}  // namespace

std::expected<OneWayFields, std::string> PlaceOneWay(
    const MixGrid& mix, const std::span<const double> glon_deg,
    const std::span<const double> glat_deg, const int year, const int iday,
    const int hour, const int minute, const int second) {
  if (mix.nlon < 2 || mix.nlat < 2 || glon_deg.empty() || glat_deg.empty()) {
    return std::unexpected("oneway 网格过小");
  }
  const std::size_t nlon_lat = static_cast<std::size_t>(mix.nlon) * mix.nlat;
  const std::size_t nfield = nlon_lat;
  if (mix.lon.size() != nlon_lat || mix.lat.size() != nlon_lat ||
      mix.pot_n.size() != nfield || mix.eng_n.size() != nfield ||
      mix.flux_n.size() != nfield || mix.pot_s.size() != nfield ||
      mix.eng_s.size() != nfield || mix.flux_s.size() != nfield) {
    return std::unexpected("oneway MIX 数组尺寸不符");
  }
  const int nlon = static_cast<int>(glon_deg.size());
  const int nlat = static_cast<int>(glat_deg.size());
  const double pi = Pi();
  std::vector<double> xgeo(static_cast<std::size_t>(nlon) * nlat);
  std::vector<double> ygeo(xgeo.size());
  std::vector<double> zgeo(xgeo.size());
  for (int lat = 1; lat <= nlat; ++lat) {
    for (int lon = 1; lon <= nlon; ++lon) {
      double tlat = glat_deg[lat - 1] * pi / 180.0;
      double tlon = glon_deg[lon - 1] * pi / 180.0;
      if (tlon < 0.0) {
        tlon += 2.0 * pi;
      }
      const std::size_t at =
          static_cast<std::size_t>(lat - 1) * nlon + (lon - 1);
      xgeo[at] = std::cos(tlat) * std::cos(tlon);
      ygeo[at] = std::cos(tlat) * std::sin(tlon);
      zgeo[at] = std::sin(tlat);
    }
  }
  double low_lat = mix.lat[0];
  for (double lat : mix.lat) {
    low_lat = std::min(low_lat, lat);
  }
  GeopackState geo;
  if (auto recalc = RecalcGeopack(year, iday, hour, minute, second, &geo);
      !recalc) {
    return std::unexpected(recalc.error());
  }
  const std::vector<double> inv = BuildInterpolant(mix);
  const int nlonp1 = nlon + 1;
  std::vector<double> ting_pot(static_cast<std::size_t>(nlonp1) * nlat, 0.0);
  std::vector<double> ting_eng(ting_pot.size(), 0.0);
  std::vector<double> ting_flux(ting_pot.size(), 0.0);
  // ting fills the first nlon columns as (nlat, nlon), stored at
  // (lon-1)*nlat+(lat-1). Periodic column nlonp1 is copied after both
  // hemispheres. Use nlon-wide temporaries here and expand afterward.
  std::vector<double> pot(static_cast<std::size_t>(nlon) * nlat, 0.0);
  std::vector<double> eng(pot.size(), 0.0);
  std::vector<double> flux(pot.size(), 0.0);
  Hemisphere north{&mix.pot_n, &mix.eng_n, &mix.flux_n, false};
  if (const std::string bad =
          InterpolateHemisphere(mix, geo, inv, north, low_lat, pot, eng, flux,
                                nlat, xgeo, ygeo, zgeo);
      !bad.empty()) {
    return std::unexpected(bad);
  }
  Hemisphere south{&mix.pot_s, &mix.eng_s, &mix.flux_s, true};
  if (const std::string bad =
          InterpolateHemisphere(mix, geo, inv, south, low_lat, pot, eng, flux,
                                nlat, xgeo, ygeo, zgeo);
      !bad.empty()) {
    return std::unexpected(bad);
  }
  auto ting_at = [nlat](std::vector<double>& field, int lon,
                        int lat) -> double& {
    return field[static_cast<std::size_t>(lon - 1) * nlat + (lat - 1)];
  };
  for (int lat = 1; lat <= nlat; ++lat) {
    for (int lon = 1; lon <= nlon; ++lon) {
      const std::size_t src =
          static_cast<std::size_t>(lon - 1) * nlat + (lat - 1);
      ting_at(ting_pot, lon, lat) = pot[src];
      ting_at(ting_eng, lon, lat) = eng[src];
      ting_at(ting_flux, lon, lat) = flux[src];
    }
    ting_at(ting_pot, nlonp1, lat) = ting_at(ting_pot, 1, lat);
    ting_at(ting_eng, nlonp1, lat) = ting_at(ting_eng, 1, lat);
    ting_at(ting_flux, nlonp1, lat) = ting_at(ting_flux, 1, lat);
    for (int lon = 1; lon <= nlonp1; ++lon) {
      ting_at(ting_eng, lon, lat) *= 0.5;
    }
  }
  const int nlonp4 = nlon + 4;
  const int nlonp2 = nlon + 2;
  OneWayFields out;
  out.geng.assign(static_cast<std::size_t>(nlonp4) * nlat, 0.0);
  out.gflx.assign(out.geng.size(), 0.0);
  out.gpot.assign(out.geng.size(), 0.0);
  out.gpotm.assign(static_cast<std::size_t>(nlonp4) * (nlat + 2), 0.0);
  auto geo_at = [nlonp4](std::vector<double>& field, int lon,
                         int lat) -> double& {
    return field[static_cast<std::size_t>(lat - 1) * nlonp4 + (lon - 1)];
  };
  for (int lat = 1; lat <= nlat; ++lat) {
    for (int lon = 1; lon <= nlon; ++lon) {
      geo_at(out.gpot, lon + 2, lat) = ting_at(ting_pot, lon, lat);
      geo_at(out.geng, lon + 2, lat) = ting_at(ting_eng, lon, lat);
      geo_at(out.gflx, lon + 2, lat) = ting_at(ting_flux, lon, lat);
    }
    for (int lon = 1; lon <= nlonp1; ++lon) {
      out.gpotm[static_cast<std::size_t>(lat) * nlonp4 + (lon + 2 - 1)] =
          ting_at(ting_pot, lon, lat);
    }
    for (int lon = 1; lon <= 2; ++lon) {
      geo_at(out.geng, lon, lat) = geo_at(out.geng, nlon + lon, lat);
      geo_at(out.gflx, lon, lat) = geo_at(out.gflx, nlon + lon, lat);
      geo_at(out.geng, nlonp2 + lon, lat) = geo_at(out.geng, lon + 2, lat);
      geo_at(out.gflx, nlonp2 + lon, lat) = geo_at(out.gflx, lon + 2, lat);
    }
  }
  return out;
}

std::expected<Geo2MagWeights, std::string> MakeGeo2MagWeights(
    const int nlon, const int nlat, const int nmlon, const int nmlat,
    const std::span<const double> gdlat_deg,
    const std::span<const double> gdlon_deg) {
  const int nmlonp1 = nmlon + 1;
  const int nlatp1 = nlat + 1;
  const int nlonp1 = nlon + 1;
  if (nlon < 2 || nlat < 2 || nmlon < 2 || nmlat < 2 ||
      gdlat_deg.size() != static_cast<std::size_t>(nmlonp1) * nmlat ||
      gdlon_deg.size() != gdlat_deg.size()) {
    return std::unexpected("geo2mag 权重的网格尺寸不符");
  }
  const double pi = Pi();
  const double dlatg = pi / static_cast<double>(nlat);
  const double dlong = 2.0 * pi / static_cast<double>(nlon);
  const double dtr = pi / 180.0;
  constexpr double kE = 1.0e-6;
  std::vector<double> ylatg(static_cast<std::size_t>(nlatp1) + 1);
  ylatg[0] = -pi / 2.0 + kE;
  for (int j = 1; j <= nlat; ++j) {
    ylatg[j] = -0.5 * (pi - dlatg) + static_cast<double>(j - 1) * dlatg;
  }
  ylatg[nlatp1] = pi / 2.0 - kE;
  const double ylong1 = -pi;
  Geo2MagWeights out;
  out.ig.assign(gdlat_deg.size(), 0);
  out.jg.assign(gdlat_deg.size(), 0);
  out.wt.assign(gdlat_deg.size() * 4, 0.0);
  for (int j = 1; j <= nmlat; ++j) {
    for (int i = 1; i <= nmlonp1; ++i) {
      const std::size_t at =
          static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1);
      double gdlat = gdlat_deg[at] * dtr;
      double gdlon = gdlon_deg[at] * dtr;
      double xlongi = (gdlon - ylong1) / dlong;
      if (xlongi < 0.0) {
        xlongi += static_cast<double>(nlon);
      }
      int ig = static_cast<int>(xlongi);
      const double frki = xlongi - static_cast<double>(ig);
      ig += 1;
      if (ig >= nlonp1) {
        ig -= nlon;
      }
      gdlat = std::min(gdlat, ylatg[nlatp1]);
      int jg = 0;
      double frkj = 0.0;
      bool found = false;
      for (int jjg = 1; jjg <= nlatp1; ++jjg) {
        if (gdlat > ylatg[jjg]) {
          continue;
        }
        jg = jjg - 1;
        const double span = ylatg[jjg] - ylatg[jg];
        frkj = span == 0.0 ? 0.0 : (gdlat - ylatg[jg]) / span;
        jg += 1;
        found = true;
        break;
      }
      if (!found) {
        return std::unexpected("geo2mag 纬度没有落进 ylatg");
      }
      out.ig[at] = ig;
      out.jg[at] = jg;
      out.wt[at * 4 + 0] = (1.0 - frki) * (1.0 - frkj);
      out.wt[at * 4 + 1] = frki * (1.0 - frkj);
      out.wt[at * 4 + 2] = frki * frkj;
      out.wt[at * 4 + 3] = (1.0 - frki) * frkj;
    }
  }
  return out;
}

std::expected<std::vector<double>, std::string> Pot2Mag(
    const int nlon, const int nlat, const int nmlon, const int nmlat,
    const std::span<const double> gpotm, const Geo2MagWeights& weights) {
  const int nlonp4 = nlon + 4;
  const int nmlonp1 = nmlon + 1;
  const std::size_t nphi = static_cast<std::size_t>(nmlonp1) * nmlat;
  if (gpotm.size() != static_cast<std::size_t>(nlonp4) * (nlat + 2) ||
      weights.ig.size() != nphi || weights.jg.size() != nphi ||
      weights.wt.size() != nphi * 4) {
    return std::unexpected("pot2mag 尺寸不符");
  }
  std::vector<double> phihm(nphi, 0.0);
  auto gpot = [&](int lon, int lat) {
    return gpotm[static_cast<std::size_t>(lat) * nlonp4 + (lon - 1)];
  };
  for (int j = 1; j <= nmlat; ++j) {
    for (int i = 1; i <= nmlonp1; ++i) {
      const std::size_t at =
          static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1);
      const int ig = weights.ig[at];
      const int jg = weights.jg[at];
      const double* wt = &weights.wt[at * 4];
      phihm[at] = gpot(ig + 2, jg - 1) * wt[0] + gpot(ig + 3, jg - 1) * wt[1] +
                  gpot(ig + 3, jg) * wt[2] + gpot(ig + 2, jg) * wt[3];
    }
    phihm[static_cast<std::size_t>(j - 1) * nmlonp1 + nmlon] =
        phihm[static_cast<std::size_t>(j - 1) * nmlonp1];
  }
  return phihm;
}

std::expected<MixGrid, std::string> MixGridFromXY(
    const std::span<const double> x, const int x_nlon, const int x_nlat,
    const std::span<const double> y, const int y_nlon, const int y_nlat) {
  if (x_nlon < 2 || x_nlat < 2 || x_nlon != y_nlon || x_nlat != y_nlat ||
      x.size() != static_cast<std::size_t>(x_nlon) * x_nlat ||
      y.size() != x.size()) {
    return std::unexpected("oneway 的 X/Y 尺寸不符");
  }
  MixGrid mix;
  mix.nlon = x_nlon - 1;
  mix.nlat = x_nlat - 1;
  const std::size_t n = static_cast<std::size_t>(mix.nlon) * mix.nlat;
  mix.lon.assign(n, 0.0);
  mix.lat.assign(n, 0.0);
  const double pi = Pi();
  for (int lat = 1; lat <= mix.nlat; ++lat) {
    for (int lon = 1; lon <= mix.nlon; ++lon) {
      const std::size_t file =
          static_cast<std::size_t>(lon - 1) * x_nlat + (lat - 1);
      const double mx = x[file];
      const double my = y[file];
      const double mz = std::sqrt(std::max(0.0, 1.0 - mx * mx - my * my));
      const std::size_t at =
          static_cast<std::size_t>(lat - 1) * mix.nlon + (lon - 1);
      mix.lat[at] = std::asin(mz);
      double mlon = std::atan2(my, mx);
      if (mlon < 0.0) {
        mlon += 2.0 * pi;
      }
      mix.lon[at] = mlon;
    }
  }
  for (int lon = 1; lon <= mix.nlon; ++lon) {
    mix.lon[lon - 1] = mix.lon[static_cast<std::size_t>(mix.nlon) + (lon - 1)];
  }
  const std::size_t nfield = n;
  mix.pot_n.assign(nfield, 0.0);
  mix.eng_n.assign(nfield, 0.0);
  mix.flux_n.assign(nfield, 0.0);
  mix.pot_s.assign(nfield, 0.0);
  mix.eng_s.assign(nfield, 0.0);
  mix.flux_s.assign(nfield, 0.0);
  return mix;
}

std::expected<OneWayFile, std::string> OpenOneWayFile(const std::string& path) {
  int ncid = 0;
  if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) {
    return std::unexpected(NcFail("打不开 " + path));
  }
  int x_nlon = 0;
  int x_nlat = 0;
  int y_nlon = 0;
  int y_nlat = 0;
  auto x = ReadVar(ncid, "X", &x_nlon, &x_nlat);
  auto y = ReadVar(ncid, "Y", &y_nlon, &y_nlat);
  if (!x || !y) {
    nc_close(ncid);
    return std::unexpected(x ? y.error() : x.error());
  }
  auto grid = MixGridFromXY(*x, x_nlon, x_nlat, *y, y_nlon, y_nlat);
  if (!grid) {
    nc_close(ncid);
    return std::unexpected(grid.error());
  }
  OneWayFile file;
  file.path = path;
  file.grid = std::move(*grid);
  int i = 1;
  bool found = false;
  while (i < kMaxStep) {
    if (i == 1140) {
      ++i;
      continue;
    }
    std::ostringstream name;
    name << "Step#" << i;
    if (GroupExists(ncid, name.str())) {
      if (!found) {
        file.s0 = i;
        found = true;
      }
      ++i;
    } else if (found) {
      break;
    } else {
      ++i;
    }
  }
  nc_close(ncid);
  if (!found) {
    return std::unexpected(NcFail("没有 Step# 组"));
  }
  const int sE = i - 1;
  const int nsteps = sE - file.s0 + 1;
  file.step_number.resize(static_cast<std::size_t>(nsteps));
  file.mjd.assign(static_cast<std::size_t>(nsteps), 0.0);
  if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) {
    return std::unexpected(NcFail("打不开 " + path));
  }
  for (int n = 1; n <= nsteps; ++n) {
    file.step_number[n - 1] = file.s0 + n - 1;
    if (n == 1140) {
      file.mjd[n - 1] = file.mjd[n - 2];
      continue;
    }
    std::ostringstream name;
    name << "Step#" << file.step_number[n - 1];
    int gid = 0;
    if (nc_inq_grp_ncid(ncid, name.str().c_str(), &gid) != NC_NOERR) {
      nc_close(ncid);
      return std::unexpected(NcFail("缺组 " + name.str()));
    }
    std::size_t len = 0;
    if (nc_inq_attlen(gid, NC_GLOBAL, "MJD", &len) != NC_NOERR || len < 1 ||
        nc_get_att_double(gid, NC_GLOBAL, "MJD", &file.mjd[n - 1]) !=
            NC_NOERR) {
      nc_close(ncid);
      return std::unexpected(NcFail(name.str() + " 缺 MJD"));
    }
  }
  nc_close(ncid);
  return file;
}

std::expected<OneWayFields, std::string> SampleOneWay(
    const OneWayFile& file, const std::span<const double> glon_deg,
    const std::span<const double> glat_deg, const int year, const int iday,
    const double secs) {
  if (file.mjd.empty()) {
    return std::unexpected(NcFail("没有时间步"));
  }
  const double gcm = static_cast<double>(iday) + secs / 86400.0;
  int cstep = 1;
  auto first = MixTime(file.mjd[0]);
  if (!first) return std::unexpected(first.error());
  double mixtime = *first;
  const int nsteps = static_cast<int>(file.mjd.size());
  while (mixtime < gcm) {
    if (cstep == nsteps) {
      break;
    }
    ++cstep;
    auto next = MixTime(file.mjd[cstep - 1]);
    if (!next) return std::unexpected(next.error());
    mixtime = *next;
  }
  if (mixtime > gcm) {
    cstep = std::max(cstep - 1, 1);
  }
  int ncid = 0;
  if (nc_open(file.path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) {
    return std::unexpected(NcFail("打不开 " + file.path));
  }
  std::ostringstream name;
  name << "Step#" << file.step_number[cstep - 1];
  int gid = 0;
  if (nc_inq_grp_ncid(ncid, name.str().c_str(), &gid) != NC_NOERR) {
    nc_close(ncid);
    return std::unexpected(NcFail("缺组 " + name.str()));
  }
  MixGrid mix = file.grid;
  const auto take = [&](const char* var,
                        std::vector<double>* dest) -> std::string {
    int nlon = 0;
    int nlat = 0;
    auto values = ReadVar(gid, var, &nlon, &nlat);
    if (!values) {
      return values.error();
    }
    if (nlon != mix.nlon || nlat != mix.nlat ||
        values->size() != dest->size()) {
      return NcFail(std::string(var) + " 维长与 X/Y 不符");
    }
    *dest = std::move(*values);
    return {};
  };
  const std::string bad = take("Potential NORTH", &mix.pot_n) +
                          take("Average energy NORTH", &mix.eng_n) +
                          take("Number flux NORTH", &mix.flux_n) +
                          take("Potential SOUTH", &mix.pot_s) +
                          take("Average energy SOUTH", &mix.eng_s) +
                          take("Number flux SOUTH", &mix.flux_s);
  nc_close(ncid);
  if (!bad.empty()) {
    return std::unexpected(bad);
  }
  for (double& pot : mix.pot_n) {
    pot *= 1.0e3;
  }
  for (double& pot : mix.pot_s) {
    pot *= 1.0e3;
  }
  const int hour = static_cast<int>(secs / 3600.0);
  const int minute = static_cast<int>((secs - hour * 3600.0) / 60.0);
  const int second = static_cast<int>(secs - hour * 3600.0 - minute * 60.0);
  return PlaceOneWay(mix, glon_deg, glat_deg, year, iday, hour, minute, second);
}

}  // namespace tiegcm
