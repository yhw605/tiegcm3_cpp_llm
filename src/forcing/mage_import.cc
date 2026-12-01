#include "mage_import.h"

#include <netcdf.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace tiegcm {
namespace {

constexpr double kFluxFloor = 1.0e7;

double At3(const std::vector<double>& field, int nfast, int nmid, int j, int i,
           int v) {
  return field[(static_cast<std::size_t>(v - 1) * nmid + (i - 1)) * nfast +
               (j - 1)];
}

}  // namespace

std::expected<MageImport, std::string> ImportMage(
    const int nlon, const int nlat, const int nmlon, const int nmlat,
    const std::span<const double> gvar, const std::span<const double> avar,
    const std::span<const double> gmlat_deg) {
  if (nlon < 2 || nlat < 2 || nmlon < 2 || nmlat < 3) {
    return std::unexpected("ImportMage: 网格过小");
  }
  const int nlatp2 = nlat + 2;
  const int nlonp1 = nlon + 1;
  const int nlonp2 = nlon + 2;
  const int nlonp4 = nlon + 4;
  const int nmlonp1 = nmlon + 1;
  const std::size_t ngeo = static_cast<std::size_t>(nlatp2) * nlonp1 * 2;
  const std::size_t napex = static_cast<std::size_t>(nmlat) * nmlonp1 * 2;
  if (gvar.size() != ngeo || avar.size() != napex ||
      gmlat_deg.size() != static_cast<std::size_t>(nmlat)) {
    return std::unexpected("ImportMage: 缓冲或 gmlat 尺寸不符");
  }
  std::vector<double> geo(gvar.begin(), gvar.end());
  std::vector<double> apex(avar.begin(), avar.end());
  for (int i = 1; i <= nlonp1; ++i) {
    for (int j = 1; j <= nlatp2; ++j) {
      const std::size_t at =
          (static_cast<std::size_t>(i - 1)) * nlatp2 + (j - 1);
      geo[at] *= 0.5;
    }
  }
  for (int i = 1; i <= nmlonp1; ++i) {
    for (int j = 1; j <= nmlat; ++j) {
      const std::size_t at =
          (static_cast<std::size_t>(i - 1)) * nmlat + (j - 1);
      apex[at] *= 1.0e3;
    }
  }

  MageImport out;
  out.geng.assign(static_cast<std::size_t>(nlonp4) * nlat, 0.0);
  out.gflx.assign(out.geng.size(), 0.0);
  out.apotm.assign(static_cast<std::size_t>(nmlonp1) * nmlat, 0.0);
  out.aflxm.assign(out.apotm.size(), 0.0);
  auto geo_at = [nlonp4](std::vector<double>& field, int i, int j) -> double& {
    return field[static_cast<std::size_t>(j - 1) * nlonp4 + (i - 1)];
  };
  for (int j = 1; j <= nlat; ++j) {
    for (int i = 1; i <= nlon; ++i) {
      geo_at(out.geng, i + 2, j) = At3(geo, nlatp2, nlonp1, j + 1, i, 1);
      geo_at(out.gflx, i + 2, j) = At3(geo, nlatp2, nlonp1, j + 1, i, 2);
    }
  }
  for (int j = 1; j <= nmlat; ++j) {
    for (int i = 1; i <= nmlonp1; ++i) {
      const std::size_t at =
          static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1);
      out.apotm[at] = At3(apex, nmlat, nmlonp1, j, i, 1);
      out.aflxm[at] = At3(apex, nmlat, nmlonp1, j, i, 2);
    }
  }
  for (int j = 1; j <= nlat; ++j) {
    for (int i = 1; i <= 2; ++i) {
      geo_at(out.geng, i, j) = geo_at(out.geng, nlon + i, j);
      geo_at(out.gflx, i, j) = geo_at(out.gflx, nlon + i, j);
      geo_at(out.geng, nlonp2 + i, j) = geo_at(out.geng, i + 2, j);
      geo_at(out.gflx, nlonp2 + i, j) = geo_at(out.gflx, i + 2, j);
    }
  }

  auto flux_at = [nmlonp1, &out](int lon, int lat) {
    return out.aflxm[static_cast<std::size_t>(lat - 1) * nmlonp1 + (lon - 1)];
  };
  out.aurllb_n = 0.0;
  out.aurllb_s = 0.0;
  for (int lon = 1; lon <= nmlonp1; ++lon) {
    int north = nmlat + 1;
    for (int lat = nmlat / 2 + 1; lat <= nmlat; ++lat) {
      if (flux_at(lon, lat) >= kFluxFloor) {
        north = lat;
        break;
      }
    }
    north = std::min(north, nmlat);
    const double colat_n = std::max(90.0 - gmlat_deg[north - 1], 15.0);
    out.aurllb_n = std::max(out.aurllb_n, colat_n);

    int south = 0;
    for (int lat = nmlat / 2; lat >= 1; --lat) {
      if (flux_at(lon, lat) >= kFluxFloor) {
        south = lat;
        break;
      }
    }
    south = std::max(south, 1);
    const double colat_s = std::max(90.0 + gmlat_deg[south - 1], 15.0);
    out.aurllb_s = std::max(out.aurllb_s, colat_s);
  }
  return out;
}

std::expected<MageImport, std::string> LoadMageSnapshot(
    const std::string& path, const int nlon, const int nlat, const int nmlon,
    const int nmlat, const std::span<const double> gmlat_deg) {
  int ncid = 0;
  if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) {
    return std::unexpected("打不开 GAMERA 快照 " + path);
  }
  auto dim = [&](const char* name, int expect) -> std::string {
    int id = 0;
    std::size_t length = 0;
    if (nc_inq_dimid(ncid, name, &id) != NC_NOERR ||
        nc_inq_dimlen(ncid, id, &length) != NC_NOERR ||
        static_cast<int>(length) != expect) {
      return std::string(name) + " 维长不符";
    }
    return {};
  };
  const std::string bad = dim("latp2", nlat + 2) + dim("lonp1", nlon + 1) +
                          dim("mlat", nmlat) + dim("mlonp1", nmlon + 1) +
                          dim("mix", 2);
  if (!bad.empty()) {
    nc_close(ncid);
    return std::unexpected(bad);
  }
  std::vector<double> gvar(static_cast<std::size_t>(nlat + 2) * (nlon + 1) * 2);
  std::vector<double> avar(static_cast<std::size_t>(nmlat) * (nmlon + 1) * 2);
  int gvar_id = 0;
  int avar_id = 0;
  if (nc_inq_varid(ncid, "gvar", &gvar_id) != NC_NOERR ||
      nc_inq_varid(ncid, "avar", &avar_id) != NC_NOERR ||
      nc_get_var_double(ncid, gvar_id, gvar.data()) != NC_NOERR ||
      nc_get_var_double(ncid, avar_id, avar.data()) != NC_NOERR) {
    nc_close(ncid);
    return std::unexpected("GAMERA 快照缺 gvar 或 avar");
  }
  nc_close(ncid);
  return ImportMage(nlon, nlat, nmlon, nmlat, gvar, avar, gmlat_deg);
}

}  // namespace tiegcm
