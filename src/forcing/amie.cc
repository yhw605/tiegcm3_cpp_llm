#include "amie.h"

#include <netcdf.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace tiegcm {
namespace {

constexpr double kMaxEfx = 50.0;

double Pi() { return 4.0 * std::atan(1.0); }

std::size_t At2(int i, int j, int ni) {
  return static_cast<std::size_t>(j - 1) * ni + (i - 1);
}

std::size_t At3(int i, int j, int t, int ni, int nj) {
  return (static_cast<std::size_t>(t - 1) * nj + (j - 1)) * ni + (i - 1);
}

void LinMx(int nx, const double* x, int mx, const double* xx, int* ix,
           double* dx) {
  int isrt = 1;
  for (int ii = 0; ii < mx; ++ii) {
    for (int i = isrt; i <= nx - 1; ++i) {
      if (x[i] >= xx[ii]) {
        isrt = i;
        ix[ii] = i;
        break;
      }
    }
  }
  for (int ii = 0; ii < mx; ++ii) {
    const int i = ix[ii];
    dx[ii] = (xx[ii] - x[i - 1]) / (x[i] - x[i - 1]);
  }
}

void Lint1(int nx, const double* p, int mx, double* q, const int* ix,
           const double* dx) {
  for (int ii = 0; ii < mx; ++ii) {
    const int i = ix[ii];
    q[ii] = p[i - 1] + dx[ii] * (p[i] - p[i - 1]);
  }
  (void)nx;
}

// rgrd2.F with intpol=(1,1). Work arrays are reused via pointers; results match
// recomputing the two rows each time.
std::expected<void, std::string> Rgrd2Linear(int nx, int ny, const double* x,
                                             const double* y, const double* p,
                                             int mx, int my, const double* xx,
                                             const double* yy, double* q) {
  if (std::min(mx, my) < 1) {
    return std::unexpected("rgrd2: 目标网格为空");
  }
  if (nx < 2 || ny < 2) {
    return std::unexpected("rgrd2: 源网格至少要两个点");
  }
  if (xx[0] < x[0] || xx[mx - 1] > x[nx - 1] || yy[0] < y[0] ||
      yy[my - 1] > y[ny - 1]) {
    return std::unexpected("rgrd2: 目标网格超出源网格");
  }
  for (int i = 1; i < nx; ++i) {
    if (x[i - 1] >= x[i]) return std::unexpected("rgrd2: 源经度不递增");
  }
  for (int j = 1; j < ny; ++j) {
    if (y[j - 1] >= y[j]) return std::unexpected("rgrd2: 源纬度不递增");
  }
  for (int i = 1; i < mx; ++i) {
    if (xx[i - 1] > xx[i]) return std::unexpected("rgrd2: 目标经度递减");
  }
  for (int j = 1; j < my; ++j) {
    if (yy[j - 1] > yy[j]) return std::unexpected("rgrd2: 目标纬度递减");
  }
  std::vector<int> ix(static_cast<std::size_t>(mx));
  std::vector<int> iy(static_cast<std::size_t>(my));
  std::vector<double> dx(static_cast<std::size_t>(mx));
  std::vector<double> dy(static_cast<std::size_t>(my));
  LinMx(nx, x, mx, xx, ix.data(), dx.data());
  LinMx(ny, y, my, yy, iy.data(), dy.data());
  std::vector<double> pj(static_cast<std::size_t>(mx));
  std::vector<double> pjp(static_cast<std::size_t>(mx));
  for (int jj = 0; jj < my; ++jj) {
    const int j = iy[static_cast<std::size_t>(jj)];
    Lint1(nx, p + static_cast<std::size_t>(j - 1) * nx, mx, pj.data(),
          ix.data(), dx.data());
    Lint1(nx, p + static_cast<std::size_t>(j) * nx, mx, pjp.data(), ix.data(),
          dx.data());
    const double scale = dy[static_cast<std::size_t>(jj)];
    for (int ii = 0; ii < mx; ++ii) {
      q[static_cast<std::size_t>(jj) * mx + ii] =
          pj[static_cast<std::size_t>(ii)] +
          scale * (pjp[static_cast<std::size_t>(ii)] -
                   pj[static_cast<std::size_t>(ii)]);
    }
  }
  return {};
}

void CapSource(AmieHemisphere* hem, int iset, int iset1) {
  const int lonp1 = hem->lonp1;
  const int latp1 = hem->latp1;
  auto fix = [&](int t) {
    for (int j = 1; j <= latp1; ++j) {
      for (int i = 1; i <= lonp1; ++i) {
        double& slot = hem->efx[At3(i, j, t, lonp1, latp1)];
        if (slot <= kMaxEfx) continue;
        if (i > 1) {
          slot = hem->efx[At3(i - 1, j, t, lonp1, latp1)];
        } else {
          slot = hem->efx[At3(i + 1, j, t, lonp1, latp1)];
        }
        if (j < 12) slot = 1.0;
      }
    }
  };
  fix(iset);
  if (iset1 != iset) fix(iset1);
}

void CapPlane(std::vector<double>* efx, int lonp1, int latp1) {
  for (int j = 1; j <= latp1; ++j) {
    for (int i = 1; i <= lonp1; ++i) {
      double& slot = (*efx)[At2(i, j, lonp1)];
      if (slot <= kMaxEfx) continue;
      if (i > 1) {
        slot = (*efx)[At2(i - 1, j, lonp1)];
      } else {
        slot = (*efx)[At2(i + 1, j, lonp1)];
      }
    }
  }
}

struct Blend {
  std::vector<double> pot;
  std::vector<double> ekv;
  std::vector<double> efx;
  double cusplat = 0;
  double cuspmlt = 0;
  double hpi = 0;
  double pcp = 0;
};

// iset0 is the initial value before scanning: last frame for SH, 0 for NH
// (later clamped to 1 if still 0).
Blend BlendHemisphere(AmieHemisphere* hem, const std::vector<int>& jday,
                      int model_day, double model_ut, int ibkg, int iset0) {
  Blend out;
  const int lonp1 = hem->lonp1;
  const int latp1 = hem->latp1;
  const int nn = hem->ntime;
  const std::size_t plane =
      static_cast<std::size_t>(lonp1) * static_cast<std::size_t>(latp1);
  out.pot.assign(plane, 0.0);
  out.ekv.assign(plane, 0.0);
  out.efx.assign(plane, 0.0);
  if (nn <= 0) return out;

  auto plane_at = [&](const std::vector<double>& field, int t) {
    return field.data() + static_cast<std::size_t>(t - 1) * plane;
  };
  auto add_first = [&](std::vector<double>* dst, const std::vector<double>& src,
                       double* scalar, const std::vector<double>& series) {
    for (std::size_t n = 0; n < plane; ++n) {
      (*dst)[n] += src[n];
    }
    *scalar += series[0];
  };

  if (ibkg == 0) {
    int iset = iset0;
    for (int i = 1; i <= nn; ++i) {
      const double key =
          model_ut + static_cast<double>(model_day - jday[i - 1]) * 24.0;
      if (hem->ut[static_cast<std::size_t>(i - 1)] < key) iset = i;
    }
    int iset1 = iset + 1;
    if (iset == 0) iset = 1;
    if (iset == nn) iset1 = iset;
    CapSource(hem, iset, iset1);
    const double denoma = (hem->ut[static_cast<std::size_t>(iset1 - 1)] +
                           static_cast<double>(jday[iset1 - 1]) * 24.0) -
                          (hem->ut[static_cast<std::size_t>(iset - 1)] +
                           static_cast<double>(jday[iset - 1]) * 24.0);
    double f1 = 1.0;
    double f2 = 0.0;
    if (denoma != 0.0) {
      f1 = (model_ut + static_cast<double>(model_day - jday[iset - 1]) * 24.0 -
            hem->ut[static_cast<std::size_t>(iset - 1)]) /
           denoma;
      f2 = (hem->ut[static_cast<std::size_t>(iset1 - 1)] -
            (model_ut +
             static_cast<double>(model_day - jday[iset1 - 1]) * 24.0)) /
           denoma;
    }
    const auto mix = [&](const std::vector<double>& field) {
      std::vector<double> mixed(plane);
      const double* a = plane_at(field, iset1);
      const double* b = plane_at(field, iset);
      for (std::size_t n = 0; n < plane; ++n) mixed[n] = f1 * a[n] + f2 * b[n];
      return mixed;
    };
    out.pot = mix(hem->pot);
    out.ekv = mix(hem->ekv);
    out.efx = mix(hem->efx);
    out.cusplat = f1 * hem->cusplat[static_cast<std::size_t>(iset1 - 1)] +
                  f2 * hem->cusplat[static_cast<std::size_t>(iset - 1)];
    out.cuspmlt = f1 * hem->cuspmlt[static_cast<std::size_t>(iset1 - 1)] +
                  f2 * hem->cuspmlt[static_cast<std::size_t>(iset - 1)];
    out.hpi = f1 * hem->hpi[static_cast<std::size_t>(iset1 - 1)] +
              f2 * hem->hpi[static_cast<std::size_t>(iset - 1)];
    out.pcp = f1 * hem->pcp[static_cast<std::size_t>(iset1 - 1)] +
              f2 * hem->pcp[static_cast<std::size_t>(iset - 1)];
  } else if (ibkg == 1 || ibkg == 3) {
    const int t = ibkg == 1 ? 1 : 241;
    if (t > nn) return out;
    out.pot.assign(plane_at(hem->pot, t), plane_at(hem->pot, t) + plane);
    out.ekv.assign(plane_at(hem->ekv, t), plane_at(hem->ekv, t) + plane);
    out.efx.assign(plane_at(hem->efx, t), plane_at(hem->efx, t) + plane);
    out.cusplat = hem->cusplat[static_cast<std::size_t>(t - 1)];
    out.cuspmlt = hem->cuspmlt[static_cast<std::size_t>(t - 1)];
    out.hpi = hem->hpi[static_cast<std::size_t>(t - 1)];
    out.pcp = hem->pcp[static_cast<std::size_t>(t - 1)];
  } else {
    for (int i = 1; i <= nn; ++i) {
      add_first(&out.pot, hem->pot, &out.cusplat, hem->cusplat);
      for (std::size_t n = 0; n < plane; ++n) {
        out.ekv[n] += hem->ekv[n];
        out.efx[n] += hem->efx[n];
      }
      out.cuspmlt += hem->cuspmlt[0];
      out.hpi += hem->hpi[0];
      out.pcp += hem->pcp[0];
    }
    const double scale = 1.0 / static_cast<double>(nn);
    for (std::size_t n = 0; n < plane; ++n) {
      out.pot[n] *= scale;
      out.ekv[n] *= scale;
      out.efx[n] *= scale;
    }
    out.cusplat *= scale;
    out.cuspmlt *= scale;
    out.hpi *= scale;
    out.pcp *= scale;
  }
  return out;
}

void ClampCusp(double* lat, double* mlt) {
  if (*lat > 75.0 || *lat < 60.0) {
    *lat = *lat > 75.0 ? 75.0 : 60.0;
    *mlt = 11.0;
  }
  *mlt = std::min(12.5, std::max(11.0, *mlt));
}

std::expected<AmieHemisphere, std::string> ReadHemisphere(
    const std::filesystem::path& path) {
  int ncid = 0;
  if (const int status = nc_open(path.c_str(), NC_NOWRITE, &ncid);
      status != NC_NOERR) {
    return std::unexpected(path.string() + ": " + nc_strerror(status));
  }
  auto fail = [&](const std::string& why)
      -> std::expected<AmieHemisphere, std::string> {
    nc_close(ncid);
    return std::unexpected(path.string() + ": " + why);
  };
  int lon_dim = 0;
  int lat_dim = 0;
  int time_dim = 0;
  if (nc_inq_dimid(ncid, "lon", &lon_dim) != NC_NOERR ||
      nc_inq_dimid(ncid, "lat", &lat_dim) != NC_NOERR ||
      nc_inq_unlimdim(ncid, &time_dim) != NC_NOERR) {
    return fail("缺 lon、lat 或无限时间维");
  }
  std::size_t lonp1 = 0;
  std::size_t latp1 = 0;
  std::size_t ntimes = 0;
  if (nc_inq_dimlen(ncid, lon_dim, &lonp1) != NC_NOERR ||
      nc_inq_dimlen(ncid, lat_dim, &latp1) != NC_NOERR ||
      nc_inq_dimlen(ncid, time_dim, &ntimes) != NC_NOERR || lonp1 < 2 ||
      latp1 < 2 || ntimes < 1) {
    return fail("网格维长不合法");
  }
  AmieHemisphere hem;
  hem.lonp1 = static_cast<int>(lonp1);
  hem.latp1 = static_cast<int>(latp1);
  hem.ntime = static_cast<int>(ntimes);
  std::vector<double> lat(latp1);
  auto need = [&](const char* name, int* id) {
    return nc_inq_varid(ncid, name, id) == NC_NOERR;
  };
  int id_lat = 0;
  int id_year = 0;
  int id_jday = 0;
  int id_ut = 0;
  int id_hpi = 0;
  int id_pcp = 0;
  int id_cusplat = 0;
  int id_cuspmlt = 0;
  int id_pot = 0;
  int id_ekv = 0;
  int id_efx = 0;
  if (!need("lat", &id_lat) || !need("year", &id_year) ||
      !need("jday", &id_jday) || !need("ut", &id_ut) || !need("hpi", &id_hpi) ||
      !need("pcp", &id_pcp) || !need("cusplat", &id_cusplat) ||
      !need("cuspmlt", &id_cuspmlt) || !need("pot", &id_pot) ||
      !need("ekv", &id_ekv) || !need("efx", &id_efx)) {
    return fail("缺 lat/year/jday/ut/hpi/pcp/cusplat/cuspmlt/pot/ekv/efx");
  }
  hem.year.resize(ntimes);
  hem.jday.resize(ntimes);
  hem.ut.resize(ntimes);
  hem.cusplat.resize(ntimes);
  hem.cuspmlt.resize(ntimes);
  hem.hpi.resize(ntimes);
  hem.pcp.resize(ntimes);
  const std::size_t cube = lonp1 * latp1 * ntimes;
  hem.pot.resize(cube);
  hem.ekv.resize(cube);
  hem.efx.resize(cube);
  if (nc_get_var_double(ncid, id_lat, lat.data()) != NC_NOERR ||
      nc_get_var_int(ncid, id_year, hem.year.data()) != NC_NOERR ||
      nc_get_var_int(ncid, id_jday, hem.jday.data()) != NC_NOERR ||
      nc_get_var_double(ncid, id_ut, hem.ut.data()) != NC_NOERR ||
      nc_get_var_double(ncid, id_hpi, hem.hpi.data()) != NC_NOERR ||
      nc_get_var_double(ncid, id_pcp, hem.pcp.data()) != NC_NOERR ||
      nc_get_var_double(ncid, id_cusplat, hem.cusplat.data()) != NC_NOERR ||
      nc_get_var_double(ncid, id_cuspmlt, hem.cuspmlt.data()) != NC_NOERR ||
      nc_get_var_double(ncid, id_pot, hem.pot.data()) != NC_NOERR ||
      nc_get_var_double(ncid, id_ekv, hem.ekv.data()) != NC_NOERR ||
      nc_get_var_double(ncid, id_efx, hem.efx.data()) != NC_NOERR) {
    return fail("读变量失败");
  }
  nc_close(ncid);
  const double dlat =
      (lat.front() - lat.back()) / static_cast<double>(latp1 - 1);
  (void)dlat;
  return hem;
}

int GridIthmx(const AmieHemisphere& hem, const std::vector<double>& lat) {
  const double dlat =
      (lat.front() - lat.back()) / static_cast<double>(hem.latp1 - 1);
  return static_cast<int>(90.0 / dlat) + 1;
}

}  // namespace

std::expected<AmieTable, std::string> LoadAmie(
    const std::filesystem::path& north, const std::filesystem::path& south) {
  AmieTable table;
  auto take = [&](const std::filesystem::path& path, AmieHemisphere* hem,
                  bool* has) -> std::expected<void, std::string> {
    if (path.empty()) return {};
    auto read = ReadHemisphere(path);
    if (!read) return std::unexpected(read.error());
    *hem = std::move(*read);
    *has = true;
    return {};
  };
  if (auto put = take(north, &table.north, &table.has_north); !put) {
    return std::unexpected(put.error());
  }
  if (auto put = take(south, &table.south, &table.has_south); !put) {
    return std::unexpected(put.error());
  }
  if (!table.has_north && !table.has_south) {
    return std::unexpected("AMIE 至少要一个半球文件");
  }
  if (table.has_north && table.has_south &&
      (table.north.lonp1 != table.south.lonp1 ||
       table.north.latp1 != table.south.latp1)) {
    return std::unexpected("AMIE 两半球的 lon/lat 不一致");
  }
  // init_amie reads NH then SH; ithmx/jday/year come from the last file read.
  const AmieHemisphere& grid = table.has_south ? table.south : table.north;
  table.lonp1 = grid.lonp1;
  table.latp1 = grid.latp1;
  {
    const std::filesystem::path& path = table.has_south ? south : north;
    int ncid = 0;
    if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) {
      return std::unexpected(path.string() + " 无法重开以读取 lat");
    }
    int id = 0;
    std::vector<double> lat(static_cast<std::size_t>(table.latp1));
    if (nc_inq_varid(ncid, "lat", &id) != NC_NOERR ||
        nc_get_var_double(ncid, id, lat.data()) != NC_NOERR) {
      nc_close(ncid);
      return std::unexpected(path.string() + " 缺 lat");
    }
    nc_close(ncid);
    table.ithmx = GridIthmx(grid, lat);
  }
  table.jmxm = 2 * table.ithmx - 1;
  const int nslot = std::max(table.north.ntime, table.south.ntime);
  table.jday.assign(static_cast<std::size_t>(nslot), 0);
  if (table.has_north) {
    std::copy(table.north.jday.begin(), table.north.jday.end(),
              table.jday.begin());
    table.year = table.north.year.empty() ? 0 : table.north.year.front();
  }
  if (table.has_south) {
    std::copy(table.south.jday.begin(), table.south.jday.end(),
              table.jday.begin());
    table.year = table.south.year.empty() ? 0 : table.south.year.front();
  }
  return table;
}

std::expected<AmieSample, std::string> SampleAmie(AmieTable* table,
                                                  const AmieTargets& targets,
                                                  int year, int day,
                                                  int ut_seconds, int ibkg,
                                                  double sunlon_deg) {
  if (table == nullptr) return std::unexpected("AMIE 表是空的");
  AmieSample sample;
  if (!table->active) return sample;
  if (table->year != year) {
    return std::unexpected("getamie: 文件年份与模式年不一致");
  }
  const double model_ut = static_cast<double>(ut_seconds) / 3600.0;
  auto beyond = [&](const AmieHemisphere& hem, bool has) {
    if (!has || hem.ntime <= 0) return false;
    return table->jday[static_cast<std::size_t>(hem.ntime - 1)] < day;
  };
  if (beyond(table->south, table->has_south) ||
      beyond(table->north, table->has_north)) {
    table->active = false;
    return sample;
  }

  Blend south;
  Blend north;
  if (table->has_south) {
    south = BlendHemisphere(&table->south, table->jday, day, model_ut, ibkg,
                            table->south.ntime);
  } else {
    const std::size_t plane = static_cast<std::size_t>(table->lonp1) *
                              static_cast<std::size_t>(table->latp1);
    south.pot.assign(plane, 0.0);
    south.ekv.assign(plane, 0.0);
    south.efx.assign(plane, 0.0);
  }
  CapPlane(&south.efx, table->lonp1, table->latp1);
  if (table->has_north) {
    north = BlendHemisphere(&table->north, table->jday, day, model_ut, ibkg, 0);
  } else {
    const std::size_t plane = static_cast<std::size_t>(table->lonp1) *
                              static_cast<std::size_t>(table->latp1);
    north.pot.assign(plane, 0.0);
    north.ekv.assign(plane, 0.0);
    north.efx.assign(plane, 0.0);
  }
  CapPlane(&north.efx, table->lonp1, table->latp1);
  ClampCusp(&south.cusplat, &south.cuspmlt);
  ClampCusp(&north.cusplat, &north.cuspmlt);
  const double pi = Pi();
  const double dtr = pi / 180.0;
  sample.crad = {(90.0 - south.cusplat) * dtr, (90.0 - north.cusplat) * dtr};
  sample.phida = {(south.cuspmlt - 12.0) * pi / 12.0,
                  (north.cuspmlt - 12.0) * pi / 12.0};
  sample.hpi_south = south.hpi;
  sample.hpi_north = north.hpi;

  const int lonp1 = table->lonp1;
  const int latp1 = table->latp1;
  const int ithmx = table->ithmx;
  const int jmxm = table->jmxm;
  const int nmlonp1 = static_cast<int>(targets.ylonm.size());
  const int nmlat = static_cast<int>(targets.ylatm.size());
  if (nmlonp1 < 2 || nmlat < 2) {
    return std::unexpected("AMIE 缺磁网格经纬度");
  }
  double rot = sunlon_deg;
  if (rot < 0.0) rot += 360.0;
  rot /= 15.0;
  const double dmltm = 24.0 / static_cast<double>(lonp1 - 1);
  std::vector<double> potm(static_cast<std::size_t>(lonp1) * jmxm, 0.0);
  std::vector<double> ekvm(potm.size(), 0.0);
  std::vector<double> efxm(potm.size(), 0.0);
  for (int i = 1; i <= lonp1; ++i) {
    double xmlt = static_cast<double>(i - 1) * dmltm - rot + 24.0;
    xmlt = std::fmod(xmlt, 24.0);
    int m = static_cast<int>(std::trunc(xmlt / dmltm + 1.01));
    int mp1 = m + 1;
    if (mp1 > lonp1) mp1 = 2;
    if (m < 1 || m > lonp1 || mp1 < 1 || mp1 > lonp1) {
      return std::unexpected("AMIE 磁地方时落在网格外");
    }
    const double del = xmlt - static_cast<double>(m - 1) * dmltm;
    auto mix = [&](const std::vector<double>& field, int j) {
      return (1.0 - del) * field[At2(m, j, lonp1)] +
             del * field[At2(mp1, j, lonp1)];
    };
    for (int j = latp1 + 1; j <= ithmx; ++j) {
      potm[At2(i, j, lonp1)] = 0.0;
      potm[At2(i, jmxm + 1 - j, lonp1)] = 0.0;
      ekvm[At2(i, j, lonp1)] = mix(south.ekv, latp1);
      ekvm[At2(i, jmxm + 1 - j, lonp1)] = mix(north.ekv, latp1);
      efxm[At2(i, j, lonp1)] = 0.0;
      efxm[At2(i, jmxm + 1 - j, lonp1)] = 0.0;
    }
    for (int j = 1; j <= latp1; ++j) {
      potm[At2(i, j, lonp1)] = mix(south.pot, j);
      potm[At2(i, jmxm + 1 - j, lonp1)] = mix(north.pot, j);
      ekvm[At2(i, j, lonp1)] = mix(south.ekv, j);
      ekvm[At2(i, jmxm + 1 - j, lonp1)] = mix(north.ekv, j);
      efxm[At2(i, j, lonp1)] = mix(south.efx, j);
      efxm[At2(i, jmxm + 1 - j, lonp1)] = mix(north.efx, j);
    }
  }

  const double dmlat = 180.0 / static_cast<double>(jmxm - 1);
  const double dlatm = dmlat * dtr;
  const double dlonm = 2.0 * pi / static_cast<double>(lonp1 - 1);
  std::vector<double> alatm(static_cast<std::size_t>(jmxm));
  std::vector<double> alonm(static_cast<std::size_t>(lonp1));
  alatm.front() = -pi / 2.0;
  alatm.back() = pi / 2.0;
  for (int i = 2; i <= ithmx; ++i) {
    alatm[static_cast<std::size_t>(i - 1)] =
        alatm[static_cast<std::size_t>(i - 2)] + dlatm;
    alatm[static_cast<std::size_t>(jmxm - i)] =
        alatm[static_cast<std::size_t>(jmxm + 1 - i)] - dlatm;
  }
  alonm.front() = -pi;
  for (int i = 2; i <= lonp1; ++i) {
    alonm[static_cast<std::size_t>(i - 1)] =
        alonm[static_cast<std::size_t>(i - 2)] + dlonm;
  }
  if (alatm.front() > targets.ylatm.front())
    alatm.front() = targets.ylatm.front();
  if (alatm.back() < targets.ylatm.back()) alatm.back() = targets.ylatm.back();
  if (alonm.front() > targets.ylonm.front())
    alonm.front() = targets.ylonm.front();
  if (alonm.back() < targets.ylonm.back()) alonm.back() = targets.ylonm.back();

  sample.tiepot.assign(static_cast<std::size_t>(nmlonp1) * nmlat, 0.0);
  sample.tieekv = sample.tiepot;
  sample.tieefx = sample.tiepot;
  if (auto put = Rgrd2Linear(lonp1, jmxm, alonm.data(), alatm.data(),
                             potm.data(), nmlonp1, nmlat, targets.ylonm.data(),
                             targets.ylatm.data(), sample.tiepot.data());
      !put) {
    return std::unexpected(put.error());
  }
  if (auto put = Rgrd2Linear(lonp1, jmxm, alonm.data(), alatm.data(),
                             ekvm.data(), nmlonp1, nmlat, targets.ylonm.data(),
                             targets.ylatm.data(), sample.tieekv.data());
      !put) {
    return std::unexpected(put.error());
  }
  if (auto put = Rgrd2Linear(lonp1, jmxm, alonm.data(), alatm.data(),
                             efxm.data(), nmlonp1, nmlat, targets.ylonm.data(),
                             targets.ylatm.data(), sample.tieefx.data());
      !put) {
    return std::unexpected(put.error());
  }

  const int nlon = targets.nlon;
  const int nlat = targets.nlat;
  const int nlonp1 = nlon + 1;
  const int nlatg = nlat + 2;
  const std::size_t geo =
      static_cast<std::size_t>(nlonp1) * static_cast<std::size_t>(nlatg);
  sample.potg.assign(geo, 0.0);
  sample.ekvg.assign(geo, 0.0);
  sample.efxg.assign(geo, 0.0);
  if (nlon > 0 && nlat > 0 && !targets.im.empty()) {
    auto mag2geo = [&](const std::vector<double>& am, std::vector<double>* ag) {
      for (int jg = 1; jg <= nlatg; ++jg) {
        for (int ig = 1; ig <= nlon; ++ig) {
          const std::size_t g =
              static_cast<std::size_t>(jg - 1) * nlonp1 + (ig - 1);
          const int im = targets.im[g];
          const int jm = targets.jm[g];
          const double dim = targets.dim[g];
          const double djm = targets.djm[g];
          const double a00 = am[At2(im, jm, nmlonp1)];
          const double a10 = am[At2(im + 1, jm, nmlonp1)];
          const double a01 = am[At2(im, jm + 1, nmlonp1)];
          const double a11 = am[At2(im + 1, jm + 1, nmlonp1)];
          (*ag)[g] = a00 * (1.0 - dim) * (1.0 - djm) + a10 * dim * (1.0 - djm) +
                     a01 * (1.0 - dim) * djm + a11 * dim * djm;
        }
      }
    };
    mag2geo(sample.tiepot, &sample.potg);
    mag2geo(sample.tieekv, &sample.ekvg);
    mag2geo(sample.tieefx, &sample.efxg);
    for (int j = 1; j <= nlat; ++j) {
      const std::size_t row = static_cast<std::size_t>(j) * nlonp1;
      sample.potg[row + nlon] = sample.potg[row];
      sample.ekvg[row + nlon] = sample.ekvg[row];
      sample.efxg[row + nlon] = sample.efxg[row];
    }
  }

  sample.aurbound.assign(static_cast<std::size_t>(std::max(nlon, 0)) * 2, 15.0);
  if (nlon > 0 && !targets.rlatm.empty()) {
    const int nlonp4 = targets.nlonp4;
    for (int i = 1; i <= nlon; ++i) {
      int j = nlat / 2;
      for (; j >= 1; --j) {
        if (sample.efxg[static_cast<std::size_t>(j) * nlonp1 + (i - 1)] >=
            0.02) {
          break;
        }
      }
      if (j >= 1) {
        const double rlat =
            targets.rlatm[static_cast<std::size_t>(j - 1) * nlonp4 + (i + 1)];
        sample.aurbound[static_cast<std::size_t>(i - 1)] = std::max(rlat, 15.0);
      }
      j = nlat / 2;
      for (; j <= nlat; ++j) {
        if (sample.efxg[static_cast<std::size_t>(j) * nlonp1 + (i - 1)] >=
            0.02) {
          break;
        }
      }
      if (j <= nlat) {
        const double rlat =
            targets.rlatm[static_cast<std::size_t>(j - 1) * nlonp4 + (i + 1)];
        sample.aurbound[static_cast<std::size_t>(nlon + i - 1)] =
            std::max(rlat, 15.0);
      }
    }
  }
  sample.active = true;
  return sample;
}

}  // namespace tiegcm
