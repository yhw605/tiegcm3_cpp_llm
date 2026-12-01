#include <gtest/gtest.h>
#include <netcdf.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "amie.h"

namespace tiegcm {
namespace {

constexpr int kLonp1 = 6;
constexpr int kLatp1 = 12;
constexpr int kNmlonp1 = 8;
constexpr int kNmlat = 9;
constexpr int kNlon = 4;
constexpr int kNlat = 3;
constexpr int kNsh = 3;
constexpr int kNnh = 2;

double Pi() { return 4.0 * std::atan(1.0); }

void FillHemisphere(AmieHemisphere* hem, int ntime, double hem_sign,
                    double ekv_j, double efx_i, double efx_j) {
  hem->ntime = ntime;
  hem->lonp1 = kLonp1;
  hem->latp1 = kLatp1;
  hem->year.assign(ntime, 2002);
  const std::size_t cube = static_cast<std::size_t>(kLonp1) * kLatp1 * ntime;
  hem->pot.assign(cube, 0.0);
  hem->ekv.assign(cube, 0.0);
  hem->efx.assign(cube, 0.0);
  for (int t = 1; t <= ntime; ++t) {
    for (int j = 1; j <= kLatp1; ++j) {
      for (int i = 1; i <= kLonp1; ++i) {
        const std::size_t n =
            (static_cast<std::size_t>(t - 1) * kLatp1 + (j - 1)) * kLonp1 +
            (i - 1);
        hem->pot[n] = hem_sign * (i + 3.0 * j + 0.1 * t);
        hem->ekv[n] = ekv_j * (i + (ekv_j == 0.2 ? 1.0 : 2.0) * j + t);
        hem->efx[n] = efx_i * (i + efx_j * j);
      }
    }
  }
}

AmieTable OracleTable() {
  AmieTable table;
  FillHemisphere(&table.south, kNsh, -1.0, 0.2, 0.3, 0.5);
  FillHemisphere(&table.north, kNnh, 1.0, 0.25, 0.4, 0.25);
  table.south.jday = {80, 80, 81};
  table.north.jday = {79, 80};
  table.south.ut = {10.0, 12.0, 1.0};
  table.north.ut = {9.0, 13.0};
  table.south.cusplat = {70.0, 80.0, 50.0};
  table.south.cuspmlt = {10.0, 13.0, 11.0};
  table.south.hpi = {40.0, 60.0, 80.0};
  table.south.pcp = {1.0, 2.0, 3.0};
  table.north.cusplat = {50.0, 90.0};
  table.north.cuspmlt = {14.0, 10.0};
  table.north.hpi = {10.0, 30.0};
  table.north.pcp = {4.0, 5.0};
  const std::size_t spike_s =
      (static_cast<std::size_t>(0) * kLatp1 + 11) * kLonp1 + 1;
  table.south.efx[spike_s] = 80.0;
  const std::size_t spike_n =
      (static_cast<std::size_t>(0) * kLatp1 + 1) * kLonp1 + 0;
  table.north.efx[spike_n] = 90.0;
  table.has_south = true;
  table.has_north = true;
  table.lonp1 = kLonp1;
  table.latp1 = kLatp1;
  table.ithmx = 13;
  table.jmxm = 25;
  table.jday = {80, 80, 81};
  table.year = 2002;
  table.active = true;
  return table;
}

AmieTargets OracleTargets() {
  const double pi = Pi();
  static std::vector<double> ylonm(kNmlonp1);
  static std::vector<double> ylatm(kNmlat);
  static std::vector<int> im(static_cast<std::size_t>(kNlon + 1) * (kNlat + 2),
                             2);
  static std::vector<int> jm(im.size(), 3);
  static std::vector<double> dim(im.size(), 0.3);
  static std::vector<double> djm(im.size(), 0.4);
  static std::vector<double> rlatm(static_cast<std::size_t>(8) * kNlat);
  for (int i = 1; i <= kNmlonp1; ++i) {
    ylonm[i - 1] = -pi + (i - 1) * (2.0 * pi) / (kNmlonp1 - 1);
  }
  for (int j = 1; j <= kNmlat; ++j) {
    ylatm[j - 1] = -pi / 2.0 + (j - 1) * pi / (kNmlat - 1);
  }
  for (int j = 1; j <= kNlat; ++j) {
    for (int i = 1; i <= 8; ++i) {
      rlatm[(j - 1) * 8 + (i - 1)] = 20.0 + 0.1 * i + j;
    }
  }
  AmieTargets targets;
  targets.ylonm = ylonm;
  targets.ylatm = ylatm;
  targets.nlon = kNlon;
  targets.nlat = kNlat;
  targets.im = im;
  targets.jm = jm;
  targets.dim = dim;
  targets.djm = djm;
  targets.rlatm = rlatm;
  targets.nlonp4 = 8;
  return targets;
}

std::uint64_t BitsOf(double value) {
  return std::bit_cast<std::uint64_t>(value);
}

}  // namespace

TEST(AmieSample, SyntheticFileMatchesFortranRgrd2) {
  AmieTable table = OracleTable();
  const AmieTargets targets = OracleTargets();
  auto sample = SampleAmie(&table, targets, 2002, 80, 11 * 3600, 0, -20.0);
  ASSERT_TRUE(sample) << sample.error();
  ASSERT_TRUE(sample->active);
  std::ifstream in(std::filesystem::path(TIEGCM_TESTS_SOURCE_DIR) /
                   "amie_ref.txt");
  ASSERT_TRUE(in) << "缺 amie_ref.txt";
  std::string tag;
  int i = 0;
  int j = 0;
  std::string hex;
  int rows = 0;
  while (in >> tag >> i >> j >> hex) {
    ++rows;
    const auto bits = std::stoull(hex, nullptr, 16);
    const auto at = [&](const std::vector<double>& field, int ni) {
      return field[static_cast<std::size_t>(j - 1) * ni + (i - 1)];
    };
    if (tag == "TIEPOT") {
      EXPECT_EQ(BitsOf(at(sample->tiepot, kNmlonp1)), bits) << i << " " << j;
    } else if (tag == "TIEEKV") {
      EXPECT_EQ(BitsOf(at(sample->tieekv, kNmlonp1)), bits) << i << " " << j;
    } else if (tag == "TIEEFX") {
      EXPECT_EQ(BitsOf(at(sample->tieefx, kNmlonp1)), bits) << i << " " << j;
    } else if (tag == "CRAD") {
      EXPECT_EQ(BitsOf(sample->crad[i - 1]), bits);
    } else if (tag == "PHIDA") {
      EXPECT_EQ(BitsOf(sample->phida[i - 1]), bits);
    } else if (tag == "HPI") {
      EXPECT_EQ(BitsOf(i == 1 ? sample->hpi_south : sample->hpi_north), bits);
    } else if (tag == "POTG") {
      const std::size_t n = static_cast<std::size_t>(j) * (kNlon + 1) + (i - 1);
      EXPECT_EQ(BitsOf(sample->potg[n]), bits) << i << " " << j;
    } else if (tag == "AUR") {
      const std::size_t n = static_cast<std::size_t>(i - 1) * kNlon + (j - 1);
      EXPECT_EQ(BitsOf(sample->aurbound[n]), bits) << i << " " << j;
    } else {
      FAIL() << tag;
    }
  }
  EXPECT_EQ(rows, 8 * 9 * 3 + 6 + (kNlon + 1) * (kNlat + 2) + kNlon * 2);
  EXPECT_NE(BitsOf(sample->tiepot[0]), 0u);
}

TEST(AmieLoad, NetcdfRoundTripFeedsTheSameSample) {
  const char* path = "/tmp/amie_nh_roundtrip.nc";
  int ncid = 0;
  ASSERT_EQ(nc_create(path, NC_CLOBBER | NC_NETCDF4, &ncid), NC_NOERR);
  int lon_dim = 0;
  int lat_dim = 0;
  int time_dim = 0;
  ASSERT_EQ(nc_def_dim(ncid, "lon", 2, &lon_dim), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "lat", 2, &lat_dim), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "time", NC_UNLIMITED, &time_dim), NC_NOERR);
  const int dims1[1] = {time_dim};
  const int dims3[3] = {time_dim, lat_dim, lon_dim};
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
  ASSERT_EQ(nc_def_var(ncid, "lat", NC_DOUBLE, 1, &lat_dim, &id_lat), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "year", NC_INT, 1, dims1, &id_year), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "jday", NC_INT, 1, dims1, &id_jday), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "ut", NC_DOUBLE, 1, dims1, &id_ut), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "hpi", NC_DOUBLE, 1, dims1, &id_hpi), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "pcp", NC_DOUBLE, 1, dims1, &id_pcp), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "cusplat", NC_DOUBLE, 1, dims1, &id_cusplat),
            NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "cuspmlt", NC_DOUBLE, 1, dims1, &id_cuspmlt),
            NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "pot", NC_DOUBLE, 3, dims3, &id_pot), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "ekv", NC_DOUBLE, 3, dims3, &id_ekv), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "efx", NC_DOUBLE, 3, dims3, &id_efx), NC_NOERR);
  ASSERT_EQ(nc_enddef(ncid), NC_NOERR);
  const double lat[2] = {80.0, 60.0};
  const int year[1] = {2002};
  const int jday[1] = {80};
  const double ut[1] = {11.0};
  const double cusp[1] = {70.0};
  const double mlt[1] = {12.0};
  const double hpi[1] = {40.0};
  const double pcp[1] = {1.0};
  const double pot[4] = {1.0, 2.0, 3.0, 4.0};
  const std::size_t one[1] = {0};
  const std::size_t one_n[1] = {1};
  const std::size_t start3[3] = {0, 0, 0};
  const std::size_t count3[3] = {1, 2, 2};
  ASSERT_EQ(nc_put_var_double(ncid, id_lat, lat), NC_NOERR);
  ASSERT_EQ(nc_put_vara_int(ncid, id_year, one, one_n, year), NC_NOERR);
  ASSERT_EQ(nc_put_vara_int(ncid, id_jday, one, one_n, jday), NC_NOERR);
  ASSERT_EQ(nc_put_vara_double(ncid, id_ut, one, one_n, ut), NC_NOERR);
  ASSERT_EQ(nc_put_vara_double(ncid, id_hpi, one, one_n, hpi), NC_NOERR);
  ASSERT_EQ(nc_put_vara_double(ncid, id_pcp, one, one_n, pcp), NC_NOERR);
  ASSERT_EQ(nc_put_vara_double(ncid, id_cusplat, one, one_n, cusp), NC_NOERR);
  ASSERT_EQ(nc_put_vara_double(ncid, id_cuspmlt, one, one_n, mlt), NC_NOERR);
  ASSERT_EQ(nc_put_vara_double(ncid, id_pot, start3, count3, pot), NC_NOERR);
  ASSERT_EQ(nc_put_vara_double(ncid, id_ekv, start3, count3, pot), NC_NOERR);
  ASSERT_EQ(nc_put_vara_double(ncid, id_efx, start3, count3, pot), NC_NOERR);
  ASSERT_EQ(nc_close(ncid), NC_NOERR);

  auto loaded = LoadAmie(path, "");
  ASSERT_TRUE(loaded) << loaded.error();
  EXPECT_TRUE(loaded->has_north);
  EXPECT_FALSE(loaded->has_south);
  EXPECT_EQ(loaded->year, 2002);
  EXPECT_EQ(loaded->lonp1, 2);
  EXPECT_EQ(loaded->latp1, 2);
  EXPECT_EQ(loaded->north.pot[0], 1.0);
  EXPECT_EQ(loaded->north.pot[3], 4.0);
  // dlat = (80-60)/(2-1) = 20, ithmx = int(90/20)+1 = 5, jmxm = 9.
  EXPECT_EQ(loaded->ithmx, 5);
  EXPECT_EQ(loaded->jmxm, 9);
}

}  // namespace tiegcm
