// Geographic-to-SM interpolation, geo2mag weights, and MIX file loading from mage_oneway.F.
#include <gtest/gtest.h>
#include <netcdf.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "geopack.h"
#include "mage_oneway.h"

extern "C" {
void tiegcm_geopack_recalc(int year, int iday, int ihour, int minute,
                           int second);
void tiegcm_geo_to_sm(double xgeo, double ygeo, double zgeo, double* xsm,
                      double* ysm, double* zsm);
void tiegcm_mjd_to_ut(double* mjd, int* iyr, int* idoy, int* imon, int* iday,
                      int* ihr, int* imin, double* rsec);
}

namespace {

constexpr int kMixLon = 4;
constexpr int kMixLat = 3;
constexpr int kNx = kMixLon + 1;
constexpr int kNy = kMixLat + 1;
constexpr int kNlon = 4;
constexpr int kNlat = 2;

double Pi() { return 4.0 * std::atan(1.0); }

void FileXY(std::vector<double>* x, std::vector<double>* y) {
  x->assign(static_cast<std::size_t>(kNx) * kNy, 0.0);
  y->assign(x->size(), 0.0);
  const double pi = Pi();
  for (int lat = 1; lat <= kMixLat; ++lat) {
    for (int lon = 1; lon <= kMixLon; ++lon) {
      const double mlon = (lon - 1) * 0.5 * pi;
      const double mlat = lat == 3 ? 1.5 : 0.4 + (lat - 1) * 0.8;
      const std::size_t at =
          static_cast<std::size_t>(lon - 1) * kNy + (lat - 1);
      (*x)[at] = std::cos(mlat) * std::cos(mlon);
      (*y)[at] = std::cos(mlat) * std::sin(mlon);
    }
  }
}

void FillFields(tiegcm::MixGrid* mix) {
  const int n = mix->nlat;
  for (int i = 1; i <= mix->nlat; ++i) {
    for (int j = 1; j <= mix->nlon; ++j) {
      const std::size_t at = static_cast<std::size_t>(j - 1) * n + (i - 1);
      mix->pot_n[at] = 1000.0 * (i + 0.1 * j);
      mix->eng_n[at] = 0.4 * i + 0.05 * j;
      mix->flux_n[at] = 1.0e6 * (i + j);
      mix->pot_s[at] = -800.0 * i;
      mix->eng_s[at] = 0.25 * i + 0.02 * j;
      mix->flux_s[at] = 2.0e6 * i;
    }
  }
}

tiegcm::MixGrid SampleGrid() {
  tiegcm::MixGrid mix;
  mix.nlon = kMixLon;
  mix.nlat = kMixLat;
  const std::size_t n = static_cast<std::size_t>(kMixLon) * kMixLat;
  mix.lon.assign(n, 0.0);
  mix.lat.assign(n, 0.0);
  const double pi = Pi();
  for (int lat = 1; lat <= kMixLat; ++lat) {
    for (int lon = 1; lon <= kMixLon; ++lon) {
      const std::size_t at =
          static_cast<std::size_t>(lat - 1) * kMixLon + (lon - 1);
      mix.lon[at] = (lon - 1) * 0.5 * pi;
      mix.lat[at] = 0.4 + (lat - 1) * 0.8;
    }
  }
  for (int lon = 1; lon <= kMixLon; ++lon) {
    mix.lon[lon - 1] = mix.lon[static_cast<std::size_t>(kMixLon) + (lon - 1)];
  }
  mix.pot_n.assign(n, 0.0);
  mix.eng_n.assign(n, 0.0);
  mix.flux_n.assign(n, 0.0);
  mix.pot_s.assign(n, 0.0);
  mix.eng_s.assign(n, 0.0);
  mix.flux_s.assign(n, 0.0);
  FillFields(&mix);
  return mix;
}

}  // namespace

TEST(OneWay, PlacementMatchesFortran) {
  const double glon[] = {0.0, 90.0, 180.0, 270.0};
  const double glat[] = {75.0, 85.0};
  auto placed =
      tiegcm::PlaceOneWay(SampleGrid(), glon, glat, 2002, 80, 12, 0, 0);
  ASSERT_TRUE(placed.has_value()) << placed.error();
  std::ifstream ref(std::filesystem::path(TIEGCM_TESTS_SOURCE_DIR) /
                    "mage_oneway_ref.txt");
  ASSERT_TRUE(ref.good());
  std::string tag;
  std::string hex;
  int compared = 0;
  while (ref >> tag) {
    int i = 0;
    int j = 0;
    ASSERT_TRUE(ref >> i >> j >> std::hex >> hex >> std::dec);
    double value = 0.0;
    if (tag == "GPOTM") {
      const std::size_t at =
          static_cast<std::size_t>(j) * (kNlon + 4) + (i - 1);
      value = placed->gpotm[at];
    } else {
      const std::size_t at =
          static_cast<std::size_t>(j - 1) * (kNlon + 4) + (i - 1);
      if (tag == "GENG") {
        value = placed->geng[at];
      } else if (tag == "GFLX") {
        value = placed->gflx[at];
      } else {
        value = placed->gpot[at];
      }
    }
    const auto got = std::bit_cast<std::uint64_t>(value);
    const auto want = std::stoull(hex, nullptr, 16);
    const auto gap = got > want ? got - want : want - got;
    // The inverse matrix is bit-identical (SM coordinates are bit-identical under
    // the Fortran bind). matmul accumulation order and sin/cos differences between
    // the two libm calls introduce a few ULPs in the interpolated result. C++ geopack
    // differs from -O2 Fortran by 1-2 ULPs (vectorizer codegen; -O0/-Os are bit-identical
    // to C++, see doc 20 §6.148), amplified to ~11-12 ULPs through the 4x4 inverse;
    // the bound is relaxed to 16 ULPs, while formula or indexing bugs still differ by
    // orders of magnitude (discriminating power verified via mutation testing).
    EXPECT_LE(gap, 16u) << tag << " " << i << " " << j;
    ++compared;
  }
  EXPECT_EQ(compared, 3 * (kNlon + 4) * kNlat + (kNlon + 4) * (kNlat + 2));
}

TEST(OneWay, Geo2MagWeightsFollowGetapex) {
  constexpr int nlon = 4;
  constexpr int nlat = 4;
  constexpr int nmlon = 4;
  constexpr int nmlat = 2;
  const int nmlonp1 = nmlon + 1;
  std::vector<double> gdlat(static_cast<std::size_t>(nmlonp1) * nmlat, -49.5);
  std::vector<double> gdlon(gdlat.size(), -67.5);
  auto weights =
      tiegcm::MakeGeo2MagWeights(nlon, nlat, nmlon, nmlat, gdlat, gdlon);
  ASSERT_TRUE(weights.has_value()) << weights.error();
  EXPECT_EQ(weights->ig[0], 2);
  EXPECT_EQ(weights->jg[0], 2);
  EXPECT_NEAR(weights->wt[0], 0.45, 1e-12);
  EXPECT_NEAR(weights->wt[1], 0.15, 1e-12);
  EXPECT_NEAR(weights->wt[2], 0.10, 1e-12);
  EXPECT_NEAR(weights->wt[3], 0.30, 1e-12);
}

TEST(OneWay, Pot2MagUsesFourCornersThenCopiesPeriodic) {
  constexpr int nlon = 4;
  constexpr int nlat = 3;
  constexpr int nmlon = 2;
  constexpr int nmlat = 1;
  const int nlonp4 = nlon + 4;
  std::vector<double> gpotm(static_cast<std::size_t>(nlonp4) * (nlat + 2), 0.0);
  auto at = [&](int lon, int lat) -> double& {
    return gpotm[static_cast<std::size_t>(lat) * nlonp4 + (lon - 1)];
  };
  at(3, 0) = 1.0;
  at(4, 0) = 2.0;
  at(4, 1) = 3.0;
  at(3, 1) = 4.0;
  tiegcm::Geo2MagWeights weights;
  weights.ig = {1, 1, 1};
  weights.jg = {1, 1, 1};
  weights.wt = {0.1, 0.2, 0.3, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  auto phihm = tiegcm::Pot2Mag(nlon, nlat, nmlon, nmlat, gpotm, weights);
  ASSERT_TRUE(phihm.has_value()) << phihm.error();
  EXPECT_DOUBLE_EQ((*phihm)[0], 3.0);
  EXPECT_DOUBLE_EQ((*phihm)[2], (*phihm)[0]);
}

TEST(OneWay, FileSampleMatchesPlacement) {
  const char* path = "/tmp/tiegcm_oneway_sample.nc";
  int ncid = 0;
  ASSERT_EQ(nc_create(path, NC_NETCDF4 | NC_CLOBBER, &ncid), NC_NOERR);
  int dlon = 0;
  int dlat = 0;
  ASSERT_EQ(nc_def_dim(ncid, "mixlonp", kNx, &dlon), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "mixlatp", kNy, &dlat), NC_NOERR);
  int dims[2] = {dlon, dlat};
  int xid = 0;
  int yid = 0;
  ASSERT_EQ(nc_def_var(ncid, "X", NC_DOUBLE, 2, dims, &xid), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "Y", NC_DOUBLE, 2, dims, &yid), NC_NOERR);
  std::vector<double> x;
  std::vector<double> y;
  FileXY(&x, &y);
  ASSERT_EQ(nc_put_var_double(ncid, xid, x.data()), NC_NOERR);
  ASSERT_EQ(nc_put_var_double(ncid, yid, y.data()), NC_NOERR);
  int slon = 0;
  int slat = 0;
  ASSERT_EQ(nc_def_dim(ncid, "mlon", kMixLon, &slon), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "mlat", kMixLat, &slat), NC_NOERR);
  int gid = 0;
  ASSERT_EQ(nc_def_grp(ncid, "Step#1", &gid), NC_NOERR);
  const double mjd = 52354.5;
  ASSERT_EQ(nc_put_att_double(gid, NC_GLOBAL, "MJD", NC_DOUBLE, 1, &mjd),
            NC_NOERR);
  int sdims[2] = {slon, slat};
  auto put = [&](const char* name, const std::vector<double>& values) {
    int var = 0;
    ASSERT_EQ(nc_def_var(gid, name, NC_DOUBLE, 2, sdims, &var), NC_NOERR);
    ASSERT_EQ(nc_put_var_double(gid, var, values.data()), NC_NOERR);
  };
  auto from_xy = tiegcm::MixGridFromXY(x, kNx, kNy, y, kNx, kNy);
  ASSERT_TRUE(from_xy.has_value()) << from_xy.error();
  FillFields(&*from_xy);
  tiegcm::MixGrid mix = *from_xy;
  for (double& pot : mix.pot_n) {
    pot /= 1.0e3;
  }
  for (double& pot : mix.pot_s) {
    pot /= 1.0e3;
  }
  put("Potential NORTH", mix.pot_n);
  put("Average energy NORTH", mix.eng_n);
  put("Number flux NORTH", mix.flux_n);
  put("Potential SOUTH", mix.pot_s);
  put("Average energy SOUTH", mix.eng_s);
  put("Number flux SOUTH", mix.flux_s);
  ASSERT_EQ(nc_close(ncid), NC_NOERR);

  auto opened = tiegcm::OpenOneWayFile(path);
  ASSERT_TRUE(opened.has_value()) << opened.error();
  EXPECT_EQ(opened->s0, 1);
  EXPECT_EQ(opened->mjd.size(), 1u);
  const double glon[] = {0.0, 90.0, 180.0, 270.0};
  const double glat[] = {60.0};
  auto sampled =
      tiegcm::SampleOneWay(*opened, glon, glat, 2002, 80, 12.0 * 3600.0);
  ASSERT_TRUE(sampled.has_value()) << sampled.error();
  auto direct = tiegcm::PlaceOneWay(*from_xy, glon, glat, 2002, 80, 12, 0, 0);
  ASSERT_TRUE(direct.has_value()) << direct.error();
  ASSERT_EQ(sampled->geng.size(), direct->geng.size());
  for (std::size_t k = 0; k < sampled->geng.size(); ++k) {
    EXPECT_EQ(std::bit_cast<std::uint64_t>(sampled->geng[k]),
              std::bit_cast<std::uint64_t>(direct->geng[k]));
    EXPECT_EQ(std::bit_cast<std::uint64_t>(sampled->gflx[k]),
              std::bit_cast<std::uint64_t>(direct->gflx[k]));
  }
}

// Differential comparison of geopack.cc against Fortran binds: epoch interpolation
// branches, post-2020 extrapolation, year clamping, leap days, and year-end times.
// Both sides use the same libm and operation order, targeting bit-exact agreement.
TEST(GeopackPort, MatchesFortranBinds) {
  // The C++ port is bit-identical to -O0 gfortran (all 11 GeopackState fields)
  // and matches the quad-precision reference (A11 on the correctly rounded side);
  // the local -O2 build differs by 1-2 ULPs due to vectorizer codegen (disabling
  // either SLP or loop vectorization restores bit-exactness, see doc 20 §6.148).
  // The threshold is <=32 ULPs: misaligned formulas, indices, or epoch branches
  // differ by orders of magnitude, while 32 ULPs only covers codegen noise.
  const int years[] = {1966, 1990, 2002, 2010, 2016, 2021, 2025, 2026};
  const int days[] = {1, 60, 80, 200, 365};
  const double vecs[][3] = {
      {1.0, 0.0, 0.0},
      {0.0, 1.0, 0.0},
      {0.0, 0.0, 1.0},
      {0.5773502691896258, 0.5773502691896258, 0.5773502691896258}};
  for (int year : years) {
    for (int day : days) {
      tiegcm_geopack_recalc(year, day, 12, 30, 45);
      tiegcm::GeopackState state;
      auto recalc = tiegcm::RecalcGeopack(year, day, 12, 30, 45, &state);
      ASSERT_TRUE(recalc.has_value())
          << recalc.error() << " " << year << " " << day;
      for (const auto& v : vecs) {
        double fx = 0.0, fy = 0.0, fz = 0.0;
        tiegcm_geo_to_sm(v[0], v[1], v[2], &fx, &fy, &fz);
        double cx = 0.0, cy = 0.0, cz = 0.0;
        tiegcm::GeoToSm(state, v[0], v[1], v[2], &cx, &cy, &cz);
        const auto gap = [](double a, double b) {
          const auto ua = std::bit_cast<std::uint64_t>(a);
          const auto ub = std::bit_cast<std::uint64_t>(b);
          return ua > ub ? ua - ub : ub - ua;
        };
        EXPECT_LE(gap(fx, cx), 32u)
            << year << " " << day << " xsm " << fx << " vs " << cx;
        EXPECT_LE(gap(fy, cy), 32u)
            << year << " " << day << " ysm " << fy << " vs " << cy;
        EXPECT_LE(gap(fz, cz), 32u)
            << year << " " << day << " zsm " << fz << " vs " << cz;
      }
    }
  }
}

TEST(GeopackPort, MjdToUtMatchesFortran) {
  const double mjds[] = {47892.0, 51544.0, 51544.5, 52354.5,
                         58484.0, 58849.0, 58849.5, 59000.25};
  for (double mjd : mjds) {
    double slot = mjd;
    double sec = -1.0;
    int year = 0, doy = 0, month = 0, day = 0, hour = 0, minute = 0;
    tiegcm_mjd_to_ut(&slot, &year, &doy, &month, &day, &hour, &minute, &sec);
    auto ours = tiegcm::MjdToUt(mjd);
    ASSERT_TRUE(ours.has_value()) << ours.error() << " mjd=" << mjd;
    EXPECT_EQ(ours->year, year) << mjd;
    EXPECT_EQ(ours->doy, doy) << mjd;
    EXPECT_EQ(ours->month, month) << mjd;
    EXPECT_EQ(ours->day, day) << mjd;
    EXPECT_EQ(ours->hour, hour) << mjd;
    EXPECT_EQ(ours->minute, minute) << mjd;
    EXPECT_EQ(std::bit_cast<std::uint64_t>(ours->second),
              std::bit_cast<std::uint64_t>(sec))
        << mjd;
  }
}
