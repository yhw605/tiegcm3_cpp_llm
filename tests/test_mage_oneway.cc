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

// Golden reference values captured from original Fortran tiegcm/src/geopack.F
// + dates.F (gfortran -O2 -fdefault-real-8): epoch interpolation branches,
// post-2020 extrapolation, year clamping, leap days, and year-end times.
TEST(GeopackPort, MatchesFortranBinds) {
  // The C++ port is bit-identical to -O0 gfortran (all 11 GeopackState fields)
  // and matches the quad-precision reference (A11 on the correctly rounded side);
  // the -O2 Fortran reference differs by 1-2 ULPs due to vectorizer codegen
  // (doc 20 §6.148). The threshold is <=32 ULPs: misaligned formulas, indices,
  // or epoch branches differ by orders of magnitude, while 32 ULPs covers codegen noise.
  struct GeopackGolden {
    int year;
    int day;
    int vec_idx;
    std::uint64_t fx_bits;
    std::uint64_t fy_bits;
    std::uint64_t fz_bits;
  };
  static constexpr GeopackGolden kGolden[] = {
      {1966, 1, 0, 0x3fef59933149a0f0ULL, 0x3fc823f737d881b3ULL,
       0x3fb174a4565229b8ULL},
      {1966, 1, 1, 0xbfc62b04061a599cULL, 0x3feef23855b4e0e9ULL,
       0xbfc7df8997e6ece8ULL},
      {1966, 1, 2, 0xbfb9e2b8f65b7948ULL, 0x3fc5e06bd438d1b8ULL,
       0x3fef5cd96d4d93c4ULL},
      {1966, 1, 3, 0x3fda106a30ce8192ULL, 0x3fe8823f8ea4d530ULL,
       0x3fdfd7a91fc87c3cULL},
      {1966, 60, 0, 0x3fefc1e7b794b8f6ULL, 0x3fba2e5e24d65fd4ULL,
       0x3fb171b8cd1f2f50ULL},
      {1966, 60, 1, 0xbfb6893437fa2b17ULL, 0x3fef4fe8b73abf47ULL,
       0xbfc7defc00240b55ULL},
      {1966, 60, 2, 0xbfb5f3ab8485ea16ULL, 0x3fc6ec1a3468cbbbULL,
       0x3fef5ce6a9628982ULL},
      {1966, 60, 3, 0x3fde3fc373bd13f4ULL, 0x3fe746ad35347b20ULL,
       0x3fdfd7756210d8faULL},
      {1966, 80, 0, 0x3fefc3fc0063ed4aULL, 0x3fb98b9de3523a63ULL,
       0x3fb170bb5af03185ULL},
      {1966, 80, 1, 0xbfb5e8f2e976917dULL, 0x3fef51b1e632922aULL,
       0xbfc7decbfe72e158ULL},
      {1966, 80, 2, 0xbfb5d5490a3c6ba2ULL, 0x3fc6f2f83a0a605dULL,
       0x3fef5ceb25cee0c7ULL},
      {1966, 80, 3, 0x3fde5dae4cfb8445ULL, 0x3fe73cf40d82d5e2ULL,
       0x3fdfd763d6f1532eULL},
      {1966, 200, 0, 0x3fefe8016dc14f99ULL, 0x3fa1e338c06fd9e0ULL,
       0x3fb16aca35f85464ULL},
      {1966, 200, 1, 0xbf9636e571983a00ULL, 0x3fef6e61fe642aa8ULL,
       0xbfc7ddabdbaaa8f2ULL},
      {1966, 200, 2, 0xbfb2c66f94f598e8ULL, 0x3fc79b697b1d0236ULL,
       0x3fef5d060f811cd1ULL},
      {1966, 200, 3, 0x3fe0aa524d719fd0ULL, 0x3fe6331c705c58c3ULL,
       0x3fdfd6fa890a06ddULL},
      {1966, 365, 0, 0x3fef556ff39a7b75ULL, 0x3fc87c88e0aeffeaULL,
       0x3fb1629d5368b040ULL},
      {1966, 365, 1, 0xbfc68459164dd76aULL, 0x3feeee5a4b108a8aULL,
       0xbfc7dc1f66da559cULL},
      {1966, 365, 2, 0xbfb9eeeb4960a534ULL, 0x3fc5d57c2d25eb91ULL,
       0x3fef5d2b0e783eaeULL},
      {1966, 365, 3, 0x3fd9f016af997f88ULL, 0x3fe88b3885b1b2d6ULL,
       0x3fdfd6699ea5411cULL},
      {1990, 1, 0, 0x3fef61d3b0d5fe17ULL, 0x3fc7c8e25b280494ULL,
       0x3faf354e9cd68930ULL},
      {1990, 1, 1, 0xbfc613887b5a2906ULL, 0x3feeffeda90fd3caULL,
       0xbfc6d2d44c0d1abeULL},
      {1990, 1, 2, 0xbfb79930fe57259cULL, 0x3fc509888ca58684ULL,
       0x3fef6d3d1c6df5b0ULL},
      {1990, 1, 3, 0x3fda753c7ee5053aULL, 0x3fe85dfff94f6d76ULL,
       0x3fdff3bd92af2956ULL},
      {1990, 60, 0, 0x3fefc6724358abb5ULL, 0x3fb9f93c01f9e03aULL,
       0x3faf2d3f0e20686bULL},
      {1990, 60, 1, 0xbfb6d5b26f8f5596ULL, 0x3fef5ba92c02d5f2ULL,
       0xbfc6cffae332c6fbULL},
      {1990, 60, 2, 0xbfb3e79b91b06d98ULL, 0x3fc5f4f8ee7912cbULL,
       0x3fef6d6636235a90ULL},
      {1990, 60, 3, 0x3fde859bb72fbd85ULL, 0x3fe725f4ef814f96ULL,
       0x3fdff42aab6dc72aULL},
      {1990, 80, 0, 0x3fefc7a32d9375f6ULL, 0x3fb99c23e3ce48f8ULL,
       0x3faf2a836f89083fULL},
      {1990, 80, 1, 0xbfb67a36b89210c5ULL, 0x3fef5cbcc82642e4ULL,
       0xbfc6cf0396f02ef5ULL},
      {1990, 80, 2, 0xbfb3d6021a5e04dcULL, 0x3fc5f7b51997947fULL,
       0x3fef6d7423f0dfbdULL},
      {1990, 80, 3, 0x3fde96ba7426de90ULL, 0x3fe720412f46ffcaULL,
       0x3fdff44fa6c4816eULL},
      {1990, 200, 0, 0x3fefeae1336eb753ULL, 0x3fa38f8d71cc8198ULL,
       0x3faf1a1c909b09a8ULL},
      {1990, 200, 1, 0xbf9b7ad9e8b41484ULL, 0x3fef7a280781f47bULL,
       0xbfc6c9375f5d4eebULL},
      {1990, 200, 2, 0xbfb109b9296d5404ULL, 0x3fc684c285d44b70ULL,
       0x3fef6dc7ad69562cULL},
      {1990, 200, 3, 0x3fe0b3c1523d3027ULL, 0x3fe6212507934c63ULL,
       0x3fdff52d8a72dfdfULL},
      {1990, 365, 0, 0x3fef5e09d553c1c7ULL, 0x3fc81c56feee0d40ULL,
       0x3faf038be2fead78ULL},
      {1990, 365, 1, 0xbfc669ad91d78fbaULL, 0x3feefcdf5c0c775cULL,
       0xbfc6c13d5ee59323ULL},
      {1990, 365, 2, 0xbfb796be42e95ca8ULL, 0x3fc4f28455c6e86dULL,
       0x3fef6e3a703aa93fULL},
      {1990, 365, 3, 0x3fda5858e2368d24ULL, 0x3fe864f5908412c4ULL,
       0x3fdff65ea27d7444ULL},
      {2002, 1, 0, 0x3fef67ed9bf7fe68ULL, 0x3fc774016de9cbeaULL,
       0x3fad0208a371d5f8ULL},
      {2002, 1, 1, 0xbfc5ec6533170ff1ULL, 0x3fef0c885a91c60cULL,
       0xbfc5e1701bf9dbaaULL},
      {2002, 1, 2, 0xbfb61757c0833474ULL, 0x3fc43b7aadc4b8f9ULL,
       0x3fef7a11252c1549ULL},
      {2002, 1, 3, 0x3fdabf45a0d1fd18ULL, 0x3fe83b48d15770d0ULL,
       0x3fe00fcb0a2a3eb3ULL},
      {2002, 60, 0, 0x3fefc92b96d499bdULL, 0x3fb9c6af2b77599cULL,
       0x3facfa620d366d97ULL},
      {2002, 60, 1, 0xbfb6f85491fd71a9ULL, 0x3fef6606d9529576ULL,
       0xbfc5de2607e332a6ULL},
      {2002, 60, 2, 0xbfb29ecea20e8cbbULL, 0x3fc51245dc67cfbaULL,
       0x3fef7a3cc40f7b21ULL},
      {2002, 60, 3, 0x3fdeb33684d9aa76ULL, 0x3fe7079278a46542ULL,
       0x3fe0101717df1d13ULL},
      {2002, 80, 0, 0x3fefc98cd50df6f9ULL, 0x3fb9a95e54e7dbceULL,
       0x3facf7ca0942e22dULL},
      {2002, 80, 1, 0xbfb6dbc03fb301b0ULL, 0x3fef6666b324bb2fULL,
       0xbfc5dd088a73ef5aULL},
      {2002, 80, 2, 0xbfb29878df9f2fa0ULL, 0x3fc5124a96708583ULL,
       0x3fef7a4b8c3e712eULL},
      {2002, 80, 3, 0x3fdeb8b0e80b7e73ULL, 0x3fe705ace0c3555cULL,
       0x3fe01030dfbb9ce1ULL},
      {2002, 200, 0, 0x3fefebfe1b794c89ULL, 0x3fa50ded6d94cae8ULL,
       0x3face83902d55020ULL},
      {2002, 200, 1, 0xbf9faf6197a15e34ULL, 0x3fef83ec1015363cULL,
       0xbfc5d6572de77c37ULL},
      {2002, 200, 2, 0xbfb007d6db9ff8a4ULL, 0x3fc58f71220e1fdcULL,
       0x3fef7aa4308c76dcULL},
      {2002, 200, 3, 0x3fe0b395fe5be310ULL, 0x3fe6112c0d9a716eULL,
       0x3fe010cb8e7a9e0fULL},
      {2002, 365, 0, 0x3fef643b0a86d750ULL, 0x3fc7c648bbedf661ULL,
       0x3facd2cefdb26d60ULL},
      {2002, 365, 1, 0xbfc64164e2addbc0ULL, 0x3fef09a5346c1218ULL,
       0xbfc5cd222074eb5cULL},
      {2002, 365, 2, 0xbfb613b7fb20f644ULL, 0x3fc42244fd5c7133ULL,
       0x3fef7b1dee9acb90ULL},
      {2002, 365, 3, 0x3fdaa2fd0eb3c784ULL, 0x3fe841dac9472fcdULL,
       0x3fe011a03d8d515eULL},
      {2010, 1, 0, 0x3fef6cb7a04e535fULL, 0x3fc73123a04fc750ULL,
       0x3fab1eb77721d910ULL},
      {2010, 1, 1, 0xbfc5cd8247d2973aULL, 0x3fef16328bc854c0ULL,
       0xbfc521717d5c2dafULL},
      {2010, 1, 2, 0xbfb4d486ff296694ULL, 0x3fc3988ad821c286ULL,
       0x3fef83f14e3fd531ULL},
      {2010, 1, 3, 0x3fdafc5001d23d0bULL, 0x3fe81fb1f76d5914ULL,
       0x3fe01fc443423640ULL},
      {2010, 60, 0, 0x3fefcb5bcc8f0691ULL, 0x3fb99e3735bdd5f8ULL,
       0x3fab135ee3b55b4cULL},
      {2010, 60, 1, 0xbfb713a92b5674e2ULL, 0x3fef6dfc39ef3d05ULL,
       0xbfc51cb00e23ad14ULL},
      {2010, 60, 2, 0xbfb1859c8ff502d4ULL, 0x3fc45dc0a45e5a22ULL,
       0x3fef842e0e14e669ULL},
      {2010, 60, 3, 0x3fdeda61d0da8f03ULL, 0x3fe6ef30c84808e0ULL,
       0x3fe0202e3f806ebcULL},
      {2010, 80, 0, 0x3fefcb19e50a73b5ULL, 0x3fb9b3a510c9e129ULL,
       0x3fab0f862844a8d5ULL},
      {2010, 80, 1, 0xbfb729601b2c0e9cULL, 0x3fef6dcda8e072e8ULL,
       0xbfc51b134e86dcc1ULL},
      {2010, 80, 2, 0xbfb186db3b20edc7ULL, 0x3fc45b7e5e117b86ULL,
       0x3fef8442a2feb9e2ULL},
      {2010, 80, 3, 0x3fded6c55b53e79fULL, 0x3fe6f04e567eb51bULL,
       0x3fe020522c2c383cULL},
      {2010, 200, 0, 0x3fefecdeb9c248a8ULL, 0x3fa6426b4e701638ULL,
       0x3faaf8706149b7e0ULL},
      {2010, 200, 1, 0xbfa18b5efbf0885cULL, 0x3fef8b6557415cecULL,
       0xbfc5116630b46ac6ULL},
      {2010, 200, 2, 0xbfae4015a297d718ULL, 0x3fc4c9a8282f8ed5ULL,
       0x3fef84be01ad6bc1ULL},
      {2010, 200, 3, 0x3fe0b519883f7898ULL, 0x3fe604122b22aef9ULL,
       0x3fe02129b0bf3525ULL},
      {2010, 365, 0, 0x3fef6947163bb9daULL, 0x3fc780422a45a303ULL,
       0x3faad8ae901ec268ULL},
      {2010, 365, 1, 0xbfc620e2e4216680ULL, 0x3fef13c23a9a71b3ULL,
       0xbfc504166782ede4ULL},
      {2010, 365, 2, 0xbfb4c0d44f22b630ULL, 0x3fc37810dcc09ac2ULL,
       0x3fef85674d8dee5aULL},
      {2010, 365, 3, 0x3fdae31d70545458ULL, 0x3fe82504fce0dc2dULL,
       0x3fe02251f21d5cd2ULL},
      {2016, 1, 0, 0x3fef6f3c5803f5d4ULL, 0x3fc716767eedeea9ULL,
       0x3fa99489bc116e20ULL},
      {2016, 1, 1, 0xbfc5d048c8d9a0beULL, 0x3fef1d780107c5a5ULL,
       0xbfc47072a4350b94ULL},
      {2016, 1, 2, 0xbfb3cf4faeb596c0ULL, 0x3fc2fcfc06b4501aULL,
       0x3fef8c856aa89385ULL},
      {2016, 1, 3, 0x3fdb241f669fa0c4ULL, 0x3fe809970d10bbf9ULL,
       0x3fe0300afab5ddb3ULL},
      {2016, 60, 0, 0x3fefcd016ea8f7ceULL, 0x3fb97f5c2f58effeULL,
       0x3fa98dc2421938ceULL},
      {2016, 60, 1, 0xbfb72bb6f3ab2259ULL, 0x3fef75039cf7fc9eULL,
       0xbfc46bb54dc537e6ULL},
      {2016, 60, 2, 0xbfb0a0bdac827198ULL, 0x3fc3b7242d21fb64ULL,
       0x3fef8cbc0457f209ULL},
      {2016, 60, 3, 0x3fdef9d8be2d8ecaULL, 0x3fe6d8f93e1efcb8ULL,
       0x3fe0309b026b0b44ULL},
      {2016, 80, 0, 0x3fefcc54a8428ff5ULL, 0x3fb9b59487ba383bULL,
       0x3fa98b75e63d5168ULL},
      {2016, 80, 1, 0xbfb761bd0dc423b9ULL, 0x3fef747465de59c5ULL,
       0xbfc46a19f5751348ULL},
      {2016, 80, 2, 0xbfb0a7b7219f1d2cULL, 0x3fc3b3d179f57bdbULL,
       0x3fef8cce840c6423ULL},
      {2016, 80, 3, 0x3fdef04353e02d26ULL, 0x3fe6dc157f3a5da7ULL,
       0x3fe030cbd4ebc59bULL},
      {2016, 200, 0, 0x3fefed5d97d8a038ULL, 0x3fa744f00419aa50ULL,
       0x3fa97dab171d1fb8ULL},
      {2016, 200, 1, 0xbfa2f1067ae6e907ULL, 0x3fef91d9a0606450ULL,
       0xbfc460756ba18f18ULL},
      {2016, 200, 2, 0xbfacda3b16d1c0c0ULL, 0x3fc4183cff940ccfULL,
       0x3fef8d3d67bfcfb4ULL},
      {2016, 200, 3, 0x3fe0b5649f0f7b39ULL, 0x3fe5f784840e57b6ULL,
       0x3fe031f0bfdfacb4ULL},
      {2016, 365, 0, 0x3fef6bbd72a015eeULL, 0x3fc764f6ebd365c2ULL,
       0x3fa96ab26455fbb0ULL},
      {2016, 365, 1, 0xbfc621d7224b2eb0ULL, 0x3fef1b1103f2925bULL,
       0xbfc45331de807042ULL},
      {2016, 365, 2, 0xbfb3c8648252d0c0ULL, 0x3fc2dbc319a82026ULL,
       0x3fef8dd59683d5d1ULL},
      {2016, 365, 3, 0x3fdb098aa6842309ULL, 0x3fe80ebd1376730bULL,
       0x3fe033837781badeULL},
      {2021, 1, 0, 0x3fef74b5c6a0b9cdULL, 0x3fc6abbf433fdbc0ULL,
       0x3fa8cdf254b76e98ULL},
      {2021, 1, 1, 0xbfc5790c9a4fbdc4ULL, 0x3fef2719a3827e60ULL,
       0xbfc3e0186d8a6129ULL},
      {2021, 1, 2, 0xbfb31d475d1dcf64ULL, 0x3fc27f453107b222ULL,
       0x3fef92e707afbe73ULL},
      {2021, 1, 3, 0x3fdb5d52c17c72b8ULL, 0x3fe7ed9a33c1875cULL,
       0x3fe0416584cf5340ULL},
      {2021, 60, 0, 0x3fefce1eccc404deULL, 0x3fb956cc6621733eULL,
       0x3fa8c90848908912ULL},
      {2021, 60, 1, 0xbfb7253da97e2460ULL, 0x3fef7ad894945a99ULL,
       0xbfc3dbc5234243bdULL},
      {2021, 60, 2, 0xbfb01f56fa67c586ULL, 0x3fc32d662b14d342ULL,
       0x3fef93166f2ce03aULL},
      {2021, 60, 3, 0x3fdf0ebee491ab9aULL, 0x3fe6c58830a5f256ULL,
       0x3fe041f350b9f461ULL},
      {2021, 80, 0, 0x3fefccb2a222643aULL, 0x3fb9c87943dd0d5eULL,
       0x3fa8c75dc9e12174ULL},
      {2021, 80, 1, 0xbfb7961138d709e3ULL, 0x3fef79985f9c051eULL,
       0xbfc3da4dc08de781ULL},
      {2021, 80, 2, 0xbfb02f60719a731bULL, 0x3fc3285ddae6b4eeULL,
       0x3fef93267edfa898ULL},
      {2021, 80, 3, 0x3fdefa80d5780cd4ULL, 0x3fe6cc498a64f4e2ULL,
       0x3fe04223617a9ed7ULL},
      {2021, 200, 0, 0x3fefed3891062fdbULL, 0x3fa841ec70a6bff0ULL,
       0x3fa8bd5e6a19e0d0ULL},
      {2021, 200, 1, 0xbfa429645c03416eULL, 0x3fef96c7e2d790bcULL,
       0xbfc3d181169d9293ULL},
      {2021, 200, 2, 0xbfac2d82dddfcd78ULL, 0x3fc387864d8269ffULL,
       0x3fef9386c7811e65ULL},
      {2021, 200, 3, 0x3fe0b0453d468720ULL, 0x3fe5ee9b09665688ULL,
       0x3fe04343c2c153baULL},
      {2021, 365, 0, 0x3fef71352ddcc231ULL, 0x3fc6fb0282d6ac87ULL,
       0x3fa8af9e2459ed58ULL},
      {2021, 365, 1, 0xbfc5caab370d529cULL, 0x3fef249e80561eb6ULL,
       0xbfc3c566b1f2468eULL},
      {2021, 365, 2, 0xbfb31c96c8228954ULL, 0x3fc26033e31e4d5aULL,
       0x3fef940aeefacd61ULL},
      {2021, 365, 3, 0x3fdb41d12ffdeb12ULL, 0x3fe7f3205591c12bULL,
       0x3fe044d03f67caefULL},
      {2025, 1, 0, 0x3fef76e0d303aa04ULL, 0x3fc683b95bf91578ULL,
       0x3fa854105f08dd70ULL},
      {2025, 1, 1, 0xbfc55dcdccd1dd4dULL, 0x3fef2c8067a4a56dULL,
       0xbfc374d244379f61ULL},
      {2025, 1, 2, 0xbfb2b1d6484ca1e0ULL, 0x3fc21d8b733aac32ULL,
       0x3fef97729729df2aULL},
      {2025, 1, 3, 0x3fdb7733239c975eULL, 0x3fe7dcd6ac82b0acULL,
       0x3fe04f1b37f3d5ebULL},
      {2025, 60, 0, 0x3fefcec5960bd066ULL, 0x3fb93ff10d349fe2ULL,
       0x3fa84f222dec5eecULL},
      {2025, 60, 1, 0xbfb7253ad3144bd6ULL, 0x3fef7f07cc6d9c8dULL,
       0xbfc3707b63e6933cULL},
      {2025, 60, 2, 0xbfaf98853cce5824ULL, 0x3fc2c5ea64b61876ULL,
       0x3fef97a1205fe7a5ULL},
      {2025, 60, 3, 0x3fdf1b7db6be560fULL, 0x3fe6b75c9d7b4b56ULL,
       0x3fe04fa8e1c27ec1ULL},
      {2025, 80, 0, 0x3fefccfcbeb6344cULL, 0x3fb9cea06479d8d5ULL,
       0x3fa84d7647a66c73ULL},
      {2025, 80, 1, 0xbfb7b2d381c2ce24ULL, 0x3fef7d711816737bULL,
       0xbfc36f02ca0d1721ULL},
      {2025, 80, 2, 0xbfafc06a2b36d234ULL, 0x3fc2c00bff568e5dULL,
       0x3fef97b0e4b4019fULL},
      {2025, 80, 3, 0x3fdf021d19007b94ULL, 0x3fe6bfe515f8122eULL,
       0x3fe04fd8e6ee93e0ULL},
      {2025, 200, 0, 0x3fefed14ea50fc38ULL, 0x3fa8e9bdfc9f6c20ULL,
       0x3fa8436e7af93890ULL},
      {2025, 200, 1, 0xbfa4f9acf4d6a51cULL, 0x3fef9a69f7af73a2ULL,
       0xbfc3662ed5cf2316ULL},
      {2025, 200, 2, 0xbfabbcfd7863cdc8ULL, 0x3fc31b19045746f9ULL,
       0x3fef980f68e2f434ULL},
      {2025, 200, 3, 0x3fe0acbc0a3efeb7ULL, 0x3fe5e71bd776935fULL,
       0x3fe050f90288ed00ULL},
      {2025, 365, 0, 0x3fef736809373886ULL, 0x3fc6d2d8561ef122ULL,
       0x3fa835a2a14171b0ULL},
      {2025, 365, 1, 0xbfc5af41aa3cdd58ULL, 0x3fef2a0721a2333cULL,
       0xbfc35a0a6c90130eULL},
      {2025, 365, 2, 0xbfb2b0951cdf9978ULL, 0x3fc1fe87fd472eaeULL,
       0x3fef9891219baaf2ULL},
      {2025, 365, 3, 0x3fdb5bdbcbf72e11ULL, 0x3fe7e25aa51a698aULL,
       0x3fe052851ed99372ULL},
      {2026, 1, 0, 0x3fef76e0d303aa04ULL, 0x3fc683b95bf91578ULL,
       0x3fa854105f08dd70ULL},
      {2026, 1, 1, 0xbfc55dcdccd1dd4dULL, 0x3fef2c8067a4a56dULL,
       0xbfc374d244379f61ULL},
      {2026, 1, 2, 0xbfb2b1d6484ca1e0ULL, 0x3fc21d8b733aac32ULL,
       0x3fef97729729df2aULL},
      {2026, 1, 3, 0x3fdb7733239c975eULL, 0x3fe7dcd6ac82b0acULL,
       0x3fe04f1b37f3d5ebULL},
      {2026, 60, 0, 0x3fefcec5960bd066ULL, 0x3fb93ff10d349fe2ULL,
       0x3fa84f222dec5eecULL},
      {2026, 60, 1, 0xbfb7253ad3144bd6ULL, 0x3fef7f07cc6d9c8dULL,
       0xbfc3707b63e6933cULL},
      {2026, 60, 2, 0xbfaf98853cce5824ULL, 0x3fc2c5ea64b61876ULL,
       0x3fef97a1205fe7a5ULL},
      {2026, 60, 3, 0x3fdf1b7db6be560fULL, 0x3fe6b75c9d7b4b56ULL,
       0x3fe04fa8e1c27ec1ULL},
      {2026, 80, 0, 0x3fefccfcbeb6344cULL, 0x3fb9cea06479d8d5ULL,
       0x3fa84d7647a66c73ULL},
      {2026, 80, 1, 0xbfb7b2d381c2ce24ULL, 0x3fef7d711816737bULL,
       0xbfc36f02ca0d1721ULL},
      {2026, 80, 2, 0xbfafc06a2b36d234ULL, 0x3fc2c00bff568e5dULL,
       0x3fef97b0e4b4019fULL},
      {2026, 80, 3, 0x3fdf021d19007b94ULL, 0x3fe6bfe515f8122eULL,
       0x3fe04fd8e6ee93e0ULL},
      {2026, 200, 0, 0x3fefed14ea50fc38ULL, 0x3fa8e9bdfc9f6c20ULL,
       0x3fa8436e7af93890ULL},
      {2026, 200, 1, 0xbfa4f9acf4d6a51cULL, 0x3fef9a69f7af73a2ULL,
       0xbfc3662ed5cf2316ULL},
      {2026, 200, 2, 0xbfabbcfd7863cdc8ULL, 0x3fc31b19045746f9ULL,
       0x3fef980f68e2f434ULL},
      {2026, 200, 3, 0x3fe0acbc0a3efeb7ULL, 0x3fe5e71bd776935fULL,
       0x3fe050f90288ed00ULL},
      {2026, 365, 0, 0x3fef736809373886ULL, 0x3fc6d2d8561ef122ULL,
       0x3fa835a2a14171b0ULL},
      {2026, 365, 1, 0xbfc5af41aa3cdd58ULL, 0x3fef2a0721a2333cULL,
       0xbfc35a0a6c90130eULL},
      {2026, 365, 2, 0xbfb2b0951cdf9978ULL, 0x3fc1fe87fd472eaeULL,
       0x3fef9891219baaf2ULL},
      {2026, 365, 3, 0x3fdb5bdbcbf72e11ULL, 0x3fe7e25aa51a698aULL,
       0x3fe052851ed99372ULL},
  };
  const double vecs[][3] = {
      {1.0, 0.0, 0.0},
      {0.0, 1.0, 0.0},
      {0.0, 0.0, 1.0},
      {0.5773502691896258, 0.5773502691896258, 0.5773502691896258}};
  int cached_year = -1;
  int cached_day = -1;
  tiegcm::GeopackState state;
  for (const auto& g : kGolden) {
    if (g.year != cached_year || g.day != cached_day) {
      auto recalc = tiegcm::RecalcGeopack(g.year, g.day, 12, 30, 45, &state);
      ASSERT_TRUE(recalc.has_value())
          << recalc.error() << " " << g.year << " " << g.day;
      cached_year = g.year;
      cached_day = g.day;
    }
    const auto& v = vecs[g.vec_idx];
    double cx = 0.0, cy = 0.0, cz = 0.0;
    tiegcm::GeoToSm(state, v[0], v[1], v[2], &cx, &cy, &cz);
    const double fx = std::bit_cast<double>(g.fx_bits);
    const double fy = std::bit_cast<double>(g.fy_bits);
    const double fz = std::bit_cast<double>(g.fz_bits);
    const auto gap = [](double a, double b) {
      const auto ua = std::bit_cast<std::uint64_t>(a);
      const auto ub = std::bit_cast<std::uint64_t>(b);
      return ua > ub ? ua - ub : ub - ua;
    };
    EXPECT_LE(gap(fx, cx), 32u)
        << g.year << " " << g.day << " xsm " << fx << " vs " << cx;
    EXPECT_LE(gap(fy, cy), 32u)
        << g.year << " " << g.day << " ysm " << fy << " vs " << cy;
    EXPECT_LE(gap(fz, cz), 32u)
        << g.year << " " << g.day << " zsm " << fz << " vs " << cz;
  }
}

TEST(GeopackPort, MjdToUtMatchesFortran) {
  struct MjdGolden {
    std::uint64_t mjd_bits;
    int year;
    int doy;
    int month;
    int day;
    int hour;
    int minute;
    std::uint64_t sec_bits;
  };
  static constexpr MjdGolden kGolden[] = {
      {0x40e7628000000000ULL, 1990, 1, 1, 1, 0, 0, 0x0000000000000000ULL},
      {0x40e92b0000000000ULL, 2000, 1, 1, 1, 0, 0, 0x0000000000000000ULL},
      {0x40e92b1000000000ULL, 2000, 1, 1, 1, 12, 0, 0x0000000000000000ULL},
      {0x40e9905000000000ULL, 2002, 80, 3, 21, 12, 0, 0x0000000000000000ULL},
      {0x40ec8e8000000000ULL, 2019, 1, 1, 1, 0, 0, 0x0000000000000000ULL},
      {0x40ecbc2000000000ULL, 2020, 1, 1, 1, 0, 0, 0x0000000000000000ULL},
      {0x40ecbc3000000000ULL, 2020, 1, 1, 1, 12, 0, 0x0000000000000000ULL},
      {0x40eccf0800000000ULL, 2020, 152, 5, 31, 6, 0, 0x0000000000000000ULL},
  };
  for (const auto& g : kGolden) {
    const double mjd = std::bit_cast<double>(g.mjd_bits);
    auto ours = tiegcm::MjdToUt(mjd);
    ASSERT_TRUE(ours.has_value()) << ours.error() << " mjd=" << mjd;
    EXPECT_EQ(ours->year, g.year) << mjd;
    EXPECT_EQ(ours->doy, g.doy) << mjd;
    EXPECT_EQ(ours->month, g.month) << mjd;
    EXPECT_EQ(ours->day, g.day) << mjd;
    EXPECT_EQ(ours->hour, g.hour) << mjd;
    EXPECT_EQ(ours->minute, g.minute) << mjd;
    EXPECT_EQ(std::bit_cast<std::uint64_t>(ours->second), g.sec_bits) << mjd;
  }
}
