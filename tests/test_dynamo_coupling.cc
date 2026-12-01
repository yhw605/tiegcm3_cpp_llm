#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "dynamo_coupling.h"
#include "esmf_regrid.h"

namespace {

std::vector<double> Repeat(int n, double value) {
  return std::vector<double>(static_cast<std::size_t>(n), value);
}

tiegcm::DynamoRegrid IdentityMap() {
  const std::vector<double> geo_lon = {-180, -90, 0, 90};
  const std::vector<double> geo_lat = {-45, 0, 45};
  const std::vector<double> mag_lon_1d = {-180, -90, 0, 90, -180};
  const std::vector<double> mag_lat_1d = {-90, -45, 0, 45, 90};
  std::vector<double> mag_lon(mag_lon_1d.size() * mag_lat_1d.size());
  std::vector<double> mag_lat(mag_lon.size());
  for (int j = 0; j < 5; ++j) {
    for (int i = 0; i < 5; ++i) {
      mag_lon[j * 5 + i] = mag_lon_1d[i];
      mag_lat[j * 5 + i] = mag_lat_1d[j];
    }
  }
  std::vector<double> dest_lon(geo_lon.size() * geo_lat.size());
  std::vector<double> dest_lat(dest_lon.size());
  for (int j = 0; j < 3; ++j) {
    for (int i = 0; i < 4; ++i) {
      dest_lon[j * 4 + i] = geo_lon[i];
      dest_lat[j * 4 + i] = geo_lat[j];
    }
  }
  auto map = tiegcm::MakeDynamoRegrid(4, 3, 3, 2, 4, 5, 4, 3, geo_lon, geo_lat,
                                      mag_lon, mag_lat, dest_lon, dest_lat);
  EXPECT_TRUE(map.has_value()) << (map ? "" : map.error());
  return map ? *map : tiegcm::DynamoRegrid{};
}

}  // namespace

TEST(DynamoCoupling, PotentialLandsOnModelLevelsAndThePeriodicColumnMatches) {
  const tiegcm::DynamoRegrid map = IdentityMap();
  ASSERT_EQ(map.nmlev, 5);
  std::vector<double> poten(4 * 3 * 3, 7.0);
  const std::vector<double> phim = tiegcm::PotentialToMagnetic(map, poten);
  ASSERT_EQ(phim.size(), static_cast<std::size_t>(5 * 5 * 5));
  auto at = [](int i, int j, int k) {
    return (static_cast<std::size_t>(j - 1) * 5 + (i - 1)) * 5 + (k - 1);
  };
  for (int j = 1; j <= 5; ++j) {
    for (int i = 1; i <= 5; ++i) {
      EXPECT_DOUBLE_EQ(phim[at(i, j, 1)], 0.0);
      EXPECT_DOUBLE_EQ(phim[at(i, j, 2)], 0.0);
      EXPECT_DOUBLE_EQ(phim[at(i, j, 3)], 7.0);
      EXPECT_DOUBLE_EQ(phim[at(i, j, 5)], 7.0);
      EXPECT_DOUBLE_EQ(phim[at(5, j, 4)], phim[at(1, j, 4)]);
    }
  }
  const std::vector<double> back = tiegcm::MagneticToModelLevels(map, phim);
  ASSERT_EQ(back.size(), static_cast<std::size_t>(4 * 3 * 3));
  for (double value : back) {
    EXPECT_DOUBLE_EQ(value, 7.0);
  }
}

TEST(DynamoCoupling, VerticalFieldUsesThePackedModelLevel) {
  const tiegcm::DynamoRegrid map = IdentityMap();
  std::vector<double> phim(5 * 5 * 5, 0.0);
  for (int j = 1; j <= 5; ++j) {
    for (int i = 1; i <= 5; ++i) {
      for (int k = 1; k <= 5; ++k) {
        phim[((j - 1) * 5 + (i - 1)) * 5 + (k - 1)] = k;
      }
    }
  }
  const std::vector<double> ones = Repeat(5, 1.0);
  // Rectangle covers the entire destination grid: the output layout of the np=1 path matches the global layout.
  const tiegcm::DynamoRect full_rect{1, map.out_nlon, 1, map.out_nlat};
  auto electric =
      tiegcm::GeographicElectricField(map, full_rect, phim, ones, ones);
  ASSERT_TRUE(electric.has_value()) << electric.error();
  ASSERT_EQ(electric->ez.size(), static_cast<std::size_t>(4 * 3 * 3));
  for (int n = 0; n < 4 * 3; ++n) {
    EXPECT_NEAR(electric->ex[n * 3 + 0], 0.0, 1e-12);
    EXPECT_NEAR(electric->ey[n * 3 + 0], 0.0, 1e-12);
    EXPECT_NEAR(electric->ez[n * 3 + 0], -2.0, 1e-12);
    EXPECT_NEAR(electric->ez[n * 3 + 2], 0.0, 1e-12);
  }
}

// The destination-side rectangular-slice route (doc 20 §6.73) must match the "full-globe + extract-levels" path
// used by np=1 pointwise: in a single process LocalComm reports size=1 so production takes the full-globe path;
// here we run both paths manually and compare. Both compute the same destination points, and weights depend only on point coordinates and source grid.
TEST(DynamoCoupling, TheRectRouteMatchesTheFullDomainRoute) {
  const tiegcm::DynamoRegrid map = IdentityMap();
  const int nmlon = map.nmlon;
  const int nmlonp1 = map.nmlonp1;
  const int nmlat = map.nmlat;
  const int nmlev = map.nmlev;
  const int nlev = map.nlevp1;
  const int extra = map.extra;
  std::vector<double> mag3d(static_cast<std::size_t>(nmlonp1) * nmlat * nmlev);
  for (int j = 1; j <= nmlat; ++j) {
    for (int i = 1; i <= nmlonp1; ++i) {
      for (int k = 1; k <= nmlev; ++k) {
        mag3d[static_cast<std::size_t>((j - 1) * nmlonp1 + (i - 1)) * nmlev +
              (k - 1)] = 1.0 * i + 3.0 * j + 0.25 * k;
      }
    }
  }

  const tiegcm::DynamoRect rect{2, 3, 1, 2};
  tiegcm::MagneticToModelScratch ref;
  tiegcm::MagneticToModelLevelsInto(map, rect, mag3d, &ref);
  const int ni = rect.i1 - rect.i0 + 1;
  const int nj = rect.j1 - rect.j0 + 1;
  ASSERT_EQ(ref.model.size(), static_cast<std::size_t>(ni) * nj * nlev);

  auto opened = tiegcm::OpenMagToGeoRect(*map.routes, rect.i0, rect.i1, rect.j0,
                                        rect.j1);
  ASSERT_TRUE(opened.has_value()) << opened.error();
  std::vector<double> compact(static_cast<std::size_t>(nmlon) * nmlat * nmlev);
  for (int j = 1; j <= nmlat; ++j) {
    for (int i = 1; i <= nmlon; ++i) {
      for (int k = 0; k < nmlev; ++k) {
        compact[static_cast<std::size_t>((j - 1) * nmlon + (i - 1)) * nmlev +
                k] = mag3d[static_cast<std::size_t>((j - 1) * nmlonp1 + (i - 1)) *
                               nmlev +
                           k];
      }
    }
  }
  std::vector<double> full(static_cast<std::size_t>(ni) * nj * nmlev, -1.0);
  tiegcm::EsmfMagToGeoRect(*map.routes, rect.i0, rect.i1, rect.j0, rect.j1,
                           nmlev, compact, full);
  std::vector<double> got(static_cast<std::size_t>(ni) * nj * nlev, 0.0);
  for (std::size_t c = 0; c < static_cast<std::size_t>(ni) * nj; ++c) {
    for (int k = 1; k <= nlev; ++k) {
      got[c * nlev + (k - 1)] = full[c * nmlev + (extra + k - 1)];
    }
  }

  for (std::size_t n = 0; n < got.size(); ++n) {
    EXPECT_TRUE(std::isfinite(got[n])) << n;
    EXPECT_EQ(ref.model[n], got[n]) << "格子 " << n;
  }
}
