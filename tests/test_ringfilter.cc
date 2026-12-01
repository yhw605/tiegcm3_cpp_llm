#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "constants.h"
#include "grid.h"
#include "ringfilter.h"

extern "C" void ringfilter_ref(double* f, const int* nlon, const int* nlat,
                               const int* lev0, const int* lev1,
                               const int* order, const int* lat,
                               const int* oplus, const double* dlamda,
                               const int* nlat_filter, const int* chunk_array);

namespace {

// 5°×5° -> nlat=36, nlon=72, matching cons.F:331-335: nlat_filter=5, chunk_array = (/3,9,18,36,36/).
tiegcm::Grid CoarseGrid() {
  tiegcm::GridSpec spec;
  spec.dlat_deg = 5;
  spec.dlon_deg = 5;
  spec.dlev = 0.5;
  spec.zibot = -7;
  spec.zitop = 7;
  spec.nres_grid = 5;
  auto grid = tiegcm::Grid::FromSpec(spec);
  if (!grid) {
    throw std::runtime_error(grid.error());
  }
  return *grid;
}

constexpr int kLev0 = 1;
constexpr int kLev1 = 4;
constexpr int kOrder = 3;

// Full longitude ring for one latitude circle, longitudes 1..nlon+4; periodic points left empty for RingFilter to populate.
tiegcm::Field<3> MakeRing(const tiegcm::Grid& grid) {
  return tiegcm::Field<3>({kLev0, 1, 1}, {kLev1, grid.Nlonp4(), grid.Nlat()});
}

double ZonalSum(const tiegcm::Field<3>& f, const tiegcm::Grid& grid, int lat,
                int k) {
  double sum = 0;
  for (int i = 1; i <= grid.Nlon(); ++i) {
    sum += f(k, i + 2, lat);
  }
  return sum;
}

// Table from cons.F:331-335, including the Southern Hemisphere half folded as nlat-lat+1.
TEST(RingFilterChunks, MatchesConsTableForCoarseGrid) {
  const tiegcm::Grid grid = CoarseGrid();
  const tiegcm::DerivedConstants constants(grid, 60, 0);
  const int nlat = grid.Nlat();
  ASSERT_EQ(nlat, 36);
  EXPECT_EQ(constants.NlatFilter(), 5);
  const int expected[6] = {3, 9, 18, 36, 36, 0};
  for (int row = 1; row <= 5; ++row) {
    EXPECT_EQ(constants.FilterChunks(row), expected[row - 1]) << "北极 lat=" << row;
    EXPECT_EQ(constants.FilterChunks(nlat - row + 1), expected[row - 1])
        << "南极 lat=" << nlat - row + 1;
  }
  // Zero outside the filter bands, including immediately beyond the two nlat_filter rings.
  EXPECT_EQ(constants.FilterChunks(6), 0);
  EXPECT_EQ(constants.FilterChunks(nlat - 5), 0);
  EXPECT_EQ(constants.FilterChunks(nlat / 2), 0);
}

// After fx reconstruction, the sum per chunk (linear) or full ring (both) remains 0, so the zonal mean is
// conserved bitwise—this is the assertion from doc-20 §7 for WP2. Distinct per-level fields also verify no cross-level leakage.
TEST(RingFilter, PreservesZonalMeanPerLevel) {
  const tiegcm::Grid grid = CoarseGrid();
  const tiegcm::DerivedConstants constants(grid, 60, 0);
  const int nlon = grid.Nlon();
  for (const int lat : {1, 3, 5, grid.Nlat(), grid.Nlat() - 2}) {
    tiegcm::Field<3> f = MakeRing(grid);
    std::vector<double> before;
    for (int k = kLev0; k <= kLev1; ++k) {
      for (int i = 1; i <= nlon; ++i) {
        // Distinct constant floor per level plus a perturbation of distinct wavenumber so level sums differ.
        const double value =
            100.0 * k + 7.0 * std::sin(3.0 * k * i * constants.Dlamda()) +
            0.5 * std::cos((5 * k) * i * constants.Dlamda());
        f(k, i + 2, lat) = value;
      }
      before.push_back(ZonalSum(f, grid, lat, k));
    }
    tiegcm::RingFilter(constants, grid, &f, kLev0, kLev1, lat, kOrder,
                       tiegcm::RingFilterKind::kLinear);
    for (int k = kLev0; k <= kLev1; ++k) {
      const double after = ZonalSum(f, grid, lat, k);
      EXPECT_NEAR(after, before[static_cast<std::size_t>(k - kLev0)],
                  1.0e-13 * std::abs(before[static_cast<std::size_t>(k - kLev0)]))
          << "纬向平均没守恒 @lat=" << lat << " k=" << k;
    }
  }
}

// The OPLUS branch uses piecewise quadratic reconstruction where per-chunk means are inherently conserved
// (fa/fb in ringfilter.F:96-98 are determined from this condition), so zonal mean is also conserved.
TEST(RingFilter, OplusKindAlsoPreservesZonalMean) {
  const tiegcm::Grid grid = CoarseGrid();
  const tiegcm::DerivedConstants constants(grid, 60, 0);
  const int nlon = grid.Nlon();
  const int lat = 2;
  tiegcm::Field<3> f = MakeRing(grid);
  std::vector<double> before;
  for (int k = kLev0; k <= kLev1; ++k) {
    for (int i = 1; i <= nlon; ++i) {
      f(k, i + 2, lat) = 300.0 + 11.0 * k * std::sin(4.0 * i * constants.Dlamda());
    }
    before.push_back(ZonalSum(f, grid, lat, k));
  }
  tiegcm::RingFilter(constants, grid, &f, kLev0, kLev1, lat, kOrder,
                     tiegcm::RingFilterKind::kOplus);
  for (int k = kLev0; k <= kLev1; ++k) {
    EXPECT_NEAR(ZonalSum(f, grid, lat, k),
                before[static_cast<std::size_t>(k - kLev0)],
                1.0e-13 * std::abs(before[static_cast<std::size_t>(k - kLev0)]))
        << "k=" << k;
  }
}

// When nchnk=0, ringfilter.F:38 returns immediately; the field must remain bit-identical.
TEST(RingFilter, MidLatitudeIsIdentity) {
  const tiegcm::Grid grid = CoarseGrid();
  const tiegcm::DerivedConstants constants(grid, 60, 0);
  const int nlon = grid.Nlon();
  const int lat = grid.Nlat() / 2;
  ASSERT_EQ(constants.FilterChunks(lat), 0);
  tiegcm::Field<3> f = MakeRing(grid);
  tiegcm::Field<3> copy = MakeRing(grid);
  for (int k = kLev0; k <= kLev1; ++k) {
    for (int i = 1; i <= nlon; ++i) {
      f(k, i + 2, lat) = 1.0 + 0.01 * (i + 137 * k);
      copy(k, i + 2, lat) = f(k, i + 2, lat);
    }
  }
  tiegcm::RingFilter(constants, grid, &f, kLev0, kLev1, lat, kOrder,
                     tiegcm::RingFilterKind::kLinear);
  for (int k = kLev0; k <= kLev1; ++k) {
    for (int i = 1; i <= nlon; ++i) {
      EXPECT_EQ(f(k, i + 2, lat), copy(k, i + 2, lat)) << "@i=" << i << " k=" << k;
    }
  }
}

// A constant field is a fixed point of the filter: a0 absorbs everything and fx is identically 0.
TEST(RingFilter, ConstantFieldIsFixedPoint) {
  const tiegcm::Grid grid = CoarseGrid();
  const tiegcm::DerivedConstants constants(grid, 60, 0);
  const int nlon = grid.Nlon();
  const int lat = 1;
  tiegcm::Field<3> f = MakeRing(grid);
  for (int k = kLev0; k <= kLev1; ++k) {
    const double c = 250.0 + 10.0 * k;
    for (int i = 1; i <= nlon; ++i) {
      f(k, i + 2, lat) = c;
    }
    tiegcm::RingFilter(constants, grid, &f, k, k, lat, kOrder,
                       tiegcm::RingFilterKind::kLinear);
    for (int i = 1; i <= nlon; ++i) {
      EXPECT_NEAR(f(k, i + 2, lat), c, 1.0e-12 * c) << "@i=" << i << " k=" << k;
    }
    EXPECT_NEAR(f(k, 1, lat), c, 1.0e-12 * c);
    EXPECT_NEAR(f(k, 2, lat), c, 1.0e-12 * c);
    EXPECT_NEAR(f(k, nlon + 3, lat), c, 1.0e-12 * c);
    EXPECT_NEAR(f(k, nlon + 4, lat), c, 1.0e-12 * c);
  }
}

// Grid-scale noise (wavenumber nlon/4, period 4) is beyond the order=3 cutoff, and the chunk length is an exact
// multiple of its period, so the entire ring is damped to zero. This is the desired polar behavior.
TEST(RingFilter, DampsGridScaleNoiseAtPole) {
  const tiegcm::Grid grid = CoarseGrid();
  const tiegcm::DerivedConstants constants(grid, 60, 0);
  const int nlon = grid.Nlon();
  const int lat = 1;
  ASSERT_EQ(constants.FilterChunks(lat), 3);
  ASSERT_EQ(nlon % constants.FilterChunks(lat), 0);
  tiegcm::Field<3> f = MakeRing(grid);
  const double mean = 500.0;
  const double amp = 3.0e4;
  for (int k = kLev0; k <= kLev1; ++k) {
    for (int i = 1; i <= nlon; ++i) {
      const int wave = nlon / 4;
      f(k, i + 2, lat) = mean + amp * std::sin(wave * i * constants.Dlamda());
    }
  }
  tiegcm::RingFilter(constants, grid, &f, kLev0, kLev1, lat, kOrder,
                     tiegcm::RingFilterKind::kLinear);
  for (int k = kLev0; k <= kLev1; ++k) {
    for (int i = 1; i <= nlon; ++i) {
      EXPECT_NEAR(f(k, i + 2, lat), mean, 1.0e-9 * amp)
          << "噪声没被压掉 @i=" << i << " k=" << k;
    }
  }
}

// The trailing four lines (ringfilter.F:154-156) write periodic points as continuations of the full ring.
TEST(RingFilter, WritesPeriodicPoints) {
  const tiegcm::Grid grid = CoarseGrid();
  const tiegcm::DerivedConstants constants(grid, 60, 0);
  const int nlon = grid.Nlon();
  const int lat = 4;
  tiegcm::Field<3> f = MakeRing(grid);
  for (int k = kLev0; k <= kLev1; ++k) {
    for (int i = 1; i <= nlon; ++i) {
      f(k, i + 2, lat) = k + std::sin(2.0 * i * constants.Dlamda()) + 0.3 * i;
    }
  }
  tiegcm::RingFilter(constants, grid, &f, kLev0, kLev1, lat, kOrder,
                     tiegcm::RingFilterKind::kLinear);
  for (int k = kLev0; k <= kLev1; ++k) {
    EXPECT_DOUBLE_EQ(f(k, 1, lat), f(k, nlon + 1, lat)) << "k=" << k;
    EXPECT_DOUBLE_EQ(f(k, 2, lat), f(k, nlon + 2, lat)) << "k=" << k;
    EXPECT_DOUBLE_EQ(f(k, nlon + 3, lat), f(k, 3, lat)) << "k=" << k;
    EXPECT_DOUBLE_EQ(f(k, nlon + 4, lat), f(k, 4, lat)) << "k=" << k;
  }
}

// The order parameter is actually used: wavenumber 3 is within the order=3 cutoff, so wm equals the original
// field, fx is identically 0, and the filter is identity; with order=1 it falls into fx, and the chunk length
// at lat=1 is an integer period of it, so chunk averaging flattens it.
TEST(RingFilter, OrderIsHonoured) {
  const tiegcm::Grid grid = CoarseGrid();
  const tiegcm::DerivedConstants constants(grid, 60, 0);
  const int nlon = grid.Nlon();
  const int lat = 1;
  ASSERT_EQ(constants.FilterChunks(lat), 3);
  ASSERT_EQ(nlon / 3 % 24, 0) << "块长应是波数 3 的整周期";
  tiegcm::Field<3> low = MakeRing(grid);
  tiegcm::Field<3> high = MakeRing(grid);
  for (int k = kLev0; k <= kLev1; ++k) {
    for (int i = 1; i <= nlon; ++i) {
      const double value = 1000.0 + 50.0 * std::cos(3.0 * i * constants.Dlamda());
      low(k, i + 2, lat) = value;
      high(k, i + 2, lat) = value;
    }
  }
  tiegcm::RingFilter(constants, grid, &high, kLev0, kLev1, lat, 3,
                     tiegcm::RingFilterKind::kLinear);
  tiegcm::RingFilter(constants, grid, &low, kLev0, kLev1, lat, 1,
                     tiegcm::RingFilterKind::kLinear);
  for (int k = kLev0; k <= kLev1; ++k) {
    for (int i = 1; i <= nlon; ++i) {
      const double original =
          1000.0 + 50.0 * std::cos(3.0 * i * constants.Dlamda());
      EXPECT_NEAR(high(k, i + 2, lat), original, 1.0e-12 * 1000.0)
          << "order=3 不该动波数 3 @i=" << i << " k=" << k;
      EXPECT_NEAR(low(k, i + 2, lat), 1000.0, 1.0e-12 * 1000.0)
          << "order=1 该把波数 3 抹平 @i=" << i << " k=" << k;
    }
  }
}

// Point-by-point comparison against a self-contained copy of tiegcm/src/ringfilter.F (cpp/fortran/ringfilter_ref.F90).
// Exercises both branches (piecewise linear / OPLUS piecewise quadratic), all polar rings, and multiple orders.
// Reference f layout is (level, lon) with level fastest, matching a contiguous fixed-lat slice of Field<3>,
// so &f(lev0, 1, lat) is passed directly.
TEST(RingFilter, MatchesFortranReference) {
  const tiegcm::Grid grid = CoarseGrid();
  const tiegcm::DerivedConstants constants(grid, 60, 0);
  const int nlon = grid.Nlon();
  const int nlat = grid.Nlat();
  const int lev0 = kLev0;
  const int lev1 = kLev1;
  std::vector<int> chunks(static_cast<std::size_t>(constants.NlatFilter()));
  for (int row = 1; row <= constants.NlatFilter(); ++row) {
    chunks[static_cast<std::size_t>(row - 1)] = constants.FilterChunks(row);
  }
  ASSERT_EQ(chunks, (std::vector<int>{3, 9, 18, 36, 36}));
  const int nlat_filter = constants.NlatFilter();
  const double dlamda = constants.Dlamda();

  for (const auto kind :
       {tiegcm::RingFilterKind::kLinear, tiegcm::RingFilterKind::kOplus}) {
    const int oplus = kind == tiegcm::RingFilterKind::kOplus ? 1 : 0;
    for (const int order : {1, 3}) {
      for (int lat = 1; lat <= nlat; ++lat) {
        tiegcm::Field<3> mine = MakeRing(grid);
        tiegcm::Field<3> ref = MakeRing(grid);
        // Distinct constant floor per level plus multi-wavenumber perturbations and a longitude-increasing ramp to expose
        // any index or level mismatch. Pre-fill periodic points with a poison value: when filtering actually runs they are
        // overwritten by ringfilter.F:154-156; outside the filter bands both sides retain the poison value.
        for (int k = lev0; k <= lev1; ++k) {
          for (int i = 1; i <= nlon + 4; ++i) {
            const bool periodic = i <= 2 || i > nlon + 2;
            const double value =
                periodic
                    ? -777.0
                    : 200.0 * k +
                          13.0 * std::sin((2 + k) * (i - 2) * dlamda) +
                          0.7 * k * (i - 2);
            mine(k, i, lat) = value;
            ref(k, i, lat) = value;
          }
        }
        tiegcm::RingFilter(constants, grid, &mine, lev0, lev1, lat, order, kind);
        ringfilter_ref(&ref(lev0, 1, lat), &nlon, &nlat, &lev0, &lev1, &order,
                       &lat, &oplus, &dlamda, &nlat_filter, chunks.data());
        for (int k = lev0; k <= lev1; ++k) {
          for (int i = 1; i <= nlon + 4; ++i) {
            const double expected = ref(k, i, lat);
            EXPECT_NEAR(mine(k, i, lat), expected,
                        1.0e-13 * std::max(1.0, std::abs(expected)))
                << "与 Fortran 参考不一致 oplus=" << oplus << " order=" << order
                << " lat=" << lat << " i=" << i << " k=" << k;
          }
        }
      }
    }
  }
}

}  // namespace

