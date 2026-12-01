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

// 5°×5° → nlat=36、nlon=72，cons.F:331-335 认这一档：nlat_filter=5，
// chunk_array = (/3,9,18,36,36/)。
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

// 一条纬圈的整圈场，经度 1..nlon+4，周期点先留空由 RingFilter 自己写。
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

// cons.F:331-335 那张表，含南半球按 nlat-lat+1 折回的那一半。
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
  // 圈外一律为 0，包括紧贴 nlat_filter 的那两圈之外。
  EXPECT_EQ(constants.FilterChunks(6), 0);
  EXPECT_EQ(constants.FilterChunks(nlat - 5), 0);
  EXPECT_EQ(constants.FilterChunks(nlat / 2), 0);
}

// fx 重构后每块（线性）或整圈（两种）的和仍为 0，所以纬向平均逐位守恒——这是
// doc-20 §7 给 WP2 的那条断言。用逐层不同的场，顺带验证层之间不串。
TEST(RingFilter, PreservesZonalMeanPerLevel) {
  const tiegcm::Grid grid = CoarseGrid();
  const tiegcm::DerivedConstants constants(grid, 60, 0);
  const int nlon = grid.Nlon();
  for (const int lat : {1, 3, 5, grid.Nlat(), grid.Nlat() - 2}) {
    tiegcm::Field<3> f = MakeRing(grid);
    std::vector<double> before;
    for (int k = kLev0; k <= kLev1; ++k) {
      for (int i = 1; i <= nlon; ++i) {
        // 每层一个不同的常值底 + 一个不同波数的扰动，让各层的和互不相等。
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

// OPLUS 那一支走分段二次重构，块内均值本身就守恒（ringfilter.F:96-98 的
// fa/fb 是照着这个条件定的），纬向平均当然也守恒。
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

// nchnk=0 时 ringfilter.F:38 直接返回，场必须一个位都不动。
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

// 常值场是滤波的不动点：a0 吃掉全部，fx 恒为 0。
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

// 格点尺度噪声（波数 nlon/4，周期 4）在 order=3 的截断之外，块长又正好是它的
// 整数倍，所以整条圈被压到零。这正是极区要的效果。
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

// 结尾那四行（ringfilter.F:154-156）把周期点写成整圈的延续。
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

// order 这个参数真的在用：波数 3 的波在 order=3 的截断之内，wm 就等于原场、
// fx 恒为 0，滤波是恒等；换成 order=1 它就落进 fx，而 lat=1 的块长正好是它的
// 一个整周期，块均值把它抹平。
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

// 与 tiegcm/src/ringfilter.F 的自足拷贝（cpp/fortran/ringfilter_ref.F90）逐点
// 对拍。两个分支（分段线性 / OPLUS 的分段二次）、全部极圈、多个 order 都过一遍。
// 参考实现的 f 布局是 (层, 经度) 层最快，正好是 Field<3> 固定 lat 时的连续切片，
// 所以直接把 &f(lev0, 1, lat) 传进去。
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
        // 每层一个不同的常值底，加多波数扰动与一个随经度增长的斜坡，让任何下标
        // 或层间错位都会露出来。周期点先填成毒值：滤波真的跑过时它们会被
        // ringfilter.F:154-156 覆盖，没跑过（圈外）则两边都保持毒值。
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

