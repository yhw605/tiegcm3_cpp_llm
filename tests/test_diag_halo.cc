// 三维诊断场晕区交换的独立检验，对应 mpi.F 的 mp_bndlats_f3d + mp_bndlons_f3d
// （ExchangeHalo3d）与 mp_polelats_f3d（ExchangePoleHalos3d）。末尾两条是
// mp_periodic_f3d/mp_periodic_f2d（PeriodicLons3d/2d，oplus 的两个新调用点）。
//
// 不用「和 np=1 比」的做法：np=1 全地球参考在本实现里跑不出来——FillHalos 与
// ExchangeHalo3d 都用 MPI_COMM_WORLD，FillPole 里还有 MPI_Comm_split 这种集合
// 调用，单个 rank 无法独立走一遍。改用解析场当预言：所有 (k,i,j) 互不相等，
// 每个 rank 都能闭式算出任意全局下标的应有值，无需第二次运行。
//
// 两个断言分工不同，合起来覆盖全部出错方式：
//   * 搬运是否正确：全场灌解析值，交换后每个位置必须仍是它自己那个全局下标的值。
//     对象错、槽位次序错、行列范围错都会把一个不同全局下标的值搬进来，而解析值
//     两两不同，因此必然被抓住。这条也覆盖四个角点。
//   * 边界守卫：内部灌解析值、晕区灌毒值，非角点的晕区位置要么被邻居的内部值
//     填上、要么按 Fortran 的守卫（极地 lat0==1/lat1==nlat，东西端 lon0==1/
//     lon1==nlonp4）保持毒值不变。
//
// 角点不参与第二个断言，因为角点由经度交换写入、其来源是邻居的纬度晕区行；当该
// 行落在邻居自己的守卫上（例如两邻任务同为 lat0==1）时，写来的就是未填充的值。
// Fortran 有完全相同的行为——hdif1 本地算到 lat1+1，再靠这两次交换补最外一圈，
// 补不到的位置保持原样。所以角点的有效性只能在真实管线里检验，见
// test_temperature 的多进程对照。
#include <gtest/gtest.h>
#include <mpi.h>

#include <cmath>
#include <optional>
#include <utility>
#include <vector>

#include "diag_halo.h"
#include "domain.h"
#include "field.h"
#include "grid.h"
#include "test_data.h"

namespace {

constexpr double kPoison = -7.777e11;

// 每个全局 (k,i,j) 唯一确定，且两两不相等。
double Analytic(int k, int i, int j) {
  return 1.0 + 1.7 * k + 0.013 * i + 0.41 * j;
}

class DiagHaloTest : public ::testing::Test {
 protected:
  void SetUp() override {
    MPI_Comm_size(MPI_COMM_WORLD, &size_);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
    auto decomposed = tiegcm::testing::Decompose(size_, rank_);
    ASSERT_TRUE(decomposed.has_value());
    decomposition_ = *decomposed;

    auto grid = tiegcm::testing::LoadOneDayGrid();
    ASSERT_TRUE(grid.has_value()) << grid.error();
    auto domain = tiegcm::Domain::Create(
        *grid, decomposition_.ntask_lon, decomposition_.ntask_lat,
        decomposition_.rank_lon, decomposition_.rank_lat);
    ASSERT_TRUE(domain.has_value()) << domain.error();
    grid_ = *grid;
    domain_ = *domain;
  }

  // 与 ThermalWorkspace 的体元同一范围：(1:nlevp1, lon0-2:lon1+2,
  // lat0-2:lat1+2)。
  [[nodiscard]] tiegcm::Field<3> MakeField() const {
    return tiegcm::Field<3>({1, Lon0() - 2, Lat0() - 2},
                            {grid_.Nlevp1(), Lon1() + 2, Lat1() + 2});
  }

  // everywhere 为真时整块（含晕区）都灌解析值。
  void Fill(tiegcm::Field<3>* field, bool everywhere) const {
    for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
      for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
        const bool inside = everywhere || IsInterior(i, j);
        for (int k = 1; k <= grid_.Nlevp1(); ++k) {
          (*field)(k, i, j) = inside ? Analytic(k, i, j) : kPoison;
        }
      }
    }
  }

  [[nodiscard]] bool IsInterior(int i, int j) const {
    return i >= Lon0() && i <= Lon1() && j >= Lat0() && j <= Lat1();
  }

  // 非角点、由纬度交换负责的位置：晕区行 × 内部经度。
  [[nodiscard]] bool IsRowHalo(int i, int j) const {
    const bool row = j == Lat0() - 2 || j == Lat0() - 1 || j == Lat1() + 1 ||
                     j == Lat1() + 2;
    return row && i >= Lon0() && i <= Lon1();
  }

  // 非角点、由经度交换负责的位置：晕区列 × 内部纬度。
  [[nodiscard]] bool IsColumnHalo(int i, int j) const {
    const bool col = i == Lon0() - 2 || i == Lon0() - 1 || i == Lon1() + 1 ||
                     i == Lon1() + 2;
    return col && j >= Lat0() && j <= Lat1();
  }

  // 上述两类里被 Fortran 守卫挡掉、不该发生写入的。
  [[nodiscard]] bool IsGuarded(int i, int j) const {
    if (IsRowHalo(i, j)) {
      return j <= Lat0() - 1 ? Lat0() == 1 : Lat1() == grid_.Nlat();
    }
    if (IsColumnHalo(i, j)) {
      return i <= Lon0() - 1 ? Lon0() == 1 : Lon1() == grid_.Nlonp4();
    }
    return true;
  }

  // ---- ExchangePoleHalos3d ----
  // 只有地理纬度带的两行有活干（mpi.F:2321）。
  [[nodiscard]] bool SouthEdge() const { return decomposition_.rank_lat == 0; }
  [[nodiscard]] bool NorthEdge() const {
    return decomposition_.rank_lat + 1 == decomposition_.ntask_lat;
  }

  // 跨极填充的闭式预言：(i,j) 若是本任务要填的最外两圈，返回数据的来源
  // (经度, 纬度)。j=0<-1、j=-1<-2、j=nlat+1<-nlat、j=nlat+2<-nlat-1，经度一律
  // 取对面。只写内部经度，所以角点（晕区列 × 极点行）不在其中——Fortran 的
  // irecvfm 范围本就限定在 lon0:lon1，dynamics.F:316-318 也是这么说的。
  [[nodiscard]] std::optional<std::pair<int, int>> PoleSource(int i,
                                                              int j) const {
    const int nlat = grid_.Nlat();
    if (i < Lon0() || i > Lon1()) {
      return std::nullopt;
    }
    int source_j = 0;
    if (SouthEdge() && (j == 0 || j == -1)) {
      source_j = 1 - j;
    } else if (NorthEdge() && (j == nlat + 1 || j == nlat + 2)) {
      source_j = 2 * nlat + 1 - j;
    } else {
      return std::nullopt;
    }
    return std::make_pair(tiegcm::OppositeLongitude(i, grid_.Nlonp4()),
                          source_j);
  }

  [[nodiscard]] double ExpectedAfterPoles(int k, int i, int j) const {
    if (auto source = PoleSource(i, j); source.has_value()) {
      return Analytic(k, source->first, source->second);
    }
    return Analytic(k, i, j);
  }

  [[nodiscard]] int size() const { return size_; }
  [[nodiscard]] const tiegcm::Grid& grid() const { return grid_; }
  [[nodiscard]] int Lon0() const { return domain_->Lon0(); }
  [[nodiscard]] int Lon1() const { return domain_->Lon1(); }
  [[nodiscard]] int Lat0() const { return domain_->Lat0(); }
  [[nodiscard]] int Lat1() const { return domain_->Lat1(); }

  void Exchange(std::initializer_list<tiegcm::Field<3>*> fields) const {
    tiegcm::ExchangeHalo3d(grid_, *domain_, decomposition_.ntask_lon,
                           decomposition_.ntask_lat, fields);
  }

  void ExchangePoles(std::initializer_list<tiegcm::Field<3>*> fields) const {
    tiegcm::ExchangePoleHalos3d(grid_, *domain_, decomposition_.ntask_lon,
                                decomposition_.ntask_lat, fields);
  }

  // mp_periodic_f3d 的 np=1 映射（mpi.F:2940-2947）：目的列 1、2 取 nlon+1、
  // nlon+2，目的列 nlonp4-1、nlonp4 取 3、4。np>1 时数据从对面的端任务搬来，
  // 但每个 rank 都能按解析场闭式算出应有值，两种进程数共用一条期望。
  [[nodiscard]] static int PeriodicSourceLon(int i, int nlon, int nlonp4) {
    if (i == 1) {
      return nlon + 1;
    }
    if (i == 2) {
      return nlon + 2;
    }
    if (i == nlonp4 - 1) {
      return 3;
    }
    if (i == nlonp4) {
      return 4;
    }
    return i;
  }

  void Periodic3d(tiegcm::Field<3>* field, int lat0, int lat1) const {
    tiegcm::PeriodicLons3d(grid_, *domain_, decomposition_.ntask_lon, 1,
                           grid_.Nlevp1(), lat0, lat1, field);
  }

  void Periodic2d(tiegcm::Surface* surface, int lat0, int lat1) const {
    tiegcm::PeriodicLons2d(grid_, *domain_, decomposition_.ntask_lon, lat0,
                           lat1, surface);
  }

 private:
  int size_ = 1;
  int rank_ = 0;
  tiegcm::testing::MpiDecomposition decomposition_{};
  tiegcm::Grid grid_;
  std::optional<tiegcm::Domain> domain_;
};

// 搬运的正确性：全场解析值在交换后必须逐位不变。任何一个对象、槽位或范围上的
// 错位，都会把一个不同全局下标的解析值搬进来，而解析值两两不同。
TEST_F(DiagHaloTest, ExchangeIsExactNoOpOnConsistentField) {
  tiegcm::Field<3> field = MakeField();
  Fill(&field, /*everywhere=*/true);

  Exchange({&field});

  for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
    for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        ASSERT_EQ(field(k, i, j), Analytic(k, i, j))
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }
}

// 边界守卫：非角点晕区要么被邻居内部值填上，要么按守卫保持毒值。
// 单进程时所有分支都被守卫挡住，本用例自然退化为「什么都没写」。
TEST_F(DiagHaloTest, HaloIsWrittenExceptWhereGuarded) {
  tiegcm::Field<3> field = MakeField();
  Fill(&field, /*everywhere=*/false);

  Exchange({&field});

  int written = 0;
  int guarded = 0;
  for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
    for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
      const bool corner =
          !IsInterior(i, j) && !IsRowHalo(i, j) && !IsColumnHalo(i, j);
      if (corner) {
        continue;  // 角点由上一个用例检验，见文件头
      }
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        if (IsInterior(i, j)) {
          ASSERT_EQ(field(k, i, j), Analytic(k, i, j))
              << "内部格点被交换改写 @(k,i,j)=" << k << ',' << i << ',' << j;
        } else if (IsGuarded(i, j)) {
          ASSERT_EQ(field(k, i, j), kPoison)
              << "守卫位置 @(i,j)=" << i << ',' << j
              << " 被越界写入（极地或东西端应跳过）";
          ++guarded;
        } else {
          ASSERT_NE(field(k, i, j), kPoison)
              << "晕区 @(i,j)=" << i << ',' << j
              << " 没被写入（对象、槽位次序或行列范围错了）";
          ASSERT_EQ(field(k, i, j), Analytic(k, i, j))
              << "晕区 @(i,j)=" << i << ',' << j << " 值不对";
          ++written;
        }
      }
    }
  }
  if (size() == 1) {
    EXPECT_EQ(written, 0) << "单进程下交换不应写任何东西";
  } else {
    EXPECT_GT(written, 0) << "一次都没写进晕区，交换可能是整个空操作";
  }
  if (size() == 1 || Lat0() == 1 || Lat1() == grid().Nlat() || Lon0() == 1 ||
      Lon1() == grid().Nlonp4()) {
    EXPECT_GT(guarded, 0) << "本任务在全局边缘，但守卫分支没有被执行";
  }
}

// 多场一次交换（Fortran 的 nf=6，对应 hdif_bndlatlons 的六个 kld*）：
// 各场必须各自拿到正确邻居值，不能串位。
TEST_F(DiagHaloTest, ExchangeHandlesSeveralFieldsAtOnce) {
  constexpr int kFields = 6;
  std::vector<tiegcm::Field<3>> storage;
  for (int n = 0; n < kFields; ++n) {
    storage.push_back(MakeField());
    // 每个场用不同的常数偏移，串位就会被发现。
    for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
      for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
        for (int k = 1; k <= grid().Nlevp1(); ++k) {
          storage.back()(k, i, j) = Analytic(k, i, j) + 1000.0 * n;
        }
      }
    }
  }

  Exchange({&storage[0], &storage[1], &storage[2], &storage[3], &storage[4],
            &storage[5]});

  for (int n = 0; n < kFields; ++n) {
    const tiegcm::Field<3>& field = storage[static_cast<std::size_t>(n)];
    for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
      for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
        for (int k = 1; k <= grid().Nlevp1(); ++k) {
          ASSERT_EQ(field(k, i, j), Analytic(k, i, j) + 1000.0 * n)
              << "field " << n << " @(k,i,j)=" << k << ',' << i << ',' << j;
        }
      }
    }
  }
}

// ExchangePoleHalos3d（mpi.F:2278 mp_polelats_f3d）。
//
// 预言是闭式的，不依赖参考文件：极点晕区 (i,0) 必须等于对面经度在 j=1 上的值。
// 解析函数是全局下标的函数，所以 np=1 与 np=16 跑的是同一条断言——「并行一致性」
// 直接钉在这里，而不是靠两次运行对比。
TEST_F(DiagHaloTest, PoleRowsTakeTheOppositeLongitude) {
  tiegcm::Field<3> field = MakeField();
  Fill(&field, /*everywhere=*/true);

  ExchangePoles({&field});

  int pole_points = 0;
  for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
    for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
      const bool is_pole_row = PoleSource(i, j).has_value();
      if (is_pole_row) {
        ++pole_points;
      }
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        ASSERT_EQ(field(k, i, j), ExpectedAfterPoles(k, i, j))
            << "@(k,i,j)=" << k << ',' << i << ',' << j << " "
            << (is_pole_row ? "是极点晕区，应取对面经度的值"
                            : "不该被极点交换改写");
      }
    }
  }
  // 单进程时本任务同时是南北两带，四行都填。Fortran 在串行下只填北极两行
  // （mpi.F:2438 与 2500 的两个分支都命中 mytidj==0==ntaskj-1，串行的
  // mk_polelat 分支在 2312-2319 被注释掉了），本实现有意补齐南极，
  // 与 FillHalos 对预报量的做法一致，np=1 才与 np=16 可比。
  if (SouthEdge() || NorthEdge()) {
    EXPECT_GT(pole_points, 0) << "本任务在纬度带边缘，却没有极点行被填";
  } else {
    EXPECT_EQ(pole_points, 0) << "本任务不在纬度带边缘，不该有极点行";
  }
}

// 守卫与范围：只有纬度带两端的任务动手，且只写内部经度。角点因此保持原样——
// Fortran 的 irecvfm 区间本就落在 lon0:lon1 上（dynamics.F:316-318 明说
// polelats 与 bndlats/bndlons 都不定义「outside corner」）。
TEST_F(DiagHaloTest, PoleExchangeOnlyTouchesLatitudeEdges) {
  tiegcm::Field<3> field = MakeField();
  Fill(&field, /*everywhere=*/false);

  ExchangePoles({&field});

  int written = 0;
  for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
    for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
      const bool is_pole_row = PoleSource(i, j).has_value();
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        if (is_pole_row) {
          ASSERT_NE(field(k, i, j), kPoison)
              << "极点晕区 @(i,j)=" << i << ',' << j << " 没被写入";
          ASSERT_EQ(field(k, i, j), ExpectedAfterPoles(k, i, j))
              << "极点晕区 @(i,j)=" << i << ',' << j << " 值不对";
          ++written;
        } else {
          const double want = IsInterior(i, j) ? Analytic(k, i, j) : kPoison;
          ASSERT_EQ(field(k, i, j), want)
              << "@(i,j)=" << i << ',' << j
              << " 被极点交换改写（内部格点、角点与邻居晕区都不该动）";
        }
      }
    }
  }
  if (SouthEdge() || NorthEdge()) {
    EXPECT_GT(written, 0) << "一次都没写进极点行，交换可能是整个空操作";
  } else {
    EXPECT_EQ(written, 0)
        << "不在纬度带边缘的任务写了东西（mpi.F:2321 的守卫）";
  }
}

// 多场一次交换：oplus.F:136/430/838 传的就是 nf=2 的 tmpf3d，各场必须各归各的，
// 场序串位会把 A 场的值写进 B 场的极点行。
TEST_F(DiagHaloTest, PoleExchangeHandlesSeveralFieldsAtOnce) {
  constexpr int kFields = 2;
  std::vector<tiegcm::Field<3>> storage;
  for (int n = 0; n < kFields; ++n) {
    storage.push_back(MakeField());
    for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
      for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
        for (int k = 1; k <= grid().Nlevp1(); ++k) {
          // 灌自己的解析值：极点行初始装的是「本经度本纬度」的值，与对面经度的
          // 值两两不同，整个空操作也会被抓出来。偏移用来抓场与场之间的串位。
          storage.back()(k, i, j) = Analytic(k, i, j) + 1000.0 * n;
        }
      }
    }
  }

  ExchangePoles({&storage[0], &storage[1]});

  for (int n = 0; n < kFields; ++n) {
    const tiegcm::Field<3>& field = storage[static_cast<std::size_t>(n)];
    for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
      for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
        for (int k = 1; k <= grid().Nlevp1(); ++k) {
          ASSERT_EQ(field(k, i, j), ExpectedAfterPoles(k, i, j) + 1000.0 * n)
              << "field " << n << " @(k,i,j)=" << k << ',' << i << ',' << j;
        }
      }
    }
  }
}

// mp_periodic_f3d（oplus.F:933 的 opout 用它补解完之后的四个周期列）。全场灌
// 解析值，于是「目的列拿到对面内部列的值」「其余列没被碰」「纬度晕区行没被碰」
// 三件事共用一条断言：解析值两两不同，任何一处写错都会留下另一个全局下标的值。
// 这里刻意不灌毒值——第一版灌了，结果「越界写晕区行」变成了「把毒值抄成毒值」，
// 那条变异没响（教训记在 20 号文档 §6.12）。
TEST_F(DiagHaloTest, PeriodicLons3dFillsWrapColumnsOnly) {
  auto field = MakeField();
  Fill(&field, /*everywhere=*/true);
  const int nlon = grid().Nlon();
  const int nlonp4 = grid().Nlonp4();

  Periodic3d(&field, Lat0(), Lat1());

  for (int j = Lat0() - 2; j <= Lat1() + 2; ++j) {
    for (int i = Lon0() - 2; i <= Lon1() + 2; ++i) {
      const bool requested_row = j >= Lat0() && j <= Lat1();
      const bool owned_column = i >= Lon0() && i <= Lon1();
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        const double want =
            requested_row && owned_column
                ? Analytic(k, PeriodicSourceLon(i, nlon, nlonp4), j)
                : Analytic(k, i, j);
        ASSERT_EQ(field(k, i, j), want)
            << "周期填充 @(k,i,j)=" << k << ',' << i << ',' << j
            << (requested_row ? "（请求纬度段内）" : "（纬度晕区行，不该被碰）");
      }
    }
  }
}

// mp_periodic_f2d（dvb 用，oplus.F:324）。Surface 没有晕区，所以「不许越界」这
// 一条按**请求的纬度段**检验：只给前三行，其后的行必须保持原值。
TEST_F(DiagHaloTest, PeriodicLons2dStaysInsideTheRequestedLats) {
  const int nlon = grid().Nlon();
  const int nlonp4 = grid().Nlonp4();
  auto value = [](int i, int j) { return 1.0 + 0.013 * i + 0.41 * j; };

  tiegcm::Surface surface(Lon0(), Lon1(), Lat0(), Lat1());
  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = Lon0(); i <= Lon1(); ++i) {
      surface(i, j) = value(i, j);
    }
  }
  const int lat_first = Lat0();
  const int lat_last = Lat0() + 2 <= Lat1() ? Lat0() + 2 : Lat1();

  Periodic2d(&surface, lat_first, lat_last);

  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = Lon0(); i <= Lon1(); ++i) {
      const bool requested = j >= lat_first && j <= lat_last;
      const double want = requested
                              ? value(PeriodicSourceLon(i, nlon, nlonp4), j)
                              : value(i, j);
      ASSERT_EQ(surface(i, j), want)
          << "二维周期填充 @(i,j)=" << i << ',' << j
          << (requested ? "（请求范围内）" : "（请求范围外，不该被碰）");
    }
  }
}

}  // namespace
