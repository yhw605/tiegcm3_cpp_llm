// GatherLons3d / ScatterLons3d 的独立检验，对应 mpi.F:2554 的
// mp_gatherlons_f3d 与 mpi.F:2666 的 mp_scatterlons_f3d。
//
// 与 test_diag_halo 同一套做法：解析场当预言。所有 (k,i,j) 的值互不相等，每个
// rank 都能闭式算出任意全局下标的应有值，因此对象、打包次序、段范围上的任何
// 错位都会把别的下标的值搬进来而被抓住。
//
// 这两个函数在 np=1 下是空操作（整圈经度本来就在手上），所以必须在 np=16 下跑
// 才有意义——见 tests/CMakeLists.txt 的 MPI_NP 16。
#include <gtest/gtest.h>
#include <mpi.h>

#include <optional>

#include "domain.h"
#include "field.h"
#include "global_lons.h"
#include "grid.h"
#include "test_data.h"

namespace {

constexpr double kPoison = -7.777e11;

// 每个全局 (k,i,j) 唯一确定，且两两不相等。
double Analytic(int k, int i, int j) {
  return 1.0 + 1.7 * k + 0.013 * i + 0.41 * j;
}

// 换一个偏移，用来区分「scatter 真的搬了新值」与「原地没动」。
double Analytic2(int k, int i, int j) { return Analytic(k, i, j) + 5.0e5; }

class GlobalLonsTest : public ::testing::Test {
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

  // 与 filter_w/filter_uv 里的 fkij 同一范围：经度整圈，纬度不含晕区。
  [[nodiscard]] tiegcm::Field<3> MakeField() const {
    return tiegcm::Field<3>({1, 1, Lat0()},
                            {grid_.Nlevp1(), grid_.Nlonp4(), Lat1()});
  }

  // 只填本任务拥有的经度段，其余灌毒值。
  void FillOwned(tiegcm::Field<3>* field) const {
    for (int j = Lat0(); j <= Lat1(); ++j) {
      for (int i = 1; i <= grid_.Nlonp4(); ++i) {
        const bool mine = i >= Lon0() && i <= Lon1();
        for (int k = 1; k <= grid_.Nlevp1(); ++k) {
          (*field)(k, i, j) = mine ? Analytic(k, i, j) : kPoison;
        }
      }
    }
  }

  void Gather(tiegcm::Field<3>* field) const {
    tiegcm::GatherLons3d(grid_, *domain_, decomposition_.ntask_lon, 1,
                         grid_.Nlevp1(), field);
  }
  void Scatter(tiegcm::Field<3>* field) const {
    tiegcm::ScatterLons3d(grid_, *domain_, decomposition_.ntask_lon, 1,
                          grid_.Nlevp1(), field);
  }

  [[nodiscard]] int size() const { return size_; }
  [[nodiscard]] const tiegcm::Grid& grid() const { return grid_; }
  [[nodiscard]] const tiegcm::Domain& domain() const { return *domain_; }
  [[nodiscard]] bool IsLeftmost() const { return domain_->RankLon() == 0; }
  [[nodiscard]] int NtaskLon() const { return decomposition_.ntask_lon; }
  [[nodiscard]] int Lon0() const { return domain_->Lon0(); }
  [[nodiscard]] int Lon1() const { return domain_->Lon1(); }
  [[nodiscard]] int Lat0() const { return domain_->Lat0(); }
  [[nodiscard]] int Lat1() const { return domain_->Lat1(); }

 private:
  int size_ = 1;
  int rank_ = 0;
  tiegcm::testing::MpiDecomposition decomposition_{};
  tiegcm::Grid grid_;
  std::optional<tiegcm::Domain> domain_;
};

// 收集之后：最左任务拿到整圈，且每个位置都是它自己那个全局下标的值；其余任务
// 的场不被碰——毒值仍是毒值，自己的段仍是原值。
TEST_F(GlobalLonsTest, GatherFillsWholeCircleOnLeftmostTaskOnly) {
  tiegcm::Field<3> field = MakeField();
  FillOwned(&field);

  Gather(&field);

  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = 1; i <= grid().Nlonp4(); ++i) {
      const bool mine = i >= Lon0() && i <= Lon1();
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        if (IsLeftmost() || mine) {
          ASSERT_EQ(field(k, i, j), Analytic(k, i, j))
              << "@(k,i,j)=" << k << ',' << i << ',' << j
              << " leftmost=" << IsLeftmost();
        } else {
          ASSERT_EQ(field(k, i, j), kPoison)
              << "非最左任务不该被收集写动 @(k,i,j)=" << k << ',' << i << ','
              << j;
        }
      }
    }
  }
}

// 散回之后：每个任务在自己的段上拿到最左任务写下的新值。用 Analytic2 覆盖整圈
// 再散回，这样「其实没搬」会被 kPoison/Analytic 的残留暴露。
TEST_F(GlobalLonsTest, ScatterDeliversTheLeftmostTasksValues) {
  tiegcm::Field<3> field = MakeField();
  FillOwned(&field);

  Gather(&field);
  if (IsLeftmost()) {
    for (int j = Lat0(); j <= Lat1(); ++j) {
      for (int i = 1; i <= grid().Nlonp4(); ++i) {
        for (int k = 1; k <= grid().Nlevp1(); ++k) {
          field(k, i, j) = Analytic2(k, i, j);
        }
      }
    }
  }
  Scatter(&field);

  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = Lon0(); i <= Lon1(); ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        // 最左任务不经过通信，它自己的段保留 Analytic2；其余从最左任务收到。
        ASSERT_EQ(field(k, i, j), Analytic2(k, i, j))
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }
}

// 一次往返什么都不改，本任务的段必须逐位回到原样。这条抓住打包/解包次序不
// 对称（例如收集按 (k,i,j) 打包、散回按 (k,j,i) 解包）这类错误。
TEST_F(GlobalLonsTest, RoundTripWithoutEditingIsIdentity) {
  tiegcm::Field<3> field = MakeField();
  FillOwned(&field);

  Gather(&field);
  Scatter(&field);

  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = Lon0(); i <= Lon1(); ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        ASSERT_EQ(field(k, i, j), Analytic(k, i, j))
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }
}

// 分纬块那一对的第一条：gather 之后，本 rank 手上「整圈列 × 自己的纬度块」必须
// 是全圈的正确值（ Analytic），块外仍保持进来时的样子（自己的列是 Analytic、
// 别人的列是毒值）。这条抓的是发送/接收计数与 displ 的对称性。
TEST_F(GlobalLonsTest, LatChunkGatherDeliversWholeCircleForOwnChunk) {
  tiegcm::Field<3> field = MakeField();
  FillOwned(&field);

  const auto [sub0, sub1] = tiegcm::GatherLonsToLatChunks(
      grid(), domain(), NtaskLon(), 1, grid().Nlevp1(), &field);

  for (int j = Lat0(); j <= Lat1(); ++j) {
    const bool in_chunk = (j >= sub0 && j <= sub1);
    for (int i = 1; i <= grid().Nlonp4(); ++i) {
      const bool mine = (i >= Lon0() && i <= Lon1());
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        const double want =
            in_chunk || mine ? Analytic(k, i, j) : static_cast<double>(kPoison);
        ASSERT_EQ(field(k, i, j), want)
            << "@(k,i,j)=" << k << ',' << i << ',' << j << " chunk=[" << sub0
            << ',' << sub1 << ']';
      }
    }
  }
}

// 分纬块那一对的第二条：把「自己的块 × 整圈」改成 Analytic2（模拟滤波写回），
// scatter 之后每位手上的 [自己的列 × 全部纬度] 都应当是 Analytic2。这条抓的是
// 反方向的段范围与打包次序：任何一格错位都会留下 Analytic 或毒值。
TEST_F(GlobalLonsTest, LatChunkRoundTripDeliversEditedValues) {
  tiegcm::Field<3> field = MakeField();
  FillOwned(&field);

  const auto [sub0, sub1] = tiegcm::GatherLonsToLatChunks(
      grid(), domain(), NtaskLon(), 1, grid().Nlevp1(), &field);
  for (int j = sub0; j <= sub1; ++j) {
    for (int i = 1; i <= grid().Nlonp4(); ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        field(k, i, j) = Analytic2(k, i, j);
      }
    }
  }
  tiegcm::ScatterLonsFromLatChunks(grid(), domain(), NtaskLon(), 1,
                                   grid().Nlevp1(), &field);

  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = Lon0(); i <= Lon1(); ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        ASSERT_EQ(field(k, i, j), Analytic2(k, i, j))
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }
}

// 单进程：两个函数都必须是空操作，连本任务的段都不能动。
TEST_F(GlobalLonsTest, SingleProcessIsNoOp) {
  if (size() != 1) {
    GTEST_SKIP() << "只在 np=1 下有意义";
  }
  tiegcm::Field<3> field = MakeField();
  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = 1; i <= grid().Nlonp4(); ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        field(k, i, j) = kPoison;
      }
    }
  }
  Gather(&field);
  Scatter(&field);
  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = 1; i <= grid().Nlonp4(); ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        ASSERT_EQ(field(k, i, j), kPoison)
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }
}

// 分纬块那一对在 np=1 下同样是空操作，且返回的块就是整段内部纬度。
TEST_F(GlobalLonsTest, LatChunksSingleProcessIsNoOp) {
  if (size() != 1) {
    GTEST_SKIP() << "只在 np=1 下有意义";
  }
  tiegcm::Field<3> field = MakeField();
  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = 1; i <= grid().Nlonp4(); ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        field(k, i, j) = kPoison;
      }
    }
  }
  const auto [sub0, sub1] = tiegcm::GatherLonsToLatChunks(
      grid(), domain(), NtaskLon(), 1, grid().Nlevp1(), &field);
  EXPECT_EQ(sub0, Lat0());
  EXPECT_EQ(sub1, Lat1());
  tiegcm::ScatterLonsFromLatChunks(grid(), domain(), NtaskLon(), 1,
                                   grid().Nlevp1(), &field);
  for (int j = Lat0(); j <= Lat1(); ++j) {
    for (int i = 1; i <= grid().Nlonp4(); ++i) {
      for (int k = 1; k <= grid().Nlevp1(); ++k) {
        ASSERT_EQ(field(k, i, j), kPoison)
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }
}

}  // namespace
