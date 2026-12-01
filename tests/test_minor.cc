// minor（minor.F:2-619 加 filter_minor 621-702）的单测（WP4-1）。内核与 Fortran
// 的逐点对拍在 test_fortran_reference 的 N2D 那一档；这里管对拍抓不到的东西：
// 三个驱动（prod、lbc 的 C、ubc）各自是不是真的活着、齐次系统是否恰好落到密度
// 下限、解对产生的线性、时间平滑的权重，以及「读 itp、只写 itc 的自己那一份」
// 这条时间层与写入范围的红线。
//
// 网格是 test_oplus 那套 5°×5°×0.5 的粗网格。minor 跨纬度带（平流要 i±2/lat±2，
// 周期列与晕区交换要整圈），所以这个二进制走 MPI main，np=1 与 np=16 都登记；
// np=1 时那两个交换都是空操作，但断言按本任务的 lon0..lon1/lat0..lat1 写，两档
// 同一套判据。
#include <gtest/gtest.h>
#include <mpi.h>

#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "comp_n2d.h"
#include "constants.h"
#include "domain.h"
#include "global_filter.h"
#include "grid.h"
#include "minor_species.h"
#include "qinite.h"
#include "state.h"
#include "test_data.h"
#include "workspace.h"

namespace {

using tiegcm::DerivedConstants;
using tiegcm::Domain;
using tiegcm::Grid;
using tiegcm::GridSpec;
using tiegcm::MinorEnvironment;
using tiegcm::MinorScratch;
using tiegcm::MinorSpeciesData;
using tiegcm::State;
using tiegcm::ThermalWorkspace;

// 不可能的物理值，用来标记「这里不该被写过」。
constexpr double kSentinel = 1.0e99;
// minor.F:82 的 density floor。零驱动的位形里每个点都该恰好落到这里。
constexpr double kSmall = 1.0e-12;

// 界面温度与 tn 一致，diff_fac/thdiff 都落在物理量级上。
constexpr double kTn = 500.0;
constexpr double kMbar = 29.0;
constexpr double kXnmbar = 1.0e11;

Grid CoarseGrid() {
  GridSpec spec;
  spec.dlat_deg = 5;
  spec.dlon_deg = 5;
  spec.dlev = 0.5;
  spec.zibot = -7;
  spec.zitop = 7;
  spec.nres_grid = 5;
  auto grid = Grid::FromSpec(spec);
  if (!grid) {
    throw std::runtime_error(grid.error());
  }
  return *grid;
}

class MinorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    grid_ = CoarseGrid();
    constants_ = std::make_unique<DerivedConstants>(grid_, 30, 0);
    int size = 1;
    int rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const auto decomposition = tiegcm::testing::Decompose(size, rank);
    if (!decomposition) {
      GTEST_SKIP() << size << " 个进程拆不成接近正方形的经纬分解";
    }
    ntask_lon_ = decomposition->ntask_lon;
    ntask_lat_ = decomposition->ntask_lat;
    auto domain =
        Domain::Create(grid_, ntask_lon_, ntask_lat_, decomposition->rank_lon,
                       decomposition->rank_lat);
    ASSERT_TRUE(domain.has_value()) << domain.error();
    domain_ = *domain;
    lon0_ = domain_->Lon0();
    lon1_ = domain_->Lon1();
    lat0_ = domain_->Lat0();
    lat1_ = domain_->Lat1();
    nlev_ = grid_.Nlevp1();
    ASSERT_GT(nlev_, 4);

    state_ = std::make_unique<State>(grid_, lon0_, lon1_, lat0_, lat1_);
    work_ = std::make_unique<ThermalWorkspace>(grid_, lon0_, lon1_, lat0_, lat1_);
    data_ = std::make_unique<MinorSpeciesData>(grid_, lon0_, lon1_, lat0_, lat1_);
    scratch_ = std::make_unique<MinorScratch>(grid_, lon0_, lon1_, lat0_, lat1_);
  }

  // 主成分、温度、风与两个时间层的物种铺成「什么都不驱动」的位形：物种在 itp 是
  // 0，晕区也是 0（平流与四阶差分会读它们），风与 omega 两个时间层都是 0。
  // itc 层的物种留给内核写，测试自己先按需要涂哨兵。
  void FillQuietBase() {
    for (int t = 0; t < 2; ++t) {
      for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
        for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
          for (int k = 1; k <= nlev_; ++k) {
            state_->tn(k, i, j, t) = kTn;
            state_->o2(k, i, j, t) = 0.2;
            state_->o1(k, i, j, t) = 0.1;
            state_->he(k, i, j, t) = 1.0e-5;
            state_->mbar(k, i, j, t) = kMbar;
            state_->barm(k, i, j, t) = kMbar;
            state_->xnmbar(k, i, j, t) = kXnmbar;
            state_->un(k, i, j, t) = 0.0;
            state_->vn(k, i, j, t) = 0.0;
            state_->omega(k, i, j, t) = 0.0;
            state_->n2d(k, i, j, t) = 0.0;
            state_->n2d_nm(k, i, j, t) = 0.0;
          }
        }
      }
    }
    work_->tlbc.Fill(kTn);
  }

  // 三个驱动：逐点产生、下边界的 C（A=0、B=1，所以它等价于 ψ(-1/2)=-C）、顶层的
  // 零通量值 ubc。
  void SetDrives(const double prod, const double lbc_c, const double ubc) {
    data_->prod.Fill(prod);
    data_->loss.Fill(0.0);
    data_->lbc.Fill(0.0);
    for (int j = lat0_; j <= lat1_; ++j) {
      for (int i = lon0_; i <= lon1_; ++i) {
        data_->lbc(2, i, j) = 1.0;
        data_->lbc(3, i, j) = lbc_c;
        data_->ubc(i, j) = ubc;
      }
    }
  }

  [[nodiscard]] MinorEnvironment Env() const {
    // 合成网格没有历法，day 取法定值 81（eddy_dif=0 时各天逐位相同）。
    return {
        constants_.get(),
        &grid_,
        &*domain_,
        ntask_lon_,
        ntask_lat_,
        tiegcm::MakeGlobalRingFilter(*constants_, grid_, *domain_, ntask_lon_),
        tiegcm::SpeciesBoundaryMatrix(constants_->Dz()),
        &work_->tlbc,
        81};
  }

  void Advance() {
    tiegcm::AdvanceMinor(Env(), tiegcm::kMinorN2D, *data_, scratch_.get(),
                         &state_->n2d, &state_->n2d_nm, state_.get());
  }

  // 把本任务写入范围内的 itc 层抄进一个向量（n2d 与 n2d_nm 交错），用于两次运行
  // 之间的整体比较。
  [[nodiscard]] std::vector<double> Snapshot() const {
    std::vector<double> out;
    for (int j = lat0_; j <= lat1_; ++j) {
      for (int i = lon0_; i <= lon1_; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          out.push_back(state_->n2d(k, i, j, state_->itc));
          out.push_back(state_->n2d_nm(k, i, j, state_->itc));
        }
      }
    }
    return out;
  }

  // itc 层涂哨兵，准备判「哪里被写过」。
  void PoisonItc() {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          state_->n2d(k, i, j, state_->itc) = kSentinel;
          state_->n2d_nm(k, i, j, state_->itc) = kSentinel;
        }
      }
    }
  }

  Grid grid_;
  std::unique_ptr<DerivedConstants> constants_;
  std::optional<Domain> domain_;
  std::unique_ptr<State> state_;
  std::unique_ptr<ThermalWorkspace> work_;
  std::unique_ptr<MinorSpeciesData> data_;
  std::unique_ptr<MinorScratch> scratch_;
  int ntask_lon_ = 1;
  int ntask_lat_ = 1;
  int lon0_ = 1;
  int lon1_ = 1;
  int lat0_ = 1;
  int lat1_ = 1;
  int nlev_ = 1;
};

// 三个驱动全零、物种与 n-1 层也全零 ⇒ 右端恒等于 0 ⇒ 解恒等于 0，最后被
// minor.F:580 那道「密度必须为正」钳到 1e-12。这一个断言同时钉住了四件事：系数
// 装配里没有漏掉的加性常数、hadvec/smooth 在常场下确实是 0、钳位用的是 1e-12
// 而不是别的数、以及三对角解本身自洽（任何一处 0/0 都会变成 NaN 而不是 1e-12）。
TEST_F(MinorTest, NothingDrivingItFloorsEveryPoint) {
  FillQuietBase();
  SetDrives(0.0, 0.0, 0.0);
  Advance();

  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        EXPECT_DOUBLE_EQ(state_->n2d(k, i, j, state_->itc), kSmall)
            << "k=" << k << " i=" << i << " j=" << j << " 的 n2d 不是下限";
        EXPECT_DOUBLE_EQ(state_->n2d_nm(k, i, j, state_->itc), kSmall)
            << "k=" << k << " i=" << i << " j=" << j << " 的 n2d_nm 不是下限";
      }
    }
  }
}

// 写入范围：只有 itc、只有本任务的 lon0..lon1（含属于本任务的周期列）、只有
// lat0..lat1。纬度晕区两圈不碰——FillHalos 会在步末重填它们，这里写进去就是和
// 分解抢所有权。同时 itc 里躺着哨兵而结果仍然干净，也证明内核不读自己那一层。
TEST_F(MinorTest, WritesOnlyItcInsideItsOwnColumns) {
  FillQuietBase();
  SetDrives(0.0, 0.0, 0.0);
  PoisonItc();
  Advance();

  const int itp = state_->itp;
  const int itc = state_->itc;
  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    const bool inside_lat = (j >= lat0_ && j <= lat1_);
    for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
      const bool inside_lon = (i >= lon0_ && i <= lon1_);
      for (int k = 1; k <= nlev_; ++k) {
        // 读的是 itp，写的是 itc。itp 在 SetUp 里是 0，而任何写入都会把它推到
        // 1e-12 以上，所以「还是 0」就足以证明它没被写过。
        EXPECT_DOUBLE_EQ(state_->n2d(k, i, j, itp), 0.0)
            << "minor 改了物种的 itp @k=" << k << " i=" << i << " j=" << j;
        EXPECT_DOUBLE_EQ(state_->n2d_nm(k, i, j, itp), 0.0)
            << "minor 改了 n-1 层的 itp @k=" << k << " i=" << i << " j=" << j;
        if (inside_lat && inside_lon) {
          EXPECT_DOUBLE_EQ(state_->n2d(k, i, j, itc), kSmall)
              << "写入范围里的 itc 没被写 @k=" << k << " i=" << i
              << " j=" << j;
        } else {
          EXPECT_DOUBLE_EQ(state_->n2d(k, i, j, itc), kSentinel)
              << "minor 写了范围外的 itc @k=" << k << " i=" << i
              << " j=" << j;
          EXPECT_DOUBLE_EQ(state_->n2d_nm(k, i, j, itc), kSentinel)
              << "minor 写了范围外的 itc（n-1 层）@k=" << k << " i=" << i
              << " j=" << j;
        }
      }
    }
  }
  // 周期列不单独判：np=1 时它们落在 lon0..lon1 里，上面已经逐个判过；np>1 时
  // 只有最西与最东两个任务动手，那一份对照在 test_temperature 的 np16 入口与
  // Fortran 单步对拍里做。
}

// 解对产生是线性的：系数 p/q/r 只由主成分、温度、mbar/barm 与 omega 决定，不含
// 物种本身，所以右端乘 2 解就乘 2（Fortran 的 minor 也正是这个形状）。这一条把
// 「产生被塞进了系数里」这类错误钉住，也顺手证明 ubc 那一行是纯加性的。
TEST_F(MinorTest, SolutionScalesWithProduction) {
  FillQuietBase();
  SetDrives(1.0e4, 0.0, 0.0);
  Advance();
  const std::vector<double> once = Snapshot();

  SetDrives(2.0e4, 0.0, 0.0);
  Advance();
  const std::vector<double> twice = Snapshot();

  ASSERT_EQ(once.size(), twice.size());
  ASSERT_FALSE(once.empty());
  bool all_above_floor = true;
  for (std::size_t n = 0; n < once.size(); ++n) {
    EXPECT_GT(once[n], 100.0 * kSmall) << "第 " << n << " 点贴着下限，比值不作数";
    all_above_floor = all_above_floor && (once[n] > 100.0 * kSmall);
    EXPECT_NEAR(twice[n], 2.0 * once[n], 1.0e-10 * 2.0 * std::abs(once[n]))
        << "第 " << n << " 点不是两倍：产生被当成系数用了";
  }
  EXPECT_TRUE(all_above_floor) << "整列都贴在下限上，说明产生根本没进右端";
}

// 两条边界都得活着。判据取「同一个驱动的两种符号必须给出不同的场」：C 与 ubc
// 都会把某一半空间推到负值、被 1e-12 那道钳位吃掉，所以「非零的那一次一定变大」
// 这种写法不稳；而「换符号结果不动」只能是这个输入根本没进方程。C 走
// minor.F:451-455 的下边界折叠，ubc 走 458-461 的顶层那一行。
TEST_F(MinorTest, BothBoundaryInputsAreLive) {
  FillQuietBase();
  SetDrives(0.0, 0.02, 0.0);
  Advance();
  const std::vector<double> plus_lbc = Snapshot();

  SetDrives(0.0, -0.02, 0.0);
  Advance();
  const std::vector<double> minus_lbc = Snapshot();

  SetDrives(0.0, 0.0, 1.0e6);
  Advance();
  const std::vector<double> plus_ubc = Snapshot();

  SetDrives(0.0, 0.0, -1.0e6);
  Advance();
  const std::vector<double> minus_ubc = Snapshot();

  EXPECT_NE(plus_lbc, minus_lbc) << "lbc 的 C 没进三对角系统（下边界折叠丢了）";
  EXPECT_NE(plus_ubc, minus_ubc) << "ubc 没进顶层那一行";
  // 顺带钉住「两种符号里至少有一种把场推出了下限」，否则上面两条比的是两份全
  // 1e-12 的场，永远相等也永远判不出问题。
  bool lbc_left_floor = false;
  bool ubc_left_floor = false;
  for (std::size_t n = 0; n < plus_lbc.size(); ++n) {
    lbc_left_floor = lbc_left_floor || plus_lbc[n] > kSmall ||
                     minus_lbc[n] > kSmall;
    ubc_left_floor = ubc_left_floor || plus_ubc[n] > kSmall ||
                     minus_ubc[n] > kSmall;
  }
  EXPECT_TRUE(lbc_left_floor) << "C=±0.02 都把场压回下限，量级给小了";
  EXPECT_TRUE(ubc_left_floor) << "ubc=±1e6 都把场压回下限，量级给小了";
}

// omega 读的是本步 swdot 写好的 itc（dynamics.F:497），不是 itp。三条一起判：
// itp 铺成荒谬值结果不变、itc 改一下结果就变、以及默认那一份是 itc=0 的基准。
TEST_F(MinorTest, ReadsOmegaAtTheCurrentTimeLevel) {
  FillQuietBase();
  SetDrives(1.0e4, 0.0, 0.0);
  Advance();
  const std::vector<double> base = Snapshot();

  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        state_->omega(k, i, j, state_->itp) = 1.0e6;
      }
    }
  }
  Advance();
  EXPECT_EQ(Snapshot(), base) << "minor 读了 itp 的 omega";

  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        state_->omega(k, i, j, state_->itc) = 1.0e6;
      }
    }
  }
  Advance();
  EXPECT_NE(Snapshot(), base) << "itc 的 omega 换了结果却不动，说明它也没被读";
}

// 时间平滑（minor.F:550-570）：ψ̄ = dtsmooth·ψⁿ + dtsmoothDiv2·(ψⁿ⁻¹ + ψⁿ⁺¹)。
// 取 ψⁿ=ψⁿ⁻¹=0，于是 n-1 层的 itc 恰好是新解的一半——权重写反（0.95/0.025 互换）
// 或者把 ψⁿ 漏掉都会露出来。产生给足，全程远离下限，钳位不参与。
TEST_F(MinorTest, TimeSmoothingWeightsAreHalfTheNewValue) {
  FillQuietBase();
  SetDrives(1.0e4, 0.0, 0.0);
  Advance();

  const double dtsmooth = constants_->Dtsmooth();
  const double dtsmooth_div2 = constants_->DtsmoothDiv2();
  ASSERT_DOUBLE_EQ(dtsmooth, 0.95);
  ASSERT_DOUBLE_EQ(dtsmooth_div2, 0.5 * (1.0 - 0.95));

  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        const double psi = state_->n2d(k, i, j, state_->itc);
        ASSERT_GT(psi, 100.0 * kSmall)
            << "k=" << k << " i=" << i << " j=" << j << " 贴住了下限";
        EXPECT_NEAR(state_->n2d_nm(k, i, j, state_->itc),
                    dtsmooth * 0.0 + dtsmooth_div2 * (0.0 + psi),
                    1.0e-12 * psi)
            << "k=" << k << " i=" << i << " j=" << j << " 的时间平滑不对";
      }
    }
  }
}

// 最底界面温度取的是 tlbc，不是本步刚算出来的 t_lbc（minor.F:278-284，而
// minor_* 排在 dt 之前，dt 结束时才把 t_lbc 轮进 tlbc）。t_lbc 涂成另一个值
// 结果必须不动；tlbc 本身换了，解必须变。
TEST_F(MinorTest, BottomInterfaceUsesThePreviousBoundaryTemperature) {
  FillQuietBase();
  SetDrives(1.0e4, 0.0, 0.0);
  work_->t_lbc.Fill(190.0);
  Advance();
  const std::vector<double> previous = Snapshot();

  work_->t_lbc.Fill(kTn);
  Advance();
  EXPECT_EQ(Snapshot(), previous) << "微量物种读了本步的 t_lbc";

  work_->tlbc.Fill(kTn + 80.0);
  Advance();
  EXPECT_NE(Snapshot(), previous) << "tlbc 换了结果却不动";
}

}  // namespace
