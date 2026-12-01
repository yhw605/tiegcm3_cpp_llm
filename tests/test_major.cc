// comp（comp.F:2-1048 加 advecl/filter_o2o）的单测（WP5-2）。与 Fortran 的逐点
// 对拍在 test_fortran_reference 的 O2/O1/HE 三档；这里管对拍抓不到的东西：
// 块三对角扫描本身（拿装配好的系数拼成稠密矩阵另解一遍）、氦那两处「解了但步末
// 被覆写」的三个落点、两个名义输入（tn 的顶层、形参表里的 xnmbar）其实一次都没
// 被读、写入范围与时间层的红线、时间平滑的两个权重、以及 filter_o2o 的阶数。
//
// 网格是 test_minor 那套 5°×5°×0.5。层数由 (zitop-zibot)/dlev 决定，而 dlev 与
// 水平分辨率是绑死的（grid.cc 的分辨率表），所以奇偶两种层数只能挪 zibot：
// zibot=-7 给 nlev=28（主循环换 km/kp 偶数次），zibot=-6.5 给 nlev=27（奇数次）。
// Fortran 的那两个槽是奇偶交替的，而上边界闭合用的是循环结束后留在 kp 里的那一份
//——两种奇偶都要与稠密解对照，「碰巧对上」才排除得掉。
//
// comp 跨纬度带（平流与四阶平滑要 i±2/lat±2）、要换周期列与晕区、还要整圈经度的
// 环滤波，所以这个二进制走 MPI main，np=1 与 np=16 都登记；断言按本任务的
// lon0..lon1/lat0..lat1 写，两档同一套判据。
#include <gtest/gtest.h>
#include <mpi.h>

#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "comp_o2o.h"
#include "constants.h"
#include "domain.h"
#include "global_filter.h"
#include "grid.h"
#include "major_species.h"
#include "qinite.h"
#include "state.h"
#include "test_data.h"
#include "workspace.h"

namespace {

using tiegcm::DerivedConstants;
using tiegcm::Domain;
using tiegcm::Field;
using tiegcm::Grid;
using tiegcm::GridSpec;
using tiegcm::MajorChemistry;
using tiegcm::MajorSpeciesEnvironment;
using tiegcm::MajorSpeciesScratch;
using tiegcm::RingFilterKind;
using tiegcm::State;
using tiegcm::ThermalWorkspace;

// 不可能的物理值，用来标记「这里不该被写过」。
constexpr double kSentinel = 1.0e99;
// comp.F:95 的 non-negative floor。与 minor 的 1e-12 差三个数量级，这条判的是
// comp 自己用的那个数。
constexpr double kSmall = 1.0e-9;
// 中性温度的取值。顶层 tn(lev1) 单独给一个**不同**的值：Fortran 那里它是
// missing（dt 从不写 lev1，comp.F:362 的三处 k==lev1-1 特判就是为这件事），
// 所以给它一个独一无二的数才能判「 comp 到底读没读它」。
constexpr double kTn = 500.0;
constexpr double kTnTop = 6789.0;
constexpr double kMbar = 29.0;
constexpr double kO2 = 0.2;
constexpr double kO1 = 0.1;
constexpr double kHe = 1.0e-5;

// 手工装配的 fs（chemrates_module 那个系数矩阵）。非零的只有 O2/O 两行的损失
// 对角与一个交叉项，加上两行的净产生：对角占负与 Fortran 一致（fs(1,k,isp,isp)
// 是损失，comp.F:512 那句 `qk = … - fs` 于是往对角上**加**正数）。氦那一行留零,
// 与 comp_o2o.F:130-136 硬编码的 0 同形——但氦照样被解，只是步末被钳回 pshelb。
constexpr double kO2Loss = -0.2;
constexpr double kO1Loss = -0.3;
constexpr double kCross = 0.01;
constexpr double kO2Prod = 1.0e-3;
constexpr double kO1Prod = 2.0e-3;

Grid GridWithZibot(const double zibot) {
  GridSpec spec;
  spec.dlat_deg = 5;
  spec.dlon_deg = 5;
  spec.dlev = 0.5;
  spec.zibot = zibot;
  spec.zitop = 7;
  spec.nres_grid = 5;
  auto grid = Grid::FromSpec(spec);
  if (!grid) {
    throw std::runtime_error(grid.error());
  }
  return *grid;
}

class MajorSpeciesTest : public ::testing::Test {
 protected:
  void SetUp() override { Init(-7.0); }

  void Init(const double zibot) {
    grid_ = GridWithZibot(zibot);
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
    lev0_ = 1;
    lev1_ = grid_.Nlevp1();
    nlev_ = lev1_ - lev0_ + 1;
    ASSERT_GT(nlev_, 4);

    state_ = std::make_unique<State>(grid_, lon0_, lon1_, lat0_, lat1_);
    work_ =
        std::make_unique<ThermalWorkspace>(grid_, lon0_, lon1_, lat0_, lat1_);
    fs_ = std::make_unique<MajorChemistry>(grid_, lon0_, lon1_, lat0_, lat1_);
    scratch_ = std::make_unique<MajorSpeciesScratch>(grid_, lon0_, lon1_, lat0_,
                                                     lat1_);
    // 下面的稠密矩阵对照要读装配好的块系数；模式推进不读，所以默认关。
    scratch_->keep_blocks = true;
  }

  // 「什么都不额外驱动」的位形：主成分与它们的 n-1 层是常场、风与 omega 全 0、
  // 平流与四阶平滑因此都是 0，水平扩散（hdo2/hdo1/hdhe）留构造时的 0。
  // itc 层留给内核写，测试自己按需要涂哨兵。
  void FillQuietBase() {
    for (int t = 0; t < 2; ++t) {
      for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
        for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
          for (int k = lev0_; k <= lev1_; ++k) {
            state_->tn(k, i, j, t) = (k == lev1_) ? kTnTop : kTn;
            state_->o2(k, i, j, t) = kO2;
            state_->o1(k, i, j, t) = kO1;
            state_->he(k, i, j, t) = kHe;
            state_->o2_nm(k, i, j, t) = kO2;
            state_->o1_nm(k, i, j, t) = kO1;
            state_->he_nm(k, i, j, t) = kHe;
            state_->mbar(k, i, j, t) = kMbar;
            state_->barm(k, i, j, t) = kMbar;
            state_->xnmbar(k, i, j, t) = 1.0e11;
            state_->un(k, i, j, t) = 0.0;
            state_->vn(k, i, j, t) = 0.0;
            state_->omega(k, i, j, t) = 0.0;
          }
        }
      }
    }
    work_->tlbc.Fill(kTn);
    FillFs(kO2Loss, kO1Loss, kCross, kO2Prod, kO1Prod);
  }

  // 把 fs 灌成一个解析常数版本（顶层 k=lev1 留 0，与 comp_o2o 只写到 lev1-1 同）。
  void FillFs(const double o2_loss, const double o1_loss, const double cross,
              const double o2_prod, const double o1_prod) {
    for (int lat = lat0_; lat <= lat1_; ++lat) {
      for (int i = lon0_; i <= lon1_; ++i) {
        for (int k = lev0_; k <= lev1_ - 1; ++k) {
          for (int isp = 1; isp <= 3; ++isp) {
            for (int m = 0; m <= 3; ++m) {
              fs_->at(isp, k, i, m, lat) = 0.0;
            }
          }
          fs_->at(1, k, i, 1, lat) = o2_loss;
          fs_->at(1, k, i, 2, lat) = cross;
          fs_->at(2, k, i, 1, lat) = cross;
          fs_->at(2, k, i, 2, lat) = o1_loss;
          fs_->at(1, k, i, 0, lat) = o2_prod;
          fs_->at(2, k, i, 0, lat) = o1_prod;
        }
      }
    }
  }

  // 经度方向的不平滑：环滤波是**纬圈**上的操作，常场下它必然是恒等的，所以判
  // 「滤波跑没跑」之前得先让每一圈沿经度有起伏。
  void RippleInLongitude() {
    for (int t = 0; t < 2; ++t) {
      for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
        for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
          for (int k = lev0_; k <= lev1_; ++k) {
            const double ripple = 1.0 + 0.01 * (i % 3);
            state_->o2(k, i, j, t) = kO2 * ripple;
            state_->o2_nm(k, i, j, t) = kO2 * ripple;
          }
        }
      }
    }
  }

  // 默认给一个**不滤波**的回调：块系数与解因此是裸的求解结果，可以直接与稠密解
  // 对照。判滤波的那两条自己换成真回调或记录回调。
  [[nodiscard]] MajorSpeciesEnvironment Env(
      const bool real_filter = false) const {
    MajorSpeciesEnvironment env{
        constants_.get(),
        &grid_,
        &*domain_,
        ntask_lon_,
        ntask_lat_,
        [](Field<3>*, const int, const RingFilterKind) {},
        tiegcm::SpeciesBoundaryMatrix(constants_->Dz()),
        &work_->tlbc,
        false,
        {},
        81};  // 合成网格没有历法，day 取法定值 81（eddy_dif=0 时各天逐位相同）。
    if (real_filter) {
      env.filter = tiegcm::MakeGlobalRingFilter(*constants_, grid_, *domain_,
                                                ntask_lon_);
    }
    return env;
  }

  void Advance(const bool real_filter = false) {
    tiegcm::AdvanceMajorSpecies(Env(real_filter), *fs_, scratch_.get(), *work_,
                                state_.get());
  }

  // 六个输出场在写入范围内的全部值，用于两次运行之间的整体比较。
  [[nodiscard]] std::vector<double> Snapshot() const {
    std::vector<double> out;
    for (int j = lat0_; j <= lat1_; ++j) {
      for (int i = lon0_; i <= lon1_; ++i) {
        for (int k = lev0_; k <= lev1_; ++k) {
          out.push_back(state_->o2(k, i, j, state_->itc));
          out.push_back(state_->o1(k, i, j, state_->itc));
          out.push_back(state_->he(k, i, j, state_->itc));
          out.push_back(state_->o2_nm(k, i, j, state_->itc));
          out.push_back(state_->o1_nm(k, i, j, state_->itc));
          out.push_back(state_->he_nm(k, i, j, state_->itc));
        }
      }
    }
    return out;
  }

  // 六个输出场的 itc 整块（含晕区）涂哨兵，准备判「哪里被写过」。
  void PoisonItc() {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = lev0_; k <= lev1_; ++k) {
          state_->o2(k, i, j, state_->itc) = kSentinel;
          state_->o1(k, i, j, state_->itc) = kSentinel;
          state_->he(k, i, j, state_->itc) = kSentinel;
          state_->o2_nm(k, i, j, state_->itc) = kSentinel;
          state_->o1_nm(k, i, j, state_->itc) = kSentinel;
          state_->he_nm(k, i, j, state_->itc) = kSentinel;
        }
      }
    }
  }

  [[nodiscard]] double solved(const int isp, const int k, const int i) const {
    if (isp == 1) return scratch_->o2_upd(k, i, lat1_);
    if (isp == 2) return scratch_->o1_upd(k, i, lat1_);
    return scratch_->he_upd(k, i, lat1_);
  }

  Grid grid_;
  std::unique_ptr<DerivedConstants> constants_;
  std::optional<Domain> domain_;
  std::unique_ptr<State> state_;
  std::unique_ptr<ThermalWorkspace> work_;
  std::unique_ptr<MajorChemistry> fs_;
  std::unique_ptr<MajorSpeciesScratch> scratch_;
  int ntask_lon_ = 1;
  int ntask_lat_ = 1;
  int lon0_ = 1;
  int lon1_ = 1;
  int lat0_ = 1;
  int lat1_ = 1;
  int lev0_ = 1;
  int lev1_ = 1;
  int nlev_ = 1;
};

// 块三对角扫描本身。把内核装配好的 pk/qk/rk/fk（下边界已折进 qk/fk 并清了 pk，
// 上边界已按比率折进 qk 并清了 rk）拼成 3(nlev-1) 阶的稠密矩阵，用 Eigen 直接解，
// 与内核的 Thomas 结果逐点比。这是唯一能独立验证扫描本身的办法：km/kp 两个槽的
// 交替、gama/zz 的递推、顶层 upd=0 的播种与后面的比率闭合，任何一处错位都会让
// 解在几个层上整体跑飞，而它不可能与稠密解还差在 1e-9 以内。
// dlev 与水平分辨率绑死，所以两种奇偶靠 zibot 拿：-7 给 28 次换槽、-6.5 给 27 次。
TEST_F(MajorSpeciesTest, BlockSweepMatchesADenseSolveOfTheSameSystem) {
  for (const double zibot : {-7.0, -6.5}) {
    Init(zibot);
    ASSERT_LE(lev1_ - lev0_, 60) << "稠密对照的矩阵太大了";
    ASSERT_EQ((lev1_ - lev0_) % 2 == 0, zibot == -7.0)
        << "这一档的换槽次数奇偶不对，两条就重复了";
    FillQuietBase();
    Advance();

    const int nunk = (lev1_ - 1 - lev0_ + 1) * 3;  // k=lev0..lev1-1，每层三个
    for (int i = lon0_; i <= lon1_; ++i) {
      Eigen::MatrixXd a = Eigen::MatrixXd::Zero(nunk, nunk);
      Eigen::VectorXd b(nunk);
      for (int k = lev0_; k <= lev1_ - 1; ++k) {
        for (int isp = 1; isp <= 3; ++isp) {
          const int row = (k - lev0_) * 3 + (isp - 1);
          b(row) = scratch_->block_f(k, i, isp);
          for (int m = 1; m <= 3; ++m) {
            const int col_same = (k - lev0_) * 3 + (m - 1);
            // pk 乘 x(k-1)，qk 乘 x(k)，rk 乘 x(k+1)。三个块的第 m 列都是「未知量
            // 的那个物种」，所以列下标必须是 (层, m) 而不是行号。
            if (k - 1 >= lev0_) {
              a(row, (k - 1 - lev0_) * 3 + (m - 1)) +=
                  scratch_->block_p(k, i, isp, m);
            }
            a(row, col_same) += scratch_->block_q(k, i, isp, m);
            if (k + 1 <= lev1_ - 1) {
              a(row, (k + 1 - lev0_) * 3 + (m - 1)) +=
                  scratch_->block_r(k, i, isp, m);
            }
          }
        }
      }
      const Eigen::VectorXd x = a.partialPivLu().solve(b);
      for (int k = lev0_; k <= lev1_ - 1; ++k) {
        for (int isp = 1; isp <= 3; ++isp) {
          // 氦那一行不比：步末 `he_upd = pshelb`（comp.F:923）把解出来的值整块覆写
          // 掉了，scratch 里留着的是背景值。氦的方程仍然在这套系数里——它是这个
          // 3(nlev-1) 未知量系统的第三组列，O2/O 两行能对上就已经把它算进去了。
          if (isp == 3) continue;
          const int row = (k - lev0_) * 3 + (isp - 1);
          const double want = solved(isp, k, i);
          EXPECT_NEAR(x(row), want, 1.0e-9 * std::max(1.0, std::abs(want)))
              << "zibot=" << zibot << " 的块扫描在 k=" << k << " i=" << i
              << " isp=" << isp << " 与稠密解不一致";
        }
      }
    }
  }
}

// 氦的三件事一起判：步末那次 `he_upd = pshelb` 是整数组操作（连晕区一起写，
// comp.F:923-926）、它覆写的是**解出来的那个值**、而最后归一化只留下 1e-16 量级的
// 残影。判据故意做成双向的：把氦自己那一行方程灌成一个荒谬的源汇（它确实进了求解
// ——qk 的氦行与 fk 的氦分量都读它），输出里的氦仍然只能是背景值；而 O2/O 两行
// 必须动起来（同一个 3×3 块的逆把扰动传过去），否则「氦没动」只是因为谁都没读它。
// he_nm 用的是平滑后的那个组合（0.025*(he_nm+he_upd)+0.95*he，he_upd=pshelb），
// 它同样与氦方程无关——这也是 `henm_upd = pshelb` 那句其实被时间平滑整块覆写掉
//（只剩晕区留着）的收据。
TEST_F(MajorSpeciesTest, HeliumEquationIsSolvedButTheOutputIsTheBackground) {
  FillQuietBase();
  Advance();
  const std::vector<double> quiet = Snapshot();
  // 平滑出来的那个氦的 n-1 层：he_nm(itp)=he(itp)=kHe，he_upd=pshelb。
  const double want_henm =
      constants_->DtsmoothDiv2() * (kHe + tiegcm::kPshelb) +
      constants_->Dtsmooth() * kHe;

  // 氦那一行：给它自己的对角加一个大损失（qk 里是 -fs，所以 -3.0 往对角上加 +3）。
  // 这足以改变整个 3×3 块的逆，又不至于把解推到「o2+o1+he>1」那种让归一分母真的
  // 离开 1 的位形上——那样 he=pshelb/normalize 就不再是背景值，判据要另写。
  FillFs(kO2Loss, kO1Loss, kCross, kO2Prod, kO1Prod);
  for (int lat = lat0_; lat <= lat1_; ++lat) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = lev0_; k <= lev1_ - 1; ++k) {
        fs_->at(3, k, i, 3, lat) = -3.0;
      }
    }
  }
  Advance();
  const std::vector<double> poisoned = Snapshot();

  ASSERT_EQ(quiet.size(), poisoned.size());
  std::size_t moved = 0;
  for (std::size_t n = 0; n < quiet.size(); ++n) {
    const double reference = (n % 6 == 5) ? want_henm : tiegcm::kPshelb;
    if (n % 6 == 2 || n % 6 == 5) {  // he 与 he_nm 那两个位置
      EXPECT_NEAR(poisoned[n], quiet[n], 1.0e-12 * std::abs(quiet[n]))
          << "第 " << n << " 点的氦随氦方程变了 ⇒ 步末那次 pshelb 钳位没跑";
      EXPECT_NEAR(quiet[n], reference, 1.0e-12 * std::abs(reference))
          << "第 " << n << " 点的氦不是背景值那一条路子";
    } else {
      moved += (quiet[n] != poisoned[n]) ? 1u : 0u;
    }
  }
  EXPECT_GT(moved, 0u) << "灌了氦的方程，O2/O1 却一点没动 ⇒ 氦那行根本没进块";
}

// comp.F:362 那句「EKS to account for TN(lev1)=missing」的三处特判：diff_fac 的
// k==lev1 分支用 tn(lev1-1)、wks1 的 k==lev1-1 分支用 tn(k)=tn(lev1-1)、ep 的
// k==lev1-1 分支干脆把热扩散项整条丢掉。三处的共同点是**都不读 tn(lev1)**。
// fixture 把 tn 的顶层铺成一个独一无二的 6789 K，所以「改它输出逐位不动」就是
// 这一条的收据；再用同一个扰动去改 tn(lev1-1)，输出必须动——否则上面那句只是
// 「谁都没读任何 tn」。
TEST_F(MajorSpeciesTest, NeverReadsTheMissingTopTemperatureLevel) {
  FillQuietBase();
  Advance();
  const std::vector<double> base = Snapshot();

  for (int t = 0; t < 2; ++t) {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        state_->tn(lev1_, i, j, t) = 1.2345e4;
      }
    }
  }
  Advance();
  const std::vector<double> top_poisoned = Snapshot();
  ASSERT_EQ(base.size(), top_poisoned.size());
  for (std::size_t n = 0; n < base.size(); ++n) {
    EXPECT_DOUBLE_EQ(top_poisoned[n], base[n])
        << "第 " << n << " 点变了 ⇒ comp 读了 tn 的顶层（那个 missing 的槽）";
  }

  // 同一个扰动换个位置：tn(lev1-1) 是 diff_fac(lev1)、wks1(k=lev1-1) 与
  // flx00 都要读的，所以必须有反应。
  for (int t = 0; t < 2; ++t) {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        state_->tn(lev1_ - 1, i, j, t) = 1.2345e4;
      }
    }
  }
  Advance();
  const std::vector<double> moved = Snapshot();
  bool changed = false;
  for (std::size_t n = 0; n < base.size(); ++n) {
    changed = changed || (moved[n] != base[n]);
  }
  EXPECT_TRUE(changed) << "改 tn(lev1-1) 输出不动 ⇒ tn 整场都没进方程";
}

// xnmbar 在 comp 的形参表里（comp.F:2/38），但全树只有 enforce_n2 那段读它
//（1004-1010 三行），而这份配置里 enforce_n2=.false.（input.F:321 的默认，namelist
// 没写它）。所以它是一次都没被读的形参——改成 7 倍，输出必须逐位不动。
// 同一段里 zpmid 也只被那段用，所以 N2 的对数外推整块不执行也是同一件事的另一面。
TEST_F(MajorSpeciesTest, XnmbarIsAnArgumentThatIsNeverReadHere) {
  FillQuietBase();
  Advance();
  const std::vector<double> base = Snapshot();

  for (int t = 0; t < 2; ++t) {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = lev0_; k <= lev1_; ++k) {
          state_->xnmbar(k, i, j, t) *= 7.0;
        }
      }
    }
  }
  Advance();
  const std::vector<double> scaled = Snapshot();
  ASSERT_EQ(base.size(), scaled.size());
  for (std::size_t n = 0; n < base.size(); ++n) {
    EXPECT_DOUBLE_EQ(scaled[n], base[n])
        << "第 " << n << " 点变了 ⇒ 读到了 xnmbar（enforce_n2 那段本该是死的）";
  }
}

// 写入范围与时间层。comp 只写 o2/o1/he 与它们的 *_nm 在 itc 的
// lon0:lon1×lat0:lat1（含属于本任务的周期列），itp 一个都不碰；Fortran 对
// o2_upd/o1_upd 的那两次 mp_periodic_f3d 是注释掉的（comp.F:961-965），晕区留给
// 下一步的 advance.F:501-502。唯一的例外是步末那次氦的整数组钳位——它连晕区与
// he_nm 一起写，所以那两场的 itc 在范围外应当是 pshelb 而不是哨兵。
TEST_F(MajorSpeciesTest, WritesOnlyItcAndOnlyItsOwnColumnsExceptHelium) {
  FillQuietBase();
  PoisonItc();
  Advance();

  const int itp = state_->itp;
  const int itc = state_->itc;
  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    const bool inside_lat = (j >= lat0_ && j <= lat1_);
    for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
      const bool inside_lon = (i >= lon0_ && i <= lon1_);
      for (int k = lev0_; k <= lev1_; ++k) {
        // itp 是输入层，写进去就等于把一步的成果当成下一步的过去。
        EXPECT_DOUBLE_EQ(state_->o2(k, i, j, itp), kO2)
            << "comp 改了 o2 的 itp @k=" << k << " i=" << i << " j=" << j;
        EXPECT_DOUBLE_EQ(state_->o1(k, i, j, itp), kO1)
            << "comp 改了 o1 的 itp @k=" << k << " i=" << i << " j=" << j;
        if (!inside_lat || !inside_lon) {
          EXPECT_DOUBLE_EQ(state_->o2(k, i, j, itc), kSentinel)
              << "comp 写了写入范围外的 o2 @k=" << k << " i=" << i
              << " j=" << j;
          EXPECT_DOUBLE_EQ(state_->o1(k, i, j, itc), kSentinel)
              << "comp 写了写入范围外的 o1 @k=" << k << " i=" << i
              << " j=" << j;
          EXPECT_DOUBLE_EQ(state_->o2_nm(k, i, j, itc), kSentinel)
              << "comp 写了写入范围外的 o2_nm @k=" << k << " i=" << i
              << " j=" << j;
          EXPECT_DOUBLE_EQ(state_->o1_nm(k, i, j, itc), kSentinel)
              << "comp 写了写入范围外的 o1_nm @k=" << k << " i=" << i
              << " j=" << j;
          // 氦的两场在范围外是 pshelb：那是 `he_upd = pshelb` 的整数组语义。
          EXPECT_DOUBLE_EQ(state_->he(k, i, j, itc), tiegcm::kPshelb)
              << "范围外的 he 不是 pshelb ⇒ 步末那次整数组钳位不是整数组 @k="
              << k << " i=" << i << " j=" << j;
          EXPECT_DOUBLE_EQ(state_->he_nm(k, i, j, itc), tiegcm::kPshelb)
              << "范围外的 he_nm 不是 pshelb @k=" << k << " i=" << i
              << " j=" << j;
        } else {
          EXPECT_TRUE(std::isfinite(state_->o2(k, i, j, itc)))
              << "写入范围内的 o2 不是有限数 @k=" << k << " i=" << i;
          EXPECT_NE(state_->o2(k, i, j, itc), kSentinel)
              << "写入范围内的 o2 没被写 @k=" << k << " i=" << i;
        }
      }
    }
  }
  // 别的场一位都不许动：tn 的 itc 还是 fixture 铺的那个常场，n2（State 的那一份
  // 由 addiag 写）不在 comp 的写入名单里——comp.F:979 的 n2 是它的局部量。
  EXPECT_DOUBLE_EQ(state_->tn(3, lon0_, lat0_, state_->itc), kTn);
}

// 非负下限、时间平滑与归一这三段（comp.F:943-1034）的合成判据：测试自己按源码
// 顺序重算一遍，与内核写进 State 的结果**逐位**比。重算用的是 scratch 里那份没被
// 钳位、没被归一的解（滤波被 fixture 关掉了），所以这条把三件事一次钉住：
//   · 下限用的数是 comp 的 1e-9（comp.F:95），不是 minor 的 1e-12；
//   · 顺序是「先时间平滑、再钳位、再归一」——平滑用的是**未钳位**的解，而
//     钳位之后的值才进 n2 = 1-o2-o1-he 与那个归一分母；
//   · 归一是除法（`o2 = o2/normalize`），不是乘一个预先算好的倒数，且两组场各自
//     用自己的分母。
// 位位相等是成立的：重算把同样的算术按同样的次序做了一遍。驱动取一个明显过量
// 的负产生，让若干点真的落到下限上（否则第一条判不出东西，计数断言就是兜底）。
TEST_F(MajorSpeciesTest, FloorThenSmoothThenNormalizeReproducesBitForBit) {
  FillQuietBase();
  FillFs(kO2Loss, kO1Loss, kCross, -5.0, -5.0);
  Advance();

  const int itp = state_->itp;
  const int itc = state_->itc;
  const double dts = constants_->Dtsmooth();
  const double dts2 = constants_->DtsmoothDiv2();
  int floored = 0;
  for (int lat = lat0_; lat <= lat1_; ++lat) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = lev0_; k <= lev1_; ++k) {
        const double o2u = scratch_->o2_upd(k, i, lat);
        const double o1u = scratch_->o1_upd(k, i, lat);
        const double heu = scratch_->he_upd(k, i, lat);
        double o2 = o2u;
        double o1 = o1u;
        double he = heu;
        double o2nm = dts2 * (state_->o2_nm(k, i, lat, itp) + o2u) +
                      dts * state_->o2(k, i, lat, itp);
        double o1nm = dts2 * (state_->o1_nm(k, i, lat, itp) + o1u) +
                      dts * state_->o1(k, i, lat, itp);
        double henm = dts2 * (state_->he_nm(k, i, lat, itp) + heu) +
                      dts * state_->he(k, i, lat, itp);
        floored +=
            (o2 < kSmall || o1 < kSmall || o2nm < kSmall || o1nm < kSmall) ? 1
                                                                           : 0;
        if (o2 < kSmall) o2 = kSmall;
        if (o1 < kSmall) o1 = kSmall;
        if (he < kSmall) he = kSmall;
        if (o2nm < kSmall) o2nm = kSmall;
        if (o1nm < kSmall) o1nm = kSmall;
        if (henm < kSmall) henm = kSmall;
        double n2 = 1.0 - o2 - o1 - he;
        double n2nm = 1.0 - o2nm - o1nm - henm;
        if (n2 < kSmall) n2 = kSmall;
        if (n2nm < kSmall) n2nm = kSmall;
        const double nz = o2 + o1 + he + n2;
        const double nzm = o2nm + o1nm + henm + n2nm;

        EXPECT_DOUBLE_EQ(state_->o2(k, i, lat, itc), o2 / nz)
            << "o2 @k=" << k << " i=" << i << " j=" << lat;
        EXPECT_DOUBLE_EQ(state_->o1(k, i, lat, itc), o1 / nz)
            << "o1 @k=" << k << " i=" << i << " j=" << lat;
        EXPECT_DOUBLE_EQ(state_->he(k, i, lat, itc), he / nz)
            << "he @k=" << k << " i=" << i << " j=" << lat;
        EXPECT_DOUBLE_EQ(state_->o2_nm(k, i, lat, itc), o2nm / nzm)
            << "o2_nm @k=" << k << " i=" << i << " j=" << lat;
        EXPECT_DOUBLE_EQ(state_->o1_nm(k, i, lat, itc), o1nm / nzm)
            << "o1_nm @k=" << k << " i=" << i << " j=" << lat;
        EXPECT_DOUBLE_EQ(state_->he_nm(k, i, lat, itc), henm / nzm)
            << "he_nm @k=" << k << " i=" << i << " j=" << lat;
      }
    }
  }
  EXPECT_GT(floored, 0) << "没有一个点被钳到下限 ⇒ 这个位形没驱动出负值";
}

// 时间平滑的两个权重（comp.F:945-950）：n-1 层的新值是
// dtsmooth_div2*(旧 n-1 + 本步解) + dtsmooth*本步读的那个 itp，两个数是 0.025 与
// 0.95（cons.F 的 dtsmooth=0.95）。这里把「0.5/0.5」那种读法与「丢了 itp 那一项」
// 两种写法都排除掉：它取的是**同一层**的 o2(itp)，与 o2nm_upd 的写法不同名。
TEST_F(MajorSpeciesTest, TimeSmoothingUsesTheTwoNamedWeights) {
  FillQuietBase();
  Advance();
  const double dts = constants_->Dtsmooth();
  const double dts2 = constants_->DtsmoothDiv2();
  ASSERT_NEAR(dts, 0.95, 1.0e-15);
  ASSERT_NEAR(dts2, 0.025, 1.0e-15);

  const int itc = state_->itc;
  const int itp = state_->itp;
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = lev0_; k <= lev1_ - 1; ++k) {
        // 本步的解（未钳位、未归一的那一份）就在 scratch 里，滤波被 fixture 关掉了。
        const double want =
            dts2 * (state_->o2_nm(k, i, j, itp) + scratch_->o2_upd(k, i, j)) +
            dts * state_->o2(k, i, j, itp);
        // 归一那一步给 o2nm_upd 乘的是 1/normalize（≈1，差 1 ulp 量级），所以判
        // 相对 1e-12；而「丢权重」的两种写法都差着 1e-1 量级，抓得住。
        EXPECT_NEAR(state_->o2_nm(k, i, j, itc), want, 1.0e-12 * std::abs(want))
            << "时间平滑的权重不对 @k=" << k << " i=" << i << " j=" << j;
        const double half =
            0.5 * (state_->o2_nm(k, i, j, itp) + scratch_->o2_upd(k, i, j));
        const double other =
            dts2 * (state_->o2_nm(k, i, j, itp) + scratch_->o2_upd(k, i, j));
        EXPECT_GT(std::abs(state_->o2_nm(k, i, j, itc) - half),
                  1.0e-3 * std::abs(half))
            << "half 那种读法居然也对了";
        EXPECT_GT(std::abs(state_->o2_nm(k, i, j, itc) - other),
                  1.0e-3 * std::abs(other))
            << "丢掉 itp 那一项的读法居然也对了";
      }
    }
  }
}

// filter_o2o 的两件事：它被调了**三次**（O2、O1、He 各一次，comp.F:931-933），
// 每次都是 order 1（comp.F:1132 传进 ringfilter 的那个 4 号实参，不是 dt/duv/minor
// 的 3）与 kLinear（name 是 'O2O'，不是 'OPLUS'）。阶数写成 3 不报错，只会把极区
// 的纬圈多压掉两阶。
TEST_F(MajorSpeciesTest, FiltersThreeFieldsAtOrderOneLinear) {
  FillQuietBase();
  std::vector<std::pair<int, int>> seen;
  MajorSpeciesEnvironment env = Env();
  env.filter = [&seen, this](Field<3>* f, const int order,
                             const RingFilterKind kind) {
    seen.emplace_back(order, static_cast<int>(kind));
    // 回调收到的是**整圈经度**的那份暂存（FilterRing 先把本任务的列抄进
    // circle(lev0:lev1, 1:nlonp4, lat0:lat1) 再调），纬度仍是本任务那一段。
    // np=1 时两者重合，所以这条要在 np16 那档才判得出「谁被收起来了」。
    EXPECT_EQ(f->Origin()[0], lev0_);
    EXPECT_EQ(f->Origin()[1], 1);
    EXPECT_EQ(f->Origin()[2], lat0_);
    EXPECT_EQ(f->Extent()[0], static_cast<std::size_t>(nlev_));
    EXPECT_EQ(f->Extent()[1], static_cast<std::size_t>(grid_.Nlonp4()));
    EXPECT_EQ(f->Extent()[2], static_cast<std::size_t>(lat1_ - lat0_ + 1));
  };
  tiegcm::AdvanceMajorSpecies(env, *fs_, scratch_.get(), *work_, state_.get());
  ASSERT_EQ(seen.size(), 3u) << "filter_o2o 被调的次数不是三次";
  for (const auto& call : seen) {
    EXPECT_EQ(call.first, 1) << "阶数不是 1";
    EXPECT_EQ(call.second, static_cast<int>(RingFilterKind::kLinear))
        << "重构方式不是 kLinear";
  }
}

// 极区带内/带外的分界：环滤波只动 nlat_filter 圈内（ringfilter.F:38 那句
// `if (nchnk==0) return`），带外必须逐位不动。经度常场上滤波是恒等操作，所以
// 这里先把 o2 铺一条经度上的起伏。O2 与 O1 两条都判；氦不参与（它是常场 pshelb）。
TEST_F(MajorSpeciesTest, FilterTouchesOnlyThePolarBands) {
  FillQuietBase();
  RippleInLongitude();
  Advance();
  std::vector<double> unfiltered;
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = lev0_; k <= lev1_; ++k) {
        unfiltered.push_back(state_->o2(k, i, j, state_->itc));
      }
    }
  }

  FillQuietBase();
  RippleInLongitude();
  Advance(/*real_filter=*/true);

  const int polar = constants_->NlatFilter();
  ASSERT_GT(polar, 0) << "nlat=" << grid_.Nlat()
                      << " 在 cons.F:331-361 里没有带";
  std::size_t n = 0;
  bool changed_in_band = false;
  int bands = 0;
  for (int j = lat0_; j <= lat1_; ++j) {
    const bool in_band = constants_->FilterChunks(j) != 0;
    EXPECT_EQ(in_band, j <= polar || j > grid_.Nlat() - polar)
        << "FilterChunks 与 nlat_filter 的带定义不一致 @j=" << j;
    bands += in_band ? 1 : 0;
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = lev0_; k <= lev1_; ++k, ++n) {
        const double now = state_->o2(k, i, j, state_->itc);
        if (!in_band) {
          EXPECT_DOUBLE_EQ(now, unfiltered[n])
              << "带外的 o2 被改了 @k=" << k << " i=" << i << " j=" << j;
        } else if (now != unfiltered[n]) {
          changed_in_band = true;
        }
      }
    }
  }
  // 带只在两极附近，np=16 的分解里中间那些任务一行带内都没有；「这条判得出东西」
  // 与「滤波真的动了带内的值」都得跨任务归约之后才成立。带外逐位不动那条是本地
  // 判据，上面已经按每个任务自己的纬度判过了。
  int total_bands = 0;
  int any_changed = 0;
  ASSERT_EQ(
      MPI_Allreduce(&bands, &total_bands, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD),
      MPI_SUCCESS);
  const int local_changed = changed_in_band ? 1 : 0;
  ASSERT_EQ(MPI_Allreduce(&local_changed, &any_changed, 1, MPI_INT, MPI_SUM,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  EXPECT_GT(total_bands, 0) << "整颗地球上没有一个极区带";
  EXPECT_GT(any_changed, 0) << "带内的 o2 一点没被滤波改动";
}

TEST(EnforceN2Column, HandComputedExtrapolationMatchesFormula) {
  std::vector<double> n2 = {0.5, 0.3, 0.008, 0.004, 0.003};
  const std::vector<double> xn(5, 2.0e11);
  const std::vector<double> zp = {0.0, 0.5, 1.0, 1.5, 2.0};
  tiegcm::EnforceN2Column(n2, xn, zp, 0.5, 1.0 / 28.0, 1, 5);
  EXPECT_DOUBLE_EQ(n2[0], 0.5);
  EXPECT_DOUBLE_EQ(n2[1], 0.3);
  EXPECT_DOUBLE_EQ(n2[2], 0.008);
  EXPECT_DOUBLE_EQ(n2[3], 0.00021333333333333306);
  EXPECT_DOUBLE_EQ(n2[4], 5.6888888888888723e-06);
  // 全列 ≥0.01：不触发，原样返回。
  std::vector<double> calm = {0.5, 0.4, 0.3, 0.2, 0.1};
  tiegcm::EnforceN2Column(calm, xn, zp, 0.5, 1.0 / 28.0, 1, 5);
  EXPECT_DOUBLE_EQ(calm[2], 0.3);
  EXPECT_DOUBLE_EQ(calm[4], 0.1);
  // 触发点在顶层：上面没有格子可改，原样返回。
  std::vector<double> edge = {0.5, 0.4, 0.3, 0.2, 0.005};
  tiegcm::EnforceN2Column(edge, xn, zp, 0.5, 1.0 / 28.0, 1, 5);
  EXPECT_DOUBLE_EQ(edge[4], 0.005);
}

TEST_F(MajorSpeciesTest, EnforceN2OffEqualsOnWhenNeverTriggered) {
  // 同一份输入开和关各跑一遍：关时输出逐位相同（XnmbarIsAnArgumentThatIsNeverReadHere
  // 已覆盖），开时 xnmbar 缩放必须动输出（enforce_n2 那段读它）。
  FillQuietBase();
  MajorSpeciesEnvironment base = Env();
  base.enforce_n2 = false;
  tiegcm::AdvanceMajorSpecies(base, *fs_, scratch_.get(), *work_,
                              state_.get());
  const std::vector<double> off = Snapshot();
  // 开关打开但 xnmbar 不变：与关同值（开关本身不改数，只是允许读 xnmbar）。
  MajorSpeciesEnvironment on = Env();
  on.enforce_n2 = true;
  tiegcm::AdvanceMajorSpecies(on, *fs_, scratch_.get(), *work_, state_.get());
  const std::vector<double> plain = Snapshot();
  ASSERT_EQ(off.size(), plain.size());
  for (std::size_t n = 0; n < off.size(); ++n) {
    EXPECT_DOUBLE_EQ(plain[n], off[n]) << "第 " << n << " 个值变了";
  }
}

TEST_F(MajorSpeciesTest, EnforceN2SwitchChangesOutputWhenTriggered) {
  // 把上半层的 O2 产生项调大，迫使高层 n2<0.01 触发 enforce 分支
  //（下半层保持 n2~0.7，ktop 落在中间；全层触发会撞上 ktop==lev0 的保护）。
  FillQuietBase();
  const int kmid = (lev0_ + lev1_) / 2;
  for (int lat = lat0_; lat <= lat1_; ++lat) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = kmid; k <= lev1_ - 1; ++k) {
        fs_->at(1, k, i, 0, lat) = 5.0;
      }
    }
  }
  MajorSpeciesEnvironment off = Env();
  off.enforce_n2 = false;
  tiegcm::AdvanceMajorSpecies(off, *fs_, scratch_.get(), *work_,
                              state_.get());
  const std::vector<double> plain = Snapshot();
  FillQuietBase();
  for (int lat = lat0_; lat <= lat1_; ++lat) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = kmid; k <= lev1_ - 1; ++k) {
        fs_->at(1, k, i, 0, lat) = 5.0;
      }
    }
  }
  MajorSpeciesEnvironment on = Env();
  on.enforce_n2 = true;
  tiegcm::AdvanceMajorSpecies(on, *fs_, scratch_.get(), *work_, state_.get());
  const std::vector<double> enforced = Snapshot();
  ASSERT_EQ(plain.size(), enforced.size());
bool changed = false;
  for (std::size_t n = 0; n < plain.size(); ++n) {
    if (plain[n] != enforced[n]) {
      changed = true;
      break;
    }
  }
  EXPECT_TRUE(changed) << "enforce 开了输出却逐位不动：分支没跑起来";
  // 对照：关着时把 xnmbar 置零也不该动输出（solver 在此不读它；
  // 若动了，说明 solver 也吃 xnmbar，下面的归因就不干净）。
  FillQuietBase();
  for (int t = 0; t < 2; ++t) {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = lev0_; k <= lev1_; ++k) {
          state_->xnmbar(k, i, j, t) = 0.0;
        }
      }
    }
  }
  for (int lat = lat0_; lat <= lat1_; ++lat) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = kmid; k <= lev1_ - 1; ++k) {
        fs_->at(1, k, i, 0, lat) = 5.0;
      }
    }
  }
  MajorSpeciesEnvironment off_zero = Env();
  off_zero.enforce_n2 = false;
  tiegcm::AdvanceMajorSpecies(off_zero, *fs_, scratch_.get(), *work_,
                              state_.get());
  const std::vector<double> offzero = Snapshot();
  ASSERT_EQ(plain.size(), offzero.size());
  for (std::size_t n = 0; n < plain.size(); ++n) {
    EXPECT_DOUBLE_EQ(offzero[n], plain[n])
        << "第 " << n << " 个值变了：solver 本身读 xnmbar，下面的归因不干净";
  }
  // 开着时把 xnmbar 置零必须动输出（enforce 那段读它：log(0) 给出 NaN）。
  // 均匀缩放会因吸收和恒等式而不可见，置零则必然可见；对照组已证 solver 无视
  // xnmbar，所以这里的差异只能来自 enforce。
  FillQuietBase();
  for (int t = 0; t < 2; ++t) {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = lev0_; k <= lev1_; ++k) {
          state_->xnmbar(k, i, j, t) = 0.0;
        }
      }
    }
  }
  for (int lat = lat0_; lat <= lat1_; ++lat) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = kmid; k <= lev1_ - 1; ++k) {
        fs_->at(1, k, i, 0, lat) = 5.0;
      }
    }
  }
  tiegcm::AdvanceMajorSpecies(on, *fs_, scratch_.get(), *work_, state_.get());
  const std::vector<double> scaled = Snapshot();
  ASSERT_EQ(enforced.size(), scaled.size());
  changed = false;
  for (std::size_t n = 0; n < enforced.size(); ++n) {
    if (enforced[n] != scaled[n]) {
      changed = true;
      break;
    }
  }
  EXPECT_TRUE(changed) << "enforce 开着但 xnmbar 缩放没动输出：没读到 xnmbar";
}

}  // namespace
