// oplus 的单测（WP3-4a）。与 Fortran 的逐点对拍在 test_fortran_reference；这里
// 管的是对拍抓不到的东西：六个子程序各自的下标范围与写回层级、两个边界条件的
// 折叠关系、Shapiro 随子步数的缩放、三对角解与系数的一致性、以及那几个「缺一个
// 键就整块跳过」的 namelist 门控。
//
// 网格是 test_driver 那套 5°×5°×0.5 的粗网格（方格这件事在 Bdotdh 那条里有一条
// 前提断言），磁场的八个数按解析常数手填、每个都取不同的值。oplus 的循环跨纬度带
// （bdotdh 要 i±1/lat±1、smooth 要 lat±2 与 i±2），所以没法像 elden 那样只切一个
// 窄带，但粗网格让一件工作区只有 0.7 MB。分解之间的一致性由
// GlobalSumsMatchTheSerialRun 直接判（np=1 写参考、np=16 读回来比）；端到端的
// np16 入口仍在 test_temperature 的 DynamicsEntryMatchesTheTwoDirectCalls。
#include <gtest/gtest.h>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "constants.h"
#include "domain.h"
#include "grid.h"
#include "oplus.h"
#include "state.h"
#include "test_data.h"
#include "workspace.h"

namespace {

using tiegcm::DerivedConstants;
using tiegcm::Domain;
using tiegcm::Grid;
using tiegcm::GridSpec;
using tiegcm::IonosphereSpec;
using tiegcm::OplusEnvironment;
using tiegcm::OplusMagnetic;
using tiegcm::OplusScratch;
using tiegcm::State;
using tiegcm::ThermalWorkspace;

// oplus.F:22 的质子质量与 cons.F 的那几个常数，测试里独立写一遍。
constexpr double kMp = 1.6726e-24;
constexpr double kBoltz = 1.38e-16;
constexpr double kRmassOp = 16.0;

// 解析位形里 oplus 会读的每一个输入值。取这些数是为了让四个碰撞项、上下边界
// 与昼夜判据都互相可分辨，同时让 tr=100 时的 sqrt 与 log10 都是整数。
constexpr double kTn = 100.0;  // → tr = 0.5(tn+ti) = 100
constexpr double kTi = 100.0;
constexpr double kTe = 3100.0;  // → tp = 0.5(te+ti) = 1600
constexpr double kTp = 0.5 * (kTe + kTi);
constexpr double kXnmbar = 1.0;
constexpr double kO2 = 0.32;    // → o2_cm3 = 1.0e-2
constexpr double kO1 = 0.16;    // → o1_cm3 = 1.0e-2
constexpr double kHe = 0.40;    // → he_cm3 = 1.0e-1
constexpr double kN2 = 0.28;    // → n2_cm3 = 1.0e-2
constexpr double kN2d = 0.014;  // → n2d_cm3 = 1.0e-3
constexpr double kUn = 100.0;
constexpr double kVn = 50.0;
constexpr double kOmega = 1.0;
constexpr double kScht = 5.0e6;
constexpr double kNe = 1.0e5;
constexpr double kBx = 2.0;
constexpr double kBy = -3.0;
constexpr double kBz = 0.5;
constexpr double kBmod2 = 0.6;
constexpr double kRlatmDeg = 25.0;  // → a = 0.5(1-cos(90°)) = 0.5，正好一半
constexpr double kDipDeg = 30.0;
constexpr double kSndec = 0.6;
constexpr double kCsdec = 0.8;
constexpr double kColfac = 1.5;

// 磁场里那个「磁纬 25°」的弧度值，以及 oplus.F:284 的过渡式在该点的解析结果。
[[nodiscard]] constexpr double RlatmRad() { return kRlatmDeg * M_PI / 180.0; }
[[nodiscard]] constexpr double FluxRamp() {
  return 0.5 * (1.0 - std::cos(RlatmRad() * 6.0 - M_PI / 3.0));
}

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

class OplusTest : public ::testing::Test {
 protected:
  void SetUp() override {
    grid_ = CoarseGrid();
    constants_ = std::make_unique<DerivedConstants>(grid_, 30, 0);
    int size = 1;
    int rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    size_ = size;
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
    nlonp4_ = grid_.Nlonp4();
    // 三对角跳过的是**全局**两端的四个周期列，所以判定窗口要按本子域裁。
    solve_first_ = std::max(3, lon0_);
    solve_last_ = std::min(lon1_, nlonp4_ - 2);
    // 逐点探针取本任务内部列与内部行的中点，np=1 与 np=16 都在范围内。
    probe_i_ = (lon0_ + lon1_) / 2;
    probe_j_ = (lat0_ + lat1_) / 2;
    state_ = std::make_unique<State>(grid_, lon0_, lon1_, lat0_, lat1_);
    work_ =
        std::make_unique<ThermalWorkspace>(grid_, lon0_, lon1_, lat0_, lat1_);
    scratch_ =
        std::make_unique<OplusScratch>(grid_, lon0_, lon1_, lat0_, lat1_);
    magnetic_ = std::make_unique<OplusMagnetic>(grid_);
    ASSERT_GT(nlev_, 4);
    ASSERT_GT(solve_last_, solve_first_);
    // 周期列的取样点：np=1 时列 1,2 抄列 nlon+1,nlon+2，列 nlonp4-1,nlonp4 抄
    // 列 3,4（mpi.F:2940-2947）。np>1 时这两个配对跨越了任务边界，只在
    // np=1 那一档判。
    inner_first_ = nlonp4_ - 3;
    inner_second_ = nlonp4_ - 2;
  }

  // env 是引用聚合，按测试要改的两件（子步数与那七个键）现场组装。
  [[nodiscard]] OplusEnvironment Env(const int nstep_sub = 1,
                                     const IonosphereSpec& spec = {}) const {
    return {*constants_, grid_,     *domain_, ntask_lon_,
            ntask_lat_,  nstep_sub, spec};
  }

  // 把 oplus 会读的场铺成上面那组解析值，含晕区与两个时间层。数密度随 k 线性
  // 变化（tp 平坦，所以顶层外推、djint 的 ±1 位移都还在），风与 omega 也随 k
  // 变化，这样任何把 k 接错的写法都会露出来。
  //
  // xnmbar_scale 是总粒子数密度（cm⁻³）。闭合式那几条用 1，图的就是那几个整数；
  // 要量级真实的位形（全局归约那条）得乘到 1e11 上下——否则 vni 小十个数量级、
  // 双极扩散 D 大到 1e17 cm²/s，三对角系统根本不满足对角占优，解每过一个子步
  // 翻十几个数量级。
  void FillAnalyticState(const double xnmbar_scale = kXnmbar) {
    for (int t = 0; t < 2; ++t) {
      for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
        for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
          for (int k = 1; k <= nlev_; ++k) {
            state_->tn(k, i, j, t) = kTn;
            state_->ti(k, i, j, t) = kTi;
            state_->te(k, i, j, t) = kTe;
            state_->o2(k, i, j, t) = kO2;
            state_->o1(k, i, j, t) = kO1;
            state_->he(k, i, j, t) = kHe;
            state_->n2d(k, i, j, t) = kN2d;
            state_->xnmbar(k, i, j, t) = xnmbar_scale * (1.0 + 0.001 * k);
            state_->ne(k, i, j, t) = kNe;
            state_->un(k, i, j, t) = kUn;
            state_->vn(k, i, j, t) = kVn;
            state_->omega(k, i, j, t) = kOmega * k;
            state_->scht(k, i, j, t) = kScht;
          }
        }
      }
    }
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          state_->n2(k, i, j) = kN2;
          // ui/vi/wi 是 ionvel 的产物，E=0 位形里恒为 0；这里显式写 0，好让
          // 「oplus 偷看了 ui/vi 的晕区垃圾」这种错误也能被发现。
          state_->ui(k, i, j) = 0.0;
          state_->vi(k, i, j) = 0.0;
          state_->wi(k, i, j) = 0.0;
        }
      }
    }
  }

  // 与生产路径同形状：magdyn 的派生场在**每个任务上都是整颗地球**（Fortran 的
  // magfield_module 就是 (nlonp4,-1:nlat+2) 的模块量），所以这里按整网格填，不
  // 只填本任务的列——np>1 时 oplus 会读到邻居那一列的 bx/by。
  void FillMagnetic(const double bx, const double by, const double bz,
                    const double bmod2, const double rlatm_deg,
                    const double dip_deg) {
    for (int j = -1; j <= grid_.Nlat() + 2; ++j) {
      for (int i = 1; i <= nlonp4_; ++i) {
        magnetic_->bx(i, j) = bx;
        magnetic_->by(i, j) = by;
        magnetic_->bz(i, j) = bz;
        magnetic_->bmod2(i, j) = bmod2;
        if (j >= 1 && j <= grid_.Nlat()) {
          magnetic_->rlatm(i, j) = rlatm_deg * M_PI / 180.0;
          magnetic_->dipmag(i, j) = dip_deg * M_PI / 180.0;
          magnetic_->sndec(i, j) = kSndec;
          magnetic_->csdec(i, j) = kCsdec;
        }
      }
    }
  }

  // 光电离率与化学率：随 k 线性，好让 0.5·(q(k)+q(k+1)) 与「只取 q(k)」分开。
  // chi 也在这里给默认值（昼侧 30°，opflux 取 2e8 那一支）——它是 Chapman 留在
  // 工作区里的模块量，oplus 只在内部列上读，不填就是未初始化内存里的随机数。
  // PrepFluxUsesMagneticLatitudeAndSolarZenith 那条用例自己按档位覆盖它。
  void FillSources() {
    for (int j = lat0_; j <= lat1_; ++j) {
      for (int i = lon0_; i <= lon1_; ++i) {
        work_->chi(i, j) = 30.0 * constants_->Dtr();
        for (int k = 1; k <= nlev_; ++k) {
          work_->qop(k, i, j) = 10.0 * k;
          work_->qop2p(k, i, j) = 3.0 * k;
          work_->qop2d(k, i, j) = 5.0 * k;
          work_->rk1(k, i, j) = 1.7e-10;
          work_->rk2(k, i, j) = 1.8e-10;
          work_->rk19(k, i, j) = 1.9e-7;
          work_->rk20(k, i, j) = 2.0e-7;
          work_->rk25(k, i, j) = 2.5e-11;
        }
      }
    }
  }

  // 子步状态的解析廓线：op_sub 随 k 线性、optm1_sub 取它的 0.5 倍再加一个常数，
  // 这样三对角的解、顶层外推与时间平滑三者都可分辨。
  void FillSubStepState(const double op_slope, const double op_base) {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          const double op = op_base + op_slope * k;
          scratch_->op_sub(k, i, j) = op;
          scratch_->optm1_sub(k, i, j) = 0.5 * op + 3.0;
        }
      }
    }
  }

  // 一个「只写内部列」的字段：把晕区列先填成不可能的值，用完必须还是它。
  void PoisonColumnHalo(tiegcm::Field<3>* field) const {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        if (i >= lon0_ && i <= lon1_) {
          continue;
        }
        for (int k = 1; k <= nlev_; ++k) {
          (*field)(k, i, j) = kUntouched;
        }
      }
    }
  }

  static constexpr double kUntouched = 1.2345e77;

  Grid grid_;
  std::unique_ptr<DerivedConstants> constants_;
  std::optional<Domain> domain_;
  int lon0_ = 1, lon1_ = 1, lat0_ = 1, lat1_ = 1, nlev_ = 0, nlonp4_ = 0;
  int inner_first_ = 0, inner_second_ = 0;
  int solve_first_ = 3, solve_last_ = 3, probe_i_ = 5, probe_j_ = 10;
  int ntask_lon_ = 1, ntask_lat_ = 1, size_ = 1;
  std::unique_ptr<State> state_;
  std::unique_ptr<ThermalWorkspace> work_;
  std::unique_ptr<OplusScratch> scratch_;
  std::unique_ptr<OplusMagnetic> magnetic_;
};

// bdotdh（oplus.F:1069）的两个方向必须各走各的：给定经度方向线性、纬度方向
// 常数的一圈，结果只能有 bx/dlamda 那一项；反过来只能有 by/dphi 那一项。
// 这两个期望值写成字面量，任何把 bx/by 对调、或者把 cos(lat)/re 漏掉的写法都会
// 立刻露出来。**但 dlamda/dphi 对调抓不住**：下面那条断言把原因钉在明处。
TEST_F(OplusTest, BdotdhSeparatesTheTwoDerivatives) {
  // dphi = π/nlat、dlamda = 2π/nlon（cons.F:273/279），而本网格唯一允许的取值是
  // dlon_deg == dlat_deg（grid.cc:109），也就是 nlon = 2·nlat ⇒ 两个间距逐位相同。
  // 所以「两个分母对调」在这个模型里是恒等操作，不是测试的盲点：任何配置下都测
  // 不出来，也错不了。这条断言管的是前提本身——将来若放开非方格网格，它会先响，
  // 那时 Bdotdh 的期望值必须改成分别带两个间距，这条变异也才重新有意义。
  ASSERT_DOUBLE_EQ(constants_->Dlamda(), constants_->Dphi())
      << "网格不再强制 nlon=2·nlat：本用例的两个分母不再恒等，需要重写期望值";
  const auto env = Env();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);
  const double dlamda = constants_->Dlamda();
  const double dphi = constants_->Dphi();
  const double re = constants_->Re();

  tiegcm::Field<3> phij({1, lon0_ - 2, lat0_ - 2},
                        {nlev_, lon1_ + 2, lat1_ + 2});
  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        phij(k, i, j) = 4.0 * i;
      }
    }
  }
  tiegcm::Field<3> ans({1, lon0_, lat0_}, {nlev_, lon1_, lat1_});
  Bdotdh(env, *magnetic_, phij, &ans, 1.0);
  for (int j = lat0_; j <= lat1_; ++j) {
    // 中心差分 (4(i+1) - 4(i-1)) = 8，除以 2·dlamda 之后是 4/dlamda，与 k、j
    // 无关。
    const double want = kBx * (4.0 / dlamda) / constants_->Cs(j) / re;
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        ASSERT_DOUBLE_EQ(ans(k, i, j), want)
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }

  // 换纬度方向：结果必须与 i 无关，且分母是 dphi 而不是 dlamda。
  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        phij(k, i, j) = 4.0 * j;
      }
    }
  }
  Bdotdh(env, *magnetic_, phij, &ans, 1.0);
  for (int j = lat0_; j <= lat1_; ++j) {
    const double want = kBy * (4.0 / dphi) / re;
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        ASSERT_DOUBLE_EQ(ans(k, i, j), want)
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }

  // 常数场两个方向都得是 0（这才是「平滑的位形不产生散度」这件事）。
  phij.Fill(7.5);
  Bdotdh(env, *magnetic_, phij, &ans, 1.0);
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        ASSERT_DOUBLE_EQ(ans(k, i, j), 0.0);
      }
    }
  }

  // scale=2 就是 oplus.F:818 传表达式 2.*tpop 的那一次。乘的是 2 的幂，所以
  // 每个中间量都只是精确地翻倍，结果必须逐位是 scale=1 的两倍。
  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        phij(k, i, j) = 4.0 * i + 5.0 * j;
      }
    }
  }
  Bdotdh(env, *magnetic_, phij, &ans, 1.0);
  tiegcm::Field<3> doubled(ans.Origin(), {nlev_, lon1_, lat1_});
  Bdotdh(env, *magnetic_, phij, &doubled, 2.0);
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        ASSERT_DOUBLE_EQ(doubled(k, i, j), 2.0 * ans(k, i, j));
      }
    }
  }
}

// opflux（oplus.F:277-301）：磁纬决定幅度、天顶角决定符号，两者各自有整段
// 「全开/全关」的平台区，中间才余弦过渡。四个格点四个期望值，全按字面量写。
TEST_F(OplusTest, PrepFluxUsesMagneticLatitudeAndSolarZenith) {
  auto spec = IonosphereSpec();
  const auto env = Env(1, spec);
  FillAnalyticState();
  FillSources();
  const double dtr = constants_->Dtr();

  struct Case {
    double rlatm_deg;
    double chi_deg;
    double want;  // 期望的 opflux
    double tol;   // 只有走 cos 过渡的那几档不为 0，见下面两条注释
  };
  const std::vector<Case> cases = {
      // |rlatm|≥40° 全开；chi≤80° 是昼侧 2e8。两个分支都是字面量赋值，逐位相等。
      {50.0, 30.0, 2.0e8, 0.0},
      // 同一个磁纬，chi≥100° 翻成夜侧 -2e8。
      {50.0, 110.0, -2.0e8, 0.0},
      // |rlatm|≤10° 全关，昼夜都一样是 0。
      {5.0, 30.0, 0.0, 0.0},
      {-5.0, 110.0, 0.0, 0.0},
      // 25° 落在过渡带正中间：0.5(1-cos(6·25°-60°)) = 0.5(1-cos 90°) = 0.5。但
      // 6·25°-60° 是两次弧度换算减出来的，cos 的那点余量落在 1e8 上是 3e-8 量级。
      {25.0, 30.0, 1.0e8, 1.0e-6},
      // 南半球同磁纬，符号一样（判据用的是 |rlatm|）。
      {-25.0, 110.0, -1.0e8, 1.0e-6},
      // chi 在 80..100 之间走余弦过渡：chi=90° → 0.5(0+4e8·cos(810°))，数学上是
      // 0；实测 9·(90°·dtr) 与 4.5π 差 3.3e-16，乘回 2e8 就是 1e-7 的余量。
      {50.0, 90.0, 0.0, 1.0e-6},
  };
  for (std::size_t n = 0; n < cases.size(); ++n) {
    SCOPED_TRACE("case " + std::to_string(n));
    FillMagnetic(kBx, kBy, kBz, kBmod2, cases[n].rlatm_deg, kDipDeg);
    for (int j = lat0_; j <= lat1_; ++j) {
      for (int i = lon0_; i <= lon1_; ++i) {
        work_->chi(i, j) = cases[n].chi_deg * dtr;
      }
    }
    PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
    for (int j = lat0_; j <= lat1_; ++j) {
      for (int i = lon0_; i <= lon1_; ++i) {
        ASSERT_NEAR(scratch_->opflux(i, j), cases[n].want, cases[n].tol)
            << "@(i,j)=" << i << ',' << j;
      }
    }
  }
}

// divB（oplus.F:313-325）：bx/by 为 0、bz 常数时只剩 2·Bz/R。周期列不算中心
// 差分（lonbeg/lonend 跳过），剩下的四个列由 mp_periodic_f2d 从内部列抄过来——
// 如果那次抄漏了，列 1,2 就会留在 0 上，和其余列不一样。
TEST_F(OplusTest, PrepDvbKeepsOnlyTwoBzOverReForAUniformField) {
  const auto env = Env();
  FillAnalyticState();
  FillSources();
  FillMagnetic(0.0, 0.0, kBz, kBmod2, kRlatmDeg, kDipDeg);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
  const double want = 2.0 * kBz / constants_->Re();
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      ASSERT_DOUBLE_EQ(scratch_->dvb(i, j), want) << "@(i,j)=" << i << ',' << j;
    }
  }

  // 只剩 by 的那一项：by 沿纬度线性，(cs(lat+1)·(lat+1) - cs(lat-1)·(lat-1))
  // 走的是 magfield 的解析值，这里按同一形状独立算一遍期望值。
  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      magnetic_->by(i, j) = 4.0;
      magnetic_->bz(i, j) = 0.0;
    }
  }
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
  for (int j = lat0_; j <= lat1_; ++j) {
    const double re = constants_->Re();
    const double want_by =
        4.0 * (constants_->Cs(j + 1) - constants_->Cs(j - 1)) /
        (2.0 * constants_->Dphi()) / (re * constants_->Cs(j));
    for (int i = lon0_; i <= lon1_; ++i) {
      ASSERT_DOUBLE_EQ(scratch_->dvb(i, j), want_by)
          << "@(i,j)=" << i << ',' << j;
    }
  }
}

// 双极扩散系数（oplus.F:366-374）：四个碰撞项各自乘不同的 rmassinv，O 那一项
// 还多带 sqrt(tr)·(1-0.064·log10(tr))²·colfac。解析位形里 tr=100，sqrt=10、
// log10=2 都是整数，期望值可以直接写死。
TEST_F(OplusTest, PrepAmbipolarDiffusionMatchesCollisionFrequency) {
  const auto env = Env();
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());

  const double o2_cm3 = kXnmbar * kO2 / 32.0;
  const double o1_cm3 = kXnmbar * kO1 / 16.0;
  const double he_cm3 = kXnmbar * kHe / 4.0;
  const double n2_cm3 = kXnmbar * kN2 / 28.0;
  const double branch = 1.0 - 0.064 * 2.0;  // tr=100 → log10=2
  const double vni =
      1.0e-10 * (6.64 * o2_cm3 + 1.32 * he_cm3 + 6.82 * n2_cm3 +
                 0.367 * o1_cm3 * 10.0 * branch * branch * kColfac);
  // xnmbar 随 k 线性，所以 cm3 也随 k 线性；期望值按同一个 k 写。
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        const double scale = 1.0 + 0.001 * k;
        const double want = kBoltz / (kMp * kRmassOp * vni * scale);
        ASSERT_NEAR(scratch_->dj(k, i, j), want, 1.0e-6 * std::abs(want))
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }
  // dj 不许是 0 或负数：它是整条扩散链的分母来源。
  ASSERT_GT(vni, 0.0);
}

// colfac 只进 O 那一项（oplus.F:371）。把 o1 抽掉，dj 就不该再随 colfac 变；
// 反过来 o1>0 时它必须变。这两条一起把「colfac 漏给某一项」钉住。
TEST_F(OplusTest, PrepCollisionFactorEntersOnlyThroughAtomicOxygen) {
  auto spec = IonosphereSpec();
  spec.colfac = 4.5;
  const auto env = Env(1, spec);
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);

  state_->o1.Fill(0.0);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
  const double without_o1 = scratch_->dj(20, probe_i_, probe_j_);
  // 上面用的是 colfac=4.5；换成 1.5 之后如果 dj 变了，说明 colfac 进了别项。
  auto spec_base = IonosphereSpec();
  const auto env_base = Env(1, spec_base);
  PrepOplus(env_base, *magnetic_, *work_, scratch_.get(), state_.get());
  EXPECT_DOUBLE_EQ(scratch_->dj(20, probe_i_, probe_j_), without_o1)
      << "o1=0 时 dj 还随 colfac 变，colfac 漏进了别的碰撞项";

  state_->o1.Fill(kO1);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
  const double with_o1_big = scratch_->dj(20, probe_i_, probe_j_);
  PrepOplus(env_base, *magnetic_, *work_, scratch_.get(), state_.get());
  const double with_o1_base = scratch_->dj(20, probe_i_, probe_j_);
  EXPECT_GT(with_o1_base, with_o1_big)
      << "colfac 增大时 dj 应该变小（碰撞更频繁），实测反向";
  EXPECT_LT(with_o1_big / with_o1_base, 0.99)
      << "colfac 的影响小得不像进了 O 项";
}

// OPDIFFCAP 那一组（oplus.F:391-402）：三个键缺任何一个，整块钳制都不许发生。
TEST_F(OplusTest, PrepDiffusionCapNeedsAllThreeKeys) {
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);

  auto uncapped = IonosphereSpec();
  const auto env_plain = Env(1, uncapped);
  PrepOplus(env_plain, *magnetic_, *work_, scratch_.get(), state_.get());
  std::vector<double> base(static_cast<std::size_t>(nlev_));
  for (int k = 1; k <= nlev_; ++k) {
    base[static_cast<std::size_t>(k - 1)] = scratch_->dj(k, probe_i_, probe_j_);
  }

  auto capped = IonosphereSpec();
  capped.opdiffcap = 1.0e17;
  capped.opdiffrate = 1.0;
  capped.opdifflev = 2.0e7;  // zpmid 的中段，确保有的层会被夹
  // 三件套缺一件：dj 必须与不钳时逐位相同。
  const std::vector<IonosphereSpec> missing_one = {
      [&] {
        auto s = capped;
        s.opdiffcap = 0.0;
        return s;
      }(),
      [&] {
        auto s = capped;
        s.opdiffrate = 0.0;
        return s;
      }(),
      [&] {
        auto s = capped;
        s.opdifflev = std::nullopt;
        return s;
      }(),
  };
  for (std::size_t n = 0; n < missing_one.size(); ++n) {
    SCOPED_TRACE("缺一个键 " + std::to_string(n));
    const auto env = Env(1, missing_one[n]);
    PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
    for (int k = 1; k <= nlev_; ++k) {
      ASSERT_DOUBLE_EQ(scratch_->dj(k, probe_i_, probe_j_),
                       base[static_cast<std::size_t>(k - 1)])
          << "@k=" << k;
    }
  }

  // 三件齐全：逐层按 logistic 夹，且高处的层必须真的被夹住（否则这条断言是空的）。
  const auto env = Env(1, capped);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
  int clamped = 0;
  for (int k = 1; k <= nlev_; ++k) {
    const double limit = capped.opdiffcap /
                         (1.0 + std::exp(capped.opdiffrate *
                                         (grid_.Zpmid(k) - *capped.opdifflev)));
    const double want = std::min(base[static_cast<std::size_t>(k - 1)], limit);
    ASSERT_NEAR(scratch_->dj(k, probe_i_, probe_j_), want,
                1.0e-6 * std::abs(want))
        << "@k=" << k;
    if (base[static_cast<std::size_t>(k - 1)] > limit) {
      ++clamped;
    }
  }
  EXPECT_GT(clamped, 1) << "这套 (cap, rate, lev) 一个层都没夹住，用例是空的";
}

// xiop2p/xiop2d（oplus.F:497-511）是 elden 的两个源。分母里四项各用不同的
// 反应率与数密度，xiop2d 又依赖已经算好的 xiop2p——顺序错了就露出来。
TEST_F(OplusTest, PrepSteadyStateOfMetastableOplus) {
  const auto env = Env();
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());

  const double rk19 = 1.9e-7, rk20 = 2.0e-7, rk25 = 2.5e-11;
  for (int k = 1; k <= nlev_ - 1; ++k) {
    // 五个 cm3 都带 xnmbar(k) 的那条 1+0.001k 斜坡（oplus.F:359-363 的换算就在
    // 逐层循环里），期望值必须跟着走：xiop2d 的分母里 7.7e-5 那一项与 1e-12 量级
    // 的碰撞项相差五个数量级，斜坡落在碰撞项上的 0.1% 就足够把结果挪出容差。
    const double xnmbar = kXnmbar * (1.0 + 0.001 * k);
    const double o2_cm3 = xnmbar * kO2 / 32.0;
    const double o1_cm3 = xnmbar * kO1 / 16.0;
    const double n2_cm3 = xnmbar * kN2 / 28.0;
    const double n2d_cm3 = xnmbar * kN2d / 14.0;
    const double xiop2p = 0.5 * (3.0 * k + 3.0 * (k + 1)) /
                          ((4.8e-10 + 1.0e-10) * n2_cm3 + 4.0e-10 * o1_cm3 +
                           (rk19 + rk20) * kNe + 0.047 + 0.171);
    ASSERT_NEAR(state_->xiop2p(k, probe_i_, probe_j_), xiop2p, 1.0e-12 * xiop2p)
        << "@k=" << k;
    const double xiop2d = (0.5 * (5.0 * k + 5.0 * (k + 1)) +
                           rk20 * xiop2p * kNe + 0.171 * xiop2p) /
                          (8.0e-10 * n2_cm3 + 5.0e-12 * o1_cm3 + rk25 * kNe +
                           7.0e-10 * o2_cm3 + 7.7e-5);
    ASSERT_NEAR(state_->xiop2d(k, probe_i_, probe_j_), xiop2d, 1.0e-12 * xiop2d)
        << "@k=" << k;
    // op_prod 的六项（oplus.F:514-521）：qop 的平均 + 三个 xiop2p 通道 +
    // 三个 xiop2d 通道。
    const double prod = 0.5 * (10.0 * k + 10.0 * (k + 1)) +
                        4.0e-10 * xiop2p * o1_cm3 + rk19 * xiop2p * kNe +
                        0.047 * xiop2p + 5.0e-12 * xiop2d * o1_cm3 +
                        rk25 * xiop2d * kNe + 7.7e-5 * xiop2d;
    ASSERT_NEAR(scratch_->op_prod(k, probe_i_, probe_j_), prod, 1.0e-12 * prod)
        << "@k=" << k;
    const double loss = 1.7e-10 * o2_cm3 + 1.8e-10 * n2_cm3 + 1.3e-10 * n2d_cm3;
    ASSERT_NEAR(scratch_->op_loss(k, probe_i_, probe_j_), loss, 1.0e-12 * loss)
        << "@k=" << k;
  }
  // 顶层是外推，不是求解结果（oplus.F:532-539）；这一条同时把「循环上界写成一
  // lev1」那类错误钉住。
  for (const auto& [name, field] :
       std::vector<std::pair<const char*, const tiegcm::Field<3>*>>{
           {"xiop2p", &state_->xiop2p},
           {"xiop2d", &state_->xiop2d},
           {"op_prod", &scratch_->op_prod},
           {"op_loss", &scratch_->op_loss}}) {
    SCOPED_TRACE(name);
    const double want = 2.0 * (*field)(nlev_ - 1, probe_i_, probe_j_) -
                        (*field)(nlev_ - 2, probe_i_, probe_j_);
    ASSERT_DOUBLE_EQ((*field)(nlev_, probe_i_, probe_j_), want);
  }
}

// 两个边界条件的折叠（oplus.F:576-593）：上边界是 Robin（把 lev1 那行折回
// lev1-1 之后 r 置零），下边界是代数条件（把 lev0 的 p 折进 q 之后置零）。
// 这里不重抄整套系数，而是用同一份 scratch 里的 diff*/drift*/wind* 把折叠前的
// p/q/r 组装出来，再验证折叠关系成立。
TEST_F(OplusTest, PrepBoundaryConditionsFoldTopAndBottomRows) {
  const auto env = Env();
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());

  const double dt_coef = constants_->Dtx2inv() * env.nstep_sub;
  const auto& s = *scratch_;
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      // 折叠之前各行的裸值，全部用同一份 scratch 里没被改过的量组装。
      const auto p_raw = [&](int k) {
        return s.diffp(k, i, j) + s.driftp(k, i, j) + s.windp(k, i, j);
      };
      const auto q_raw = [&](int k) {
        return s.diffq(k, i, j) + s.driftq(k, i, j) + s.windq(k, i, j) -
               dt_coef - s.op_loss(k, i, j);
      };
      const auto r_raw = [&](int k) {
        return s.diffr(k, i, j) + s.driftr(k, i, j) + s.windr(k, i, j);
      };
      ASSERT_DOUBLE_EQ(s.p_coeff(1, i, j), 0.0) << "@(i,j)=" << i << ',' << j;
      ASSERT_DOUBLE_EQ(s.r_coeff(nlev_ - 1, i, j), 0.0);
      ASSERT_NEAR(s.q_coeff(1, i, j), q_raw(1) - p_raw(1),
                  1.0e-12 * std::abs(q_raw(1) + p_raw(1)))
          << "下边界没把 p(lev0) 折进 q(lev0) @(i,j)=" << i << ',' << j;
      const double ubcb = kBz * kBz * s.djint_tphdz0(nlev_, i, j);
      const double ubca = kBz * kBz * s.djint_tphdz1(nlev_, i, j);
      ASSERT_NEAR(s.q_coeff(nlev_ - 1, i, j),
                  q_raw(nlev_ - 1) + ubcb / ubca * r_raw(nlev_ - 1),
                  1.0e-12 * std::abs(q_raw(nlev_ - 1)))
          << "上边界的 Robin 折叠 @(i,j)=" << i << ',' << j;
      // 两个右端项：ubcrhs = -opflux·r/A，lbcrhs = 2·p·qop/(1.5·L0-0.5·L1)。
      ASSERT_NEAR(s.ubcrhs(i, j), -s.opflux(i, j) * r_raw(nlev_ - 1) / ubca,
                  1.0e-12 * std::abs(s.opflux(i, j) * r_raw(nlev_ - 1) / ubca));
      const double want_lbc =
          2.0 * p_raw(1) * work_->qop(1, i, j) /
          (1.5 * s.op_loss(1, i, j) - 0.5 * s.op_loss(2, i, j));
      ASSERT_NEAR(s.lbcrhs(i, j), want_lbc, 1.0e-12 * std::abs(want_lbc))
          << "下边界右端项 @(i,j)=" << i << ',' << j;
    }
  }
}

// smooth_oplus（oplus.F:639-708）：先纬度后经度各做一遍四阶差分。x^4 的单位步长
// 四阶差分正好是 24，所以取 f = lat^4 + i^4 时两遍各减掉 coef·24，期望值可以
// 完全写死。coef = shapiro/nstep_sub —— 这是子循环里唯一**除**以子步数的那一处。
TEST_F(OplusTest, SmoothSubtractsTwoFourthDifferencesScaledBySubSteps) {
  const int nstep_sub[] = {1, 10};
  for (const int sub : nstep_sub) {
    SCOPED_TRACE("nstep_sub=" + std::to_string(sub));
    const auto env = Env(sub);
    const double coef = constants_->Shapiro() / sub;
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          scratch_->optm1_sub(k, i, j) = static_cast<double>(j) * j * j * j +
                                         static_cast<double>(i) * i * i * i;
        }
      }
    }
    // 纬度晕区行不该被写：先填一个不可能的值。
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      if (j >= lat0_ && j <= lat1_) {
        continue;
      }
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          scratch_->optm1_smooth(k, i, j) = kUntouched;
        }
      }
    }
    SmoothOplus(env, scratch_.get());
    for (int j = lat0_; j <= lat1_; ++j) {
      for (int i = lon0_; i <= lon1_; ++i) {
        const double f = static_cast<double>(j) * j * j * j +
                         static_cast<double>(i) * i * i * i;
        const double want = f - 2.0 * coef * 24.0;
        for (int k = 1; k <= nlev_; ++k) {
          ASSERT_DOUBLE_EQ(scratch_->optm1_smooth(k, i, j), want)
              << "@(k,i,j)=" << k << ',' << i << ',' << j;
        }
      }
    }
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      if (j >= lat0_ && j <= lat1_) {
        continue;
      }
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          ASSERT_DOUBLE_EQ(scratch_->optm1_smooth(k, i, j), kUntouched)
              << "smooth 写到请求的纬度段之外 @(k,i,j)=" << k << ',' << i << ','
              << j;
        }
      }
    }
  }
}

// iterate_oplus（oplus.F:710-963）的成品必须真的满足它自己那套三对角方程：
// p·x(k-1)+q·x(k)+r·x(k+1) = explicit，k=lev0..lev1-1，两端因为折叠只剩两项。
// 这条把装配、两个边界右端项与 SolveTridiagonal 的行列范围一次锁住。
TEST_F(OplusTest, IterateSolutionSatisfiesTheTridiagonalSystem) {
  const auto env = Env();
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);
  FillSubStepState(/*op_slope=*/200.0, /*op_base=*/1.0e5);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
  SmoothOplus(env, scratch_.get());
  IterateOplus(env, *magnetic_, *state_, scratch_.get());

  const auto& s = *scratch_;
  // trsolv 跳过全局两端的四个周期列（lonbeg/lonend），那里不该判。
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = solve_first_; i <= solve_last_; ++i) {
      for (int k = 1; k <= nlev_ - 1; ++k) {
        double ax = s.q_coeff(k, i, j) * s.opout_sub(k, i, j);
        if (k > 1) {
          ax += s.p_coeff(k, i, j) * s.opout_sub(k - 1, i, j);
        }
        if (k < nlev_ - 1) {
          ax += s.r_coeff(k, i, j) * s.opout_sub(k + 1, i, j);
        }
        const double rhs = s.explicit_rhs(k, i, j);
        const double scale =
            std::abs(rhs) + std::abs(s.q_coeff(k, i, j) * s.opout_sub(k, i, j));
        ASSERT_NEAR(ax, rhs, 1.0e-10 * scale)
            << "三对角第 " << k << " 行不满足 @(i,j)=" << i << ',' << j;
      }
      // 顶层不进求解器，靠 lev1-1/lev1-2 外推（oplus.F:928）。廓线随 k 线性，
      // 所以外推结果必须还是那条直线——任何「把 lev1 也交给求解器」的改动都会
      // 在这里露出来。
      const double want_top =
          2.0 * s.opout_sub(nlev_ - 1, i, j) - s.opout_sub(nlev_ - 2, i, j);
      ASSERT_DOUBLE_EQ(s.opout_sub(nlev_, i, j), want_top)
          << "@(i,j)=" << i << ',' << j;
    }
  }
  // 四个周期列由 mp_periodic_f3d 补齐（oplus.F:933）：解完之后它们必须是内部
  // 首末两列的副本，而不是求解器跳过时留下的旧值。np>1 时那两个配对列分属不同
  // 任务，本地读不到，所以这一条只在 np=1 判；np=16 那一档改判全局和与 np=1
  // 相同（下面 GlobalSumsMatchTheSerialRun）。
  if (size_ == 1) {
    for (int j = lat0_; j <= lat1_; ++j) {
      for (int k = 1; k <= nlev_; ++k) {
        ASSERT_DOUBLE_EQ(s.opout_sub(k, 1, j), s.opout_sub(k, inner_first_, j));
        ASSERT_DOUBLE_EQ(s.opout_sub(k, 2, j),
                         s.opout_sub(k, inner_second_, j));
        ASSERT_DOUBLE_EQ(s.opout_sub(k, nlonp4_ - 1, j), s.opout_sub(k, 3, j));
        ASSERT_DOUBLE_EQ(s.opout_sub(k, nlonp4_, j), s.opout_sub(k, 4, j));
      }
    }
  }
}

// post_oplus（oplus.F:965-1067）：光滑下限、非负钳制与时间平滑。下限那一块
// 要四个键都齐；时间平滑的系数是 dtsmooth 与 dtsmooth/2·(1-dtsmooth)。
TEST_F(OplusTest, PostFloorClampAndTimeSmoothing) {
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);

  const auto run_post = [&](const IonosphereSpec& spec) {
    const auto env = Env(1, spec);
    // 造一个会掉到地板以下的位形：opout 取随 k 递减、到顶为负。
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          scratch_->opout_sub(k, i, j) = 1.0e4 - 1.0e5 * k / nlev_;
          scratch_->optm1out_sub(k, i, j) = kUntouched;
        }
      }
    }
    FillSubStepState(/*op_slope=*/200.0, /*op_base=*/1.0e5);
    PostOplus(env, *magnetic_, scratch_.get());
    return env;
  };

  // 缺一个键 → 不钳地板，但非负钳制照旧（所以负数那一半还是 0）。oplev 挑在
  // Zpmid(3)、oprate=1 km⁻¹，让顶上几层的 opmin 落在 6.5e2 量级：地板在这个位形
  // 里是**真的会咬**的，否则「键没齐所以整块跳过」与「键齐了但地板正好是 0」两
  // 种写法在这一档分不出来。
  auto no_floor = IonosphereSpec();
  no_floor.opfloor = 2.0e3;
  no_floor.oprate = 1.0;
  no_floor.oplev = grid_.Zpmid(3);
  no_floor.oplatwidth = 20.0;
  const std::vector<IonosphereSpec> missing = {
      [&] {
        auto s = no_floor;
        s.opfloor = 0.0;
        return s;
      }(),
      [&] {
        auto s = no_floor;
        s.oprate = 0.0;
        return s;
      }(),
      [&] {
        auto s = no_floor;
        s.oplev = std::nullopt;
        return s;
      }(),
      [&] {
        auto s = no_floor;
        s.oplatwidth = 0.0;
        return s;
      }(),
  };
  for (std::size_t n = 0; n < missing.size(); ++n) {
    SCOPED_TRACE("缺一个键 " + std::to_string(n));
    run_post(missing[n]);
    // 注入的廓线在 k=1、2 还是正的（nlev_=29 → 1e4−1e5·k/29），k≥3 才是负的。
    // 正的那一半原样留着：地板没有四个键不生效。
    ASSERT_DOUBLE_EQ(scratch_->opout_sub(2, probe_i_, probe_j_),
                     1.0e4 - 2.0e5 / nlev_)
        << "地板不该在没有四个键时生效";
    // 负的那一半还是要成 0：非负钳制与那四个键无关。
    ASSERT_DOUBLE_EQ(scratch_->opout_sub(nlev_, probe_i_, probe_j_), 0.0)
        << "非负钳制不该跟着四个键一起被跳过";
  }
  // 同一份位形、四个键都齐 → 顶上那层必须是地板而不是 0（上一条的第二条断言
  // 才有内容；地板咬不住时这条会先响）。
  run_post(no_floor);
  ASSERT_GT(scratch_->opout_sub(nlev_, probe_i_, probe_j_), 0.0)
      << "四个键齐全时地板也没咬住：那三条「缺一个键」的断言是空的";

  // 四键齐全的期望值按字面量写。磁纬 25°、oplatwidth=20 → 高斯因子
  // exp(-(25/20)²)，高程那一项在 zpmid=oplev 处正好是 1/2。
  const auto spec = no_floor;
  run_post(spec);
  const double lat_factor =
      std::exp(-(kRlatmDeg * kRlatmDeg / (spec.oplatwidth * spec.oplatwidth)));
  for (int k = 1; k <= nlev_; ++k) {
    const double opmin =
        spec.opfloor * lat_factor /
        (1.0 + std::exp(-spec.oprate * (grid_.Zpmid(k) - *spec.oplev)));
    const double want =
        std::max(0.0, std::max(1.0e4 - 1.0e5 * k / nlev_, opmin));
    ASSERT_NEAR(scratch_->opout_sub(k, probe_i_, probe_j_), want,
                1.0e-9 * std::abs(want))
        << "@k=" << k;
  }

  // 时间平滑：optm1out 用的是**本步之前**的 op_sub/optm1_sub 与钳制之后的
  // opout（oplus.F:1053-1054）。
  const double op_pre = 1.0e5 + 200.0 * 7.0;
  const double optm1_pre = 0.5 * op_pre + 3.0;
  const double want_nm =
      constants_->Dtsmooth() * op_pre +
      constants_->DtsmoothDiv2() *
          (optm1_pre + scratch_->opout_sub(7, probe_i_, probe_j_));
  ASSERT_NEAR(scratch_->optm1out_sub(7, probe_i_, probe_j_), want_nm,
              1.0e-9 * std::abs(want_nm));
  // 内部列之外不该有写：晕区列仍是哨兵。
  for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
    if (i >= lon0_ && i <= lon1_) {
      continue;
    }
    ASSERT_DOUBLE_EQ(scratch_->optm1out_sub(7, i, lat0_), kUntouched)
        << "post_oplus 写了经度晕区列 @i=" << i;
  }
}

// calc_terms（oplus.F:1148-1161）的 Fe/Fn 是 duv 的场向拖曳，历史里没有对应
// 变量，只能靠这两条闭合式与一个「偶极子处为零」的结构断言来判。
TEST_F(OplusTest, CalcTermsFieldAlignedDragMatchesClosedForm) {
  const auto env = Env();
  FillAnalyticState();
  FillSources();
  // dipmag=0 → sin(I)=0 → Fa=0 → Fe=Fn=0；这是最便宜的方向检查（写成 cos
  // 而不是 sin 的话这里就非零了）。
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, 0.0);
  FillSubStepState(200.0, 1.0e5);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
  SmoothOplus(env, scratch_.get());
  IterateOplus(env, *magnetic_, *state_, scratch_.get());
  CalcTerms(env, *magnetic_, scratch_.get(), state_.get());
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        ASSERT_DOUBLE_EQ(state_->fe(k, i, j), 0.0) << "@k=" << k;
        ASSERT_DOUBLE_EQ(state_->fn(k, i, j), 0.0) << "@k=" << k;
      }
    }
  }

  // 磁倾角 30°：Fa 的闭合式独立写一遍，Fe/Fn 分别是它乘 cos(I) 之后的
  // sndec/csdec 投影——两个投影对调的话，0.6 与 0.8 会立刻暴露。
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);
  CalcTerms(env, *magnetic_, scratch_.get(), state_.get());
  const double dip = kDipDeg * M_PI / 180.0;
  for (int k = 1; k <= nlev_; ++k) {
    const double xnmbar = kXnmbar * (1.0 + 0.001 * k);
    const double fa = 353.0 * kBoltz * scratch_->diffj(k, probe_i_, probe_j_) *
                      std::sin(dip) / (367.0 * kMp * xnmbar);
    ASSERT_NEAR(state_->fe(k, probe_i_, probe_j_), fa * std::cos(dip) * kSndec,
                1.0e-12 * std::abs(fa * std::cos(dip) * kSndec))
        << "@k=" << k;
    ASSERT_NEAR(state_->fn(k, probe_i_, probe_j_), fa * std::cos(dip) * kCsdec,
                1.0e-12 * std::abs(fa * std::cos(dip) * kCsdec))
        << "@k=" << k;
  }
}

// 一次物理步的十个子步：系数在子循环之外算一次（oplus.F:17-20 的那次重写），
// 而 dtx2inv 与 shapiro 都按子步数改尺度。这条用例判的是「循环里少了/多了一
// 次拷贝」这类结构错误：op 的 itc 层含晕区都要写、顶层外推、周期列、以及
// 子步数从 1 改成 2 时结果必须变。
TEST_F(OplusTest, AdvanceWritesBothTimeLevelsIncludingHaloColumns) {
  const auto env = Env();
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);
  // op/op_nm 的 itp 层给一个非零廓线（入口拷贝就是读它），itc 层先填哨兵：
  // 出口那次拷贝（oplus.F:159-166）连晕区一起写，所以整块都不该留下哨兵。
  for (int t = 0; t < 2; ++t) {
    const double fill = t == state_->itp ? 1.0 : 0.0;
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          state_->op(k, i, j, t) =
              fill * (1.0e5 + 200.0 * k) + (1.0 - fill) * kUntouched;
          state_->op_nm(k, i, j, t) =
              fill * (0.5e5 + 100.0 * k) + (1.0 - fill) * kUntouched;
        }
      }
    }
  }
  const tiegcm::GlobalRingFilter no_filter = [](tiegcm::Field<3>*, int,
                                                tiegcm::RingFilterKind) {};
  AdvanceOplus(env, *magnetic_, no_filter, *work_, scratch_.get(),
               state_.get());

  // 顶层外推 + 周期列，直接在 State 的 itc 层上看。
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = solve_first_; i <= solve_last_; ++i) {
      ASSERT_DOUBLE_EQ(state_->op(nlev_, i, j, state_->itc),
                       2.0 * state_->op(nlev_ - 1, i, j, state_->itc) -
                           state_->op(nlev_ - 2, i, j, state_->itc))
          << "@(i,j)=" << i << ',' << j;
    }
    if (size_ == 1) {
      ASSERT_DOUBLE_EQ(state_->op(10, 1, j, state_->itc),
                       state_->op(10, inner_first_, j, state_->itc));
      ASSERT_DOUBLE_EQ(state_->op(10, nlonp4_, j, state_->itc),
                       state_->op(10, 4, j, state_->itc));
    }
  }
  // 出口那次拷贝覆盖整个带晕区的范围：每一列每一行都不该还是哨兵。
  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        ASSERT_NE(state_->op(k, i, j, state_->itc), kUntouched)
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
        ASSERT_NE(state_->op_nm(k, i, j, state_->itc), kUntouched)
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }
  // op_nm 的 itc 层是时间平滑的结果，与 op 不同，也不该等于输入。
  EXPECT_NE(state_->op_nm(10, probe_i_, probe_j_, state_->itc),
            0.5e5 + 100.0 * 10);
}

// 子步数确实改尺度：nstep_sub=1 与 =2 的解必须不同（q_coeff 里的 dtx2inv·nstep
// 与 shapiro/nstep 同时变），而同一个 nstep_sub 两次跑必须逐位相同（工作区没有
// 跨调用累积的状态）。fe 跟着一起判：calc_terms 只在**最后**一个子步算一次
// （oplus.F:108-114），搬到第一个子步去的话它读的就是入口拷贝那份 op_sub，
// nstep_sub=2 与 =1 的 fe 会变成同一个数。
TEST_F(OplusTest, SubStepCountChangesTheSolutionAndIsRepeatable) {
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);
  for (int t = 0; t < 2; ++t) {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          state_->op(k, i, j, t) = 1.0e5 + 200.0 * k;
          state_->op_nm(k, i, j, t) = 0.5e5 + 100.0 * k;
        }
      }
    }
  }
  const tiegcm::GlobalRingFilter no_filter = [](tiegcm::Field<3>*, int,
                                                tiegcm::RingFilterKind) {};
  const auto once = [&](const int sub) {
    AdvanceOplus(Env(sub), *magnetic_, no_filter, *work_, scratch_.get(),
                 state_.get());
    return std::pair(state_->op(20, probe_i_, probe_j_, state_->itc),
                     state_->fe(10, probe_i_, probe_j_));
  };
  const auto [one, one_fe] = once(1);
  const auto [twice, twice_fe] = once(2);
  EXPECT_NE(one, twice) << "子步数改到 2 之后解没变——子步的 Δt 没起作用";
  EXPECT_NE(one_fe, twice_fe) << "fe 不随子步数变——calc_terms 不在最后一个子步";
  const auto [again, again_fe] = once(1);
  EXPECT_DOUBLE_EQ(again, one)
      << "同一份子步数两次结果不同：工作区里有跨调用状态";
  EXPECT_DOUBLE_EQ(again_fe, one_fe)
      << "同一份子步数两次 fe 不同：工作区里有跨调用状态";
}

// np=1 与 np=16 的对照（WP3-4a 的并行门禁）。上面那些用例判的都是单个子程序在
// 整球 np=1 下的解析闭式；oplus 的循环跨 i±1/i±2 与 lat±1/lat±2，系数又取自邻居
// 列，分解错了不会把整根柱子挪走，只会让本任务边缘的那几列变——而那几列在
// np>1 时属于邻居任务，本地逐点断言无从下手。这里改成对全局内部格点求和再
// Allreduce：np=1 把结果写进 scratch 当参考，np=16 读回来比（ctest 的 fixture
// 依赖保证串行那一轮先跑完）。
//
// 位形故意不像其它用例那样横向均匀：磁场的六个数随 i 与 j 都变，dvb、divbz、
// Bdotdh 那三处跨列跨行的差分才不会被均匀场抹平，Σi·op 那条加权和也才有意义。
// bz 全程为正——生产里靠 magdyn 的 dipmin 钳制（magfield.F:138-141），手工填就
// 得自己保证，否则 djbz 是除零。
//
// 求和窗口砍到 3..nlonp4-2：周期列 1,2,nlonp4-1,nlonp4 由 mp_periodic_f3d 抄
// 自内部列，np=1 与 np=16 的任务归属不一样，计进来会重复或漏掉（与
// test_temperature 的全局归约同一取舍）。
TEST_F(OplusTest, GlobalSumsMatchTheSerialRun) {
  FillAnalyticState(1.0e11);
  FillSources();
  for (int j = -1; j <= grid_.Nlat() + 2; ++j) {
    for (int i = 1; i <= nlonp4_; ++i) {
      magnetic_->bx(i, j) = kBx + 0.25 * i + 0.05 * j;
      magnetic_->by(i, j) = kBy + 0.20 * i - 0.10 * j;
      magnetic_->bz(i, j) = kBz + 0.010 * i + 0.004 * j;
      magnetic_->bmod2(i, j) = kBmod2 + 0.002 * i;
      if (j >= 1 && j <= grid_.Nlat()) {
        magnetic_->rlatm(i, j) = kRlatmDeg * M_PI / 180.0 + 0.01 * j;
        magnetic_->dipmag(i, j) = kDipDeg * M_PI / 180.0 + 0.01 * i;
        magnetic_->sndec(i, j) = kSndec + 0.001 * i;
        magnetic_->csdec(i, j) = kCsdec - 0.001 * i;
      }
    }
  }
  // 上一个时间层的 O+ 也要有横向依赖：diffj 取自 op_sub（ oplus.F:795-801），
  // 而 op_sub 的入口拷贝就是这里（oplus.F:90-97）。全 0 的话第一个子步的
  // fe/fn 就是 0，归约里那两行会退化成盲的。
  for (int t = 0; t < 2; ++t) {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          state_->op(k, i, j, t) = 1.0e5 + 200.0 * k + 50.0 * i + 30.0 * j;
          state_->op_nm(k, i, j, t) = 0.5e5 + 100.0 * k + 25.0 * i + 15.0 * j;
        }
      }
    }
  }
  // 天顶角放在 80..100 那条余弦过渡的正中：opflux 因此只有 1e-7 量级而不是昼侧
  // 的 2e8。粗网格上 2e8 的通量会把上边界右端项撑到 op 每步翻几十倍（十个子步
  // 之后全局和到 1e87），那样归约比的是「两次分解的溢出竞赛」；这里要的是量级
  // 正常、又能把三对角的解与两条边界折叠都跑满的位形。
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      work_->chi(i, j) = 90.0 * constants_->Dtr();
    }
  }
  const tiegcm::GlobalRingFilter no_filter = [](tiegcm::Field<3>*, int,
                                                tiegcm::RingFilterKind) {};
  // 十个子步：生产里 nstep_sub 就是 dt/dt_ionos（driver 配的默认 10），只有最后
  // 一个子步才算 calc_terms，所以用 1 跑就等于没跑过 Fe/Fn 那条路径。
  AdvanceOplus(Env(10), *magnetic_, no_filter, *work_, scratch_.get(),
               state_.get());

  const int i_first = std::max(lon0_, 3);
  const int i_last = std::min(lon1_, nlonp4_ - 2);
  const int j_first = std::max(lat0_, 1);
  const int j_last = std::min(lat1_, grid_.Nlat());
  ASSERT_GT(i_last, i_first) << "本任务的内部经度被周期列吃光了";
  ASSERT_GT(j_last, j_first);

  // 「求和对横向均匀是盲的」那道自检：同一根柱子里必须有两个经度列的解不同，
  // 否则下面那七个数退化成一个常数乘格点数，什么也抓不住。
  double min_op = 0.0, max_op = 0.0;
  for (int i = i_first; i <= i_last; ++i) {
    const double v = state_->op(10, i, j_first, state_->itc);
    if (i == i_first || v < min_op) {
      min_op = v;
    }
    if (i == i_first || v > max_op) {
      max_op = v;
    }
  }
  ASSERT_GT(max_op, min_op) << "这个分解下经度方向没有差别，归约是盲的";

  // op、op_nm、xiop2p、xiop2d、fe、fn，再加一条按经度加权的 Σi·op。
  constexpr int kCount = 7;
  constexpr const char* kNames[kCount] = {"op", "op_nm", "xiop2p", "xiop2d",
                                          "fe", "fn",    "i*op"};
  double local[kCount] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int j = j_first; j <= j_last; ++j) {
    for (int i = i_first; i <= i_last; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        const double op = state_->op(k, i, j, state_->itc);
        local[0] += op;
        local[1] += state_->op_nm(k, i, j, state_->itc);
        local[2] += state_->xiop2p(k, i, j);
        local[3] += state_->xiop2d(k, i, j);
        local[4] += state_->fe(k, i, j);
        local[5] += state_->fn(k, i, j);
        local[6] += i * op;
      }
    }
  }
  ASSERT_TRUE(std::isfinite(local[0]) && std::isfinite(local[4]))
      << "解里有非有限值：np=" << size_;
  // fe/fn 也必须是活的：它们只由最后一个子步的 calc_terms 写，少跑那一步就整片
  // 是 0，而 0 的全局和与 np=1 永远「一致」。
  ASSERT_NE(local[4], 0.0)
      << "fe 整片为 0：diffj 或 calc_terms 没接上，归约是空的";
  ASSERT_NE(local[5], 0.0)
      << "fn 整片为 0：diffj 或 calc_terms 没接上，归约是空的";

  double reduced[kCount] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  ASSERT_EQ(MPI_Allreduce(local, reduced, kCount, MPI_DOUBLE, MPI_SUM,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);

  const std::filesystem::path reference =
      tiegcm::testing::ScratchDir() / "oplus_np_reduction.txt";
  if (size_ == 1) {
    std::ofstream out(reference);
    ASSERT_TRUE(static_cast<bool>(out)) << "写不了 " << reference.string();
    out.precision(17);
    for (const double value : reduced) {
      out << value << "\n";
    }
    return;
  }
  ASSERT_TRUE(std::filesystem::exists(reference))
      << "缺 np=1 参考 " << reference.string()
      << "；先跑 OplusTest.GlobalSumsMatchTheSerialRun（np=1 那一档）";
  std::ifstream in(reference);
  double expected[kCount] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int n = 0; n < kCount; ++n) {
    in >> expected[n];
  }
  ASSERT_TRUE(static_cast<bool>(in)) << "读不了 " << reference.string();
  for (int n = 0; n < kCount; ++n) {
    const double scale =
        std::abs(expected[n]) > 1.0 ? std::abs(expected[n]) : 1.0;
    // 1e-11：两次分解之间只有求和次序与晕区交换的差别。实测 np=16 对 np=1
    // 的最大相对偏差是 5.2e-14（xiop2p 那条，求和里有对消），留一个量级的余量；
    // 而任何真实的接线错误都要把某一列换到别处去，量级在 1e-2 以上。
    EXPECT_NEAR(reduced[n], expected[n], 1.0e-12 * scale)
        << kNames[n] << " 的全局和与 np=1 不一致：分解或晕区/周期列交换有偏差";
  }
}

}  // namespace
