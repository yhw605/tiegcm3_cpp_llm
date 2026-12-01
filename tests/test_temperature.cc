// 中性温度：手造气柱三对角（对拍独立 Thomas 解）、焦耳公式手造列、advecv 的
// 双时间层手造列、源场一整步。
// 源场一步依赖 config.json 与源历史，缺数据时跳过；源场一步在任意进程数下跑，
// np=1 写全局归约参考、np>1 与它比。同一份源场一步也用来检验 AdvanceDynamics
// 这个编排入口与直接调温度步+风步逐位一致。
#include <gtest/gtest.h>
#include <mpi.h>
#include <netcdf.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "advec.h"
#include "comp_ar.h"
#include "comp_n2d.h"
#include "comp_n4s.h"
#include "comp_no.h"
#include "comp_o2o.h"
#include "constants.h"
#include "diag_halo.h"
#include "dynamics_step.h"
#include "elden.h"
#include "field.h"
#include "global_filter.h"
#include "grid.h"
#include "halo.h"
#include "input.h"
#include "ion_drag.h"
#include "mag_setup.h"
#include "major_species.h"
#include "neutral_step.h"
#include "qjion.h"
#include "qjnno.h"
#include "qjoule.h"
#include "settei.h"
#include "source.h"
#include "state.h"
#include "temperature.h"
#include "temperature_step.h"
#include "test_data.h"
#include "tridiagonal.h"
#include "wind.h"
#include "workspace.h"

namespace {

using tiegcm::testing::ConfigAvailable;
using tiegcm::testing::ConfigPath;
using tiegcm::testing::Decompose;
using tiegcm::testing::InputReady;
using tiegcm::testing::LoadTestInput;
using tiegcm::testing::NetcdfFile;
using tiegcm::testing::ReadDoubleVariable;
using tiegcm::testing::ScratchDir;

// np=1 的绝对门禁。scratch 里的参考文件每次都由 np=1 自己重写，所以它只抓得住
// 「并行不一致」这一类错误；物理侧的漂移（少了一项加热、换了一个 w 的来源）它
// 看不见——WP2 把 `filter_tn` 插进 dt、并把 dt/duv 的 w 换成 swdot 的结果之后，
// TN 全局和从 327424825.209892 变成下面的数，而当时 ctest 仍然全绿。
// 这五个常量是 2026-10-15（WP3-4b 之后）的一次**故意**基线。改它们必须是显式
// 动作，并写进 20 号文档对应的交付记录里。WP3-4b 把 qjion/qjoule_ti/settei 接进
// 动力学步，风场的四个数（UN/VN 的绝对和与经度加权和）又动了一次：qjion
// （qjion.F:125/132/133）把离子化学加热 qphoto+qic **累加**进 work->qtotal，而
// dt 消费的就是这份累加完的 qtotal（temperature.cc:130），于是 TN 的 itc 层第一次
// 带上离子加热——单步对拍里 TN 的最大相对偏差从 2.980e-3（k=56,i=52,j=2）降到
// 9.108e-4（k=40,i=61,j=70），峰点都挪了。duv 的 PressureGradient 读的正是 TN 的
// itc 层（wind.cc:103 的 tn_upd），TN 一动风就跟着动：UN
// 118138015.45295483→118137923.45112231（-7.8e-7）、VN
// 54869420.950145222→54869337.674827419（-1.5e-6），加权和
// -42957702965.744164→-42958137178.437721、3248558592.3017263→
// 3248555593.3120842。再往前，WP3-4a 把 oplus 接进动力学步也动过这四个数：oplus
// 的场向拖曳 fe/fn（duv.F:168-175 的另两项）从 nullptr 变成真值；WP3-3 则是 elden
// 补齐 lamdas 的三种次要离子、源历史里的六个下边界面第一次真的被读进来（此前
// tlbc/ulbc/vlbc/*_nm 一直是 0，duv.F:231 的最低层界面温度也就一直是 0）。
//
// OMEGA 的两个数（绝对和与加权和）在 WP3-3/4a/4b 三次里都一位不动：swdot 在
// Prepare 里就跑完了，排在 qjion 之前，而 omega 不读 TN 的 itc 层，所以上游那几处
// 改动都碰不到它。TN/HDT 的两个数同样不动——但理由和 OMEGA 不同：它们的门禁在
// AdvancesOneStepWithPhysicalRanges 里，那条走的是 AdvanceNeutralTemperature
// （只有 Prepare+dt 的温度步，**不含** qjion），量的是「纯温度步」的指纹；带离子
// 加热的那份 TN 只在 DynamicsEntry 的完整编排路径里出现，而那条门禁判的是风、不
// 判 TN 的和。qinite 的 qtef 仍然只喂 settei 与 comp_n2d/comp_n4s，不进 dt。
// 2026-10-18 第四次重记：advecv 的 omega 从 itp 改回 itc（advec.F:134，20 号
// §6.30）。dt.F:111 传给 advecv 的被平流 TN 是 itp，但 advecv 内部的 w 读的是
// fields_module 的 itc；C++ 此前让两者共用一个层号。修复后单步 TN 和与 i*TN 都
// 动了（相对 1.3e-9 / 1.6e-8），hdt 两条一位未动——hdt 的装配不读 omega。风场
// 随之变化，因为 PressureGradient 读的正是新的 TN(itc)；四条旧值见下面那段。
constexpr double kReferenceTnSum = 327424832.26540929;
constexpr double kReferenceHdtSum = -5743895.4236572273;
// 下面四条风场的数于 2026-10-16 重记：那天把 qjoule_tn（dynamics.F:815）接进
// AdvanceDynamics，dt 第一次拿到中性焦耳加热，TN(itc) 随之变，而 PressureGradient
// 读的正是 TN 的 itc 层（dynamics/wind.cc:103）。重记前先确认风与 Fortran 的一致
// 性没退：单步对拍里 UN 仍是 1.484e4 cm/s、VN 仍是 9.931e1，与上一轮同量级。
// 同一天的 WP4-4（qjnno + comp_ar/minor_ar）第二次动这四条。归因是把两条调用
// 同时在编排路径与直接路径里关掉重跑一遍：四条和**逐位回到上一轮的那四个数**，
// 所以差额全数来自 qjnno（它往 qtotal 上累加，dt 于是拿到新的 TN(itc)），而
// minor_ar 一步之内对风的影响正好是零——argon 既不在 mbar/barm 里，也没有别的
// 消费者。UN 118137911.6204198→118137895.91873662（相对 1.3e-7）、VN
// 54869398.12932194→54869350.94570209（3.9e-7）、i*UN -4.2957967e10→
// -4.2958247e10（6.5e-6）、i*VN 3248558527.964548→3248556062.936909（7.6e-7）。
// 2026-10-18 第三次重记：glp 的周期覆盖补上之后（duv.F:647-649，20 号 §6.28），
// 首尾四个经度列的风从「读 tn_upd 旧周期列」改成正确的内部副本，四条和随之
// 变化：UN 118137895.91873662→118128177.46527261（8.2e-5）、VN
// 54869350.94570209→54869649.24331772（5.4e-6）、i*UN -4.2958247e10→
// -4.4259298e10（3.0%）、i*VN 3248556062.936909→3246810194.681637（5.4e-4）。
// 归因是直接路径与编排路径的逐位断言在同步了同一个周期回调之后重新通过，
// 且 TN/HDT/OMEGA 三条一位未动——变化的只有风，边界列的权在 i* 两条上被放大。
// 2026-10-18 第四次重记（advecv 的时间层修复，20 号 §6.30）：UN
// 118128177.46527261→118128177.48566662（1.7e-10）、VN
// 54869649.243317723→54869649.328609854（1.6e-9）、i*UN
// -44259298384.202332→-44259298046.935219（7.6e-9）、i*VN
// 3246810194.6816368→3246810198.0099154（1.0e-9）。|OMEGA| 两条一位未动：
// swdot 在 dt 之前就跑完了，本步的 omega 与 TN 的时间层无关。
constexpr double kReferenceUnSum = 118128177.48566662;
constexpr double kReferenceVnSum = 54869649.328609854;
constexpr double kReferenceOmegaAbsSum = 4.9252722381161558;
// 经度加权的五条实测值（风的那两条于 2026-10-16 随 qjoule_tn 重记）。它们才是
// 抓得住环滤波的指纹：把 dt 的 tn_filter 换成空回调，上面的普通和一位都不动
// （环滤波保留纬向平均），但 i*TN 会跳到另一个数。i*UN/i*VN 两条同上随 WP4-4
// 重记，TN/HDT/OMEGA 三条一位未动。
// 2026-10-18 第四次重记（同上，advecv 时间层）：i*TN
// 24151309724.708023→24151309339.006485（1.6e-8）、i*hdt 与 i*|OMEGA| 不动；
// i*UN/i*VN 的旧值见上面风场那段。
constexpr double kReferenceTnWeightedSum = 24151309339.006485;
constexpr double kReferenceHdtWeightedSum = -967633809.66068959;
constexpr double kReferenceUnWeightedSum = -44259298046.935219;
constexpr double kReferenceVnWeightedSum = 3246810198.0099154;
constexpr double kReferenceOmegaAbsWeightedSum = 357.05080284184027;

// 1e-12 的相对界：求和次序在 np=1 下是确定的，同一份代码重跑逐位相同；而任何
// 真实的物理增减都在 1e-8 量级以上（WP2 那次是 2e-8），两者相差四个数量级。
void ExpectMatchesAbsoluteBaseline(double value, double reference,
                                   const char* name) {
  const double scale = std::abs(reference) > 1.0 ? std::abs(reference) : 1.0;
  EXPECT_NEAR(value, reference, 1.0e-12 * scale)
      << name
      << " 的全局和与基线不符：这一步改了物理，或者改了指数的来源。"
         "若确实是故意的，重新基线并写进 20 号文档";
}

int Slot(int k, int i, int lev0, int nlev, int lon0) {
  return (k - lev0) + nlev * (i - lon0);
}

// 含晕区的整块逐位比对。NaN 与自己也不相等，所以「无 NaN」由这条一并兜住。
void ExpectBitwiseEqual(const char* name, const tiegcm::Field<3>& reference,
                        const tiegcm::Field<3>& actual) {
  ASSERT_EQ(reference.Origin(), actual.Origin()) << name << " 原点不同";
  ASSERT_EQ(reference.Extent(), actual.Extent()) << name << " 范围不同";
  const std::array<int, 3> first = reference.Origin();
  const std::array<std::size_t, 3> extent = reference.Extent();
  for (std::size_t j = 0; j < extent[2]; ++j) {
    for (std::size_t i = 0; i < extent[1]; ++i) {
      for (std::size_t k = 0; k < extent[0]; ++k) {
        const int kk = first[0] + static_cast<int>(k);
        const int ii = first[1] + static_cast<int>(i);
        const int jj = first[2] + static_cast<int>(j);
        ASSERT_EQ(reference(kk, ii, jj), actual(kk, ii, jj))
            << name << " 在 (k,i,j)=(" << kk << ',' << ii << ',' << jj
            << ") 不逐位一致";
      }
    }
  }
}

void ExpectBitwiseEqual(const char* name, const tiegcm::Field<4>& reference,
                        const tiegcm::Field<4>& actual) {
  ASSERT_EQ(reference.Origin(), actual.Origin()) << name << " 原点不同";
  ASSERT_EQ(reference.Extent(), actual.Extent()) << name << " 范围不同";
  const std::array<int, 4> first = reference.Origin();
  const std::array<std::size_t, 4> extent = reference.Extent();
  for (std::size_t t = 0; t < extent[3]; ++t) {
    for (std::size_t j = 0; j < extent[2]; ++j) {
      for (std::size_t i = 0; i < extent[1]; ++i) {
        for (std::size_t k = 0; k < extent[0]; ++k) {
          const int kk = first[0] + static_cast<int>(k);
          const int ii = first[1] + static_cast<int>(i);
          const int jj = first[2] + static_cast<int>(j);
          const int tt = first[3] + static_cast<int>(t);
          ASSERT_EQ(reference(kk, ii, jj, tt), actual(kk, ii, jj, tt))
              << name << " 在 (k,i,j,t)=(" << kk << ',' << ii << ',' << jj
              << ',' << tt << ") 不逐位相同";
        }
      }
    }
  }
}

// 手造 5 层气柱：SolveTridiagonal 与独立 Thomas 回代都应恢复已知温度。
TEST(NeutralConduction, SolvesHandColumnAndMatchesIndependentThomas) {
  constexpr int kLev0 = 1;
  constexpr int kLev1 = 6;
  constexpr int kLon = 3;
  constexpr int kNlev = 6;
  const double truth[] = {0, 200, 210, 230, 260, 300};
  std::vector<double> a(kNlev), b(kNlev), c(kNlev), f(kNlev), solved(kNlev);
  for (int k = 1; k <= 4; ++k) {
    const int slot = Slot(k, kLon, kLev0, kNlev, kLon);
    a[slot] = k == 1 ? 0.0 : 2.0;
    b[slot] = k == 1 ? -6.0 : -4.0;
    c[slot] = 2.0;
  }
  const int top = Slot(5, kLon, kLev0, kNlev, kLon);
  a[top] = 2;
  b[top] = -2;
  c[top] = 0;
  for (int k = 1; k <= 5; ++k) {
    const int slot = Slot(k, kLon, kLev0, kNlev, kLon);
    double value = b[slot] * truth[k];
    if (k > 1) value += a[slot] * truth[k - 1];
    if (k < 5) value += c[slot] * truth[k + 1];
    f[slot] = value;
  }

  std::vector<double> independent(5);
  {
    std::vector<double> cprime(5), dprime(5);
    cprime[0] = c[0] / b[0];
    dprime[0] = f[0] / b[0];
    for (int k = 1; k < 5; ++k) {
      const double denom = b[k] - a[k] * cprime[k - 1];
      cprime[k] = c[k] / denom;
      dprime[k] = (f[k] - a[k] * dprime[k - 1]) / denom;
    }
    independent[4] = dprime[4];
    for (int k = 3; k >= 0; --k) {
      independent[k] = dprime[k] - cprime[k] * independent[k + 1];
    }
  }

  tiegcm::SolveTridiagonal(a, b, c, f, solved, kLev0, kLev1, kLev0, 5, kLon,
                           kLon, 10);
  for (int k = 1; k <= 5; ++k) {
    EXPECT_NEAR(solved[k - 1], truth[k], 1.0e-8)
        << "SolveTridiagonal 在 k=" << k << " 与已知温度不一致";
    EXPECT_NEAR(independent[k - 1], truth[k], 1.0e-8)
        << "独立 Thomas 回代在 k=" << k << " 与已知温度不一致";
  }
}

// 焦耳加热手造列：内部层应为 1.5，顶层不写。
TEST(NeutralJoule, HandColumnHeatingIsExpected) {
  constexpr int kLev0 = 1;
  constexpr int kLev1 = 3;
  const std::array<int, 3> first = {kLev0, 1, 1};
  const std::array<int, 3> last = {kLev1, 1, 1};
  tiegcm::Field<3> un(first, last), vn(first, last), omega(first, last);
  tiegcm::Field<3> ui(first, last), vi(first, last), wi(first, last);
  tiegcm::Field<3> lam1(first, last), scht(first, last), qji(first, last);
  for (int k = kLev0; k <= kLev1; ++k) {
    ui(k, 1, 1) = 100.0;
    lam1(k, 1, 1) = 1.0e-4;
    scht(k, 1, 1) = 1.0e6;
  }
  tiegcm::JouleHeating(un, vn, omega, ui, vi, wi, lam1, scht, kLev0, kLev1, 1,
                       1, 1, 1.5, &qji);

  const double expected = 1.5;
  for (int k = kLev0; k <= kLev1 - 1; ++k) {
    EXPECT_NEAR(qji(k, 1, 1), expected, 1.0e-12)
        << "焦耳加热手造气柱不是 1.5 @k=" << k;
  }
  EXPECT_DOUBLE_EQ(qji(kLev1, 1, 1), 0.0) << "焦耳加热不该写顶层";
}

// advecv 的两个输入来自不同时间层：dt.F:111 传进来的被平流温度是
// tn(:,:,lat,itp)，而 advecv.F:134/156/166 读的垂直速度是 fields_module 的
// w(...,itc)——本步 swdot 刚写好的那一层。两者共用一个 time_level 时，极区
// 第 2 步起的风会从这一步开始偏离 Fortran（20 号 §6.30）。手造四个互不相同的
// tn/omega 时间层值，按 advecv 的公式逐项重算，并确认两个「用错时间层」的
// 候选都给出不同的数。
TEST(NeutralVerticalAdvection, SplitsAdvectedAndOmegaTimeLevels) {
  tiegcm::GridSpec spec;
  spec.dlat_deg = 5;
  spec.dlon_deg = 5;
  spec.dlev = 0.5;
  spec.zibot = -7;
  spec.zitop = 7;
  spec.nres_grid = 5;
  auto made = tiegcm::Grid::FromSpec(spec);
  ASSERT_TRUE(made.has_value()) << made.error();
  const tiegcm::Grid& grid = *made;
  const tiegcm::DerivedConstants constants(grid, 60, 0);

  // dt.F 的两个时间层：被平流的 TN 在 itp，omega 在 itc。两个层号故意与
  // State::itp/itc 的默认值一致，也让「写反了」这种错误无法靠巧合通过。
  constexpr int kAdvected = 0;
  constexpr int kOmega = 1;
  const int lev0 = 1;
  const int lev1 = grid.Nlevp1();
  const int nlev = lev1 - lev0 + 1;
  const int lon0 = 3;
  const int lon1 = grid.Nlon() + 2;
  const int lon_max = grid.Nlonp4();
  const int nlon = lon1 - lon0 + 1;
  const int lat = grid.Nlat() / 2;

  // 两个时间层的垂直梯度故意不同：只差一个层常数的话，内部层的差分会把
  // 「用 tn(itc)」这个错误完全抵消掉，探针就成了摆设。
  auto temperature = [](int k, int i, int level) {
    return (level == kAdvected ? 200.0 + 3.0 * k : 400.0 + 5.0 * k) + 0.02 * i;
  };
  auto vertical_velocity = [](int k, int i, int level) {
    return (level == kAdvected ? 1.0e-3 : -4.0e-3) *
           (1.5 + 0.25 * k + 1.0e-3 * i);
  };
  auto lower_boundary = [](int i) { return 170.0 + 0.5 * i; };

  tiegcm::State state(grid);
  for (int i = lon0; i <= lon1; ++i) {
    for (int k = lev0; k <= lev1 - 1; ++k) {
      for (const int level : {kAdvected, kOmega}) {
        state.tn(k, i, lat, level) = temperature(k, i, level);
        state.omega(k, i, lat, level) = vertical_velocity(k, i, level);
      }
    }
  }
  std::vector<double> boundary(static_cast<std::size_t>(nlon));
  for (int i = lon0; i <= lon1; ++i) {
    boundary[static_cast<std::size_t>(i - lon0)] = lower_boundary(i);
  }

  // 重算时被平流层与 omega 层各自作为参数，方便把两个错误候选也算出来。
  auto advecv = [&](int advected_level, int omega_level, double* out) {
    const double dsig = 0.5 / constants.Dz();
    for (int i = lon0; i <= lon1; ++i) {
      std::vector<double> column(static_cast<std::size_t>(nlev), 0.0);
      column[0] = (temperature(lev0, i, advected_level) - lower_boundary(i)) *
                  vertical_velocity(lev0, i, omega_level) * 2.0;
      for (int k = lev0 + 1; k <= lev1 - 1; ++k) {
        column[static_cast<std::size_t>(k - lev0)] =
            (temperature(k, i, advected_level) -
             temperature(k - 1, i, advected_level)) *
            vertical_velocity(k, i, omega_level);
      }
      for (int k = lev0; k <= lev1 - 1; ++k) {
        out[Slot(k, i, lev0, nlev, lon0)] =
            (column[static_cast<std::size_t>(k - lev0)] +
             column[static_cast<std::size_t>(k + 1 - lev0)]) *
            dsig;
      }
    }
  };

  std::vector<double> expected(static_cast<std::size_t>(nlev * nlon), 0.0);
  std::vector<double> wrong_omega(static_cast<std::size_t>(nlev * nlon), 0.0);
  std::vector<double> wrong_advected(static_cast<std::size_t>(nlev * nlon),
                                     0.0);
  advecv(kAdvected, kOmega, expected.data());
  advecv(kAdvected, kAdvected, wrong_omega.data());
  advecv(kOmega, kOmega, wrong_advected.data());

  constexpr double kPoison = -7.777e11;
  std::vector<double> actual(static_cast<std::size_t>(nlev * nlon), kPoison);
  tiegcm::VerticalAdvection(constants, state, kAdvected, kOmega, lev0, lev1,
                            lon0, lon1, lon_max, lat, boundary.data(),
                            actual.data());

  int checked = 0;
  int distinguished = 0;
  for (int i = lon0; i <= lon1; ++i) {
    for (int k = lev0; k <= lev1 - 1; ++k) {
      const int slot = Slot(k, i, lev0, nlev, lon0);
      EXPECT_DOUBLE_EQ(actual[static_cast<std::size_t>(slot)],
                       expected[static_cast<std::size_t>(slot)])
          << "advecv 没有按 tn(itp)/omega(itc) 取数 @k=" << k << " i=" << i;
      // 两个错误候选必须真的能在这个场上被区分开，否则上面的断言对
      // 「把 omega 换成 itp」或「把 tn 换成 itc」都是盲的。
      if (actual[static_cast<std::size_t>(slot)] !=
          wrong_omega[static_cast<std::size_t>(slot)]) {
        ++distinguished;
      }
      EXPECT_NE(actual[static_cast<std::size_t>(slot)],
                wrong_omega[static_cast<std::size_t>(slot)])
          << "用 omega(itp) 与正确结果相同，探针失效 @k=" << k << " i=" << i;
      EXPECT_NE(actual[static_cast<std::size_t>(slot)],
                wrong_advected[static_cast<std::size_t>(slot)])
          << "用 tn(itc) 与正确结果相同，探针失效 @k=" << k << " i=" << i;
      ++checked;
    }
  }
  EXPECT_GT(checked, 0);
  EXPECT_GT(distinguished, 0);
  // 顶层 k=lev1 不是 advecv 的输出，必须保持调用前的毒值。
  for (int i = lon0; i <= lon1; ++i) {
    EXPECT_EQ(actual[static_cast<std::size_t>(Slot(lev1, i, lev0, nlev, lon0))],
              kPoison)
        << "advecv 越界写了顶层 @i=" << i;
  }
}

// 源场一整步：读入 -> 装边界 -> 推进 -> 物理范围与加热昼/夜侧。
// 任意进程数下都跑：np=1 时把全局归约写成参考文件，np>1 时与它比。
// np=1 与 np=16 应当逐位一致（邻居在其内部算出的扩散系数，与本任务在重叠晕区
// 上算出来的是同一份数据），但浮点求和次序不同，所以按相对容差判。
class NeutralSourceStepTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
    size_ = size;
    if (!ConfigAvailable()) GTEST_SKIP() << "缺少 " << ConfigPath();
    auto loaded = LoadTestInput();
    ASSERT_TRUE(loaded.has_value()) << loaded.error();
    input_ = std::move(*loaded);
    if (!InputReady(input_)) {
      GTEST_SKIP() << "缺少源历史 " << input_.source.file.string();
    }

    auto decomposition = Decompose(size, rank_);
    ASSERT_TRUE(decomposition.has_value())
        << "进程数 " << size << " 拆不成接近正方形的分解";
    ntask_lon_ = decomposition->ntask_lon;
    ntask_lat_ = decomposition->ntask_lat;
    auto domain = tiegcm::Domain::Create(input_.grid, ntask_lon_, ntask_lat_,
                                         decomposition->rank_lon,
                                         decomposition->rank_lat);
    ASSERT_TRUE(domain.has_value()) << domain.error();
    domain_ = *domain;

    state_ = std::make_unique<tiegcm::State>(input_.grid, domain_->Lon0(),
                                             domain_->Lon1(), domain_->Lat0(),
                                             domain_->Lat1());
    work_ = std::make_unique<tiegcm::ThermalWorkspace>(
        input_.grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    auto read = tiegcm::ReadSource(
        input_.source.file, input_.source.start, input_.physics, input_.grid,
        *domain_, state_.get(),
        tiegcm::SourceBoundaries{&work_->tlbc, &work_->ulbc, &work_->vlbc,
                                 &work_->tlbc_nm, &work_->ulbc_nm,
                                 &work_->vlbc_nm});
    ASSERT_TRUE(read.has_value()) << read.error();
    // 这个 fixture 不跑 forcing 层的 tuvz_lbc，所以本步的新边界 t_lbc 先用源历史
    // 里的 tlbc 顶上。注意这只对 fixture 自洽有意义：Fortran 第一个时间步的
    // t_lbc 是 tuvz_lbc 按当前模型时间插值出来的，与上一时刻的 tlbc 并不相同。
    // 与 Fortran 逐场对拍的那条路（test_fortran_reference）走的是真的
    // ApplyLowerBoundary。
    SeedNewBoundary(work_.get());
  }

  void SeedNewBoundary(tiegcm::ThermalWorkspace* work) {
    for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
      for (int i = domain_->Lon0(); i <= domain_->Lon1(); ++i) {
        work->t_lbc(i, j) = work->tlbc(i, j);
      }
    }
  }

  int size_ = 1;
  int rank_ = 0;
  int ntask_lon_ = 1;
  int ntask_lat_ = 1;
  tiegcm::Input input_;
  std::optional<tiegcm::Domain> domain_;
  std::unique_ptr<tiegcm::State> state_;
  std::unique_ptr<tiegcm::ThermalWorkspace> work_;
};

// 推进中性温度一整步，检验位势递增、mbar/TN/qtotal 的物理范围与残差。
TEST_F(NeutralSourceStepTest, AdvancesOneStepWithPhysicalRanges) {
  const tiegcm::DerivedConstants constants(input_.grid, input_.step_seconds, 0);
  const double seconds = input_.source.start.hour * 3600.0 +
                         input_.source.start.minute * 60.0 +
                         input_.source.start.second;
  auto step = tiegcm::AdvanceNeutralTemperature(
      constants, input_.grid, *domain_, ntask_lon_, ntask_lat_,
      input_.calendar.start_year, input_.source.start.day, seconds,
      input_.forcing.f107, input_.forcing.f107a, state_.get(), work_.get(),
      nullptr, input_.duff);
  ASSERT_TRUE(step.has_value()) << step.error();
  EXPECT_LT(step->max_relative_residual, 1.0e-8)
      << "三对角相对残差 " << step->max_relative_residual;

  const tiegcm::Grid& grid = input_.grid;
  const int time_level = state_->itp;
  const int updated = state_->itc;
  // 整颗地球的内部经度是 3..nlon+2（跳过周期点）。本任务只拥有其中一段，
  // 取交集才不会读到别人的存储。
  const int lon0 = std::max(3, domain_->Lon0());
  const int lon1 = std::min(grid.Nlon() + 2, domain_->Lon1());
  ASSERT_LE(lon0, lon1);
  double mbar_min = 1.0e300, mbar_max = 0.0;
  double tn_min = 1.0e300, tn_max = 0.0;
  for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = 1; k <= grid.Nlev(); ++k) {
        ASSERT_TRUE(std::isfinite(state_->z(k, i, j, time_level)));
        ASSERT_TRUE(std::isfinite(work_->zg(k, i, j)));
        ASSERT_GT(state_->z(k + 1, i, j, time_level),
                  state_->z(k, i, j, time_level))
            << "位势没有随高度增加";
        ASSERT_GT(work_->zg(k + 1, i, j), work_->zg(k, i, j))
            << "zg 位势没有随高度增加";
        const double mass = state_->mbar(k, i, j, time_level);
        EXPECT_GE(mass, 4.0) << "mbar 低于氦";
        EXPECT_LE(mass, 32.0) << "mbar 高于分子氧";
        mbar_min = std::min(mbar_min, mass);
        mbar_max = std::max(mbar_max, mass);
        EXPECT_GT(state_->scht(k, i, j, time_level), 0);
        EXPECT_GT(work_->cp(k, i, j), 0);
        EXPECT_GT(work_->kt(k, i, j), 0);
        const double temperature = state_->tn(k, i, j, updated);
        ASSERT_TRUE(std::isfinite(temperature));
        EXPECT_GE(temperature, 100.0);
        EXPECT_LE(temperature, 5000.0)
            << "更新后的 TN 不在 100..5000 K @k=" << k;
        tn_min = std::min(tn_min, temperature);
        tn_max = std::max(tn_max, temperature);
      }
    }
  }
  double heat_min = 1.0e300, heat_max = 0.0;
  for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = 1; k <= grid.Nlevp1(); ++k) {
        const double heat = work_->qtotal(k, i, j);
        ASSERT_TRUE(std::isfinite(heat)) << "qtotal 不是有限数";
        heat_min = std::min(heat_min, heat);
        heat_max = std::max(heat_max, heat);
      }
    }
  }

  // 这几条是全球尺度的量程断言：np=1 时唯一的进程本来就看到整颗地球，np=16 时
  // 每个任务只看到一个经度扇区，直接按扇区判「昼侧和夜侧是否同时存在」必然失败。
  // 先跨进程归约，判据就和 np=1 完全等价。
  double global_min[3] = {mbar_min, tn_min, heat_min};
  double global_max[3] = {mbar_max, tn_max, heat_max};
  ASSERT_EQ(MPI_Allreduce(MPI_IN_PLACE, global_min, 3, MPI_DOUBLE, MPI_MIN,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  ASSERT_EQ(MPI_Allreduce(MPI_IN_PLACE, global_max, 3, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  const double mbar_global_min = global_min[0];
  const double tn_global_min = global_min[1];
  const double heat_global_min = global_min[2];
  const double mbar_global_max = global_max[0];
  const double tn_global_max = global_max[1];
  const double heat_global_max = global_max[2];

  EXPECT_LE(mbar_global_min, 16.0) << "mbar 未覆盖原子氧";
  EXPECT_GE(mbar_global_max, 28.0) << "mbar 未覆盖分子氮";
  EXPECT_LT(tn_global_min, tn_global_max);
  EXPECT_GT(heat_global_max, 0.0);
  EXPECT_LT(heat_global_min, heat_global_max * 1.0e-4)
      << "太阳加热没有同时出现昼侧和夜侧";

  // 全局归约：本进程只对自己那块内部格点求和，Allreduce 后即整颗地球的量。
  // 经度取 3..nlon+2 以避开周期点重复计数，纬度 1..nlat 天然不重叠。
  // np=1 与 np=16 理论上逐位一致（邻居在其内部算出的扩散系数，与本任务在重叠
  // 晕区上算出来的是同一份数据），但求和次序不同，所以按相对容差判。
  //
  // 除了普通和还归约一条按经度加权的 Σi·f，这不是冗余：环滤波**逐纬保留纬向
  // 平均**（到 1e-13），所以普通和对「极区滤波没跑」完全盲——本轮实测把 dt 的
  // tn_filter 换成空回调，TN 与 hdt 的全局和一位都没变。加权和打破经度对称，
  // 抓得住这一类。
  double tn_sum = 0.0;
  double hdt_sum = 0.0;
  double tn_weighted = 0.0;
  double hdt_weighted = 0.0;
  for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = 1; k <= grid.Nlev(); ++k) {
        const double tn = state_->tn(k, i, j, updated);
        const double hdt = work_->hdt(k, i, j);
        tn_sum += tn;
        hdt_sum += hdt;
        tn_weighted += i * tn;
        hdt_weighted += i * hdt;
      }
    }
  }
  constexpr const char* kStepNames[4] = {"TN", "hdt", "i*TN", "i*hdt"};
  const double local[4] = {tn_sum, hdt_sum, tn_weighted, hdt_weighted};
  double reduced[4] = {0.0, 0.0, 0.0, 0.0};
  ASSERT_EQ(
      MPI_Allreduce(local, reduced, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD),
      MPI_SUCCESS);

  const std::filesystem::path reference =
      ScratchDir() / "oneday_step_reduction.txt";
  if (size_ == 1) {
    const double baseline[4] = {kReferenceTnSum, kReferenceHdtSum,
                                kReferenceTnWeightedSum,
                                kReferenceHdtWeightedSum};
    for (int n = 0; n < 4; ++n) {
      ExpectMatchesAbsoluteBaseline(reduced[n], baseline[n], kStepNames[n]);
    }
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
      << "；先跑 NeutralSourceStepTest.AdvancesOneStepWithPhysicalRanges";
  std::ifstream in(reference);
  double expected[4] = {0.0, 0.0, 0.0, 0.0};
  for (int n = 0; n < 4; ++n) {
    in >> expected[n];
  }
  ASSERT_TRUE(static_cast<bool>(in)) << "读不了 " << reference.string();
  for (int n = 0; n < 4; ++n) {
    const double scale =
        std::abs(expected[n]) > 1.0 ? std::abs(expected[n]) : 1.0;
    EXPECT_NEAR(reduced[n], expected[n], 1.0e-10 * scale)
        << kStepNames[n] << " 的全局和与 np=1 不一致：分解或诊断晕区交换有偏差";
  }
}

// filter_tn（dt.F:389）夹在 dt 的第二次与第三次纬度扫描之间，与 filter_uv 是同
// 一段代码。这条用一个会记录调用的回调验证 AdvanceTemperature 真的把它接上了：
// order=3、线性重构、层覆盖到 nlevp1、经度是整圈；再看 nlat_filter 圈内 tn 与
// tn_nm 因滤波而变、圈外逐位不变。回调里跑的是真正的环滤波，np=16 下含 MPI
// 通信，所以这个测试必须带 MPI_NP。
TEST_F(NeutralSourceStepTest, TemperatureFiltersUpdatedTnInsidePolarBand) {
  const tiegcm::Grid& grid = input_.grid;
  const tiegcm::DerivedConstants constants(grid, input_.step_seconds, 0);
  const double seconds = input_.source.start.hour * 3600.0 +
                         input_.source.start.minute * 60.0 +
                         input_.source.start.second;
  // 先整步跑一次，把 work 的 cp/kt/km/qtotal/hdt/cool_* 填好。跑完 tlbc 已经
  // 等于 t_lbc，StoreTemperatureBoundary 再转也不会变，所以随后两次直接调
  // AdvanceTemperature 的输入完全相同，差别只可能来自那个回调。
  auto primed = tiegcm::AdvanceNeutralTemperature(
      constants, grid, *domain_, ntask_lon_, ntask_lat_,
      input_.calendar.start_year, input_.source.start.day, seconds,
      input_.forcing.f107, input_.forcing.f107a, state_.get(), work_.get(),
      nullptr, input_.duff);
  ASSERT_TRUE(primed.has_value()) << primed.error();

  const int lon0 = domain_->Lon0();
  const int lon1 = domain_->Lon1();
  const int lat0 = domain_->Lat0();
  const int lat1 = domain_->Lat1();
  const int lev1 = grid.Nlevp1();
  auto run = [&](const tiegcm::GlobalRingFilter& filter) {
    const double residual = tiegcm::AdvanceTemperature(
        constants, *state_, state_->itp, state_->itc, 1, lev1, lon0, lon1, lat0,
        lat1, grid.Nlonp4(), input_.source.start.day, work_.get(), state_.get(),
        filter);
    EXPECT_LT(residual, 1.0e-8) << "三对角相对残差 " << residual;
  };
  using Member = tiegcm::Field<4> tiegcm::State::*;
  auto snapshot = [&](Member field) {
    std::vector<double> values;
    for (int j = lat0; j <= lat1; ++j) {
      for (int i = lon0; i <= lon1; ++i) {
        for (int k = 1; k <= lev1; ++k) {
          values.push_back(((*state_).*field)(k, i, j, state_->itc));
        }
      }
    }
    return values;
  };

  run({});
  const std::vector<double> plain_tn = snapshot(&tiegcm::State::tn);
  const std::vector<double> plain_tn_nm = snapshot(&tiegcm::State::tn_nm);

  int calls = 0;
  int seen_order = 0;
  int seen_kind = -1;
  std::array<int, 2> seen_lev = {0, 0};
  std::array<int, 2> seen_lon = {0, 0};
  const tiegcm::GlobalRingFilter real =
      tiegcm::MakeGlobalRingFilter(constants, grid, *domain_, ntask_lon_);
  const tiegcm::GlobalRingFilter recording = [&](tiegcm::Field<3>* f, int order,
                                                 tiegcm::RingFilterKind kind) {
    ++calls;
    seen_order = order;
    seen_kind = static_cast<int>(kind);
    seen_lev = {f->Origin()[0],
                f->Origin()[0] + static_cast<int>(f->Extent()[0]) - 1};
    seen_lon = {f->Origin()[1],
                f->Origin()[1] + static_cast<int>(f->Extent()[1]) - 1};
    real(f, order, kind);
  };
  run(recording);
  const std::vector<double> filtered_tn = snapshot(&tiegcm::State::tn);
  const std::vector<double> filtered_tn_nm = snapshot(&tiegcm::State::tn_nm);

  EXPECT_EQ(calls, 1) << "filter_tn 每步只调一次";
  EXPECT_EQ(seen_order, 3);
  EXPECT_EQ(seen_kind, static_cast<int>(tiegcm::RingFilterKind::kLinear));
  EXPECT_EQ(seen_lev[0], 1);
  EXPECT_EQ(seen_lev[1], lev1) << "filter_tn 的层到 nlevp1，与 filter_uv 不同";
  EXPECT_EQ(seen_lon[0], 1);
  EXPECT_EQ(seen_lon[1], grid.Nlonp4()) << "收集来的场必须是整圈经度";

  // tn_nm 由 dt.F:399 的第三次扫描从 tn 平滑而来，所以它也必须跟着变——这条
  // 钉住 filter_tn 是在平滑之前跑的，挪到第三次扫描之后就测不出来了。
  auto compare = [&](const char* name, const std::vector<double>& plain,
                     const std::vector<double>& filtered) {
    ASSERT_EQ(plain.size(), filtered.size());
    int changed_in_band = 0;
    int in_band_lats = 0;
    std::size_t slot = 0;
    for (int j = lat0; j <= lat1; ++j) {
      const bool in_band = constants.FilterChunks(j) != 0;
      if (in_band) {
        ++in_band_lats;
      }
      for (int i = lon0; i <= lon1; ++i) {
        for (int k = 1; k <= lev1; ++k, ++slot) {
          if (in_band) {
            if (plain[slot] != filtered[slot]) {
              ++changed_in_band;
            }
          } else {
            // ringfilter 在 nchnk==0 时直接返回，圈外必须逐位不动。
            EXPECT_EQ(plain[slot], filtered[slot])
                << name << " 在 nlat_filter 圈外被改了 @k=" << k << " i=" << i
                << " j=" << j;
          }
        }
      }
    }
    if (in_band_lats > 0) {
      EXPECT_GT(changed_in_band, 0)
          << "极区圈内的 " << name << " 一点都没被 filter_tn 改动";
    }
  };
  compare("tn", plain_tn, filtered_tn);
  compare("tn_nm", plain_tn_nm, filtered_tn_nm);
}

// AdvanceDynamics 是 dynamics.F 的编排入口。只开温度+风时它必须与直接调
// AdvanceNeutralTemperature + AdvanceWind 逐位一致——它只负责次序和开关，不该
// 引入任何数值差异。这条护住已经对拍过的部分，WP2 起每接一项物理都由它兜底。
TEST_F(NeutralSourceStepTest, DynamicsEntryMatchesTheTwoDirectCalls) {
  const tiegcm::Grid& grid = input_.grid;
  const tiegcm::DerivedConstants constants(grid, input_.step_seconds, 0);
  const double seconds = input_.source.start.hour * 3600.0 +
                         input_.source.start.minute * 60.0 +
                         input_.source.start.second;

  auto prepared = tiegcm::PrepareNeutralTemperature(
      constants, grid, *domain_, ntask_lon_, ntask_lat_,
      input_.calendar.start_year, input_.source.start.day, seconds,
      input_.forcing.f107, input_.forcing.f107a, state_.get(), work_.get(),
      nullptr, nullptr, input_.duff);
  ASSERT_TRUE(prepared.has_value()) << prepared.error();
  // 与 AdvanceDynamics 内部注入的完全同一个回调，这样两条路径才逐位可比。
  // 2026-10-18：生产路径在 ExchangeHalo3d 之后还要做 glp 的周期覆盖
  // （duv.F:647-649），这里必须同步，否则两条路径会在周期列上分岔。
  const tiegcm::ZtmpHaloExchanger halo = [&](tiegcm::Field<3>* ztmp) {
    tiegcm::ExchangeHalo3d(grid, *domain_, ntask_lon_, ntask_lat_, {ztmp});
    tiegcm::PeriodicLons3d(grid, *domain_, ntask_lon_, 1, grid.Nlevp1(),
                           domain_->Lat0(), domain_->Lat1(), ztmp);
  };
  const tiegcm::GlobalRingFilter uv_filter =
      tiegcm::MakeGlobalRingFilter(constants, grid, *domain_, ntask_lon_);
  // lamdas 在 duv 之前（dynamics.F:418-441），而且它读的全是 itp 的场，上面
  // 的温度步只写 itc，所以这一步放在 AdvanceWind 前后逐位等价。但拖曳系数必须
  // 先算：duv 的离子拖曳要消费 lxx/lyy/lxy/lyx 与 ui/vi。
  const auto& magnetic =
      tiegcm::testing::CachedMagField(grid, 2002.0 + 81.0 / 366.0);
  ASSERT_TRUE(magnetic.has_value()) << magnetic.error();
  // elden 也在 lamdas 之前：lamdas 的 ne=op+o2p+nplus+n2p+nop 要用它写的三种
  // 次要离子，直接调用序列漏掉它就与编排路径不等价。
  // oplus 又在 elden 之前（dynamics.F:325 与 371）：它写 op/op_nm 的 itc 层与
  // xiop2p/xiop2d，正是 elden 缺的那三个源。两条路径各用自己的一份工作区，
  // 逐位一致才说明里面没有跨调用累积的隐藏状态。
  const tiegcm::OplusMagnetic oplus_field =
      tiegcm::SampleOplusMagnetic(grid, *magnetic);
  tiegcm::OplusScratch direct_scratch(grid, domain_->Lon0(), domain_->Lon1(),
                                      domain_->Lat0(), domain_->Lat1());
  // 微量成分同样两条路径各一份：data 是每个物种的源汇/边界（Fortran 的
  // n2d_module/n4s_module），scratch 是 minor 的局部数组、各物种串用同一份。
  tiegcm::MinorSpeciesData direct_minor_data(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  tiegcm::MinorScratch direct_minor_scratch(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  // comp_o2o 的 fs 也两条路径各一份：Fortran 里它是 chemrates_module 的模块数组，
  // 跨 comp_o2o 与 comp 的逐纬度循环存活。两份逐位相同才算证明它不带隐藏状态。
  tiegcm::MajorChemistry direct_fs(grid, domain_->Lon0(), domain_->Lon1(),
                                   domain_->Lat0(), domain_->Lat1());
  // comp 的暂存同样两条路径各一份：它存的是三件 upd 场在 filter_o2o 与时间平滑
  // 之间的跨纬度形状，还有装配好的块系数。
  tiegcm::MajorSpeciesScratch direct_major_scratch(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  direct_major_scratch.keep_blocks = true;
  const tiegcm::OplusEnvironment direct_env{constants,        grid,
                                            *domain_,         ntask_lon_,
                                            ntask_lat_,       input_.nstep_sub,
                                            input_.ionosphere};
  tiegcm::AdvanceOplus(direct_env, oplus_field, uv_filter, *work_,
                       &direct_scratch, state_.get());
  tiegcm::SolveElectronDensity(constants, grid, *work_, domain_->Lon0(),
                               domain_->Lon1(), domain_->Lat0(),
                               domain_->Lat1(), state_.get());
  tiegcm::ComputeIonDrag(grid, *state_, state_->itp, domain_->Lon0(),
                         domain_->Lon1(), domain_->Lat0(), domain_->Lat1(),
                         *magnetic, input_.ionosphere.colfac, state_.get());
  // comp_n2d + minor_n2d（dynamics.F:470-502）：在 lamdas 之后、qjion 之前，
  // 与 AdvanceDynamics 里的位置逐条对应。两条路径各用自己的一份 data/scratch，
  // 逐位一致才说明里面没有跨调用累积的隐藏状态（oplus 也是这个做法）。
  for (int lat = domain_->Lat0(); lat <= domain_->Lat1(); ++lat) {
    tiegcm::CompN2D(constants, *state_, state_->itp, *work_, 1, grid.Nlevp1(),
                    domain_->Lon0(), domain_->Lon1(), lat, &direct_minor_data);
  }
  const tiegcm::MinorEnvironment direct_minor_env{
      &constants,
      &grid,
      &*domain_,
      ntask_lon_,
      ntask_lat_,
      uv_filter,
      tiegcm::SpeciesBoundaryMatrix(constants.Dz()),
      &work_->tlbc,
      input_.source.start.day};
  tiegcm::AdvanceMinor(direct_minor_env, tiegcm::kMinorN2D, direct_minor_data,
                       &direct_minor_scratch, &state_->n2d, &state_->n2d_nm,
                       state_.get());

  // comp_n4s + minor_n4s（dynamics.F:516-551）：紧排在 minor_n2d 之后，因为
  // comp_n4s 读 n2d 的 itc 层（上面那次 AdvanceMinor 刚写的）。scratch 各物种串
  // 用同一份——核完全覆写它自己读的每一件暂存，两条路径各一份 data 才能判出
  // 「里面没有跨调用累积的隐藏状态」。
  tiegcm::MinorSpeciesData direct_minor_n4s_data(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  for (int lat = domain_->Lat0(); lat <= domain_->Lat1(); ++lat) {
    tiegcm::CompN4S(constants, *state_, state_->itp, *work_, 1, grid.Nlevp1(),
                    domain_->Lon0(), domain_->Lon1(), lat,
                    &direct_minor_n4s_data);
  }
  tiegcm::AdvanceMinor(direct_minor_env, tiegcm::kMinorN4S,
                       direct_minor_n4s_data, &direct_minor_scratch,
                       &state_->n4s, &state_->n4s_nm, state_.get());

  // comp_no + minor_no（dynamics.F:565-593）：n2d 取 itc（本步的），n4s 取 itp
  // （上一步的）——所以它对 n4s 慢一步，只有 n2d 那一段的次序是死的。
  tiegcm::MinorSpeciesData direct_minor_no_data(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  for (int lat = domain_->Lat0(); lat <= domain_->Lat1(); ++lat) {
    tiegcm::CompNO(constants, *state_, state_->itp, *work_, 1, grid.Nlevp1(),
                   domain_->Lon0(), domain_->Lon1(), lat,
                   &direct_minor_no_data);
  }
  tiegcm::AdvanceMinor(direct_minor_env, tiegcm::kMinorNO, direct_minor_no_data,
                       &direct_minor_scratch, &state_->no, &state_->no_nm,
                       state_.get());

  // comp_ar + minor_ar（dynamics.F:610-629）：紧排在 minor_no 之后。comp_ar 不读
  // 任何场，只读 alloc_ar 那条插值（这里每步重算，与 AdvanceDynamics 同一句），
  // 产生与损失恒为 0——所以这一条链测的是 minor 的纯输运分支。
  tiegcm::MinorSpeciesData direct_minor_ar_data(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  const std::vector<double> direct_ar_glbm = tiegcm::ArgonGlcmProfile(grid);
  for (int lat = domain_->Lat0(); lat <= domain_->Lat1(); ++lat) {
    tiegcm::CompAR(direct_ar_glbm, domain_->Lon0(), domain_->Lon1(), lat,
                   &direct_minor_ar_data);
  }
  tiegcm::AdvanceMinor(direct_minor_env, tiegcm::kMinorAR, direct_minor_ar_data,
                       &direct_minor_scratch, &state_->ar, &state_->ar_nm,
                       state_.get());

  // qjnno（dynamics.F:648-658）排在 qjion（666）之前，两块都往 work->qtotal 上
  // 累加。它读 n2d 的 itc（上面 minor_n2d 写的），no/n4s 读 itp。
  for (int lat = domain_->Lat0(); lat <= domain_->Lat1(); ++lat) {
    tiegcm::NoChemistryHeating(constants, *state_, state_->itp, 1,
                               grid.Nlevp1(), domain_->Lon0(), domain_->Lon1(),
                               lat, work_.get());
  }

  // qjion → qjoule_ti → settei → dt：与 AdvanceDynamics 的次序逐条对应
  //（dynamics.F:666/692/715/857）。qjion 与 settei 都往 work->qtotal 上累加，
  // dt 必须排在它们之后才消费到完整的 qtotal；直接序列若仍用旧的整体
  // AdvanceNeutralTemperature（dt 在 oplus 之前），qtotal 与 te/ti 都会差一截。
  for (int lat = domain_->Lat0(); lat <= domain_->Lat1(); ++lat) {
    tiegcm::IonChemistryHeating(constants, *state_, state_->itp, 1,
                                grid.Nlevp1(), domain_->Lon0(), domain_->Lon1(),
                                lat, work_.get());
  }
  tiegcm::JouleHeatingIon(constants, *state_, state_->itp, 1, grid.Nlevp1(),
                          domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
                          domain_->Lat1(), work_.get());
  const tiegcm::ElectronTemperatureConfig te_config{
      input_.forcing.f107, input_.ionosphere.electron_heating,
      input_.ionosphere.te_cap, input_.ionosphere.ti_cap};
  tiegcm::SolveElectronTemperature(
      constants, *state_, state_->itp, state_->itc, oplus_field, te_config, 1,
      grid.Nlevp1(), domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
      domain_->Lat1(), grid.Nlonp4(), work_.get(), state_.get());

  // qjoule_tn（dynamics.F:815）排在 settei 之后、dt 之前，且不受开关门控。它读的
  // omega 与 scht 是 itp 层——本步 swdot 写的 itc 那一份它不看。
  for (int lat = domain_->Lat0(); lat <= domain_->Lat1(); ++lat) {
    tiegcm::JouleHeatingNeutral(*state_, state_->itp, 1, grid.Nlevp1(),
                                domain_->Lon0(), domain_->Lon1(), lat, 1.5,
                                work_.get());
  }
  const tiegcm::GlobalRingFilter tn_filter =
      tiegcm::MakeGlobalRingFilter(constants, grid, *domain_, ntask_lon_);
  const double temp_direct = tiegcm::AdvanceTemperature(
      constants, *state_, state_->itp, state_->itc, 1, grid.Nlevp1(),
      domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1(),
      grid.Nlonp4(), input_.source.start.day, work_.get(), state_.get(),
      tn_filter);
  const tiegcm::IonDrag drag{&state_->ui,  &state_->vi,  &state_->lxx,
                             &state_->lyy, &state_->lxy, &state_->lyx,
                             &state_->fe,  &state_->fn};
  const double wind_direct = tiegcm::AdvanceWind(
      constants, *state_, state_->itp, state_->itc, 1, grid.Nlevp1(),
      domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1(),
      grid.Nlonp4(), input_.source.start.day, &drag, work_.get(), state_.get(),
      halo, uv_filter);

  // comp_o2o（dynamics.F:938-953）与 comp（960）在本步的最后一件事上，与
  // AdvanceDynamics 里的位置对应。fs 是 comp 唯一的读者，而 comp 写的 o2/o1/he
  // 与它们的 *_nm 在这一步里再没有别的消费者（dt/duv 早在本步之内读完了 itp 那
  // 几层），所以两条路径的差只能落在 comp 自己的产物上。
  for (int lat = domain_->Lat0(); lat <= domain_->Lat1(); ++lat) {
    tiegcm::CompO2O(constants, *state_, state_->itp, *work_, 1, grid.Nlevp1(),
                    domain_->Lon0(), domain_->Lon1(), lat, &direct_fs);
  }
  const tiegcm::MajorSpeciesEnvironment direct_major_env{
      &constants,
      &grid,
      &*domain_,
      ntask_lon_,
      ntask_lat_,
      uv_filter,
      tiegcm::SpeciesBoundaryMatrix(constants.Dz()),
      &work_->tlbc,
      false,
      {},
      input_.source.start.day};
  tiegcm::AdvanceMajorSpecies(direct_major_env, direct_fs,
                              &direct_major_scratch, *work_, state_.get());

  tiegcm::State staged(grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
                       domain_->Lat1());
  tiegcm::ThermalWorkspace staged_work(grid, domain_->Lon0(), domain_->Lon1(),
                                       domain_->Lat0(), domain_->Lat1());
  auto read = tiegcm::ReadSource(
      input_.source.file, input_.source.start, input_.physics, grid, *domain_,
      &staged,
      tiegcm::SourceBoundaries{&staged_work.tlbc, &staged_work.ulbc,
                               &staged_work.vlbc, &staged_work.tlbc_nm,
                               &staged_work.ulbc_nm, &staged_work.vlbc_nm});
  ASSERT_TRUE(read.has_value()) << read.error();
  SeedNewBoundary(&staged_work);

  tiegcm::DynamicsStepConfig config;
  config.day = input_.source.start.day;
  config.constants = &constants;
  config.grid = &grid;
  config.domain = &*domain_;
  config.ntask_lon = ntask_lon_;
  config.ntask_lat = ntask_lat_;
  config.year = input_.calendar.start_year;
  config.f107 = input_.forcing.f107;
  config.f107a = input_.forcing.f107a;
  config.ionosphere = input_.ionosphere;
  config.nstep_sub = input_.nstep_sub;
  config.oplus_magnetic = &oplus_field;
  tiegcm::OplusScratch staged_scratch(grid, domain_->Lon0(), domain_->Lon1(),
                                      domain_->Lat0(), domain_->Lat1());
  config.oplus_scratch = &staged_scratch;
  tiegcm::MinorSpeciesData staged_minor_data(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  tiegcm::MinorSpeciesData staged_minor_n4s_data(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  tiegcm::MinorSpeciesData staged_minor_no_data(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  tiegcm::MinorSpeciesData staged_minor_ar_data(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  tiegcm::MinorScratch staged_minor_scratch(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  tiegcm::MajorChemistry staged_fs(grid, domain_->Lon0(), domain_->Lon1(),
                                   domain_->Lat0(), domain_->Lat1());
  tiegcm::MajorSpeciesScratch staged_major_scratch(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  staged_major_scratch.keep_blocks = true;
  config.o2o_fs = &staged_fs;
  config.major_scratch = &staged_major_scratch;
  config.minor_n2d = &staged_minor_data;
  config.minor_n4s = &staged_minor_n4s_data;
  config.minor_no = &staged_minor_no_data;
  config.minor_ar = &staged_minor_ar_data;
  config.minor_scratch = &staged_minor_scratch;
  config.work = &staged_work;
  config.magnetic = &*magnetic;
  // tiegcm_1day.json 是 dynamo=1 的原始算例，而 C++ 侧现在只跑得动 20 号文档 §3
  // 的降级配置，所以这里显式关掉那三个还没接线的开关。calc_helium 从 WP5-2 起
  // 由 comp 消费：开着就整步拒绝执行（laplacian 与 he_coefs 要到 WP7）。
  // 源历史仍然是按 calc_helium=1 读进来的那一份（HE 是真实廓线而不是 pshelb），
  // 这不影响本步的归约值——comp 是本步最后一段，而它写的 o2/o1/he 的 itc 层在
  // 这一步里没有读者。上面那四条风场与温度的基线一位都没动，就是这个说法的收据。
  config.physics.dynamo = false;
  config.physics.aurora = false;
  config.physics.calc_helium = false;

  auto orchestrated =
      tiegcm::AdvanceDynamics(config, input_.source.start, &staged);
  ASSERT_TRUE(orchestrated.has_value()) << orchestrated.error();
  EXPECT_DOUBLE_EQ(orchestrated->temperature_max_relative_residual,
                   temp_direct);
  EXPECT_DOUBLE_EQ(orchestrated->wind_max_relative_residual, wind_direct);
  EXPECT_LT(orchestrated->wind_max_relative_residual, 1.0e-8)
      << "块三对角相对残差 " << orchestrated->wind_max_relative_residual;

  using Member = tiegcm::Field<4> tiegcm::State::*;
  const std::vector<std::pair<const char*, Member>> members = {
      {"tn", &tiegcm::State::tn},
      {"un", &tiegcm::State::un},
      {"vn", &tiegcm::State::vn},
      {"o2", &tiegcm::State::o2},
      {"o1", &tiegcm::State::o1},
      {"he", &tiegcm::State::he},
      {"op", &tiegcm::State::op},
      {"n2d", &tiegcm::State::n2d},
      {"n4s", &tiegcm::State::n4s},
      {"no", &tiegcm::State::no},
      {"ar", &tiegcm::State::ar},
      {"ti", &tiegcm::State::ti},
      {"te", &tiegcm::State::te},
      {"ne", &tiegcm::State::ne},
      {"omega", &tiegcm::State::omega},
      {"o2p", &tiegcm::State::o2p},
      {"z", &tiegcm::State::z},
      {"poten", &tiegcm::State::poten},
      {"tn_nm", &tiegcm::State::tn_nm},
      {"un_nm", &tiegcm::State::un_nm},
      {"vn_nm", &tiegcm::State::vn_nm},
      {"o2_nm", &tiegcm::State::o2_nm},
      {"o1_nm", &tiegcm::State::o1_nm},
      {"he_nm", &tiegcm::State::he_nm},
      {"op_nm", &tiegcm::State::op_nm},
      {"n2d_nm", &tiegcm::State::n2d_nm},
      {"n4s_nm", &tiegcm::State::n4s_nm},
      {"no_nm", &tiegcm::State::no_nm},
      {"ar_nm", &tiegcm::State::ar_nm},
      {"mbar", &tiegcm::State::mbar},
      {"barm", &tiegcm::State::barm},
      {"xnmbar", &tiegcm::State::xnmbar},
      {"xnmbari", &tiegcm::State::xnmbari},
      {"scht", &tiegcm::State::scht},
      {"schti", &tiegcm::State::schti},
      {"vc", &tiegcm::State::vc},
  };
  EXPECT_EQ(members.size(), 36u);
  for (const auto& [name, member] : members) {
    ExpectBitwiseEqual(name, (*state_).*member, staged.*member);
  }
  // fs 的三个物种行也要逐位相同。comp_o2o 只读 itp 的十二个量与本步的三维诊断、
  // 只写 fs——它对整个状态的影响必须是零，两份 fs 一致同时说明里面没有跨纬度的
  // 隐藏状态。（「本步没有任何东西消费 o2/o1/he 的 itc 层」那一条在
  // fortran_reference 的台账里量，见 20 号文档 §6.20。）
  constexpr const char* kFsRows[3] = {"fs(O2 row)", "fs(O row)", "fs(He row)"};
  for (int isp = 1; isp <= 3; ++isp) {
    ExpectBitwiseEqual(kFsRows[isp - 1], direct_fs.row(isp),
                       staged_fs.row(isp));
  }
  // comp 存出来的那套块三对角系数（最后一个纬度的）同样要逐位相同：它是装配的
  // 指纹，比 o2/o1/he 本身更早一步，任何下标或时间层错位都会先在这里露出来。
  constexpr const char* kBlockNames[4] = {"block_p", "block_q", "block_r",
                                          "block_f"};
  ExpectBitwiseEqual(kBlockNames[0], direct_major_scratch.block_p,
                     staged_major_scratch.block_p);
  ExpectBitwiseEqual(kBlockNames[1], direct_major_scratch.block_q,
                     staged_major_scratch.block_q);
  ExpectBitwiseEqual(kBlockNames[2], direct_major_scratch.block_r,
                     staged_major_scratch.block_r);
  ExpectBitwiseEqual(kBlockNames[3], direct_major_scratch.block_f,
                     staged_major_scratch.block_f);
  EXPECT_EQ(staged.itp, state_->itp);
  EXPECT_EQ(staged.itc, state_->itc);

  // 风的量程：源场本身的 UN/VN 在 ±2.3e4 cm/s 量级，一步之后不该跑飞。两极的
  // nlat_filter 圈单独归约一次再判：Fortran 每步都在 duv.F:488-491 对刚解出的
  // un_upd/vn_upd 调 ringfilter（duv.F:908），压住极区网格收敛带来的格点尺度
  // 噪声，C++ 侧由 AdvanceWind 的 uv_filter 回调做同一件事。缺它时一步之后圈内
  // 会冲到 2.9e5 cm/s（j=1,72，glat=±88.75°），所以这条断言就是它接上了的证据。
  const int polar = constants.NlatFilter();
  ASSERT_GT(polar, 0) << "nlat=" << grid.Nlat()
                      << " 在 cons.F:331-361 里没有 nlat_filter";
  const int lon0 = std::max(3, domain_->Lon0());
  const int lon1 = std::min(grid.Nlon() + 2, domain_->Lon1());
  double wind_min = 1.0e300;
  double wind_max = -1.0e300;
  double polar_wind_max = -1.0e300;
  for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
    const bool in_polar_band = constants.FilterChunks(j) != 0;
    EXPECT_EQ(in_polar_band, j <= polar || j > grid.Nlat() - polar)
        << "FilterChunks 与 nlat_filter 的圈定义不一致 @j=" << j;
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = 1; k <= grid.Nlev(); ++k) {
        const double un = staged.un(k, i, j, staged.itc);
        const double vn = staged.vn(k, i, j, staged.itc);
        ASSERT_TRUE(std::isfinite(un)) << "UN 不是有限数 @k=" << k;
        ASSERT_TRUE(std::isfinite(vn)) << "VN 不是有限数 @k=" << k;
        EXPECT_LT(std::abs(un), 1.0e5) << "UN 超界 @j=" << j << " k=" << k;
        EXPECT_LT(std::abs(vn), 1.0e5) << "VN 超界 @j=" << j << " k=" << k;
        wind_min = std::min(wind_min, std::min(un, vn));
        wind_max = std::max(wind_max, std::max(un, vn));
        if (in_polar_band) {
          polar_wind_max =
              std::max(polar_wind_max, std::max(std::abs(un), std::abs(vn)));
        }
      }
    }
  }
  ASSERT_EQ(MPI_Allreduce(MPI_IN_PLACE, &wind_min, 1, MPI_DOUBLE, MPI_MIN,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  ASSERT_EQ(MPI_Allreduce(MPI_IN_PLACE, &wind_max, 1, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  ASSERT_EQ(MPI_Allreduce(MPI_IN_PLACE, &polar_wind_max, 1, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  EXPECT_LT(wind_min, 0.0) << "风场没有负分量";
  EXPECT_GT(wind_max, 1.0e3) << "风场弱得不像有潮汐";
  // 接上 filter_uv 之后圈内实测 2.27e4 cm/s，与圈外的 2.23e4 同一量级；不接时是
  // 2.9e5。5.0e4 这条界离两边都远，正好把「滤波没跑」钉住。
  EXPECT_LT(polar_wind_max, 5.0e4)
      << "nlat_filter 圈内的风太大，duv.F:488-491 的 filter_uv 大概没接上";

  // TE/TI 的量程与钳位（20 号文档 §7 的验收线）。settei 把电子温度钳到
  // [Tn(itp), te_cap]、离子温度钳到 [Tn(itp), ti_cap]（settei.F:672-719），顶层
  // lev1 两者都写 spval=1e36。逐点判钳位区间与顶层哨兵——这条抓的是 settei 结构
  // （(2/7) 幂、代数式 Ti、上下钳位、顶层特判）而不是数值：TE/TI 与 Fortran 的逐
  // 点对拍在 test_fortran_reference（1.2e-7），这里是不依赖那份参考文件的快套件
  // 兜底。tn 用 itp 层是因为 settei 钳的就是它读进去的那个 time_level 的 tn，而
  // dt 只写 itc，itp 层的 tn 一步之内不变。
  const double te_cap = input_.ionosphere.te_cap;
  const double ti_cap = input_.ionosphere.ti_cap;
  constexpr double kSpval = 1.0e36;
  double te_max = -1.0e300;
  double ti_max = -1.0e300;
  for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
    for (int i = domain_->Lon0(); i <= domain_->Lon1(); ++i) {
      EXPECT_DOUBLE_EQ(staged.te(grid.Nlevp1(), i, j, staged.itc), kSpval)
          << "TE 顶层不是 spval @i=" << i << " j=" << j;
      EXPECT_DOUBLE_EQ(staged.ti(grid.Nlevp1(), i, j, staged.itc), kSpval)
          << "TI 顶层不是 spval @i=" << i << " j=" << j;
      for (int k = 1; k <= grid.Nlev(); ++k) {
        const double te = staged.te(k, i, j, staged.itc);
        const double ti = staged.ti(k, i, j, staged.itc);
        const double tn = staged.tn(k, i, j, staged.itp);
        ASSERT_TRUE(std::isfinite(te)) << "TE 不是有限数 @k=" << k;
        ASSERT_TRUE(std::isfinite(ti)) << "TI 不是有限数 @k=" << k;
        EXPECT_GE(te, tn) << "TE 掉到 Tn 以下 @k=" << k << " i=" << i;
        EXPECT_LE(te, te_cap) << "TE 超过 te_cap @k=" << k << " i=" << i;
        EXPECT_GE(ti, tn) << "TI 掉到 Tn 以下 @k=" << k << " i=" << i;
        EXPECT_LE(ti, ti_cap) << "TI 超过 ti_cap @k=" << k << " i=" << i;
        te_max = std::max(te_max, te);
        ti_max = std::max(ti_max, ti);
      }
    }
  }
  ASSERT_EQ(MPI_Allreduce(MPI_IN_PLACE, &te_max, 1, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  ASSERT_EQ(MPI_Allreduce(MPI_IN_PLACE, &ti_max, 1, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  // 电离层顶该被加热到上千 K（§7：TE 约 1000–3000 K、TI 约 1000–2500 K），远高于
  // 中性气体 ~200 K 的底；上界就是钳位用的 cap。全域极值归约一次，np=1/np=16 同判。
  EXPECT_GT(te_max, 1.0e3) << "TE 峰值太低，电离层没被加热：" << te_max;
  EXPECT_LE(te_max, te_cap) << "TE 峰值 " << te_max;
  EXPECT_GT(ti_max, 5.0e2) << "TI 峰值太低：" << ti_max;
  EXPECT_LE(ti_max, ti_cap) << "TI 峰值 " << ti_max;

  // np=1 与 np=16 的一致性。filter_w（swdot.F:68）与 filter_uv（duv.F:488-491）
  // 都要把整圈经度收到 rank_lon==0 滤波再散回，这条把 UN/VN 的全局和与 |OMEGA|
  // 的全局和跨分解对一遍。OMEGA 取绝对值是因为它的带符号和会大幅相消，容差会
  // 失去意义。后三条是同样的量按经度加权，理由见上面那条门禁的注释：环滤波保留
  // 纬向平均，普通和抓不住「滤波没跑」。
  double local_sums[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = 1; k <= grid.Nlev(); ++k) {
        const double un = staged.un(k, i, j, staged.itc);
        const double vn = staged.vn(k, i, j, staged.itc);
        const double omega = std::abs(staged.omega(k, i, j, staged.itc));
        local_sums[0] += un;
        local_sums[1] += vn;
        local_sums[2] += omega;
        local_sums[3] += i * un;
        local_sums[4] += i * vn;
        local_sums[5] += i * omega;
      }
    }
  }
  double sums[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  ASSERT_EQ(
      MPI_Allreduce(local_sums, sums, 6, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD),
      MPI_SUCCESS);
  constexpr const char* kWindNames[6] = {"UN",   "VN",   "|OMEGA|",
                                         "i*UN", "i*VN", "i*|OMEGA|"};
  constexpr double kWindBaseline[6] = {
      kReferenceUnSum,         kReferenceVnSum,
      kReferenceOmegaAbsSum,   kReferenceUnWeightedSum,
      kReferenceVnWeightedSum, kReferenceOmegaAbsWeightedSum};
  const std::filesystem::path wind_reference =
      ScratchDir() / "oneday_wind_reduction.txt";
  if (size_ == 1) {
    for (int n = 0; n < 6; ++n) {
      ExpectMatchesAbsoluteBaseline(sums[n], kWindBaseline[n], kWindNames[n]);
    }
    std::ofstream out(wind_reference);
    ASSERT_TRUE(static_cast<bool>(out)) << "写不了 " << wind_reference.string();
    out.precision(17);
    for (const double value : sums) {
      out << value << "\n";
    }
  } else {
    ASSERT_TRUE(std::filesystem::exists(wind_reference))
        << "缺 np=1 参考 " << wind_reference.string()
        << "；先在 np=1 下跑一遍这个用例";
    std::ifstream in(wind_reference);
    for (int n = 0; n < 6; ++n) {
      double expected = 0.0;
      in >> expected;
      ASSERT_TRUE(static_cast<bool>(in))
          << "读不了 " << wind_reference.string();
      const double scale = std::abs(expected) > 1.0 ? std::abs(expected) : 1.0;
      EXPECT_NEAR(sums[n], expected, 1.0e-10 * scale)
          << kWindNames[n]
          << " 的全局和与 np=1 不一致：环滤波的收发或分解有偏差";
    }
  }

  // lamdas 的七个输出 + elden 的三个次要离子 + oplus 的四个三维输出：编排路径与
  // 直接调用必须逐位一致。这条同时把接线位置（AdvanceDynamics 里确实调了
  // AdvanceOplus、SolveElectronDensity 与 ComputeIonDrag）、读的时间层级（itp）
  // 与下标范围（domain 的 lon0:lon1、lat0:lat1）钉住——上面那几次直接调用就是
  // 照抄它们。
  using Volume = tiegcm::Field<3> tiegcm::State::*;
  const std::vector<std::pair<const char*, Volume>> drag_members = {
      {"ped", &tiegcm::State::ped},       {"hall", &tiegcm::State::hall},
      {"lam1", &tiegcm::State::lam1},     {"lxx", &tiegcm::State::lxx},
      {"lyy", &tiegcm::State::lyy},       {"lxy", &tiegcm::State::lxy},
      {"lyx", &tiegcm::State::lyx},       {"nplus", &tiegcm::State::nplus},
      {"n2p", &tiegcm::State::n2p},       {"nop", &tiegcm::State::nop},
      {"xiop2p", &tiegcm::State::xiop2p}, {"xiop2d", &tiegcm::State::xiop2d},
      {"fe", &tiegcm::State::fe},         {"fn", &tiegcm::State::fn}};
  EXPECT_EQ(drag_members.size(), 14u);
  for (const auto& [name, member] : drag_members) {
    ExpectBitwiseEqual(name, (*state_).*member, staged.*member);
  }

  // 未接线的三维诊断必须保持构造时的零，不能是别的什么留下的垃圾。
  // wn/ui/vi/wi/ex/ey/ez/etot 是 ionvel 与地理电场（WP3-4b、WP7）。
  for (const tiegcm::Field<3>* volume :
       {&staged.wn, &staged.ui, &staged.vi, &staged.wi, &staged.ex, &staged.ey,
        &staged.ez, &staged.etot}) {
    for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
      for (int i = lon0; i <= lon1; ++i) {
        for (int k = 1; k <= grid.Nlevp1(); ++k) {
          ASSERT_DOUBLE_EQ((*volume)(k, i, j), 0.0)
              << "还没接线的三维诊断被写进了非零值";
        }
      }
    }
  }

  // 接上了的那十四个在本任务的内部点上确实非零：全为 0 就说明 AdvanceDynamics
  // 根本没调 oplus、elden 或 lamdas，那上面两条逐位比对也一起失去意义。
  for (const auto& [name, member] : drag_members) {
    double magnitude = 0.0;
    for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
      for (int i = lon0; i <= lon1; ++i) {
        for (int k = 1; k <= grid.Nlevp1(); ++k) {
          magnitude = std::max(magnitude, std::abs((staged.*member)(k, i, j)));
        }
      }
    }
    EXPECT_GT(magnitude, 0.0) << name << " 整块都是 0，没接进动力学步";
  }
}

// WP6-1：主循环连着推进两步，必须与「手调两次 AdvanceDynamics」逐位一致。
//
// 这是整套测试里**第一次把物理推进两遍**。前面每一条都只走一步，而一步之内有三件
// 事结构上看不见：步末的 `SwapTime` 与步首的 `FillHalos` 是不是配对的（错一个方向
// 就是「新的一步读的是上一天的晕区」）、`*_nm` 那几层是不是真的接住了 n-1（一步之
// 内它们只被写一次，比较的是同一个量）、以及时间平滑那两个权重吃的是不是**上一步**
// 的那一份（一步算例里 n-1 与 itp 同源，权重写成 0.5/0.5 也不会响）。所以这一条的
// 价值不在「循环 = 两次调用」这个同义反复上，而在于它是唯一能让这三件事在**第二步**
// 现形的场所——编排层与循环的次序差一格，两边的终态就会分岔。
//
// 判据的形状：两条路径各自持有整套暂存（State、ThermalWorkspace、oplus/主成分/微量
// 成分的 scratch），因为凡是「两条路径共用一份暂存」的写法都会把「有没有跨调用存活
// 的隐藏状态」这件事糊掉——这与 §6.13/§6.20 那两轮的做法同一条。
TEST_F(NeutralSourceStepTest, TwoStepLoopMatchesTwoSequentialDynamicsCalls) {
  const tiegcm::Grid& grid = input_.grid;
  const tiegcm::DerivedConstants constants(grid, input_.step_seconds, 0);
  const auto& magnetic =
      tiegcm::testing::CachedMagField(grid, 2002.0 + 81.0 / 366.0);
  ASSERT_TRUE(magnetic.has_value()) << magnetic.error();
  const tiegcm::OplusMagnetic oplus_field =
      tiegcm::SampleOplusMagnetic(grid, *magnetic);

  struct Bundle {
    std::unique_ptr<tiegcm::State> state;
    std::unique_ptr<tiegcm::ThermalWorkspace> work;
    std::unique_ptr<tiegcm::OplusScratch> oplus;
    std::unique_ptr<tiegcm::MinorSpeciesData> n2d;
    std::unique_ptr<tiegcm::MinorSpeciesData> n4s;
    std::unique_ptr<tiegcm::MinorSpeciesData> no;
    std::unique_ptr<tiegcm::MinorSpeciesData> ar;
    std::unique_ptr<tiegcm::MinorScratch> minor_scratch;
    std::unique_ptr<tiegcm::MajorChemistry> fs;
    std::unique_ptr<tiegcm::MajorSpeciesScratch> major;
  };
  // 每个 bundle 都从同一份源场起步：ReadSource 填 itp 与六个下边界面，然后按
  // fixture 的口径把 t_lbc 铺成 tlbc（GSWM 不在这一条的范围内，prepare 钩子因此
  // 留空——两条路径都走同一条 no-op，逐位可比性不受影响）。
  auto make_bundle = [&]() {
    Bundle b;
    b.state =
        std::make_unique<tiegcm::State>(grid, domain_->Lon0(), domain_->Lon1(),
                                        domain_->Lat0(), domain_->Lat1());
    b.work = std::make_unique<tiegcm::ThermalWorkspace>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    b.oplus = std::make_unique<tiegcm::OplusScratch>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    b.n2d = std::make_unique<tiegcm::MinorSpeciesData>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    b.n4s = std::make_unique<tiegcm::MinorSpeciesData>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    b.no = std::make_unique<tiegcm::MinorSpeciesData>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    b.ar = std::make_unique<tiegcm::MinorSpeciesData>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    b.minor_scratch = std::make_unique<tiegcm::MinorScratch>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    b.fs = std::make_unique<tiegcm::MajorChemistry>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    b.major = std::make_unique<tiegcm::MajorSpeciesScratch>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    auto read = tiegcm::ReadSource(
        input_.source.file, input_.source.start, input_.physics, grid, *domain_,
        b.state.get(),
        tiegcm::SourceBoundaries{&b.work->tlbc, &b.work->ulbc, &b.work->vlbc,
                                 &b.work->tlbc_nm, &b.work->ulbc_nm,
                                 &b.work->vlbc_nm});
    EXPECT_TRUE(read.has_value()) << read.error();
    SeedNewBoundary(b.work.get());
    return b;
  };

  // 每次写出时刻抄一份探针场（tn/o2/o1/un/vn 的内部点）。用途有两个：证明第二步
  // **真的**动了，以及证明第 0 帧回显的就是源场本身。若某处的接线让第二步退化成
  // 第一步的复读，逐位对照仍然成立，而这份抄本会立刻相同。
  constexpr std::array<const char* const, 5> kProbeName = {"tn", "o2", "o1",
                                                           "un", "vn"};
  auto probe = [&](const tiegcm::State& s, int level) {
    std::vector<double> out;
    const std::vector<const tiegcm::Field<4>*> fields = {&s.tn, &s.o2, &s.o1,
                                                         &s.un, &s.vn};
    for (const tiegcm::Field<4>* f : fields) {
      for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
        for (int i = domain_->Lon0(); i <= domain_->Lon1(); ++i) {
          for (int k = 1; k <= grid.Nlevp1(); ++k) {
            out.push_back((*f)(k, i, j, level));
          }
        }
      }
    }
    return out;
  };

  // ---- 路径 A：RunTimeLoop + TemperatureHooks（装配层该怎么跑就怎么写）----
  Bundle loop_side = make_bundle();
  tiegcm::TemperatureStepConfig tconfig;
  tconfig.constants = &constants;
  tconfig.grid = &grid;
  tconfig.domain = &*domain_;
  tconfig.ntask_lon = ntask_lon_;
  tconfig.ntask_lat = ntask_lat_;
  tconfig.year = input_.calendar.start_year;
  tconfig.f107 = input_.forcing.f107;
  tconfig.f107a = input_.forcing.f107a;
  tconfig.ionosphere = input_.ionosphere;
  tconfig.nstep_sub = input_.nstep_sub;
  tconfig.oplus_scratch = loop_side.oplus.get();
  tconfig.oplus_magnetic = &oplus_field;
  tconfig.physics = input_.physics;
  // 降级位形：这两个开关与氦那一支都还没接线，编排层对它们是拒绝执行而不是默默
  // 跳过（20 号 §6.21）。源历史里 dynamo=1 是原始算例，本条按 §3 的降级配置跑。
  tconfig.physics.dynamo = false;
  tconfig.physics.aurora = false;
  tconfig.physics.calc_helium = false;
  tconfig.work = loop_side.work.get();
  tconfig.magnetic = &*magnetic;
  tconfig.minor_n2d = loop_side.n2d.get();
  tconfig.minor_n4s = loop_side.n4s.get();
  tconfig.minor_no = loop_side.no.get();
  tconfig.minor_ar = loop_side.ar.get();
  tconfig.minor_scratch = loop_side.minor_scratch.get();
  tconfig.o2o_fs = loop_side.fs.get();
  tconfig.major_scratch = loop_side.major.get();

  // 写出钩子换成替身：本条不测 io（那是 WP6-2），但**要**测循环在什么时刻、带着
  // 哪个时间层调用它。Fortran 那侧的规矩写在 advance.F:143-144 的注释里——
  // 「Source was read into data(:,:,:,itp), and output always writes from
  //  data(:,:,:,itc), so swap indices to echo itp source data」，也就是
  // ①写出永远读 itc，②源场回显那一帧是靠「换→写→换回来」两次交换凑出来的
  //（advance.F:145-147 与 178-181）。C++ 侧不做交换戏法：ReadSource 填 itp，
  // 于是回显读 itp、步帧读 itc。下面三条断言钉的就是这个口径。
  tiegcm::LoopHooks hooks = tiegcm::TemperatureHooks(tconfig);
  struct Frame {
    int istep = 0;
    int level = 0;
    std::vector<double> values;
  };
  std::vector<Frame> frames;
  hooks.write =
      [&](int istep, tiegcm::ModelTime, int level,
          const tiegcm::WriteDecision& due,
          const tiegcm::State& state) -> std::expected<void, std::string> {
    frames.push_back({istep, level, probe(state, level)});
    EXPECT_TRUE(due.primary) << "第 " << istep << " 次回调没带主历史标记";
    EXPECT_FALSE(due.secondary) << "第 " << istep << " 次回调不该写次历史";
    // 回显那一帧读 itp，步帧读 itc——而 itc 在交换之前恰好是本步刚写好的那一层。
    EXPECT_EQ(level, istep == 0 ? state.itp : state.itc)
        << "第 " << istep
        << " 次写出的时间层与 Fortran 的口径不同（见本段注释）";
    return {};
  };

  tiegcm::TimeLoop loop;
  loop.start = input_.source.start;
  loop.step_seconds = input_.step_seconds;
  loop.nstep = 2;
  loop.echo_source = true;
  // 每一步都到点：interval == step，stop 覆盖两步。output 不会被真写，写出钩子是
  // 上面的替身。
  loop.primary.series.push_back(
      {loop.start, tiegcm::AddSeconds(loop.start, 2 * loop.step_seconds),
       tiegcm::ModelTime{0, 0, 0, loop.step_seconds}});
  loop.primary.output = "wp6_two_step_probe.nc";
  // 回显帧必须等于源场本身：先在这里抄下 itp 的内容，跑完再比。
  const std::vector<double> source_frame =
      probe(*loop_side.state, loop_side.state->itp);
  auto ran = tiegcm::RunTimeLoop(loop, loop_side.state.get(), hooks);
  // 这一句才是本条的正题：七份暂存转发到位之前，这里必然返回拒绝（21 号 §7 第 8
  // 条）。它把「装配层能不能把一整步跑起来」钉成一条断言，而不是一个待办事项。
  ASSERT_TRUE(ran.has_value()) << ran.error();
  // 三帧：第 0 帧源场回显 + 两步各一帧。返回值记的是**写出**的时刻，不是步数。
  ASSERT_EQ(ran->size(), 3u);
  ASSERT_EQ(frames.size(), 3u) << "写出回调的次数与到点记录不符";
  EXPECT_EQ(frames[0].istep, 0);
  EXPECT_EQ(frames[1].istep, 1);
  EXPECT_EQ(frames[2].istep, 2);

  // ---- 路径 B：手调两次 AdvanceDynamics，自己交换时间层、自己填晕区 ----
  // 次序照 loop.cc:71-102 抄：推进 → 交换 itp/itc → 填新 itp 的晕区（写出那一步在
  // 两条路径里都不发生，故省略）。少抄一句，两边就会差在「新一步读的是旧晕区」上。
  Bundle direct_side = make_bundle();
  tiegcm::DynamicsStepConfig dconfig;
  dconfig.constants = &constants;
  dconfig.grid = &grid;
  dconfig.domain = &*domain_;
  dconfig.ntask_lon = ntask_lon_;
  dconfig.ntask_lat = ntask_lat_;
  dconfig.year = input_.calendar.start_year;
  dconfig.f107 = input_.forcing.f107;
  dconfig.f107a = input_.forcing.f107a;
  dconfig.ionosphere = input_.ionosphere;
  dconfig.nstep_sub = input_.nstep_sub;
  dconfig.oplus_scratch = direct_side.oplus.get();
  dconfig.oplus_magnetic = &oplus_field;
  dconfig.physics = tconfig.physics;
  dconfig.work = direct_side.work.get();
  dconfig.magnetic = &*magnetic;
  dconfig.minor_n2d = direct_side.n2d.get();
  dconfig.minor_n4s = direct_side.n4s.get();
  dconfig.minor_no = direct_side.no.get();
  dconfig.minor_ar = direct_side.ar.get();
  dconfig.minor_scratch = direct_side.minor_scratch.get();
  dconfig.o2o_fs = direct_side.fs.get();
  dconfig.major_scratch = direct_side.major.get();

  for (int istep = 1; istep <= 2; ++istep) {
    const tiegcm::ModelTime when =
        tiegcm::AddSeconds(loop.start, istep * loop.step_seconds);
    dconfig.day = when.day;
    auto advanced =
        tiegcm::AdvanceDynamics(dconfig, when, direct_side.state.get());
    ASSERT_TRUE(advanced.has_value())
        << "第 " << istep << " 步：" << advanced.error();
    direct_side.state->SwapTime();
    auto haloed = tiegcm::FillHalos(grid, *domain_, ntask_lon_, ntask_lat_,
                                    direct_side.state.get());
    ASSERT_TRUE(haloed.has_value()) << haloed.error();
  }

  // ---- 两边的终态逐位对照（两个时间层都判，含晕区）----
  using Member = tiegcm::Field<4> tiegcm::State::*;
  const std::vector<std::pair<const char*, Member>> members = {
      {"tn", &tiegcm::State::tn},
      {"un", &tiegcm::State::un},
      {"vn", &tiegcm::State::vn},
      {"o2", &tiegcm::State::o2},
      {"o1", &tiegcm::State::o1},
      {"he", &tiegcm::State::he},
      {"op", &tiegcm::State::op},
      {"n2d", &tiegcm::State::n2d},
      {"n4s", &tiegcm::State::n4s},
      {"no", &tiegcm::State::no},
      {"ar", &tiegcm::State::ar},
      {"ti", &tiegcm::State::ti},
      {"te", &tiegcm::State::te},
      {"ne", &tiegcm::State::ne},
      {"omega", &tiegcm::State::omega},
      {"o2p", &tiegcm::State::o2p},
      {"z", &tiegcm::State::z},
      {"poten", &tiegcm::State::poten},
      {"tn_nm", &tiegcm::State::tn_nm},
      {"un_nm", &tiegcm::State::un_nm},
      {"vn_nm", &tiegcm::State::vn_nm},
      {"o2_nm", &tiegcm::State::o2_nm},
      {"o1_nm", &tiegcm::State::o1_nm},
      {"he_nm", &tiegcm::State::he_nm},
      {"op_nm", &tiegcm::State::op_nm},
      {"n2d_nm", &tiegcm::State::n2d_nm},
      {"n4s_nm", &tiegcm::State::n4s_nm},
      {"no_nm", &tiegcm::State::no_nm},
      {"ar_nm", &tiegcm::State::ar_nm},
      {"mbar", &tiegcm::State::mbar},
      {"barm", &tiegcm::State::barm},
      {"xnmbar", &tiegcm::State::xnmbar},
      {"xnmbari", &tiegcm::State::xnmbari},
      {"scht", &tiegcm::State::scht},
      {"schti", &tiegcm::State::schti},
      {"vc", &tiegcm::State::vc},
  };
  EXPECT_EQ(members.size(), 36u);
  for (const auto& [name, member] : members) {
    ExpectBitwiseEqual(name, (loop_side.state.get()->*member),
                       (direct_side.state.get()->*member));
  }
  EXPECT_EQ(loop_side.state->itp, direct_side.state->itp);
  EXPECT_EQ(loop_side.state->itc, direct_side.state->itc);

  // 第 0 帧就是源场本身：回显读的是 ReadSource 填进去的那一层，跑完两步之后再看
  // 它，内容不该被任何一步动过（动了就说明回显读的不是源场，或者源场被就地覆写）。
  EXPECT_EQ(frames[0].values, source_frame) << "第 0 帧回显的不是源场";

  // 非平凡性：第二步必须与第一步不同。逐位对照只说「两条路径一样」，两条一起退化
  // 成复读机时它照样绿；这一句把那种情形排除掉。
  ASSERT_EQ(frames[1].values.size(), frames[2].values.size());
  ASSERT_FALSE(frames[1].values.empty());
  std::size_t moved = 0;
  for (std::size_t n = 0; n < frames[1].values.size(); ++n) {
    moved += (frames[1].values[n] != frames[2].values[n]) ? 1u : 0u;
  }
  EXPECT_GT(moved, 0u)
      << "第二步与第一步逐点相同 ⇒ 主循环把同一步跑了两遍而时间层没换";
  // 而且五个探针场**每个**都要动。只判总数会放过「只有 tn 在动、成分整场被复读」
  // 这一类错误：那正是「comp/minor 在第二步没被喂上第一步的产物」的形状。
  const std::size_t per_field = frames[1].values.size() / kProbeName.size();
  ASSERT_EQ(per_field * kProbeName.size(), frames[1].values.size());
  for (std::size_t f = 0; f < kProbeName.size(); ++f) {
    std::size_t field_moved = 0;
    for (std::size_t n = 0; n < per_field; ++n) {
      field_moved += (frames[1].values[f * per_field + n] !=
                      frames[2].values[f * per_field + n])
                         ? 1u
                         : 0u;
    }
    EXPECT_GT(field_moved, 0u) << kProbeName[f] << " 在第二步一位没动";
  }
}

// settei.F:445 从 rhs 减去 (Q1+Q2)*10；539-541 在 te>500 且 Q2>0 时把电子/中性
// 损失乘 exp(-7.54e-4*(te-500))。Q 全是 0 时两条分支都不改变结果。
TEST(ElectronTemperature, TurbulentHeatingUsesQ1Q2) {
  tiegcm::GridSpec spec;
  spec.dlat_deg = 5;
  spec.dlon_deg = 5;
  spec.dlev = 0.5;
  spec.zibot = -7;
  spec.zitop = 7;
  spec.nres_grid = 5;
  auto grid = tiegcm::Grid::FromSpec(spec);
  ASSERT_TRUE(grid.has_value()) << grid.error();
  const int lon0 = 1;
  const int lon1 = grid->Nlonp4();
  const int lat = 10;
  tiegcm::State off(*grid, lon0, lon1, lat, lat);
  tiegcm::State on(*grid, lon0, lon1, lat, lat);
  tiegcm::State zero(*grid, lon0, lon1, lat, lat);
  tiegcm::ThermalWorkspace work_off(*grid, lon0, lon1, lat, lat);
  tiegcm::ThermalWorkspace work_on(*grid, lon0, lon1, lat, lat);
  tiegcm::ThermalWorkspace work_zero(*grid, lon0, lon1, lat, lat);
  tiegcm::OplusMagnetic magnetic(*grid);
  const auto fill = [&](tiegcm::State* state, tiegcm::ThermalWorkspace* work,
                        double q1, double q2) {
    for (int i = lon0; i <= lon1; ++i) {
      magnetic.rlatm(i, lat) = 0.2;
      magnetic.dipmag(i, lat) = 0.4;
      work->tlbc(i, lat) = 800.0;
      work->chi(i, lat) = 0.0;
      for (int k = 1; k <= grid->Nlevp1(); ++k) {
        for (int level = 0; level <= 1; ++level) {
          state->tn(k, i, lat, level) = 800.0;
          state->te(k, i, lat, level) = 900.0;
          state->ti(k, i, lat, level) = 850.0;
          state->o2(k, i, lat, level) = 0.2;
          state->o1(k, i, lat, level) = 0.2;
          state->he(k, i, lat, level) = 1.0e-6;
          state->ne(k, i, lat, level) = 1.0e5;
          state->op(k, i, lat, level) = 1.0e5;
          state->o2p(k, i, lat, level) = 1.0e3;
          state->xnmbar(k, i, lat, level) = 1.0e11;
          state->xnmbari(k, i, lat, level) = 1.0e11;
          state->scht(k, i, lat, level) = 1.0e6;
          state->schti(k, i, lat, level) = 1.0e6;
        }
        state->n2(k, i, lat) = 0.6;
        state->nplus(k, i, lat) = 1.0e2;
        state->n2p(k, i, lat) = 1.0e2;
        state->nop(k, i, lat) = 1.0e2;
        state->q1(k, i, lat) = q1;
        state->q2(k, i, lat) = q2;
      }
    }
  };
  fill(&off, &work_off, 0.0, 0.0);
  fill(&on, &work_on, 1.0e-6, 2.0e-6);
  fill(&zero, &work_zero, 0.0, 0.0);
  const tiegcm::DerivedConstants constants(*grid, 60, 0);
  tiegcm::ElectronTemperatureConfig base{150.0, 6, 10000.0, 10000.0, false};
  tiegcm::ElectronTemperatureConfig heated = base;
  heated.et = true;
  const auto solve = [&](tiegcm::ElectronTemperatureConfig config,
                         tiegcm::State* state, tiegcm::ThermalWorkspace* work) {
    tiegcm::SolveElectronTemperature(
        constants, *state, state->itp, state->itc, magnetic, config, 1,
        grid->Nlevp1(), lon0, lon1, lat, lat, grid->Nlonp4(), work, state);
  };
  solve(base, &off, &work_off);
  solve(heated, &on, &work_on);
  solve(heated, &zero, &work_zero);
  const int i = 10;
  const int k = 8;
  EXPECT_DOUBLE_EQ(zero.te(k, i, lat, zero.itc), off.te(k, i, lat, off.itc));
  EXPECT_NE(on.te(k, i, lat, on.itc), off.te(k, i, lat, off.itc));
  EXPECT_TRUE(std::isfinite(on.te(k, i, lat, on.itc)));
}

}  // namespace

// eddy_dif=1 的逐日涡扩散表（cons.F:208-235）。k=1 行的期望值用独立 Python
// 实现（float64，同求值顺序）逐位算好写死；arange 这里用 EXPECT_DOUBLE_EQ
//（不同 libm 的 sin/cos 允许差 1 ULP，见 21 号 §5 第 3 条）。
TEST_F(NeutralSourceStepTest,
       EddyDiffusivityDay81RowMatchesIndependentComputation) {
  const tiegcm::DerivedConstants constants(input_.grid, input_.step_seconds, 1);
  // 9 系数傅里叶在 k=1 的值（day=1, 81, 365 三个点）。
  EXPECT_DOUBLE_EQ(constants.Dift(1, 1), 3.823e-06);
  EXPECT_DOUBLE_EQ(constants.Dift(1, 81), 1.6676130151927258e-06);
  EXPECT_DOUBLE_EQ(constants.Dift(1, 365), 3.763884032748744e-06);
  // 逐层乘 expdz 的结构：相邻层比值就是 exp(-dz)。
  const double expdz = std::exp(-1.0 * 0.25);
  EXPECT_DOUBLE_EQ(constants.Dift(2, 81) / constants.Dift(1, 81), expdz);
  // xmue 顶层取 difk(nlev)（两分支在 eddy=1 下与 eddy=0 同形）。
  EXPECT_DOUBLE_EQ(constants.Xmue(input_.grid.Nlev() + 1, 81),
                   constants.Dift(input_.grid.Nlev(), 81));
  // eddy_dif=0 时各天逐位相同（常数廓线），且 k=1 恒为 5.0e-6。
  const tiegcm::DerivedConstants flat(input_.grid, input_.step_seconds, 0);
  EXPECT_EQ(std::bit_cast<std::uint64_t>(flat.Dift(3, 81)),
            std::bit_cast<std::uint64_t>(flat.Dift(3, 200)));
  EXPECT_EQ(std::bit_cast<std::uint64_t>(flat.Dift(1, 1)),
            std::bit_cast<std::uint64_t>(5.0e-6));
  EXPECT_EQ(std::bit_cast<std::uint64_t>(flat.Dift(1, 366)),
            std::bit_cast<std::uint64_t>(5.0e-6));
}
