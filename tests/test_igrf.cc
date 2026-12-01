// IGRF 系数表的等价性：C++ 从官方系数文件重建 apex 的 gb/gv，逐系数比对
// tiegcm/src/apex.F90::cofrm 写死那张表的输出。换 IGRF 世代时这条测试是门禁。
//
// 必须说明的一处精度差：apex 的 DGRF-2020 列只抄到 0.1 nT，而且不是严格四舍五入
// （官方 g(2,2)=1676.85 抄成 1676.8、g(10,1)=-6.25 抄成 -6.2，共 5 项差 0.1 nT），
// 2025 列与长期变化列则与官方逐字一致。所以 2015.0 以前两边应逐位可比；之后
// 差值来自 apex 自己的数据精度，并被 apex 的高阶归一化因子放大到 gb 尺度。
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <optional>
#include <string>
#include <vector>

#include "apex.h"
#include "igrf.h"
#include "test_data.h"

extern "C" {
// cpp/fortran/cofrm_ref.F90：把 apex::cofrm 的 gb/gv 原样拷出来。
void tiegcm_cofrm(double date, double* gb, double* gv, int ncoef);
void tiegcm_cofrm_ncoef(int* ncoef);
}

namespace {

using tiegcm::ApexCoefficients;
using tiegcm::IgrfTable;
using tiegcm::kApexCoefSize;
using tiegcm::kApexMaxDegree;
using tiegcm::testing::IgrfCoeffsPath;

// 该日期在 Fortran 里给到的最高阶（cofrm 的 nmx 分支）。date<1995 时 cofrm 只写
// gb/gv 的前 121 项，其后是模块里上次调用的残留，不能比对。
int ReferenceNmax(double date) { return date < 1995.0 ? 10 : 13; }

// 系数个数 = nmax*(nmax+2)，再加 Fortran 的 gb(1) 占位。
std::size_t CoefPrefix(int nmax) {
  return 1 + static_cast<std::size_t>(nmax) * static_cast<std::size_t>(nmax + 2);
}

std::size_t EpochIndex(const IgrfTable& table, double epoch) {
  const std::span<const double> epochs = table.epochs();
  const auto found = std::ranges::find(epochs, epoch);
  EXPECT_NE(found, epochs.end()) << "历元 " << epoch << " 不在表里";
  return static_cast<std::size_t>(found - epochs.begin());
}

struct Drift {
  double absolute = 0.0;
  std::string where;
};

// 在 step ∈ [first_step, last_step]（date = 1900 + 0.25*step）上比对两边的 gb/gv。
// 返回 void 是为了能在里面用 ASSERT_*。
void CompareAgainstCofrm(const IgrfTable& table, int first_step, int last_step,
                         Drift* drift) {
  for (int step = first_step; step <= last_step; ++step) {
    const double date = 1900.0 + static_cast<double>(step) * 0.25;
    std::vector<double> ref_gb(kApexCoefSize, 0.0);
    std::vector<double> ref_gv(kApexCoefSize, 0.0);
    tiegcm_cofrm(date, ref_gb.data(), ref_gv.data(), kApexCoefSize);

    auto result = ApexCoefficients(table, date);
    ASSERT_TRUE(result.has_value()) << date << ": " << result.error();
    const auto& mine = *result;
    ASSERT_EQ(mine.nmax, ReferenceNmax(date)) << date;

    const std::size_t prefix = CoefPrefix(mine.nmax);
    for (std::size_t i = 0; i < prefix; ++i) {
      const double gb_abs = std::abs(mine.gb[i] - ref_gb[i]);
      const double gv_abs = std::abs(mine.gv[i] - ref_gv[i]);
      const bool is_gb = gb_abs >= gv_abs;
      const double worst = is_gb ? gb_abs : gv_abs;
      if (worst > drift->absolute) {
        drift->absolute = worst;
        drift->where = std::format("{:.2f} {}[{}]: C++ {:.12g} vs Fortran {:.12g}",
                                   date, is_gb ? "gb" : "gv", i,
                                   is_gb ? mine.gb[i] : mine.gv[i],
                                   is_gb ? ref_gb[i] : ref_gv[i]);
      }
    }
    // 高于该历元可用阶的部分，本模块明确清零，不留 Fortran 模块里的残留。
    for (std::size_t i = prefix; i < static_cast<std::size_t>(kApexCoefSize); ++i) {
      ASSERT_DOUBLE_EQ(mine.gb[i], 0.0) << date << " gb[" << i << "]";
      ASSERT_DOUBLE_EQ(mine.gv[i], 0.0) << date << " gv[" << i << "]";
    }
  }
}

class IgrfTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto loaded = IgrfTable::Load(IgrfCoeffsPath());
    ASSERT_TRUE(loaded.has_value()) << "读 IGRF 系数文件失败：" << loaded.error();
    table_ = std::move(*loaded);
  }

  std::optional<IgrfTable> table_;
};

TEST_F(IgrfTest, LoadsOfficialIgrf14Table) {
  const IgrfTable& table = *table_;
  EXPECT_EQ(table.nmax(), kApexMaxDegree);
  EXPECT_EQ(table.generation(), "IGRF-14");
  EXPECT_EQ(table.epochs().size(), 26U);
  EXPECT_DOUBLE_EQ(table.first_epoch(), 1900.0);
  EXPECT_DOUBLE_EQ(table.last_epoch(), 2025.0);

  int ncoef = 0;
  tiegcm_cofrm_ncoef(&ncoef);
  EXPECT_EQ(ncoef, kApexCoefSize) << "apex 的 gb/gv 尺寸与本模块不一致";

  // 钉住几个已知值，保证解析没有把列读错位。
  const std::size_t e2025 = EpochIndex(table, 2025.0);
  EXPECT_DOUBLE_EQ(table.g(e2025, 1, 0), -29350.0);
  EXPECT_DOUBLE_EQ(table.g(e2025, 1, 1), -1410.3);
  EXPECT_DOUBLE_EQ(table.h(e2025, 1, 1), 4545.5);
  EXPECT_DOUBLE_EQ(table.g(e2025, 12, 11), -1.2);
  EXPECT_DOUBLE_EQ(table.h(e2025, 12, 11), 0.1);
  const std::size_t e2020 = EpochIndex(table, 2020.0);
  EXPECT_DOUBLE_EQ(table.g(e2020, 2, 2), 1676.85);
  EXPECT_DOUBLE_EQ(table.h(e2020, 12, 11), -0.04);

  // 各历元非零的最高阶：11 阶以上从 2000.0 才有值（1995.0 的全是 0），
  // 长期变化只到 8 阶。
  EXPECT_EQ(table.epoch_nmax(EpochIndex(table, 1990.0)), 10);
  EXPECT_EQ(table.epoch_nmax(EpochIndex(table, 1995.0)), 10);
  EXPECT_EQ(table.epoch_nmax(EpochIndex(table, 2000.0)), 13);
  EXPECT_EQ(table.epoch_nmax(e2025), 13);
  EXPECT_TRUE(table.has_secular_variation());
  EXPECT_DOUBLE_EQ(table.sv_g(1, 0), 12.6);
  EXPECT_EQ(table.sv_nmax(), 8);
}

TEST_F(IgrfTest, MatchesFortranCofrmWhereApexTableIsExact) {
  // 1900.00..2015.00：apex 的表与官方文件同精度，最大偏差只是插值权重的舍入
  // 噪声（实测 ~5e-11；个别完全相消的项残差 ~1e-14）。
  Drift drift;
  CompareAgainstCofrm(*table_, 0, 460, &drift);
  EXPECT_LT(drift.absolute, 1.0e-9)
      << "最大绝对偏差 " << drift.absolute << "：" << drift.where;
}

TEST_F(IgrfTest, DiffersFromFortranCofrmOnlyByApexTablePrecisionAfter2015) {
  // 2015.25..2035.00：差值来自 apex 的 2020 列（见文件头），实测 ~1e1。
  // 1e3 的上限足以兜住真正的移植错误（阶次错位、归一化因子写反等）。
  Drift drift;
  CompareAgainstCofrm(*table_, 461, 540, &drift);
  EXPECT_LT(drift.absolute, 1.0e3)
      << "最大绝对偏差 " << drift.absolute << "：" << drift.where;
}

TEST_F(IgrfTest, NotesLinearExtrapolationPastLastEpoch) {
  auto at_2025 = ApexCoefficients(*table_, 2025.0);
  ASSERT_TRUE(at_2025.has_value());
  EXPECT_TRUE(at_2025->note.empty()) << at_2025->note;

  auto at_2028 = ApexCoefficients(*table_, 2028.0);
  ASSERT_TRUE(at_2028.has_value());
  EXPECT_NE(at_2028->note.find("外推"), std::string::npos) << at_2028->note;

  // 长期变化只承诺 5 年（到 2030.0），再往来越界但仍给值，并说明理由。
  auto at_2032 = ApexCoefficients(*table_, 2032.0);
  ASSERT_TRUE(at_2032.has_value());
  EXPECT_NE(at_2032->note.find("适用区间"), std::string::npos) << at_2032->note;
}

TEST(IgrfTableLoad, RejectsUnusableDatesAndFiles) {
  auto table = IgrfTable::Load(tiegcm::testing::IgrfCoeffsPath());
  ASSERT_TRUE(table.has_value()) << table.error();

  auto before = ApexCoefficients(*table, 1899.0);
  ASSERT_FALSE(before.has_value());
  EXPECT_NE(before.error().find("早于"), std::string::npos) << before.error();

  auto missing = IgrfTable::Load("/definitely/not/here/igrf.txt");
  ASSERT_FALSE(missing.has_value());
  EXPECT_NE(missing.error().find("打不开"), std::string::npos) << missing.error();
}

// 配置项 magnetic.igrf_coeffs -> 系数文件 -> 后端注入这一段链路。
TEST(IgrfConfig, ExampleConfigPointsAtUsableCoeffsFile) {
  auto input = tiegcm::testing::LoadTestInput();
  ASSERT_TRUE(input.has_value()) << input.error();
  ASSERT_TRUE(input->magnetic.has_value()) << "一天算例配置里没有 magnetic 段";

  tiegcm::ApexFortranBackend backend;
  auto generation = backend.UseIgrfFile(input->magnetic->igrf_coeffs);
  ASSERT_TRUE(generation.has_value())
      << input->magnetic->igrf_coeffs.string() << ": " << generation.error();
  EXPECT_EQ(*generation, "IGRF-14");

  auto broken = backend.UseIgrfFile("cpp/data/igrf/not_a_file.txt");
  ASSERT_FALSE(broken.has_value());
  EXPECT_NE(broken.error().find("打不开"), std::string::npos) << broken.error();
}

}  // namespace
