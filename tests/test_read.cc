// 分解 + 读源场 + 晕区填充的对照测试。
// 依赖 config.json 引用的源历史（读入并逐点比对，再填晕区后复比）。
// 每个 MPI 秩都跑完整测试列表：集合通信必须在所有秩上发生。缺数据时全部跳过。
#include <gtest/gtest.h>
#include <mpi.h>
#include <netcdf.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "comp_ar.h"
#include "domain.h"
#include "halo.h"
#include "input.h"
#include "source.h"
#include "state.h"
#include "test_data.h"

namespace {

using tiegcm::testing::ConfigAvailable;
using tiegcm::testing::ConfigPath;
using tiegcm::testing::InputReady;
using tiegcm::testing::LoadTestInput;
using tiegcm::testing::NetcdfFile;

constexpr const char* kCompared[] = {"TN", "UN", "VN", "O2", "O1", "OP"};

// 所有秩一致地断言：任一秩 local_ok=false 则全体失败。
void AllRanksExpect(bool local_ok, const std::string& message, int line) {
  int failed = local_ok ? 0 : 1;
  int any_failed = 0;
  MPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  EXPECT_EQ(any_failed, 0) << "line " << line << ": " << message;
}

tiegcm::Field<4>* FindField(tiegcm::State* state, const std::string& name) {
  if (name == "TN") return &state->tn;
  if (name == "UN") return &state->un;
  if (name == "VN") return &state->vn;
  if (name == "O2") return &state->o2;
  if (name == "O1") return &state->o1;
  if (name == "OP") return &state->op;
  return nullptr;
}

// 读取 name 在本秩内部格点上的对照切片（时间帧 itime）。
std::vector<double> ReadReferenceSlice(const NetcdfFile& file, const char* name,
                                       size_t itime, const tiegcm::Grid& grid,
                                       const tiegcm::Domain& domain) {
  const int var_id = tiegcm::testing::VariableId(file, name);
  if (var_id < 0) return {};
  const int lon0 = domain.ReadLon0();
  const int lon1 = domain.ReadLon1(grid.Nlonp4());
  const int lat0 = domain.Lat0();
  const int lat1 = domain.Lat1();
  const int nlon = lon1 - lon0 + 1;
  const int nlat = lat1 - lat0 + 1;
  const size_t start[4] = {itime, 0, static_cast<size_t>(lat0 - 1),
                           static_cast<size_t>(lon0 - 3)};
  const size_t count[4] = {1, static_cast<size_t>(grid.Nlevp1()),
                           static_cast<size_t>(nlat),
                           static_cast<size_t>(nlon)};
  std::vector<size_t> s(std::begin(start), std::end(start));
  std::vector<size_t> c(std::begin(count), std::end(count));
  auto values = tiegcm::testing::ReadDoubleVariable(file, name, s, c);
  return values.value_or(std::vector<double>{});
}

bool HaloIsZero(const tiegcm::Field<4>& field, const tiegcm::Domain& domain,
                const tiegcm::Grid& grid, int time_level) {
  const int read_lon0 = domain.ReadLon0();
  const int read_lon1 = domain.ReadLon1(grid.Nlonp4());
  for (int k = 1; k <= grid.Nlevp1(); ++k) {
    for (int j = domain.Lat0() - 2; j <= domain.Lat1() + 2; ++j) {
      for (int i = domain.Lon0() - 2; i <= domain.Lon1() + 2; ++i) {
        const bool interior = i >= read_lon0 && i <= read_lon1 &&
                              j >= domain.Lat0() && j <= domain.Lat1();
        if (!interior && field(k, i, j, time_level) != 0.0) return false;
      }
    }
  }
  return true;
}

// 读入源场、打开对照历史，供各测试共享。
class SourceReadTest : public ::testing::Test {
 protected:
  void SetUp() override {
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &size_);
    if (!ConfigAvailable()) {
      GTEST_SKIP() << "缺少 " << ConfigPath();
    }
    auto loaded = LoadTestInput();
    ASSERT_TRUE(loaded.has_value()) << loaded.error();
    input_ = std::move(*loaded);
    if (!InputReady(input_)) {
      GTEST_SKIP() << "缺少源历史 " << input_.source.file.string();
    }

    ntask_lon_ = 1;
    ntask_lat_ = 1;
    if (size_ != 1) {
      ASSERT_TRUE(input_.mpi.has_value());
      ASSERT_EQ(input_.mpi->ntask_lon * input_.mpi->ntask_lat, size_)
          << "mpi.ntask_lat * mpi.ntask_lon 必须等于进程数";
      ntask_lon_ = input_.mpi->ntask_lon;
      ntask_lat_ = input_.mpi->ntask_lat;
    }
    auto domain =
        tiegcm::Domain::Create(input_.grid, ntask_lon_, ntask_lat_,
                               rank_ % ntask_lon_, rank_ / ntask_lon_);
    ASSERT_TRUE(domain.has_value()) << domain.error();
    domain_ = *domain;

    state_ = std::make_unique<tiegcm::State>(input_.grid, domain_->Lon0(),
                                             domain_->Lon1(), domain_->Lat0(),
                                             domain_->Lat1());
    surfaces_ =
        std::make_unique<std::array<tiegcm::Surface, 6>>(MakeSurfaces());
    auto read = tiegcm::ReadSource(input_.source.file, input_.source.start,
                                   input_.physics, input_.grid, *domain_,
                                   state_.get(), BoundariesOf(*surfaces_));
    ASSERT_TRUE(read.has_value()) << read.error();

    source_.reset(new NetcdfFile(input_.source.file));
    ASSERT_TRUE(source_->Ok()) << source_->Error();
  }

  // 六个下边界面的形状与本子域一致，顺序固定为
  // TLBC/ULBC/VLBC/TLBC_NM/ULBC_NM/VLBC_NM。
  std::array<tiegcm::Surface, 6> MakeSurfaces() const {
    const int lon0 = domain_->Lon0();
    const int lon1 = domain_->Lon1();
    const int lat0 = domain_->Lat0();
    const int lat1 = domain_->Lat1();
    std::array<tiegcm::Surface, 6> out;
    for (tiegcm::Surface& face : out) {
      face = tiegcm::Surface(lon0, lon1, lat0, lat1);
    }
    return out;
  }

  static tiegcm::SourceBoundaries BoundariesOf(
      std::array<tiegcm::Surface, 6>& surfaces) {
    return {&surfaces[0], &surfaces[1], &surfaces[2],
            &surfaces[3], &surfaces[4], &surfaces[5]};
  }

  static constexpr std::size_t kTlbc = 0;
  static constexpr std::size_t kUlbc = 1;
  static constexpr std::size_t kVlbc = 2;
  static constexpr std::size_t kTlbcNm = 3;
  static constexpr std::size_t kUlbcNm = 4;
  static constexpr std::size_t kVlbcNm = 5;

  int rank_ = 0;
  int size_ = 1;
  int ntask_lon_ = 1;
  int ntask_lat_ = 1;
  tiegcm::Input input_;
  std::optional<tiegcm::Domain> domain_;
  std::unique_ptr<tiegcm::State> state_;
  std::unique_ptr<std::array<tiegcm::Surface, 6>> surfaces_;
  std::unique_ptr<NetcdfFile> source_;
};

// 内部格点应与源历史逐点相同；晕区在读入后应为 0。
TEST_F(SourceReadTest, ReadRecoversSourceFieldsExactly) {
  for (const char* name : kCompared) {
    const tiegcm::Field<4>* field = FindField(state_.get(), name);
    ASSERT_NE(field, nullptr);
    const std::vector<double> ref =
        ReadReferenceSlice(*source_, name, 0, input_.grid, *domain_);
    ASSERT_FALSE(ref.empty()) << "对照历史缺少 " << name;

    const int lon0 = domain_->ReadLon0();
    const int lon1 = domain_->ReadLon1(input_.grid.Nlonp4());
    const int lat0 = domain_->Lat0();
    const int lat1 = domain_->Lat1();
    const int nlon = lon1 - lon0 + 1;
    const int nlev = input_.grid.Nlevp1();

    bool local_ok = true;
    for (int k = 1; k <= nlev && local_ok; ++k) {
      for (int j = lat0; j <= lat1 && local_ok; ++j) {
        for (int i = lon0; i <= lon1 && local_ok; ++i) {
          const std::size_t index =
              (static_cast<std::size_t>(k - 1) * (lat1 - lat0 + 1) +
               (j - lat0)) *
                  static_cast<std::size_t>(nlon) +
              (i - lon0);
          if ((*field)(k, i, j, state_->itp) != ref[index]) local_ok = false;
        }
      }
    }
    AllRanksExpect(local_ok, std::string(name) + " 与源场不同", __LINE__);
    AllRanksExpect(HaloIsZero(*field, *domain_, input_.grid, state_->itp),
                   std::string(name) + " 的晕区读入后应为 0", __LINE__);
  }
}

// 各秩拥有的经纬点数之和应覆盖全场。
TEST_F(SourceReadTest, DomainsTileTheWholeGlobe) {
  const int owned =
      (domain_->ReadLon1(input_.grid.Nlonp4()) - domain_->ReadLon0() + 1) *
      (domain_->Lat1() - domain_->Lat0() + 1);
  int covered = 0;
  MPI_Allreduce(&owned, &covered, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  EXPECT_EQ(covered, input_.grid.Nlon() * input_.grid.Nlat())
      << "各进程覆盖的经纬点数之和不是全场";
}

// FillHalos 之后内部格点仍与源场一致（晕区不破坏已读数据）。
TEST_F(SourceReadTest, FillHalosPreservesInterior) {
  auto halo = tiegcm::FillHalos(input_.grid, *domain_, ntask_lon_, ntask_lat_,
                                state_.get());
  ASSERT_TRUE(halo.has_value()) << halo.error();

  for (const char* name : kCompared) {
    const tiegcm::Field<4>* field = FindField(state_.get(), name);
    ASSERT_NE(field, nullptr);
    const std::vector<double> ref =
        ReadReferenceSlice(*source_, name, 0, input_.grid, *domain_);
    if (ref.empty()) {
      AllRanksExpect(false, std::string("对照历史缺少 ") + name, __LINE__);
      continue;
    }
    const int lon0 = domain_->ReadLon0();
    const int lon1 = domain_->ReadLon1(input_.grid.Nlonp4());
    const int lat0 = domain_->Lat0();
    const int lat1 = domain_->Lat1();
    const int nlon = lon1 - lon0 + 1;
    const int nlev = input_.grid.Nlevp1();
    bool local_ok = true;
    for (int k = 1; k <= nlev && local_ok; ++k) {
      for (int j = lat0; j <= lat1 && local_ok; ++j) {
        for (int i = lon0; i <= lon1 && local_ok; ++i) {
          const std::size_t index =
              (static_cast<std::size_t>(k - 1) * (lat1 - lat0 + 1) +
               (j - lat0)) *
                  static_cast<std::size_t>(nlon) +
              (i - lon0);
          if ((*field)(k, i, j, state_->itp) != ref[index]) local_ok = false;
        }
      }
    }
    AllRanksExpect(local_ok, std::string("晕区之后 ") + name + " 与源场不同",
                   __LINE__);
  }
}

// 单进程经度周期点：首两列 = 尾部周期列（跨极/经度回绕）。
TEST_F(SourceReadTest, LongitudePeriodicColumnsMatch) {
  auto halo = tiegcm::FillHalos(input_.grid, *domain_, ntask_lon_, ntask_lat_,
                                state_.get());
  ASSERT_TRUE(halo.has_value()) << halo.error();

  const tiegcm::Field<4>& tn = state_->tn;
  const int nlev = input_.grid.Nlevp1();
  bool local_ok = true;
  if (ntask_lon_ == 1) {
    for (int j = domain_->Lat0(); j <= domain_->Lat1() && local_ok; ++j) {
      for (int k = 1; k <= nlev && local_ok; ++k) {
        if (tn(k, 1, j, state_->itp) !=
                tn(k, input_.grid.Nlon() + 1, j, state_->itp) ||
            tn(k, 2, j, state_->itp) !=
                tn(k, input_.grid.Nlon() + 2, j, state_->itp) ||
            tn(k, input_.grid.Nlonp4() - 1, j, state_->itp) !=
                tn(k, 3, j, state_->itp) ||
            tn(k, input_.grid.Nlonp4(), j, state_->itp) !=
                tn(k, 4, j, state_->itp)) {
          local_ok = false;
        }
      }
    }
  }
  AllRanksExpect(local_ok, "单进程经度周期点不一致", __LINE__);

  // 对面经度公式在 nlonp4=148 上的已知值。
  if (input_.grid.Nlonp4() == 148) {
    EXPECT_EQ(tiegcm::OppositeLongitude(1, 148), 73);
  }
}

// 开关关掉时 Fortran 的读取器**不读文件**：rdf4d 把 POTEN（dynamo<=0）以及 HE
// 与 HE_NM（calc_helium<=0）整块清零后返回（nchist.F:1053-1070）；readsource
// 接着看到氦还是 field_initval（0，fields.F:24），就把 he 与 he_nm 钳成
// pshelb=0.1154e-5（lbc.F:36）——全数组操作，两个时间层与晕区都算
// （rdsource.F:178-183）。少这一步，降级位形的顶层就多出氦：cpktkm 里氦的系数
// 最大（cp 的 5/4、kt 的 299），350 km 以上把 cp/kt 抬高 1.4 倍，而 km 的四个
// 系数 4.03/3.9/3.84/3.42 几乎相等、且 po2+po1+phe+pn2≡1，所以 km 一位都不动
// ——这个偏差在单步对拍里藏了一整个 WP，是 CP/KT/KM 探针把它暴露出来的。
TEST_F(SourceReadTest, DisabledSwitchesSuppressTheirSourceVariables) {
  constexpr double kPshelb = 0.1154e-5;
  const int nlev = input_.grid.Nlevp1();
  const int read_lon0 = domain_->ReadLon0();
  const int read_lon1 = domain_->ReadLon1(input_.grid.Nlonp4());

  // 前提：源场本身带非常数的氦与非零电位，否则下面的断言是空的。
  bool helium_varies = false;
  bool poten_nonzero = false;
  for (int k = 1; k <= nlev; ++k) {
    for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
      for (int i = read_lon0; i <= read_lon1; ++i) {
        if (state_->he(k, i, j, state_->itp) != kPshelb) helium_varies = true;
        if (state_->poten(k, i, j, state_->itp) != 0.0) poten_nonzero = true;
      }
    }
  }
  AllRanksExpect(helium_varies, "源场的 HE 处处都是 pshelb，这条用例没有内容",
                 __LINE__);
  AllRanksExpect(poten_nonzero, "源场的 POTEN 全是 0，这条用例没有内容",
                 __LINE__);

  tiegcm::PhysicsSpec suppressed = input_.physics;
  suppressed.calc_helium = false;
  suppressed.dynamo = false;
  tiegcm::State other(input_.grid, domain_->Lon0(), domain_->Lon1(),
                      domain_->Lat0(), domain_->Lat1());
  std::array<tiegcm::Surface, 6> other_surfaces = MakeSurfaces();
  auto read = tiegcm::ReadSource(input_.source.file, input_.source.start,
                                 suppressed, input_.grid, *domain_, &other,
                                 BoundariesOf(other_surfaces));
  ASSERT_TRUE(read.has_value()) << read.error();

  bool helium_clamped = true;
  bool poten_zero = true;
  for (int t = 0; t <= 1; ++t) {
    for (int k = 1; k <= nlev; ++k) {
      for (int j = domain_->Lat0() - 2; j <= domain_->Lat1() + 2; ++j) {
        for (int i = domain_->Lon0() - 2; i <= domain_->Lon1() + 2; ++i) {
          if (other.he(k, i, j, t) != kPshelb ||
              other.he_nm(k, i, j, t) != kPshelb) {
            helium_clamped = false;
          }
          if (other.poten(k, i, j, t) != 0.0) poten_zero = false;
        }
      }
    }
  }
  AllRanksExpect(helium_clamped,
                 "calc_helium=0 时 HE 与 HE_NM 应整块等于 pshelb，含晕区与另"
                 "一个时间层（rdsource.F:178-183）",
                 __LINE__);
  AllRanksExpect(poten_zero, "dynamo=0 时 POTEN 应整块为 0（nchist.F:1053）",
                 __LINE__);
}

// 经度列映射本身。下面那条逐点对拍抓不到它：这份源历史的六个面全是常数
// （TLBC/TLBC_NM 恒 181 K、ULBC/VLBC 全 0，实测 min=max），把偏移 3 改成 2 或 4
// 之后逐点对拍一位不差。所以这里用字面量的表把映射钉死——期望值不是用同一个
// 公式算出来的，改了源码里的常数就会露出来。
TEST(SourceBoundaryColumn, FileSliceStartsAtModelColumnThree) {
  constexpr int nlon = 144;  // 2.5° 全球经度数，与 runs/oneday 的源历史一致
  // 文件里 nlon 列对应模型列 3..nlon+2（周期点不在文件里）。
  EXPECT_EQ(tiegcm::SourceBoundaryColumn(3, nlon), 0);
  EXPECT_EQ(tiegcm::SourceBoundaryColumn(4, nlon), 1);
  EXPECT_EQ(tiegcm::SourceBoundaryColumn(145, nlon), 142);
  EXPECT_EQ(tiegcm::SourceBoundaryColumn(146, nlon), 143);
  // 周期复制列绕回同一圈：1、2 是 nlon+1、nlon+2 的复制，nlon+3、nlon+4 是
  // 3、4 的复制——这就是 mp_periodic_f2d 换进来的那几列。
  EXPECT_EQ(tiegcm::SourceBoundaryColumn(1, nlon), 142);
  EXPECT_EQ(tiegcm::SourceBoundaryColumn(2, nlon), 143);
  EXPECT_EQ(tiegcm::SourceBoundaryColumn(147, nlon), 0);
  EXPECT_EQ(tiegcm::SourceBoundaryColumn(148, nlon), 1);
  // 逐列单调，且周期列与它复制的原列同值。
  for (int i = 3; i <= nlon + 2; ++i) {
    EXPECT_EQ(tiegcm::SourceBoundaryColumn(i, nlon), i - 3) << "i=" << i;
    EXPECT_EQ(tiegcm::SourceBoundaryColumn(i - nlon, nlon),
              tiegcm::SourceBoundaryColumn(i, nlon))
        << "i=" << i - nlon;
    EXPECT_EQ(tiegcm::SourceBoundaryColumn(i + nlon, nlon),
              tiegcm::SourceBoundaryColumn(i, nlon))
        << "i=" << i + nlon;
  }
}

// 六个下边界面（TLBC/ULBC/VLBC 与三个 *_NM）。Fortran 分两步：nc_rdhist 里的
// rdlbc 读子域（nchist.F:816-828），rdsource 再 mp_periodic_f2d 补两端任务的
// 周期列（rdsource.F:120-140）。我们让每个任务读满整圈经度、按
// gindex=(i-3) mod nlon 取列，两步并成一步，也不需要 MPI。
//
// 这一档是 2026-10-15 补的：在此之前 C++ 侧从来没读过这六个面，tlbc 一直是 0，
// 而 chapman 的 ti(1,:)=tlbc 进去之后 rtrp=sqrt(rp·γ/ti)=inf，再乘上大天顶角
// 渐近式给出的 0 就变成 NaN——sco2/sco1/scn2 的最低层在周期列上全 NaN，一路带到
// qrj 的 qo2p/qn2p/qnp/qnop 与 elden 的 ne/nplus/n2p/nop。它藏了三个 WP，是
// elden 接线时把进程直接 abort 才暴露的（std::polar 的 rho>=0 断言）。
//
// 这条用例管的是「读没读、名字对不对得上」，不管经度怎么映射（那由上面那条
// 表测试钉）：数据本身在经度上是平的。
TEST_F(SourceReadTest, LowerBoundariesComeFromTheSourceFile) {
  const char* names[6] = {"TLBC",    "ULBC",    "VLBC",
                          "TLBC_NM", "ULBC_NM", "VLBC_NM"};
  const int lat0 = domain_->Lat0();
  const int lat1 = domain_->Lat1();
  const int nlon = input_.grid.Nlon();
  const std::size_t frame = 0;  // 源历史只有起始这一帧

  for (int n = 0; n < 6; ++n) {
    const std::vector<size_t> start = {frame, static_cast<size_t>(lat0 - 1), 0};
    const std::vector<size_t> count = {1, static_cast<size_t>(lat1 - lat0 + 1),
                                       static_cast<size_t>(nlon)};
    auto values =
        tiegcm::testing::ReadDoubleVariable(*source_, names[n], start, count);
    ASSERT_TRUE(values.has_value()) << values.error();
    const std::vector<double>& ref = *values;
    const tiegcm::Surface& face = (*surfaces_)[static_cast<std::size_t>(n)];

    // 整圈经度都读，所以周期列也要判：模型列 i 对应文件里的 (i-3) mod nlon，
    // i=1、2 回绕到 nlon+1、nlon+2，i=nlonp3、nlonp4 回绕到 3、4。这一条在
    // 多进程时尤其重要——两端任务拥有的周期列，其数据来自另一个任务的经度段，
    // 而这里每个任务都读满整圈，所以对拍与任务怎么切无关。
    bool local_ok = true;
    for (int j = lat0; j <= lat1 && local_ok; ++j) {
      for (int i = domain_->Lon0(); i <= domain_->Lon1() && local_ok; ++i) {
        const int shifted = (i - 3) % nlon;
        const std::size_t column =
            static_cast<std::size_t>((shifted + nlon) % nlon);
        const std::size_t index = static_cast<std::size_t>(j - lat0) *
                                      static_cast<std::size_t>(nlon) +
                                  column;
        if (face(i, j) != ref[index]) local_ok = false;
      }
    }
    AllRanksExpect(local_ok,
                   std::string(names[n]) +
                       " 与本帧源历史逐列不符（rdlbc 加 mp_periodic_f2d，"
                       "nchist.F:816-828、rdsource.F:120-140）",
                   __LINE__);
  }

  // 非空判定：noE 的源历史里 TLBC 恒为 181 K、TLBC_NM 也是 181 K，ULBC/VLBC
  // 才是 0。所以「TLBC 整块非零」既证明这次读取真的发生了，也把 TLBC 与
  // ULBC/VLBC 的名字对调钉住（对调之后 TLBC 就全是 0 了）。
  const tiegcm::Surface& tlbc = (*surfaces_)[SourceReadTest::kTlbc];
  const tiegcm::Surface& tlbc_nm = (*surfaces_)[SourceReadTest::kTlbcNm];
  bool tlbc_nonzero = true;
  bool tlbc_nm_nonzero = true;
  bool tlbc_matches_nm = true;
  for (int j = lat0; j <= lat1; ++j) {
    for (int i = domain_->Lon0(); i <= domain_->Lon1(); ++i) {
      if (tlbc(i, j) == 0.0) tlbc_nonzero = false;
      if (tlbc_nm(i, j) == 0.0) tlbc_nm_nonzero = false;
      // 起始帧上 Fortran 的 tlbc 与 tlbc_nm 都是
      // 181（源文件里就是同一个常数），这一步之后两者才由 dt.F:411 分开。
      if (tlbc(i, j) != tlbc_nm(i, j)) tlbc_matches_nm = false;
    }
  }
  AllRanksExpect(tlbc_nonzero, "TLBC 整块为 0，说明下边界根本没读进来",
                 __LINE__);
  AllRanksExpect(tlbc_nm_nonzero, "TLBC_NM 整块为 0（duv.F:231 要读它）",
                 __LINE__);
  AllRanksExpect(tlbc_matches_nm, "起始帧的 TLBC 与 TLBC_NM 应当相同",
                 __LINE__);
}

// 把文件里若干整型/浮点变量的值整体写成 0（保留变量本身）。返回失败原因。
bool ZeroVariables(const std::filesystem::path& path,
                   const std::vector<std::string>& names, std::string* error) {
  int ncid = -1;
  if (nc_open(path.c_str(), NC_WRITE, &ncid) != NC_NOERR) {
    *error = "无法以写模式打开 " + path.string();
    return false;
  }
  for (const std::string& name : names) {
    int var = 0;
    if (nc_inq_varid(ncid, name.c_str(), &var) != NC_NOERR) {
      *error = "文件里没有 " + name;
      nc_close(ncid);
      return false;
    }
    int ndims = 0;
    nc_inq_varndims(ncid, var, &ndims);
    int dims[NC_MAX_VAR_DIMS] = {};
    nc_inq_vardimid(ncid, var, dims);
    std::size_t total = 1;
    for (int d = 0; d < ndims; ++d) {
      std::size_t length = 0;
      nc_inq_dimlen(ncid, dims[d], &length);
      total *= length;
    }
    const std::vector<double> zeros(total, 0.0);
    if (nc_put_var_double(ncid, var, zeros.data()) != NC_NOERR) {
      *error = "无法清零 " + name;
      nc_close(ncid);
      return false;
    }
  }
  if (nc_close(ncid) != NC_NOERR) {
    *error = "无法关闭 " + path.string();
    return false;
  }
  return true;
}

// 三条「整块为 0 才顶替」的兜底（rdsource.F:156-183）。本算例的源历史三处都
// 非零，所以正常读取走不到它们——用一份 HE/AR/N2D_NM 被清零的副本把分支逼出来。
// calc_helium 特意置真，否则氦会被开关那一步直接填掉，测不到「文件里没有」这条。
TEST_F(SourceReadTest, ZeroedOptionalSourceFieldsFallBackToFortranDefaults) {
  constexpr double kPshelb = 0.1154e-5;
  const auto path = tiegcm::testing::ScratchDir() /
                    ("source_zeroed_np" + std::to_string(size_) + ".nc");
  std::string prepare_error;
  bool prepared = false;
  if (rank_ == 0) {
    std::error_code ec;
    std::filesystem::copy_file(
        input_.source.file, path,
        std::filesystem::copy_options::overwrite_existing, ec);
    prepared = !ec;
    if (!prepared) {
      prepare_error = ec.message();
    } else {
      prepared = ZeroVariables(path, {"HE", "HE_NM", "AR", "AR_NM", "N2D_NM"},
                               &prepare_error);
    }
  }
  int ok = prepared ? 1 : 0;
  MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
  ASSERT_EQ(ok, 1) << (rank_ == 0 ? prepare_error : "0 号秩准备零化源场失败");
  MPI_Barrier(MPI_COMM_WORLD);

  tiegcm::PhysicsSpec with_helium = input_.physics;
  with_helium.calc_helium = true;
  tiegcm::State state(input_.grid, domain_->Lon0(), domain_->Lon1(),
                      domain_->Lat0(), domain_->Lat1());
  std::array<tiegcm::Surface, 6> surfaces = MakeSurfaces();
  const std::vector<double> profile = tiegcm::ArgonGlcmProfile(input_.grid);
  auto read =
      tiegcm::ReadSource(path, input_.source.start, with_helium, input_.grid,
                         *domain_, &state, BoundariesOf(surfaces), profile);
  int read_ok = read.has_value() ? 1 : 0;
  int any_read_failed = 0;
  MPI_Allreduce(&read_ok, &any_read_failed, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  std::string read_error;
  if (!read) {
    read_error = read.error();
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank_ == 0) {
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
  }
  ASSERT_EQ(any_read_failed, 1) << read_error;

  const int lon0 = domain_->ReadLon0();
  const int lon1 = domain_->ReadLon1(input_.grid.Nlonp4());
  const int nlev = input_.grid.Nlevp1();
  bool helium_filled = true;
  bool argon_filled = true;
  bool n2d_nm_copied = true;
  bool n2d_nonzero = false;
  for (int t = 0; t <= 1; ++t) {
    for (int k = 1; k <= nlev; ++k) {
      for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
        for (int i = lon0; i <= lon1; ++i) {
          if (state.he(k, i, j, t) != kPshelb ||
              state.he_nm(k, i, j, t) != kPshelb) {
            helium_filled = false;
          }
          if (state.ar(k, i, j, t) !=
                  profile[static_cast<std::size_t>(k - 1)] ||
              state.ar_nm(k, i, j, t) !=
                  profile[static_cast<std::size_t>(k - 1)]) {
            argon_filled = false;
          }
          if (state.n2d_nm(k, i, j, t) != state.n2d(k, i, j, t)) {
            n2d_nm_copied = false;
          }
          if (state.n2d(k, i, j, t) != 0.0) {
            n2d_nonzero = true;
          }
        }
      }
    }
  }
  AllRanksExpect(n2d_nonzero, "源场的 N2D 全是 0，N2D_NM 的兜底无从判断",
                 __LINE__);
  AllRanksExpect(helium_filled,
                 "HE/HE_NM 没有在整块为 0 时填成 pshelb（rdsource.F:178-183）",
                 __LINE__);
  AllRanksExpect(argon_filled,
                 "AR/AR_NM 没有用 ar_glbm 廓线顶上（rdsource.F:165-172）",
                 __LINE__);
  AllRanksExpect(n2d_nm_copied,
                 "N2D_NM 没有在整块为 0 时抄成 N2D（rdsource.F:156-160）",
                 __LINE__);
}

}  // namespace
