// 写主历史：写出后重开，坐标/mtime/字段应与源场逐点一致；两帧与多帧追加、时间层
// 形参、换卷重建与缺变量的拒绝见后面几条。
// 依赖 config.json 与源历史；缺数据时跳过。写出落在构建目录的 scratch 下。
#include <gtest/gtest.h>
#include <mpi.h>
#include <netcdf.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "domain.h"
#include "halo.h"
#include "history.h"
#include "input.h"
#include "loop.h"
#include "model_time.h"
#include "primary.h"
#include "source.h"
#include "state.h"
#include "test_data.h"

namespace {

using tiegcm::testing::ConfigAvailable;
using tiegcm::testing::ConfigPath;
using tiegcm::testing::DimensionLength;
using tiegcm::testing::InputReady;
using tiegcm::testing::LoadTestInput;
using tiegcm::testing::NetcdfFile;
using tiegcm::testing::ReadDoubleVariable;
using tiegcm::testing::ReadIntVariable;
using tiegcm::testing::VariableId;

// 源历史里可作为 4 维场写出的候选短名。
constexpr const char* kCandidates[] = {
    "TN",      "UN",     "VN",     "O2",    "O1",    "HE",    "OP",    "N2D",
    "N4S",     "NO",     "AR",     "TI",    "TE",    "NE",    "OMEGA", "O2P",
    "Z",       "POTEN",  "TN_NM",  "UN_NM", "VN_NM", "O2_NM", "O1_NM", "HE_NM",
    "OP_NM",   "N2D_NM", "N4S_NM", "NO_NM", "AR_NM", "MBAR",  "BARM",  "XNMBAR",
    "XNMBARI", "SCHT",   "SCHTI",  "VC"};

// 用于逐字段回读比对的短名子集。
constexpr const char* kCompared[] = {"TN", "UN", "VN", "O2", "O1", "OP"};

void AllRanksExpect(bool local_ok, const std::string& message, int line) {
  int failed = local_ok ? 0 : 1;
  int any_failed = 0;
  MPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  EXPECT_EQ(any_failed, 0) << "line " << line << ": " << message;
}

std::vector<std::string> FieldsInSource(const NetcdfFile& file) {
  std::vector<std::string> names;
  for (const char* name : kCandidates) {
    if (VariableId(file, name) >= 0) names.emplace_back(name);
  }
  return names;
}

class PrimaryWriteTest : public ::testing::Test {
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
      ASSERT_EQ(input_.mpi->ntask_lon * input_.mpi->ntask_lat, size_);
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
    // 写测试不关心下边界，但 ReadSource 现在要求六个面，给六个一次性面。
    std::array<tiegcm::Surface, 6> faces;
    for (tiegcm::Surface& face : faces) {
      face = tiegcm::Surface(domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
                             domain_->Lat1());
    }
    auto read = tiegcm::ReadSource(
        input_.source.file, input_.source.start, input_.physics, input_.grid,
        *domain_, state_.get(),
        tiegcm::SourceBoundaries{&faces[0], &faces[1], &faces[2], &faces[3],
                                 &faces[4], &faces[5]});
    ASSERT_TRUE(read.has_value()) << read.error();
    auto halo = tiegcm::FillHalos(input_.grid, *domain_, ntask_lon_, ntask_lat_,
                                  state_.get());
    ASSERT_TRUE(halo.has_value()) << halo.error();

    source_.reset(new NetcdfFile(input_.source.file));
    ASSERT_TRUE(source_->Ok()) << source_->Error();
    names_ = FieldsInSource(*source_);

    // 每个测试写各自的文件名，避免 ctest 并行运行时相互覆盖。
    output_ = tiegcm::testing::ScratchDir() /
              (std::string("cpp_prim_") +
               ::testing::UnitTest::GetInstance()->current_test_info()->name() +
               "_" + std::to_string(size_) + "proc.nc");
  }

  void TearDown() override {
    if (rank_ == 0 && !output_.empty()) {
      std::filesystem::remove(output_);
    }
  }

  // 回读文件里 name 的整场，与源历史整场逐点比对。
  bool FieldMatchesSource(const NetcdfFile& written, const char* name) {
    if (VariableId(written, name) < 0) return false;
    auto from_written = ReadDoubleVariable(written, name);
    auto from_source = ReadDoubleVariable(*source_, name);
    if (!from_written || !from_source) return false;
    if (from_written->size() != from_source->size()) return false;
    for (std::size_t i = 0; i < from_source->size(); ++i) {
      if ((*from_written)[i] != (*from_source)[i]) return false;
    }
    return true;
  }

  // 把某个场在给定时间层上铺成「每个点都不一样」的解析值：
  // v = offset + k + 1e-3·i_model + 1e-6·j。offset 唯一的用途是让两层可区分——
  // 判「写出读的是哪一层」不能靠源场本身（两层可能逐位相同）。
  void FillAnalytic(tiegcm::Field<4>& field, int level, double offset) {
    for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
      for (int i = domain_->Lon0(); i <= domain_->Lon1(); ++i) {
        for (int k = 1; k <= input_.grid.Nlevp1(); ++k) {
          field(k, i, j, level) =
              offset + static_cast<double>(k) + 1.0e-3 * i + 1.0e-6 * j;
        }
      }
    }
  }

  // 读文件里第 record 帧的 TN，与「模型下标 → 解析值」那份独立重述逐点比。
  // 文件下标与模型下标的对应由写出侧决定：列 i_model 落在文件第 i_model-3 列
  //（PutSlab 的 start[3]=lon0-3），纬 j_model 落在第 j_model-1 个（start[2]=
  // Lat0-1）。这里把两套下标各自写清楚，是「测的是映射而不是巧合」的那一半。
  bool RecordMatchesAnalytic(const NetcdfFile& file, std::size_t record,
                             double offset, std::string* detail) {
    const int nlev = input_.grid.Nlevp1();
    const int nlat = input_.grid.Nlat();
    const int nlon = input_.grid.Nlon();
    const size_t start[4] = {record, 0, 0, 0};
    const size_t count[4] = {1, static_cast<size_t>(nlev),
                             static_cast<size_t>(nlat),
                             static_cast<size_t>(nlon)};
    auto values = ReadDoubleVariable(file, "TN", start, count);
    if (!values) {
      *detail = values.error();
      return false;
    }
    for (int k = 1; k <= nlev; ++k) {
      for (int j = 1; j <= nlat; ++j) {
        for (int i = 1; i <= nlon; ++i) {
          // 文件第 i 列（1 基）对应模型列 i+2：start[3]=lon0-3 意味着 0 基的文件
          // 列号 = i_model-3，于是 1 基的 i = i_model-2。
          const double want =
              offset + static_cast<double>(k) + 1.0e-3 * (i + 2) + 1.0e-6 * j;
          const std::size_t index = (static_cast<std::size_t>(k - 1) *
                                         static_cast<std::size_t>(nlat) +
                                     static_cast<std::size_t>(j - 1)) *
                                        static_cast<std::size_t>(nlon) +
                                    static_cast<std::size_t>(i - 1);
          if ((*values)[index] != want) {
            *detail = "第 " + std::to_string(record) + " 帧在 (k,i,j)=(" +
                      std::to_string(k) + ',' + std::to_string(i) + ',' +
                      std::to_string(j) + ") 期望 " + std::to_string(want) +
                      " 实得 " + std::to_string((*values)[index]);
            return false;
          }
        }
      }
    }
    return true;
  }

  int rank_ = 0;
  int size_ = 1;
  int ntask_lon_ = 1;
  int ntask_lat_ = 1;
  tiegcm::Input input_;
  std::optional<tiegcm::Domain> domain_;
  std::unique_ptr<tiegcm::State> state_;
  std::unique_ptr<NetcdfFile> source_;
  std::vector<std::string> names_;
  std::filesystem::path output_;
};

TEST_F(PrimaryWriteTest, SourceHasWritableFourDimensionalFields) {
  AllRanksExpect(!names_.empty(), "源历史中没有可写的 4 维场", __LINE__);
}

// 写出后重开：维度、坐标、mtime 应与网格/起始时刻一致。
TEST_F(PrimaryWriteTest, WrittenFrameCoordinatesAndMtimeMatchGrid) {
  ASSERT_FALSE(names_.empty());
  auto wrote = tiegcm::WritePrimaryFrame(
      output_, input_.grid, *domain_, ntask_lon_, ntask_lat_,
      input_.source.start, names_, *state_, state_->itp, true);
  ASSERT_TRUE(wrote.has_value()) << wrote.error();
  MPI_Barrier(MPI_COMM_WORLD);  // 写出与读回之间所有秩同步。

  const NetcdfFile written(output_);
  if (!written.Ok()) {
    AllRanksExpect(false, written.Error(), __LINE__);
    return;
  }

  const tiegcm::Grid& grid = input_.grid;
  struct Dim {
    const char* name;
    int expected;
    double (tiegcm::Grid::*at)(int) const;
  };
  const Dim dims[] = {{"lon", grid.Nlon(), &tiegcm::Grid::Glon},
                      {"lat", grid.Nlat(), &tiegcm::Grid::Glat},
                      {"lev", grid.Nlevp1(), &tiegcm::Grid::Zpmid},
                      {"ilev", grid.Nlevp1(), &tiegcm::Grid::Zpint}};
  bool local_ok = true;
  for (const auto& dim : dims) {
    size_t length = 0;
    if (!DimensionLength(written, dim.name, &length) ||
        static_cast<int>(length) != dim.expected) {
      local_ok = false;
      break;
    }
    auto values = ReadDoubleVariable(written, dim.name);
    if (!values) {
      local_ok = false;
      break;
    }
    for (int i = 1; i <= dim.expected; ++i) {
      const double want = (grid.*(dim.at))(i);
      if ((*values)[static_cast<std::size_t>(i - 1)] != want) {
        local_ok = false;
        break;
      }
    }
    if (!local_ok) break;
  }
  AllRanksExpect(local_ok, "写出历史的维度或坐标与网格不符", __LINE__);

  auto mtime = ReadIntVariable(written, "mtime");
  bool mtime_ok = mtime.has_value() && mtime->size() >= 4 &&
                  (*mtime)[0] == input_.source.start.day &&
                  (*mtime)[1] == input_.source.start.hour &&
                  (*mtime)[2] == input_.source.start.minute &&
                  (*mtime)[3] == input_.source.start.second;
  AllRanksExpect(mtime_ok, "写出的 mtime 首帧与起始时刻不符", __LINE__);
}

// 写出的核心场应与源场逐点一致。
TEST_F(PrimaryWriteTest, WrittenFieldsMatchSource) {
  ASSERT_FALSE(names_.empty());
  auto wrote = tiegcm::WritePrimaryFrame(
      output_, input_.grid, *domain_, ntask_lon_, ntask_lat_,
      input_.source.start, names_, *state_, state_->itp, true);
  ASSERT_TRUE(wrote.has_value()) << wrote.error();
  MPI_Barrier(MPI_COMM_WORLD);

  const NetcdfFile written(output_);
  if (!written.Ok()) {
    AllRanksExpect(false, written.Error(), __LINE__);
    return;
  }
  for (const char* name : kCompared) {
    AllRanksExpect(FieldMatchesSource(written, name),
                   std::string(name) + " 与源场不同", __LINE__);
  }
}

// WP6-2 的第一条：写出必须读调用方给的那一层。这一条判的是 §6.22 那条口径——
// Fortran 的「output always writes from itc」靠回显前后两次交换凑出源场那一帧，
// C++ 不玩交换，所以两个时刻必须各读自己那一层。写出侧原先把层号写死成 `itp`
// 并忽略调用方传来的形参，而单步测试结构上看不见（唯一被写过的一帧就是回显帧，
// 那一帧本来就该读 itp）。两层各铺一个可区分的解析值，两帧分别用两层写，读回来
// 各对各的——写死成任何一层的写法都会让其中一帧错。
TEST_F(PrimaryWriteTest, TimeLevelArgumentDecidesWhatLandsInTheFile) {
  ASSERT_FALSE(names_.empty());
  FillAnalytic(state_->tn, state_->itp, 0.0);
  FillAnalytic(state_->tn, state_->itc, 0.5);
  // 两层必须真的不同，否则上面那句「各对各的」就是一句空话。
  ASSERT_NE(state_->tn(1, domain_->Lon0(), domain_->Lat0(), state_->itp),
            state_->tn(1, domain_->Lon0(), domain_->Lat0(), state_->itc));

  const std::vector<std::string> only_tn = {"TN"};
  auto first = tiegcm::WritePrimaryFrame(
      output_, input_.grid, *domain_, ntask_lon_, ntask_lat_,
      input_.source.start, only_tn, *state_, state_->itp, true);
  ASSERT_TRUE(first.has_value()) << first.error();
  const tiegcm::ModelTime later =
      tiegcm::AddSeconds(input_.source.start, input_.step_seconds);
  auto second = tiegcm::WritePrimaryFrame(output_, input_.grid, *domain_,
                                          ntask_lon_, ntask_lat_, later,
                                          only_tn, *state_, state_->itc, false);
  ASSERT_TRUE(second.has_value()) << second.error();
  MPI_Barrier(MPI_COMM_WORLD);

  const NetcdfFile written(output_);
  if (!written.Ok()) {
    AllRanksExpect(false, written.Error(), __LINE__);
    return;
  }
  std::string detail;
  bool ok = RecordMatchesAnalytic(written, 0, 0.0, &detail);
  if (ok) {
    ok = RecordMatchesAnalytic(written, 1, 0.5, &detail);
  }
  AllRanksExpect(ok, "写出的帧与给定的时间层不符：" + detail, __LINE__);
}

// 追加不许动前面的帧，也不许重定义坐标。这一条把「每次调用都 NC_CLOBBER 重建」
// 那个形状钉死：如果第二帧其实重建了文件，time 维就只有 1，mtime 也只剩一条。
TEST_F(PrimaryWriteTest, AppendExtendsTheTimeAxisAndKeepsEarlierFrames) {
  ASSERT_FALSE(names_.empty());
  const std::vector<std::string> only_tn = {"TN"};
  FillAnalytic(state_->tn, state_->itp, 0.0);
  auto first = tiegcm::WritePrimaryFrame(
      output_, input_.grid, *domain_, ntask_lon_, ntask_lat_,
      input_.source.start, only_tn, *state_, state_->itp, true);
  ASSERT_TRUE(first.has_value()) << first.error();
  MPI_Barrier(MPI_COMM_WORLD);

  std::string detail;
  {
    const NetcdfFile written(output_);
    ASSERT_TRUE(written.Ok()) << written.Error();
    ASSERT_TRUE(RecordMatchesAnalytic(written, 0, 0.0, &detail)) << detail;
  }
  // NetCDF-4 底层是 HDF5，而 HDF5 的文件锁不允许「别的进程还开着同一个文件时
  // 以写模式再打开」。np=16 下这一步不加 barrier 就会让 0 号秩的追加撞在某个还在
  // 读回别的秩手上，报错是「无法打开 … 追加帧」。生产路径没这个问题（只有 0 号秩
  // 开这个文件），是测试自己一边读一边写才需要的同步。
  MPI_Barrier(MPI_COMM_WORLD);

  // 写第二帧之前改掉状态：源场那一帧必须原样留在第 0 帧里。
  FillAnalytic(state_->tn, state_->itp, 7.0);
  const tiegcm::ModelTime later =
      tiegcm::AddSeconds(input_.source.start, input_.step_seconds);
  auto second = tiegcm::WritePrimaryFrame(output_, input_.grid, *domain_,
                                          ntask_lon_, ntask_lat_, later,
                                          only_tn, *state_, state_->itp, false);
  ASSERT_TRUE(second.has_value()) << second.error();
  MPI_Barrier(MPI_COMM_WORLD);

  const NetcdfFile written(output_);
  if (!written.Ok()) {
    AllRanksExpect(false, written.Error(), __LINE__);
    return;
  }
  size_t frames = 0;
  bool ok = DimensionLength(written, "time", &frames) && frames == 2;
  if (ok) {
    ok = RecordMatchesAnalytic(written, 0, 0.0, &detail);
  }
  if (ok) {
    ok = RecordMatchesAnalytic(written, 1, 7.0, &detail);
  }
  // 第二帧的 mtime 也得落在新的那条记录上。
  if (ok) {
    auto mtime = ReadIntVariable(written, "mtime");
    ok = mtime.has_value() && mtime->size() == 8 && (*mtime)[4] == later.day &&
         (*mtime)[5] == later.hour && (*mtime)[6] == later.minute &&
         (*mtime)[7] == later.second;
    if (!ok) detail = "第二帧的 mtime 不在第 1 条记录上";
  }
  AllRanksExpect(ok, "追加一帧之后 time/mtime 或旧帧不对：" + detail, __LINE__);
}

// 换卷/新序列必须重建文件：Fortran 的 newseries_prim 走的就是这条路（`mxhist_prim`
// 到点就换一个文件、帧号归零）。判据是 time 维回到 1 且第 0 帧是新写的那一份。
TEST_F(PrimaryWriteTest, NewSeriesRebuildsTheFile) {
  ASSERT_FALSE(names_.empty());
  const std::vector<std::string> only_tn = {"TN"};
  FillAnalytic(state_->tn, state_->itp, 0.0);
  ASSERT_TRUE(tiegcm::WritePrimaryFrame(
                  output_, input_.grid, *domain_, ntask_lon_, ntask_lat_,
                  input_.source.start, only_tn, *state_, state_->itp, true)
                  .has_value());
  const tiegcm::ModelTime later =
      tiegcm::AddSeconds(input_.source.start, input_.step_seconds);
  ASSERT_TRUE(tiegcm::WritePrimaryFrame(output_, input_.grid, *domain_,
                                        ntask_lon_, ntask_lat_, later, only_tn,
                                        *state_, state_->itp, false)
                  .has_value());
  MPI_Barrier(MPI_COMM_WORLD);
  {
    const NetcdfFile written(output_);
    size_t frames = 0;
    ASSERT_TRUE(DimensionLength(written, "time", &frames));
    ASSERT_EQ(frames, 2u);
  }
  MPI_Barrier(MPI_COMM_WORLD);  // 同上：重建之前所有秩都必须已经放开这个文件。

  FillAnalytic(state_->tn, state_->itp, 3.0);
  ASSERT_TRUE(tiegcm::WritePrimaryFrame(
                  output_, input_.grid, *domain_, ntask_lon_, ntask_lat_,
                  input_.source.start, only_tn, *state_, state_->itp, true)
                  .has_value());
  MPI_Barrier(MPI_COMM_WORLD);

  const NetcdfFile written(output_);
  if (!written.Ok()) {
    AllRanksExpect(false, written.Error(), __LINE__);
    return;
  }
  std::string detail;
  size_t frames = 0;
  bool ok = DimensionLength(written, "time", &frames) && frames == 1;
  if (ok) {
    ok = RecordMatchesAnalytic(written, 0, 3.0, &detail);
  }
  AllRanksExpect(ok, "new_series 没有把文件重建：帧数或内容不对 " + detail,
                 __LINE__);
}

// 这条判的是**写出的覆盖范围**，不是顶层的物理内容：`k` 循环真的走到 `lev1`，
// 少写一层会在这里立刻露出来，因为它读的是第 `nlevp1` 层。顶层到底是实值还是
// `1e36` 哨兵由产生它的内核决定，不由写出层决定（§6.22 更正后的口径：`TN/UN/VN/
// TE/TI` 在推进出来的帧里顶层是哨兵，因为 `dt:406`/`duv:384`/`settei:695` 就地把它
// 写成 `spval`；源回声帧的顶层是实值，因为源文件本身就是实值）。夹具把 `tn` 铺成
// 解析值，所以这一层必须是那个解析值而不是哨兵。
TEST_F(PrimaryWriteTest, TopLevelIsWrittenAndNotSilentlyDropped) {
  ASSERT_FALSE(names_.empty());
  const std::vector<std::string> only_tn = {"TN"};
  FillAnalytic(state_->tn, state_->itp, 0.0);
  ASSERT_TRUE(tiegcm::WritePrimaryFrame(
                  output_, input_.grid, *domain_, ntask_lon_, ntask_lat_,
                  input_.source.start, only_tn, *state_, state_->itp, true)
                  .has_value());
  MPI_Barrier(MPI_COMM_WORLD);

  const NetcdfFile written(output_);
  if (!written.Ok()) {
    AllRanksExpect(false, written.Error(), __LINE__);
    return;
  }
  const int nlev = input_.grid.Nlevp1();
  const size_t start[4] = {0, static_cast<size_t>(nlev - 1), 0, 0};
  const size_t count[4] = {1, 1, static_cast<size_t>(input_.grid.Nlat()),
                           static_cast<size_t>(input_.grid.Nlon())};
  auto top = ReadDoubleVariable(written, "TN", start, count);
  std::string detail;
  bool ok = top.has_value() && !top->empty();
  if (ok) {
    for (std::size_t n = 0; n < top->size() && ok; ++n) {
      // 夹具给的解析值在顶层是 k=nlev 那一档，量级 1e1，绝不会是 1e36。
      ok = (*top)[n] < 1.0e30;
      if (!ok) detail = "顶层写出的是哨兵";
    }
  }
  if (ok) {
    ok = RecordMatchesAnalytic(written, 0, 0.0, &detail);
  }
  AllRanksExpect(ok, "顶层这一层不对：" + detail, __LINE__);
}

// 追加时文件里没有这个变量必须报错，而不是安静跳过——这条是「写出方不持有计数器、
// 帧号向文件本身要」这个设计唯一的守卫：序列之间串了名字就会在这里响。
TEST_F(PrimaryWriteTest, AppendRefusesAVariableTheSeriesDoesNotHave) {
  ASSERT_FALSE(names_.empty());
  const std::vector<std::string> only_tn = {"TN"};
  ASSERT_TRUE(tiegcm::WritePrimaryFrame(
                  output_, input_.grid, *domain_, ntask_lon_, ntask_lat_,
                  input_.source.start, only_tn, *state_, state_->itp, true)
                  .has_value());
  MPI_Barrier(MPI_COMM_WORLD);

  const std::vector<std::string> two = {"TN", "UN"};
  auto wrote = tiegcm::WritePrimaryFrame(
      output_, input_.grid, *domain_, ntask_lon_, ntask_lat_,
      input_.source.start, two, *state_, state_->itp, false);
  AllRanksExpect(!wrote.has_value(), "追加一个序列里没有的变量却成功了",
                 __LINE__);
}

// 主循环与写出方的合成：钩子里放**真的** `WritePrimaryFrame`，跑三步（外加第 0 帧
// 回显），文件里应当正好四帧、mtime 逐帧是各自的时刻、每帧的内容是那一帧写出时给的
// 那一层。这条判的是三件各自被测过、但从未串起来的事：循环按日程决定「这一步要不要
// 写」、循环把 `itp`/`itc` 作为参数交给钩子、写出方按文件自身的 time 维长度决定帧号
// 而不持有任何计数。stub 的 step 钩子只往 `itc` 上铺一个新的解析值——推进物理不是
// 本条的职责（那是 §6.23 那条），本条的职责是「一次推进对应一帧」。
TEST_F(PrimaryWriteTest, TimeLoopWritesOneFramePerDueStep) {
  const std::vector<std::string> only_tn = {"TN"};
  const tiegcm::Grid& grid = input_.grid;
  FillAnalytic(state_->tn, state_->itp, 0.0);
  FillAnalytic(state_->tn, state_->itc, 0.0);

  tiegcm::LoopHooks hooks;
  hooks.step = [&](int istep, tiegcm::ModelTime,
                   tiegcm::State* s) -> std::expected<void, std::string> {
    // 每步往 itc 上铺一个独一档的值：第 n 步是 0.5+0.1n。写出读的就是 itc，
    // 于是第 n 帧必须等于这一档。
    FillAnalytic(s->tn, s->itc, 0.5 + 0.1 * istep);
    return {};
  };
  hooks.write =
      [&](int, tiegcm::ModelTime time, int level,
          const tiegcm::WriteDecision& due,
          const tiegcm::State& s) -> std::expected<void, std::string> {
    return tiegcm::WritePrimaryFrame(output_, grid, *domain_, ntask_lon_,
                                     ntask_lat_, time, only_tn, s, level,
                                     due.new_primary_series);
  };

  tiegcm::TimeLoop loop;
  loop.start = input_.source.start;
  loop.step_seconds = input_.step_seconds;
  loop.nstep = 3;
  loop.echo_source = true;
  loop.primary.series.push_back(
      {loop.start, tiegcm::AddSeconds(loop.start, 3 * loop.step_seconds),
       tiegcm::ModelTime{0, 0, 0, loop.step_seconds}});
  loop.primary.output = output_.string();

  auto ran = tiegcm::RunTimeLoop(loop, state_.get(), hooks);
  ASSERT_TRUE(ran.has_value()) << ran.error();
  // 四帧：回显 + 三步。返回值记的是写出的时刻，与 §6.23 那条的口径一致。
  ASSERT_EQ(ran->size(), 4u);
  MPI_Barrier(MPI_COMM_WORLD);

  const NetcdfFile written(output_);
  if (!written.Ok()) {
    AllRanksExpect(false, written.Error(), __LINE__);
    return;
  }
  std::string detail;
  size_t frames = 0;
  bool ok = DimensionLength(written, "time", &frames) && frames == 4;
  // 第 0 帧是源场那一层（offset 0），第 n 帧是第 n 步写在 itc 上的那一档。
  for (std::size_t rec = 0; ok && rec < 4; ++rec) {
    const double want = rec == 0 ? 0.0 : 0.5 + 0.1 * static_cast<double>(rec);
    ok = RecordMatchesAnalytic(written, rec, want, &detail);
    if (!ok) {
      detail += "（第 " + std::to_string(rec) + " 帧）";
    }
  }
  // mtime 逐帧对：第 n 帧是 start + n*step。
  if (ok) {
    auto mtime = ReadIntVariable(written, "mtime");
    ok = mtime.has_value() && mtime->size() == 16;
    if (ok) {
      for (std::size_t rec = 0; rec < 4 && ok; ++rec) {
        const tiegcm::ModelTime want = tiegcm::AddSeconds(
            loop.start, static_cast<int>(rec) * loop.step_seconds);
        ok = (*mtime)[rec * 4] == want.day &&
             (*mtime)[rec * 4 + 1] == want.hour &&
             (*mtime)[rec * 4 + 2] == want.minute &&
             (*mtime)[rec * 4 + 3] == want.second;
        if (!ok)
          detail = "第 " + std::to_string(rec) + " 帧的 mtime 不是它的时刻";
      }
    }
  }
  AllRanksExpect(ok, "循环与写出的合成不对：" + detail, __LINE__);
}

// 不加载一天算例：5° 网格上只写 TN，max_histories=2，第三帧必须落到 stem_2。
TEST(PrimaryWrite, RollsWhenTheVolumeReachesTwoFrames) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  const auto split = tiegcm::testing::Decompose(size, rank);
  if (!split) {
    GTEST_SKIP() << "进程数拆不成经纬任务";
  }

  tiegcm::GridSpec spec;
  spec.dlat_deg = 5;
  spec.dlon_deg = 5;
  spec.dlev = 0.5;
  spec.zibot = -7;
  spec.zitop = 7;
  spec.nres_grid = 5;
  auto grid = tiegcm::Grid::FromSpec(spec);
  ASSERT_TRUE(grid.has_value()) << grid.error();
  auto domain =
      tiegcm::Domain::Create(*grid, split->ntask_lon, split->ntask_lat,
                             split->rank_lon, split->rank_lat);
  ASSERT_TRUE(domain.has_value()) << domain.error();
  tiegcm::State state(*grid, domain->Lon0(), domain->Lon1(), domain->Lat0(),
                      domain->Lat1());

  const std::filesystem::path first =
      tiegcm::testing::ScratchDir() / "roll_prim.nc";
  const std::filesystem::path second = tiegcm::HistoryVolumePath(first, 1);
  if (rank == 0) {
    std::filesystem::remove(first);
    std::filesystem::remove(second);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  tiegcm::HistoryCursor cursor;
  const std::vector<std::string> only_tn = {"TN"};
  const tiegcm::ModelTime start{80, 0, 0, 0};
  for (int frame = 0; frame < 3; ++frame) {
    for (int j = domain->Lat0(); j <= domain->Lat1(); ++j) {
      for (int i = domain->Lon0(); i <= domain->Lon1(); ++i) {
        for (int k = 1; k <= grid->Nlevp1(); ++k) {
          state.tn(k, i, j, state.itp) = 10.0 * (frame + 1);
        }
      }
    }
    const tiegcm::HistoryPlacement placed =
        tiegcm::PlaceHistoryFrame(&cursor, frame == 0, 2);
    const auto wrote = tiegcm::WritePrimaryFrame(
        tiegcm::HistoryVolumePath(first, placed.volume), *grid, *domain,
        split->ntask_lon, split->ntask_lat,
        tiegcm::AddSeconds(start, frame * 60), only_tn, state, state.itp,
        placed.new_file);
    const bool wrote_ok = wrote.has_value();
    AllRanksExpect(wrote_ok, wrote_ok ? std::string() : wrote.error(),
                   __LINE__);
    if (!wrote_ok) {
      return;
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);

  bool ok = true;
  std::string detail;
  if (rank == 0) {
    const NetcdfFile volume0(first);
    const NetcdfFile volume1(second);
    size_t n0 = 0;
    size_t n1 = 0;
    ok = volume0.Ok() && volume1.Ok() &&
         DimensionLength(volume0, "time", &n0) &&
         DimensionLength(volume1, "time", &n1) && n0 == 2 && n1 == 1;
    if (!ok) {
      detail = "第一卷应有 2 帧，第二卷应有 1 帧";
    }
  }
  AllRanksExpect(ok, detail, __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    std::filesystem::remove(first);
    std::filesystem::remove(second);
  }
}

TEST(PrimaryWrite, WritesMagneticAxesAndLowerBoundary) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  const auto split = tiegcm::testing::Decompose(size, rank);
  if (!split) {
    GTEST_SKIP() << "进程数拆不成经纬任务";
  }
  tiegcm::GridSpec spec;
  spec.dlat_deg = 5;
  spec.dlon_deg = 5;
  spec.dlev = 0.5;
  spec.zibot = -7;
  spec.zitop = 7;
  spec.nres_grid = 5;
  auto grid = tiegcm::Grid::FromSpec(spec);
  ASSERT_TRUE(grid.has_value()) << grid.error();
  auto domain =
      tiegcm::Domain::Create(*grid, split->ntask_lon, split->ntask_lat,
                             split->rank_lon, split->rank_lat);
  ASSERT_TRUE(domain.has_value()) << domain.error();
  tiegcm::State state(*grid, domain->Lon0(), domain->Lon1(), domain->Lat0(),
                      domain->Lat1());
  state.tn.Fill(1.0);
  auto face = [&](double value) {
    tiegcm::Surface surface(domain->Lon0(), domain->Lon1(), domain->Lat0(),
                            domain->Lat1());
    surface.Fill(value);
    return surface;
  };
  tiegcm::Surface tlbc = face(181.0);
  tiegcm::Surface ulbc = face(10.0);
  tiegcm::Surface vlbc = face(-20.0);
  tiegcm::Surface tlbc_nm = face(182.0);
  tiegcm::Surface ulbc_nm = face(11.0);
  tiegcm::Surface vlbc_nm = face(-21.0);
  tiegcm::Surface gzigm1 = face(1.25);
  tiegcm::Surface gzigm2 = face(-2.5);
  tiegcm::Surface gnsrhs = face(3.5);
  const tiegcm::LowerBoundaries lower{&tlbc,    &ulbc,    &vlbc,
                                      &tlbc_nm, &ulbc_nm, &vlbc_nm,
                                      &gzigm1,  &gzigm2,  &gnsrhs};
  tiegcm::HistoryNotes notes{
      21600, "HEELIS", 2002, tiegcm::ModelTime{80, 0, 0, 0}, 30, 1};
  // 极光参数、参考压力与潮汐：值本身不重要，重要的是每帧写的是 notes 里那份。
  notes.e1 = 1.5;
  notes.e2 = 2.5;
  notes.h1 = 0.25;
  notes.h2 = 3.5;
  notes.alfac = 0.1;
  notes.ec = 0.02;
  notes.alfad = 0.5;
  notes.ed = 0.001;
  notes.crit1 = 17.25;
  notes.crit2 = 32.25;
  notes.al = 12.5;
  notes.p0 = 5.0e-7;
  notes.p0_model = 5.0e-4;
  notes.grav = 870;
  notes.dtide = {1.0, 2.0};
  notes.sdtide = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  notes.files.gpi = "gpi_test.nc";
  notes.files.gswm_mi_di = "di_test.nc";
  const std::filesystem::path path =
      tiegcm::testing::ScratchDir() / "meta_prim.nc";
  if (rank == 0) {
    std::filesystem::remove(path);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  const std::vector<std::string> only_tn = {"TN"};
  auto wrote = tiegcm::WritePrimaryFrame(
      path, *grid, *domain, split->ntask_lon, split->ntask_lat,
      tiegcm::ModelTime{80, 0, 0, 0}, only_tn, state, state.itp, true, notes,
      &lower);
  const bool wrote_ok = wrote.has_value();
  AllRanksExpect(wrote_ok, wrote_ok ? std::string() : wrote.error(), __LINE__);
  if (!wrote_ok) {
    return;
  }
  tlbc.Fill(190.0);
  wrote = tiegcm::WritePrimaryFrame(path, *grid, *domain, split->ntask_lon,
                                    split->ntask_lat,
                                    tiegcm::ModelTime{80, 6, 0, 0}, only_tn,
                                    state, state.itp, false, notes, &lower);
  const bool appended = wrote.has_value();
  AllRanksExpect(appended, appended ? std::string() : wrote.error(), __LINE__);
  if (!appended) {
    return;
  }
  MPI_Barrier(MPI_COMM_WORLD);
  bool ok = true;
  std::string detail;
  if (rank == 0) {
    int ncid = -1;
    ok = nc_open(path.c_str(), NC_NOWRITE, &ncid) == NC_NOERR;
    auto dim = [&](const char* name) {
      int id = 0;
      size_t length = 0;
      if (nc_inq_dimid(ncid, name, &id) != NC_NOERR ||
          nc_inq_dimlen(ncid, id, &length) != NC_NOERR) {
        return static_cast<size_t>(0);
      }
      return length;
    };
    ok = ok && dim("mlon") == static_cast<size_t>(grid->Nmlonp1()) &&
         dim("mlat") == static_cast<size_t>(grid->Nmlat()) &&
         dim("mlev") == static_cast<size_t>(grid->Nmlevp1()) &&
         dim("imlev") == dim("mlev");
    double ends[2] = {};
    int mlon = 0;
    if (ok && nc_inq_varid(ncid, "mlon", &mlon) == NC_NOERR) {
      const size_t last = dim("mlon") - 1;
      size_t zero = 0;
      ok = nc_get_var1_double(ncid, mlon, &zero, &ends[0]) == NC_NOERR &&
           nc_get_var1_double(ncid, mlon, &last, &ends[1]) == NC_NOERR &&
           ends[0] == -180.0 && ends[1] == 180.0;
    } else {
      ok = false;
    }
    double level0 = 0;
    int mlev = 0;
    int imlev = 0;
    size_t zero = 0;
    ok = ok && nc_inq_varid(ncid, "mlev", &mlev) == NC_NOERR &&
         nc_inq_varid(ncid, "imlev", &imlev) == NC_NOERR &&
         nc_get_var1_double(ncid, mlev, &zero, &level0) == NC_NOERR &&
         level0 == -8.25;
    double iface = 0;
    ok = ok && nc_get_var1_double(ncid, imlev, &zero, &iface) == NC_NOERR &&
         iface == -8.5;
    double lbc = 0;
    int lbc_var = 0;
    ok = ok && nc_inq_varid(ncid, "LBC", &lbc_var) == NC_NOERR &&
         nc_get_var_double(ncid, lbc_var, &lbc) == NC_NOERR &&
         lbc == grid->Zpint(1);
    int tlbc_var = 0;
    float first = 0;
    float second = 0;
    const size_t at0[3] = {0, 0, 0};
    const size_t at1[3] = {1, 0, 0};
    ok = ok && nc_inq_varid(ncid, "TLBC", &tlbc_var) == NC_NOERR &&
         nc_get_var1_float(ncid, tlbc_var, at0, &first) == NC_NOERR &&
         nc_get_var1_float(ncid, tlbc_var, at1, &second) == NC_NOERR &&
         first == 181.0f && second == 190.0f;
    int gzigm1_var = 0;
    int gzigm2_var = 0;
    int gnsrhs_var = 0;
    float geo = 0;
    ok = ok && nc_inq_varid(ncid, "gzigm1", &gzigm1_var) == NC_NOERR &&
         nc_inq_varid(ncid, "gzigm2", &gzigm2_var) == NC_NOERR &&
         nc_inq_varid(ncid, "gnsrhs", &gnsrhs_var) == NC_NOERR &&
         nc_get_var1_float(ncid, gzigm1_var, at0, &geo) == NC_NOERR &&
         geo == 1.25f &&
         nc_get_var1_float(ncid, gzigm2_var, at0, &geo) == NC_NOERR &&
         geo == -2.5f &&
         nc_get_var1_float(ncid, gnsrhs_var, at1, &geo) == NC_NOERR &&
         geo == 3.5f;
    char history_type[32] = {};
    ok = ok &&
         nc_get_att_text(ncid, NC_GLOBAL, "history_type", history_type) ==
             NC_NOERR &&
         std::string(history_type) == "primary";
    int delhist = 0;
    ok =
        ok &&
        nc_get_att_int(ncid, NC_GLOBAL, "delhist_secs", &delhist) == NC_NOERR &&
        delhist == 21600;
    // 时钟变量：两帧给 0 与 6 h，起点取 day 80 的 00:00。
    int time_var = 0;
    double time0 = -1;
    double time1 = -1;
    const size_t one = 1;
    char units[64] = {};
    ok = ok && nc_inq_varid(ncid, "time", &time_var) == NC_NOERR &&
         nc_get_var1_double(ncid, time_var, &zero, &time0) == NC_NOERR &&
         nc_get_var1_double(ncid, time_var, &one, &time1) == NC_NOERR &&
         time0 == 0.0 && time1 == 21600.0 &&
         nc_get_att_text(ncid, time_var, "units", units) == NC_NOERR &&
         std::string(units) == "seconds since 2002-3-21 0:0:0";
    int year_var = 0;
    int day_var = 0;
    int iter_var = 0;
    int ut_var = 0;
    int step_var = 0;
    int year0 = 0;
    int day0 = 0;
    int iter0 = 0;
    int iter1 = 0;
    int step = 0;
    double ut0 = 0;
    double ut1 = 0;
    ok = ok && nc_inq_varid(ncid, "year", &year_var) == NC_NOERR &&
         nc_inq_varid(ncid, "day", &day_var) == NC_NOERR &&
         nc_inq_varid(ncid, "iter", &iter_var) == NC_NOERR &&
         nc_inq_varid(ncid, "ut", &ut_var) == NC_NOERR &&
         nc_inq_varid(ncid, "timestep", &step_var) == NC_NOERR &&
         nc_get_var1_int(ncid, year_var, &zero, &year0) == NC_NOERR &&
         nc_get_var1_int(ncid, day_var, &zero, &day0) == NC_NOERR &&
         nc_get_var1_int(ncid, iter_var, &zero, &iter0) == NC_NOERR &&
         nc_get_var1_int(ncid, iter_var, &one, &iter1) == NC_NOERR &&
         nc_get_var1_double(ncid, ut_var, &zero, &ut0) == NC_NOERR &&
         nc_get_var1_double(ncid, ut_var, &one, &ut1) == NC_NOERR &&
         nc_get_var_int(ncid, step_var, &step) == NC_NOERR && year0 == 2002 &&
         day0 == 80 && iter0 == 230400 && iter1 == 231120 && ut0 == 0.0 &&
         ut1 == 6.0 && step == 30;
    int cal_var = 0;
    int ntask_var = 0;
    int mage_var = 0;
    int advance = 0;
    int tasks = 0;
    int mage = -1;
    ok = ok && nc_inq_varid(ncid, "calendar_advance", &cal_var) == NC_NOERR &&
         nc_inq_varid(ncid, "ntask_mpi", &ntask_var) == NC_NOERR &&
         nc_inq_varid(ncid, "coupled_mage", &mage_var) == NC_NOERR &&
         nc_get_var1_int(ncid, cal_var, &zero, &advance) == NC_NOERR &&
         nc_get_var1_int(ncid, ntask_var, &zero, &tasks) == NC_NOERR &&
         nc_get_var1_int(ncid, mage_var, &zero, &mage) == NC_NOERR &&
         advance == 1 && tasks == size && mage == 0;
    // 极光参数、参考压力与潮汐。
    double e1 = 0;
    double crit2 = 0;
    double p0 = 0;
    double grav = 0;
    double al = 0;
    int e1_var = 0;
    int crit2_var = 0;
    int p0_var = 0;
    int grav_var = 0;
    int al_var = 0;
    ok = ok && nc_inq_varid(ncid, "e1", &e1_var) == NC_NOERR &&
         nc_inq_varid(ncid, "crit2", &crit2_var) == NC_NOERR &&
         nc_inq_varid(ncid, "p0", &p0_var) == NC_NOERR &&
         nc_inq_varid(ncid, "grav", &grav_var) == NC_NOERR &&
         nc_get_var1_double(ncid, e1_var, &one, &e1) == NC_NOERR && e1 == 1.5 &&
         nc_get_var1_double(ncid, crit2_var, &one, &crit2) == NC_NOERR &&
         crit2 == 32.25 && nc_get_var_double(ncid, p0_var, &p0) == NC_NOERR &&
         p0 == 5.0e-7 && nc_get_var_double(ncid, grav_var, &grav) == NC_NOERR &&
         grav == 870.0 && nc_inq_varid(ncid, "al", &al_var) == NC_NOERR &&
         nc_get_var1_double(ncid, al_var, &one, &al) == NC_NOERR && al == 12.5;
    double tide0 = 0;
    double tide9 = 0;
    int dtide_var = 0;
    int sdtide_var = 0;
    const size_t tide_at[2] = {1, 0};
    const size_t tide9_at[2] = {1, 9};
    ok = ok && nc_inq_varid(ncid, "dtide", &dtide_var) == NC_NOERR &&
         nc_inq_varid(ncid, "sdtide", &sdtide_var) == NC_NOERR &&
         nc_get_var1_double(ncid, dtide_var, tide_at, &tide0) == NC_NOERR &&
         tide0 == 1.0 &&
         nc_get_var1_double(ncid, sdtide_var, tide9_at, &tide9) == NC_NOERR &&
         tide9 == 10.0;
    auto file_text = [&](const char* name, const size_t record) {
      int var = 0;
      std::vector<char> buffer(1024, '\0');
      const size_t start[2] = {record, 0};
      const size_t count[2] = {1, 1024};
      if (nc_inq_varid(ncid, name, &var) != NC_NOERR ||
          nc_get_vara_text(ncid, var, start, count, buffer.data()) !=
              NC_NOERR) {
        return std::string();
      }
      std::string text(buffer.data(), buffer.size());
      while (!text.empty() && (text.back() == ' ' || text.back() == '\0')) {
        text.pop_back();
      }
      return text;
    };
    ok = ok && file_text("gpi_ncfile", 0) == "gpi_test.nc" &&
         file_text("gswm_mi_di_ncfile", 1) == "di_test.nc" &&
         file_text("ncep_ncfile", 0) == "[none]";
    // mag 在 Fortran 里只定义、从不写，参考文件里是 fill。
    int mag_var = 0;
    double mag0 = 0;
    const size_t mag_at[2] = {0, 0};
    ok = ok && nc_inq_varid(ncid, "mag", &mag_var) == NC_NOERR &&
         nc_get_var1_double(ncid, mag_var, mag_at, &mag0) == NC_NOERR &&
         mag0 == NC_FILL_DOUBLE;
    if (!ok) {
      detail = "磁坐标、下边界、时钟或溯源变量与定义不一致";
    }
    nc_close(ncid);
  }
  AllRanksExpect(ok, detail, __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    std::filesystem::remove(path);
  }
}

}  // namespace
