// Primary history writing: after writing and reopening, coordinates/mtime/fields
// should match the source fields pointwise; two-frame and multi-frame append,
// time-level parameter, volume rollover rebuild, and missing-variable rejection
// are covered below.
// Depends on config.json and source history; skipped if data is missing.
// Output is written under the build directory's scratch folder.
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

// Candidate short names in the source history that can be written as 4D fields.
constexpr const char* kCandidates[] = {
    "TN",      "UN",     "VN",     "O2",    "O1",    "HE",    "OP",    "N2D",
    "N4S",     "NO",     "AR",     "TI",    "TE",    "NE",    "OMEGA", "O2P",
    "Z",       "POTEN",  "TN_NM",  "UN_NM", "VN_NM", "O2_NM", "O1_NM", "HE_NM",
    "OP_NM",   "N2D_NM", "N4S_NM", "NO_NM", "AR_NM", "MBAR",  "BARM",  "XNMBAR",
    "XNMBARI", "SCHT",   "SCHTI",  "VC"};

// Subset of short names used for field-by-field readback comparison.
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
    // Write tests do not care about lower boundaries, but ReadSource now
    // requires six faces; provide six throwaway faces.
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

    // Each test writes to its own filename to avoid overwriting each other when
    // ctest runs in parallel.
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

  // Read back the entire field `name` from the file and compare pointwise with
  // the source history.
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

  // Fill a field at a given time level with distinct analytic values at every point:
  // v = offset + k + 1e-3*i_model + 1e-6*j. The sole purpose of `offset` is to
  // make the two time levels distinguishable — judging which level was read
  // during write cannot rely on the source field itself (both levels may be
  // bitwise identical).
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

  // Read TN at frame `record` from the file and compare pointwise against the
  // independent "model index -> analytic value" mapping. The mapping between
  // file indices and model indices is determined by the writer: column i_model
  // lands at file column i_model-3 (PutSlab start[3]=lon0-3), and latitude
  // j_model lands at j_model-1 (start[2]=Lat0-1). Writing out both index sets
  // explicitly here ensures we test the mapping rather than coincidence.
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
          // File column i (1-based) corresponds to model column i+2:
          // start[3]=lon0-3 means 0-based file column = i_model-3, so 1-based
          // i = i_model-2.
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

// Reopen after writing: dimensions, coordinates, and mtime should match the
// grid and start time.
TEST_F(PrimaryWriteTest, WrittenFrameCoordinatesAndMtimeMatchGrid) {
  ASSERT_FALSE(names_.empty());
  auto wrote = tiegcm::WritePrimaryFrame(
      output_, input_.grid, *domain_, ntask_lon_, ntask_lat_,
      input_.source.start, names_, *state_, state_->itp, true);
  ASSERT_TRUE(wrote.has_value()) << wrote.error();
  MPI_Barrier(MPI_COMM_WORLD);  // Synchronize all ranks between write and readback.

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

// Core written fields should match the source fields pointwise.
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

// First test of WP6-2: writing must read from the time level provided by the
// caller. This checks the contract in §6.22 — Fortran's "output always writes
// from itc" relies on two swaps before and after echo to produce the source
// frame, whereas C++ does not swap, so the two times must each read their own
// level. Previously the writer hardcoded `itp` and ignored the caller's
// parameter, which single-step tests could not catch structurally (the only
// written frame was the echo frame, which is supposed to read itp). Fill both
// levels with distinguishable analytic values, write two frames using each
// level respectively, and read them back to verify each matches — hardcoding
// either level will break one of the frames.
TEST_F(PrimaryWriteTest, TimeLevelArgumentDecidesWhatLandsInTheFile) {
  ASSERT_FALSE(names_.empty());
  FillAnalytic(state_->tn, state_->itp, 0.0);
  FillAnalytic(state_->tn, state_->itc, 0.5);
  // The two levels must actually differ, otherwise the per-level check above is vacuous.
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

// Appending must not touch earlier frames or redefine coordinates. This pins
// down the bug where every call recreates the file with NC_CLOBBER: if the
// second frame recreated the file, the time dimension would have length 1 and
// mtime would only have one entry.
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
  // NetCDF-4 is backed by HDF5, and HDF5 file locking forbids reopening a file
  // for writing while another process still has it open. Under np=16, omitting
  // this barrier would cause rank 0's append to collide with another rank still
  // reading back, failing with "cannot open ... to append frame". The
  // production path does not have this issue (only rank 0 opens the file); this
  // sync is needed only because the test reads and writes in turns.
  MPI_Barrier(MPI_COMM_WORLD);

  // Mutate state before writing the second frame: the source-frame data must
  // remain intact in record 0.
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
  // The second frame's mtime must also land on the new record.
  if (ok) {
    auto mtime = ReadIntVariable(written, "mtime");
    ok = mtime.has_value() && mtime->size() == 8 && (*mtime)[4] == later.day &&
         (*mtime)[5] == later.hour && (*mtime)[6] == later.minute &&
         (*mtime)[7] == later.second;
    if (!ok) detail = "第二帧的 mtime 不在第 1 条记录上";
  }
  AllRanksExpect(ok, "追加一帧之后 time/mtime 或旧帧不对：" + detail, __LINE__);
}

// Volume rollover / new series must rebuild the file: Fortran's newseries_prim
// takes this path (switching files and resetting frame index once `mxhist_prim`
// is reached). Verified by time dimension returning to 1 and record 0 holding
// the newly written data.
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
  MPI_Barrier(MPI_COMM_WORLD);  // Same as above: all ranks must release the file before rebuilding.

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

// This checks the **written coverage**, not the physical content of the top
// level: the `k` loop actually reaches `lev1`, and dropping a level would be
// caught immediately because it reads level `nlevp1`. Whether the top level is
// real values or the `1e36` sentinel is determined by the kernel that produces
// it, not the writer (revised rule in §6.22: `TN/UN/VN/TE/TI` have sentinels at
// the top level in advanced frames because `dt:406`/`duv:384`/`settei:695`
// overwrite it in place with `spval`; the source echo frame has real values at
// the top level because the source file itself has real values). The fixture
// fills `tn` with analytic values, so this level must contain those analytic
// values rather than the sentinel.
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
      // The fixture's analytic values at the top level are around k=nlev (~1e1),
      // never 1e36.
      ok = (*top)[n] < 1.0e30;
      if (!ok) detail = "顶层写出的是哨兵";
    }
  }
  if (ok) {
    ok = RecordMatchesAnalytic(written, 0, 0.0, &detail);
  }
  AllRanksExpect(ok, "顶层这一层不对：" + detail, __LINE__);
}

// Appending a variable missing from the file must fail with an error rather than
// silently skipping — this is the sole guard for the design where the writer
// holds no counter and queries the frame index from the file itself: mismatched
// variable lists between series will trigger here.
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

// Composition of the main loop and the writer: put the **real**
// `WritePrimaryFrame` into the hook, run three steps (plus record 0 echo), and
// verify the file ends up with exactly four frames, per-frame mtime matching
// each step's timestamp, and per-frame content matching the time level passed
// to the writer. This tests three things previously verified only in isolation:
// the loop decides from the schedule whether to write at a step, passes
// `itp`/`itc` to the hook, and the writer determines the record index from the
// file's own `time` dimension length without holding any counter. The stub
// `step` hook only fills a new analytic value onto `itc` — advancing physics
// is not this test's job (see §6.23); its job is "one advance corresponds to
// one frame".
TEST_F(PrimaryWriteTest, TimeLoopWritesOneFramePerDueStep) {
  const std::vector<std::string> only_tn = {"TN"};
  const tiegcm::Grid& grid = input_.grid;
  FillAnalytic(state_->tn, state_->itp, 0.0);
  FillAnalytic(state_->tn, state_->itc, 0.0);

  tiegcm::LoopHooks hooks;
  hooks.step = [&](int istep, tiegcm::ModelTime,
                   tiegcm::State* s) -> std::expected<void, std::string> {
    // Fill a unique value onto `itc` each step: step n gets 0.5+0.1*n. The
    // writer reads `itc`, so frame n must equal this value.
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
  // Four frames: echo + three steps. The return value records written timestamps,
  // matching §6.23.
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
  // Frame 0 is the source level (offset 0); frame n is what step n wrote to itc.
  for (std::size_t rec = 0; ok && rec < 4; ++rec) {
    const double want = rec == 0 ? 0.0 : 0.5 + 0.1 * static_cast<double>(rec);
    ok = RecordMatchesAnalytic(written, rec, want, &detail);
    if (!ok) {
      detail += "（第 " + std::to_string(rec) + " 帧）";
    }
  }
  // Check mtime per frame: frame n is start + n*step.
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

// Without loading a 1-day case: write only TN on a 5-deg grid with
// max_histories=2; the third frame must roll over to stem_2.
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
  // Aurora parameters, reference pressure, and tides: exact values do not matter;
  // what matters is that each frame writes the values from `notes`.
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
    // Time variables: two frames at 0 h and 6 h, starting at day 80 00:00.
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
    // Aurora parameters, reference pressure, and tides.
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
    // `mag` is only defined and never written in Fortran; it is fill value in the reference file.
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
