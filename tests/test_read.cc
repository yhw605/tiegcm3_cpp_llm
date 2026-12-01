// Decomposition + source field read + halo fill comparison tests.
// Depends on the source history referenced by config.json (read in and compare point-by-point, then re-compare after filling halos).
// Every MPI rank runs the full test list: collective operations must occur on all ranks. Skips all tests if data is missing.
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

// Assert across all ranks consistently: if any rank has local_ok=false, all ranks fail.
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

// Read reference slice for 'name' on this rank's interior grid points (time frame itime).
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

// Read source fields and open reference history, shared across tests.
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

  // The six lower boundary surfaces match the subdomain shape, in fixed order:
  // TLBC/ULBC/VLBC/TLBC_NM/ULBC_NM/VLBC_NM.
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

// Interior grid points must match the source history point-by-point; halos must be 0 after reading.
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

// The sum of lon-lat points owned by all ranks must cover the entire globe.
TEST_F(SourceReadTest, DomainsTileTheWholeGlobe) {
  const int owned =
      (domain_->ReadLon1(input_.grid.Nlonp4()) - domain_->ReadLon0() + 1) *
      (domain_->Lat1() - domain_->Lat0() + 1);
  int covered = 0;
  MPI_Allreduce(&owned, &covered, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  EXPECT_EQ(covered, input_.grid.Nlon() * input_.grid.Nlat())
      << "各进程覆盖的经纬点数之和不是全场";
}

// After FillHalos, interior grid points still match the source field (halos do not corrupt read data).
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

// Single-process longitude periodic points: first two columns = trailing periodic columns (cross-pole/longitude wraparound).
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

  // Known value of the opposite-longitude formula at nlonp4=148.
  if (input_.grid.Nlonp4() == 148) {
    EXPECT_EQ(tiegcm::OppositeLongitude(1, 148), 73);
  }
}

// When switches are disabled, Fortran's reader **does not read the file**: rdf4d zeros out
// POTEN (dynamo<=0) as well as HE and HE_NM (calc_helium<=0) before returning (nchist.F:1053-1070);
// readsource then sees helium still at field_initval (0, fields.F:24), so it clamps he and he_nm to
// pshelb=0.1154e-5 (lbc.F:36) — a whole-array operation covering both time levels and halos
// (rdsource.F:178-183). Without this step, the top levels in degraded configurations get extra helium:
// helium has the largest coefficients in cpktkm (5/4 for cp, 299 for kt), boosting cp/kt by 1.4x above
// 350 km, while the four km coefficients (4.03/3.9/3.84/3.42) are nearly equal and po2+po1+phe+pn2≡1,
// so km does not change by a single bit — this discrepancy hid across an entire WP in single-step
// comparisons until the CP/KT/KM probe exposed it.
TEST_F(SourceReadTest, DisabledSwitchesSuppressTheirSourceVariables) {
  constexpr double kPshelb = 0.1154e-5;
  const int nlev = input_.grid.Nlevp1();
  const int read_lon0 = domain_->ReadLon0();
  const int read_lon1 = domain_->ReadLon1(input_.grid.Nlonp4());

  // Precondition: the source field itself has non-constant helium and nonzero potential; otherwise the assertions below are vacuous.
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

// Longitude column mapping itself. The point-by-point check below cannot catch it: all six surfaces
// in this source history are constant (TLBC/TLBC_NM constant 181 K, ULBC/VLBC all 0, measured min=max),
// so changing offset 3 to 2 or 4 leaves point-by-point comparison unchanged. Therefore, pin the mapping
// here with a literal table — expected values are not computed with the same formula, so changing the
// constant in source code will be exposed.
TEST(SourceBoundaryColumn, FileSliceStartsAtModelColumnThree) {
  constexpr int nlon = 144;  // 2.5 deg global longitude count, matching runs/oneday source history
  // The nlon columns in the file correspond to model columns 3..nlon+2 (periodic points are not in the file).
  EXPECT_EQ(tiegcm::SourceBoundaryColumn(3, nlon), 0);
  EXPECT_EQ(tiegcm::SourceBoundaryColumn(4, nlon), 1);
  EXPECT_EQ(tiegcm::SourceBoundaryColumn(145, nlon), 142);
  EXPECT_EQ(tiegcm::SourceBoundaryColumn(146, nlon), 143);
  // Periodic ghost columns wrap around the same circle: 1, 2 copy nlon+1, nlon+2; nlon+3, nlon+4 copy
  // 3, 4 — these are the columns swapped in by mp_periodic_f2d.
  EXPECT_EQ(tiegcm::SourceBoundaryColumn(1, nlon), 142);
  EXPECT_EQ(tiegcm::SourceBoundaryColumn(2, nlon), 143);
  EXPECT_EQ(tiegcm::SourceBoundaryColumn(147, nlon), 0);
  EXPECT_EQ(tiegcm::SourceBoundaryColumn(148, nlon), 1);
  // Monotonic column-by-column, and periodic columns match the original columns they copy.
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

// Six lower boundary surfaces (TLBC/ULBC/VLBC and the three *_NM). Fortran does this in two steps:
// rdlbc inside nc_rdhist reads the subdomain (nchist.F:816-828), and rdsource calls mp_periodic_f2d
// to fill the periodic columns on end tasks (rdsource.F:120-140). We have each task read the full
// longitude circle and index by gindex=(i-3) mod nlon, merging two steps into one without MPI.
//
// This case was added on 2026-10-15: previously C++ had never read these six surfaces, leaving tlbc=0,
// so chapman's ti(1,:)=tlbc gave rtrp=sqrt(rp*gamma/ti)=inf, which multiplied by 0 from the large zenith
// angle asymptotics produced NaN — the bottom layer of sco2/sco1/scn2 became all NaN on periodic columns,
// propagating into qrj's qo2p/qn2p/qnp/qnop and elden's ne/nplus/n2p/nop. It hid for three WPs and was
// only exposed when wiring elden directly aborted the process (std::polar rho>=0 assertion).
//
// This test verifies "whether they are read and whether the names match", not longitude mapping (pinned
// by the table test above): the data itself is flat in longitude.
TEST_F(SourceReadTest, LowerBoundariesComeFromTheSourceFile) {
  const char* names[6] = {"TLBC",    "ULBC",    "VLBC",
                          "TLBC_NM", "ULBC_NM", "VLBC_NM"};
  const int lat0 = domain_->Lat0();
  const int lat1 = domain_->Lat1();
  const int nlon = input_.grid.Nlon();
  const std::size_t frame = 0;  // source history only has this initial frame

  for (int n = 0; n < 6; ++n) {
    const std::vector<size_t> start = {frame, static_cast<size_t>(lat0 - 1), 0};
    const std::vector<size_t> count = {1, static_cast<size_t>(lat1 - lat0 + 1),
                                       static_cast<size_t>(nlon)};
    auto values =
        tiegcm::testing::ReadDoubleVariable(*source_, names[n], start, count);
    ASSERT_TRUE(values.has_value()) << values.error();
    const std::vector<double>& ref = *values;
    const tiegcm::Surface& face = (*surfaces_)[static_cast<std::size_t>(n)];

    // The full longitude circle is read, so periodic columns are checked too: model column i corresponds to
    // (i-3) mod nlon in the file; i=1,2 wrap to nlon+1,nlon+2, and i=nlonp3,nlonp4 wrap to 3,4. This is
    // especially important with multiple processes — periodic columns owned by end tasks come from another
    // task's longitude slice, whereas here every task reads the full circle so comparison is independent of task split.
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

  // Non-empty check: in the noE source history, TLBC is constant 181 K and TLBC_NM is also 181 K, while
  // ULBC/VLBC are 0. Thus "TLBC non-zero everywhere" proves the read actually occurred and pins down any
  // name swap between TLBC and ULBC/VLBC (swapping them would make TLBC all 0).
  const tiegcm::Surface& tlbc = (*surfaces_)[SourceReadTest::kTlbc];
  const tiegcm::Surface& tlbc_nm = (*surfaces_)[SourceReadTest::kTlbcNm];
  bool tlbc_nonzero = true;
  bool tlbc_nm_nonzero = true;
  bool tlbc_matches_nm = true;
  for (int j = lat0; j <= lat1; ++j) {
    for (int i = domain_->Lon0(); i <= domain_->Lon1(); ++i) {
      if (tlbc(i, j) == 0.0) tlbc_nonzero = false;
      if (tlbc_nm(i, j) == 0.0) tlbc_nm_nonzero = false;
      // At the initial frame, Fortran's tlbc and tlbc_nm are both 181 (same constant in the source file);
      // they diverge after this step via dt.F:411.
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

// Overwrite several integer/float variables in the file with 0 (keeping the variables themselves). Returns failure reason.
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

// Three "substitute only when whole array is 0" fallbacks (rdsource.F:156-183). All three are non-zero
// in this case's source history, so normal reads never hit them — force these branches using a copy
// where HE/AR/N2D_NM are zeroed. calc_helium is intentionally set true; otherwise the switch step
// fills helium directly and the "missing from file" path wouldn't be tested.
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
