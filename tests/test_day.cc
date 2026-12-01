// Full-day 2880-step comparison: degraded E=0 configuration run from day 81 00:00 to day 82 00:00,
// compared frame-by-frame against Fortran's 24-hour baseline with the same config. Baseline files are
// runs/oneday/prim_6h_noE.nc (5 frames at 0/6/12/18/24 h, float64) and sech_3h_noE.nc (8 frames at 3..24 h, float32).
//
// This test is tagged integration: it is a full model run, not a regression run repeatedly in the default suite.
// It does not fit in CTest's 600 s tier; see Doc 20 §7 for how to run:
//   ctest --test-dir cpp/build-o2 -L integration
// Debug builds (-O0) take hours to finish, so SKIP when __OPTIMIZE__ is not defined; serial entries
// (the np=1 gtest_discover_tests items) also SKIP — full-day comparison is fixed at 16 processes, matching
// the 16 processes of the Fortran baseline.
#include <gtest/gtest.h>
#include <json/json.h>
#include <mpi.h>
#include <netcdf.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "input.h"
#include "run_model.h"
#include "test_data.h"

namespace {

using tiegcm::testing::ConfigAvailable;
using tiegcm::testing::ConfigPath;
using tiegcm::testing::DimensionLength;
using tiegcm::testing::NetcdfFile;
using tiegcm::testing::ReadDoubleVariable;
using tiegcm::testing::ReadIntVariable;
using tiegcm::testing::ScratchDir;

constexpr double kSentinel = 1.0e30;

std::filesystem::path RepoRoot() {
  return std::filesystem::weakly_canonical(ConfigPath())
      .parent_path()
      .parent_path()
      .parent_path();
}

bool WriteDayConfig(const std::filesystem::path& base_config,
                    const std::filesystem::path& path, std::string* error) {
  std::ifstream in(base_config);
  if (!in) {
    *error = "无法打开 " + base_config.string();
    return false;
  }
  Json::CharReaderBuilder builder;
  Json::Value root;
  std::string errors;
  if (!Json::parseFromStream(builder, in, &root, &errors)) {
    *error = "无法解析 " + base_config.string() + "：" + errors;
    return false;
  }
  auto set_time = [](Json::Value* array, int day, int hour, int minute,
                     int second) {
    *array = Json::Value(Json::arrayValue);
    array->append(day);
    array->append(hour);
    array->append(minute);
    array->append(second);
  };
  root["label"] = "oneday_integration";
  set_time(&root["primary"]["start"], 81, 0, 0, 0);
  set_time(&root["primary"]["stop"], 82, 0, 0, 0);
  set_time(&root["primary"]["interval"], 0, 6, 0, 0);
  root["primary"]["output"] = (ScratchDir() / "oneday_it_prim.nc").string();
  set_time(&root["secondary"]["start"], 81, 3, 0, 0);
  set_time(&root["secondary"]["stop"], 82, 0, 0, 0);
  set_time(&root["secondary"]["interval"], 0, 3, 0, 0);
  root["secondary"]["output"] = (ScratchDir() / "oneday_it_sech.nc").string();
  root["source"]["file"] = (RepoRoot() / "runs/oneday/source_noE.nc").string();
  if (root.isMember("magnetic")) {
    root["magnetic"]["igrf_coeffs"] =
        (RepoRoot() / "cpp/data/igrf/igrf14coeffs.txt").string();
  }
  Json::StreamWriterBuilder writer;
  std::ofstream out(path);
  if (!out) {
    *error = "无法写入 " + path.string();
    return false;
  }
  out << Json::writeString(writer, root);
  return static_cast<bool>(out);
}

enum class GateKind { kRelative, kAbsoluteOverPeak, kRecordOnly };

struct Gate {
  const char* name;
  GateKind kind;
  double value;
};

// 2026-10-18 tightened per §6.30 ledger (Doc 20 §6.31). Primary history is float64:
// fields with measured relative diff <=1e-14 use 1e-9; OP/NE measured 4.6e-11/1.2e-10, use 1e-8.
// Relative diff of UN/VN is amplified by near-zero points, so keep abs/peak with bound 1e-12 (measured 5e-14/8e-14).
// Secondary history is float32: fields measured at 0 use 1e-6 (~10 ulp); N2 measured 1.9e-9 uses 1e-7;
// N4S measured 3.6e-12 uses 1e-8; NE measured 1.2e-7 (one ulp cell) uses 1e-5.
// UN/VN/WN abs/peak already have only 3-6x margin, do not tighten further.
const Gate kPrimary[] = {
    {"TN", GateKind::kRelative, 1.0e-9},
    {"UN", GateKind::kAbsoluteOverPeak, 1.0e-12},
    {"VN", GateKind::kAbsoluteOverPeak, 1.0e-12},
    {"O2", GateKind::kRelative, 1.0e-9},
    {"O1", GateKind::kRelative, 1.0e-9},
    {"OP", GateKind::kRelative, 1.0e-8},
    {"NE", GateKind::kRelative, 1.0e-8},
    {"TE", GateKind::kRelative, 1.0e-9},
    {"TI", GateKind::kRelative, 1.0e-9},
    {"NO", GateKind::kRelative, 1.0e-9},
    {"N2D", GateKind::kRelative, 1.0e-9},
    {"N4S", GateKind::kRelative, 1.0e-9},
    {"HE", GateKind::kRelative, 1.0e-9},
    {"AR", GateKind::kRelative, 1.0e-9},
};

// 2026-10-26: full-day secondary history abs/peak cannot be tighter than 1 float32 ULP.
// For UN at 18 h (k=39,j=23,i=0), primary double precision on both sides differs by only 1.21e-10 (rel
// 2.5e-14), but the two values straddle a float32 midpoint so secondary flips by 1 ULP;
// at peak 1.62e4, 1 ULP/peak = 3.0e-8, so the old 1e-8 gate would inevitably false-trigger. Across 4.6e6
// points, seeing one such tie has expectation ~1. UN/VN use 2^-23 (one float32 epsilon);
// WN's 2e-7 is already above that.
constexpr double kFloatUlpOverPeak = 1.1920929e-7;
const Gate kSecondary[] = {
    {"TN", GateKind::kRelative, 1.0e-6},
    {"UN", GateKind::kAbsoluteOverPeak, kFloatUlpOverPeak},
    {"VN", GateKind::kAbsoluteOverPeak, kFloatUlpOverPeak},
    {"WN", GateKind::kAbsoluteOverPeak, 2.0e-7},
    {"O2", GateKind::kRelative, 1.0e-6},
    {"O1", GateKind::kRelative, 1.0e-6},
    {"N2", GateKind::kRelative, 1.0e-7},
    {"NO", GateKind::kRelative, 1.0e-6},
    {"N4S", GateKind::kRelative, 1.0e-8},
    {"HE", GateKind::kRelative, 1.0e-6},
    {"NE", GateKind::kRelative, 1.0e-5},
    {"TE", GateKind::kRelative, 1.0e-6},
    {"TI", GateKind::kRelative, 1.0e-6},
    {"TEC", GateKind::kRelative, 1.0e-6},
    {"OP", GateKind::kRelative, 1.0e-6},
    {"Z", GateKind::kRelative, 1.0e-6},
    {"ZG", GateKind::kRelative, 1.0e-6},
};

struct Stats {
  double max_relative = 0;
  double max_absolute = 0;
  double absolute_over_peak = 0;
};

Stats CompareFrames(const std::vector<double>& ours,
                    const std::vector<double>& reference, int* compared) {
  Stats out;
  const std::size_t n = std::min(ours.size(), reference.size());
  double peak = 0;
  int count = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double a = ours[i];
    const double b = reference[i];
    if (!std::isfinite(a) || !std::isfinite(b)) continue;
    if (std::abs(a) >= kSentinel || std::abs(b) >= kSentinel) continue;
    const double absolute = std::abs(a - b);
    out.max_absolute = std::max(out.max_absolute, absolute);
    out.max_relative =
        std::max(out.max_relative, absolute / std::max(std::abs(b), 1.0));
    peak = std::max(peak, std::abs(b));
    ++count;
  }
  if (peak > 0) {
    out.absolute_over_peak = out.max_absolute / peak;
  }
  *compared = count;
  return out;
}

// rank 0 reads both files and compares variable-by-variable; returns false on structural mismatch (frame count or mtime).
bool CompareHistory(const std::filesystem::path& ours_path,
                    const std::filesystem::path& reference_path,
                    const Gate* gates, std::size_t gate_count,
                    const std::vector<int>& expected_mtime,
                    std::ofstream* ledger, std::string* error) {
  const NetcdfFile ours(ours_path);
  const NetcdfFile reference(reference_path);
  if (!ours.Ok()) {
    *error = ours.Error();
    return false;
  }
  if (!reference.Ok()) {
    *error = reference.Error();
    return false;
  }
  size_t ours_frames = 0;
  size_t reference_frames = 0;
  if (!DimensionLength(ours, "time", &ours_frames) ||
      !DimensionLength(reference, "time", &reference_frames)) {
    *error = "历史里没有 time 维";
    return false;
  }
  if (ours_frames != reference_frames) {
    *error = "帧数不同：" + std::to_string(ours_frames) + " 对 " +
             std::to_string(reference_frames);
    return false;
  }
  auto mtime = ReadIntVariable(ours, "mtime");
  if (!mtime || mtime->size() != expected_mtime.size()) {
    *error = mtime ? "mtime 长度不符" : mtime.error();
    return false;
  }
  for (std::size_t i = 0; i < expected_mtime.size(); ++i) {
    if ((*mtime)[i] != expected_mtime[i]) {
      *error = "mtime[" + std::to_string(i) + "] 期望 " +
               std::to_string(expected_mtime[i]) + " 实得 " +
               std::to_string((*mtime)[i]);
      return false;
    }
  }
  // Coordinates must also match reference bitwise: lev/ilev were both written as Zpmid once, giving right fields with wrong headers.
  for (const char* coord : {"lon", "lat", "lev", "ilev"}) {
    auto a = ReadDoubleVariable(ours, coord);
    auto b = ReadDoubleVariable(reference, coord);
    bool ok = a.has_value() && b.has_value() && a->size() == b->size();
    if (ok) {
      for (std::size_t i = 0; i < a->size(); ++i) {
        if ((*a)[i] != (*b)[i]) {
          ok = false;
          break;
        }
      }
    }
    if (!ok) {
      *error = std::string("坐标 ") + coord + " 与参考不一致";
      return false;
    }
  }

  for (std::size_t g = 0; g < gate_count; ++g) {
    const Gate& gate = gates[g];
    auto ours_values = ReadDoubleVariable(ours, gate.name);
    auto ref_values = ReadDoubleVariable(reference, gate.name);
    if (!ours_values || !ref_values) {
      *error = std::string(gate.name) + " 读取失败";
      return false;
    }
    int compared = 0;
    const Stats stats = CompareFrames(*ours_values, *ref_values, &compared);
    if (ledger != nullptr) {
      *ledger << gate.name << ' ' << stats.max_relative << ' '
              << stats.max_absolute << ' ' << stats.absolute_over_peak << ' '
              << compared << '\n';
    }
    if (gate.kind == GateKind::kRelative) {
      EXPECT_LE(stats.max_relative, gate.value)
          << gate.name << " 的最大相对差 " << stats.max_relative
          << " 超过整日门禁 " << gate.value;
    } else if (gate.kind == GateKind::kAbsoluteOverPeak) {
      EXPECT_LE(stats.absolute_over_peak, gate.value)
          << gate.name << " 的最大绝对差/峰值 " << stats.absolute_over_peak
          << " 超过整日门禁 " << gate.value;
    }
  }
  return true;
}

// p0, grav, gask from cons.F. Column mass uses hydrostatic relation dm = dp/g, p = p0*exp(-Z).
constexpr double kP0 = 5.0e-4;
constexpr double kGrav = 870.0;
constexpr double kGask = 8.314e7;
// Full-day column integral acceptance from plan (Doc 20 §7, WP5/WP6). Measured ~1e-16, see §6.31.
constexpr double kColumnRelative = 1.0e-10;

struct ColumnIntegrals {
  double o2 = 0;
  double o1 = 0;
  double he = 0;
  double n2 = 0;
  double mass = 0;
  double enthalpy = 0;
  double kinetic = 0;
  int skipped = 0;
};

// Compute area-weighted column integrals for one frame. Vertically sum only the nlev layers between interfaces
// (the extra top layer in the file is above the interface, where TN etc. hold sentinels). N2 is taken as
// 1-O2-O1-HE, so the sum of all four and mass are global sums of Δp/g independent of prognostic fields;
// what separates the two sides are O2/O1/HE, enthalpy, and kinetic energy.
// Specific heat of enthalpy is mass-weighted: diatomic 7/2, monatomic 5/2, in erg/g/K.
ColumnIntegrals IntegrateFrame(
    const std::vector<double>& o2, const std::vector<double>& o1,
    const std::vector<double>& he, const std::vector<double>& tn,
    const std::vector<double>& un, const std::vector<double>& vn, int nlev,
    int nlat, int nlon, const double* lat_deg, double dlat_deg, double dlon_deg,
    double zibot, double dlev) {
  ColumnIntegrals out;
  const double dlat = dlat_deg * tiegcm::testing::kDtr;
  const double dlon = dlon_deg * tiegcm::testing::kDtr;
  std::vector<double> layer_mass(static_cast<std::size_t>(nlev));
  for (int k = 0; k < nlev; ++k) {
    const double z0 = zibot + k * dlev;
    const double z1 = z0 + dlev;
    layer_mass[static_cast<std::size_t>(k)] =
        kP0 * (std::exp(-z0) - std::exp(-z1)) / kGrav;
  }
  auto at = [&](const std::vector<double>& field, int k, int j, int i) {
    return field[(static_cast<std::size_t>(k) * nlat +
                  static_cast<std::size_t>(j)) *
                     nlon +
                 i];
  };
  for (int j = 0; j < nlat; ++j) {
    const double area =
        std::cos(lat_deg[j] * tiegcm::testing::kDtr) * dlat * dlon;
    for (int i = 0; i < nlon; ++i) {
      for (int k = 0; k < nlev; ++k) {
        const double po2 = at(o2, k, j, i);
        const double po1 = at(o1, k, j, i);
        const double phe = at(he, k, j, i);
        const double temp = at(tn, k, j, i);
        const double u = at(un, k, j, i);
        const double v = at(vn, k, j, i);
        if (std::abs(po2) >= kSentinel || std::abs(po1) >= kSentinel ||
            std::abs(phe) >= kSentinel || std::abs(temp) >= kSentinel ||
            std::abs(u) >= kSentinel || std::abs(v) >= kSentinel) {
          ++out.skipped;
          continue;
        }
        const double pn2 = 1.0 - po2 - po1 - phe;
        const double dm = layer_mass[static_cast<std::size_t>(k)] * area;
        const double cp = kGask * (po2 * 3.5 / 32.0 + po1 * 2.5 / 16.0 +
                                   phe * 2.5 / 4.0 + pn2 * 3.5 / 28.0);
        out.o2 += po2 * dm;
        out.o1 += po1 * dm;
        out.he += phe * dm;
        out.n2 += pn2 * dm;
        out.mass += dm;
        out.enthalpy += cp * temp * dm;
        out.kinetic += 0.5 * (u * u + v * v) * dm;
      }
    }
  }
  return out;
}

void ExpectColumnClose(const char* name, double ours, double reference,
                       std::ofstream* ledger) {
  const double relative =
      std::abs(ours - reference) / std::max(std::abs(reference), 1.0);
  if (ledger != nullptr) {
    *ledger << name << ' ' << relative << ' ' << ours << ' ' << reference
            << '\n';
  }
  EXPECT_LE(relative, kColumnRelative)
      << name << " 柱积分相对差 " << relative << " 超过 " << kColumnRelative;
}

// Read one frame of primary history (time is outermost dim) and compare seven column integrals against reference.
// lev length is nlev + 1; the topmost layer does not enter the integral.
bool CompareColumnIntegrals(const std::filesystem::path& ours_path,
                            const std::filesystem::path& reference_path,
                            std::ofstream* ledger, std::string* error) {
  const NetcdfFile ours(ours_path);
  const NetcdfFile reference(reference_path);
  if (!ours.Ok() || !reference.Ok()) {
    *error = ours.Ok() ? reference.Error() : ours.Error();
    return false;
  }
  auto lat = ReadDoubleVariable(ours, "lat");
  auto lon = ReadDoubleVariable(ours, "lon");
  auto ilev = ReadDoubleVariable(ours, "ilev");
  if (!lat || !lon || !ilev || lat->size() < 1 || lon->size() < 1 ||
      ilev->size() < 2) {
    *error = "柱积分缺少 lat/lon/ilev";
    return false;
  }
  const int nlat = static_cast<int>(lat->size());
  const int nlon = static_cast<int>(lon->size());
  const int nlev_file = static_cast<int>(ilev->size());
  const int nlev = nlev_file - 1;
  const double zibot = (*ilev)[0];
  const double dlev = (*ilev)[1] - (*ilev)[0];
  const double dlat = nlat > 1 ? (*lat)[1] - (*lat)[0] : 2.5;
  const double dlon = nlon > 1 ? (*lon)[1] - (*lon)[0] : 2.5;
  const char* names[] = {"O2", "O1", "HE", "TN", "UN", "VN"};
  std::vector<double> ours_fields[6];
  std::vector<double> ref_fields[6];
  for (int n = 0; n < 6; ++n) {
    auto a = ReadDoubleVariable(ours, names[n]);
    auto b = ReadDoubleVariable(reference, names[n]);
    if (!a || !b) {
      *error = std::string(names[n]) + " 读取失败";
      return false;
    }
    ours_fields[n] = std::move(*a);
    ref_fields[n] = std::move(*b);
  }
  const std::size_t frame = static_cast<std::size_t>(nlev_file) * nlat * nlon;
  if (frame == 0 || ours_fields[0].size() % frame != 0 ||
      ours_fields[0].size() != ref_fields[0].size()) {
    *error = "柱积分的帧长与变量长度不符";
    return false;
  }
  const int ntime = static_cast<int>(ours_fields[0].size() / frame);
  if (ledger != nullptr) {
    *ledger << "column relative ours reference\n";
  }
  for (int t = 0; t < ntime; ++t) {
    const std::size_t offset = static_cast<std::size_t>(t) * frame;
    auto slice = [&](const std::vector<double>& field) {
      return std::vector<double>(
          field.begin() + static_cast<std::ptrdiff_t>(offset),
          field.begin() + static_cast<std::ptrdiff_t>(offset + frame));
    };
    const ColumnIntegrals a = IntegrateFrame(
        slice(ours_fields[0]), slice(ours_fields[1]), slice(ours_fields[2]),
        slice(ours_fields[3]), slice(ours_fields[4]), slice(ours_fields[5]),
        nlev, nlat, nlon, lat->data(), dlat, dlon, zibot, dlev);
    const ColumnIntegrals b = IntegrateFrame(
        slice(ref_fields[0]), slice(ref_fields[1]), slice(ref_fields[2]),
        slice(ref_fields[3]), slice(ref_fields[4]), slice(ref_fields[5]), nlev,
        nlat, nlon, lat->data(), dlat, dlon, zibot, dlev);
    EXPECT_EQ(a.skipped, 0) << "第 " << t << " 帧积分层里有哨兵";
    EXPECT_EQ(b.skipped, 0) << "参考第 " << t << " 帧积分层里有哨兵";
    const double values_a[] = {a.o2,   a.o1,       a.he,     a.n2,
                               a.mass, a.enthalpy, a.kinetic};
    const double values_b[] = {b.o2,   b.o1,       b.he,     b.n2,
                               b.mass, b.enthalpy, b.kinetic};
    const char* labels[] = {"O2", "O1", "HE", "N2", "MASS", "H", "KE"};
    for (int q = 0; q < 7; ++q) {
      const std::string row = std::string(labels[q]) + " t" + std::to_string(t);
      ExpectColumnClose(row.c_str(), values_a[q], values_b[q], ledger);
    }
  }
  return true;
}

TEST(ColumnIntegral, UniformMixtureMatchesThePressureColumn) {
  // Two layers, single column, uniform mixing ratios. Expected values are independently computed literals, not
  // back-substituted from the function under test. zibot=0, dlev=1, lat=0, dlat=dlon=2.5 deg,
  // O2/O1/HE = 0.2/0.3/0.1, T=200, U=300, V=400. Top layer (k=2) filled with sentinels; integral must not read it.
  constexpr int kNlevFile = 3;
  constexpr int kNlev = 2;
  std::vector<double> o2(kNlevFile, 0.2);
  std::vector<double> o1(kNlevFile, 0.3);
  std::vector<double> he(kNlevFile, 0.1);
  std::vector<double> tn(kNlevFile, 200.0);
  std::vector<double> un(kNlevFile, 300.0);
  std::vector<double> vn(kNlevFile, 400.0);
  o2[2] = o1[2] = he[2] = tn[2] = un[2] = vn[2] = 1.0e36;
  const double lat = 0.0;
  const ColumnIntegrals got = IntegrateFrame(o2, o1, he, tn, un, vn, kNlev, 1,
                                             1, &lat, 2.5, 2.5, 0.0, 1.0);
  EXPECT_EQ(got.skipped, 0);
  EXPECT_NEAR(got.mass, 9.46091720549814e-10, 1e-24);
  EXPECT_NEAR(got.o2, 1.892183441099628e-10, 1e-24);
  EXPECT_NEAR(got.o1, 2.838275161649442e-10, 1e-24);
  EXPECT_NEAR(got.he, 9.46091720549814e-11, 1e-25);
  EXPECT_NEAR(got.n2, 3.784366882199256e-10, 1e-24);
  EXPECT_NEAR(got.enthalpy, 2.8513548796860433, 1e-12);
  EXPECT_NEAR(got.kinetic, 0.00011826146506872675, 1e-18);
}

TEST(DayRunTest, FullDayMatchesTheFortranFrames) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 16) {
    GTEST_SKIP() << "整日对拍固定 16 进程（与 Fortran 基准一致）";
  }
#ifndef __OPTIMIZE__
  GTEST_SKIP() << "整日对拍只在优化构建里跑：ctest --test-dir cpp/build-o2 -L "
                  "integration";
#endif
  if (!ConfigAvailable()) {
    GTEST_SKIP() << "缺少 " << ConfigPath();
  }
  const std::filesystem::path repo = RepoRoot();
  const std::filesystem::path noe_config =
      repo / "runs/oneday/tiegcm_1day_noE.json";
  const std::filesystem::path prim_ref = repo / "runs/oneday/prim_6h_noE.nc";
  const std::filesystem::path sech_ref = repo / "runs/oneday/sech_3h_noE.nc";
  if (!std::filesystem::exists(noe_config) ||
      !std::filesystem::exists(prim_ref) ||
      !std::filesystem::exists(sech_ref)) {
    GTEST_SKIP() << "缺少 E=0 配置或整日参考文件";
  }

  const std::filesystem::path config_path =
      ScratchDir() / "oneday_integration.json";
  std::string prepare_error;
  bool prepared = true;
  if (rank == 0) {
    prepared = WriteDayConfig(noe_config, config_path, &prepare_error);
  }
  int ok = prepared ? 1 : 0;
  MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
  ASSERT_EQ(ok, 1) << (rank == 0 ? prepare_error : "0 号秩写配置失败");
  MPI_Barrier(MPI_COMM_WORLD);

  auto input = tiegcm::Input::Load(config_path);
  ASSERT_TRUE(input.has_value()) << input.error();
  ASSERT_EQ(input->nstep, 2880) << "整日算例应为 2880 步";
  auto summary = tiegcm::RunModel(*input);
  ASSERT_TRUE(summary.has_value()) << summary.error();
  ASSERT_EQ(summary->steps, 2880);

  if (rank == 0) {
    std::ofstream ledger(ScratchDir() / "oneday_integration_ledger.txt");
    ledger.precision(6);
    ledger << "field max_relative max_absolute absolute_over_peak compared\n";
    std::string error;
    const std::vector<int> prim_mtime = {81, 0, 0,  0,  81, 6, 0,  0, 81, 12,
                                         0,  0, 81, 18, 0,  0, 82, 0, 0,  0};
    const std::vector<int> sech_mtime = {
        81, 3,  0, 0, 81, 6,  0, 0, 81, 9,  0, 0, 81, 12, 0, 0,
        81, 15, 0, 0, 81, 18, 0, 0, 81, 21, 0, 0, 82, 0,  0, 0};
    bool prim_ok =
        CompareHistory(ScratchDir() / "oneday_it_prim.nc", prim_ref, kPrimary,
                       std::size(kPrimary), prim_mtime, &ledger, &error);
    EXPECT_TRUE(prim_ok) << "主历史：" << error;
    ledger << "--- secondary ---\n";
    bool sech_ok =
        CompareHistory(ScratchDir() / "oneday_it_sech.nc", sech_ref, kSecondary,
                       std::size(kSecondary), sech_mtime, &ledger, &error);
    EXPECT_TRUE(sech_ok) << "次历史：" << error;
    ledger << "--- columns ---\n";
    bool columns_ok = CompareColumnIntegrals(ScratchDir() / "oneday_it_prim.nc",
                                             prim_ref, &ledger, &error);
    EXPECT_TRUE(columns_ok) << "柱积分：" << error;
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

// Without rerunning 2880 steps, re-verify the full-day primary history already sitting in scratch.
// By default these two env vars are unset so the test skips without entering the loop.
TEST(DayRunTest, RecordedDayColumnIntegrals) {
  const char* ours_env = std::getenv("TIEGCM_DAY_PRIM");
  const char* ref_env = std::getenv("TIEGCM_DAY_REF");
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  // rank 0 takes a second or two to read the files. Let all ranks follow the same path before deciding to
  // skip, otherwise other ranks advance prematurely into the next test containing collective communication.
  if (ours_env != nullptr && ref_env != nullptr && rank == 0) {
    std::string error;
    EXPECT_TRUE(CompareColumnIntegrals(ours_env, ref_env, nullptr, &error))
        << error;
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (ours_env == nullptr || ref_env == nullptr) {
    GTEST_SKIP() << "未设置 TIEGCM_DAY_PRIM / TIEGCM_DAY_REF";
  }
}

}  // namespace
