// 写次历史：注册表（名字→轴/单位/长名/来源）、两个现算诊断（WN、TEC）的列式
// 重述、float32 与属性、哨兵透传、「已知但没有生产者就不定义」、以及多帧追加。
// 依赖 config.json 与源历史（只为拿网格与请求表）；缺数据时跳过。
#include <gtest/gtest.h>
#include <mpi.h>
#include <netcdf.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "domain.h"
#include "input.h"
#include "model_time.h"
#include "secondary.h"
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

void AllRanksExpect(bool local_ok, const std::string& message, int line) {
  int failed = local_ok ? 0 : 1;
  int any_failed = 0;
  MPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  EXPECT_EQ(any_failed, 0) << "line " << line << ": " << message;
}

std::string Join(const std::vector<std::string>& items) {
  std::string text;
  for (const auto& item : items) {
    text += item;
    text += ' ';
  }
  return text;
}

std::string AttributeText(const NetcdfFile& file, const std::string& name,
                          const char* attr) {
  const int var_id = VariableId(file, name);
  if (var_id < 0) {
    return {};
  }
  size_t length = 0;
  if (nc_inq_attlen(file.Id(), var_id, attr, &length) != NC_NOERR) {
    return {};
  }
  std::string text(length, '\0');
  // nc_get_att_text 不补终止符，也不保证右对齐——按属性长度读满再收尾。
  if (nc_get_att_text(file.Id(), var_id, attr, text.data()) != NC_NOERR) {
    return {};
  }
  while (!text.empty() && (text.back() == '\0' || text.back() == ' ')) {
    text.pop_back();
  }
  return text;
}

// 变量的类型与各轴维度名。第二轴的名字就是要判的「lev 还是 ilev」。
struct VarShape {
  nc_type type = NC_NAT;
  std::vector<std::string> dims;
  std::vector<size_t> lengths;
};

VarShape VariableShape(const NetcdfFile& file, const std::string& name) {
  VarShape shape;
  const int var_id = VariableId(file, name);
  if (var_id < 0) {
    return shape;
  }
  nc_inq_vartype(file.Id(), var_id, &shape.type);
  int ndims = 0;
  nc_inq_varndims(file.Id(), var_id, &ndims);
  std::vector<int> dimids(static_cast<size_t>(ndims));
  nc_inq_vardimid(file.Id(), var_id, dimids.data());
  for (const int dimid : dimids) {
    char text[NC_MAX_NAME + 1] = {0};
    nc_inq_dimname(file.Id(), dimid, text);
    shape.dims.emplace_back(text);
    size_t length = 0;
    nc_inq_dimlen(file.Id(), dimid, &length);
    shape.lengths.push_back(length);
  }
  return shape;
}

class SecondaryWriteTest : public ::testing::Test {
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
    // ZG 不在 State 里（它是 ThermalWorkspace 的逐纬暂存），测试自备一份同形状的。
    zg_ = std::make_unique<tiegcm::Field<3>>(
        std::array<int, 3>{1, domain_->Lon0() - 2, domain_->Lat0() - 2},
        std::array<int, 3>{input_.grid.Nlevp1(), domain_->Lon1() + 2,
                           domain_->Lat1() + 2});

    output_ = tiegcm::testing::ScratchDir() /
              (std::string("cpp_sech_") +
               ::testing::UnitTest::GetInstance()->current_test_info()->name() +
               "_" + std::to_string(size_) + "proc.nc");
  }

  void TearDown() override {
    if (rank_ == 0 && !output_.empty()) {
      std::filesystem::remove(output_);
    }
  }

  // 解析廓线全部取二进制精确的数：写出是 float32，任何末位舍入都会让「逐位
  // 相等」这条断言变成运气测试。
  //   z(k,i,j)     = 100 + 4k + 0.5k² + 0.25i + 0.125j  → 层间距 4.5+k，与 i、j 无关
  //   omega(k,i)   = 1 + 0.25k + 0.125i
  //   ne(k,i,j)    = 2 + 0.5k + 0.125i + 0.0625j
  //   一般场       = offset + k + 0.25i + 0.125j
  static double ZValue(int k, int i, int j) {
    return 100.0 + 4.0 * k + 0.5 * k * k + 0.25 * i + 0.125 * j;
  }
  static double OmegaValue(int k, int i) { return 1.0 + 0.25 * k + 0.125 * i; }
  static double NeBase(int i, int j) { return 2.0 + 0.125 * i + 0.0625 * j; }
  static double GenericValue(double offset, int k, int i, int j) {
    return offset + static_cast<double>(k) + 0.25 * i + 0.125 * j;
  }

  void Fill4(tiegcm::Field<4>& field, int level, double offset) {
    for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
      for (int i = domain_->Lon0(); i <= domain_->Lon1(); ++i) {
        for (int k = 1; k <= input_.grid.Nlevp1(); ++k) {
          field(k, i, j, level) = GenericValue(offset, k, i, j);
        }
      }
    }
  }

  void FillColumnProfiles(int level) {
    for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
      for (int i = domain_->Lon0(); i <= domain_->Lon1(); ++i) {
        for (int k = 1; k <= input_.grid.Nlevp1(); ++k) {
          state_->z(k, i, j, level) = ZValue(k, i, j);
          state_->omega(k, i, j, level) = OmegaValue(k, i);
          state_->ne(k, i, j, level) = NeBase(i, j) + 0.5 * k;
        }
      }
    }
  }

  void Fill3(tiegcm::Field<3>& field, double offset) {
    for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
      for (int i = domain_->Lon0(); i <= domain_->Lon1(); ++i) {
        for (int k = 1; k <= input_.grid.Nlevp1(); ++k) {
          field(k, i, j) = GenericValue(offset, k, i, j);
        }
      }
    }
  }

  // 文件第 i 列（1 基）= 模型列 i+2（PutSlab 的 start[3]=lon0-3）。
  static int FileToModelLon(int i) { return i + 2; }

  std::expected<void, std::string> Write(const std::vector<std::string>& names,
                                         int level, bool new_series,
                                         const tiegcm::Field<3>* zg) {
    tiegcm::SecondarySources sources;
    sources.state = state_.get();
    sources.zg = zg;
    return tiegcm::WriteSecondaryFrame(output_, input_.grid, *domain_,
                                       ntask_lon_, ntask_lat_, when_, names,
                                       sources, level, new_series);
  }

  // 读文件第 record 帧、第 level 层的整张 (lat,lon) 面；level=0 表示二维量。
  std::vector<double> ReadPlane(const NetcdfFile& file, const std::string& name,
                                std::size_t record, int level) const {
    const int nlat = input_.grid.Nlat();
    const int nlon = input_.grid.Nlon();
    std::vector<size_t> start;
    std::vector<size_t> count;
    if (level == 0) {
      start = {record, 0, 0};
      count = {1, static_cast<size_t>(nlat), static_cast<size_t>(nlon)};
    } else {
      start = {record, static_cast<size_t>(level - 1), 0, 0};
      count = {1, 1, static_cast<size_t>(nlat), static_cast<size_t>(nlon)};
    }
    auto values = ReadDoubleVariable(file, name, std::span<const size_t>(start),
                                     std::span<const size_t>(count));
    if (!values) {
      ADD_FAILURE() << name << " 读不到：" << values.error();
      return {};
    }
    return *values;
  }

  // 整张面逐点比对；want(k,i_file,j_file) 用模型下标写，偏移只在这一处发生。
  bool PlaneMatches(const std::vector<double>& values, double offset, int k,
                    std::string* detail) const {
    const int nlat = input_.grid.Nlat();
    const int nlon = input_.grid.Nlon();
    if (values.size() != static_cast<size_t>(nlat * nlon)) {
      *detail = "格点数不对";
      return false;
    }
    for (int j = 1; j <= nlat; ++j) {
      for (int i = 1; i <= nlon; ++i) {
        const double want = GenericValue(offset, k, FileToModelLon(i), j);
        const std::size_t index = static_cast<size_t>(j - 1) * nlon + (i - 1);
        if (values[index] != want) {
          *detail = "(i,j)=(" + std::to_string(i) + "," + std::to_string(j) +
                    ") 期望 " + std::to_string(want) + " 实得 " +
                    std::to_string(values[index]);
          return false;
        }
      }
    }
    return true;
  }

  int rank_ = 0;
  int size_ = 1;
  tiegcm::Input input_;
  std::optional<tiegcm::Domain> domain_;
  std::unique_ptr<tiegcm::State> state_;
  std::unique_ptr<tiegcm::Field<3>> zg_;
  int ntask_lon_ = 1;
  int ntask_lat_ = 1;
  std::filesystem::path output_;
  tiegcm::ModelTime when_{1, 0, 0, 30};
};

// 注册表必须覆盖 JSON 请求的每一名；六个强制名只在缺位时补、不重复。
// Fortran 的 addfld 认不出的名字是静默丢弃（addfld.F:187-195），所以这条只能
// 在解析侧立，不能指望写出方报错。
TEST_F(SecondaryWriteTest, RequestedNamesAreAllKnownAndMandatoryOnesAppend) {
  std::vector<std::string> missing;
  for (const auto& name : input_.secondary.fields) {
    if (!tiegcm::KnownSecondaryName(name)) {
      missing.push_back(name);
    }
  }
  AllRanksExpect(missing.empty(),
                 "JSON 请求了注册表里没有的次历史名：" + Join(missing),
                 __LINE__);
  AllRanksExpect(tiegcm::KnownSecondaryName("PARDRAG_U") &&
                     tiegcm::KnownSecondaryName("PARDRAG_V"),
                 "PARDRAG_U/V 不在次历史注册表里", __LINE__);
  AllRanksExpect(tiegcm::KnownSecondaryName("SIGMA1") &&
                     tiegcm::KnownSecondaryName("SIGMA2") &&
                     tiegcm::KnownSecondaryName("QAMIE1") &&
                     tiegcm::KnownSecondaryName("QWIND1"),
                 "dyndiag 四个名不在次历史注册表里", __LINE__);
  AllRanksExpect(tiegcm::KnownSecondaryName("TIEPOT") &&
                     tiegcm::KnownSecondaryName("TIEEKV") &&
                     tiegcm::KnownSecondaryName("TIEEFX") &&
                     tiegcm::KnownSecondaryName("POTG") &&
                     tiegcm::KnownSecondaryName("EKVG") &&
                     tiegcm::KnownSecondaryName("EFXG"),
                 "getamie 六个名不在次历史注册表里", __LINE__);
  AllRanksExpect(tiegcm::KnownSecondaryName("PEDERSEN") &&
                     tiegcm::KnownSecondaryName("HALL") &&
                     tiegcm::KnownSecondaryName("QWIND") &&
                     tiegcm::KnownSecondaryName("QAMIE") &&
                     tiegcm::KnownSecondaryName("FWIND") &&
                     tiegcm::KnownSecondaryName("FAMIE") &&
                     tiegcm::KnownSecondaryName("WORK") &&
                     tiegcm::KnownSecondaryName("WTOT") &&
                     tiegcm::KnownSecondaryName("QJH_TOT"),
                 "amieoutput 九个名不在次历史注册表里", __LINE__);

  const auto filled =
      tiegcm::WithMandatorySecondaryNames(std::vector<std::string>{"TN", "Z"});
  const std::vector<std::string> want = {"TN", "Z", "O2", "O1", "ZG", "ZMAG"};
  AllRanksExpect(filled == want,
                 "强制名补齐不对：得到 " + Join(filled) + " 期望 " + Join(want),
                 __LINE__);

  const char* diags[] = {
      "CO2_COOL", "NO_COOL",   "DEN",       "HEATING",   "HMF2",
      "NMF2",     "FOF2",      "JE13D",     "JE23D",     "JQR",
      "KQLAM",    "KQPHI",     "LAMDA_HAL", "LAMDA_PED", "MU_M",
      "QJOULE",   "SIGMA_HAL", "SIGMA_PED", "TEC",       "UI_ExB",
      "VI_ExB",   "WI_ExB",    "WN",        "O_N2",      "QJOULE_INTEG",
      "BX",       "BY",        "BZ",        "BMAG",      "EX",
      "EY",       "EZ",        "ED1",       "ED2",       "PHIM2D",
      "N2",       "ZGMID",     "CUSP",      "DRIZZLE",   "ALFA",
      "NFLUX",    "EFLUX"};
  std::vector<std::string> unknown;
  for (const char* name : diags) {
    if (!tiegcm::KnownSecondaryName(name)) {
      unknown.emplace_back(name);
    }
  }
  AllRanksExpect(unknown.empty() && std::size(diags) == 42,
                 "diags.F 的 42 个名字没进注册表：" + Join(unknown), __LINE__);
}

TEST_F(SecondaryWriteTest, On2AndElectricUseTheFortranScaling) {
  const int k = 4;
  const int j = domain_->Lat0();
  const int i = domain_->ReadLon0();
  state_->o1(k, i, j, state_->itc) = 0.4;
  state_->n2(k, i, j) = 0.2;
  state_->ex(k, i, j) = 0.02;
  tiegcm::SecondarySources sources;
  sources.state = state_.get();
  sources.step_fields = true;
  auto ok = tiegcm::WriteSecondaryFrame(
      output_, input_.grid, *domain_, ntask_lon_, ntask_lat_, when_,
      {"O_N2", "EX"}, sources, state_->itc, true);
  AllRanksExpect(ok.has_value(), ok ? std::string() : ok.error(), __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);
  const NetcdfFile file(output_);
  if (!file.Ok()) {
    AllRanksExpect(false, file.Error(), __LINE__);
    return;
  }
  const auto ratio = ReadPlane(file, "O_N2", 0, k);
  const auto ex = ReadPlane(file, "EX", 0, k);
  const int nlon = input_.grid.Nlon();
  const std::size_t index =
      static_cast<std::size_t>(j - 1) * nlon + static_cast<std::size_t>(i - 3);
  // 文件经度 i_file = 模型经度 - 2（PutSlab 的 lon_start = lon0-3，lon0 从 3 起）。
  bool local_ok = ratio.size() > index && ex.size() > index &&
                  std::abs(ratio[index] - 2.0) < 1.0e-6 &&
                  std::abs(ex[index] - 2.0) < 1.0e-6;
  AllRanksExpect(local_ok, "O/N2 应是 2，EX 应从 0.02 V/cm 写成 2 V/m",
                 __LINE__);
}

TEST_F(SecondaryWriteTest, AuroraFluxSurfacesAreWritten) {
  tiegcm::Surface cusp(domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
                       domain_->Lat1());
  tiegcm::Surface drizzle(domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
                          domain_->Lat1());
  const int j = domain_->Lat0();
  const int i = domain_->ReadLon0();
  cusp(i, j) = 0.04;
  drizzle(i, j) = 0.01;
  tiegcm::SecondarySources sources;
  sources.state = state_.get();
  sources.cusp = &cusp;
  sources.drizzle = &drizzle;
  sources.step_fields = true;
  auto ok = tiegcm::WriteSecondaryFrame(
      output_, input_.grid, *domain_, ntask_lon_, ntask_lat_, when_,
      {"CUSP", "DRIZZLE"}, sources, state_->itc, true);
  AllRanksExpect(ok.has_value(), ok ? std::string() : ok.error(), __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);
  const NetcdfFile file(output_);
  if (!file.Ok()) {
    AllRanksExpect(false, file.Error(), __LINE__);
    return;
  }
  const auto cusp_plane = ReadPlane(file, "CUSP", 0, 0);
  const auto drizzle_plane = ReadPlane(file, "DRIZZLE", 0, 0);
  const int nlon = input_.grid.Nlon();
  const std::size_t index =
      static_cast<std::size_t>(j - 1) * nlon + static_cast<std::size_t>(i - 3);
  bool local_ok = cusp_plane.size() > index && drizzle_plane.size() > index &&
                  std::abs(cusp_plane[index] - 0.04) < 1.0e-6 &&
                  std::abs(drizzle_plane[index] - 0.01) < 1.0e-6;
  AllRanksExpect(local_ok, "CUSP/DRIZZLE 应照 mkdiag 已经乘过的面写出",
                 __LINE__);
}

TEST_F(SecondaryWriteTest, UnknownNameIsWarnedAndSkipped) {
  auto ok = Write({"TN", "TOTALLY_BOGUS"}, state_->itc, true, nullptr);
  AllRanksExpect(ok.has_value(),
                 "带拼错名字的请求应当成功（跳过）：" +
                     (ok ? std::string() : ok.error()),
                 __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);
  const NetcdfFile file(output_);
  if (!file.Ok()) {
    AllRanksExpect(false, file.Error(), __LINE__);
    return;
  }
  AllRanksExpect(VariableId(file, "TN") >= 0, "TN 应该在文件里", __LINE__);
  AllRanksExpect(VariableId(file, "TOTALLY_BOGUS") < 0,
                 "拼错的名字不应该被定义进文件", __LINE__);
}
// ZMAG 是六个强制名之一，但全树只有 pdynamo 写它。dynamo=0 时 Fortran 把它登记
// 进 fsechist、data 却永不 associated，于是 def_fsech 不把这个变量放进文件——
// 实测 sech_3h_noE.nc 里确实没有 ZMAG。「已知但没有生产者」与「拼错」的区别只
// 在注册表认不认：前者静默跳过，后者建文件时警告一次再跳过。
TEST_F(SecondaryWriteTest, KnownNameWithoutAProducerIsNotDefined) {
  auto ok = Write({"ZMAG"}, state_->itc, true, nullptr);
  AllRanksExpect(
      ok.has_value(),
      "只有 ZMAG 的请求应当成功：" + (ok ? std::string() : ok.error()),
      __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);
  const NetcdfFile file(output_);
  if (!file.Ok()) {
    AllRanksExpect(false, file.Error(), __LINE__);
    return;
  }
  size_t time_length = 0;
  AllRanksExpect(VariableId(file, "ZMAG") < 0 &&
                     DimensionLength(file, "time", &time_length) &&
                     time_length == 1,
                 "ZMAG 被定义进了文件，或 time 维长度不是 1", __LINE__);
}

// 预报量是 float32、四轴、属性用 diags.F/参考文件那一份，且 NE 挂在 ilev 上而
// TN 挂在 lev 上。两轴长度相同（nlevp1），所以「挂错轴」只有维度名判得出来。
TEST_F(SecondaryWriteTest, PrognosticsCarryTheirOwnAxisAndAttributes) {
  Fill4(state_->tn, state_->itc, 0.0);
  Fill4(state_->ne, state_->itc, 10.0);
  auto ok = Write({"TN", "NE"}, state_->itc, true, nullptr);
  AllRanksExpect(ok.has_value(),
                 "写出失败：" + (ok ? std::string() : ok.error()), __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);

  const NetcdfFile file(output_);
  if (!file.Ok()) {
    AllRanksExpect(false, file.Error(), __LINE__);
    return;
  }
  const auto tn = VariableShape(file, "TN");
  const auto ne = VariableShape(file, "NE");
  const std::vector<std::string> want_tn = {"time", "lev", "lat", "lon"};
  const std::vector<std::string> want_ne = {"time", "ilev", "lat", "lon"};
  std::string detail;
  bool local_ok = tn.type == NC_FLOAT && ne.type == NC_FLOAT;
  if (!local_ok) {
    detail = "变量不是 float32";
  }
  local_ok = local_ok && tn.dims == want_tn && ne.dims == want_ne;
  if (tn.dims != want_tn || ne.dims != want_ne) {
    detail = "轴序/轴名不对：TN=" + Join(tn.dims) + " NE=" + Join(ne.dims);
  }
  if (local_ok) {
    const std::string tn_units = AttributeText(file, "TN", "units");
    const std::string tn_long = AttributeText(file, "TN", "long_name");
    const std::string ne_units = AttributeText(file, "NE", "units");
    local_ok = tn_units == "K" && tn_long == "NEUTRAL TEMPERATURE" &&
               ne_units == "cm-3";
    if (!local_ok) {
      detail = "属性不是那一份：" + tn_units + "/" + tn_long + "/" + ne_units;
    }
  }
  // lev 是层中点、ilev 是界面。两者必须各自对应 Zpmid/Zpint，差值 dlev/2；
  // 这一条是整日对比文件头时补的：早先两条坐标都被写成了 Zpmid，场值却全对。
  if (local_ok) {
    const int nlev = input_.grid.Nlevp1();
    const auto lev = ReadDoubleVariable(file, "lev");
    const auto ilev = ReadDoubleVariable(file, "ilev");
    bool coords_ok = lev.has_value() && ilev.has_value() &&
                     lev->size() == static_cast<std::size_t>(nlev) &&
                     ilev->size() == static_cast<std::size_t>(nlev);
    if (coords_ok) {
      for (int k = 1; k <= nlev; ++k) {
        if ((*lev)[static_cast<std::size_t>(k - 1)] != input_.grid.Zpmid(k) ||
            (*ilev)[static_cast<std::size_t>(k - 1)] != input_.grid.Zpint(k)) {
          coords_ok = false;
          detail = "第 " + std::to_string(k) + " 层的 lev/ilev 坐标不对";
          break;
        }
      }
    } else {
      detail = "lev/ilev 长度不对";
    }
    local_ok = coords_ok;
  }
  AllRanksExpect(local_ok, detail, __LINE__);
}

// 层号形参决定落进文件的是哪一层：两帧各写一层，读回来各对各的。
TEST_F(SecondaryWriteTest, TimeLevelArgumentDecidesWhatLandsInTheFile) {
  Fill4(state_->tn, state_->itp, 0.0);
  Fill4(state_->tn, state_->itc, 8.0);
  auto ok = Write({"TN"}, state_->itc, true, nullptr);
  AllRanksExpect(ok.has_value(), "第一帧失败", __LINE__);
  ok = Write({"TN"}, state_->itp, false, nullptr);
  AllRanksExpect(ok.has_value(),
                 "追加失败：" + (ok ? std::string() : ok.error()), __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);

  const NetcdfFile file(output_);
  if (!file.Ok()) {
    AllRanksExpect(false, file.Error(), __LINE__);
    return;
  }
  const int nlev = input_.grid.Nlevp1();
  bool local_ok = true;
  std::string detail;
  // 第 0 帧必须是 itc 那份（offset 8.0），第 1 帧必须是 itp 那份（offset 0.0）。
  // 少写一帧、层号被忽略、追加覆盖旧帧三种错法都在这里响。
  for (std::pair<std::size_t, double> frame :
       {std::pair<std::size_t, double>{0, 8.0}, {1, 0.0}}) {
    for (int k : {1, nlev}) {
      const auto values = ReadPlane(file, "TN", frame.first, k);
      std::string here;
      if (!PlaneMatches(values, frame.second, k, &here)) {
        local_ok = false;
        detail = "第 " + std::to_string(frame.first) + " 帧第 " +
                 std::to_string(k) + " 层：" + here;
        break;
      }
    }
    if (!local_ok) break;
  }
  AllRanksExpect(local_ok, "层号或经度映射不对：" + detail, __LINE__);
}

// 顶层的 1e36 由内核放（dt/duv/settei 在 lev1 写 spval），写出层只负责照原样
// 落盘。这一条判的就是「透传」：夹具把 lev1 摆成哨兵，文件里必须还是它，而且
// 必须是 float32 装得下的那个数（9.9999996e35，不是字面 1e36——20 号 §6.22 的
// dtype 坑在这里同样咬人，所以判据是「按 float32 往返后相等」而不是 == 1e36）。
TEST_F(SecondaryWriteTest, SentinelAtTheTopIsPassedThrough) {
  Fill4(state_->tn, state_->itc, 0.0);
  const int nlev = input_.grid.Nlevp1();
  for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
    for (int i = domain_->Lon0(); i <= domain_->Lon1(); ++i) {
      state_->tn(nlev, i, j, state_->itc) = 1.0e36;
    }
  }
  auto ok = Write({"TN"}, state_->itc, true, nullptr);
  AllRanksExpect(ok.has_value(), "写出失败", __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);

  const NetcdfFile file(output_);
  if (!file.Ok()) {
    AllRanksExpect(false, file.Error(), __LINE__);
    return;
  }
  const auto top = ReadPlane(file, "TN", 0, nlev);
  const auto below = ReadPlane(file, "TN", 0, nlev - 1);
  const float as_float = static_cast<float>(1.0e36);
  bool local_ok = !top.empty() && top.size() == below.size();
  std::string detail = "读不到顶层";
  if (local_ok) {
    for (std::size_t n = 0; n < top.size(); ++n) {
      if (static_cast<float>(top[n]) != as_float) {
        local_ok = false;
        detail = "第 " + std::to_string(n) + " 格不是 float32 的 1e36";
        break;
      }
    }
  }
  if (local_ok) {
    for (std::size_t n = 0; n < below.size(); ++n) {
      if (!(below[n] < 1.0e30)) {
        local_ok = false;
        detail = "哨兵溢出到了 lev1-1";
        break;
      }
    }
  }
  AllRanksExpect(local_ok, "哨兵没有透传：" + detail, __LINE__);
}

// WN 的列式独立重述（diags.F:1169-1208）。z 取二次廓线，于是
//   pzps(1)    = (z2-z1)/dlev            = 5.5/dlev        （单侧那支）
//   pzps(中间) = (z(k+1)-z(k-1))/(2dlev) = (4+k)/dlev
//   pzps(lev1) = pzps(lev1-1)            = (3+lev1)/dlev
// OMEGA 的顶层同样取 lev1-1。三支给出三个互不相同的数，所以「全程中心差分」
// 「顶层照抄 lev1」「顶层给 0」三种写法都会当场响。
TEST_F(SecondaryWriteTest, VerticalWindMatchesTheRestatedColumnFormula) {
  FillColumnProfiles(state_->itc);
  auto ok = Write({"WN"}, state_->itc, true, nullptr);
  AllRanksExpect(ok.has_value(),
                 "写出失败：" + (ok ? std::string() : ok.error()), __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);

  const NetcdfFile file(output_);
  if (!file.Ok()) {
    AllRanksExpect(false, file.Error(), __LINE__);
    return;
  }
  const auto shape = VariableShape(file, "WN");
  const std::vector<std::string> want_dims = {"time", "ilev", "lat", "lon"};
  AllRanksExpect(shape.dims == want_dims,
                 "WN 不挂在 ilev 上：" + Join(shape.dims), __LINE__);

  const int nlev = input_.grid.Nlevp1();
  const int nlat = input_.grid.Nlat();
  const int nlon = input_.grid.Nlon();
  const double dlev = input_.grid.Zpmid(2) - input_.grid.Zpmid(1);
  bool local_ok = true;
  std::string detail;
  for (int k : {1, 2, nlev - 1, nlev}) {
    const auto values = ReadPlane(file, "WN", 0, k);
    if (values.size() != static_cast<size_t>(nlat * nlon)) {
      local_ok = false;
      detail = "读不到第 " + std::to_string(k) + " 层";
      break;
    }
    const int kp = k >= nlev ? nlev - 1 : k;  // OMEGA 的顶层取 lev1-1
    const double pzps = k == 1
                            ? 5.5 / dlev          // 底层的单侧差分
                            : (4.0 + kp) / dlev;  // 顶层这一支就是 lev1-1 那支
    for (int j = 1; j <= nlat; ++j) {
      for (int i = 1; i <= nlon; ++i) {
        const int model_i = FileToModelLon(i);
        const double want = OmegaValue(kp, model_i) * pzps;
        const std::size_t index = static_cast<size_t>(j - 1) * nlon + (i - 1);
        if (values[index] != want) {
          local_ok = false;
          detail = "第 " + std::to_string(k) + " 层 (i,j)=(" +
                   std::to_string(i) + "," + std::to_string(j) + ") 期望 " +
                   std::to_string(want) + " 实得 " +
                   std::to_string(values[index]);
          break;
        }
      }
      if (!local_ok) break;
    }
    if (!local_ok) break;
  }
  AllRanksExpect(local_ok, "WN 与重述不符：" + detail, __LINE__);
}

// TEC 是整柱积分 Σ_{k=1}^{lev1-1} (z(k+1)-z(k))·ne(k)，二维量、挂在 (lat,lon) 上。
// 上面那份 z 与 ne 让求和能手算：记 base=ne 的与 k 无关那部分、n=lev1-1，
//   Σ (4.5+k)(base+0.5k) = 4.5n·base + 2.25·n(n+1)/2 + base·n(n+1)/2
//                          + 0.5·n(n+1)(2n+1)/6
// 这条把「少加最后一层」「把 ne 也按界面平均」「漏掉 Δz 直接用 z」三种写法分开。
TEST_F(SecondaryWriteTest, TotalElectronContentIsTheRestatedColumnIntegral) {
  FillColumnProfiles(state_->itc);
  auto ok = Write({"TEC"}, state_->itc, true, nullptr);
  AllRanksExpect(ok.has_value(),
                 "写出失败：" + (ok ? std::string() : ok.error()), __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);

  const NetcdfFile file(output_);
  if (!file.Ok()) {
    AllRanksExpect(false, file.Error(), __LINE__);
    return;
  }
  const auto shape = VariableShape(file, "TEC");
  const std::vector<std::string> want_dims = {"time", "lat", "lon"};
  AllRanksExpect(shape.dims == want_dims,
                 "TEC 不是 (time,lat,lon)：" + Join(shape.dims), __LINE__);

  const int nlev = input_.grid.Nlevp1();
  const int nlat = input_.grid.Nlat();
  const int nlon = input_.grid.Nlon();
  const double n = static_cast<double>(nlev - 1);
  const auto values = ReadPlane(file, "TEC", 0, 0);
  bool local_ok = values.size() == static_cast<size_t>(nlat * nlon);
  std::string detail = local_ok ? std::string() : "读不到 TEC 的整张面";
  if (local_ok) {
    for (int j = 1; j <= nlat; ++j) {
      for (int i = 1; i <= nlon; ++i) {
        const double base = NeBase(FileToModelLon(i), j);
        const double want = 4.5 * n * base + 2.25 * n * (n + 1.0) / 2.0 +
                            base * n * (n + 1.0) / 2.0 +
                            0.5 * n * (n + 1.0) * (2.0 * n + 1.0) / 6.0;
        const std::size_t index = static_cast<size_t>(j - 1) * nlon + (i - 1);
        if (values[index] != want) {
          local_ok = false;
          detail = "(i,j)=(" + std::to_string(i) + "," + std::to_string(j) +
                   ") 期望 " + std::to_string(want) + " 实得 " +
                   std::to_string(values[index]);
          break;
        }
      }
      if (!local_ok) break;
    }
  }
  AllRanksExpect(local_ok, "TEC 与重述不符：" + detail, __LINE__);
}

// N2 取自 State 里没有时间维的那一份、ZG 取自调用方给的那一份；zg 为空时 ZG
// 不定义（与 ZMAG 同一条口径），而 N2 照常写。两场的值只差一个 offset，所以
// 「两个名字接到同一个来源」这种错也能当场响。
TEST_F(SecondaryWriteTest,
       LevelFieldsWithoutATimeDimensionComeFromTheirArrays) {
  Fill3(state_->n2, 4.0);
  Fill3(*zg_, 9.0);
  auto ok = Write({"N2", "ZG"}, state_->itc, true, nullptr);
  AllRanksExpect(
      ok.has_value(),
      "zg 为空时应当只写 N2 而不是报错：" + (ok ? std::string() : ok.error()),
      __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);
  {
    const NetcdfFile file(output_);
    if (!file.Ok()) {
      AllRanksExpect(false, file.Error(), __LINE__);
      return;
    }
    AllRanksExpect(VariableId(file, "ZG") < 0 && VariableId(file, "N2") >= 0,
                   "zg 为空时 ZG 被定义了、或 N2 没被定义", __LINE__);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  ok = Write({"N2", "ZG"}, state_->itc, true, zg_.get());
  AllRanksExpect(ok.has_value(),
                 "带上 zg 之后失败：" + (ok ? std::string() : ok.error()),
                 __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);

  const NetcdfFile file(output_);
  if (!file.Ok()) {
    AllRanksExpect(false, file.Error(), __LINE__);
    return;
  }
  const int nlev = input_.grid.Nlevp1();
  bool local_ok = true;
  std::string detail;
  for (const auto& pair :
       std::vector<std::pair<std::string, double>>{{"N2", 4.0}, {"ZG", 9.0}}) {
    const auto values = ReadPlane(file, pair.first, 0, nlev);
    if (values.empty()) {
      local_ok = false;
      detail = pair.first + " 读不到顶层";
      break;
    }
    const int nlat = input_.grid.Nlat();
    const int nlon = input_.grid.Nlon();
    for (int j = 1; j <= nlat && local_ok; ++j) {
      for (int i = 1; i <= nlon; ++i) {
        const double want =
            GenericValue(pair.second, nlev, FileToModelLon(i), j);
        const std::size_t index = static_cast<size_t>(j - 1) * nlon + (i - 1);
        if (values[index] != want) {
          local_ok = false;
          detail = pair.first + " 在 (i,j)=(" + std::to_string(i) + "," +
                   std::to_string(j) + ") 期望 " + std::to_string(want) +
                   " 实得 " + std::to_string(values[index]);
          break;
        }
      }
    }
    if (!local_ok) break;
  }
  AllRanksExpect(local_ok, "三维量的落点不对：" + detail, __LINE__);
}

// 追加一帧不许动旧帧；序列里没有的名字要当场拒绝——帧号向文件自己问，写出方不
// 持有跨调用计数（与主历史同一条规矩）。
TEST_F(SecondaryWriteTest, AppendKeepsEarlierFramesAndRefusesMissingVariables) {
  Fill4(state_->tn, state_->itp, 0.0);
  Fill4(state_->tn, state_->itc, 8.0);
  Fill4(state_->ne, state_->itc, 16.0);
  auto ok = Write({"TN"}, state_->itc, true, nullptr);
  AllRanksExpect(ok.has_value(), "第一帧失败", __LINE__);
  ok = Write({"TN", "NE"}, state_->itp, false, nullptr);
  AllRanksExpect(!ok.has_value(),
                 "第二帧请求了序列里没有的 NE，应当被拒：" +
                     (ok ? std::string("竟然成功") : ok.error()),
                 __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);

  when_ = tiegcm::ModelTime{1, 0, 1, 0};
  ok = Write({"TN"}, state_->itp, false, nullptr);
  AllRanksExpect(ok.has_value(),
                 "追加失败：" + (ok ? std::string() : ok.error()), __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);

  const NetcdfFile file(output_);
  if (!file.Ok()) {
    AllRanksExpect(false, file.Error(), __LINE__);
    return;
  }
  size_t time_length = 0;
  bool local_ok =
      DimensionLength(file, "time", &time_length) && time_length == 2;
  std::string detail = "time 维没有随追加伸长";
  if (local_ok) {
    const int nlev = input_.grid.Nlevp1();
    for (std::pair<std::size_t, double> frame :
         {std::pair<std::size_t, double>{0, 8.0}, {1, 0.0}}) {
      const auto values = ReadPlane(file, "TN", frame.first, nlev);
      std::string here;
      if (!PlaneMatches(values, frame.second, nlev, &here)) {
        local_ok = false;
        detail = "第 " + std::to_string(frame.first) + " 帧：" + here;
        break;
      }
    }
  }
  AllRanksExpect(local_ok, "追加语义不对：" + detail, __LINE__);

  // mtime 每帧都要写：追加分支曾经漏掉它，文件里第 1 帧的四个分量全是
  // NetCDF 的 fill 值。两帧给不同的时刻，才能分辨「写对了帧号」与「只写了 0」。
  auto mtime = ReadIntVariable(file, "mtime");
  bool mtime_ok = mtime.has_value() && mtime->size() == 8;
  if (mtime_ok) {
    const int expected[8] = {1, 0, 0, 30, 1, 0, 1, 0};
    for (int n = 0; n < 8; ++n) {
      if ((*mtime)[static_cast<std::size_t>(n)] != expected[n]) {
        mtime_ok = false;
        detail = "mtime[" + std::to_string(n) + "] 期望 " +
                 std::to_string(expected[n]) + " 实得 " +
                 std::to_string((*mtime)[static_cast<std::size_t>(n)]);
        break;
      }
    }
  } else {
    detail = mtime ? "mtime 元素数不是 8" : mtime.error();
  }
  AllRanksExpect(mtime_ok, "追加帧的 mtime 不对：" + detail, __LINE__);
}

TEST_F(SecondaryWriteTest, WritesClockMetadata) {
  const tiegcm::HistoryNotes notes{
      -1, "HEELIS", 2002, tiegcm::ModelTime{1, 0, 0, 0}, 30, 1};
  tiegcm::SecondarySources sources;
  sources.state = state_.get();
  sources.zg = zg_.get();
  const std::vector<std::string> names = {"TN"};
  auto wrote = tiegcm::WriteSecondaryFrame(output_, input_.grid, *domain_,
                                           ntask_lon_, ntask_lat_, when_, names,
                                           sources, state_->itp, true, notes);
  ASSERT_TRUE(wrote.has_value()) << wrote.error();
  if (rank_ != 0) {
    return;
  }
  const tiegcm::testing::NetcdfFile file(output_);
  ASSERT_TRUE(file.Ok()) << file.Error();
  const size_t zero = 0;
  const auto time = ReadDoubleVariable(file, "time");
  const auto year = ReadIntVariable(file, "year");
  const auto day = ReadIntVariable(file, "day");
  const auto iter = ReadIntVariable(file, "iter");
  const auto ut = ReadDoubleVariable(file, "ut");
  ASSERT_TRUE(time.has_value()) << time.error();
  ASSERT_TRUE(year.has_value()) << year.error();
  ASSERT_TRUE(day.has_value()) << day.error();
  ASSERT_TRUE(iter.has_value()) << iter.error();
  ASSERT_TRUE(ut.has_value()) << ut.error();
  ASSERT_EQ(time->size(), 1u);
  EXPECT_DOUBLE_EQ((*time)[0], 30.0);
  EXPECT_EQ((*year)[0], 2002);
  EXPECT_EQ((*day)[0], 1);
  EXPECT_EQ((*iter)[0], 2881);  // when_ 是 day 1 00:00:30，从 day 0 起算
  EXPECT_NEAR((*ut)[0], 30.0 / 3600.0, 1e-12);
  int step_var = 0;
  int step = 0;
  ASSERT_EQ(nc_inq_varid(file.Id(), "timestep", &step_var), NC_NOERR);
  ASSERT_EQ(nc_get_var_int(file.Id(), step_var, &step), NC_NOERR);
  EXPECT_EQ(step, 30);
  int cal_var = 0;
  int ntask_var = 0;
  int mage_var = 0;
  int advance = 0;
  int tasks = 0;
  int mage = -1;
  ASSERT_EQ(nc_inq_varid(file.Id(), "calendar_advance", &cal_var), NC_NOERR);
  ASSERT_EQ(nc_inq_varid(file.Id(), "ntask_mpi", &ntask_var), NC_NOERR);
  ASSERT_EQ(nc_inq_varid(file.Id(), "coupled_mage", &mage_var), NC_NOERR);
  ASSERT_EQ(nc_get_var1_int(file.Id(), cal_var, &zero, &advance), NC_NOERR);
  ASSERT_EQ(nc_get_var1_int(file.Id(), ntask_var, &zero, &tasks), NC_NOERR);
  ASSERT_EQ(nc_get_var1_int(file.Id(), mage_var, &zero, &mage), NC_NOERR);
  EXPECT_EQ(advance, 1);
  EXPECT_EQ(tasks, size_);
  EXPECT_EQ(mage, 0);
}

TEST_F(SecondaryWriteTest, YearRollsPastANonLeapYearEnd) {
  const tiegcm::HistoryNotes notes{
      -1, "HEELIS", 2023, tiegcm::ModelTime{365, 0, 0, 0}, 30, 1};
  tiegcm::SecondarySources sources;
  sources.state = state_.get();
  sources.zg = zg_.get();
  const std::vector<std::string> names = {"TN"};
  auto wrote =
      tiegcm::WriteSecondaryFrame(output_, input_.grid, *domain_, ntask_lon_,
                                  ntask_lat_, tiegcm::ModelTime{366, 0, 0, 0},
                                  names, sources, state_->itp, true, notes);
  ASSERT_TRUE(wrote.has_value()) << wrote.error();
  if (rank_ != 0) {
    return;
  }
  const tiegcm::testing::NetcdfFile file(output_);
  ASSERT_TRUE(file.Ok()) << file.Error();
  const auto year = ReadIntVariable(file, "year");
  const auto day = ReadIntVariable(file, "day");
  ASSERT_TRUE(year.has_value()) << year.error();
  ASSERT_TRUE(day.has_value()) << day.error();
  EXPECT_EQ((*year)[0], 2024);
  EXPECT_EQ((*day)[0], 1);
}

TEST_F(SecondaryWriteTest, SecondFrameDefinesStepDiagnosticsAndProvenance) {
  tiegcm::HistoryNotes notes{
      3600, "HEELIS", 2002, tiegcm::ModelTime{1, 0, 0, 0}, 30, 1};
  notes.f107 = 70;
  notes.f107a = 70;
  notes.hpower = 18;
  notes.ctpoten = 30;
  notes.byimf = 0;
  notes.source_file = "/tmp/source.nc";
  notes.output_file = output_.string();
  auto qjoule = std::make_unique<tiegcm::Field<3>>(
      std::array<int, 3>{1, domain_->Lon0() - 2, domain_->Lat0() - 2},
      std::array<int, 3>{input_.grid.Nlevp1(), domain_->Lon1() + 2,
                         domain_->Lat1() + 2});
  for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
    for (int i = domain_->Lon0(); i <= domain_->Lon1(); ++i) {
      for (int k = 1; k <= input_.grid.Nlevp1(); ++k) {
        (*qjoule)(k, i, j) = 12.5;
      }
    }
  }
  tiegcm::SecondarySources sources;
  sources.state = state_.get();
  sources.zg = zg_.get();
  sources.qji_tn = qjoule.get();
  const std::vector<std::string> names = {"TN", "QJOULE"};
  auto first = tiegcm::WriteSecondaryFrame(output_, input_.grid, *domain_,
                                           ntask_lon_, ntask_lat_, when_, names,
                                           sources, state_->itp, true, notes);
  ASSERT_TRUE(first.has_value()) << first.error();
  if (rank_ == 0) {
    const NetcdfFile echo(output_);
    ASSERT_TRUE(echo.Ok()) << echo.Error();
    EXPECT_LT(VariableId(echo, "QJOULE"), 0);
  }
  sources.step_fields = true;
  auto second = tiegcm::WriteSecondaryFrame(
      output_, input_.grid, *domain_, ntask_lon_, ntask_lat_,
      tiegcm::ModelTime{1, 0, 1, 0}, names, sources, state_->itc, false, notes);
  ASSERT_TRUE(second.has_value()) << second.error();
  if (rank_ == 0) {
    const NetcdfFile file(output_);
    ASSERT_TRUE(file.Ok()) << file.Error();
    const auto heating = ReadPlane(file, "QJOULE", 1, 2);
    ASSERT_FALSE(heating.empty());
    EXPECT_DOUBLE_EQ(heating[0], 12.5);
    const auto flux = ReadDoubleVariable(file, "f107d");
    ASSERT_TRUE(flux.has_value()) << flux.error();
    ASSERT_EQ(flux->size(), 2u);
    EXPECT_DOUBLE_EQ((*flux)[0], 70.0);
    EXPECT_DOUBLE_EQ((*flux)[1], 70.0);
    int date_var = -1;
    ASSERT_EQ(nc_inq_varid(file.Id(), "write_date", &date_var), NC_NOERR);
    char stamp[24];
    const size_t start[2] = {1, 0};
    const size_t count[2] = {1, 24};
    ASSERT_EQ(nc_get_vara_text(file.Id(), date_var, start, count, stamp),
              NC_NOERR);
    EXPECT_EQ(stamp[2], '/');
    EXPECT_EQ(stamp[5], '/');
    EXPECT_EQ(stamp[8], ' ');
    EXPECT_EQ(stamp[11], ':');
    EXPECT_EQ(stamp[14], ':');
    EXPECT_EQ(stamp[17], ' ');
    size_t length = 0;
    ASSERT_EQ(nc_inq_attlen(file.Id(), NC_GLOBAL, "contents", &length),
              NC_NOERR);
    std::string contents(length, '\0');
    ASSERT_EQ(
        nc_get_att_text(file.Id(), NC_GLOBAL, "contents", contents.data()),
        NC_NOERR);
    EXPECT_EQ(contents,
              "02001   1  0  0 30 to 02001   1  0  1  0 by   3600 "
              "tiegcm_trunk secondary");
    ASSERT_EQ(nc_inq_attlen(file.Id(), NC_GLOBAL, "source_file", &length),
              NC_NOERR);
    std::string source(length, '\0');
    ASSERT_EQ(
        nc_get_att_text(file.Id(), NC_GLOBAL, "source_file", source.data()),
        NC_NOERR);
    EXPECT_EQ(source, "/tmp/source.nc (initial)");
  }
  // 第三帧不再重进 define：这时才第一次有数据的诊断仍然被拒绝。
  const std::vector<std::string> late = {"TN", "QJOULE", "SIGMA_PED"};
  auto third = tiegcm::WriteSecondaryFrame(
      output_, input_.grid, *domain_, ntask_lon_, ntask_lat_,
      tiegcm::ModelTime{1, 0, 1, 30}, late, sources, state_->itc, false, notes);
  EXPECT_FALSE(third.has_value());
}

// pdynamo 把 PHIM2D 写成 (mlat, mlon)，ED1 写成 imlev 上的前 nmlev-1 层，
// 顶层留 spval（mlevtop = nmlev-1）。值取 float32 能精确表示的数。
TEST_F(SecondaryWriteTest, MagneticPotentialAndElectricAreWritten) {
  const int nmlonp1 = input_.grid.Nmlonp1();
  const int nmlat = input_.grid.Nmlat();
  const int nmlev = input_.grid.Nmlevp1();
  std::vector<double> phim2d(static_cast<std::size_t>(nmlonp1) * nmlat, 1.5);
  std::vector<double> ed1(static_cast<std::size_t>(nmlonp1) * nmlat * nmlev,
                          3.25);
  tiegcm::SecondarySources sources;
  sources.state = state_.get();
  sources.step_fields = true;
  sources.phim2d = &phim2d;
  sources.ed1 = &ed1;
  auto ok = tiegcm::WriteSecondaryFrame(
      output_, input_.grid, *domain_, ntask_lon_, ntask_lat_, when_,
      {"PHIM2D", "ED1"}, sources, state_->itc, true);
  AllRanksExpect(ok.has_value(), ok ? std::string() : ok.error(), __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank_ != 0) {
    return;
  }
  const NetcdfFile file(output_);
  ASSERT_TRUE(file.Ok()) << file.Error();
  const VarShape poten = VariableShape(file, "PHIM2D");
  const VarShape electric = VariableShape(file, "ED1");
  ASSERT_EQ(poten.dims, (std::vector<std::string>{"time", "mlat", "mlon"}));
  ASSERT_EQ(electric.dims,
            (std::vector<std::string>{"time", "imlev", "mlat", "mlon"}));
  std::vector<float> poten_values(static_cast<std::size_t>(nmlonp1) * nmlat);
  std::vector<float> electric_values(static_cast<std::size_t>(nmlev) * nmlat *
                                     nmlonp1);
  const int poten_id = VariableId(file, "PHIM2D");
  const int electric_id = VariableId(file, "ED1");
  ASSERT_EQ(nc_get_var_float(file.Id(), poten_id, poten_values.data()),
            NC_NOERR);
  ASSERT_EQ(nc_get_var_float(file.Id(), electric_id, electric_values.data()),
            NC_NOERR);
  EXPECT_FLOAT_EQ(poten_values[0], 1.5f);
  EXPECT_FLOAT_EQ(electric_values[0], 3.25f);
  const std::size_t top = static_cast<std::size_t>(nmlev - 1) * nmlat * nmlonp1;
  EXPECT_FLOAT_EQ(electric_values[top], static_cast<float>(1.0e36));
}

TEST_F(SecondaryWriteTest, MagneticCurrentsUseMlevAndDropTheExtension) {
  const int nmlonp1 = input_.grid.Nmlonp1();
  const int nmlat = input_.grid.Nmlat();
  const int nmlev = input_.grid.Nmlevp1();
  const int extra = input_.grid.NmlevDiff();
  const int nlevp1 = input_.grid.Nlevp1();
  std::vector<double> jqr(static_cast<std::size_t>(nmlonp1) * nmlat, 2.5);
  std::vector<double> je1(static_cast<std::size_t>(nmlonp1) * nmlat * nmlev,
                          0.0);
  for (int k = 0; k < nmlev; ++k) {
    je1[static_cast<std::size_t>(k)] = static_cast<double>(k + 1);
  }
  tiegcm::SecondarySources sources;
  sources.state = state_.get();
  sources.step_fields = true;
  sources.jqr = &jqr;
  sources.je1 = &je1;
  auto ok = tiegcm::WriteSecondaryFrame(
      output_, input_.grid, *domain_, ntask_lon_, ntask_lat_, when_,
      {"JQR", "JE13D"}, sources, state_->itc, true);
  AllRanksExpect(ok.has_value(), ok ? std::string() : ok.error(), __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank_ != 0) {
    return;
  }
  const NetcdfFile file(output_);
  ASSERT_TRUE(file.Ok()) << file.Error();
  const VarShape upward = VariableShape(file, "JQR");
  const VarShape east = VariableShape(file, "JE13D");
  ASSERT_EQ(upward.dims, (std::vector<std::string>{"time", "mlat", "mlon"}));
  ASSERT_EQ(east.dims,
            (std::vector<std::string>{"time", "mlev", "mlat", "mlon"}));
  std::vector<float> east_values(static_cast<std::size_t>(nmlev) * nmlat *
                                 nmlonp1);
  ASSERT_EQ(nc_get_var_float(file.Id(), VariableId(file, "JE13D"),
                             east_values.data()),
            NC_NOERR);
  EXPECT_FLOAT_EQ(east_values[0], static_cast<float>(extra + 1));
  const std::size_t last_real =
      static_cast<std::size_t>(nlevp1 - 1) * nmlat * nmlonp1;
  EXPECT_FLOAT_EQ(east_values[last_real], static_cast<float>(nlevp1 + extra));
  if (extra > 0) {
    const std::size_t tail = static_cast<std::size_t>(nlevp1) * nmlat * nmlonp1;
    EXPECT_FLOAT_EQ(east_values[tail], static_cast<float>(1.0e36));
  }
}

// dyndiag 四个名（SIGMA1/SIGMA2/QAMIE1/QWIND1）：注册表认得，但只有 amie
// active 算过才写（Fortran 的 iamie>0 门）。E=0（dyndiag=false）时一个都不
// 定义，与 def_fsech 的“data 未 associated 就跳过”同口径；开开关并给生产者
// 后，SIGMA1/2 照 state.ped/hall 写（顶层 spval），QAMIE1/QWIND1 照 slabs 写
// （顶层是柱积分），且四个都没有 long_name/units 属性（addfld 传空）。
TEST_F(SecondaryWriteTest, DyndiagNamesGateOnAmieComputation) {
  const int nlev = input_.grid.Nlevp1();
  // 门控关（E=0）：四个名都不该进文件。
  {
    auto ok = Write({"SIGMA1", "SIGMA2", "QAMIE1", "QWIND1"}, state_->itc,
                    true, nullptr);
    AllRanksExpect(ok.has_value(),
                   "只有 dyndiag 名的请求应当成功：" +
                       (ok ? std::string() : ok.error()),
                   __LINE__);
    MPI_Barrier(MPI_COMM_WORLD);
    const NetcdfFile file(output_);
    AllRanksExpect(file.Ok(), file.Error(), __LINE__);
    if (file.Ok()) {
      bool local_ok = VariableId(file, "SIGMA1") < 0 &&
                      VariableId(file, "SIGMA2") < 0 &&
                      VariableId(file, "QAMIE1") < 0 &&
                      VariableId(file, "QWIND1") < 0;
      AllRanksExpect(local_ok, "无 amie 时 dyndiag 名被定义进了文件",
                     __LINE__);
    }
  }
  // 门控开：slabs 填常数，state.ped/hall 填偏移场，写出并核值。
  Fill3(state_->ped, 100.0);
  Fill3(state_->hall, 200.0);
  tiegcm::Field<3> qamie(
      std::array<int, 3>{1, domain_->Lon0() - 2, domain_->Lat0() - 2},
      std::array<int, 3>{nlev, domain_->Lon1() + 2, domain_->Lat1() + 2});
  tiegcm::Field<3> qwind(
      std::array<int, 3>{1, domain_->Lon0() - 2, domain_->Lat0() - 2},
      std::array<int, 3>{nlev, domain_->Lon1() + 2, domain_->Lat1() + 2});
  for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
    for (int i = domain_->Lon0(); i <= domain_->Lon1(); ++i) {
      for (int k = 1; k <= nlev; ++k) {
        qamie(k, i, j) = k;
        qwind(k, i, j) = 2 * k;
      }
    }
  }
  tiegcm::SecondarySources sources;
  sources.state = state_.get();
  sources.step_fields = true;
  sources.dyndiag = true;
  sources.qamie_sec = &qamie;
  sources.qwind_sec = &qwind;
  auto ok = tiegcm::WriteSecondaryFrame(
      output_, input_.grid, *domain_, ntask_lon_, ntask_lat_, when_,
      {"SIGMA1", "SIGMA2", "QAMIE1", "QWIND1"}, sources, state_->itc, true);
  AllRanksExpect(ok.has_value(),
                 "写出失败：" + (ok ? std::string() : ok.error()), __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);
  const NetcdfFile file(output_);
  if (!file.Ok()) {
    AllRanksExpect(false, file.Error(), __LINE__);
    return;
  }
  // 类型都是 float（缺省 sech_nbyte=4）；四个都没有 long_name 属性。
  for (const char* name : {"SIGMA1", "SIGMA2", "QAMIE1", "QWIND1"}) {
    const auto shape = VariableShape(file, name);
    const std::vector<std::string> want = {"time", "lev", "lat", "lon"};
    bool local_ok =
        shape.type == NC_FLOAT && shape.dims == want && shape.lengths[1] ==
                                                               static_cast<size_t>(nlev);
    AllRanksExpect(local_ok, std::string(name) + " 类型/轴不对", __LINE__);
    int var_id = VariableId(file, name);
    AllRanksExpect(var_id >= 0, std::string(name) + " 不在文件里", __LINE__);
    if (var_id >= 0) {
      size_t att_len = 0;
      const bool has_long =
          nc_inq_attlen(file.Id(), var_id, "long_name", &att_len) == NC_NOERR;
      const bool has_units =
          nc_inq_attlen(file.Id(), var_id, "units", &att_len) == NC_NOERR;
      AllRanksExpect(!has_long && !has_units,
                     std::string(name) + " 不该有 long_name/units 属性",
                     __LINE__);
    }
  }
  // SIGMA1 某层是 ped 的值，顶层是 spval；QAMIE1 顶层是 slabs 的顶层值。
  const int k = 2;
  const int i = domain_->ReadLon0();
  const int j = domain_->Lat0();
  const auto sig = ReadPlane(file, "SIGMA1", 0, k);
  const auto sig_top = ReadPlane(file, "SIGMA1", 0, nlev);
  const auto qa = ReadPlane(file, "QAMIE1", 0, k);
  const auto qa_top = ReadPlane(file, "QAMIE1", 0, nlev);
  const int nlon = input_.grid.Nlon();
  const std::size_t index =
      static_cast<std::size_t>(j - 1) * nlon + static_cast<std::size_t>(i - 3);
  bool local_ok =
      sig.size() > index && sig_top.size() > index && qa.size() > index &&
      qa_top.size() > index &&
      std::abs(sig[index] -
               (100.0 + static_cast<double>(k) + 0.25 * i + 0.125 * j)) <
          1.0e-6 &&
      sig_top[index] >= 1.0e30 && std::abs(qa[index] - k) < 1.0e-6 &&
      std::abs(qa_top[index] - nlev) < 1.0e-6;
  AllRanksExpect(local_ok, "dyndiag 面的值/顶层不对", __LINE__);
}

// amieoutput 九个名与上面四个名同门：无 amie 时不定义，有生产者时写出。
// QJOULE 复用已有的同名项（qji_tn），不另测。
TEST_F(SecondaryWriteTest, AmiePassThroughNamesGateOnAmieComputation) {
  // TIEPOT/TIEEKV/TIEEFX（磁）与 POTG/EKVG/EFXG（地理）：无 amie 时不定义。
  {
    auto ok = Write({"TIEPOT", "TIEEKV", "TIEEFX", "POTG", "EKVG", "EFXG"},
                    state_->itc, true, nullptr);
    AllRanksExpect(ok.has_value(),
                   "只有直通名的请求应当成功：" +
                       (ok ? std::string() : ok.error()),
                   __LINE__);
    MPI_Barrier(MPI_COMM_WORLD);
    const NetcdfFile file(output_);
    AllRanksExpect(file.Ok(), file.Error(), __LINE__);
    if (file.Ok()) {
      bool local_ok = true;
      for (const char* name :
           {"TIEPOT", "TIEEKV", "TIEEFX", "POTG", "EKVG", "EFXG"}) {
        local_ok = local_ok && VariableId(file, name) < 0;
      }
      AllRanksExpect(local_ok, "无 amie 时直通名被定义进了文件", __LINE__);
    }
  }
  // 有生产者：磁 37×97（此合成网格的 nmlonp1×nmlat）与地理 nlon×nlat，
  // 值按下标可反查（磁 (i-1)+(j-1)*nmlonp1，地理 l+(f)*nlonp1 行+1）。
  const int nmlonp1 = input_.grid.Nmlonp1();
  const int nmlat = input_.grid.Nmlat();
  const int nlon = input_.grid.Nlon();
  const int nlat = input_.grid.Nlat();
  std::vector<double> tiepot(static_cast<std::size_t>(nmlonp1) * nmlat);
  std::vector<double> potg(
      static_cast<std::size_t>(nlon + 1) * (nlat + 2));
  for (int j = 0; j < nmlat; ++j) {
    for (int i = 0; i < nmlonp1; ++i) {
      tiepot[static_cast<std::size_t>(j) * nmlonp1 + i] = 1000 + j * 100 + i;
    }
  }
  for (int j = 0; j < nlat + 2; ++j) {
    for (int i = 0; i <= nlon; ++i) {
      potg[static_cast<std::size_t>(j) * (nlon + 1) + i] = 2000 + j * 100 + i;
    }
  }
  tiegcm::SecondarySources sources;
  sources.state = state_.get();
  sources.step_fields = true;
  sources.dyndiag = true;
  sources.tiepot = &tiepot;
  sources.potg = &potg;
  auto ok = tiegcm::WriteSecondaryFrame(
      output_, input_.grid, *domain_, ntask_lon_, ntask_lat_, when_,
      {"TIEPOT", "POTG"}, sources, state_->itc, true);
  AllRanksExpect(ok.has_value(),
                 "写出失败：" + (ok ? std::string() : ok.error()), __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);
  const NetcdfFile file(output_);
  if (!file.Ok()) {
    AllRanksExpect(false, file.Error(), __LINE__);
    return;
  }
  // 磁：(m lat, m lon) 维，值对位（二维量用显式 start/count 读）。
  {
    const auto shape = VariableShape(file, "TIEPOT");
    const std::vector<std::string> want = {"time", "mlat", "mlon"};
    bool local_ok = shape.type == NC_FLOAT && shape.dims == want;
    AllRanksExpect(local_ok, "TIEPOT 类型/轴不对", __LINE__);
    const std::vector<size_t> start = {0, 0, 0};
    const std::vector<size_t> count = {
        1, static_cast<size_t>(nmlat), static_cast<size_t>(nmlonp1)};
    auto got = ReadDoubleVariable(file, "TIEPOT", std::span<const size_t>(start),
                                  std::span<const size_t>(count));
    AllRanksExpect(got.has_value(),
                   got ? "" : std::string("TIEPOT 读不到：") + got.error(),
                   __LINE__);
    if (got.has_value()) {
      const std::size_t idx = static_cast<std::size_t>(1) * nmlonp1 + 2;
      local_ok = got->size() > idx &&
                 std::abs((*got)[idx] - (1000 + 100 + 2)) < 1.0e-3;
      AllRanksExpect(local_ok, "TIEPOT 值不对", __LINE__);
    }
  }
  // 地理：行+1（跳过南晕区行 0）。
  {
    const std::vector<size_t> start = {0, 0, 0};
    const std::vector<size_t> count = {1, static_cast<size_t>(nlat),
                                       static_cast<size_t>(nlon)};
    auto got = ReadDoubleVariable(file, "POTG", std::span<const size_t>(start),
                                  std::span<const size_t>(count));
    AllRanksExpect(got.has_value(),
                   got ? "" : std::string("POTG 读不到：") + got.error(),
                   __LINE__);
    if (got.has_value()) {
      const int i = domain_->ReadLon0();
      const int j = domain_->Lat0();
      const std::size_t index = static_cast<std::size_t>(j - 1) * nlon +
                                static_cast<std::size_t>(i - 3);
      // potg 0-based [j][i-3] = 2000 + j*100 + (i-3)，其中 j 是 1-based 纬。
      const double want = 2000.0 + j * 100.0 + (i - 3);
      bool local_ok = got->size() > index &&
                      std::abs((*got)[index] - want) < 1.0e-3;
      AllRanksExpect(local_ok, "POTG 值不对", __LINE__);
    }
  }
}

TEST_F(SecondaryWriteTest, AmieOutputNamesGateOnAmieComputation) {
  const int nlev = input_.grid.Nlevp1();
  {
    auto ok = Write({"PEDERSEN", "HALL", "QWIND", "QAMIE", "FWIND", "FAMIE",
                     "WORK", "WTOT", "QJH_TOT"},
                    state_->itc, true, nullptr);
    AllRanksExpect(ok.has_value(),
                   "只有 amieoutput 名的请求应当成功：" +
                       (ok ? std::string() : ok.error()),
                   __LINE__);
    MPI_Barrier(MPI_COMM_WORLD);
    const NetcdfFile file(output_);
    AllRanksExpect(file.Ok(), file.Error(), __LINE__);
    if (file.Ok()) {
      bool local_ok = true;
      for (const char* name :
           {"PEDERSEN", "HALL", "QWIND", "QAMIE", "FWIND", "FAMIE", "WORK",
            "WTOT", "QJH_TOT"}) {
        local_ok = local_ok && VariableId(file, name) < 0;
      }
      AllRanksExpect(local_ok, "无 amie 时 amieoutput 名被定义进了文件",
                     __LINE__);
    }
  }
  auto mkvol = [&]() {
    return tiegcm::Field<3>(
        std::array<int, 3>{1, domain_->Lon0() - 2, domain_->Lat0() - 2},
        std::array<int, 3>{nlev, domain_->Lon1() + 2, domain_->Lat1() + 2});
  };
  tiegcm::Field<3> ped = mkvol(), hall = mkvol(), qw = mkvol(), qa = mkvol(),
                   fw = mkvol(), fa = mkvol(), work = mkvol(), wtot = mkvol(),
                   qj = mkvol();
  ped.Fill(1.5);
  hall.Fill(2.5);
  qw.Fill(3.5);
  qa.Fill(4.5);
  fw.Fill(5.5);
  fa.Fill(6.5);
  work.Fill(7.5);
  wtot.Fill(8.5);
  qj.Fill(12.5);
  tiegcm::SecondarySources sources;
  sources.state = state_.get();
  sources.step_fields = true;
  sources.dyndiag = true;
  sources.ped_sec = &ped;
  sources.hall_sec = &hall;
  sources.qwind_sec = &qw;
  sources.qamie_sec = &qa;
  sources.fwind_sec = &fw;
  sources.famie_sec = &fa;
  sources.work_sec = &work;
  sources.wtot_sec = &wtot;
  sources.qjh_tot_sec = &qj;
  auto ok = tiegcm::WriteSecondaryFrame(
      output_, input_.grid, *domain_, ntask_lon_, ntask_lat_, when_,
      {"PEDERSEN", "HALL", "QWIND", "QAMIE", "FWIND", "FAMIE", "WORK", "WTOT",
       "QJH_TOT"},
      sources, state_->itc, true);
  AllRanksExpect(ok.has_value(),
                 "写出失败：" + (ok ? std::string() : ok.error()), __LINE__);
  MPI_Barrier(MPI_COMM_WORLD);
  const NetcdfFile file(output_);
  if (!file.Ok()) {
    AllRanksExpect(false, file.Error(), __LINE__);
    return;
  }
  // 九个名全是 float、无属性（addfld 传空），值是填的常数。
  const char* names[] = {"PEDERSEN", "HALL", "QWIND", "QAMIE", "FWIND",
                         "FAMIE",    "WORK", "WTOT",  "QJH_TOT"};
  const double wants[] = {1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 12.5};
  for (int n = 0; n < 9; ++n) {
    const auto shape = VariableShape(file, names[n]);
    const std::vector<std::string> want_dims = {"time", "lev", "lat", "lon"};
    bool local_ok = shape.type == NC_FLOAT && shape.dims == want_dims &&
                    shape.lengths[1] == static_cast<size_t>(nlev);
    AllRanksExpect(local_ok, std::string(names[n]) + " 类型/轴不对", __LINE__);
    const auto plane = ReadPlane(file, names[n], 0, 2);
    const int i = domain_->ReadLon0();
    const int j = domain_->Lat0();
    const int nlon = input_.grid.Nlon();
    const std::size_t index = static_cast<std::size_t>(j - 1) * nlon +
                              static_cast<std::size_t>(i - 3);
    local_ok = plane.size() > index &&
               std::abs(plane[index] - wants[n]) < 1.0e-6;
    AllRanksExpect(local_ok, std::string(names[n]) + " 值不对", __LINE__);
  }
}

}  // namespace
