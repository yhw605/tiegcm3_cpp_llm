// Input 的两个可选段：physics 是五个过程开关（缺一个就拒），ionosphere 是
// O+ 推进与碰撞因子的八个数值参数（逐键可省，每键自己按 input.F 的默认）。
// 这一段只测解析，不测任何物理效果。
#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "input.h"
#include "test_data.h"

namespace {

using tiegcm::Input;
using tiegcm::ModelTime;
using tiegcm::IonosphereSpec;
using tiegcm::PhysicsSpec;
using tiegcm::testing::ScratchDir;

// 一份能通过全部校验的最小配置。physics_block 原样插在 forcing 之后，传空串
// 就是「整段省略」；forcing_extra 插在 forcing 对象的最前面。
std::string Config(const std::string& physics_block,
                   const std::string& forcing_extra = "") {
  return R"json({
  "label": "input_physics",
  "calendar": { "start_year": 2002, "start_day": 81, "advance": 1 },
  "grid": { "dlat_deg": 2.5, "dlon_deg": 2.5, "dlev": 0.25, "zibot": -7,
            "zitop": 7, "nres_grid": 5, "glon1_deg": -180 },
  "time": { "step_seconds": 30, "nstep_sub": 10 },
  "source": { "file": "unused.nc", "start": [81, 0, 0, 0] },
  "primary": { "start": [81, 0, 0, 0], "stop": [82, 0, 0, 0],
               "interval": [0, 6, 0, 0], "output": "unused_prim.nc",
               "max_histories": 10 },
  "secondary": { "start": [81, 3, 0, 0], "stop": [82, 0, 0, 0],
                 "interval": [0, 3, 0, 0], "output": "unused_sech.nc",
                 "max_histories": 10, "fields": ["TN"] },
  "boundary": { "gswm_mi_di": "a.nc", "gswm_mi_sdi": "b.nc",
                "gswm_nm_di": "c.nc", "gswm_nm_sdi": "d.nc" },
  "forcing": { )json" +
         forcing_extra + R"json("potential_model": "HEELIS",
               "power": 18.0, "ctpoten": 30.0, "f107": 70.0, "f107a": 70.0,
               "he_coefs": "e.nc" },
)json" + physics_block +
         R"json(
  "mpi": { "ntask_lat": 4, "ntask_lon": 4 }
})json";
}

std::expected<Input, std::string> Load(const std::string& physics_block,
                                       const char* name,
                                       const std::string& forcing_extra = "") {
  const std::filesystem::path path = ScratchDir() / name;
  {
    std::ofstream out(path);
    out << Config(physics_block, forcing_extra);
  }
  auto input = Input::Load(path);
  std::filesystem::remove(path);
  return input;
}

// 五个开关的名字与 Fortran 默认值（input.F:304-317、532-534、699-707）。
const std::vector<std::pair<const char*, const char*>>& Switches() {
  static const std::vector<std::pair<const char*, const char*>> all = {
      {"dynamo", "true"},
      {"aurora", "true"},
      {"calc_helium", "true"},
      {"current_pg", "true"},
      {"current_kq", "false"}};
  return all;
}

std::string PhysicsBlock(std::size_t skip, bool all_on) {
  std::string keys;
  const auto& switches = Switches();
  for (std::size_t n = 0; n < switches.size(); ++n) {
    if (n == skip) {
      continue;
    }
    if (!keys.empty()) {
      keys += ", ";
    }
    keys += std::string("\"") + switches[n].first +
            "\": " + (all_on ? "true" : switches[n].second);
  }
  return "\n  \"physics\": { " + keys + " },";
}

constexpr std::size_t kNoSkip = static_cast<std::size_t>(-1);

TEST(InputPhysics, DefaultsMatchFortranNamelist) {
  auto input = Load("", "physics_absent.json");
  ASSERT_TRUE(input.has_value()) << input.error();
  const PhysicsSpec expected;
  EXPECT_EQ(input->physics.dynamo, expected.dynamo);
  EXPECT_EQ(input->physics.aurora, expected.aurora);
  EXPECT_EQ(input->physics.calc_helium, expected.calc_helium);
  EXPECT_EQ(input->physics.current_pg, expected.current_pg);
  EXPECT_EQ(input->physics.current_kq, expected.current_kq);
  EXPECT_TRUE(input->physics.dynamo);
  EXPECT_TRUE(input->physics.aurora);
  EXPECT_TRUE(input->physics.calc_helium);
  EXPECT_TRUE(input->physics.current_pg);
  EXPECT_FALSE(input->physics.current_kq);
}

TEST(InputPhysics, DegradedConfigurationIsRead) {
  const std::filesystem::path path = ScratchDir() / "physics_off.json";
  {
    std::ofstream out(path);
    out << Config(
        R"json(
  "physics": { "dynamo": false, "aurora": false, "calc_helium": false,
               "current_pg": false, "current_kq": false },)json");
  }
  auto input = Input::Load(path);
  std::filesystem::remove(path);
  ASSERT_TRUE(input.has_value()) << input.error();
  EXPECT_FALSE(input->physics.dynamo);
  EXPECT_FALSE(input->physics.aurora);
  EXPECT_FALSE(input->physics.calc_helium);
  EXPECT_FALSE(input->physics.current_pg);
  EXPECT_FALSE(input->physics.current_kq);
}

TEST(InputPhysics, AllOnIsRead) {
  auto input = Load(PhysicsBlock(kNoSkip, true), "physics_on.json");
  ASSERT_TRUE(input.has_value()) << input.error();
  EXPECT_TRUE(input->physics.dynamo);
  EXPECT_TRUE(input->physics.aurora);
  EXPECT_TRUE(input->physics.calc_helium);
  EXPECT_TRUE(input->physics.current_pg);
  EXPECT_TRUE(input->physics.current_kq);
}

TEST(InputPhysics, MissingKeyIsRejected) {
  const auto& switches = Switches();
  for (std::size_t skip = 0; skip < switches.size(); ++skip) {
    auto input = Load(PhysicsBlock(skip, false), "physics_missing.json");
    ASSERT_FALSE(input.has_value())
        << "缺 " << switches[skip].first << " 竟然被接受";
    EXPECT_NE(input.error().find(switches[skip].first), std::string::npos)
        << input.error();
  }
}

TEST(InputPhysics, WrongTypeIsRejected) {
  const std::filesystem::path path = ScratchDir() / "physics_int.json";
  {
    std::ofstream out(path);
    out << Config(
        R"json(
  "physics": { "dynamo": 1, "aurora": true, "calc_helium": true,
               "current_pg": true, "current_kq": false },)json");
  }
  auto input = Input::Load(path);
  std::filesystem::remove(path);
  ASSERT_FALSE(input.has_value());
  EXPECT_NE(input.error().find("dynamo"), std::string::npos) << input.error();
}

TEST(InputPhysics, UnknownKeyIsRejected) {
  const std::filesystem::path path = ScratchDir() / "physics_extra.json";
  {
    std::ofstream out(path);
    out << Config(
        R"json(
  "physics": { "dynamo": true, "aurora": true, "calc_helium": true,
               "current_pg": true, "current_kq": false, "tide": true },)json");
  }
  auto input = Input::Load(path);
  std::filesystem::remove(path);
  ASSERT_FALSE(input.has_value());
  EXPECT_NE(input.error().find("physics.tide"), std::string::npos)
      << input.error();
}

// calc_helium 从 forcing 搬到了 physics：留在 forcing 里必须被当作未知键拒掉，
// 否则同一开关有两个来源、谁覆盖谁说不清。
TEST(InputPhysics, CalcHeliumIsNoLongerAForcingKey) {
  const std::filesystem::path path = ScratchDir() / "physics_forcing.json";
  {
    std::ofstream out(path);
    out << Config("", R"json("calc_helium": true, )json");
  }
  auto input = Input::Load(path);
  std::filesystem::remove(path);
  ASSERT_FALSE(input.has_value());
  EXPECT_NE(input.error().find("forcing.calc_helium"), std::string::npos)
      << input.error();
}

// ---------------------------------------------------------------------------
// ionosphere 段：oplus（WP3-4a）的数值参数。与 physics 的关键区别是**逐键**可省
//——Fortran 的每个 namelist 键都有自己的默认，只给一个不能把其余的清成 0。
// ---------------------------------------------------------------------------

std::string IonoBlock(const std::string& keys) {
  return "\n  \"ionosphere\": { " + keys + " },";
}

TEST(InputIonosphere, DefaultsMatchFortranNamelist) {
  auto input = Load("", "iono_absent.json");
  ASSERT_TRUE(input.has_value()) << input.error();
  const IonosphereSpec expected;
  EXPECT_DOUBLE_EQ(input->ionosphere.colfac, expected.colfac);
  // input.F:618-620 的 colfac 默认 1.5；其余七键按 input.F:630-683 全为「关」。
  EXPECT_DOUBLE_EQ(input->ionosphere.colfac, 1.5);
  EXPECT_DOUBLE_EQ(input->ionosphere.opdiffcap, 0.0);
  EXPECT_DOUBLE_EQ(input->ionosphere.opdiffrate, 0.0);
  EXPECT_DOUBLE_EQ(input->ionosphere.opfloor, 0.0);
  EXPECT_DOUBLE_EQ(input->ionosphere.oprate, 0.0);
  EXPECT_DOUBLE_EQ(input->ionosphere.oplatwidth, 0.0);
  // 两个过渡高度在 Fortran 里是 spval 哨兵，不是 0：oplus.F:391/1026 的开关
  // 条件靠的就是「没给」与「给了个 0」的区别。
  EXPECT_FALSE(input->ionosphere.opdifflev.has_value());
  EXPECT_FALSE(input->ionosphere.oplev.has_value());
}

TEST(InputIonosphere, AllKeysAreRead) {
  auto input = Load(IonoBlock(R"json("colfac": 2.0, "opdiffcap": 6.0e8,
                        "opdiffrate": 1.5e-5, "opdifflev": 3.0e7,
                        "opfloor": 1.0e3, "oprate": 2.0e-5, "oplev": 2.5e7,
                        "oplatwidth": 10.0)json"),
                    "iono_full.json");
  ASSERT_TRUE(input.has_value()) << input.error();
  EXPECT_DOUBLE_EQ(input->ionosphere.colfac, 2.0);
  EXPECT_DOUBLE_EQ(input->ionosphere.opdiffcap, 6.0e8);
  EXPECT_DOUBLE_EQ(input->ionosphere.opdiffrate, 1.5e-5);
  ASSERT_TRUE(input->ionosphere.opdifflev.has_value());
  EXPECT_DOUBLE_EQ(*input->ionosphere.opdifflev, 3.0e7);
  EXPECT_DOUBLE_EQ(input->ionosphere.opfloor, 1.0e3);
  EXPECT_DOUBLE_EQ(input->ionosphere.oprate, 2.0e-5);
  ASSERT_TRUE(input->ionosphere.oplev.has_value());
  EXPECT_DOUBLE_EQ(*input->ionosphere.oplev, 2.5e7);
  EXPECT_DOUBLE_EQ(input->ionosphere.oplatwidth, 10.0);
}

// 只给 colfac 时其余七键必须还是默认，而不是被清零或报错。这条是「逐键默认」
// 与 physics「五键齐全」的分水岭：如果实现照抄 physics 的写法，缺键会被拒。
TEST(InputIonosphere, SingleKeyKeepsTheOthersAtTheirDefaults) {
  auto input =
      Load(IonoBlock(R"json("opfloor": 5.0e2)json"), "iono_partial.json");
  ASSERT_TRUE(input.has_value()) << input.error();
  EXPECT_DOUBLE_EQ(input->ionosphere.opfloor, 5.0e2);
  EXPECT_DOUBLE_EQ(input->ionosphere.colfac, 1.5);
  EXPECT_DOUBLE_EQ(input->ionosphere.opdiffcap, 0.0);
  EXPECT_DOUBLE_EQ(input->ionosphere.oprate, 0.0);
  EXPECT_DOUBLE_EQ(input->ionosphere.oplatwidth, 0.0);
  EXPECT_FALSE(input->ionosphere.opdifflev.has_value());
  EXPECT_FALSE(input->ionosphere.oplev.has_value());
}

TEST(InputIonosphere, UnknownKeyIsRejected) {
  auto input = Load(IonoBlock(R"json("opfloorr": 1.0)json"), "iono_extra.json");
  ASSERT_FALSE(input.has_value());
  EXPECT_NE(input.error().find("ionosphere.opfloorr"), std::string::npos)
      << input.error();
}

TEST(InputIonosphere, WrongTypeIsRejected) {
  auto input =
      Load(IonoBlock(R"json("colfac": "1.5")json"), "iono_string.json");
  ASSERT_FALSE(input.has_value());
  EXPECT_NE(input.error().find("colfac"), std::string::npos) << input.error();
}

// colfac 是碰撞频率的乘子（lamdas.F:163、oplus.F:371），0 或负数会把 O+~O 的
// 共振碰撞项抹掉或反号。Fortran 不校验，但配置层不许静默接受。
std::string BoundaryConfig(const std::string& boundary, double dlat) {
  return std::string(R"json({
  "label": "input_boundary",
  "calendar": { "start_year": 2002, "start_day": 80, "advance": 1 },
  "grid": { "dlat_deg": )json") +
         std::to_string(dlat) + R"json(, "dlon_deg": 2.5, "dlev": 0.25,
            "zibot": -7, "zitop": 7, "nres_grid": 5, "glon1_deg": -180 },
  "time": { "step_seconds": 30, "nstep_sub": 10 },
  "source": { "file": "unused.nc", "start": [80, 0, 0, 0] },
  "primary": { "start": [80, 0, 0, 0], "stop": [81, 0, 0, 0],
               "interval": [0, 6, 0, 0], "output": "unused_prim.nc",
               "max_histories": 10 },
  "secondary": { "start": [80, 3, 0, 0], "stop": [81, 0, 0, 0],
                 "interval": [0, 3, 0, 0], "output": "unused_sech.nc",
                 "max_histories": 10, "fields": ["TN"] },
  "boundary": { )json" +
         boundary + R"json( },
  "forcing": { "potential_model": "HEELIS", "power": 18.0, "ctpoten": 30.0,
               "f107": 70.0, "f107a": 70.0, "he_coefs": "e.nc" },
  "physics": { "dynamo": true, "aurora": true, "calc_helium": true,
               "current_pg": true, "current_kq": false },
  "mpi": { "ntask_lat": 4, "ntask_lon": 4 }
})json";
}

std::expected<Input, std::string> LoadBoundary(const std::string& boundary,
                                               double dlat, const char* name) {
  const std::filesystem::path path = ScratchDir() / name;
  {
    std::ofstream out(path);
    out << BoundaryConfig(boundary, dlat);
  }
  auto input = Input::Load(path);
  std::filesystem::remove(path);
  return input;
}

TEST(InputForcing, Weimer01OmitsCtpotenAndRejectsKp) {
  auto accept = [&](const std::string& from, const std::string& to) {
    std::string json = Config("");
    const auto pos = json.find(from);
    EXPECT_NE(pos, std::string::npos);
    json.replace(pos, from.size(), to);
    const std::filesystem::path path = ScratchDir() / "weimer01.json";
    {
      std::ofstream out(path);
      out << json;
    }
    auto input = Input::Load(path);
    std::filesystem::remove(path);
    return input;
  };
  auto ok = accept(
      "\"potential_model\": \"HEELIS\",\n               "
      "\"power\": 18.0, \"ctpoten\": 30.0, ",
      "\"potential_model\": \"WEIMER01\",\n               "
      "\"power\": 18.0, ");
  ASSERT_TRUE(ok.has_value()) << ok.error();
  EXPECT_EQ(ok->forcing.potential_model, "WEIMER01");
  EXPECT_FALSE(ok->forcing.ctpoten_set);
  auto with_ct = accept("\"potential_model\": \"HEELIS\"",
                        "\"potential_model\": \"WEIMER01\"");
  EXPECT_FALSE(with_ct.has_value());
  auto with_kp = accept("\"potential_model\": \"HEELIS\"",
                        "\"potential_model\": \"WEIMER01\", \"kp\": 2");
  EXPECT_FALSE(with_kp.has_value());
}

TEST(InputBoundary, SaberAndTidiMayOmitGswm) {
  auto input = LoadBoundary(R"json("saber_ncfile": "saber.nc",
                                    "tidi_ncfile": "tidi.nc")json",
                            2.5, "boundary_saber.json");
  ASSERT_TRUE(input.has_value()) << input.error();
  EXPECT_EQ(input->boundary.saber_ncfile, "saber.nc");
  EXPECT_EQ(input->boundary.tidi_ncfile, "tidi.nc");
  EXPECT_TRUE(input->boundary.gswm_mi_di.empty());
}

TEST(InputBoundary, ClimatologyRejectsGswmAndFiveDegrees) {
  auto mixed = LoadBoundary(
      R"json("saber_ncfile": "saber.nc", "gswm_mi_di": "a.nc",
             "gswm_mi_sdi": "b.nc", "gswm_nm_di": "c.nc",
             "gswm_nm_sdi": "d.nc")json",
      2.5, "boundary_mixed.json");
  EXPECT_FALSE(mixed.has_value());
  auto both = LoadBoundary(R"json("saber_ncfile": "saber.nc",
                                   "ctmt_ncfile": "ctmt.nc")json",
                           2.5, "boundary_both.json");
  EXPECT_FALSE(both.has_value());
  auto coarse = LoadBoundary(R"json("ctmt_ncfile": "ctmt.nc")json", 5.0,
                             "boundary_ctmt5.json");
  ASSERT_FALSE(coarse.has_value());
  EXPECT_NE(coarse.error().find("2.5"), std::string::npos) << coarse.error();
}

TEST(InputForcing, IndexTimeSeriesAreRead) {
  auto input = Load("", "forcing_series.json",
                    R"json("power_time": [[81,0,0,0,20.0],[81,6,0,0,30.0]],
             "ctpoten_time": [[81,0,0,0,30.0]],
             "kp_time": [[81,0,0,0,3.0]],
             "f107_time": [[81,0,0,0,70.0]],
             "f107a_time": [[81,0,0,0,80.0]],
             "see_ncfile": "s.nc",
             "al": 12.5, "al_time": [[81,0,0,0,10.0]],)json");
  ASSERT_TRUE(input.has_value()) << input.error();
  ASSERT_EQ(input->forcing.power_time.size(), 2u);
  EXPECT_EQ(input->forcing.power_time[1].day, 81);
  EXPECT_EQ(input->forcing.power_time[1].hour, 6);
  EXPECT_DOUBLE_EQ(input->forcing.power_time[1].value, 30.0);
  ASSERT_EQ(input->forcing.ctpoten_time.size(), 1u);
  EXPECT_DOUBLE_EQ(input->forcing.ctpoten_time[0].value, 30.0);
  ASSERT_EQ(input->forcing.kp_time.size(), 1u);
  EXPECT_DOUBLE_EQ(input->forcing.kp_time[0].value, 3.0);
  ASSERT_EQ(input->forcing.f107_time.size(), 1u);
  EXPECT_DOUBLE_EQ(input->forcing.f107_time[0].value, 70.0);
  ASSERT_EQ(input->forcing.f107a_time.size(), 1u);
  EXPECT_DOUBLE_EQ(input->forcing.f107a_time[0].value, 80.0);
  EXPECT_TRUE(input->forcing.al_set);
  EXPECT_DOUBLE_EQ(input->forcing.al, 12.5);
  EXPECT_EQ(input->forcing.see_ncfile, "s.nc");
  ASSERT_EQ(input->forcing.al_time.size(), 1u);
  EXPECT_DOUBLE_EQ(input->forcing.al_time[0].value, 10.0);
}

TEST(InputTide, ZeroTideIsReadAndNonzeroIsRejected) {
  auto zero = Load("\n  \"tide\": [0,0,0,0,0,0,0,0,0,0],\n  \"tide2\": [0,0],",
                   "input_tide_zero.json");
  ASSERT_TRUE(zero.has_value()) << zero.error();
  for (const double value : zero->tide) {
    EXPECT_EQ(value, 0.0);
  }
  EXPECT_EQ(zero->tide2[0], 0.0);
  EXPECT_EQ(zero->tide2[1], 0.0);

  // Hough 下边界已接（§7-35）：非零振幅合法进配置。
  auto nonzero = Load("\n  \"tide2\": [1.0, 0.0],", "input_tide_nonzero.json");
  ASSERT_TRUE(nonzero.has_value()) << nonzero.error();
  EXPECT_EQ(nonzero->tide2[0], 1.0);

  // 振幅为负拒绝（input.F 判 `< 0.`；零允许）。
  auto negamp = Load("\n  \"tide2\": [-1.0, 0.0],", "input_tide_negamp.json");
  ASSERT_FALSE(negamp.has_value());

  auto short_array = Load("\n  \"tide\": [0,0,0],", "input_tide_short.json");
  ASSERT_FALSE(short_array.has_value());
}

TEST(InputDuff, DefaultsToFalseAndAcceptsTrue) {
  // 缺省 false（input.F:326），显式 true 进配置。
  auto absent = Load("", "input_duff_absent.json");
  ASSERT_TRUE(absent.has_value()) << absent.error();
  EXPECT_FALSE(absent->duff);
  auto on = Load("\n  \"duff\": true,", "input_duff_on.json");
  ASSERT_TRUE(on.has_value()) << on.error();
  EXPECT_TRUE(on->duff);
  auto off = Load("\n  \"duff\": false,", "input_duff_off.json");
  ASSERT_TRUE(off.has_value()) << off.error();
  EXPECT_FALSE(off->duff);
  auto wrong = Load("\n  \"duff\": 1,", "input_duff_wrongtype.json");
  ASSERT_FALSE(wrong.has_value());
}

TEST(InputIonosphere, NonPositiveColfacIsRejected) {
  for (const char* value : {"0.0", "-1.5"}) {
    auto input = Load(IonoBlock(std::string("\"colfac\": ") + value),
                      "iono_colfac.json");
    ASSERT_FALSE(input.has_value()) << "colfac=" << value << " 竟然被接受";
    EXPECT_NE(input.error().find("colfac"), std::string::npos) << input.error();
  }
}

TEST(InputSecondary, SechNbyteDefaultsToFourAcceptsEightRejectsOther) {
  // 缺省 4（input.F:1536），与 Fortran 的 WriteSecondaryFrame(float32) 对应。
  {
    const std::filesystem::path path = ScratchDir() / "sech_nbyte_absent.json";
    {
      std::ofstream out(path);
      out << Config("");
    }
    auto input = Input::Load(path);
    std::filesystem::remove(path);
    ASSERT_TRUE(input.has_value()) << input.error();
    EXPECT_EQ(input->secondary.sech_nbyte, 4);
  }
  auto with = [](const std::string& value) {
    std::string json = Config("");
    const std::string from = "\"max_histories\": 10, \"fields\": [\"TN\"]";
    const auto pos = json.find(from);
    EXPECT_NE(pos, std::string::npos);
    json.replace(pos, from.size(),
                 "\"max_histories\": 10, " + value + "\"fields\": [\"TN\"]");
    const std::filesystem::path path = ScratchDir() / "sech_nbyte.json";
    {
      std::ofstream out(path);
      out << json;
    }
    auto input = Input::Load(path);
    std::filesystem::remove(path);
    return input;
  };
  {
    auto eight = with("\"sech_nbyte\": 8, ");
    ASSERT_TRUE(eight.has_value()) << eight.error();
    EXPECT_EQ(eight->secondary.sech_nbyte, 8);
  }
  {
    auto six = with("\"sech_nbyte\": 6, ");
    ASSERT_FALSE(six.has_value()) << "sech_nbyte=6 竟然被接受";
    EXPECT_NE(six.error().find("sech_nbyte"), std::string::npos) << six.error();
  }
}

TEST(InputSecondary, MultipleWindowsParseAndValidate) {
  // 两窗：[81 3:00-6:00]/3h 与 [81 12:00-82 0:00]/3h，中间是空隙。
  auto with_starts = [](const std::string& starts, const std::string& stops,
                        const std::string& intervals) {
    std::string json = Config("");
    const std::string from =
        "\"start\": [81, 3, 0, 0], \"stop\": [82, 0, 0, 0],\n"
        "                 \"interval\": [0, 3, 0, 0]";
    const auto pos = json.find(from);
    EXPECT_NE(pos, std::string::npos);
    json.replace(pos, from.size(),
                 "\"start\": " + starts + ", \"stop\": " + stops +
                     ",\n                 \"interval\": " + intervals);
    const std::filesystem::path path = ScratchDir() / "sech_windows.json";
    {
      std::ofstream out(path);
      out << json;
    }
    auto input = Input::Load(path);
    std::filesystem::remove(path);
    return input;
  };
  {
    auto ok = with_starts("[[81, 3, 0, 0], [81, 12, 0, 0]]",
                          "[[81, 6, 0, 0], [82, 0, 0, 0]]",
                          "[[0, 3, 0, 0], [0, 3, 0, 0]]");
    ASSERT_TRUE(ok.has_value()) << ok.error();
    ASSERT_EQ(ok->secondary.series.size(), 2);
    const ModelTime expect_start{81, 3, 0, 0};
    const ModelTime expect_stop{82, 0, 0, 0};
    EXPECT_EQ(ok->secondary.series[0].start.Seconds(), expect_start.Seconds());
    EXPECT_EQ(ok->secondary.series[1].stop.Seconds(), expect_stop.Seconds());
    // nstep 取自主历史（单窗 2880 步），与次历史窗无关。
    EXPECT_EQ(ok->nstep, 2880);
  }
  // 组数不一致拒收（Fortran input.F:1023-1029 同口径）。
  {
    auto bad = with_starts("[[81, 3, 0, 0], [81, 12, 0, 0]]",
                           "[[82, 0, 0, 0]]", "[[0, 3, 0, 0]]");
    ASSERT_FALSE(bad.has_value()) << "组数不一致竟然被接受";
  }
  // 重叠拒收，首尾相接放行。
  {
    auto overlap = with_starts("[[81, 3, 0, 0], [81, 5, 0, 0]]",
                               "[[81, 6, 0, 0], [82, 0, 0, 0]]",
                               "[[0, 3, 0, 0], [0, 3, 0, 0]]");
    ASSERT_FALSE(overlap.has_value()) << "重叠的窗竟然被接受";
    auto touch = with_starts("[[81, 3, 0, 0], [81, 6, 0, 0]]",
                             "[[81, 6, 0, 0], [82, 0, 0, 0]]",
                             "[[0, 3, 0, 0], [0, 3, 0, 0]]");
    ASSERT_TRUE(touch.has_value()) << touch.error();
  }
  // 起点不对齐步长拒收（Fortran input.F:899-904 同口径）。
  {
    auto skew = with_starts("[[81, 3, 0, 15], [81, 12, 0, 0]]",
                            "[[81, 6, 0, 0], [82, 0, 0, 0]]",
                            "[[0, 3, 0, 0], [0, 3, 0, 0]]");
    ASSERT_FALSE(skew.has_value()) << "不对齐的起点竟然被接受";
  }
}

TEST(InputEnforceN2, DefaultsToFalseAndAcceptsTrue) {
  // 缺省 false（input.F:321）；physics 段里可选。
  auto absent = Load("", "input_enforcen2_absent.json");
  ASSERT_TRUE(absent.has_value()) << absent.error();
  EXPECT_FALSE(absent->physics.enforce_n2);
  const std::filesystem::path path = ScratchDir() / "input_enforcen2_on.json";
  {
    std::ofstream out(path);
    out << Config(
        R"json(
  "physics": { "dynamo": true, "aurora": true, "calc_helium": false,
               "current_pg": false, "current_kq": false,
               "enforce_n2": true },)json");
  }
  auto on = Input::Load(path);
  std::filesystem::remove(path);
  ASSERT_TRUE(on.has_value()) << on.error();
  EXPECT_TRUE(on->physics.enforce_n2);
}

TEST(InputJoulefac, DefaultsToOnePointFiveAndAcceptsOverride) {
  // 缺省 1.5（input.F:623-626 的 namelist 默认）。
  auto absent = Load("", "input_joulefac_absent.json", "");
  ASSERT_TRUE(absent.has_value()) << absent.error();
  EXPECT_DOUBLE_EQ(absent->forcing.joulefac, 1.5);
  auto custom = Load("", "input_joulefac_custom.json", "\"joulefac\": 2.0,");
  ASSERT_TRUE(custom.has_value()) << custom.error();
  EXPECT_DOUBLE_EQ(custom->forcing.joulefac, 2.0);
}

TEST(InputTide3m3, MissingOrZeroIsAcceptedButPositiveIsRejected) {
  // Fortran input.F:521-523：任何分量 >0 直接 shutdown；缺省/零照常跑。
  auto absent = Load("", "input_tide3m3_absent.json");
  ASSERT_TRUE(absent.has_value()) << absent.error();
  auto zero = Load("\n  \"tide3m3\": [0, 0],", "input_tide3m3_zero.json");
  ASSERT_TRUE(zero.has_value()) << zero.error();
  auto positive = Load("\n  \"tide3m3\": [1.0, 0.0],", "input_tide3m3_pos.json");
  ASSERT_FALSE(positive.has_value()) << "tide3m3 正值本应被拒绝";
}

TEST(InputHpssPath, DefaultsToEmptyAndAcceptsDirectory) {
  // 缺省空=不建脚本（input.F:271）；给了就原样存，0 号秩建脚本时用。
  auto absent = Load("", "input_hpss_absent.json");
  ASSERT_TRUE(absent.has_value()) << absent.error();
  EXPECT_TRUE(absent->hpss_path.empty());
  auto custom = Load("\n  \"hpss_path\": \"/home/user/hpss\",",
                     "input_hpss_custom.json");
  ASSERT_TRUE(custom.has_value()) << custom.error();
  EXPECT_EQ(custom->hpss_path, "/home/user/hpss");
}

}  // namespace
