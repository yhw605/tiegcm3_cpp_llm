#include "input.h"

#include <json/json.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <span>
#include <string_view>
#include <utility>

namespace tiegcm {
namespace {

class Parser {
 public:
  explicit Parser(Json::Value root) : root_(std::move(root)) {}

  [[nodiscard]] bool Failed() const { return !error_.empty(); }
  [[nodiscard]] const std::string& Error() const { return error_; }
  [[nodiscard]] const Json::Value& Root() const { return root_; }

  const Json::Value* Object(const Json::Value& parent, const char* key);
  double Number(const Json::Value& parent, const char* key);
  int Int(const Json::Value& parent, const char* key);
  bool Bool(const Json::Value& parent, const char* key);
  std::string String(const Json::Value& parent, const char* key);
  ModelTime Time(const Json::Value& parent, const char* key);
  // A single [day,hr,min,sec] or an array of such 4-tuples (multiple windows
  // correspond to Fortran's multiple PRISTART groups). A single tuple returns 1 element.
  std::vector<ModelTime> TimeList(const Json::Value& parent, const char* key);
  std::vector<std::string> StringList(const Json::Value& parent,
                                      const char* key);
  std::vector<IndexSample> IndexSeries(const Json::Value& parent,
                                       const char* key);
  // Optional array of numbers; when present, must contain exactly `count` numbers.
  void Numbers(const Json::Value& parent, const char* key, std::size_t count,
               double* out);
  void AllowOnly(const Json::Value& object,
                 std::span<const std::string_view> keys, const char* where);
  void Fail(std::string message);

 private:
  Json::Value root_;
  std::string error_;
};

// Shared 4-tuple reader for Time and TimeList ([day,hr,min,sec] are all ints).
bool ReadQuad(const Json::Value& value, ModelTime* out) {
  if (!value.isArray() || value.size() != 4) {
    return false;
  }
  int parts[4] = {};
  for (int i = 0; i < 4; ++i) {
    if (!value[i].isInt()) {
      return false;
    }
    parts[i] = value[i].asInt();
  }
  out->day = parts[0];
  out->hour = parts[1];
  out->minute = parts[2];
  out->second = parts[3];
  return true;
}

void Parser::Fail(std::string message) {
  if (error_.empty()) {
    error_ = std::move(message);
  }
}

void Parser::AllowOnly(const Json::Value& object,
                       std::span<const std::string_view> keys,
                       const char* where) {
  if (Failed() || !object.isObject()) {
    return;
  }
  for (const std::string& name : object.getMemberNames()) {
    bool allowed = false;
    for (const std::string_view key : keys) {
      if (key == name) {
        allowed = true;
        break;
      }
    }
    if (!allowed) {
      Fail(std::string("未识别的键 ") + where + "." + name);
      return;
    }
  }
}

const Json::Value* Parser::Object(const Json::Value& parent, const char* key) {
  if (Failed()) {
    return nullptr;
  }
  if (!parent.isMember(key)) {
    Fail(std::string("缺少 ") + key);
    return nullptr;
  }
  const Json::Value& value = parent[key];
  if (!value.isObject()) {
    Fail(std::string(key) + " 必须是对象");
    return nullptr;
  }
  return &value;
}

double Parser::Number(const Json::Value& parent, const char* key) {
  if (Failed()) {
    return 0;
  }
  if (!parent.isMember(key)) {
    Fail(std::string("缺少 ") + key);
    return 0;
  }
  const Json::Value& value = parent[key];
  if (!value.isNumeric()) {
    Fail(std::string(key) + " 必须是数");
    return 0;
  }
  return value.asDouble();
}

int Parser::Int(const Json::Value& parent, const char* key) {
  if (Failed()) {
    return 0;
  }
  if (!parent.isMember(key)) {
    Fail(std::string("缺少 ") + key);
    return 0;
  }
  const Json::Value& value = parent[key];
  if (value.isInt()) {
    return value.asInt();
  }
  if (value.isUInt()) {
    return static_cast<int>(value.asUInt());
  }
  if (value.isDouble()) {
    const double number = value.asDouble();
    const double nearest = std::nearbyint(number);
    if (std::abs(number - nearest) < 1e-8) {
      return static_cast<int>(nearest);
    }
  }
  Fail(std::string(key) + " 必须是整数");
  return 0;
}

bool Parser::Bool(const Json::Value& parent, const char* key) {
  if (Failed()) {
    return false;
  }
  if (!parent.isMember(key)) {
    Fail(std::string("缺少 ") + key);
    return false;
  }
  const Json::Value& value = parent[key];
  if (!value.isBool()) {
    Fail(std::string(key) + " 必须是布尔值");
    return false;
  }
  return value.asBool();
}

std::string Parser::String(const Json::Value& parent, const char* key) {
  if (Failed()) {
    return {};
  }
  if (!parent.isMember(key)) {
    Fail(std::string("缺少 ") + key);
    return {};
  }
  const Json::Value& value = parent[key];
  if (!value.isString() || value.asString().empty()) {
    Fail(std::string(key) + " 必须是非空字符串");
    return {};
  }
  return value.asString();
}

ModelTime Parser::Time(const Json::Value& parent, const char* key) {
  ModelTime time;
  if (Failed()) {
    return time;
  }
  if (!parent.isMember(key)) {
    Fail(std::string("缺少 ") + key);
    return time;
  }
  if (!ReadQuad(parent[key], &time)) {
    Fail(std::string(key) + " 必须是四个整数");
  }
  return time;
}

std::vector<ModelTime> Parser::TimeList(const Json::Value& parent,
                                       const char* key) {
  std::vector<ModelTime> times;
  if (Failed()) {
    return times;
  }
  if (!parent.isMember(key)) {
    Fail(std::string("缺少 ") + key);
    return times;
  }
  const Json::Value& value = parent[key];
  // A single 4-tuple is shorthand for a single time window.
  if (value.isArray() && !value.empty() && value[0].isInt()) {
    ModelTime first;
    if (!ReadQuad(value, &first)) {
      Fail(std::string(key) + " 必须是四个整数");
      return times;
    }
    times.push_back(first);
    return times;
  }
  if (!value.isArray() || value.empty()) {
    Fail(std::string(key) + " 必须是四元组或四元组数组");
    return times;
  }
  for (const Json::Value& item : value) {
    ModelTime time;
    if (!ReadQuad(item, &time)) {
      Fail(std::string(key) + " 必须是四元组或四元组数组");
      return times;
    }
    times.push_back(time);
  }
  return times;
}

std::vector<std::string> Parser::StringList(const Json::Value& parent,
                                            const char* key) {
  std::vector<std::string> values;
  if (Failed()) {
    return values;
  }
  if (!parent.isMember(key)) {
    Fail(std::string("缺少 ") + key);
    return values;
  }
  const Json::Value& value = parent[key];
  if (!value.isArray() || value.empty()) {
    Fail(std::string(key) + " 必须是非空字符串数组");
    return values;
  }
  for (const Json::Value& item : value) {
    if (!item.isString() || item.asString().empty()) {
      Fail(std::string(key) + " 必须是非空字符串数组");
      return {};
    }
    values.push_back(item.asString());
  }
  return values;
}

std::vector<IndexSample> Parser::IndexSeries(const Json::Value& parent,
                                             const char* key) {
  std::vector<IndexSample> series;
  if (Failed() || !parent.isMember(key)) {
    return series;
  }
  const Json::Value& value = parent[key];
  if (!value.isArray() || value.empty()) {
    Fail(std::string(key) + " 必须是非空数组，每项为 [日,时,分,秒,值]");
    return series;
  }
  for (const Json::Value& row : value) {
    if (!row.isArray() || row.size() != 5) {
      Fail(std::string(key) + " 的每一项必须是 5 个数");
      return {};
    }
    for (int k = 0; k < 5; ++k) {
      if (!row[k].isNumeric()) {
        Fail(std::string(key) + " 的每一项必须是 5 个数");
        return {};
      }
    }
    IndexSample sample;
    sample.day = row[0].asInt();
    sample.hour = row[1].asInt();
    sample.minute = row[2].asInt();
    sample.second = row[3].asInt();
    sample.value = row[4].asDouble();
    series.push_back(sample);
  }
  return series;
}

void Parser::Numbers(const Json::Value& parent, const char* key,
                     const std::size_t count, double* out) {
  if (Failed() || !parent.isMember(key)) {
    return;
  }
  const Json::Value& value = parent[key];
  if (!value.isArray() || value.size() != count) {
    Fail(std::string(key) + " 必须是 " + std::to_string(count) + " 个数的数组");
    return;
  }
  for (std::size_t i = 0; i < count; ++i) {
    const Json::Value& item = value[static_cast<Json::ArrayIndex>(i)];
    if (!item.isNumeric()) {
      Fail(std::string(key) + " 必须全是数字");
      return;
    }
    out[i] = item.asDouble();
  }
}

constexpr std::string_view kRootKeys[] = {
    "label",     "calendar", "grid",       "time",    "source",   "primary",
    "secondary", "boundary", "forcing",    "physics", "tide",     "tide2",
    "tide3m3",   "magnetic", "mpi",        "ionosphere", "nudge", "eddy_dif",
    "duff",      "hpss_path"};
constexpr std::string_view kCalendarKeys[] = {"start_year", "start_day",
                                              "advance"};
constexpr std::string_view kGridKeys[] = {
    "dlat_deg", "dlon_deg", "dlev", "zibot", "zitop", "nres_grid", "glon1_deg"};
constexpr std::string_view kTimeKeys[] = {"step_seconds", "nstep_sub"};
constexpr std::string_view kSourceKeys[] = {"file", "start"};
constexpr std::string_view kPrimaryKeys[] = {"start", "stop", "interval",
                                             "output", "max_histories"};
constexpr std::string_view kSecondaryKeys[] = {
    "start", "stop", "interval", "output", "max_histories", "fields",
    "sech_nbyte"};
constexpr std::string_view kBoundaryKeys[] = {
    "gswm_mi_di",   "gswm_mi_sdi", "gswm_nm_di", "gswm_nm_sdi",
    "saber_ncfile", "tidi_ncfile", "ctmt_ncfile", "bgrddata_ncfile"};
constexpr std::string_view kForcingKeys[] = {
    "potential_model", "power",        "ctpoten",    "f107",
    "f107a",           "he_coefs",     "bx_imf",     "by_imf",
    "bz_imf",          "swvel",        "swden",      "bx_imf_time",
    "by_imf_time",     "bz_imf_time",  "swvel_time", "swden_time",
    "power_time",      "ctpoten_time", "kp_time",    "f107_time",
    "f107a_time",      "al",           "al_time",    "indices_interp",
    "wei05sc",         "imf_ncfile",   "gpi_ncfile", "see_ncfile",
    "amienh",          "amiesh",       "amie_ibkg",  "kp",
    "joulefac"};
constexpr std::string_view kPhysicsKeys[] = {
    "dynamo",      "aurora",        "calc_helium",   "current_pg",
    "current_kq",  "eclipse",       "eclipse_list",  "saps",
    "subaur_data", "add_sproton",   "add_helectron", "use_cion",
    "gamera",      "gamera_ncfile", "oneway",        "mixfile",
    "enforce_n2"};
constexpr std::string_view kMagneticKeys[] = {"igrf_coeffs"};
constexpr std::string_view kMpiKeys[] = {"ntask_lat", "ntask_lon"};
constexpr std::string_view kNudgeKeys[] = {
    "ncpre",       "ncfile",  "ncpost", "flds",  "lbc",   "f4d",
    "use_refdate", "refdate", "sponge", "delta", "power", "alpha"};
constexpr std::string_view kIonosphereKeys[] = {
    "colfac",  "opdiffcap",        "opdiffrate", "opdifflev",
    "opfloor", "oprate",           "oplev",      "oplatwidth",
    "et",      "electron_heating", "te_cap",     "ti_cap"};

HistorySpec ReadHistory(Parser* parser, const Json::Value& object,
                        bool with_fields) {
  HistorySpec history;
  const std::vector<ModelTime> starts = parser->TimeList(object, "start");
  const std::vector<ModelTime> stops = parser->TimeList(object, "stop");
  const std::vector<ModelTime> intervals =
      parser->TimeList(object, "interval");
  if (starts.size() != stops.size() || starts.size() != intervals.size() ||
      starts.empty()) {
    parser->Fail("start/stop/interval 的时间窗数量必须一致且至少一组");
    return history;
  }
  for (std::size_t i = 0; i < starts.size(); ++i) {
    history.series.push_back(
        HistoryWindow{starts[i], stops[i], intervals[i]});
  }
  history.output = parser->String(object, "output");
  history.max_histories = parser->Int(object, "max_histories");
  if (with_fields) {
    history.fields = parser->StringList(object, "fields");
  }
  return history;
}

std::string CheckSpan(ModelTime start, ModelTime stop, int step_seconds,
                      ModelTime interval, bool interval_must_divide) {
  if (step_seconds <= 0) {
    return "step_seconds 必须为正";
  }
  const std::int64_t span = stop - start;
  if (span <= 0) {
    return "结束时刻必须晚于开始时刻";
  }
  if (span % step_seconds != 0) {
    return "起止间隔的秒数必须能被 step_seconds 整除";
  }
  if (!interval_must_divide) {
    return {};
  }
  const std::int64_t interval_seconds = interval.Seconds();
  if (interval_seconds <= 0 || interval_seconds % step_seconds != 0) {
    return "secondary.interval 必须是 step_seconds 的正整数倍";
  }
  const std::int64_t nstep = span / step_seconds;
  const std::int64_t hist_steps = interval_seconds / step_seconds;
  if (nstep % hist_steps != 0) {
    return "次历史起止步数必须能被 interval 的步数整除";
  }
  return {};
}

// Multi-window validation (matching wrfhist/input.F:861-1075): each window is
// self-consistent and windows do not overlap (back-to-back is allowed).
// A window with interval 0 is closed (legacy single-window semantics); only start/stop are checked.
std::string CheckWindows(const std::vector<HistoryWindow>& series,
                         int step_seconds, bool interval_must_divide,
                         const char* name) {
  if (series.empty()) {
    return std::string(name) + ": 至少要有一组 start/stop/interval";
  }
  for (std::size_t i = 0; i < series.size(); ++i) {
    const std::string err =
        CheckSpan(series[i].start, series[i].stop, step_seconds,
                  series[i].interval, interval_must_divide);
    if (!err.empty()) {
      return std::string(name) + " 第 " + std::to_string(i + 1) + " 组: " + err;
    }
    // Fortran requires start/stop times to be integer multiples of step_seconds
    // (input.F:899-904/941-947); otherwise (nsecs-n0)/step in OnGrid misaligns.
    if (series[i].start.Seconds() % step_seconds != 0) {
      return std::string(name) + " 第 " + std::to_string(i + 1) +
             " 组的 start 必须是 step_seconds 的整数倍";
    }
    if (i > 0 && series[i].start.Seconds() < series[i - 1].stop.Seconds()) {
      return std::string(name) + " 第 " + std::to_string(i + 1) +
             " 组与上一组重叠（首尾相接允许）";
    }
  }
  return {};
}

}  // namespace

std::expected<Input, std::string> Input::Load(
    const std::filesystem::path& path) {
  std::ifstream stream(path);
  if (!stream) {
    return std::unexpected("无法打开 " + path.string());
  }
  Json::CharReaderBuilder builder;
  builder["rejectDupKeys"] = true;
  Json::Value root;
  std::string errors;
  if (!Json::parseFromStream(builder, stream, &root, &errors)) {
    return std::unexpected(errors);
  }
  if (!root.isObject()) {
    return std::unexpected("配置文件的根必须是对象");
  }

  Parser parser(std::move(root));
  parser.AllowOnly(parser.Root(), kRootKeys, "根");
  Input input;
  input.label = parser.String(parser.Root(), "label");
  parser.Numbers(parser.Root(), "tide", input.tide.size(), input.tide.data());
  parser.Numbers(parser.Root(), "tide2", input.tide2.size(),
                 input.tide2.data());
  if (parser.Root().isMember("tide3m3")) {
    parser.Numbers(parser.Root(), "tide3m3", input.tide3m3.size(),
                   input.tide3m3.data());
  }
  for (std::size_t i = 0; i < input.tide3m3.size(); ++i) {
    if (input.tide3m3[i] > 0.0) {
      return std::unexpected(
          "tide3m3 振幅必须为 0（Fortran input.F:521-523 遇到正值直接 shutdown）");
    }
  }
  // input.F:750-753: missing/<= 0 -> 0, otherwise -> 1 (0/1 toggle, not an amplitude).
  input.eddy_dif = 0;
  if (parser.Root().isMember("eddy_dif")) {
    input.eddy_dif = parser.Int(parser.Root(), "eddy_dif") > 0 ? 1 : 0;
  }
  // duff: use Duff et al. (2003) rate for N(2D)+O2 vs. constant (chemrates.F:261).
  // Defaults to .false. (input.F:326), matching Fortran.
  input.duff = false;
  if (parser.Root().isMember("duff")) {
    input.duff = parser.Bool(parser.Root(), "duff");
  }
  // hpss_path: HPSS archive directory (input.F:271, empty by default = no script generated).
  if (parser.Root().isMember("hpss_path")) {
    input.hpss_path = parser.String(parser.Root(), "hpss_path");
  }

  const Json::Value* calendar = parser.Object(parser.Root(), "calendar");
  if (calendar != nullptr) {
    parser.AllowOnly(*calendar, kCalendarKeys, "calendar");
    input.calendar.start_year = parser.Int(*calendar, "start_year");
    input.calendar.start_day = parser.Int(*calendar, "start_day");
    input.calendar.advance = parser.Int(*calendar, "advance");
  }

  const Json::Value* grid_json = parser.Object(parser.Root(), "grid");
  GridSpec spec;
  if (grid_json != nullptr) {
    parser.AllowOnly(*grid_json, kGridKeys, "grid");
    spec.dlat_deg = parser.Number(*grid_json, "dlat_deg");
    spec.dlon_deg = parser.Number(*grid_json, "dlon_deg");
    spec.dlev = parser.Number(*grid_json, "dlev");
    if (grid_json->isMember("zibot")) {
      spec.zibot = parser.Number(*grid_json, "zibot");
    }
    spec.zitop = parser.Number(*grid_json, "zitop");
    spec.nres_grid = parser.Int(*grid_json, "nres_grid");
    spec.glon1_deg = parser.Number(*grid_json, "glon1_deg");
  }

  const Json::Value* time = parser.Object(parser.Root(), "time");
  if (time != nullptr) {
    parser.AllowOnly(*time, kTimeKeys, "time");
    input.step_seconds = parser.Int(*time, "step_seconds");
    input.nstep_sub = parser.Int(*time, "nstep_sub");
  }

  const Json::Value* source = parser.Object(parser.Root(), "source");
  if (source != nullptr) {
    parser.AllowOnly(*source, kSourceKeys, "source");
    input.source.file = parser.String(*source, "file");
    input.source.start = parser.Time(*source, "start");
  }

  const Json::Value* primary = parser.Object(parser.Root(), "primary");
  if (primary != nullptr) {
    parser.AllowOnly(*primary, kPrimaryKeys, "primary");
    input.primary = ReadHistory(&parser, *primary, false);
  }
  const Json::Value* secondary = parser.Object(parser.Root(), "secondary");
  if (secondary != nullptr) {
    parser.AllowOnly(*secondary, kSecondaryKeys, "secondary");
    input.secondary = ReadHistory(&parser, *secondary, true);
    // sech_nbyte: Fortran input.F:1536-1541 defaults to 4; only 4 or 8 allowed.
    input.secondary.sech_nbyte = 4;
    if (secondary->isMember("sech_nbyte")) {
      input.secondary.sech_nbyte = parser.Int(*secondary, "sech_nbyte");
    }
    if (input.secondary.sech_nbyte != 4 &&
        input.secondary.sech_nbyte != 8) {
      return std::unexpected(
          "secondary.sech_nbyte 必须是 4 或 8（Fortran 只认这两个）");
    }
  }

  const Json::Value* boundary = parser.Object(parser.Root(), "boundary");
  if (boundary != nullptr) {
    parser.AllowOnly(*boundary, kBoundaryKeys, "boundary");
    const auto optional_path = [&](const char* key) {
      if (!boundary->isMember(key)) {
        return std::string();
      }
      return parser.String(*boundary, key);
    };
    input.boundary.saber_ncfile = optional_path("saber_ncfile");
    input.boundary.tidi_ncfile = optional_path("tidi_ncfile");
    input.boundary.ctmt_ncfile = optional_path("ctmt_ncfile");
    // Background lower-boundary data file (bgrd_data.F). Not mutually exclusive
    // with GSWM/SABER/TIDI/CTMT: it replaces the background, after which GSWM/Hough
    // are still added (only SABER/TIDI/CTMT skip the middle stage).
    input.boundary.bgrddata_ncfile = optional_path("bgrddata_ncfile");
    const bool climatology = !input.boundary.saber_ncfile.empty() ||
                             !input.boundary.tidi_ncfile.empty() ||
                             !input.boundary.ctmt_ncfile.empty();
    // The four GSWM files are each independently optional (matching Fortran's
    // per-file len_trim > 0 checks): missing mi components use analytical Hough
    // tides; missing nm components are simply skipped.
    const auto gswm_path = [&](const char* key) {
      if (!boundary->isMember(key)) {
        return std::string();
      }
      return parser.String(*boundary, key);
    };
    input.boundary.gswm_mi_di = gswm_path("gswm_mi_di");
    input.boundary.gswm_mi_sdi = gswm_path("gswm_mi_sdi");
    input.boundary.gswm_nm_di = gswm_path("gswm_nm_di");
    input.boundary.gswm_nm_sdi = gswm_path("gswm_nm_sdi");
    const bool any_gswm = !input.boundary.gswm_mi_di.empty() ||
                          !input.boundary.gswm_mi_sdi.empty() ||
                          !input.boundary.gswm_nm_di.empty() ||
                          !input.boundary.gswm_nm_sdi.empty();
    const bool saber_or_tidi = !input.boundary.saber_ncfile.empty() ||
                               !input.boundary.tidi_ncfile.empty();
    if ((any_gswm && climatology) ||
        (!input.boundary.ctmt_ncfile.empty() && saber_or_tidi)) {
      parser.Fail("SABER/TIDI、CTMT、GSWM 互相排斥");
    }
    if (!input.boundary.ctmt_ncfile.empty() && spec.dlat_deg == 5.0) {
      parser.Fail("CTMT 只用于 2.5° 网格");
    }
  }

  const Json::Value* forcing = parser.Object(parser.Root(), "forcing");
  if (forcing != nullptr) {
    parser.AllowOnly(*forcing, kForcingKeys, "forcing");
    input.forcing.potential_model = parser.String(*forcing, "potential_model");
    std::string potential_name = input.forcing.potential_model;
    for (char& ch : potential_name) {
      ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    }
    if (forcing->isMember("amienh")) {
      input.forcing.amienh = parser.String(*forcing, "amienh");
    }
    if (forcing->isMember("amiesh")) {
      input.forcing.amiesh = parser.String(*forcing, "amiesh");
    }
    if (forcing->isMember("amie_ibkg")) {
      input.forcing.amie_ibkg = parser.Int(*forcing, "amie_ibkg");
    }
    if (!input.forcing.amienh.empty() || !input.forcing.amiesh.empty()) {
      input.forcing.potential_model = "AMIE";
      potential_name = "AMIE";
    }
    const bool weimer01 = potential_name == "WEIMER01";
    const bool weimer_prefix = potential_name.rfind("WEIMER", 0) == 0;
    if (forcing->isMember("power")) {
      input.forcing.power = parser.Number(*forcing, "power");
      input.forcing.power_set = true;
    }
    if (forcing->isMember("gpi_ncfile")) {
      input.forcing.gpi_ncfile = parser.String(*forcing, "gpi_ncfile");
    }
    const bool gpi = !input.forcing.gpi_ncfile.empty();
    if (forcing->isMember("ctpoten")) {
      if (weimer01) {
        parser.Fail("WEIMER01 不能写 ctpoten");
      }
      input.forcing.ctpoten = parser.Number(*forcing, "ctpoten");
      input.forcing.ctpoten_set = true;
    } else if (!gpi && !weimer01 && !forcing->isMember("ctpoten_time") &&
               !forcing->isMember("kp") && !forcing->isMember("kp_time")) {
      input.forcing.ctpoten = parser.Number(*forcing, "ctpoten");
    }
    if (forcing->isMember("f107")) {
      input.forcing.f107 = parser.Number(*forcing, "f107");
      input.forcing.f107_set = true;
    } else if (!gpi && !forcing->isMember("f107_time")) {
      input.forcing.f107 = parser.Number(*forcing, "f107");
    }
    if (forcing->isMember("f107a")) {
      input.forcing.f107a = parser.Number(*forcing, "f107a");
      input.forcing.f107a_set = true;
    } else if (!gpi && !forcing->isMember("f107a_time")) {
      input.forcing.f107a = parser.Number(*forcing, "f107a");
    }
    input.forcing.he_coefs = parser.String(*forcing, "he_coefs");
    if (forcing->isMember("bx_imf")) {
      input.forcing.bx_imf = parser.Number(*forcing, "bx_imf");
      input.forcing.bx_imf_set = true;
    }
    if (forcing->isMember("by_imf")) {
      input.forcing.by_imf = parser.Number(*forcing, "by_imf");
      input.forcing.by_imf_set = true;
    }
    if (forcing->isMember("bz_imf")) {
      input.forcing.bz_imf = parser.Number(*forcing, "bz_imf");
      input.forcing.bz_imf_set = true;
    }
    if (forcing->isMember("swvel")) {
      input.forcing.swvel = parser.Number(*forcing, "swvel");
      input.forcing.swvel_set = true;
    }
    if (forcing->isMember("swden")) {
      input.forcing.swden = parser.Number(*forcing, "swden");
      input.forcing.swden_set = true;
    }
    if (forcing->isMember("wei05sc")) {
      input.forcing.wei05sc = parser.String(*forcing, "wei05sc");
    }
    if (forcing->isMember("imf_ncfile")) {
      input.forcing.imf_ncfile = parser.String(*forcing, "imf_ncfile");
    }
    if (forcing->isMember("see_ncfile")) {
      input.forcing.see_ncfile = parser.String(*forcing, "see_ncfile");
    }
    if (forcing->isMember("joulefac")) {
      input.forcing.joulefac = parser.Number(*forcing, "joulefac");
    }
    if (forcing->isMember("indices_interp")) {
      input.forcing.indices_interp = parser.Bool(*forcing, "indices_interp");
    }
    if (forcing->isMember("kp")) {
      if (weimer_prefix) {
        parser.Fail("WEIMER 不能同时给 kp");
      }
      input.forcing.kp = parser.Number(*forcing, "kp");
      input.forcing.kp_set = true;
    }
    input.forcing.bx_imf_time = parser.IndexSeries(*forcing, "bx_imf_time");
    input.forcing.by_imf_time = parser.IndexSeries(*forcing, "by_imf_time");
    input.forcing.bz_imf_time = parser.IndexSeries(*forcing, "bz_imf_time");
    input.forcing.swvel_time = parser.IndexSeries(*forcing, "swvel_time");
    input.forcing.swden_time = parser.IndexSeries(*forcing, "swden_time");
    input.forcing.power_time = parser.IndexSeries(*forcing, "power_time");
    input.forcing.ctpoten_time = parser.IndexSeries(*forcing, "ctpoten_time");
    input.forcing.kp_time = parser.IndexSeries(*forcing, "kp_time");
    input.forcing.f107_time = parser.IndexSeries(*forcing, "f107_time");
    input.forcing.f107a_time = parser.IndexSeries(*forcing, "f107a_time");
    if (forcing->isMember("al")) {
      input.forcing.al = parser.Number(*forcing, "al");
      input.forcing.al_set = true;
    }
    input.forcing.al_time = parser.IndexSeries(*forcing, "al_time");
  }

  if (!parser.Failed() && parser.Root().isMember("physics")) {
    const Json::Value* physics = parser.Object(parser.Root(), "physics");
    if (physics != nullptr) {
      parser.AllowOnly(*physics, kPhysicsKeys, "physics");
      input.physics.dynamo = parser.Bool(*physics, "dynamo");
      input.physics.aurora = parser.Bool(*physics, "aurora");
      input.physics.calc_helium = parser.Bool(*physics, "calc_helium");
      input.physics.current_pg = parser.Bool(*physics, "current_pg");
      input.physics.current_kq = parser.Bool(*physics, "current_kq");
      if (physics->isMember("eclipse")) {
        input.physics.eclipse = parser.Bool(*physics, "eclipse");
      }
      if (physics->isMember("eclipse_list")) {
        input.physics.eclipse_list = parser.String(*physics, "eclipse_list");
      }
      if (physics->isMember("saps")) {
        input.physics.saps = parser.Bool(*physics, "saps");
      }
      if (physics->isMember("subaur_data")) {
        input.physics.subaur_data = parser.String(*physics, "subaur_data");
      }
      if (physics->isMember("add_sproton")) {
        input.physics.add_sproton = parser.Bool(*physics, "add_sproton");
      }
      if (physics->isMember("add_helectron")) {
        input.physics.add_helectron = parser.Bool(*physics, "add_helectron");
      }
      if (physics->isMember("use_cion")) {
        input.physics.use_cion = parser.Bool(*physics, "use_cion");
      }
      if (physics->isMember("gamera")) {
        input.physics.gamera = parser.Bool(*physics, "gamera");
      }
      if (physics->isMember("gamera_ncfile")) {
        input.physics.gamera_ncfile = parser.String(*physics, "gamera_ncfile");
      }
      if (physics->isMember("oneway")) {
        input.physics.oneway = parser.Bool(*physics, "oneway");
      }
      if (physics->isMember("mixfile")) {
        input.physics.mixfile = parser.String(*physics, "mixfile");
      }
      if (physics->isMember("enforce_n2")) {
        input.physics.enforce_n2 = parser.Bool(*physics, "enforce_n2");
      }
    }
  }

  if (!parser.Failed() && parser.Root().isMember("magnetic")) {
    const Json::Value* magnetic = parser.Object(parser.Root(), "magnetic");
    if (magnetic != nullptr) {
      parser.AllowOnly(*magnetic, kMagneticKeys, "magnetic");
      MagneticSpec spec_magnetic;
      spec_magnetic.igrf_coeffs = parser.String(*magnetic, "igrf_coeffs");
      input.magnetic = spec_magnetic;
    }
  }

  if (!parser.Failed() && parser.Root().isMember("mpi")) {
    const Json::Value* mpi = parser.Object(parser.Root(), "mpi");
    if (mpi != nullptr) {
      parser.AllowOnly(*mpi, kMpiKeys, "mpi");
      MpiSpec spec_mpi;
      spec_mpi.ntask_lat = parser.Int(*mpi, "ntask_lat");
      spec_mpi.ntask_lon = parser.Int(*mpi, "ntask_lon");
      input.mpi = spec_mpi;
    }
  }

  if (!parser.Failed() && parser.Root().isMember("ionosphere")) {
    const Json::Value* iono = parser.Object(parser.Root(), "ionosphere");
    if (iono != nullptr) {
      parser.AllowOnly(*iono, kIonosphereKeys, "ionosphere");
      // Each key is optional: Fortran defaults each individually (mostly off), so
      // setting one does not zero out the others.
      if (iono->isMember("colfac")) {
        input.ionosphere.colfac = parser.Number(*iono, "colfac");
      }
      if (iono->isMember("opdiffcap")) {
        input.ionosphere.opdiffcap = parser.Number(*iono, "opdiffcap");
      }
      if (iono->isMember("opdiffrate")) {
        input.ionosphere.opdiffrate = parser.Number(*iono, "opdiffrate");
      }
      if (iono->isMember("opdifflev")) {
        input.ionosphere.opdifflev = parser.Number(*iono, "opdifflev");
      }
      if (iono->isMember("opfloor")) {
        input.ionosphere.opfloor = parser.Number(*iono, "opfloor");
      }
      if (iono->isMember("oprate")) {
        input.ionosphere.oprate = parser.Number(*iono, "oprate");
      }
      if (iono->isMember("oplev")) {
        input.ionosphere.oplev = parser.Number(*iono, "oplev");
      }
      if (iono->isMember("oplatwidth")) {
        input.ionosphere.oplatwidth = parser.Number(*iono, "oplatwidth");
      }
      if (iono->isMember("et")) {
        input.ionosphere.et = parser.Bool(*iono, "et");
      }
      if (iono->isMember("electron_heating")) {
        input.ionosphere.electron_heating =
            parser.Int(*iono, "electron_heating");
      }
      if (iono->isMember("te_cap")) {
        input.ionosphere.te_cap = parser.Number(*iono, "te_cap");
      }
      if (iono->isMember("ti_cap")) {
        input.ionosphere.ti_cap = parser.Number(*iono, "ti_cap");
      }
    }
  }

  if (!parser.Failed() && parser.Root().isMember("nudge")) {
    const Json::Value* nudge = parser.Object(parser.Root(), "nudge");
    if (nudge != nullptr) {
      parser.AllowOnly(*nudge, kNudgeKeys, "nudge");
      NudgeSpec spec_nudge;
      if (nudge->isMember("ncpre"))
        spec_nudge.prefix = parser.String(*nudge, "ncpre");
      if (nudge->isMember("ncpost")) {
        spec_nudge.postfix = parser.String(*nudge, "ncpost");
      }
      const std::vector<std::string> files =
          parser.StringList(*nudge, "ncfile");
      const std::vector<std::string> names = parser.StringList(*nudge, "flds");
      spec_nudge.fields.resize(names.size());
      for (std::size_t i = 0; i < names.size(); ++i) {
        spec_nudge.fields[i].name = names[i];
      }
      for (const std::string& file : files) {
        spec_nudge.files.push_back(spec_nudge.prefix + file +
                                   spec_nudge.postfix);
      }
      auto flags = [&](const char* key, bool NudgeFieldSpec::* member) {
        if (!nudge->isMember(key)) return;
        const Json::Value& value = (*nudge)[key];
        if (!value.isArray() || value.size() != names.size()) {
          parser.Fail(std::string(key) + " 的长度必须和 flds 一样");
          return;
        }
        for (std::size_t i = 0; i < names.size(); ++i) {
          if (!value[static_cast<int>(i)].isBool()) {
            parser.Fail(std::string(key) + " 必须是逻辑数组");
            return;
          }
          spec_nudge.fields[i].*member = value[static_cast<int>(i)].asBool();
        }
      };
      flags("lbc", &NudgeFieldSpec::lbc);
      flags("f4d", &NudgeFieldSpec::volume);
      if (nudge->isMember("use_refdate")) {
        spec_nudge.use_refdate = parser.Bool(*nudge, "use_refdate");
      }
      if (nudge->isMember("refdate")) {
        const Json::Value& value = (*nudge)["refdate"];
        if (!value.isArray() || value.size() != 2 || !value[0].isNumeric() ||
            !value[1].isNumeric()) {
          parser.Fail("refdate 必须是 [年, 年积日]");
        } else {
          spec_nudge.ref_year = value[0].asInt();
          spec_nudge.ref_doy = value[1].asInt();
        }
      }
      auto pair = [&](const char* key, double* first, double* second) {
        if (!nudge->isMember(key)) return;
        const Json::Value& value = (*nudge)[key];
        if (!value.isArray() || value.size() != 2 || !value[0].isNumeric() ||
            !value[1].isNumeric()) {
          parser.Fail(std::string(key) + " 必须是两个数");
          return;
        }
        *first = value[0].asDouble();
        *second = value[1].asDouble();
      };
      pair("sponge", &spec_nudge.sponge_deg, &spec_nudge.sponge_lev);
      pair("delta", &spec_nudge.delta_deg, &spec_nudge.delta_lev);
      pair("power", &spec_nudge.power_h, &spec_nudge.power_v);
      if (nudge->isMember("alpha"))
        spec_nudge.alpha = parser.Number(*nudge, "alpha");
      input.nudge = spec_nudge;
    }
  }

  if (parser.Failed()) {
    return std::unexpected(parser.Error());
  }
  // input.F:485-520: omitted -> all zeros; if present, must have 10/2 numbers
  // (enforced by parser.Numbers); negative amplitudes tide(1:5)/tide2(1) are rejected —
  // note zero is allowed (source checks `< 0.`, not `<= 0.`, though its error message says > 0).
  for (int i = 0; i < 5; ++i) {
    if (input.tide[static_cast<std::size_t>(i)] < 0.0) {
      return std::unexpected("tide: amplitudes tide(1:5) must be >= 0");
    }
  }
  if (input.tide2[0] < 0.0) {
    return std::unexpected("tide2: amplitude tide2(1) must be >= 0");
  }
  if (input.nstep_sub <= 0) {
    return std::unexpected("nstep_sub 必须为正");
  }
  // colfac is a multiplier in the collision-frequency formula (conductivity.F:88,
  // oplus.F:369-371): <= 0 would zero or flip the O+-O resonant collision term.
  // Fortran omits this check, but no valid config wants it. Remaining ionosphere
  // keys are guarded by oplus.F's own switch conditions rather than range checks here
  // (those cap/floor branches require multiple keys to be nonzero simultaneously).
  if (input.ionosphere.colfac <= 0.0) {
    return std::unexpected("ionosphere: colfac 必须为正");
  }
  // input.F:684-695 requires electron_heating in {4, 6}; anything else triggers shutdown.
  if (input.ionosphere.electron_heating != 4 &&
      input.ionosphere.electron_heating != 6) {
    return std::unexpected("ionosphere: electron_heating 只能取 4 或 6");
  }
  if (input.primary.max_histories <= 0 || input.secondary.max_histories <= 0) {
    return std::unexpected("max_histories 必须为正");
  }

  const std::string primary_error =
      CheckWindows(input.primary.series, input.step_seconds, false, "primary");
  if (!primary_error.empty()) {
    return std::unexpected(primary_error);
  }
  const std::string secondary_error = CheckWindows(
      input.secondary.series, input.step_seconds, true, "secondary");
  if (!secondary_error.empty()) {
    return std::unexpected(secondary_error);
  }
  // Total step count spans all windows (including gaps between windows; model time advances without writing).
  input.nstep = (input.primary.series.back().stop -
                 input.primary.series.front().start) /
                input.step_seconds;

  std::expected<Grid, std::string> grid = Grid::FromSpec(spec);
  if (!grid) {
    return std::unexpected(grid.error());
  }
  const std::optional<int> recommended = RecommendedStepSeconds(spec.dlat_deg);
  if (recommended && *recommended != input.step_seconds) {
    input.warnings.push_back(
        "step_seconds 为 " + std::to_string(input.step_seconds) +
        "，该水平分辨率的推荐值是 " + std::to_string(*recommended));
  }
  input.grid = std::move(*grid);
  return input;
}

}  // namespace tiegcm
