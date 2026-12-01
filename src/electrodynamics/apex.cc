#include "apex.h"

#include <utility>

#include "apex_math.h"

namespace tiegcm {

struct ApexCppBackend::State {
  bool use_apex_builtin = false;
  std::optional<IgrfTable> igrf;
  std::string note;
  ApexTables tables;
  ApexDipoleGeometry dipole;
  double vp = 0.0;
  DipolePole pole;  // Setup 日期算好的偶极（Pole/Sunloc 复用，与 Fortran
                    // 后端「注入后 cofrm 不看日期」一致）
  bool setup_done = false;

  // Fortran 后端的懒加载逻辑：显式表 > pin 默认。失败时给调用方记 note。
  std::expected<const IgrfTable*, std::string> Table() {
    if (!igrf) {
      auto pinned = IgrfTable::Load(DefaultIgrfCoeffsPath());
      if (!pinned) return std::unexpected(pinned.error());
      igrf = std::move(*pinned);
    }
    return &*igrf;
  }
};

ApexCppBackend::ApexCppBackend() : state_(std::make_unique<State>()) {}
ApexCppBackend::~ApexCppBackend() = default;

void ApexCppBackend::UseIgrfTable(IgrfTable table) {
  state_->use_apex_builtin = false;
  state_->igrf = std::move(table);
  state_->note.clear();
}

std::expected<std::string, std::string> ApexCppBackend::UseIgrfFile(
    const std::filesystem::path& file) {
  auto table = IgrfTable::Load(file);
  if (!table) {
    return std::unexpected(table.error());
  }
  const std::string generation = table->generation();
  UseIgrfTable(std::move(*table));
  return generation;
}

void ApexCppBackend::UseApexBuiltinTable() {
  state_->use_apex_builtin = true;
  state_->note.clear();
}

const std::string& ApexCppBackend::note() const { return state_->note; }

int ApexCppBackend::Setup(double date, std::span<const double> gplat_deg,
                          std::span<const double> gplon_deg,
                          std::span<const double> gpalt_km) {
  if (state_->use_apex_builtin) {
    state_->note = "C++ 后端不支持 apex.F90 写死表（只支持文件/pin 系数表）";
    return -1;
  }
  auto table = state_->Table();
  if (!table) {
    state_->note = table.error();
    return -1;
  }
  auto coefficients = ApexCoefficients(**table, date);
  if (!coefficients) {
    state_->note = coefficients.error();
    return -1;
  }
  state_->note = std::move(coefficients->note);
  const DipolePole pole = DipolePoleFromGb(
      coefficients->gb[1], coefficients->gb[2], coefficients->gb[3]);
  state_->pole = pole;
  state_->dipole = MakeDipoleGeometry(pole);
  state_->vp = pole.vp;
  std::vector<double> gplat(gplat_deg.begin(), gplat_deg.end());
  std::vector<double> gplon(gplon_deg.begin(), gplon_deg.end());
  std::vector<double> gpalt(gpalt_km.begin(), gpalt_km.end());
  auto tables =
      BuildApexTables(coefficients->gb, coefficients->gv, state_->dipole,
                      state_->vp, gplat, gplon, gpalt);
  if (!tables) {
    state_->note = tables.error();
    return -1;
  }
  state_->tables = std::move(*tables);
  state_->setup_done = true;
  return 0;
}

ApexPoint ApexCppBackend::Mall(double glat_deg, double glon_deg, double alt_km,
                               double hr_km, int* ier) {
  auto result = ApexMall(state_->tables, state_->dipole, state_->vp, glat_deg,
                         glon_deg, alt_km, hr_km);
  if (!result) {
    // 生产走不到（gradlpv 的 clm>1 即 STOP）：填 xmiss + ier=-1 硬错。
    ApexPoint p;
    p.bmag = kApexMissing;
    p.b = {kApexMissing, kApexMissing, kApexMissing};
    p.si = kApexMissing;
    p.sim = kApexMissing;
    p.alon = kApexMissing;
    p.xlatm = kApexMissing;
    p.xlatqd = kApexMissing;
    p.d = kApexMissing;
    p.be3 = kApexMissing;
    p.f = kApexMissing;
    p.d1 = {kApexMissing, kApexMissing, kApexMissing};
    p.d2 = {kApexMissing, kApexMissing, kApexMissing};
    p.e1 = {kApexMissing, kApexMissing, kApexMissing};
    p.e2 = {kApexMissing, kApexMissing, kApexMissing};
    p.f1 = {kApexMissing, kApexMissing};
    p.f2 = {kApexMissing, kApexMissing};
    if (ier != nullptr) *ier = -1;
    return p;
  }
  if (ier != nullptr) *ier = result->ier;
  return result->point;
}

GeoPoint ApexCppBackend::Q2g(double qdlat_deg, double qdlon_deg,
                             double alt_km) {
  auto g = QuasiDipoleToGeo(state_->tables, state_->dipole, qdlat_deg,
                            qdlon_deg, alt_km);
  if (!g) return GeoPoint{0.0, 0.0, 1};
  return *g;
}

DipolePole ApexCppBackend::Pole(double date) {
  // 与 Fortran 后端一致：Setup 之后复用注入系数（cofrm 不看日期）；
  // Setup 前才按请求日期现算。
  if (state_->setup_done && !state_->use_apex_builtin) return state_->pole;
  if (state_->use_apex_builtin) return DipolePole{};
  auto table = state_->Table();
  if (!table) return DipolePole{};
  auto coefficients = ApexCoefficients(**table, date);
  if (!coefficients) return DipolePole{};
  return DipolePoleFromGb(coefficients->gb[1], coefficients->gb[2],
                          coefficients->gb[3]);
}

SunLocation ApexCppBackend::Sunloc(int year, int day, double secs) {
  SunLocation sun;
  const int ih = static_cast<int>(secs / 3600.0);
  const int im = static_cast<int>((secs - ih * 3600.0) / 60.0);
  const double se = secs - ih * 3600.0 - im * 60.0;
  auto sub = SubsolarPointAt(year, day, ih, im, se);
  if (!sub) return sun;
  sun.subsol_lat_deg = sub->lat_deg;
  sun.subsol_lon_deg = sub->lon_deg;
  // Fortran 对拍（magfield.F:sunloc_apex）：太阳偶极经度每次按世界时公式
  // date = year + day/365 + ih/24/365 + im/1440/365 + se/86400/365 现算偶极，
  // 不复用 apxparm（/366）的几何缓存。Setup 缓存只管几何（Pole），不管太阳
  // 经度；复用它会差 2.5e-05°（2026-10-28 实测），经 AMIE 的 MLT 旋转放大到
  // TIEPOT 7e-4（相对 1.5e-7）， dynamo/aurora 的 sunlon 同理。
  // 内置表与文件表同日期逐位一致（test_apex 临时验证），现算即逐位对齐。
  if (state_->use_apex_builtin) {
    return sun;
  }
  const double date = year + day / 365.0 + ih / 24.0 / 365.0 +
                      im / 60.0 / 24.0 / 365.0 +
                      se / 60.0 / 60.0 / 24.0 / 365.0;
  auto table = state_->Table();
  if (!table) return sun;
  auto coefficients = ApexCoefficients(**table, date);
  if (!coefficients) return sun;
  const DipolePole pole = DipolePoleFromGb(
      coefficients->gb[1], coefficients->gb[2], coefficients->gb[3]);
  sun.dipole_lon_deg =
      SoloGmlon(sub->lat_deg, sub->lon_deg, pole.colat, pole.elon);
  return sun;
}

}  // namespace tiegcm
