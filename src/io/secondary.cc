#include "secondary.h"

#include <mpi.h>
#include <netcdf.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <vector>

#include "local_comm.h"

namespace tiegcm {
namespace {

// slab 精度分派（sech_nbyte=4/8）：float 走 *_float + MPI_FLOAT，double 走
// *_double + MPI_DOUBLE。Fortran 写侧恒用 nf_put_vara_double，量化发生在库里
// （nchist.F wrfsech），所以 double 管线必须全程不经过 float。
inline MPI_Datatype MpiReal(const float*) { return MPI_FLOAT; }
inline MPI_Datatype MpiReal(const double*) { return MPI_DOUBLE; }

inline int PutVara(int ncid, int var_id, const size_t* start,
                   const size_t* count, const float* data) {
  return nc_put_vara_float(ncid, var_id, start, count, data);
}
inline int PutVara(int ncid, int var_id, const size_t* start,
                   const size_t* count, const double* data) {
  return nc_put_vara_double(ncid, var_id, start, count, data);
}

enum class Axis { kLev, kIlev, kNone, kMag2d, kImlev, kMlev };

enum class Kind {
  kPrognostic,    // State 里带时间维的预报量（Fortran 从 foutput 直写）
  kVolume,        // State 里没有时间维的三维量
  kZg,            // SecondarySources::zg
  kVerticalWind,  // diags.F:1169 mkdiag_WN 现算
  kTec,           // diags.F:457 mkdiag_TEC 现算
  kWorkspace,     // 工作区里的三维诊断，回显帧不定义
  kSurface,       // 二维面（BX/BY/BZ/BMAG）
  kOn2,           // diags.F:1211 O/N2
  kZgMid,         // diags.F:1330 界面几何高度插到中点
  kHmf2,
  kNmf2,
  kFof2,
  kQjouleInteg,  // diags.F:1257
  kPhim2d,       // pdynamo.F:260，磁网格二维电位
  kEd1,          // pdynamo.F:2517，imlev 上的东向电场，顶层 spval
  kEd2,
  kJqr,  // current.F90 noso_crrt，磁网格二维
  kJe1,  // je13d，mlev；顶上 nmlev_diff 层是 spval
  kJe2,
  kKqphi,  // kqphi2d
  kKqlam,
  kZmag,        // pdynamo.F:698，钳过 h0 的磁位势高度，千米，imlev 顶层 spval
  kAmieMag,     // getamie 的磁网格二维（TIEPOT/TIEEKV/TIEEFX），nmlonp1×nmlat
  kAmieGeo,     // getamie 的地理二维（POTG/EKVG/EFXG），nlonp1×(nlat+2)，取行+1
  kNoProducer,  // 登记了名字，这一步还没有可写的场
};

struct Entry {
  std::string_view name;
  std::string_view long_name;
  std::string_view units;
  Axis axis;
  Kind kind;
  const Field<4> State::* prognostic = nullptr;
  const Field<3> State::* volume = nullptr;
  const Field<3>* SecondarySources::* workspace = nullptr;
  const Surface* SecondarySources::* surface = nullptr;
  double scale = 1;
  // mkdiag 只交到 lev1-1 时，文件顶层是 addfld 缓冲里的 spval。
  bool top_missing = false;
  // 要等物理步跑过才 associated。
  bool needs_step = false;
  // AMIE 位形的诊断（dyndiag，Fortran 的 iamie>0 门）：只有 amie active 算过
  // 才有。放末尾 + 缺省，旧初始化不用改（positional 聚合最怕尾部加字段）。
  bool needs_dyndiag = false;
  // getamie 的二维向量（TIEPOT 那 6 个）：与 workspace 同模式的成员指针，
  // kAmieMag/kAmieGeo 按它取数（磁网格无偏移，地理取行+1，见 SlabFor）。
  // 同样放末尾 + 缺省。
  const std::vector<double>* SecondarySources::* amie_flat = nullptr;
};

// 属性取自参考次历史文件自己带着的那一份（与 diags.F 的注册表一致），不是从命名推的。
constexpr Entry kEntries[] = {
    {"TN", "NEUTRAL TEMPERATURE", "K", Axis::kLev, Kind::kPrognostic,
     &State::tn},
    {"UN", "NEUTRAL ZONAL WIND (+EAST)", "cm/s", Axis::kLev, Kind::kPrognostic,
     &State::un},
    {"VN", "NEUTRAL MERIDIONAL WIND (+NORTH)", "cm/s", Axis::kLev,
     Kind::kPrognostic, &State::vn},
    {"WN", "WN: Neutral Vertical Wind (plus up)", "cm/s", Axis::kIlev,
     Kind::kVerticalWind, nullptr},
    {"O2", "MOLECULAR OXYGEN", "mmr", Axis::kLev, Kind::kPrognostic,
     &State::o2},
    {"O1", "ATOMIC OXYGEN", "mmr", Axis::kLev, Kind::kPrognostic, &State::o1},
    {"N2", "N2: Molecular Nitrogen", "mmr", Axis::kLev, Kind::kVolume, nullptr,
     &State::n2},
    // oplus.F:1181-1184 的 addfld。Fe/Fn 没有时间维，lev0:lev1。
    {"PARDRAG_U", "PARDRAG_U", "", Axis::kLev, Kind::kVolume, nullptr,
     &State::fe},
    {"PARDRAG_V", "PARDRAG_V", "", Axis::kLev, Kind::kVolume, nullptr,
     &State::fn},
    {"NO", "NITRIC OXIDE", "mmr", Axis::kLev, Kind::kPrognostic, &State::no},
    {"N4S", "N4S", "mmr", Axis::kLev, Kind::kPrognostic, &State::n4s},
    {"HE", "HELIUM", "mmr", Axis::kLev, Kind::kPrognostic, &State::he},
    {"NE", "ELECTRON DENSITY", "cm-3", Axis::kIlev, Kind::kPrognostic,
     &State::ne},
    {"TE", "ELECTRON TEMPERATURE", "K", Axis::kLev, Kind::kPrognostic,
     &State::te},
    {"TI", "ION TEMPERATURE", "K", Axis::kLev, Kind::kPrognostic, &State::ti},
    {"TEC", "TEC: Total Electron Content", "1/cm2", Axis::kNone, Kind::kTec,
     nullptr},
    {"OP", "O+ ION", "cm-3", Axis::kLev, Kind::kPrognostic, &State::op},
    {"POTEN", "ELECTRIC POTENTIAL", "volts", Axis::kIlev, Kind::kPrognostic,
     &State::poten},
    {"Z", "GEOPOTENTIAL HEIGHT", "cm", Axis::kIlev, Kind::kPrognostic,
     &State::z},
    // f4d 预报量在次历史的直写（fields.F）：N2D/AR/O2P 中点，OMEGA 是 interfaces
    // 的 w（fields.F:335-351，单位 s-1）。State 里四者都有时间维。
    {"N2D", "N2D", "mmr", Axis::kLev, Kind::kPrognostic, &State::n2d},
    {"AR", "ARGON (AR)", "MMR", Axis::kLev, Kind::kPrognostic, &State::ar},
    {"O2P", "O2+ ION", "cm-3", Axis::kLev, Kind::kPrognostic, &State::o2p},
    {"OMEGA", "VERTICAL MOTION", "s-1", Axis::kIlev, Kind::kPrognostic,
     &State::omega},
    {"ZG", "Geometric Height ZG", "cm", Axis::kIlev, Kind::kZg, nullptr},
    // 六个强制名之一，只有 pdynamo 写它（pdynamo.F:693-700）：钳过 h0 的磁位势
    // 高度，单位 km。dynamo=0 时指针空着，def_fsech 不定义这个变量。
    {"ZMAG", "ZMAG from pdynamo", "km", Axis::kImlev, Kind::kZmag, nullptr,
     nullptr, nullptr, nullptr, 1, true, true},
    {"CO2_COOL", "CO2 Cooling", "erg/g/s", Axis::kLev, Kind::kWorkspace,
     nullptr, nullptr, &SecondarySources::co2_cool, nullptr, 1, false, true},
    {"NO_COOL", "NO Cooling", "erg/g/s", Axis::kLev, Kind::kWorkspace, nullptr,
     nullptr, &SecondarySources::no_cool, nullptr, 1, false, true},
    {"DEN", "Total Density", "g/cm3", Axis::kIlev, Kind::kWorkspace, nullptr,
     nullptr, &SecondarySources::den, nullptr, 1, false, true},
    {"HEATING", "Total Heating", "erg/g/s", Axis::kLev, Kind::kWorkspace,
     nullptr, nullptr, &SecondarySources::heating, nullptr, 1, true, true},
    {"HMF2", "HMF2: Height of the F2 Layer", "km", Axis::kNone, Kind::kHmf2},
    {"NMF2", "NMF2: Peak Density of the F2 Layer", "1/cm3", Axis::kNone,
     Kind::kNmf2},
    {"FOF2", "FOF2: Critical Frequency of the F2 Layer", "MHz", Axis::kNone,
     Kind::kFof2},
    {"LAMDA_HAL", "LAMDA_HAL: Hall Ion Drag Coefficient", "1/s", Axis::kLev,
     Kind::kVolume, nullptr, &State::lam2, nullptr, nullptr, 1, true, true},
    {"LAMDA_PED", "LAMDA_PED: Pedersen Ion Drag Coefficient", "1/s", Axis::kLev,
     Kind::kVolume, nullptr, &State::lam1, nullptr, nullptr, 1, true, true},
    {"MU_M", "MU_M: Molecular Viscosity Coefficient", "g/cm/s", Axis::kLev,
     Kind::kWorkspace, nullptr, nullptr, &SecondarySources::km, nullptr, 1,
     false, true},
    {"QJOULE", "QJOULE: Joule Heating", "erg/g/s", Axis::kLev, Kind::kWorkspace,
     nullptr, nullptr, &SecondarySources::qji_tn, nullptr, 1, true, true},
    // dyndiag（AMIE 位形才算；PEDERSEN/HALL 在原文里就注释掉了，不算）。
    // addfld 传的是空 long_name/units，文件里就没有这两个属性。
    {"SIGMA1", "", "", Axis::kLev, Kind::kVolume, nullptr, &State::ped,
     nullptr, nullptr, 1, true, true, true},
    {"SIGMA2", "", "", Axis::kLev, Kind::kVolume, nullptr, &State::hall,
     nullptr, nullptr, 1, true, true, true},
    {"QAMIE1", "", "", Axis::kLev, Kind::kWorkspace, nullptr, nullptr,
     &SecondarySources::qamie_sec, nullptr, 1, false, true, true},
    {"QWIND1", "", "", Axis::kLev, Kind::kWorkspace, nullptr, nullptr,
     &SecondarySources::qwind_sec, nullptr, 1, false, true, true},
    // amieoutput 的 10 个次历史名（DEN_TEC 除外：Fortran 写从未赋值的 tec_sec，
    // 不复现）。addfld 传空 long_name/units，文件里没有这两个属性；与上面
    // 四个名同门（needs_dyndiag），回显帧不定义（needs_step）。
    {"PEDERSEN", "", "", Axis::kLev, Kind::kWorkspace, nullptr, nullptr,
     &SecondarySources::ped_sec, nullptr, 1, false, true, true},
    {"HALL", "", "", Axis::kLev, Kind::kWorkspace, nullptr, nullptr,
     &SecondarySources::hall_sec, nullptr, 1, false, true, true},
    {"QWIND", "", "", Axis::kLev, Kind::kWorkspace, nullptr, nullptr,
     &SecondarySources::qwind_sec, nullptr, 1, false, true, true},
    {"QAMIE", "", "", Axis::kLev, Kind::kWorkspace, nullptr, nullptr,
     &SecondarySources::qamie_sec, nullptr, 1, false, true, true},
    {"FWIND", "", "", Axis::kLev, Kind::kWorkspace, nullptr, nullptr,
     &SecondarySources::fwind_sec, nullptr, 1, false, true, true},
    {"FAMIE", "", "", Axis::kLev, Kind::kWorkspace, nullptr, nullptr,
     &SecondarySources::famie_sec, nullptr, 1, false, true, true},
    {"WORK", "", "", Axis::kLev, Kind::kWorkspace, nullptr, nullptr,
     &SecondarySources::work_sec, nullptr, 1, false, true, true},
    {"WTOT", "", "", Axis::kLev, Kind::kWorkspace, nullptr, nullptr,
     &SecondarySources::wtot_sec, nullptr, 1, false, true, true},
    {"QJH_TOT", "", "", Axis::kLev, Kind::kWorkspace, nullptr, nullptr,
     &SecondarySources::qjh_tot_sec, nullptr, 1, false, true, true},
    // getamie 的 6 个二维（amie.F:1075-1104）：TIEPOT/TIEEKV/TIEEFX 在磁网格
    // （nmlonp1×nmlat），POTG/EKVG/EFXG 在地理（含 2 行晕区，取行+1）。
    // addfld 传空 long_name/units；与上面同门（amie active 才有）。
    {"TIEPOT", "", "", Axis::kMag2d, Kind::kAmieMag, nullptr, nullptr, nullptr,
     nullptr, 1, false, true, true, &SecondarySources::tiepot},
    {"TIEEKV", "", "", Axis::kMag2d, Kind::kAmieMag, nullptr, nullptr, nullptr,
     nullptr, 1, false, true, true, &SecondarySources::tieekv},
    {"TIEEFX", "", "", Axis::kMag2d, Kind::kAmieMag, nullptr, nullptr, nullptr,
     nullptr, 1, false, true, true, &SecondarySources::tieefx},
    {"POTG", "", "", Axis::kNone, Kind::kAmieGeo, nullptr, nullptr, nullptr,
     nullptr, 1, false, true, true, &SecondarySources::potg},
    {"EKVG", "", "", Axis::kNone, Kind::kAmieGeo, nullptr, nullptr, nullptr,
     nullptr, 1, false, true, true, &SecondarySources::ekvg},
    {"EFXG", "", "", Axis::kNone, Kind::kAmieGeo, nullptr, nullptr, nullptr,
     nullptr, 1, false, true, true, &SecondarySources::efxg},
    // QJOULE 不另登记：注册表已有同名项（qji_tn），与 amieoutput 的 qjoule_sec
    // 逐点相同（dyndiag.F:95 的拷贝），复用那一条。
    {"SIGMA_HAL", "SIGMA_HAL: Hall Conductivity", "S/m", Axis::kLev,
     Kind::kVolume, nullptr, &State::hall, nullptr, nullptr, 1, true, true},
    {"SIGMA_PED", "SIGMA_PED: Pedersen Conductivity", "S/m", Axis::kLev,
     Kind::kVolume, nullptr, &State::ped, nullptr, nullptr, 1, true, true},
    {"UI_ExB", "UI: Zonal ExB Velocity", "cm/s", Axis::kIlev, Kind::kVolume,
     nullptr, &State::ui, nullptr, nullptr, 1, false, true},
    {"VI_ExB", "VI: Meridional ExB Velocity", "cm/s", Axis::kIlev,
     Kind::kVolume, nullptr, &State::vi, nullptr, nullptr, 1, false, true},
    {"WI_ExB", "WI: Vertical ExB Velocity", "cm/s", Axis::kIlev, Kind::kVolume,
     nullptr, &State::wi, nullptr, nullptr, 1, false, true},
    {"O_N2", "O/N2 RATIO", "none", Axis::kLev, Kind::kOn2},
    {"QJOULE_INTEG", "Height-integrated Joule Heating", "erg/cm2/s",
     Axis::kNone, Kind::kQjouleInteg, nullptr, nullptr, nullptr, nullptr, 1,
     false, true},
    {"BX", "BX/BMAG: Normalized eastward component of magnetic field", " ",
     Axis::kNone, Kind::kSurface, nullptr, nullptr, nullptr,
     &SecondarySources::bx, 1, false, true},
    {"BY", "BY/BMAG: Normalized northward component of magnetic field", " ",
     Axis::kNone, Kind::kSurface, nullptr, nullptr, nullptr,
     &SecondarySources::by, 1, false, true},
    {"BZ", "BZ/BMAG: Normalized upward component of magnetic field", " ",
     Axis::kNone, Kind::kSurface, nullptr, nullptr, nullptr,
     &SecondarySources::bz, 1, false, true},
    {"BMAG", "BMAG: Magnetic field magnitude", "Gauss", Axis::kNone,
     Kind::kSurface, nullptr, nullptr, nullptr, &SecondarySources::bmag, 1,
     false, true},
    // ionvel 读的是 V/cm；mkdiag_EXYZ 乘 100 写成 V/m。
    {"EX", "EX: Zonal component of electric field", "V/m", Axis::kIlev,
     Kind::kVolume, nullptr, &State::ex, nullptr, nullptr, 100, false, true},
    {"EY", "EY: Meridional component of electric field", "V/m", Axis::kIlev,
     Kind::kVolume, nullptr, &State::ey, nullptr, nullptr, 100, false, true},
    {"EZ", "EZ: Vertical component of electric field", "V/m", Axis::kIlev,
     Kind::kVolume, nullptr, &State::ez, nullptr, nullptr, 100, false, true},
    {"ZGMID", "ZGMID: Geometric Height at midpoints", "cm", Axis::kLev,
     Kind::kZgMid},
    // 磁网格电流来自 current.F90，只在 current_kq 时有场。
    {"JE13D", "JE13D: Eastward current density (3d)", "A/m2", Axis::kMlev,
     Kind::kJe1, nullptr, nullptr, nullptr, nullptr, 1, false, true},
    {"JE23D", "JE23D: Downward current density (3d)", "A/m2", Axis::kMlev,
     Kind::kJe2, nullptr, nullptr, nullptr, nullptr, 1, false, true},
    {"JQR", "JQR: Upward current density (2d)", "A/m2", Axis::kMag2d,
     Kind::kJqr, nullptr, nullptr, nullptr, nullptr, 1, false, true},
    {"KQLAM", "KQLAM: Height-integrated current density (+north)", "A/m",
     Axis::kMag2d, Kind::kKqlam, nullptr, nullptr, nullptr, nullptr, 1, false,
     true},
    {"KQPHI", "KQPHI: Height-integrated current density (+east)", "A/m",
     Axis::kMag2d, Kind::kKqphi, nullptr, nullptr, nullptr, nullptr, 1, false,
     true},
    {"ED1", "ED1: Magnetic eastward component of electric field", "V/m",
     Axis::kImlev, Kind::kEd1, nullptr, nullptr, nullptr, nullptr, 1, true,
     true},
    {"ED2", "ED2: Magnetic downward (equatorward) component of electric field",
     "V/m", Axis::kImlev, Kind::kEd2, nullptr, nullptr, nullptr, nullptr, 1,
     true, true},
    {"PHIM2D", "PHIM2D: 2d Electric Potential on magnetic grid", "V",
     Axis::kMag2d, Kind::kPhim2d, nullptr, nullptr, nullptr, nullptr, 1, false,
     true},
    {"CUSP", "CUSP Low Energy Electron Flux", "erg/cm2/s", Axis::kNone,
     Kind::kSurface, nullptr, nullptr, nullptr, &SecondarySources::cusp, 1,
     false, true},
    {"DRIZZLE", "DRIZZLE Low Energy Electron Flux", "erg/cm2/s", Axis::kNone,
     Kind::kSurface, nullptr, nullptr, nullptr, &SecondarySources::drizzle, 1,
     false, true},
    {"ALFA", "Aurora Characteristic Energy", "keV", Axis::kNone, Kind::kSurface,
     nullptr, nullptr, nullptr, &SecondarySources::alfa, 1, false, true},
    {"NFLUX", "Aurora Number Flux", "#/cm2/s", Axis::kNone, Kind::kSurface,
     nullptr, nullptr, nullptr, &SecondarySources::nflux, 1, false, true},
    {"EFLUX", "Aurora Energy Flux", "erg/cm2/s", Axis::kNone, Kind::kSurface,
     nullptr, nullptr, nullptr, &SecondarySources::eflux, 1, false, true},
};

const Entry* FindEntry(const std::string& name) {
  for (const auto& entry : kEntries) {
    if (entry.name == name) {
      return &entry;
    }
  }
  return nullptr;
}

// 打包本任务内部格点的一份 slab，内存序与 nc_put_vara 对 (time,lev,lat,lon) 的
// 期待一致：k 最外、i 最内。nlev 给 0 就是二维场（一次循环，lambda 忽略 k）。
template <typename Real, class At>
std::vector<Real> PackInterior(const Domain& domain, int nlev, int nlonp4,
                               const At& at) {
  const int lon0 = domain.ReadLon0();
  const int lon1 = domain.ReadLon1(nlonp4);
  const int lat0 = domain.Lat0();
  const int lat1 = domain.Lat1();
  const int nlon = lon1 - lon0 + 1;
  const int nlat = lat1 - lat0 + 1;
  const int levels = nlev > 0 ? nlev : 1;
  std::vector<Real> buffer(static_cast<size_t>(levels) *
                           static_cast<size_t>(nlat * nlon));
  for (int k = 1; k <= levels; ++k) {
    for (int j = lat0; j <= lat1; ++j) {
      for (int i = lon0; i <= lon1; ++i) {
        const size_t index =
            (static_cast<size_t>(k - 1) * static_cast<size_t>(nlat) +
             static_cast<size_t>(j - lat0)) *
                static_cast<size_t>(nlon) +
            static_cast<size_t>(i - lon0);
        buffer[index] = static_cast<Real>(at(k, i, j));
      }
    }
  }
  return buffer;
}

constexpr double kMissing = 1.0e36;

double VolumeAt(const Entry& entry, const SecondarySources& sources, int k,
                int i, int j, int nlev) {
  if (entry.top_missing && k == nlev) {
    return kMissing;
  }
  double value = 0;
  if (entry.kind == Kind::kWorkspace) {
    value = (sources.*(entry.workspace))->operator()(k, i, j);
  } else {
    value = (sources.state->*(entry.volume))(k, i, j);
  }
  return value * entry.scale;
}

struct F2Peak {
  double hmf2 = 0;
  double nmf2 = 0;
  double fof2 = 0;
};

// diags.F:887 hnmf2。找不到峰时这一纬全是 0（kx==0 直接 return）。
F2Peak F2Column(const State& state, int time_level, int nlev, int i, int j) {
  int kx = 0;
  for (int k = nlev - 1; k >= 2; --k) {
    const double ne = state.ne(k, i, j, time_level);
    if (ne >= state.ne(k - 1, i, j, time_level) &&
        ne >= state.ne(k + 1, i, j, time_level)) {
      kx = k;
      break;
    }
  }
  F2Peak peak;
  if (kx == 0) {
    return peak;
  }
  const double h1 = state.z(kx - 1, i, j, time_level);
  const double h2 = state.z(kx, i, j, time_level);
  const double h3 = state.z(kx + 1, i, j, time_level);
  const double p1 = state.ne(kx - 1, i, j, time_level);
  const double p2 = state.ne(kx, i, j, time_level);
  const double p3 = state.ne(kx + 1, i, j, time_level);
  const double h12 = h1 * h1;
  const double h22 = h2 * h2;
  const double h32 = h3 * h3;
  const double deltx =
      h12 * h2 + h22 * h3 + h32 * h1 - h32 * h2 - h12 * h3 - h22 * h1;
  const double atx = p1 * h2 + p2 * h3 + p3 * h1 - h2 * p3 - h3 * p1 - h1 * p2;
  if (deltx == 0.0 || atx == 0.0) {
    return peak;
  }
  const double ax = atx / deltx;
  const double btx =
      h12 * p2 + h22 * p3 + h32 * p1 - h32 * p2 - h12 * p3 - h22 * p1;
  const double bx = btx / deltx;
  const double ctx = h12 * h2 * p3 + h22 * h3 * p1 + h32 * h1 * p2 -
                     h32 * h2 * p1 - h12 * h3 * p2 - h22 * h1 * p3;
  const double cx = ctx / deltx;
  peak.hmf2 = -(bx / (2.0 * ax)) * 1.0e-5;
  peak.nmf2 = -((bx * bx - 4.0 * ax * cx) / (4.0 * ax));
  peak.fof2 = std::sqrt(peak.nmf2 * 1.0e6 / 1.24e10);
  return peak;
}

bool LatitudeHasF2Peak(const State& state, int time_level, int nlev,
                       const Domain& domain, int nlonp4, int j) {
  const int lon0 = domain.ReadLon0();
  const int lon1 = domain.ReadLon1(nlonp4);
  for (int i = lon0; i <= lon1; ++i) {
    int kx = 0;
    for (int k = nlev - 1; k >= 2; --k) {
      const double ne = state.ne(k, i, j, time_level);
      if (ne >= state.ne(k - 1, i, j, time_level) &&
          ne >= state.ne(k + 1, i, j, time_level)) {
        kx = k;
        break;
      }
    }
    if (kx == 0) {
      return false;
    }
  }
  return true;
}

template <typename Real>
std::vector<Real> SlabFor(const Entry& entry, const SecondarySources& sources,
                          int time_level, const Grid& grid,
                          const Domain& domain) {
  const int nlev = grid.Nlevp1();
  const int nlonp4 = grid.Nlonp4();
  if (entry.kind == Kind::kJe1 || entry.kind == Kind::kJe2) {
    const int nmlonp1 = grid.Nmlonp1();
    const int nmlat = grid.Nmlat();
    const int nmlev = grid.Nmlevp1();
    const int nlevp1 = grid.Nlevp1();
    const int extra = grid.NmlevDiff();
    const std::vector<double>* field =
        entry.kind == Kind::kJe1 ? sources.je1 : sources.je2;
    std::vector<Real> buffer(static_cast<std::size_t>(nmlev) * nmlat *
                              nmlonp1);
    for (int k = 1; k <= nmlev; ++k) {
      for (int j = 1; j <= nmlat; ++j) {
        for (int i = 1; i <= nmlonp1; ++i) {
          const std::size_t dst =
              ((static_cast<std::size_t>(k - 1) * nmlat + (j - 1)) * nmlonp1) +
              (i - 1);
          double value = kMissing;
          // addfld 把 je(:,j,1:mlev1) 放进 1..nlevp1，上面 nmlev_diff 层留 spval。
          // 源数组 k=1 是 mlev0，所以文件第 k 层对应源下标 k-1+nmlev_diff。
          if (k <= nlevp1) {
            value = (*field)[((static_cast<std::size_t>(j - 1) * nmlonp1 +
                               (i - 1)) *
                              nmlev) +
                             static_cast<std::size_t>(k - 1 + extra)];
          }
          buffer[dst] = static_cast<Real>(value);
        }
      }
    }
    return buffer;
  }
  if (entry.kind == Kind::kPhim2d || entry.kind == Kind::kEd1 ||
      entry.kind == Kind::kEd2 || entry.kind == Kind::kJqr ||
      entry.kind == Kind::kKqphi || entry.kind == Kind::kKqlam ||
      entry.kind == Kind::kZmag) {
    const int nmlonp1 = grid.Nmlonp1();
    const int nmlat = grid.Nmlat();
    const int nmlev = grid.Nmlevp1();
    const bool flat = entry.kind == Kind::kPhim2d || entry.kind == Kind::kJqr ||
                      entry.kind == Kind::kKqphi || entry.kind == Kind::kKqlam;
    const std::vector<double>* field =
        entry.kind == Kind::kPhim2d  ? sources.phim2d
        : entry.kind == Kind::kEd1   ? sources.ed1
        : entry.kind == Kind::kEd2   ? sources.ed2
        : entry.kind == Kind::kJqr   ? sources.jqr
        : entry.kind == Kind::kKqphi ? sources.kqphi
        : entry.kind == Kind::kKqlam ? sources.kqlam
                                     : sources.zmag;
    const int levels = flat ? 1 : nmlev;
    std::vector<Real> buffer(static_cast<std::size_t>(levels) * nmlat *
                              nmlonp1);
    for (int k = 1; k <= levels; ++k) {
      for (int j = 1; j <= nmlat; ++j) {
        for (int i = 1; i <= nmlonp1; ++i) {
          const std::size_t dst =
              ((static_cast<std::size_t>(k - 1) * nmlat + (j - 1)) * nmlonp1) +
              (i - 1);
          double value = kMissing;
          if (flat) {
            value =
                (*field)[static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)];
          } else if (k < nmlev) {
            value = (*field)[((static_cast<std::size_t>(j - 1) * nmlonp1 +
                               (i - 1)) *
                              nmlev) +
                             (k - 1)];
          }
          buffer[dst] = static_cast<Real>(value);
        }
      }
    }
    return buffer;
  }
  switch (entry.kind) {
    case Kind::kPrognostic:
      return PackInterior<Real>(domain, nlev, nlonp4,
                          [&sources, time_level, &entry](int k, int i, int j) {
                            return (sources.state->*(entry.prognostic))(
                                k, i, j, time_level);
                          });
    case Kind::kVolume:
    case Kind::kWorkspace:
      return PackInterior<Real>(domain, nlev, nlonp4,
                          [&sources, &entry, nlev](int k, int i, int j) {
                            return VolumeAt(entry, sources, k, i, j, nlev);
                          });
    case Kind::kZg:
      return PackInterior<Real>(
          domain, nlev, nlonp4,
          [&sources](int k, int i, int j) { return (*sources.zg)(k, i, j); });
    case Kind::kVerticalWind: {
      // mkdiag_WN（diags.F:1169-1208）：标高 pzps 由 Z 的差分给出，界面顶层与
      // 底层的差分格式与中间不同，而 OMEGA 与 pzps 的顶层都取 lev1-1 的值——
      // 所以 WN 的顶层是实值，与 TN 那一族相反。
      const double dlev = grid.Zpmid(2) - grid.Zpmid(1);
      return PackInterior<Real>(
          domain, nlev, nlonp4,
          [&sources, time_level, nlev, dlev](int k, int i, int j) {
            const auto& state = *sources.state;
            const auto z = [&state, time_level, i, j](int kk) {
              return state.z(kk, i, j, time_level);
            };
            double pzps = 0.0;
            if (k == 1) {
              pzps = (z(2) - z(1)) / dlev;
            } else if (k >= nlev - 1) {
              // pzps(lev1) = pzps(lev1-1)，而后者就是这条中心差分。
              pzps = (z(nlev) - z(nlev - 2)) / (2.0 * dlev);
            } else {
              pzps = (z(k + 1) - z(k - 1)) / (2.0 * dlev);
            }
            const int km = k >= nlev ? nlev - 1 : k;
            return state.omega(km, i, j, time_level) * pzps;
          });
    }
    case Kind::kTec:
      return PackInterior<Real>(
          domain, 0, nlonp4, [&sources, time_level, nlev](int, int i, int j) {
            double tec = 0.0;
            for (int k = 1; k <= nlev - 1; ++k) {
              tec += (sources.state->z(k + 1, i, j, time_level) -
                      sources.state->z(k, i, j, time_level)) *
                     sources.state->ne(k, i, j, time_level);
            }
            return tec;
          });
    case Kind::kOn2:
      return PackInterior<Real>(domain, nlev, nlonp4,
                          [&sources, time_level](int k, int i, int j) {
                            return sources.state->o1(k, i, j, time_level) /
                                   sources.state->n2(k, i, j);
                          });
    case Kind::kZgMid:
      return PackInterior<Real>(
          domain, nlev, nlonp4, [&sources, nlev](int k, int i, int j) {
            const auto zg = [&sources, i, j](int kk) {
              return (*sources.zg)(kk, i, j);
            };
            if (k < nlev) {
              return 0.5 * (zg(k) + zg(k + 1));
            }
            const double prev = 0.5 * (zg(nlev - 1) + zg(nlev));
            const double older = 0.5 * (zg(nlev - 2) + zg(nlev - 1));
            return 2.0 * prev - older;
          });
    case Kind::kHmf2:
    case Kind::kNmf2:
    case Kind::kFof2:
      return PackInterior<Real>(domain, 0, nlonp4,
                          [&sources, &entry, time_level, nlev, &domain, nlonp4](
                              int, int i, int j) {
                            if (!LatitudeHasF2Peak(*sources.state, time_level,
                                                   nlev, domain, nlonp4, j)) {
                              return 0.0;
                            }
                            const F2Peak peak = F2Column(
                                *sources.state, time_level, nlev, i, j);
                            if (entry.kind == Kind::kHmf2) {
                              return peak.hmf2;
                            }
                            if (entry.kind == Kind::kNmf2) {
                              return peak.nmf2;
                            }
                            return peak.fof2;
                          });
    case Kind::kQjouleInteg: {
      const double dlev = grid.Zpint(2) - grid.Zpint(1);
      const double mygrav = 870.0 * 0.01;
      const double myp0 = 5.0e-4 * 1.0e-3 * 100.0;
      return PackInterior<Real>(
          domain, 0, nlonp4,
          [&sources, &grid, nlev, dlev, mygrav, myp0](int, int i, int j) {
            double sum = 0.0;
            for (int k = 1; k <= nlev - 1; ++k) {
              const double qj = (*sources.qji_tn)(k, i, j) * 0.0001;
              sum += myp0 / mygrav * std::exp(-grid.Zpint(k)) * qj * dlev;
            }
            return sum * 1000.0;
          });
    }
    case Kind::kSurface:
      return PackInterior<Real>(domain, 0, nlonp4,
                          [&sources, &entry](int, int i, int j) {
                            return (sources.*(entry.surface))->operator()(i, j);
                          });
    case Kind::kAmieMag: {
      // 磁网格二维（nmlonp1×nmlat），经度最快，与 kPhim2d 的 flat 分支同布局。
      const int nmlonp1 = grid.Nmlonp1();
      const int nmlat = grid.Nmlat();
      const std::vector<double>& field = *(sources.*(entry.amie_flat));
      std::vector<Real> buffer(static_cast<std::size_t>(nmlat) * nmlonp1);
      for (int j = 1; j <= nmlat; ++j) {
        for (int i = 1; i <= nmlonp1; ++i) {
          buffer[(static_cast<std::size_t>(j - 1) * nmlonp1) + (i - 1)] =
              static_cast<Real>(
                  field[(static_cast<std::size_t>(j - 1) * nmlonp1) + (i - 1)]);
        }
      }
      return buffer;
    }
    case Kind::kAmieGeo: {
      // 地理二维（nlon×nlat）：向量是 nlonp1×(nlat+2)（j=0..nlat+1， Fortran
      // potg），文件取 interior（ReadLon0/1，行+1 跳过南晕区）。
      const int nlonp1 = grid.Nlon() + 1;
      const std::vector<double>& field = *(sources.*(entry.amie_flat));
      return PackInterior<Real>(domain, 0, nlonp4,
                          [&field, nlonp1](int, int i, int j) {
                            return static_cast<double>(
                                field[(static_cast<std::size_t>(j) * nlonp1) +
                                      static_cast<std::size_t>(i - 3)]);
                          });
    }
    case Kind::kPhim2d:
    case Kind::kEd1:
    case Kind::kEd2:
    case Kind::kJqr:
    case Kind::kJe1:
    case Kind::kJe2:
    case Kind::kKqphi:
    case Kind::kKqlam:
    case Kind::kZmag:
      break;
    case Kind::kNoProducer:
      break;
  }
  return {};
}

bool HasSlab(const Entry& entry, const SecondarySources& sources) {
  if (entry.needs_step && !sources.step_fields) {
    return false;
  }
  if (entry.needs_dyndiag && !sources.dyndiag) {
    return false;
  }
  switch (entry.kind) {
    case Kind::kNoProducer:
      return false;
    case Kind::kPhim2d:
      return sources.phim2d != nullptr && !sources.phim2d->empty();
    case Kind::kEd1:
      return sources.ed1 != nullptr && !sources.ed1->empty();
    case Kind::kEd2:
      return sources.ed2 != nullptr && !sources.ed2->empty();
    case Kind::kJqr:
      return sources.jqr != nullptr && !sources.jqr->empty();
    case Kind::kJe1:
      return sources.je1 != nullptr && !sources.je1->empty();
    case Kind::kJe2:
      return sources.je2 != nullptr && !sources.je2->empty();
    case Kind::kKqphi:
      return sources.kqphi != nullptr && !sources.kqphi->empty();
    case Kind::kKqlam:
      return sources.kqlam != nullptr && !sources.kqlam->empty();
    case Kind::kZmag:
      return sources.zmag != nullptr && !sources.zmag->empty();
    case Kind::kZg:
    case Kind::kZgMid:
      return sources.zg != nullptr;
    case Kind::kWorkspace:
      return sources.*(entry.workspace) != nullptr;
    case Kind::kAmieMag:
    case Kind::kAmieGeo:
      return sources.*(entry.amie_flat) != nullptr;
    case Kind::kSurface:
      return sources.*(entry.surface) != nullptr;
    case Kind::kQjouleInteg:
      return sources.qji_tn != nullptr;
    default:
      return sources.state != nullptr;
  }
}

template <typename Real>
std::string PutSlab(int ncid, int var_id, const Domain& domain, int nlev,
                    int nlonp4, size_t record, const std::vector<Real>& slab) {
  const int lon0 = domain.ReadLon0();
  const int lon1 = domain.ReadLon1(nlonp4);
  const int nlon = lon1 - lon0 + 1;
  const int nlat = domain.Lat1() - domain.Lat0() + 1;
  const size_t lat_start = static_cast<size_t>(domain.Lat0() - 1);
  const size_t lon_start = static_cast<size_t>(lon0 - 3);
  int status = NC_NOERR;
  if (nlev > 0) {
    const size_t start[4] = {record, 0, lat_start, lon_start};
    const size_t count[4] = {1, static_cast<size_t>(nlev),
                             static_cast<size_t>(nlat),
                             static_cast<size_t>(nlon)};
    status = PutVara(ncid, var_id, start, count, slab.data());
  } else {
    const size_t start[3] = {record, lat_start, lon_start};
    const size_t count[3] = {1, static_cast<size_t>(nlat),
                             static_cast<size_t>(nlon)};
    status = PutVara(ncid, var_id, start, count, slab.data());
  }
  if (status != NC_NOERR) {
    return "写入场失败";
  }
  return {};
}

int SlabSize(const Domain& domain, int nlev, int nlonp4) {
  const int nlon = domain.ReadLon1(nlonp4) - domain.ReadLon0() + 1;
  const int nlat = domain.Lat1() - domain.Lat0() + 1;
  return nlev * nlon * nlat;
}

// 新文件和 nsech==2 重进 define 共用。维序与主历史相同：time 最慢。
bool MagneticAxis(Axis axis) {
  return axis == Axis::kMag2d || axis == Axis::kImlev || axis == Axis::kMlev;
}

std::string DefineSecondaryVariable(int ncid, const Entry& entry, int time_id,
                                    int lon_id, int lat_id, int lev_id,
                                    int ilev_id, int mlon_id, int mlat_id,
                                    int imlev_id, int sech_nbyte,
                                    int* var_id) {
  const int vert = entry.axis == Axis::kIlev ? ilev_id : lev_id;
  int dims[4] = {time_id, vert, lat_id, lon_id};
  int ndims = 4;
  if (entry.axis == Axis::kNone) {
    dims[1] = lat_id;
    dims[2] = lon_id;
    ndims = 3;
  } else if (entry.axis == Axis::kMag2d) {
    dims[1] = mlat_id;
    dims[2] = mlon_id;
    ndims = 3;
  } else if (entry.axis == Axis::kImlev) {
    dims[1] = imlev_id;
    dims[2] = mlat_id;
    dims[3] = mlon_id;
  } else if (entry.axis == Axis::kMlev) {
    int mlev_id = 0;
    if (nc_inq_dimid(ncid, "mlev", &mlev_id) != NC_NOERR) {
      return "次历史文件里没有 mlev";
    }
    dims[1] = mlev_id;
    dims[2] = mlat_id;
    dims[3] = mlon_id;
  }
  // sech_nbyte=8 写 float64（defvar_f4d/def_fsech 同口径，nchist.F:2654）。
  const int nc_type = (sech_nbyte == 8) ? NC_DOUBLE : NC_FLOAT;
  if (nc_def_var(ncid, std::string(entry.name).c_str(), nc_type, ndims, dims,
                 var_id) != NC_NOERR) {
    return std::string("无法定义 ") + std::string(entry.name);
  }
  // addfld 传空 long_name/units 的诊断（SIGMA1 那一族），文件里就没有这两个
  // 属性（def_fsech 只在 len_trim>0 时写）。空着写进去会多个空属性，头对不上。
  if (!entry.long_name.empty()) {
    nc_put_att_text(ncid, *var_id, "long_name", entry.long_name.size(),
                    entry.long_name.data());
  }
  if (!entry.units.empty()) {
    nc_put_att_text(ncid, *var_id, "units", entry.units.size(),
                    entry.units.data());
  }
  const double missing = 1.0e36;
  nc_put_att_double(ncid, *var_id, "missing_value", NC_DOUBLE, 1, &missing);
  return {};
}

}  // namespace

std::vector<std::string> WithMandatorySecondaryNames(
    std::vector<std::string> names) {
  // input.F:213-220 的 secflds_mandatory。
  for (const char* mandatory : {"TN", "O2", "O1", "Z", "ZG", "ZMAG"}) {
    if (std::find(names.begin(), names.end(), std::string(mandatory)) ==
        names.end()) {
      names.emplace_back(mandatory);
    }
  }
  return names;
}

bool KnownSecondaryName(const std::string& name) {
  return FindEntry(name) != nullptr;
}

template <typename Real>
std::expected<void, std::string> WriteFrame(
    const std::filesystem::path& path, const Grid& grid, const Domain& domain,
    int ntask_lon, int ntask_lat, ModelTime when,
    const std::vector<std::string>& names, const SecondarySources& sources,
    int time_level, bool new_series, const HistoryNotes& notes,
    const LowerBoundaries* lower, int sech_nbyte) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(ModelComm(), &rank);
  MPI_Comm_size(ModelComm(), &size);

  std::vector<int> var_ids(names.size(), -1);
  int lbc_ids[6] = {};
  std::vector<char> written(names.size(), 0);
  int ncid = -1;
  int mtime_var = -1;
  std::string error;
  size_t record = 0;
  const int nlev = grid.Nlevp1();

  if (rank == 0) {
    if (new_series) {
      if (nc_create(path.c_str(), NC_CLOBBER | NC_NETCDF4, &ncid) != NC_NOERR) {
        error = "无法创建 " + path.string();
      } else {
        int time_id = 0;
        int lon_id = 0;
        int lat_id = 0;
        int lev_id = 0;
        int ilev_id = 0;
        int mtime_dim = 0;
        nc_def_dim(ncid, "time", NC_UNLIMITED, &time_id);
        nc_def_dim(ncid, "lon", static_cast<size_t>(grid.Nlon()), &lon_id);
        nc_def_dim(ncid, "lat", static_cast<size_t>(grid.Nlat()), &lat_id);
        nc_def_dim(ncid, "lev", static_cast<size_t>(nlev), &lev_id);
        nc_def_dim(ncid, "ilev", static_cast<size_t>(nlev), &ilev_id);
        nc_def_dim(ncid, "mtimedim", 4, &mtime_dim);
        int coord = 0;
        nc_def_var(ncid, "lon", NC_DOUBLE, 1, &lon_id, &coord);
        nc_def_var(ncid, "lat", NC_DOUBLE, 1, &lat_id, &coord);
        nc_def_var(ncid, "lev", NC_DOUBLE, 1, &lev_id, &coord);
        nc_def_var(ncid, "ilev", NC_DOUBLE, 1, &ilev_id, &coord);
        const int mtime_dims[2] = {time_id, mtime_dim};
        nc_def_var(ncid, "mtime", NC_INT, 2, mtime_dims, &coord);
        if (error.empty()) {
          error = DefineHistoryClock(ncid, time_id, notes);
        }
        for (size_t n = 0; n < names.size(); ++n) {
          const Entry* entry = FindEntry(names[n]);
          if (entry == nullptr) {
            // Fortran 的 addfld 认不出的名字静默丢弃，def_fsech 在 data 未
            // associated 时打一条 WARNING 后跳过（nchist.F:2494-2501）。
            // 这里对齐：建文件时警告一次，之后静默跳过；拼错不再是错误。
            std::printf(
                ">>> WARNING: 次历史名 %s 注册表里没有，不会写进文件\n",
                names[n].c_str());
            continue;
          }
          if (!HasSlab(*entry, sources) || MagneticAxis(entry->axis)) {
            continue;  // 磁网格维要等 DefineFixedHistory 建好再定义。
          }
          error =
              DefineSecondaryVariable(ncid, *entry, time_id, lon_id, lat_id,
                                      lev_id, ilev_id, 0, 0, 0, sech_nbyte,
                                      &var_ids[n]);
          if (!error.empty()) {
            break;
          }
          written[n] = 1;
        }
        if (error.empty()) {
          error = DefineFixedHistory(ncid, grid, "secondary", notes, lower,
                                     lbc_ids, sech_nbyte);
        }
        if (error.empty()) {
          int mlon_id = 0;
          int mlat_id = 0;
          int imlev_id = 0;
          if (nc_inq_dimid(ncid, "mlon", &mlon_id) != NC_NOERR ||
              nc_inq_dimid(ncid, "mlat", &mlat_id) != NC_NOERR ||
              nc_inq_dimid(ncid, "imlev", &imlev_id) != NC_NOERR) {
            error = "次历史文件里没有磁网格维";
          }
          for (size_t n = 0; n < names.size() && error.empty(); ++n) {
            const Entry* entry = FindEntry(names[n]);
            if (entry == nullptr || !MagneticAxis(entry->axis) ||
                !HasSlab(*entry, sources)) {
              continue;
            }
            error = DefineSecondaryVariable(ncid, *entry, time_id, lon_id,
                                            lat_id, lev_id, ilev_id, mlon_id,
                                            mlat_id, imlev_id, sech_nbyte,
                                            &var_ids[n]);
            if (error.empty()) {
              written[n] = 1;
            }
          }
        }
        if (error.empty() && nc_enddef(ncid) != NC_NOERR) {
          error = "无法结束 NetCDF 定义";
        }
        if (error.empty()) {
          std::vector<double> lon(static_cast<size_t>(grid.Nlon()));
          std::vector<double> lat(static_cast<size_t>(grid.Nlat()));
          std::vector<double> lev(static_cast<size_t>(nlev));
          std::vector<double> ilev(static_cast<size_t>(nlev));
          for (int i = 1; i <= grid.Nlon(); ++i) {
            lon[static_cast<size_t>(i - 1)] = grid.Glon(i);
          }
          for (int j = 1; j <= grid.Nlat(); ++j) {
            lat[static_cast<size_t>(j - 1)] = grid.Glat(j);
          }
          for (int k = 1; k <= nlev; ++k) {
            lev[static_cast<size_t>(k - 1)] = grid.Zpmid(k);
            ilev[static_cast<size_t>(k - 1)] = grid.Zpint(k);
          }
          int lon_var = 0;
          int lat_var = 0;
          int lev_var = 0;
          int ilev_var = 0;
          nc_inq_varid(ncid, "lon", &lon_var);
          nc_inq_varid(ncid, "lat", &lat_var);
          nc_inq_varid(ncid, "lev", &lev_var);
          nc_inq_varid(ncid, "ilev", &ilev_var);
          nc_inq_varid(ncid, "mtime", &mtime_var);
          nc_put_var_double(ncid, lon_var, lon.data());
          nc_put_var_double(ncid, lat_var, lat.data());
          // lev 是层中点（zpmid）、ilev 是界面（zpint），两者相差半层；参考文件里
          // 它们的差正是 dlev/2（-6.875 对 -7.0）。早先这里把 lev 写进了两条坐标，
          // 单步场对拍看不出来，整日对比文件头时才暴露。
          nc_put_var_double(ncid, lev_var, lev.data());
          nc_put_var_double(ncid, ilev_var, ilev.data());
          if (error.empty()) {
            error =
                WriteFixedHistory(ncid, grid, domain, lower, lbc_ids, record);
          }
        }
      }
    } else {
      if (nc_open(path.c_str(), NC_WRITE, &ncid) != NC_NOERR) {
        error = "无法打开 " + path.string();
      } else {
        int time_id = 0;
        size_t time_count = 0;
        if (nc_inq_dimid(ncid, "time", &time_id) != NC_NOERR ||
            nc_inq_dimlen(ncid, time_id, &time_count) != NC_NOERR) {
          error = "次历史文件里没有 time 维";
        } else if (nc_inq_varid(ncid, "mtime", &mtime_var) != NC_NOERR) {
          error = "次历史文件里没有 mtime";
        } else {
          record = time_count;
          // output.F:298：第一份次历史的第二帧（nsech==2）重进 define，
          // 把回显帧时还没有数据的诊断补定义上。更后面的帧不再重进。
          std::vector<size_t> redefine;
          for (size_t n = 0; n < names.size(); ++n) {
            const Entry* entry = FindEntry(names[n]);
            if (entry == nullptr) {
              // 建文件时已经警告过一次，这里静默跳过（同上）。
              continue;
            }
            if (!HasSlab(*entry, sources)) {
              continue;
            }
            if (nc_inq_varid(ncid, std::string(entry->name).c_str(),
                             &var_ids[n]) == NC_NOERR) {
              written[n] = 1;
              continue;
            }
            if (time_count == 1 && entry->needs_step) {
              redefine.push_back(n);
              continue;
            }
            error = "次历史文件里没有变量 " + names[n];
            break;
          }
          if (error.empty() && !redefine.empty()) {
            int lon_id = 0;
            int lat_id = 0;
            int lev_id = 0;
            int ilev_id = 0;
            int mlon_id = 0;
            int mlat_id = 0;
            int imlev_id = 0;
            if (nc_inq_dimid(ncid, "lon", &lon_id) != NC_NOERR ||
                nc_inq_dimid(ncid, "lat", &lat_id) != NC_NOERR ||
                nc_inq_dimid(ncid, "lev", &lev_id) != NC_NOERR ||
                nc_inq_dimid(ncid, "ilev", &ilev_id) != NC_NOERR ||
                nc_inq_dimid(ncid, "mlon", &mlon_id) != NC_NOERR ||
                nc_inq_dimid(ncid, "mlat", &mlat_id) != NC_NOERR ||
                nc_inq_dimid(ncid, "imlev", &imlev_id) != NC_NOERR ||
                nc_redef(ncid) != NC_NOERR) {
              error = "无法重进 define";
            }
            for (size_t n : redefine) {
              if (!error.empty()) {
                break;
              }
              const Entry* entry = FindEntry(names[n]);
              error = DefineSecondaryVariable(ncid, *entry, time_id, lon_id,
                                              lat_id, lev_id, ilev_id, mlon_id,
                                              mlat_id, imlev_id, sech_nbyte,
                                              &var_ids[n]);
              if (error.empty()) {
                written[n] = 1;
              }
            }
            if (error.empty() && nc_enddef(ncid) != NC_NOERR) {
              error = "无法结束重进的 define";
            }
          }
          if (error.empty() && lower != nullptr) {
            error = LookupLowerBoundaries(ncid, lbc_ids);
          }
        }
      }
    }
    // mtime 与主历史一样每帧都写；它不属于「新序列才定义」的那批坐标。
    if (error.empty()) {
      const int mtime[4] = {when.day, when.hour, when.minute, when.second};
      const size_t start[2] = {record, 0};
      const size_t count[2] = {1, 4};
      if (mtime_var < 0 ||
          nc_put_vara_int(ncid, mtime_var, start, count, mtime) != NC_NOERR) {
        error = "写出 mtime 失败";
      }
    }
    if (error.empty()) {
      error = WriteHistoryClock(ncid, record, when, notes);
    }
  }

  int ok = error.empty() ? 1 : 0;
  MPI_Bcast(&ok, 1, MPI_INT, 0, ModelComm());
  if (ok == 0) {
    if (rank == 0 && ncid >= 0) {
      nc_close(ncid);
    }
    if (rank != 0) {
      error = "0 号秩创建次历史文件失败";
    }
    return std::unexpected(error);
  }

  for (size_t n = 0; n < names.size(); ++n) {
    const Entry* entry = FindEntry(names[n]);
    if (entry == nullptr || !HasSlab(*entry, sources)) {
      continue;
    }
    const std::vector<Real> slab =
        SlabFor<Real>(*entry, sources, time_level, grid, domain);
    if (MagneticAxis(entry->axis)) {
      // 磁网格场在每个秩上都是整域的同一份，只由 0 号写一次。
      if (rank == 0 && written[n] != 0) {
        const int nmlonp1 = grid.Nmlonp1();
        const int nmlat = grid.Nmlat();
        const int levels = entry->axis == Axis::kMag2d ? 1 : grid.Nmlevp1();
        int status = NC_NOERR;
        if (levels == 1) {
          const size_t start[3] = {record, 0, 0};
          const size_t count[3] = {1, static_cast<size_t>(nmlat),
                                   static_cast<size_t>(nmlonp1)};
          status =
              PutVara(ncid, var_ids[n], start, count, slab.data());
        } else {
          const size_t start[4] = {record, 0, 0, 0};
          const size_t count[4] = {1, static_cast<size_t>(levels),
                                   static_cast<size_t>(nmlat),
                                   static_cast<size_t>(nmlonp1)};
          status =
              PutVara(ncid, var_ids[n], start, count, slab.data());
        }
        if (status != NC_NOERR) {
          error = names[n] + "写入场失败";
        }
      }
      continue;
    }
    if (rank == 0) {
      if (written[n] != 0) {
        const std::string put = PutSlab(ncid, var_ids[n], domain,
                                        entry->axis == Axis::kNone ? 0 : nlev,
                                        grid.Nlonp4(), record, slab);
        if (!put.empty()) {
          error = names[n] + put;
        }
      }
      for (int source = 1; source < size; ++source) {
        const int rank_lon = source % ntask_lon;
        const int rank_lat = source / ntask_lon;
        auto remote =
            Domain::Create(grid, ntask_lon, ntask_lat, rank_lon, rank_lat);
        const int remote_nlev = entry->axis == Axis::kNone ? 1 : nlev;
        std::vector<Real> incoming(
            static_cast<size_t>(SlabSize(*remote, remote_nlev, grid.Nlonp4())));
        MPI_Recv(incoming.data(), static_cast<int>(incoming.size()), MpiReal(incoming.data()),
                 source, static_cast<int>(n), ModelComm(), MPI_STATUS_IGNORE);
        if (error.empty() && written[n] != 0) {
          const std::string put_remote = PutSlab(
              ncid, var_ids[n], *remote, entry->axis == Axis::kNone ? 0 : nlev,
              grid.Nlonp4(), record, incoming);
          if (!put_remote.empty()) {
            error = names[n] + put_remote;
          }
        }
      }
    } else {
      MPI_Send(slab.data(), static_cast<int>(slab.size()), MpiReal(slab.data()), 0,
               static_cast<int>(n), ModelComm());
    }
  }

  const std::string exchanged =
      ExchangeLowerBoundaries(ncid, rank, size, ntask_lon, ntask_lat, grid,
                              domain, lower, lbc_ids, record, sech_nbyte);
  if (error.empty()) {
    error = exchanged;
  }

  if (rank == 0 && ncid >= 0) {
    nc_close(ncid);
  }
  int failed = error.empty() ? 0 : 1;
  int any_failed = 0;
  MPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX, ModelComm());
  if (any_failed != 0) {
    if (error.empty()) {
      error = "其它秩写入失败";
    }
    return std::unexpected(error);
  }
  return {};
}

std::expected<void, std::string> WriteSecondaryFrame(
    const std::filesystem::path& path, const Grid& grid, const Domain& domain,
    int ntask_lon, int ntask_lat, ModelTime when,
    const std::vector<std::string>& names, const SecondarySources& sources,
    int time_level, bool new_series, const HistoryNotes& notes,
    const LowerBoundaries* lower, int sech_nbyte) {
  if (sech_nbyte != 4 && sech_nbyte != 8) {
    return std::unexpected("sech_nbyte 必须是 4 或 8");
  }
  if (sech_nbyte == 8) {
    return WriteFrame<double>(path, grid, domain, ntask_lon, ntask_lat, when,
                              names, sources, time_level, new_series, notes,
                              lower, sech_nbyte);
  }
  return WriteFrame<float>(path, grid, domain, ntask_lon, ntask_lat, when,
                           names, sources, time_level, new_series, notes,
                           lower, sech_nbyte);
}

}  // namespace tiegcm
