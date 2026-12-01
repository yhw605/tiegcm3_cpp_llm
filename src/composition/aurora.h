#ifndef TIEGCM_COMPOSITION_AURORA_H_
#define TIEGCM_COMPOSITION_AURORA_H_

#include <array>
#include <span>

#include "constants.h"
#include "grid.h"
#include "oplus.h"
#include "saps.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// aurora.F 的 aurora_cons 里极光椭圆用到的那一批（不含 heelis 专用的 offc..rr1）。
// 下标 0 = 南半球，1 = 北半球。角度是弧度，能量通量是 erg/cm^2/s。
// 非 AMIE、非 MAGE。power 单位 GW，ctpoten 单位 kV，by_imf 单位 nT。
// heelis 为真时对 by 施加 [-11, 7] 限幅，与 potential_model == 'HEELIS' 一致。
// theta0 与 phid 的公式和 heelis.cc 的 AuroraConsHeelis 是同一段，改一边要改另一边。
struct AuroraOval {
  std::array<double, 2> theta0{};
  std::array<double, 2> offa{};
  std::array<double, 2> dskofa{};
  std::array<double, 2> phid{};
  std::array<double, 2> rrad{};
  double alfa0 = 0;
  double ralfa = 0;
  double rrote = 0;
  double rroth = 0;
  double h0 = 0;
  double rh = 0;
  double e0 = 0;
  double ree = 0;
  // output.F:480-487 写进历史的四个参数。h0/rh 与 e0/ree 是归一化后的形状，
  // 这四个是原始值（度、erg/cm^2/s）。
  double e1 = 0;
  double e2 = 0;
  double h1 = 0;
  double h2 = 0;
  double alfa20 = 0;
  double ralfa2 = 0;
  double e20 = 0;
  double re2 = 0;
  double alfac = 0;
  double alfad = 0;
  double fc = 0;
  double fd = 0;
  // mkdiag_CUSP / mkdiag_DRIZZLE 用未乘 fc/fd 的形状再乘这两个柱能量。
  double ec = 0;
  double ed = 0;
  // iamie>0 时 aurora_cons 改写 theta0/phid/h0/rrote/rroth/rrad，并另存 rradp。
  bool from_amie = false;
  std::array<double, 2> rradp{};
};

// aurora.F:375-412。hp 取两半球 HPI 的平均，alog 是自然对数。
void ApplyAmieAuroraCons(AuroraOval* oval, const std::array<double, 2>& crad,
                         const std::array<double, 2>& phida, double hpi_south,
                         double hpi_north);

[[nodiscard]] AuroraOval AuroraConsOval(double power, double ctpoten,
                                        double by_imf, bool heelis);

// aurora.F:947 的 aion。si 与 so 等长，对应 lev0..lev1-1；顶层不写。
void Aion(std::span<const double> si, std::span<double> so);

// aurora.F:981 的 bion，太阳质子的沉积函数。
void Bion(std::span<const double> si, std::span<double> so);

// aurora.F:1011 的 cion。alpha 是特征能量（keV）；小于 0.1 时整列写 0。
void Cion(std::span<const double> si, std::span<double> so, double alpha);

// 这一步的外强迫。sunlon_rad 是整条纬带共用的太阳磁经度（弧度），
// 即 sunloc_apex 写进 sunlons(:) 的那个数。
// wei05loc 盖掉 aurora_cons 的几何量。能量通量（alfa/e/h）仍由 power 决定。
struct AuroraGeometry {
  std::array<double, 2> theta0{};
  std::array<double, 2> offa{};
  std::array<double, 2> dskofa{};
  std::array<double, 2> phid{};
  std::array<double, 2> rrad{};
};

struct AuroraForcing {
  double power = 0;
  double ctpoten = 0;
  double by_imf = 0;
  bool heelis = false;
  double sunlon_rad = 0;
  // 非空时盖掉 AuroraConsOval 的 theta0/offa/dskofa/phid/rrad。
  const AuroraGeometry* geometry = nullptr;
  // 下面四项默认关，与 aurora.F / input.F 的缺省相同。关着时电离表达式不改。
  bool add_sproton = false;
  bool add_helectron = false;
  bool use_cion = false;
  bool saps = false;
  // kp 未写时是 1e36。SAPS 在那种情况下用 GPI 的 fkp；没有 GPI 时按模块初值 0。
  double kp = 1.0e36;
  const SapsTable* saps_table = nullptr;
  // getamie 的地理能量与通量。ekvg/efxg 的 j 从 0 起，Fortran 的 efxg(i,lat)
  // 落在下标 lat * nlonp1 + (i-1)。aurbound 是 hem * nlon + (i-1)。
  bool amie = false;
  const double* amie_ekvg = nullptr;
  const double* amie_efxg = nullptr;
  const double* amie_aurbound = nullptr;
  int amie_nlonp1 = 0;
  std::array<double, 2> amie_crad{};
  std::array<double, 2> amie_phida{};
  double amie_hpi_south = 0;
  double amie_hpi_north = 0;
  // #ifdef GAMERA，写在 AMIE 块之后，所以两者都开时以这份为准。
  // geng/gflx 与 alfa 同一套经纬下标，[(lat-1)*nlonp4 + (i-1)]。
  bool gamera = false;
  const double* gamera_geng = nullptr;
  const double* gamera_gflx = nullptr;
};

// aurora_cons 的最终椭圆：AuroraConsOval 加上 Weimer 几何与 AMIE 的覆盖。
// 历史里的 e1/e2/h1/h2 与 colath 的 crit1/crit2 都要用这一份，不能各算一遍。
[[nodiscard]] AuroraOval ResolveAuroraOval(const AuroraForcing& forcing);

// colath.F 的临界余纬（度）。非 GAMERA、非 AMIE 时用两半球 theta0 的平均现算；
// AMIE 在 aurora_cons 里固定 35/40；GAMERA 用极光共纬，crit2 只加 10°。
[[nodiscard]] std::array<double, 2> AuroraCriticalDegrees(
    const AuroraOval& oval, bool gamera, double aurllb_n_deg,
    double aurllb_s_deg);

// dynamics.F:264 的 aurora。读 itp 的 o2/o1/he/xnmbar/scht 与无时间维的 n2，
// 把极光电离加进 work 的 qo2p/qop/qn2p/qnp/qtef（qrj 与 qinite 已经写过的那一份），
// 并把 qteaur 写到 work->qteaur，留给 settei 的上边界热流。
//
// AMIE 打开时用 ekvg/efxg 换掉 alfa/flux，并用 crad/phida 重算椭圆。
// GAMERA 在 AMIE 之后用 geng/gflx 再盖掉 alfa/flux，并重算 eflux。
// SAPS 在 saps 为真且 Kp 落在 [0, 9] 时，按 subaur_drift 加到 ui/vi（m/s→cm/s）。
// add_sproton / add_helectron 加进 qsum；use_cion 用 cion 换掉 aion。
// |地理纬度| < 30° 不算 aurora_ions，但 qteaur 每个纬度都写。
// 磁纬/磁经取 SampleOplusMagnetic 的整网格（模型经度，含周期列）。
void ApplyAurora(const DerivedConstants& constants, const Grid& grid,
                 State& state, int time_level, const OplusMagnetic& magnetic,
                 const AuroraForcing& forcing, int lev0, int lev1, int lon0,
                 int lon1, int lat0, int lat1, ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_AURORA_H_
