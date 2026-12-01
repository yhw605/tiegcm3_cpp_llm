#ifndef TIEGCM_ELECTRODYNAMICS_APEX_MATH_H_
#define TIEGCM_ELECTRODYNAMICS_APEX_MATH_H_

#include <array>
#include <cmath>
#include <expected>
#include <string>

#include "apex.h"
#include "igrf.h"

namespace tiegcm {

// apex.F90 里生产路径实际用到的三块小内核（Apex-A）：subsol、solgmlon、dypol。
// 不碰 IGRF 表（C++ 的 IgrfTable::Sample/ApexCoefficients 已经是 cofrm 的
// 逐位对照实现，gb/gv 由调用方按日期取好传进来）。返回类型沿用 apex.h 的
// 公开结构，Apex-C 的 C++ 后端直接复用同一套签名。
// dypol：由 gb(2),gb(3),gb(4)（C++ 数组下标 1,2,3；0 是占位）求偶极轴。
// re 取模块值 6371.2 km，rtd 取 45/atan(1)（与模块内赋值逐字一致）。
[[nodiscard]] DipolePole DipolePoleFromGb(double g2, double g3, double g4);

// 度 ↔ 弧度：rtd = 45/atan(1)（模块内赋值），dtr = 1/rtd。
[[nodiscard]] inline double ApexRadiansToDegrees() {
  return 45.0 / std::atan(1.0);
}
[[nodiscard]] inline double ApexDegreesToRadians() {
  return 1.0 / ApexRadiansToDegrees();
}

// dipapx/fndapx 读的偶极几何（apex_sub 里由 dypol 结果推导，不直接来自 cofrm）。
struct ApexDipoleGeometry {
  double colat_deg = 0.0;  // 地磁偶极余纬（度）
  double elon_deg = 0.0;   // 地磁偶极东经（度）
  double ctp = 0.0;        // cos(余纬)
  double stp = 0.0;        // sin(余纬)
};

// apex_sub: ctp=cos(clat*dtr)，stp=sqrt(1-ctp^2)。输入用 DipolePole 的
// colat/elon（dypol 的输出），不要直接用 cofrm 的中间量。
[[nodiscard]] ApexDipoleGeometry MakeDipoleGeometry(const DipolePole& pole);

// convrt/gd2cart（Apex-B）：大地 ↔ 地心坐标。req 取模块值 6378.16 km
//（注意不是 re=6371.2，dipapx 的 a 用 req）。
// 只搬调用点实际用的 iflag=1/2/3（iflag=4 无调用者，见头注释）。
struct CylindricalPoint {
  double rho_km = 0.0;  // 距地轴距离
  double z_km = 0.0;    // 赤道面上方高度
};
[[nodiscard]] CylindricalPoint GeodeticToCylindrical(double gdlat_deg,
                                                     double alt_km);
struct GeocentricPoint {
  double glat_deg = 0.0;  // 地心纬度（度）
  double r_km = 0.0;      // 地心距
};
[[nodiscard]] GeocentricPoint GeodeticToGeocentric(double gdlat_deg,
                                                   double alt_km);
struct GeodeticPoint {
  double gdlat_deg = 0.0;
  double alt_km = 0.0;
};
// convrt(iflag=3)：圆柱 -> 大地（迭代级数，逐字移植）。
[[nodiscard]] GeodeticPoint CylindricalToGeodetic(double rho_km, double z_km);
inline void GeoToCartesian(double gdlat_deg, double glon_deg, double alt_km,
                           double* x_km, double* y_km, double* z_km) {
  const CylindricalPoint cyl = GeodeticToCylindrical(gdlat_deg, alt_km);
  const double ang = glon_deg * ApexDegreesToRadians();
  *x_km = cyl.rho_km * std::cos(ang);
  *y_km = cyl.rho_km * std::sin(ang);
  *z_km = cyl.z_km;
}

// feldg(iflag=1)：地理点 (gdlat,glon,alt) 的 IGRF 场（北/东/下，高斯）与 |B|。
// feldg(iflag=2)：地心直角（单位 Re）的场（x/y/z 分量，高斯）与 |B|。
// feldg(iflag=3)：同 2 的位置，gb 换成 gv（电位系数），babs 换成电位
//   (b·x)*re*0.1。g/gv 是模块 gb/gv（含占位下标 0，共 kApexCoefSize 个）。
struct GeoField {
  double north = 0.0;
  double east = 0.0;
  double down = 0.0;
  double magnitude = 0.0;
};
struct CartField {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  double magnitude = 0.0;
};
[[nodiscard]] GeoField IgrfGeodetic(
    double gdlat_deg, double glon_deg, double alt_km,
    const std::array<double, kApexCoefSize>& gb);
[[nodiscard]] CartField IgrfCartesian(
    double x_re, double y_re, double z_re,
    const std::array<double, kApexCoefSize>& gb);
[[nodiscard]] double IgrfPotential(double x_re, double y_re, double z_re,
                                   const std::array<double, kApexCoefSize>& gv);

// dipapx：局地场定近似 apex 半径与经度。bhor==0 时按原文返回 alon=0、a=1e34。
struct DipoleApexApprox {
  double a = 0.0;     // apex 半径，1 + h_A/R_eq
  double alon = 0.0;  // apex 经度（度）
};
[[nodiscard]] DipoleApexApprox DipoleApex(double gdlat_deg, double gdlon_deg,
                                          double alt_km, double bnorth,
                                          double beast, double bdown,
                                          const ApexDipoleGeometry& dipole);

// fint：过三点的二次插值。
[[nodiscard]] inline double QuadInterp(double a1, double a2, double a3,
                                       double a4, double a5, double a6,
                                       double a7) {
  return ((a2 - a3) * (a7 - a2) * (a7 - a3) * a4 -
          (a1 - a3) * (a7 - a1) * (a7 - a3) * a5 +
          (a1 - a2) * (a7 - a1) * (a7 - a2) * a6) /
         ((a1 - a2) * (a1 - a3) * (a2 - a3));
}

// itrace 的 Adams 追踪状态（模块 y/yp/yapx/nstp/ds/sgn/bx,by,bz,bb 全收进来，
// 不用 COMMON）。单位沿用 linapx：y 以 km 计，ds 是 km 步长。
struct TracerState {
  double y[3] = {0.0, 0.0, 0.0};   // 当前点（地心直角，km）
  double yp[3] = {0.0, 0.0, 0.0};  // 上一步的点（km）
  double yapx[3][3] = {};          // 最近三步的点（yapx[i][j]，i 分量、j 步号）
  double bx = 0.0, by = 0.0, bz = 0.0;  // 当前点场方向（高斯，模为 bb）
  double bb = 0.0;                      // |B|
  double sgn = 1.0;                     // 追踪方向
  double ds = 0.0;                      // 步长（km）
  int nstp = 0;                         // 已完成的步数（调用方每步前+1）
  // itrace 内部 SAVE 量：Adams 系数分母与 yploc 历史（首步由 ds 现算）。
  double d2 = 0.0, d6 = 0.0, d12 = 0.0, d24 = 0.0;
  double yploc[3][4] = {};
};

// itrace 单步：iapx=1 继续，=2 表示刚越过 apex。yapx/yp/nstp/ds/sgn/bx,by,bz,bb
// 全是显式状态；调用方（linapx 对应段）负责每步前填场、步后 nstp++。
[[nodiscard]] int ItraceStep(TracerState* state);

// fndapx：apex 已越过后，用三步插值定 apex 高度与坐标。
// yapx 是追踪到的最后三步（列优先 yapx(i,j)），alt/zmag 是起点的高度与 z 分量
// （zmag 定 alat 符号）。a<1 时拒绝（Fortran 是 STOP）。
struct ApexCrossing {
  double a = 0.0;     // (req+apex 高度)/req
  double alat = 0.0;  // apex 纬度（度，带起点半球符号）
  double alon = 0.0;  // apex 经度（度）
};
[[nodiscard]] std::expected<ApexCrossing, std::string> FindApex(
    const double yapx[3][3], double alt_km, double zmag,
    const std::array<double, kApexCoefSize>& gb,
    const ApexDipoleGeometry& dipole);

struct SubsolarPoint {
  double lat_deg = 0.0;  // 日下点地理纬度（度）
  double lon_deg = 0.0;  // 日下点地理经度（度，-180..180）
};

// subsol：日期时间 -> 日下点。年份超出 [1601,2100] 时拒绝
//（Fortran 是 STOP，这里走 expected）。
[[nodiscard]] std::expected<SubsolarPoint, std::string> SubsolarPointAt(
    int year, int day_of_year, int hour, int minute, double second);

// solgmlon：地理 (xlat,xlon) 与偶极极点 (colat,elon) -> 地磁偶极经度（度）。
// atan2 原样返回 [-180,180]，不另做回绕。
[[nodiscard]] double SoloGmlon(double xlat_deg, double xlon_deg,
                               double colat_deg, double elon_deg);

// trilin：三线性插值及其对三个方向的偏导（与 Fortran 的逐项对应）。
// u 按 Fortran 列优先的 2x2x2 块传：u[(i-1) + 2*(j-1) + 4*(k-1)]。
struct TrilinResult {
  double fu = 0.0;
  double dfudx = 0.0;  // 对 i（x 方向）
  double dfudy = 0.0;  // 对 j（y 方向）
  double dfudz = 0.0;  // 对 k（z 方向）
};
[[nodiscard]] TrilinResult Trilinear(const double u[8], double xi, double yj,
                                     double zk);

// intrp：在 apex 网格表里对 (glat,glon,alt) 做三线性插值，并按
// dfxdth=-dfxdn*rtd/dlat 等缩放成对度/公里的偏导。找不到包围盒时返回错误
//（Fortran 写 stdout 并置 ier=1，这里走 expected）。
struct InterpResult {
  double fx = 0.0, fy = 0.0, fz = 0.0, fv = 0.0;
  double dfxdth = 0.0, dfydth = 0.0, dfzdth = 0.0, dfvdth = 0.0;
  double dfxdln = 0.0, dfydln = 0.0, dfzdln = 0.0, dfvdln = 0.0;
  double dfxdh = 0.0, dfydh = 0.0, dfzdh = 0.0, dfvdh = 0.0;
};
[[nodiscard]] std::expected<InterpResult, std::string> InterpField(
    const std::vector<double>& x, const std::vector<double>& y,
    const std::vector<double>& z, const std::vector<double>& v, int nlat,
    int nlon, int nalt, const std::vector<double>& gplat,
    const std::vector<double>& gplon, const std::vector<double>& gpalt,
    double glat_deg, double glon_deg, double alt_km);

// adpl：伪偶极分量加回到 x,y,z,v 及其偏导数（intrp 之后调，逐字对应）。
struct ApexField {
  double fx = 0.0, fy = 0.0, fz = 0.0, fv = 0.0;
  double dfxdth = 0.0, dfydth = 0.0, dfzdth = 0.0, dfvdth = 0.0;
  double dfxdln = 0.0, dfydln = 0.0, dfzdln = 0.0, dfvdln = 0.0;
};
[[nodiscard]] ApexField AddDipole(ApexField field, double glat_deg,
                                  double glon_deg,
                                  const ApexDipoleGeometry& dipole);

// linapx 的单点追踪（apex_sub 里去掉 cofrm/dypol/vmp 的那一段）：
// 起点 (gdlat,glon,alt)，输出 apex 高度/纬度/经度与起点场（高斯，与 linapx
// 一致；nT 换算（×1e5）是 apex_sub 的事，mka 不用场值，只用 zdown 的符号）。
struct TracedPoint {
  double aht = 0.0;
  double alat = 0.0;
  double alon = 0.0;
  double xmag = 0.0;  // 北向，高斯
  double ymag = 0.0;  // 东向，高斯
  double zmag = 0.0;  // 下向，高斯
  double fmag = 0.0;  // |B|，高斯
};
[[nodiscard]] std::expected<TracedPoint, std::string> TraceFieldLine(
    double gdlat_deg, double gdlon_deg, double alt_km,
    const std::array<double, kApexCoefSize>& gb,
    const ApexDipoleGeometry& dipole);

// apex_mka：整张地理网格逐点追踪，装配 x/y/z/v 四张表（C 序 [lat][lon][alt]）。
// cofrm/dypol 由调用方完成（gb/gv 与 dipole 已备好），这里不再调。
// kpol 极区行直接抄 lon=0 那一列；glatmx/glatmn 按原文取。
struct ApexTables {
  int nlat = 0, nlon = 0, nalt = 0;
  std::vector<double> glat, glon, galt;
  std::vector<double> x, y, z, v;
  double glatmx = 0.0, glatmn = 0.0;
};
[[nodiscard]] std::expected<ApexTables, std::string> BuildApexTables(
    const std::array<double, kApexCoefSize>& gb,
    const std::array<double, kApexCoefSize>& gv,
    const ApexDipoleGeometry& dipole, double vp,
    const std::vector<double>& gplat, const std::vector<double>& gplon,
    const std::vector<double>& gpalt);

// ---- Apex-D：apex_mall 装配链 ----

// intrp/adpl 之后 x,y,z,v 的地测梯度（东/北/上，1/km）。数组下标 0=东，
// 与 Fortran 的 (1,2,3)=(east,north,up) 对应。
struct FieldGrads {
  std::array<double, 3> x{}, y{}, z{}, v{};
};

// gradxyzv：地测东/北/上三向梯度。cth=sin(glat*dtr)，sth=cos(glat*dtr)
// （adpl 的命名陷阱，照抄）。dh 系 intrp 直出（不进 adpl），单独传。
// 常数 40680925/272340/40408585 取原文
// 字面值（req**2 舍入与 req**2*E2），不要用 req 重算。
[[nodiscard]] FieldGrads GradXyzV(double alt_km, double cth, double sth,
                                  const ApexField& field, double dfxdh,
                                  double dfydh, double dfzdh, double dfvdh);

// grapxyzv：极区重算的东向梯度（只动 [0] 分量）。返回 x,y,z,v 的东向值。
[[nodiscard]] std::array<double, 4> GradEastNearPole(double alt_km, double cth,
                                                     double sth, double dfxdln,
                                                     double dfydln,
                                                     double dfzdln,
                                                     double dfvdln);

// gradlpv：由 x,y,z,v 及其梯度求场与 apex 纬度/经度梯度。vp 是偶极电位幅值
// (T.m)，bo=vp*1e6。clm>1 时 Fortran 是 STOP，这里走 expected。
// b 单位 nT；角度输出为度。
struct GradLpvResult {
  double xlatm_deg = 0.0;
  double alon_deg = 0.0;
  double vmp = 0.0;  // T.m
  double qdlat_deg = 0.0;
  double clm = 0.0;
  double r3_2 = 0.0;
  std::array<double, 3> grclm{}, clmgrp{}, rgrlp{}, b{};
};
[[nodiscard]] std::expected<GradLpvResult, std::string> GradLpv(
    double hr_km, double alt_km, double fx, double fy, double fz, double fv,
    const FieldGrads& grads, double vp);

// basevec：Richmond 基向量。输入输出与原文逐字对应（b 也按 east,north,up）。
struct BaseVecResult {
  double bmag = 0.0;  // nT
  double sim = 0.0;
  double si = 0.0;
  double f = 0.0;
  double d = 0.0;
  double w = 0.0;
  std::array<double, 3> bhat{}, d1{}, d2{}, d3{}, e1{}, e2{}, e3{};
  std::array<double, 2> f1{}, f2{};
};
[[nodiscard]] BaseVecResult BaseVec(double hr_km, double xlatm_deg,
                                    const std::array<double, 3>& grclm,
                                    const std::array<double, 3>& clmgrp,
                                    const std::array<double, 3>& rgrlp,
                                    const std::array<double, 3>& b_nt,
                                    double clm, double r3_2);

// setmiss 的填充值（模块参数 xmiss）。
constexpr double kApexMissing = -32767.0;

// gm2gc：中心偶极初猜（准偶极→地心）。注意原文用的是去掉 elon 的 gmlon
// （只在最后加回 elon），且回绕只有 gclon<-180 一档——逐字照抄。
struct GeocentricGuess {
  double glat_deg = 0.0;
  double glon_deg = 0.0;
};
[[nodiscard]] GeocentricGuess DipoleToGeoGuess(
    double qdlat_deg, double qdlon_deg, const ApexDipoleGeometry& dipole);

// apex_q2g：准偶极反变换（apex_mall 的功能逆）。20 步牛顿迭代，
// 收敛判据 dist2<=precise（7.6e-11）；intrp 无包围盒时 Fortran 是 STOP，
// 这里走 expected；20 步不收敛返回 {0,0,ier=1}（Fortran 的 gdlat/gdlon
// 保持初值 0，不返回最后迭代点）。
// qdlat==±90 精确命中时按原文挪开 sqrt(precise)*rtd。
[[nodiscard]] std::expected<GeoPoint, std::string> QuasiDipoleToGeo(
    const ApexTables& tables, const ApexDipoleGeometry& dipole,
    double qdlat_deg, double qdlon_deg, double alt_km);

struct ApexMallResult {
  ApexPoint point;  // intrp 无包围盒时全填 kApexMissing（setmiss），ier=1
  int ier = 0;
};

// apex_mall：单点 modified-apex 全量。tables 是 BuildApexTables 的输出
// （或等价表），dipole/vp 由调用方备好。极区（|glat| 越过 glatmx/mn）走
// glatx 重算东向梯度分支，与原文一致。
[[nodiscard]] std::expected<ApexMallResult, std::string> ApexMall(
    const ApexTables& tables, const ApexDipoleGeometry& dipole, double vp,
    double glat_deg, double glon_deg, double alt_km, double hr_km);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_APEX_MATH_H_
