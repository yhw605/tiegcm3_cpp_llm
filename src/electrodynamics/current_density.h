#ifndef TIEGCM_ELECTRODYNAMICS_CURRENT_DENSITY_H_
#define TIEGCM_ELECTRODYNAMICS_CURRENT_DENSITY_H_

#include <expected>
#include <string>
#include <vector>

namespace tiegcm {

// current.F90 的 noso_coef + noso_crrt。只在 current_kq>0 时调用。
//
// 电导是折叠半球之前的整域场（pdynamo.F:1613 的 gather 在 foldhem 之前）。
// 二维场经度最快，[(j-1)*(nmlon+1)+(i-1)]，j=1 南极、j=nmlat 北极。
// phim 是高纬混合之后的 phim2d。
//
// r0 与调用方同一长度单位。length_to_m 把它换成米：Fortran 的厘米用 1e-2，
// 这条链的千米用 1e3。两者乘出来都是 r0[m]，等于源码里的 r0*1e-2。
struct ConductanceCurrentInput {
  int nmlat = 0;
  int nmlon = 0;
  double r0 = 0.0;
  double length_to_m = 1.0e-2;
  std::vector<double> zigm11, zigm22, zigmc, zigm2, rim1, rim2, phim;
  std::vector<double> ylatm, dt0dts, rcos0s;
};

struct ConductanceCurrent {
  std::vector<double> jqr;  // nscrrt，向上电流，A/m^2
};

[[nodiscard]] std::expected<ConductanceCurrent, std::string>
ConductanceCurrentFromPotential(const ConductanceCurrentInput& in);

// noso_crdens。三维场 k 最快，k=1 是 mlev0，k=nmlev 是 mlev1。
// ed1/ed2 是 pthreed 的 ed13d/ed23d（V/m）。zpot 与 r0/re/h0 同一长度单位。
struct ShellCurrentInput {
  int nmlat = 0;
  int nmlon = 0;
  int nmlev = 0;
  double r0 = 0.0;
  double re = 0.0;
  double h0 = 0.0;
  double length_to_m = 1.0e-2;
  bool current_pg = false;
  std::vector<double> jqr;
  std::vector<double> ped, hall, adotv1, adotv2, je1pg, zpot, ed1, ed2;
  std::vector<double> adota1, a1dta2, be3, sini, ylatm;
};

struct ShellCurrent {
  std::vector<double> je1, je2;      // (nmlon+1)*nmlat*nmlev，k 最快
  std::vector<double> kqphi, kqlam;  // (nmlon+1)*nmlat
};

[[nodiscard]] std::expected<ShellCurrent, std::string> ShellCurrentDensity(
    const ShellCurrentInput& in);

// mage_coupling.F 的 mage_ucurrent。rim1/rim2 是折叠前的整域场，不含经度晕区，
// 布局 [(j-1)*(nmlon+1)+(i-1)]。单任务晕区按 mp_mag_halos 补：i=0 取第 nmlon
// 列，i=nmlonp1+1 取第 2 列。北极分母用 cs(0)，即 mlat0=1 时的晕区纬度。
// 周期列在导数之后写成第 1 列（多任务那次接收；重网格丢掉这一列）。
// r0 与调用方同一长度。dfac = r0*length_to_m，等于源码 r0[cm]*1e-2。
// 这条链的千米用 1e3。
[[nodiscard]] std::expected<std::vector<double>, std::string>
MageNeutralCurrent(const std::vector<double>& rim1,
                   const std::vector<double>& rim2, int nmlon, int nmlat,
                   double r0, double length_to_m);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_CURRENT_DENSITY_H_
