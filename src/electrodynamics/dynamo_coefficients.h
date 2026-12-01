#ifndef TIEGCM_ELECTRODYNAMICS_DYNAMO_COEFFICIENTS_H_
#define TIEGCM_ELECTRODYNAMICS_DYNAMO_COEFFICIENTS_H_

#include <expected>
#include <string>
#include <vector>

#include "mag_grid.h"

namespace tiegcm {

// pdynamo 系数装配（`pdynamo.F` 的 stencils 链 + `colath.F`）。
//
// 因为 8h 用 Eigen SparseLU 直接解替代了 mudpack 多重网格，这里只装配**最细
// 网格**的未修改 9 点模板 `cofum` 与右端 `c0(:,:,10)`——多重网格 cee 的粗层
// （cnm/ceee/多级 stencmd）不再需要。解满足 `cofum·φ = c0(:,:,10)`（mudpack
// isolve=2 的收敛点，见 pdynamo.F solver 的残差式）。修正模板 c0(:,:,1:9)
// 仅供 mudpack 松弛加速，不进解，故不装配。
//
// 纬度约定（与 8h PotentialSystem 一致）：装配网格 j=1..nmlat0（1-based），
// j=1 磁赤道、j=nmlat0 北极。htrpex 把 zigm_glb 的南半球行 1..49（南极→赤道）
// 翻转到 j=1..49（赤道→极），pfrac/phihm  likewise 赤道→北极。
//
// 经度：nmlon0=nmlonp1=nmlon+1=81，第 81 列是第 1 列的周期副本；9 点模板按
// 周期 nmlon=80 回绕（与 8h 一致）。

// colath.F 的极光椭圆参数（来自 aurora 模块；非 GAMERA 分支）。
struct AuroralOvalParams {
  double theta0_n = 0.0, theta0_s = 0.0;  // theta0(1),theta0(2) [rad]
  double offc_n = 0.0, offc_s = 0.0;      // offc(1),offc(2) [rad]
  double dskofc_n = 0.0, dskofc_s = 0.0;  // dskofc(1),dskofc(2) [rad]
  // aurora.F 在 iamie>0 时把 crit 固定成 35° 和 40°，不再用 theta0 现算。
  bool amie_crit = false;
  // colath.F 的 GAMERA 分支。aurllb 是度。开着时盖过 amie_crit。
  bool gamera_crit = false;
  double aurllb_n_deg = 0;
  double aurllb_s_deg = 0;
};

// colath：dynamo 方程在北半球各磁格点的 fractional presence pfrac。
// 返回 nmlonp1*nmlat0，行主序 [(j*nmlonp1+i)]，i=0..nmlonp1-1、j=0..nmlat0-1
// （j=0 赤道 → j=nmlat0-1 北极）。pfrac∈[0,1]：低纬=1（纯 dynamo）、
// 高纬=0（纯电位模型），过渡带线性。
[[nodiscard]] std::vector<double> Colath(const MagneticGrid& grid,
                                         double sunlon_rad,
                                         const AuroralOvalParams& oval);

// stencils 链的输入：gather 到全局的场线积分量与高纬电位。
struct DynamoCoeffInput {
  // 下列均为 (nmlonp1 × nmlat) 行主序 [(jj*nmlonp1+i)]，jj=0..nmlat-1
  // （jj=0 南极、jj=nmlath-1 赤道、jj=nmlat-1 北极）。
  std::vector<double> zigm11_glb;  // Σ_φφ·cosθ0
  std::vector<double> zigm22_glb;  // Σ_λλ/cosθ0
  std::vector<double> zigmc_glb;   // Σ_c
  std::vector<double> zigm2_glb;   // Σ_2
  std::vector<double> rhs_glb;     // PDE 右端（rhspde 产出）
  std::vector<double> phihm;       // 高纬电位（8g），单位 V
};

struct DynamoCoeffOutput {
  int nmlon0 = 0, nmlat0 = 0, nmlonp1 = 0, nmlat = 0;
  // cofum：nmlon0*nmlat0*9，行主序 [(j*nmlon0+i)*9+slot]，slot 0..8 对应
  // Fortran cofum(:,:,1..9)：0=E,1=NE,2=N,3=NW,4=W,5=SW,6=S,7=SE,8=center。
  std::vector<double> cofum;
  // c0rhs：nmlon0*nmlat0 = c0(:,:,10)，行主序 [j*nmlon0+i]。
  std::vector<double> c0rhs;
  // pfrac：nmlonp1*nmlat0，行主序 [(j*nmlonp1+i)]。
  std::vector<double> pfrac;
};

// 装配最细网格系数。grid 提供 nmlat/nmlon/ylatm/ylonm；sunlon_rad=sunlons(1)；
// oval 为极光椭圆参数。失败返回错误串（输入尺寸不符等）。
[[nodiscard]] std::expected<DynamoCoeffOutput, std::string>
AssembleDynamoCoefficients(const MagneticGrid& grid, const DynamoCoeffInput& in,
                           double sunlon_rad, const AuroralOvalParams& oval);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_DYNAMO_COEFFICIENTS_H_
