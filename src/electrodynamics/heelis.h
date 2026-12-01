#ifndef TIEGCM_ELECTRODYNAMICS_HEELIS_H_
#define TIEGCM_ELECTRODYNAMICS_HEELIS_H_

#include <array>
#include <span>

namespace tiegcm {

// aurora.F 的 aurora_cons 里 heelis 专用的参数。
// 下标 0 = 南半球（Fortran isouth=1），1 = 北半球（inorth=2）。全部为弧度或伏特。
// 这些量只依赖 ctpoten 与 byimf，与 hemispheric power 无关：power 只进极光
// 椭圆（e1/e2/h1/h2/rrad），那部分随极光加热一步再移植。
struct HeelisParams {
  std::array<double, 2> theta0;   // 对流反转边界（rad）
  std::array<double, 2> offc;     // 对流相对磁极向 0 MLT 的偏移（rad）
  std::array<double, 2> dskofc;   // 对流向 18 MLT 的偏移，随 By（rad）
  std::array<double, 2> phid;     // 日侧对流入口（rad）
  std::array<double, 2> phin;     // 夜侧对流入口（rad）
  std::array<double, 2> psim;     // 晨侧胞最大电位（V）
  std::array<double, 2> psie;     // 昏侧胞最小电位（V）
  std::array<double, 2> pcen;     // 对流中心电位（V）
  std::array<double, 2> phidp0;   // 日侧入口正侧曲率（rad）
  std::array<double, 2> phidm0;   // 日侧入口负侧曲率（rad）
  std::array<double, 2> phinp0;   // 夜侧入口正侧曲率（rad）
  std::array<double, 2> phinm0;   // 夜侧入口负侧曲率（rad）
  std::array<double, 2> rr1;      // 对流随半径的指数衰减
};

// aurora_cons 的非 AMIE 分支里与 heelis 有关的部分。
// ctpoten 单位 kV，byimf 单位 nT。heelis 为真时对 byloc 施加 [-11, 7] 限幅，
// 与 potential_model == 'HEELIS' 一致。
[[nodiscard]] HeelisParams AuroraConsHeelis(double ctpoten, double byimf,
                                            bool heelis);

// heelis.F 的 potm + flwv32。
// ylatm(nmlat)、ylonm(nmlon+1) 是磁网格纬/经度（弧度），sunlon 是太阳磁经度
// （弧度）。phihm 是 (nmlon+1)*nmlat 的列主序输出，单位 V，下标 (i,j) 在
// (j-1)*(nmlon+1)+(i-1)。|ylatm| <= π/6 处置 0；末列 = 首列（经度周期）。
void HeelisPotential(const HeelisParams& params, std::span<const double> ylatm,
                     std::span<const double> ylonm, double sunlon,
                     std::span<double> phihm);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_HEELIS_H_
