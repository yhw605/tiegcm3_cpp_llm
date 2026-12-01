#ifndef TIEGCM_ELECTRODYNAMICS_DYNAMO_H_
#define TIEGCM_ELECTRODYNAMICS_DYNAMO_H_

#include <expected>
#include <string>
#include <vector>

#include "dynamo_coefficients.h"
#include "dynamo_integrals.h"
#include "dynamo_pthreed.h"
#include "mag_grid.h"
#include "potential_solver.h"

namespace tiegcm {

// pdynamo 端到端编排（pdynamo.F 的 pdynamo 本体，约 141–271 行）。
//
// 输入已经在磁网格上（`dynamo_inputs` 的地理→地磁重网格属 ESMF，不在这里）。
// 顺序：fieldline_integrals + complete_integrals → rhspde → gather_pdyn 的
// rhs 重排 → stencils 装配 → PotentialSolver → highlat_poten → pthreed。
//
// `pefield` 不在这条链里。advance 在本步 pdynamo 之前调用它，用的是上一步的
// phim3d。三维微分与 mag2geo 在 dynamo_coupling。zpotm3d 为空时 pthreed 用
// integrals.zpot_mag（已钳到 90 km）；给了未钳的那一份就用它。
//
// 索引：2D 场经度最快，[(j-1)*(nmlon+1)+(i-1)]，j=1 南极、j=nmlat 北极，
// 第 nmlon+1 列 = 第 1 列。pfrac 是赤道→北极，长度 nmlonp1*nmlat0。
// PotentialSolver 不要周期列（nmlon 列）；北极 Dirichlet = phihm 的北极行。
// 极点 pfrac=0 时，这与 stenmd 化成的极行方程 φ=phihm 一致。

// highlat_poten（pdynamo.F:1935-1987）。rim 是求解器解的全纬镜像（已含周期列）。
// 南半球（含赤道）：
//   phim2d(i,j) = rim(i,j) + (1-pfrac(i,js))*(phihm(i,j)-phihm(i,jn))
//   jn = nmlat-j+1，js = nmlath-j+1（pfrac 的赤道→极下标）。
// 北半球（不含赤道）保持 rim：北半球高纬电位已经通过 stenmd 进了方程。
// fac=1（mod_heelis 为假）。返回 (nmlon+1)*nmlat 的 phim2d。
[[nodiscard]] std::expected<std::vector<double>, std::string>
BlendHighLatPotential(int nmlat, int nmlon, const std::vector<double>& rim,
                      const std::vector<double>& pfrac,
                      const std::vector<double>& phihm);

// RunPdynamo 的磁网格输入。integrals 的 re/r0/zpot 必须同一单位
// （几何用 km；rhs 末尾乘 r0*1e3 换成米，等于 Fortran cm 的 r0*1e-2）。
// dt0dts 只供 pthreed，积分链不用。
struct PdynamoInput {
  DynamoIntegralInput integrals;
  std::vector<double> zpotm3d;  // 未钳的高度（km）；空则用 integrals.zpot_mag
  std::vector<double> dt0dts;   // nmlat
  std::vector<double> phihm;    // (nmlon+1)*nmlat，南极→北极，单位 V
  double sunlon_rad = 0.0;
  AuroralOvalParams oval;
  // current.F90：折叠前的电导算 JQR，再用壳层电导算 JE/KQ。默认关，
  // 打开后 pthreed 会把 ed13d/ed23d 留住。
  bool current_kq = false;
};

struct PdynamoOutput {
  DynamoCoeffOutput coeffs;     // 含周期列的 cofum / c0rhs / pfrac
  PotentialSolution potential;  // phi：nmlon*nmlat0；phi_full：nmlon*nmlat
  std::vector<double> phim2d;   // 高纬混合后，(nmlon+1)*nmlat
  PthreedOutput pthreed;
  // current_kq 时才有。jqr/kqphi/kqlam 是 (nmlon+1)*nmlat；
  // je1/je2 与 ed13d 同布局，k 最快。
  std::vector<double> jqr, je1, je2, kqphi, kqlam;
  // 钳过 90 km 的磁位势高度（千米），整域。次历史 ZMAG 用它，顶层由写出方填 spval。
  std::vector<double> zmag;
  // 折叠前的 zigm1/zigm2，以及 mage_ucurrent 的 nsrhs。mag2geo_2d 的源。
  // 布局与 phim2d 相同。发电机步都会留下，不只 current_kq。
  std::vector<double> zigm1, zigm2, nsrhs;
};

// magnetic_electric 为真时走串行 pthreed，把 ed13d/ed23d 一并留下（次历史的
// ED1/ED2）。默认仍走分布式口，那两场留空，phim3d 与串行逐位相同。
[[nodiscard]] std::expected<PdynamoOutput, std::string> RunPdynamo(
    const MagneticGrid& grid, const PdynamoInput& in,
    bool magnetic_electric = false);
[[nodiscard]] std::expected<void, std::string> RunPdynamoInto(
    const MagneticGrid& grid, const PdynamoInput& in, bool magnetic_electric,
    PdynamoOutput* out, bool allow_shared_phim3d = false);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_DYNAMO_H_
