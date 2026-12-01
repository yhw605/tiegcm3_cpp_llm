#ifndef TIEGCM_ELECTRODYNAMICS_DYNAMO_EFIELD_H_
#define TIEGCM_ELECTRODYNAMICS_DYNAMO_EFIELD_H_

#include <expected>
#include <span>
#include <string>
#include <vector>

namespace tiegcm {

// pdynamo 的电场微分核（磁网格上）。
//
// 两个自足核，均为**串行/全局**形式（原 Fortran 的 mp_mag_halos/mp_magpole_2d/
// mp_magpole_3d/mp_magpoles/mp_mageq_jpm3 在全局数组上退化为直接索引 + 周期/跨极
// 取数）：
//   - `DynamoEField2D`：pthreed（pdynamo.F:2056-2196）由 2D 电位 phim2d 求
//     ed1/ed2/ephi/elam（含极点四邻平均、赤道二次导数）。
//   - `DynamoEField3D`：pefield（pdynamo.F:2565-2673）由 3D 电位 phim3d 求
//     ephi3d/elam3d/emz3d（含极晕点、极点跨极取数）。
// mag2geo 与地理 ex/ey/ez 在 dynamo_coupling，不在这两个核里。
//
// 索引约定：1-based i=1..nmlonp1（第 nmlonp1 列 = 第 1 列周期）、j=1..nmlat
// （j=1 南极、j=nmlath=(nmlat+1)/2 磁赤道、j=nmlat 北极）、k=1..nmlev。
// 2D 场行主序 [(j-1)*nmlonp1+(i-1)]；3D 场 [((j-1)*nmlonp1+(i-1))*nmlev+(k-1)]。

// pthreed 的 2D 电场。输入一律是**借用**（`span`）：这两个核每步都被调一次，
// 装参时再拷一份 4 MB 的 `phim3d` 是纯开销（np16 的 `pack` 那一格 0.0013–0.0020 秒/步
// 就是它，20 号 §6.109），而调用方的数组在整次调用里都活着。
struct EField2DInput {
  int nmlat = 0, nmlon = 0;
  double r0 = 0.0;  // R_E + h0（km）；ed1/ed2 除 r0*1e-2（换米）
  std::span<const double>
      phim2d;  // (nmlonp1 × nmlat) 行主序，列 nmlonp1 = 列 1
  std::span<const double> dt0dts;  // nmlat：d(theta0)/d(theta_s)
  std::span<const double> dt1dts;  // nmlat：d(theta1)/d(theta_s)
  std::span<const double> rcos0s;  // nmlat：cos(theta_0)/cos(theta_a)
};
struct EField2DOutput {
  std::vector<double> ed1, ed2, ephi, elam;  // 各 (nmlonp1 × nmlat)
};
[[nodiscard]] std::expected<EField2DOutput, std::string> DynamoEField2D(
    const EField2DInput& in);

// pefield 的 3D 电场（istep==1 时由 phim3d 直接微分）。
struct EField3DInput {
  int nmlat = 0, nmlon = 0, nmlev = 0;
  std::span<const double> phim3d;  // (nmlonp1 × nmlat × nmlev) 行主序
  std::span<const double> dt0dts;  // nmlat
  std::span<const double> rcos0s;  // nmlat
  // 只算磁纬行 [j_first, j_last]（1 起闭区间）及两极行，其余行输出保持 0。
  // 给 GeographicElectricField 按本 rank 矩形的源行包络裁剪用（下游 mag2geo
  // 只读包络行 ⇒ 逐位相同）；缺省 0/0 = 整域（老调用与单测不动）。
  int j_first = 0;
  int j_last = 0;
};
struct EField3DOutput {
  std::vector<double> ephi3d, elam3d, emz3d;  // 各 (nmlonp1 × nmlat × nmlev)
};
[[nodiscard]] std::expected<EField3DOutput, std::string> DynamoEField3D(
    const EField3DInput& in);
[[nodiscard]] std::expected<void, std::string> DynamoEField3DInto(
    const EField3DInput& in, EField3DOutput* out);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_DYNAMO_EFIELD_H_
