#ifndef TIEGCM_ELECTRODYNAMICS_DYNAMO_INTEGRALS_H_
#define TIEGCM_ELECTRODYNAMICS_DYNAMO_INTEGRALS_H_

#include <algorithm>
#include <expected>
#include <string>
#include <vector>

namespace tiegcm {

// pdynamo 场线积分链（`pdynamo.F` 的 fieldline_integrals + complete_integrals）。
//
// 输入是已重网格到磁坐标的 3D/2D 场（`dynamo_inputs`/`magdyn`/`lamdas` 的产物，
// 对应检查点 8e/8f），输出是喂给 8i-1 `AssembleDynamoCoefficients` 的
// zigm11/zigm22/zigmc/zigm2（以及供 8i-4 rhspde 用的 rim1/rim2、供 MAGE 耦合
// 的 zigm1），全部在全磁网格 (nmlonp1 × nmlat) 上、已折叠到北半球并周期化。
//
// 本移植为**串行/全局**形式：原 Fortran 用 MPI 把磁网格分到各子域，
// `mp_mageq_jpm1`/`mp_magpole_2d`/`mp_mag_foldhem`/`mp_mag_periodic_f2d` 只是
// 跨子域的取数/折叠/周期填充；在全局数组上它们退化为直接索引（见 .cc）。
// mage_ucurrent 与 mag2geo_2d 不进电位解。电流在 current_density 的
// MageNeutralCurrent，地理三场由 dynamo_driver 用现成的磁→地理路由写出。
//
// 索引约定：1-based i=1..nmlonp1（经度，第 nmlonp1 列 = 第 1 列周期）、
// j=1..nmlat（j=1 南极、j=nmlath=(nmlat+1)/2 磁赤道、j=nmlat 北极）、
// k=1..nmlev（自 mlev0 起的层）。

// 磁纬行窗口：np>1 时七个三维磁场量与 `zpot_mag` 只持有本 rank 真会读的那几行，
// 而不是整域 97 行——整域那份每步要 memset/缺页 27.8 MB，实测每 rank 0.02 秒
// （20 号 §6.61 的 `x_scatter`）。窗口 = 磁纬带 `[j_first, j_first+j_band-1]`，
// 赤道行落在带外时作为末行附加（`eq_slot`）。默认构造是**整域恒等**（串行与单测）。
struct MagWindow {
  int j_first = 0;   // 0 = 整域恒等
  int j_band = 0;    // 带内行数
  int eq_slot = -1;  // 带外赤道行的行号；-1 = 赤道行在带内（或不适用）

  [[nodiscard]] int rows() const {
    return j_first == 0 ? 0 : j_band + (eq_slot >= 0 ? 1 : 0);
  }
  // j（1 起）在窗口里的行号（0 起）。带外的赤道行走 eq_slot。
  [[nodiscard]] int slot(const int j, const int jeq) const {
    if (j_first == 0) return j - 1;
    if (eq_slot >= 0 && j == jeq) return eq_slot;
    return j - j_first;
  }
};

// fieldline_integrals + complete_integrals 的全部输入。
struct DynamoIntegralInput {
  int nmlat = 0;            // 3*2^nres+1
  int nmlon = 0;            // 5*2^(nres-1)
  int nmlev = 0;            // 层数 = mlev1-mlev0+1（>=2）
  double r0 = 0.0;          // R_E + h0（参考高度处的磁半径，km）
  double re = 0.0;          // 地球半径（km）
  bool current_pg = false;  // 是否叠加压强梯度电流 je1pg/je2pg

  std::vector<double> ylatm;  // nmlat：磁纬（rad）

  // 3D 磁场量，行主序 [(slot(j)-1... 见 mag_window)*nmlonp1+(i-1)]*nmlev + (k-1)：
  // 行号由 `mag_window` 给出，默认整域恒等，np>1 时只带本 rank 要读的那几行。
  MagWindow mag_window;
  std::vector<double> ped_mag;     // σ_p
  std::vector<double> hal_mag;     // σ_h
  std::vector<double> adotv1_mag;  // u_e1（东向风×B 项）
  std::vector<double> adotv2_mag;  // u_e2
  std::vector<double> zpot_mag;    // 位势高度（rrm = re + zpot_mag）
  std::vector<double> je1pg_mag;   // 压强梯度电流（current_pg 时用）
  std::vector<double> je2pg_mag;

  // 2D 磁几何量，行主序 (j-1)*nmlonp1+(i-1)。
  std::vector<double> sini_mag;    // sin I_m
  std::vector<double> adota1_mag;  // d_1^2/D 因子
  std::vector<double> adota2_mag;  // d_2^2/D 因子
  std::vector<double> a1dta2_mag;  // d_1*d_2/D 因子
  std::vector<double> be3_mag;     // B_e3

  // 磁赤道值，行主序 (i-1)*nmlev+(k-1)。
  std::vector<double> ped_meq;
  std::vector<double> hal_meq;
  std::vector<double> adotv1_meq;
  std::vector<double> adotv2_meq;
  std::vector<double> je1pg_meq;
  std::vector<double> je2pg_meq;

  // complete_integrals 的 corfac 缩放系数（consdyn，检查点 8d/8e），nmlat。
  std::vector<double> rcos0s;  // cos(theta_0)/cos(theta_a)
  std::vector<double> dt1dts;  // d theta_1 / d theta_s
};

// 七个 2D 场，均 (nmlonp1 × nmlat) 行主序 [(j-1)*nmlonp1+(i-1)]。
struct DynamoIntegralFields {
  std::vector<double> zigm11;  // Σ_φφ/|sin I_m|
  std::vector<double> zigm22;  // Σ_λλ·|sin I_m|
  std::vector<double> zigmc;   // Σ_c
  std::vector<double> zigm2;   // Σ_h
  std::vector<double> rim1;    // K_(m φ)^D/|sin I_m|
  std::vector<double> rim2;    // ±K_(m λ)^D
  std::vector<double> zigm1;   // int σ_p ds（MAGE 耦合用）

  // complete_integrals 缓存的两组取数（rhspde 复用，对应 pdynamo 模块数组
  // feq_jpm1/fpole_jpm2）。字段序 f=1..7 同上（zigm11,zigm22,zigmc,zigm2,
  // rim1,rim2,zigm1）。
  // feq_jpm1：nmlonp1*2*7，[((i-1)*2+(b-1))*7+(f-1)]；b=1 磁赤道+1、b=2 赤道-1
  //   （fieldline 原值，未经 corfac/折叠）；列 nmlonp1 = 列 1（周期）。
  std::vector<double> feq_jpm1;
  // fpole_jpm2：nmlonp1*4*7，[((i-1)*4+(b-1))*7+(f-1)]；b=1:j2、2:j3、
  //   3:j(nmlat-1)、4:j(nmlat-2)（corfac 缩放之后取）。
  std::vector<double> fpole_jpm2;
};

// 沿场线积分（每半球逐纬），再做赤道/极值补齐、corfac 缩放、南北折叠、周期化、
// 北半球 zigmc 变号。失败返回错误串（尺寸不符等）。
// before_fold 非空时，在南北折叠之前把七个二维场拷出去。current.F90 的
// noso_coef 读的就是这一份（pdynamo.F:1613 的 gather 在 foldhem 之前）。
[[nodiscard]] std::expected<DynamoIntegralFields, std::string>
DynamoFieldlineIntegrals(const DynamoIntegralInput& in,
                         DynamoIntegralFields* before_fold = nullptr);

// 逐磁纬列的 fieldline 累加段，只写 jb..je（含端点）那些行的 7 份二维数组
// （zigm11/zigm22/zigmc/zigm2/zigm1/rim1/rim2），其余格子保持调用方写入的原值。
// 带与带之间没有依赖，所以 np>1 时每个 rank 只累加自己那条磁纬带，原始结果再用一次
// Allgatherv 拼回（一份是 nmlonp1×nmlat，约 63 KB）。**不含** complete_integrals 的
// 磁纬带的划分：size 个 rank 分 nmlat 行，rank 拿 [j_first, j_last]（含端点）。
// 两处必须用同一份算法——PrepareDynamoInputs 按它决定「把哪个带的重网格结果发给谁」，
// DynamoFieldlineIntegrals 按它决定自己累加哪几行。size<=1 时是整域。
struct DynamoMagBand {
  int j_first = 1;
  int j_last = 0;  // 0 表示到 nmlat（整域）
};

[[nodiscard]] inline DynamoMagBand DynamoMagBandFor(const int size,
                                                    const int rank,
                                                    const int nmlat) {
  DynamoMagBand b;
  if (size <= 1) {
    b.j_first = 1;
    b.j_last = nmlat;
    return b;
  }
  const int chunk = (nmlat + size - 1) / size;
  b.j_first = 1 + rank * chunk;
  b.j_last = std::min(nmlat, b.j_first + chunk - 1);
  if (b.j_first > nmlat) {
    b.j_first = 1;
    b.j_last = 0;
  }
  return b;
}

// 赤道/两极折叠——那一段要整域的行，拼回之后再由各 rank 自己跑一遍。
void DynamoFieldlineRawBand(const DynamoIntegralInput& in, int jb, int je,
                            DynamoIntegralFields* out);

// rhspde（pdynamo.F:1672-1819）：由 rim1/rim2 及缓存取数算 PDE 右端 rhs。
struct DynamoRhsInput {
  int nmlat = 0, nmlon = 0;
  double r0 = 0.0;  // R_E + h0（km）；rhs 末尾乘 r0*1e3（km 换成米）
  std::vector<double> rim1, rim2;      // (nmlonp1 × nmlat) 折叠后终值
  std::vector<double> feq_jpm1;        // nmlonp1*2*7
  std::vector<double> fpole_jpm2;      // nmlonp1*4*7
  std::vector<double> rcos0s, dt1dts;  // nmlat（consdyn）
};

// 返回 rhs_nhem：(nmlonp1 × nmlat) 行主序，北半球（j>=jlateq）有值、南半球为 0
// （与 pdynamo rhspde 的 nhem 索引约定一致）。失败返回错误串。
[[nodiscard]] std::expected<std::vector<double>, std::string> DynamoRhs(
    const DynamoRhsInput& in);

// gather_pdyn（pdynamo.F:1863-1885）的 rhs 转移：把 nhem 索引的 rhs_nhem 重排到
// 南半球索引的 rhs_glb（即装配网格序：行 1=磁赤道 … 行 nmlat0=北极，其余为 0）。
// 这正是 8i-1 AssembleDynamoCoefficients 读取的 rhs_glb 布局。
[[nodiscard]] std::vector<double> RhsNhemToGlb(
    const std::vector<double>& rhs_nhem, int nmlat, int nmlon);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_DYNAMO_INTEGRALS_H_
