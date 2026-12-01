#ifndef TIEGCM_ELECTRODYNAMICS_DYNAMO_PTHREED_H_
#define TIEGCM_ELECTRODYNAMICS_DYNAMO_PTHREED_H_

#include <algorithm>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "dynamo_integrals.h"

namespace tiegcm {

// pdynamo 的 `pthreed`（pdynamo.F:1990-2529）——由 2D 电位 phim2d 沿场线垂直
// 插值出 3D 电场。串行/全局形式：原 `mp_mag_jslot`（跨子域取所需纬度）在全局数组
// 上退化为直接索引（jslot∈[1,nmlat-1]、jslot+1∈[2,nmlat] 恒在域内），
// `mp_magpoles`/`mp_mag_halos`/`mp_mag_periodic_f2d` 退化为极值/周期直接取数。
//
// 步骤：
//   1) 2D 电场 ed1/ed2/ephi/elam（调用 DynamoEField2D，pthreed:2056-2196）；
//   2) 对每个 (i,j,k)（j=2..nmlat-1、i=1..nmlon）由 zpotm3d 求足点磁纬
//      thetam=acos(sqrt((re+zpot0)/(re+zpotk))*cos λm)，经 table(:,2) 反查 θ0，
//      定位到 ylatm 网格行 jslot 与权重 qslot，在**固定经度**（pslot=0、islot=i）
//      对 phim2d/ed1/ed2/ephi/elam 做纬度线性插值，得 phim3d/ed13d/ed23d/
//      ephi3d/elam3d；elam3d 再乘 fac_elam=tan(λm)/tan(thetam*sym)；
//   3) 极点：phim3d 取经向均值 phims/phimn，ed13d/ed23d/ephi3d 取 2D 极值，
//      elam3d(南)=ed2*r0m、elam3d(北)=-ed2*r0m；
//   4) emz3d=-(phim3d(k+1)-phim3d(k-1))（k=2..nmlev-1），顶/底层复制邻层；
//   5) 经度周期：列 nmlonp1 = 列 1。
//
// 索引约定同 DynamoEField*：i=1..nmlonp1、j=1..nmlat（1 南极、nmlath 赤道、
// nmlat 北极）、k=1..nmlev（1 = mlev0 参考底层）。2D 行主序
// [(j-1)*nmlonp1+(i-1)]；3D [((j-1)*nmlonp1+(i-1))*nmlev+(k-1)]。
// ESMF mag2geo_3d 与地理 ex/ey/ez 输出属对外耦合，按取舍不实现。

struct PthreedInput {
  int nmlat = 0, nmlon = 0, nmlev = 0;
  double re = 0.0;             // 地球半径（与 zpotm3d 同单位）
  double r0 = 0.0;             // R_E+h0；极elam3d 乘 r0*1e-2
  std::vector<double> phim2d;  // (nmlonp1 × nmlat) 行主序，列 nmlonp1=列 1
  std::vector<double>
      zpotm3d;  // 见 zpot_window：默认整域 (nmlonp1×nmlat×nmlev)
  // 生产路径上 zpot 由 `PrepareDynamoInputs` 按磁纬窗口交付，这里就是那份窗口；
  // 空窗口 = 整域恒等（串行与单测）。
  MagWindow zpot_window;
  std::vector<double> ylatm;   // nmlat（弧度）
  std::vector<double> dt0dts;  // nmlat
  std::vector<double> dt1dts;  // nmlat
  std::vector<double> rcos0s;  // nmlat
  std::vector<double> table2;  // 91：consdyn table(:,2)
};
// `phim3d` 是生产链唯一有人读的输出。其余五场三维量与那四场 2D 电场只是 Fortran
// `pthreed` 的同名量：串行口 `DynamoPthreed` 全部产出（逐场对拍用），分布式口
// `DynamoPthreedDistributed` 一律留**空**——判据就是 `ed13d.empty()`（20 号 §6.99）。
struct PthreedOutput {
  std::vector<double> phim3d, ed13d, ed23d, ephi3d, elam3d,
      emz3d;                                 // 各 (nmlonp1 × nmlat × nmlev)
  std::vector<double> ed1, ed2, ephi, elam;  // 各 (nmlonp1 × nmlat) 2D 电场
  std::span<const double> phim3d_view;       // 非空时直指共享窗口，省去整场拷贝
};
[[nodiscard]] std::expected<PthreedOutput, std::string> DynamoPthreed(
    const PthreedInput& in);

// 第 2 段按磁纬分给各 rank；拼回只拼 `phim3d`——生产路径上六个三维输出有读者的只有它
// （电位写模型层、以及 `DynamoEField3D` 现算地理电场那三路），所以分布式口连算都不算
// 其余五场。
// 每个格子的表达式与串行版相同，结果逐位一致；np=1 时退化为串行。
// 带用的是**整条链共用的那一条** `DynamoMagBandFor`（整域 1..nmlat 均分）：本段只读
// 同列的 zpot（`jslot`/`jslot+1` 取的是二维量，每个 rank 整域持有），所以带一致才能
// 让 `PrepareDynamoInputs` 的窗口交付正好覆盖它要读的行。
// （原先它自己按内部行 2..nmlat-1 均分，与积分那条带不同——把交付表照积分带发时
// np16 的 POTEN 差到峰值的 6.4%，21 号第 1 节、20 号 §6.61。）
// keep_electric 为真时照串行口把 ed13d/ed23d 留在每个秩的本带上，再按 phim3d
// 同一条带拼回整域。默认仍留空（20 号 §6.99）。
[[nodiscard]] std::expected<PthreedOutput, std::string>
DynamoPthreedDistributed(const PthreedInput& in, bool keep_electric = false);
[[nodiscard]] std::expected<void, std::string> DynamoPthreedDistributedInto(
    const PthreedInput& in, bool keep_electric, PthreedOutput* out,
    bool allow_shared_view = false);

// 上面那两步的入口，按磁纬行区间切开：`PthreedInterior` 把区间夹到 2..nmlat-1，
// `PthreedFinish` 只收尾区间内的行（极点行 1/nmlat、`emz3d`、周期列）。
// `DynamoPthreedDistributed` 与逐位护网
// `PthreedTest.BandsStitchIntoTheWholeDomainBitForBit` 用的就是这两行的这个次序。
void PthreedInterior(const PthreedInput& in, int j_begin, int j_end,
                     PthreedOutput* out);
void PthreedFinish(const PthreedInput& in, PthreedOutput* out, int j_first,
                   int j_last);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_DYNAMO_PTHREED_H_
