#ifndef TIEGCM_ELECTRODYNAMICS_REGRID_H_
#define TIEGCM_ELECTRODYNAMICS_REGRID_H_

#include <array>
#include <span>
#include <vector>

namespace tiegcm {

// ESMF 双线性重网格（ESMF 侧是 REGRIDMETHOD_BILINEAR + POLEMETHOD_ALLAVG）在串行全局
// 数组上的实现，geo→mag 与磁→地理两条生产路径默认都走它（`TIEGCM_OWN_REGRID=0` 退回
// ESMF 的 apply）。**权重不靠解析公式**：合成源场跑几次整场 apply，从矩里反解出 ESMF
// 自己的四权重（AttachEsmfWeights / DeriveEsmfWeights），所以与 ESMF 的差在舍入级——
// 2.5°(144×72)→磁网格(81×97) 七场对照最大相对差 1.7e-11（20 号 §6.96–§6.97）。解析
// 公式（下面的 (i0,j0,fx,fy)）只在反解不出支撑集的点上当兜底，改定位规则后用
// `TIEGCM_REGRID_CHECK=1` 复测七场。
//
// 坐标是度。二维坐标按 (j-1)*nlon+(i-1) 排，j 从南到北、i 从西到东。
// 源是规则经纬网时走下标公式；源是曲线网格（磁网格的地理坐标）时在每个
// 源单元里用牛顿法反求双线性参数。目的点纬向落到源网格之外时按 ESMF 的口径处理：
// 把源网格想成在 ±90 各补一个「极点结点」，它的值是那条最外纬圈的整圈平均，然后在这个
// 「最外纬圈两结点 + 两个极点结点」的退化格上取曲面参数——混入整圈平均的份额是那个曲面
// 参数 t，不是越出量的线性比（差 2e-4，混进场值就是 1e-5 量级，§6.97）。
struct RegridMap {
  int src_nlon = 0;
  int src_nlat = 0;
  int n_dst = 0;
  // 每个目的点：pole_row >= 0 表示该点纬向越出源网格，值取 ring_w[d] 倍的源纬圈
  // 平均加上 (1-ring_w[d]) 倍的「钳到该纬圈后按自己经度插值」；否则只用 i0/j0（0 起）
  // 与 fx/fy。东邻、北邻在周期经度上回绕。
  std::vector<int> pole_row;
  std::vector<int> i0, j0;
  std::vector<double> fx, fy;
  std::vector<double> ring_w;
  // 目的点按行排时的行宽（整球那张图 = out_nlon）。0 表示只有 ApplyRegrid 在用。
  int dst_nlon = 0;
  // ESMF 的双线性对曲线目的网格是**按单元**定权的（unfudge 用目的单元的四个角），
  // 接缝那一列我们按点定位的解析规则复现不了。下面的权重是从 ESMF 路由本身反解出来
  // 的（AttachEsmfWeights），非空且首个分量有限时优先用它；极圈环平均那些点留 NaN，
  // 走上面的解析规则。
  std::vector<std::array<double, 4>> esmf_w;
};

// 反解权重要的几个合成源场在目的点上的值（每个 n_dst 个，单层）。源场依次取
// 1、列号、行号、列号×行号、行号平方、列号平方；接缝那一格（i0 是最东一列）的东邻
// 是第 0 列，列号不连续，所以列号类给两套编码（*_a 用 c，*_b 用 (c+1) mod nlon）。
struct WeightMoments {
  std::span<const double> one;
  std::span<const double> col_a, col_b;
  std::span<const double> row;
  std::span<const double> cross_a, cross_b;
  std::span<const double> rowsq;
  std::span<const double> colsq_a, colsq_b;
};

// 用上面那些矩反解每个目的点的四权重 (w00,w10,w11,w01)：在「支撑集恰为
// (i0..i0+1)×(j0..j0+1)」的假设下前四个闭式可解，两个平方矩当**支撑集检验**（对不上
// 就说明 ESMF 的支撑不止这四格，那个点退回解析权重）。越出源纬度范围、要走极点结点
// 规则那批不填，留 NaN。返回成功反解的点数。
int AttachEsmfWeights(RegridMap* map, const WeightMoments& mom);

// 源是曲线网格（磁网格的地理坐标）时没有可用的定位公式——逐个源单元反查在建图时是
// 几十秒的量级。这条把支撑集也从矩里推：两个一阶矩的商就是 `i0+fx`、`j0+fy`，取整即
// 候选格；解出四权重后用两个平方矩检验，不中就再试相邻的候选格与另一种列号编码
// （接缝那一格只在编码 b 下连续）。要求 `map` 已经填好 src_nlon/src_nlat/n_dst，
// i0/j0 由这里写。返回**失败**的点数（失败的点 esmf_w 留 NaN，不能用）。
int DeriveEsmfSupport(RegridMap* map, const WeightMoments& mom);

// src_lon/src_lat 长度 src_nlon*src_nlat。dst 同样按点排，长度 n_dst。
[[nodiscard]] RegridMap BuildBilinearMap(int src_nlon, int src_nlat,
                                         std::span<const double> src_lon_deg,
                                         std::span<const double> src_lat_deg,
                                         std::span<const double> dst_lon_deg,
                                         std::span<const double> dst_lat_deg);

// 只重网格整球地图上的一个矩形（`ApplyRegridRect`）：目的点用模型口径的 1 起闭区间
// i/j 指定，行宽取 `map.dst_nlon`；源数组允许带周期列（`src_stride` > src_nlon，
// 磁网格那份就是 nmlonp1），并且只取第 `k_first` 起的 `nlev_out` 层——目的布局
// ((j-j_first)*(i_last-i_first+1)+(i-i_first))*nlev_out+k。同一目的点的权重与整域
// 一致（20 号 §6.72），所以这既省掉整域 apply，也省掉「整场+抽层」那两趟拷贝。
void ApplyRegridRect(const RegridMap& map, int src_stride, int src_nlev,
                     int k_first, int nlev_out, int i_first, int i_last,
                     int j_first, int j_last, std::span<const double> src,
                     std::span<double> dst);
void ApplyRegridRectBatch(const RegridMap& map, int src_stride, int src_nlev,
                          int k_first, int nlev_out, int i_first, int i_last,
                          int j_first, int j_last, int nfields,
                          const double* const* srcs, double* const* dsts);

// src 的水平点与地图一致，层 k 最快：((j-1)*nlon+(i-1))*nlev+(k-1)。
// nlev=1 就是二维。dst 同布局，点数是 map.n_dst。
void ApplyRegrid(const RegridMap& map, int nlev, std::span<const double> src,
                 std::span<double> dst);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_REGRID_H_
