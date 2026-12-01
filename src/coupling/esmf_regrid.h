#ifndef TIEGCM_COUPLING_ESMF_REGRID_H_
#define TIEGCM_COUPLING_ESMF_REGRID_H_

#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>

namespace tiegcm {

struct EsmfDynamoRoutes;
struct RegridMap;
struct RegridMap;

// esmf.F 的两套路由：地理→磁、磁→地理。双线性，极圈用整圈平均。
// 地理源不含周期经度和极点。磁目的网格含周期列。磁源网格去掉周期列。
// 地理目的网格在调用方的矩形两侧各加一个极点行（-90、+90），返回时丢掉。
// 三维场的层是不插值的附加维，k 最快，与 dynamo_inputs 的打包一致。
[[nodiscard]] std::expected<std::shared_ptr<EsmfDynamoRoutes>, std::string>
OpenEsmfDynamoRoutes(int nlon, int nlat, int nmlev, int nmlon, int nmlat,
                     int out_nlon, int out_nlat,
                     std::span<const double> geo_lon_deg,
                     std::span<const double> geo_lat_deg,
                     std::span<const double> mag_lon_deg,
                     std::span<const double> mag_lat_deg,
                     std::span<const double> dest_lon_deg,
                     std::span<const double> dest_lat_deg);

void EsmfGeoToMag(const EsmfDynamoRoutes& routes, int nlev,
                  std::span<const double> src, std::span<double> dst);

// 自有 geo→mag 地图（权重已从 ESMF 反解）。没开自有地图时返回空。
// `dst_nlon` 已设成磁网格行宽，`ApplyRegridRect` 可以只算一段磁纬行。
[[nodiscard]] const RegridMap* EsmfOwnGeoToMag(const EsmfDynamoRoutes& routes);
void EsmfGeoToMag2d(const EsmfDynamoRoutes& routes, std::span<const double> src,
                    std::span<double> dst);
void EsmfMagToGeo(const EsmfDynamoRoutes& routes, int nlev,
                  std::span<const double> src, std::span<double> dst);

// 从**带周期列**的磁网格三维场（((j-1)*nmlonp1+(i-1))*nmlev+(k-1)，i=1..nmlonp1）
// 直接重网格地理矩形的一块，并且只回源场第 `k_first` 起的 `nlev_out` 层：dst 的布局
// 是 ((j-j0)*(i1-i0+1)+(i-i0))*nlev_out+k。i/j 是模型口径的 1 起闭区间，不含 ±90
// 两个极行。自有地图按整球那条路由反解的权重算，只算矩形内的目的点；
// `TIEGCM_OWN_REGRID=0` 时退回「去周期列 + 整域 apply + 抽层」，两者逐位相同
// （同一目的点的权重与切块路由一致，20 号 §6.72/§6.100）。
void EsmfMagToGeoRectFromPadded(const EsmfDynamoRoutes& routes, int i0, int i1,
                                int j0, int j1, int k_first, int nlev_out,
                                std::span<const double> padded_src,
                                std::span<double> dst);
void EsmfMagToGeoRectBatchFromPadded(const EsmfDynamoRoutes& routes, int i0,
                                     int i1, int j0, int j1, int k_first,
                                     int nlev_out, int nfields,
                                     const double* const* srcs,
                                     double* const* dsts);
void EsmfMagToGeo2dBatchFromMag(const EsmfDynamoRoutes& routes, int i0, int i1,
                                int j0, int j1, int nfields,
                                const double* const* srcs, double* const* dsts);

// 二维那条路由（五个静态二维场）自己的权重反解。
int EsmfExtractOwnWeights2d(const EsmfDynamoRoutes& routes, RegridMap* map);

// 临时切换 geo→mag / 磁→地理（含矩形）走不走自有地图，返回切换前的状态。对照工具
// 要拿 ESMF 的 apply 当参照，而自有地图是默认。
bool EsmfSetUseOwn(EsmfDynamoRoutes& routes, bool use_own);

// 从 geo→mag 路由里反解每个目的点的四个双线性权重，填进调用方自己 BuildBilinearMap
// 出来的那张地图；返回成功的点数（越出源纬度范围、要走极点结点规则的那批不填）。
// OpenEsmfDynamoRoutes 在 TIEGCM_OWN_REGRID=1 时自己做这件事；`TIEGCM_REGRID_CHECK`
// 也用它，才能拿「自有地图 + ESMF 的权重」与 ESMF 对拍。
int EsmfExtractOwnWeights(const EsmfDynamoRoutes& routes, RegridMap* map);

// 矩形目的点触及的磁网格源行包络 [jlo,jhi]（1 起，nmlat 封顶，已含 ±2 行
// padding 防 ESMF 边缘单元）。拿不到（矩形路由建失败、支撑集反解失败）返回
// nullopt，调用方算整域。用途：DynamoEField3D 只算本 rank 矩形需要的源行，
// 下游 mag2geo 只读包络行 ⇒ 值逐位相同，零新增通信。
[[nodiscard]] std::optional<std::pair<int, int>> EsmfMagToGeoRectSourceRows(
    EsmfDynamoRoutes& routes, int i0, int i1, int j0, int j1);
// 磁→地理的**目的侧按矩形切开**。整球那条路由在 np>1 是纯浪费：每个 rank 都算完整球
// 的磁→地理，然后只留自己那块矩形（付的人已经是全部 rank，所以切开是严格赚——反例见
// 20 号 §6.72，那里把 3 个 owner 的活摊给 16 个 rank 反而更慢，因为贵的是源侧转置）。
// 矩形用**无周期维**的目的网格：一段经度不是整圈，声明成周期维会让 ESMF 把末列当成首列
// 的副本（并不存在的点）。同一目的点的权重只依赖该点坐标与源网格，所以值逐位不变
// （np16 两步、37 个次历史变量逐位相同实测见 §6.72）。路由按矩形缓存，同一矩形重复
// Open 幂等；i/j 是模型口径的 1 起闭区间，不含 ±90 两个极行。
[[nodiscard]] std::expected<void, std::string> OpenMagToGeoRect(
    EsmfDynamoRoutes& routes, int i0, int i1, int j0, int j1);
// dst 的布局与 EsmfMagToGeo 那份「抽层之前」的一致：[(j-j0)*(i1-i0+1)+(i-i0)]*nlev+k。
// 矩形没 Open 过就抛——那是调用方的编程错，不是运行时条件。
void EsmfMagToGeoRect(const EsmfDynamoRoutes& routes, int i0, int i1, int j0,
                      int j1, int nlev, std::span<const double> src,
                      std::span<double> dst);

}  // namespace tiegcm

#endif  // TIEGCM_COUPLING_ESMF_REGRID_H_
