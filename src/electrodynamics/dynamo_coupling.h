#ifndef TIEGCM_ELECTRODYNAMICS_DYNAMO_COUPLING_H_
#define TIEGCM_ELECTRODYNAMICS_DYNAMO_COUPLING_H_

#include <expected>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace tiegcm {

struct EsmfDynamoRoutes;

// pefield / define_phim3d / prepare_phig3d 的重网格。ESMF 双线性加极圈平均。
// 地理源是规则经纬网（glon、glat，不含周期列和极点）。磁网格是曲线坐标，
// 含周期列。mag2geo 的目的点是调用方给的模式经纬矩形（串行时含周期经度，
// 不含地理极点；路由内部补上 ±90° 两行再丢掉）。层的打包与 dynamo_inputs
// 相同：打包层 1 是界面底，模式层 k 在打包层 extra+k。
struct DynamoRegrid {
  std::shared_ptr<EsmfDynamoRoutes> routes;
  int nlon = 0;
  int nlat = 0;
  int nlevp1 = 0;
  int extra = 0;
  int nmlev = 0;
  int nmlon = 0;
  int nmlat = 0;
  int nmlonp1 = 0;
  int out_nlon = 0;
  int out_nlat = 0;
  // 建路由用的坐标留着：自己的双线性地图（`RegridMap`）要按目的行的源足迹切，
  // 这是 ESMF 整场路由给不了的（20 号 §6.65/§6.67）。
  std::vector<double> geo_lon_deg, geo_lat_deg, mag_lon_deg, mag_lat_deg;

  ~DynamoRegrid();
};

// geo_lon/geo_lat 是一维的，长度 nlon、nlat。mag_lon/mag_lat 含周期列，
// 长度 nmlonp1*nmlat。dest_lon/dest_lat 是 mag2geo 的目的点，长度
// out_nlon*out_nlat，按 (j-1)*out_nlon+(i-1) 排。
[[nodiscard]] std::expected<DynamoRegrid, std::string> MakeDynamoRegrid(
    int nlon, int nlat, int nlevp1, int extra, int nmlon, int nmlat,
    int out_nlon, int out_nlat, std::span<const double> geo_lon_deg,
    std::span<const double> geo_lat_deg, std::span<const double> mag_lon_deg,
    std::span<const double> mag_lat_deg, std::span<const double> dest_lon_deg,
    std::span<const double> dest_lat_deg);

// 地理电位（k 最快，i=1..nlon、j=1..nlat、k=1..nlevp1）→ 磁网格 phim3d。
// 界面以下的打包层是 0（pdynamo.F geo2mag_3d 的 fgeotmp）。
[[nodiscard]] std::vector<double> PotentialToMagnetic(
    const DynamoRegrid& map, std::span<const double> poten_geo);

// 目的网格上某个任务要写的那块矩形（含端点，out 网格坐标：i=1..out_nlon、
// j=1..out_nlat）。mag→geo 的重网格只能整场做（ESMF 的路由按整场建），但结果只有
// 自己那块会被写进 State，所以 np>1 时只交换各任务的矩形，不发整域三份场。
struct DynamoRect {
  int i0 = 1, i1 = 1, j0 = 1, j1 = 1;
};

// 磁网格三维场（含周期列，k 最快，长度 nmlonp1*nmlat*nmlev）→ 模式层上的
// 目的矩形。丢掉周期列再 mag2geo，只留下打包层 extra+1 .. extra+nlevp1。
//
// 中间量是三条整域数组（打包前的磁网格 3.9 MB、mag2geo 的全目的网格 5.4 MB、
// 抽层后的 4.9 MB），每步现分配就是 14 MB 的新页——与 20 号 §6.52 在 magpres 上
// 量到的是同一笔开销。所以生产走 Into（缓冲与输出都由调用方持有、按步复用容量），
// 返回值版留给单测与一次性调用。
struct MagneticToModelScratch {
  std::vector<double> compact;  // 磁网格去掉周期列
  std::vector<double> full;     // mag2geo 的全目的网格，nmlev 层
  std::vector<double> model;    // 抽出的 extra+1 .. extra+nlevp1
};

// rect 是本任务要写的那块矩形：np>1 时抽层只抽这块（原来 16 个 rank 各抽一遍整域，
// 每个只用 1/16）。np=1 传整域矩形，输出布局与旧版相同。
void MagneticToModelLevelsInto(const DynamoRegrid& map, DynamoRect rect,
                               std::span<const double> mag3d,
                               MagneticToModelScratch* scratch);

[[nodiscard]] std::vector<double> MagneticToModelLevels(
    const DynamoRegrid& map, std::span<const double> mag3d);

// pefield：DynamoEField3D 之后对 ephi/elam/emz 做 mag2geo。
// ex/ey/ez 的布局与 MagneticToModelLevels 的输出相同。
struct GeographicElectric {
  std::vector<double> ex, ey, ez;
};

[[nodiscard]] std::expected<GeographicElectric, std::string>
GeographicElectricField(const DynamoRegrid& map, DynamoRect rect,
                        std::span<const double> phim3d,
                        std::span<const double> dt0dts,
                        std::span<const double> rcos0s);

// 原地写入版：复用 out->{ex,ey,ez} 容量，避免每步 3 场堆分配与拷贝。
[[nodiscard]] std::expected<void, std::string> GeographicElectricFieldInto(
    const DynamoRegrid& map, DynamoRect rect, std::span<const double> phim3d,
    std::span<const double> dt0dts, std::span<const double> rcos0s,
    GeographicElectric* out);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_DYNAMO_COUPLING_H_
