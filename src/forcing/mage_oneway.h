#ifndef TIEGCM_FORCING_MAGE_ONEWAY_H_
#define TIEGCM_FORCING_MAGE_ONEWAY_H_

#include <expected>
#include <span>
#include <string>
#include <vector>

namespace tiegcm {

// ca_receive 在读完 MIX 网格之后用的那份经纬（弧度）。
// lon/lat 是 Fortran (nlon, nlat)，下标 (lat-1)*nlon+(lon-1)。
// 电位、能量、通量是 Fortran (nlat, nlon)，下标 (lon-1)*nlat+(lat-1)。
// 电位已经是伏特（文件里的 kV 在读入时乘 1e3）。
// 第一圈纬度的经度要已经抄成第二圈（ca_init 的 mixlon(:,1)=mixlon(:,2)）。
struct MixGrid {
  int nlon = 0;
  int nlat = 0;
  std::vector<double> lon;
  std::vector<double> lat;
  std::vector<double> pot_n;
  std::vector<double> eng_n;
  std::vector<double> flux_n;
  std::vector<double> pot_s;
  std::vector<double> eng_s;
  std::vector<double> flux_s;
};

// geng/gflx/gpot 是 (nlonp4 × nlat)，[(j-1)*nlonp4+(i-1)]。
// 能量已乘 0.5，geng/gflx 已做 process_import 的周期列。
// gpot 的周期列在 Fortran 里被注释掉，晕区保持 0。
// gpotm 是 (nlonp4 × (nlat+2))，纬度下标 0..nlat+1，只有 1..nlat 被写入。
struct OneWayFields {
  std::vector<double> geng;
  std::vector<double> gflx;
  std::vector<double> gpot;
  std::vector<double> gpotm;
};

// 地理经纬（度，长度 nlon、nlat）转到 SM 后，按 tgcm_search + mix 双线性
// 插到 ting_*，再散到 geng/gflx/gpot/gpotm。时间是 RECALC 的世界时。
[[nodiscard]] std::expected<OneWayFields, std::string> PlaceOneWay(
    const MixGrid& mix, std::span<const double> glon_deg,
    std::span<const double> glat_deg, int year, int iday, int hour, int minute,
    int second);

// getapex.F 里由准偶极反变换得到的地理经纬（度）算出 geo2mag 的 ig/jg/wt。
// 角度按下标 (j-1)*nmlonp1+(i-1)，i 为磁经、j 为磁纬。
struct Geo2MagWeights {
  std::vector<int> ig;
  std::vector<int> jg;
  std::vector<double> wt;
};

[[nodiscard]] std::expected<Geo2MagWeights, std::string> MakeGeo2MagWeights(
    int nlon, int nlat, int nmlon, int nmlat, std::span<const double> gdlat_deg,
    std::span<const double> gdlon_deg);

// mage_pot2mag：gpotm 按上面的权重插到 phihm，再把末列抄成第一列。
// phihm 下标 (j-1)*nmlonp1+(i-1)。
[[nodiscard]] std::expected<std::vector<double>, std::string> Pot2Mag(
    int nlon, int nlat, int nmlon, int nmlat, std::span<const double> gpotm,
    const Geo2MagWeights& weights);

// 根组变量 X/Y（文件维序 lon、lat，各比 MIX 网格多 1）做成 MixGrid 的经纬。
// 电位三场留空，由调用方填。
[[nodiscard]] std::expected<MixGrid, std::string> MixGridFromXY(
    std::span<const double> x, int x_nlon, int x_nlat,
    std::span<const double> y, int y_nlon, int y_nlat);

// 一个 MIX 文件里的步号和 MJD。group 名是 Step#<step_number[k]>。
// 第 1140 号在扫描时跳过；MJD 序列的第 1140 槽抄上一槽，与 StepInfo/StepMJDs 相同。
struct OneWayFile {
  std::string path;
  MixGrid grid;
  int s0 = 0;
  std::vector<int> step_number;
  std::vector<double> mjd;
};

[[nodiscard]] std::expected<OneWayFile, std::string> OpenOneWayFile(
    const std::string& path);

// 按 ca_receive 的日积日比较选出一步，读电位/能量/通量（电位 ×1e3），再 PlaceOneWay。
// iday 是年积日，secs 是当天秒。比较时不用年，与 Fortran 相同。
[[nodiscard]] std::expected<OneWayFields, std::string> SampleOneWay(
    const OneWayFile& file, std::span<const double> glon_deg,
    std::span<const double> glat_deg, int year, int iday, double secs);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_MAGE_ONEWAY_H_
