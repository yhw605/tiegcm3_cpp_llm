#ifndef TIEGCM_FORCING_AMIE_H_
#define TIEGCM_FORCING_AMIE_H_

#include <array>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace tiegcm {

// amie.F 的 getamie。amienh / amiesh 任一非空时 input.F 把 potential_model
// 改成 AMIE，advance.F 用 tiepot 整场盖掉 phihm。半球缺文件时那一侧保持 0，
// 尖点纬度随后仍按 60°–75° 限幅。
//
// 两半球的 year/jday 落在同一块模块数组里，先读北半球再读南半球，南半球
// 盖掉重叠的时间槽。时间插值用的是这块共用日历，不是各自文件里的 jday。

struct AmieHemisphere {
  int ntime = 0;
  int lonp1 = 0;
  int latp1 = 0;
  std::vector<int> year;
  std::vector<int> jday;
  std::vector<double> ut;
  std::vector<double> cusplat;
  std::vector<double> cuspmlt;
  std::vector<double> hpi;
  std::vector<double> pcp;
  // (lon, lat, time)，经度最快。
  std::vector<double> pot;
  std::vector<double> ekv;
  std::vector<double> efx;
};

struct AmieTable {
  AmieHemisphere north;
  AmieHemisphere south;
  bool has_north = false;
  bool has_south = false;
  int lonp1 = 0;
  int latp1 = 0;
  int ithmx = 0;
  int jmxm = 0;
  // 共用日历。长度是两半球时间个数的较大值，缺的槽是 0。
  std::vector<int> jday;
  int year = 0;
  // 模式日超过文件最后一天时 getamie 把 iamie 清零并直接返回，之后的步不再盖。
  bool active = true;
};

struct AmieTargets {
  std::span<const double> ylonm;
  std::span<const double> ylatm;
  int nlon = 0;
  int nlat = 0;
  // 地理晕区上的磁插值基点，Geo(i, j) = j * nlonp1 + (i - 1)，j 从 0。
  // mag2geo 的实参是 im(1,0)，所以子程序的 jg 对应这里的 j = jg - 1。
  std::span<const int> im;
  std::span<const int> jm;
  std::span<const double> dim;
  std::span<const double> djm;
  // 可空。非空时按下标 (lat - 1) * nlonp4 + (i - 1) 读 rlatm，i 是模型经度。
  std::span<const double> rlatm;
  int nlonp4 = 0;
};

struct AmieSample {
  bool active = false;
  std::vector<double> tiepot;
  std::vector<double> tieekv;
  std::vector<double> tieefx;
  // 地理，j = 0 .. nlat+1，经度最快，长度 nlonp1 * (nlat + 2)。
  std::vector<double> potg;
  std::vector<double> ekvg;
  std::vector<double> efxg;
  std::array<double, 2> crad{};
  std::array<double, 2> phida{};
  double hpi_south = 0;
  double hpi_north = 0;
  // 半球最快：hem * nlon + (i - 1)，hem 0 南、1 北。初值 15。
  std::vector<double> aurbound;
};

// 空路径表示该半球不读。两半球的 lon/lat 必须相同。
[[nodiscard]] std::expected<AmieTable, std::string> LoadAmie(
    const std::filesystem::path& north, const std::filesystem::path& south);

// sunlon_deg 是 sunlons 化成的度。ibkg：0 线性时间插值，1 取第一帧，
// 3 取第 241 帧，其余走 amie.F 里把第一帧加 nn 次再除以 nn 的那条。
// 能量通量超过 50 的点会改写表里的 efx，下一步看到的是改过的值。
[[nodiscard]] std::expected<AmieSample, std::string> SampleAmie(
    AmieTable* table, const AmieTargets& targets, int year, int day,
    int ut_seconds, int ibkg, double sunlon_deg);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_AMIE_H_
