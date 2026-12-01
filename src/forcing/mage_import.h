#ifndef TIEGCM_FORCING_MAGE_IMPORT_H_
#define TIEGCM_FORCING_MAGE_IMPORT_H_

#include <expected>
#include <span>
#include <string>
#include <vector>

namespace tiegcm {

// import_mage 在收到 REMIX 缓冲之后做的那一段（mage_coupling.F:145-181），
// 再加上 process_import 的周期边界和极光共纬（190-312）。
//
// gvar 是 Fortran gvar2d(nlatp2, nlonp1, 2)，纬度最快：
//   ((v-1)*nlonp1 + (i-1))*nlatp2 + (j-1)，v=1 能量、v=2 通量。
// avar 是 avar2d(nmlat, nmlonp1, 2)，磁纬最快：
//   ((v-1)*nmlonp1 + (i-1))*nmlat + (j-1)，v=1 电位（kV）、v=2 数通量。
// 函数内部做单位换算：能量 ×0.5（平均能 → 特征能），电位 ×1e3（kV → V）。
// 通量不换算。
//
// geng/gflx 是 (nlonp4 × nlat)，[(j-1)*nlonp4 + (i-1)]，i 含晕区。
// apotm/aflxm 是 (nmlonp1 × nmlat)，[(j-1)*nmlonp1 + (i-1)]。
// aurllb_n/s 是度。数通量阈值是 1e7，不是注释里的 1e6。
struct MageImport {
  std::vector<double> geng;
  std::vector<double> gflx;
  std::vector<double> apotm;
  std::vector<double> aflxm;
  double aurllb_n = 0;
  double aurllb_s = 0;
};

[[nodiscard]] std::expected<MageImport, std::string> ImportMage(
    int nlon, int nlat, int nmlon, int nmlat, std::span<const double> gvar,
    std::span<const double> avar, std::span<const double> gmlat_deg);

// 一个时间帧的耦合快照。变量 gvar(mix, lonp1, latp2)、avar(mix, mlonp1, mlat)，
// mix=2，最后一维最快，与上面的缓冲相同。缺文件或维长对不上就返回错误。
[[nodiscard]] std::expected<MageImport, std::string> LoadMageSnapshot(
    const std::string& path, int nlon, int nlat, int nmlon, int nmlat,
    std::span<const double> gmlat_deg);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_MAGE_IMPORT_H_
