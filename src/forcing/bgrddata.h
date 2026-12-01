#ifndef TIEGCM_FORCING_BGRDDATA_H_
#define TIEGCM_FORCING_BGRDDATA_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace tiegcm {

// SABER/WINDII-HRDI 背景下边界（bgrd_data.F）。只支 2.5° 网格（文件
// lon/lat 维必须与模式一致，否则 Fortran 那边直接 shutdown）。
// 文件布局（读写双方约定，见 rd_bgrddata 的 start/count + GSWM 实测）：
// 变量维序（文件顺序）是 (time, nmonth, lat, lon)——与 GSWM 参考文件一致，
// Fortran API 反转后正好是代码里的 (lon,lat,nmonth,time)。文件字节 lon 最快，
// nc_get_var_double 整块读回的字节序即此，at() 按 Fortran 步长索引。
// 单位换算在读入时做（与 Fortran 的 *100 一致，先换算后插值，逐位相同）：
// Z: m -> cm；UN/VN: m/s -> cm/s；TN: K 不变。
struct BgrdTable {
  int nlon = 0;
  int nlat = 0;
  // [(h*12 + m)*nlat + j]*nlon + i（0-based；m=0..11，h=0..23）。
  // Fortran (lon,lat,nmonth,time) 列优先在文件里的字节序（lon 最快）；
  // nc_get_var_double 整块读回的字节序即此。
  std::vector<double> z, t, u, v;
};

[[nodiscard]] std::expected<BgrdTable, std::string> LoadBgrddata(
    const std::filesystem::path& file, int nlon, int nlat);

// mk_bgrddata 的月/时/日三段线性插值（不含读文件，读在 init 做一次）。
// iday 是折算后的年积日（与 Hough 共用 tide_time.day）；hour/min/sec 是
// modeltime(2/3/4)。返回 [nlonp4 x nlat] 四张，含经度晕区（周期拷贝与
// mp_periodic_f2d 一致：[0,1]<-[nlon,nlon+1]，[nlon+2,nlon+3]<-... 等）。
// 文件列 c（0-based）对应模式列 c+2（内部列 2..nlon+1），纬度按下标直拷。
struct BgrdField {
  std::vector<double> z, t, u, v;  // 大小 nlonp4*nlat，C 序 [j*nlonp4+i]
};

[[nodiscard]] std::expected<BgrdField, std::string> InterpBgrddata(
    const BgrdTable& table, int iday, int hour, int minute, int second,
    int nlonp4);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_BGRDDATA_H_
