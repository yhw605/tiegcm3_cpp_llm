#ifndef TIEGCM_FORCING_BGRDDATA_H_
#define TIEGCM_FORCING_BGRDDATA_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace tiegcm {

// SABER/WINDII-HRDI background lower boundary (bgrd_data.F). Supports 2.5 deg
// grid only (file lon/lat dims must match the model, otherwise Fortran calls
// shutdown).
// File layout (reader/writer contract; see rd_bgrddata start/count and GSWM):
// variable dimension order in file is (time, nmonth, lat, lon) -- matching GSWM
// reference files, which reverses in the Fortran API to (lon,lat,nmonth,time).
// File bytes have lon fastest; whole-array nc_get_var_double reads this byte
// order directly, and at() indexes with Fortran strides.
// Unit conversion happens on read (matching Fortran's *100 before
// interpolation for bit-identity): Z: m -> cm; UN/VN: m/s -> cm/s; TN: K.
struct BgrdTable {
  int nlon = 0;
  int nlat = 0;
  // [(h*12 + m)*nlat + j]*nlon + i (0-based; m=0..11, h=0..23).
  // Matches Fortran column-major (lon,lat,nmonth,time) byte order in file (lon
  // fastest), read directly by whole-array nc_get_var_double.
  std::vector<double> z, t, u, v;
};

[[nodiscard]] std::expected<BgrdTable, std::string> LoadBgrddata(
    const std::filesystem::path& file, int nlon, int nlat);

// Three-stage linear interpolation over month/hour/day from mk_bgrddata (no
// file I/O; loading happens once at init). iday is the folded day-of-year
// (sharing tide_time.day with Hough); hour/minute/second come from
// modeltime(2/3/4). Returns four [nlonp4 x nlat] fields including longitude
// halos (periodic copy matching mp_periodic_f2d: [0,1]<-[nlon,nlon+1],
// [nlon+2,nlon+3]<-... etc.). File column c (0-based) maps to model column
// c+2 (interior 2..nlon+1); latitudes copy by direct index.
struct BgrdField {
  std::vector<double> z, t, u, v;  // size nlonp4*nlat, C order [j*nlonp4+i]
};

[[nodiscard]] std::expected<BgrdField, std::string> InterpBgrddata(
    const BgrdTable& table, int iday, int hour, int minute, int second,
    int nlonp4);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_BGRDDATA_H_
