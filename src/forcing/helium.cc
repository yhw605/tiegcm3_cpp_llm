#include "helium.h"

#include <netcdf.h>

#include <cstddef>

namespace tiegcm {
namespace {

struct NcFile {
  int id = -1;
  explicit NcFile(const std::filesystem::path& path) {
    if (nc_open(path.c_str(), NC_NOWRITE, &id) != NC_NOERR) id = -1;
  }
  ~NcFile() {
    if (id >= 0) nc_close(id);
  }
  NcFile(const NcFile&) = delete;
  NcFile& operator=(const NcFile&) = delete;
};

std::expected<int, std::string> DimLength(int ncid, const char* name) {
  int dim_id = 0;
  std::size_t length = 0;
  if (nc_inq_dimid(ncid, name, &dim_id) != NC_NOERR ||
      nc_inq_dimlen(ncid, dim_id, &length) != NC_NOERR) {
    return std::unexpected(std::string("氦系数缺少维度 ") + name);
  }
  return static_cast<int>(length);
}

std::expected<void, std::string> ReadVar(int ncid, const char* name,
                                         std::size_t count,
                                         std::vector<double>* out) {
  int var_id = 0;
  if (nc_inq_varid(ncid, name, &var_id) != NC_NOERR) {
    return std::unexpected(std::string("氦系数缺少变量 ") + name);
  }
  out->assign(count, 0.0);
  if (nc_get_var_double(ncid, var_id, out->data()) != NC_NOERR) {
    return std::unexpected(std::string("无法读取氦系数变量 ") + name);
  }
  return {};
}

}  // namespace

std::expected<HeliumCoefs, std::string> LoadHeliumCoefs(
    const std::filesystem::path& path) {
  NcFile file(path);
  if (file.id < 0)
    return std::unexpected("无法打开氦系数文件 " + path.string());

  auto nlat = DimLength(file.id, "lat1");
  if (!nlat) return std::unexpected(nlat.error());
  auto lat2 = DimLength(file.id, "lat2");
  if (!lat2) return std::unexpected(lat2.error());
  auto lat3 = DimLength(file.id, "lat3");
  if (!lat3) return std::unexpected(lat3.error());
  if (*lat2 != *nlat - 1 || *lat3 != *nlat || *nlat < 2) {
    return std::unexpected("氦系数文件的 lat1/lat2/lat3 不匹配");
  }

  HeliumCoefs out;
  out.nlat = *nlat;
  out.nlon = *nlat * 2;
  const std::size_t ncoef = static_cast<std::size_t>(*nlat) *
                            static_cast<std::size_t>(*nlat - 1) * *nlat;
  if (auto err = ReadVar(file.id, "pmn", ncoef, &out.pmn); !err) {
    return std::unexpected(err.error());
  }
  if (auto err = ReadVar(file.id, "zmn", ncoef, &out.zmn); !err) {
    return std::unexpected(err.error());
  }

  const double res = 180.0 / static_cast<double>(*nlat);
  out.glat_deg.resize(*nlat);
  out.glon_deg.resize(out.nlon);
  for (int i = 1; i <= *nlat; ++i) {
    out.glat_deg[i - 1] = -90.0 - res / 2.0 + static_cast<double>(i) * res;
  }
  for (int i = 1; i <= out.nlon; ++i) {
    out.glon_deg[i - 1] = -180.0 + static_cast<double>(i - 1) * res;
  }
  return out;
}

}  // namespace tiegcm
