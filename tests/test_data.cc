#include "test_data.h"

#include <cstdlib>
#include <format>
#include <utility>

namespace tiegcm::testing {

namespace {

constexpr GridSpec kOneDayGridSpec = {
    .dlat_deg = 2.5,
    .dlon_deg = 2.5,
    .dlev = 0.25,
    .zibot = -7,
    .zitop = 7,
    .nres_grid = 5,
    .glon1_deg = -180,
};

}  // namespace

const std::string& ConfigPath() {
  static const std::string path = [] {
    if (const char* env = std::getenv("TIEGCM_TEST_CONFIG"); env != nullptr) {
      return std::string(env);
    }
    return std::string(TIEGCM_DEFAULT_TEST_CONFIG);
  }();
  return path;
}

bool ConfigAvailable() {
  return std::filesystem::exists(ConfigPath());
}

std::expected<Input, std::string> LoadTestInput() {
  return Input::Load(ConfigPath());
}

bool InputReady(const Input& input) {
  return std::filesystem::exists(input.source.file);
}

const std::filesystem::path& ScratchDir() {
  static const std::filesystem::path dir = [] {
    std::filesystem::path p(TIEGCM_TEST_OUTPUT_DIR);
    std::filesystem::create_directories(p);
    return p;
  }();
  return dir;
}

const std::string& WeimerCoeffsPath() {
  static const std::string path = [] {
    if (const char* env = std::getenv("TIEGCM_WEIMER_COEFFS"); env != nullptr) {
      return std::string(env);
    }
    return std::string(TIEGCM_DEFAULT_WEIMER_COEFFS);
  }();
  return path;
}

// Official IGRF coefficient file pinned in the repo; env var may override for another generation comparison.
const std::string& IgrfCoeffsPath() {
  static const std::string path = [] {
    if (const char* env = std::getenv("TIEGCM_IGRF_COEFFS"); env != nullptr) {
      return std::string(env);
    }
    return std::string(TIEGCM_DEFAULT_IGRF_COEFFS);
  }();
  return path;
}

std::expected<Grid, std::string> LoadOneDayGrid() {
  auto grid = Grid::FromSpec(kOneDayGridSpec);
  if (!grid) {
    return std::unexpected(std::format("Grid::FromSpec 失败: {}", grid.error()));
  }
  return std::move(grid);
}

NetcdfFile::NetcdfFile(const std::filesystem::path& path) {
  if (nc_open(path.c_str(), NC_NOWRITE, &ncid_) != NC_NOERR) {
    error_ = "无法打开 " + path.string();
    ncid_ = -1;
  }
}

NetcdfFile::~NetcdfFile() {
  if (ncid_ >= 0) {
    nc_close(ncid_);
  }
}

bool DimensionLength(const NetcdfFile& file, const char* name, size_t* length) {
  int dim_id = 0;
  if (nc_inq_dimid(file.Id(), name, &dim_id) != NC_NOERR) {
    return false;
  }
  return nc_inq_dimlen(file.Id(), dim_id, length) == NC_NOERR;
}

int VariableId(const NetcdfFile& file, const std::string& name) {
  int var_id = 0;
  if (nc_inq_varid(file.Id(), name.c_str(), &var_id) != NC_NOERR) {
    return -1;
  }
  return var_id;
}

std::expected<std::vector<int>, std::string> ReadIntVariable(
    const NetcdfFile& file, const std::string& name) {
  const int var_id = VariableId(file, name);
  if (var_id < 0) {
    return std::unexpected("缺少变量 " + name);
  }
  int ndims = 0;
  if (nc_inq_vardimid(file.Id(), var_id, nullptr) != NC_NOERR ||
      nc_inq_varndims(file.Id(), var_id, &ndims) != NC_NOERR || ndims == 0) {
    return std::unexpected("无法读取 " + name + " 的维度");
  }
  std::vector<int> dim_ids(static_cast<std::size_t>(ndims));
  std::vector<size_t> lengths(static_cast<std::size_t>(ndims));
  nc_inq_vardimid(file.Id(), var_id, dim_ids.data());
  for (int axis = 0; axis < ndims; ++axis) {
    nc_inq_dimlen(file.Id(), dim_ids[static_cast<std::size_t>(axis)],
                  &lengths[static_cast<std::size_t>(axis)]);
  }
  std::size_t count = 1;
  for (const size_t n : lengths) count *= n;
  std::vector<int> values(count);
  if (nc_get_var_int(file.Id(), var_id, values.data()) != NC_NOERR) {
    return std::unexpected("无法读取 " + name);
  }
  return values;
}

std::expected<std::vector<double>, std::string> ReadDoubleVariable(
    const NetcdfFile& file, const std::string& name,
    std::span<const size_t> start, std::span<const size_t> count) {
  const int var_id = VariableId(file, name);
  if (var_id < 0) {
    return std::unexpected("缺少变量 " + name);
  }
  int ndims = 0;
  if (nc_inq_varndims(file.Id(), var_id, &ndims) != NC_NOERR || ndims == 0) {
    return std::unexpected("无法读取 " + name + " 的维度");
  }
  std::vector<size_t> shape(static_cast<std::size_t>(ndims));
  if (!start.empty() && !count.empty()) {
    if (static_cast<int>(count.size()) != ndims) {
      return std::unexpected(name + ": start/count 秩数与变量不符");
    }
    shape = std::vector<size_t>(count.begin(), count.end());
  } else {
    std::vector<int> dim_ids(static_cast<std::size_t>(ndims));
    nc_inq_vardimid(file.Id(), var_id, dim_ids.data());
    for (int axis = 0; axis < ndims; ++axis) {
      nc_inq_dimlen(file.Id(), dim_ids[static_cast<std::size_t>(axis)],
                    &shape[static_cast<std::size_t>(axis)]);
    }
  }
  std::size_t total = 1;
  for (const size_t n : shape) total *= n;
  std::vector<double> values(total);
  const int status =
      start.empty()
          ? nc_get_var_double(file.Id(), var_id, values.data())
          : nc_get_vara_double(file.Id(), var_id, start.data(), count.data(),
                               values.data());
  if (status != NC_NOERR) {
    return std::unexpected("无法读取 " + name);
  }
  return values;
}

}  // namespace tiegcm::testing
