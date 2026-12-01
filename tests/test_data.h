// 测试共享层：常量、一天算例网格、参考数据定位与 NetCDF 工具。
// 只在 tests/ 内被复用，避免每个 test_*.cc 重复定义 PI、网格规格、RAII 句柄。
#ifndef TIEGCM_TESTS_TEST_DATA_H_
#define TIEGCM_TESTS_TEST_DATA_H_

#include <netcdf.h>

#include <cmath>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "grid.h"
#include "input.h"

namespace tiegcm::testing {

inline constexpr double kPi = 3.14159265358979323846;

// 把 size 个进程拆成接近正方形的 ntask_lat × ntask_lon，并按 halo.cc 的
// rank = rank_lat * ntask_lon + rank_lon 反推本进程的坐标。
// 拆不成（如质数进程数）时返回空，调用方 GTEST_SKIP。
struct MpiDecomposition {
  int ntask_lon = 1;
  int ntask_lat = 1;
  int rank_lon = 0;
  int rank_lat = 0;
};

inline std::optional<MpiDecomposition> Decompose(int size, int rank) {
  for (int lat = static_cast<int>(std::sqrt(static_cast<double>(size)));
       lat >= 1; --lat) {
    if (size % lat != 0) {
      continue;
    }
    const int lon = size / lat;
    return MpiDecomposition{lon, lat, rank % lon, rank / lon};
  }
  return std::nullopt;
}
inline constexpr double kRtd = 180.0 / kPi;  // 弧度 -> 度
inline constexpr double kDtr = kPi / 180.0;  // 度 -> 弧度
inline constexpr double kCoordinateTolerance = 1e-10;

// 参考数据路径。默认指向一天算例，环境变量可覆盖；缺失时调用方 GTEST_SKIP。
const std::string& ConfigPath();
bool ConfigAvailable();
std::expected<Input, std::string> LoadTestInput();
// 参考数据是否齐备：源历史存在即视为一天算例可用。
bool InputReady(const Input& input);
const std::filesystem::path& ScratchDir();  // 构建目录下的可写临时目录
const std::string& WeimerCoeffsPath();
// 仓库内 pin 的官方 IGRF 系数文件（IAGA V-MOD 文本格式）。
const std::string& IgrfCoeffsPath();

// apxparm 的一天算例网格（2.5°x2.5°，nres_grid=5）。
// 加载失败返回错误；调用方应先确认 ConfigAvailable()。
std::expected<Grid, std::string> LoadOneDayGrid();

// 只读 NetCDF 文件的 RAII 句柄。
class NetcdfFile {
 public:
  explicit NetcdfFile(const std::filesystem::path& path);
  ~NetcdfFile();

  NetcdfFile(const NetcdfFile&) = delete;
  NetcdfFile& operator=(const NetcdfFile&) = delete;

  [[nodiscard]] bool Ok() const { return error_.empty(); }
  [[nodiscard]] const std::string& Error() const { return error_; }
  [[nodiscard]] int Id() const { return ncid_; }

 private:
  int ncid_ = -1;
  std::string error_;
};

// 维度长度；维度不存在返回 false。
bool DimensionLength(const NetcdfFile& file, const char* name, size_t* length);

// 变量 id；变量不存在返回 -1。
int VariableId(const NetcdfFile& file, const std::string& name);

// 整型量：读整个变量。
std::expected<std::vector<int>, std::string> ReadIntVariable(
    const NetcdfFile& file, const std::string& name);

// 双精度量：读整个变量，或读一个超平面（start/count 语义同 nc_get_vara_double）。
std::expected<std::vector<double>, std::string> ReadDoubleVariable(
    const NetcdfFile& file, const std::string& name,
    std::span<const size_t> start = {}, std::span<const size_t> count = {});

}  // namespace tiegcm::testing

#endif  // TIEGCM_TESTS_TEST_DATA_H_
