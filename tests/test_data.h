// Shared test utilities: constants, one-day run grid, reference data paths, and NetCDF helpers.
// Reused only inside tests/ to avoid duplicating PI, grid specs, and RAII handles in each test_*.cc.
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

// Factor size processes into a near-square ntask_lat x ntask_lon grid and invert
// halo.cc's rank = rank_lat * ntask_lon + rank_lon to get this rank's coordinates.
// Returns nullopt if unfactorable (e.g. prime process count); caller does GTEST_SKIP.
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
inline constexpr double kRtd = 180.0 / kPi;  // rad -> deg
inline constexpr double kDtr = kPi / 180.0;  // deg -> rad
inline constexpr double kCoordinateTolerance = 1e-10;

// Reference data paths. Default to the one-day run, overridable via env vars; caller does GTEST_SKIP when missing.
const std::string& ConfigPath();
bool ConfigAvailable();
std::expected<Input, std::string> LoadTestInput();
// Whether reference data is ready: one-day run is considered available if the source history exists.
bool InputReady(const Input& input);
const std::filesystem::path& ScratchDir();  // writable scratch directory under the build directory
const std::string& WeimerCoeffsPath();
// Official IGRF coefficient file pinned in the repository (IAGA V-MOD text format).
const std::string& IgrfCoeffsPath();

// One-day run grid for apxparm (2.5°x2.5°, nres_grid=5).
// Returns an error on failure; caller should check ConfigAvailable() first.
std::expected<Grid, std::string> LoadOneDayGrid();

// RAII handle for a read-only NetCDF file.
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

// Dimension length; returns false if the dimension does not exist.
bool DimensionLength(const NetcdfFile& file, const char* name, size_t* length);

// Variable ID; returns -1 if the variable does not exist.
int VariableId(const NetcdfFile& file, const std::string& name);

// Integer variable: read the entire variable.
std::expected<std::vector<int>, std::string> ReadIntVariable(
    const NetcdfFile& file, const std::string& name);

// Double-precision variable: read the entire variable or a hyperslab (start/count match nc_get_vara_double).
std::expected<std::vector<double>, std::string> ReadDoubleVariable(
    const NetcdfFile& file, const std::string& name,
    std::span<const size_t> start = {}, std::span<const size_t> count = {});

}  // namespace tiegcm::testing

#endif  // TIEGCM_TESTS_TEST_DATA_H_
