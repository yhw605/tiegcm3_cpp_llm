#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <vector>

#include "grid.h"
#include "helium.h"
#include "laplacian.h"

namespace {

std::filesystem::path DataRoot() {
  if (const char* env = std::getenv("TIEGCM_DATA");
      env != nullptr && env[0] != '\0') {
    return env;
  }
  if (const char* home = std::getenv("HOME"); home != nullptr) {
    return std::filesystem::path(home) / "data" / "TIEGCM-Data";
  }
  return {};
}

extern "C" void tiegcm_laplacian_ref(const double* arg, double* out,
                                     const int* nlon, const int* nlat,
                                     const double* pmn, const double* zmn);

}  // namespace

TEST(SpectralLaplacian, ConstantFieldIsZeroAndAWaveMatchesFortran) {
  const std::filesystem::path path = DataRoot() / "he_coefs_dres.nc";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "缺少 " << path;
  auto coefs = tiegcm::LoadHeliumCoefs(path);
  ASSERT_TRUE(coefs.has_value()) << coefs.error();
  auto lap = tiegcm::SpectralLaplacian::Create(*coefs);
  ASSERT_TRUE(lap.has_value()) << lap.error();
  ASSERT_EQ(lap->Nlat(), 72);
  ASSERT_EQ(lap->Nlon(), 144);

  const int nlon = lap->Nlon();
  const int nlat = lap->Nlat();
  const std::size_t n =
      static_cast<std::size_t>(nlon) * static_cast<std::size_t>(nlat);
  std::vector<double> arg(n, 2.5);
  std::vector<double> out(n, 1.0);
  lap->Apply(arg, out);
  std::vector<double> constant_ref(n, 0.0);
  tiegcm_laplacian_ref(arg.data(), constant_ref.data(), &nlon, &nlat,
                       coefs->pmn.data(), coefs->zmn.data());
  double max_abs = 0.0;
  double constant_worst = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    max_abs = std::max(max_abs, std::abs(out[k]));
    constant_worst =
        std::max(constant_worst, std::abs(out[k] - constant_ref[k]));
  }
  // The n=0 eigenvalue is 0; the Laplacian of a constant field should leave only
  // spectral truncation and FFT roundoff.
  EXPECT_LT(max_abs, 1.0e-6);
  EXPECT_LT(constant_worst, 1.0e-12);

  for (int lat = 0; lat < nlat; ++lat) {
    for (int i = 0; i < nlon; ++i) {
      const double lon = 2.0 * std::acos(-1.0) * static_cast<double>(i) / nlon;
      const double colat =
          std::acos(-1.0) * (static_cast<double>(lat) + 0.5) / nlat;
      arg[static_cast<std::size_t>(i) + static_cast<std::size_t>(nlon) * lat] =
          std::cos(2.0 * lon) * std::sin(colat);
    }
  }
  lap->Apply(arg, out);
  std::vector<double> ref(n, 0.0);
  tiegcm_laplacian_ref(arg.data(), ref.data(), &nlon, &nlat, coefs->pmn.data(),
                       coefs->zmn.data());
  double worst = 0.0;
  double peak = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    worst = std::max(worst, std::abs(out[k] - ref[k]));
    peak = std::max(peak, std::abs(ref[k]));
  }
  EXPECT_GT(peak, 1.0);
  EXPECT_LT(worst / peak, 1.0e-12);
}

TEST(SpectralLaplacian, MismatchedGridUsesInterp2d) {
  const std::filesystem::path path = DataRoot() / "he_coefs_dres.nc";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "缺少 " << path;
  auto coefs = tiegcm::LoadHeliumCoefs(path);
  ASSERT_TRUE(coefs.has_value()) << coefs.error();
  auto lap = tiegcm::SpectralLaplacian::Create(std::move(*coefs));
  ASSERT_TRUE(lap.has_value()) << lap.error();

  tiegcm::GridSpec spec;
  spec.dlat_deg = 5;
  spec.dlon_deg = 5;
  spec.dlev = 0.5;
  spec.zibot = -7;
  spec.zitop = 7;
  spec.nres_grid = 5;
  spec.glon1_deg = -180;
  auto grid = tiegcm::Grid::FromSpec(spec);
  ASSERT_TRUE(grid.has_value()) << grid.error();
  ASSERT_NE(grid->Nlat(), lap->Nlat());

  const std::size_t n = static_cast<std::size_t>(grid->Nlon()) * grid->Nlat();
  std::vector<double> arg(n, 2.5);
  std::vector<double> out(n, 1.0);
  lap->ApplyOnModel(*grid, arg, out);
  double max_abs = 0.0;
  for (double value : out) max_abs = std::max(max_abs, std::abs(value));
  EXPECT_LT(max_abs, 1.0e-4);

  for (int lat = 0; lat < grid->Nlat(); ++lat) {
    for (int i = 0; i < grid->Nlon(); ++i) {
      const double lon =
          2.0 * std::acos(-1.0) * static_cast<double>(i) / grid->Nlon();
      arg[static_cast<std::size_t>(i) +
          static_cast<std::size_t>(grid->Nlon()) * lat] = std::cos(2.0 * lon);
    }
  }
  lap->ApplyOnModel(*grid, arg, out);
  double peak = 0.0;
  for (double value : out) peak = std::max(peak, std::abs(value));
  EXPECT_GT(peak, 1.0e-3);
}
