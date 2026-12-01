#ifndef TIEGCM_FORCING_CLIMATOLOGY_H_
#define TIEGCM_FORCING_CLIMATOLOGY_H_

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

#include "gswm.h"
#include "lower_boundary.h"
#include "model_time.h"

namespace tiegcm {

// read_saber / interp_saber from saber_tidi.F.
//
// Files are on the model lon/lat grid. Fractional year yfrac = year + (day-1 + hour/24) / ndays,
// where ndays is 366 if year%4==0 else 365 (matches the file convention, not Gregorian).
// Only the segment bracketing [start, stop] is retained. Interpolation uses finterp1: both
// numerator and denominator use (frac1-frac0), so the result is always the right-hand sample, not linear interpolation.
struct SaberSeries {
  int nlon = 0;
  int nlat = 0;
  std::vector<double> yfrac;
  std::vector<double> temperature;
  std::vector<double> height;

  [[nodiscard]] static std::expected<SaberSeries, std::string> Load(
      const std::filesystem::path& path, int expect_nlon, int expect_nlat,
      int year, ModelTime start, ModelTime stop);

  // Placed onto the model longitude axis (including periodic point). Unused wind components are 0.
  [[nodiscard]] std::expected<GswmModelField, std::string> At(
      int year, ModelTime time) const;
};

// read_tidi / interp_tidi. U and V with units starting with m/s are multiplied by 100 to convert to cm/s.
// Missing values in U only emit a warning (Fortran commented out shutdown); missing values in V are rejected.
struct TidiSeries {
  int nlon = 0;
  int nlat = 0;
  std::vector<double> yfrac;
  std::vector<double> zonal;
  std::vector<double> meridional;

  [[nodiscard]] static std::expected<TidiSeries, std::string> Load(
      const std::filesystem::path& path, int expect_nlon, int expect_nlat,
      int year, ModelTime start, ModelTime stop);

  [[nodiscard]] std::expected<GswmModelField, std::string> At(
      int year, ModelTime time) const;
};

// Add a perturbation to the lower boundary. SABER winds and TIDI temperature/geopotential are 0, leaving the background unchanged.
[[nodiscard]] std::expected<void, std::string> AddLowerBoundary(
    const GswmModelField& field, LowerBoundary* boundary);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_CLIMATOLOGY_H_
